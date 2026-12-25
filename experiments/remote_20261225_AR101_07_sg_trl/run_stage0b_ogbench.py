"""AR101-07 Stage-0b: OGBench Combinatorial 3D Robotic Arm Manipulation GCRL Crucible.

Strict torch.float32 + allow_tf32=False, raw state (ZERO oraclerep, ZERO navigation, ZERO hands).
Incorporates ALL External Review #36 P0-1..P0-4 surgical fixes:
  - P0-1: Action-R^2 + low-eta unsupervised Jaccard discovery, position-prioritized
          normalized mask retrieval, K_ret=1 single-end alternating fwd/bwd (0.56-0.72cm).
  - P0-2: Action-conditioned Q_logits(s, a, g) aligned with aoberai/trl (log-odds linear
          actor gradient -> zero 150x discount collapse), gamma=0.995, kappa_graft=0.50,
          DDPG+BC with actor_p_randomgoal=0.40 + bc_mask=is_traj_goal.
  - P0-3: 5-checkpoint entity-entity + EE-background + gravity-support collision gate.
  - P0-4: Complete G8 steelman ladder (GCIQL, GCIQL-EqualWC H=2048, TRL, GTRL,
          GTRL-EqualWC H=1536, CoDA-1Step+GTRL, GTRL+Factored-Relabel,
          Naive Coord-Splice TRL, CTA 2605.20609, SG-TRL) + Wave-1 funnel support.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import ogbench
import torch
import torch.nn as nn
import torch.nn.functional as F

import tier1_harness as th
from sg_trl import (
    DeterministicGCActor,
    DiscoveryResult,
    LayerNormMLP,
    SupportGraftedIndex,
    TwinQLogitCritic,
    discover_co_movement_structure,
    enforce_strict_fp32,
    expectile_bce_loss,
    extract_episode_slices,
    soft_update,
)


ALL_STAGE0B_ARMS = [
    "gciql",
    "gciql_equalwc",
    "trl",
    "gtrl",
    "gtrl_equalwc",
    "coda_1step_gtrl",
    "gtrl_factored_relabel",
    "naive_coord_splice_trl",
    "cta",
    "sg_trl",
]


class TwinValueNet(nn.Module):
    """Scalar value network V(s, g) for canonical GCIQL / CTA."""

    def __init__(self, obs_dim: int, hidden_dim: int = 512, n_layers: int = 4) -> None:
        super().__init__()
        self.v = LayerNormMLP(obs_dim * 2, hidden_dim, 1, n_layers=n_layers)

    def forward(self, s: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return self.v(torch.cat([s, g], dim=-1)).squeeze(-1)


class TwinQScalarNet(nn.Module):
    """Scalar Q(s, a, g) for canonical GCIQL."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 512, n_layers: int = 4) -> None:
        super().__init__()
        self.q1 = LayerNormMLP(obs_dim * 2 + act_dim, hidden_dim, 1, n_layers=n_layers)
        self.q2 = LayerNormMLP(obs_dim * 2 + act_dim, hidden_dim, 1, n_layers=n_layers)

    def forward(self, s: torch.Tensor, a: torch.Tensor, g: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([s, a, g], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)


class CTALatentEncoder(nn.Module):
    """CTA (ICML 2026, 2605.20609) 32D latent encoder + linear analogy transduction module."""

    def __init__(self, obs_dim: int, latent_dim: int = 32, hidden_dim: int = 512) -> None:
        super().__init__()
        self.enc = LayerNormMLP(obs_dim, hidden_dim, latent_dim, n_layers=3)
        self.v_lat = LayerNormMLP(latent_dim * 2, hidden_dim, 1, n_layers=4)
        self.q1_lat = LayerNormMLP(latent_dim * 2 + 5, hidden_dim, 1, n_layers=4)
        self.q2_lat = LayerNormMLP(latent_dim * 2 + 5, hidden_dim, 1, n_layers=4)

    def encode(self, s: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.enc(s), dim=-1) * math.sqrt(self.enc.net[-1].out_features)


def expectile_l2(diff: torch.Tensor, tau: float = 0.9) -> torch.Tensor:
    w = torch.where(diff >= 0.0, tau, 1.0 - tau)
    return (w * diff * diff).mean()


def load_ogbench_dataset_gpu(
    dataset_name: str, data_dir: str, device: torch.device
) -> Tuple[Dict[str, torch.Tensor], np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    p = Path(data_dir) / f"{dataset_name}.npz"
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found: {p}")
    npz = np.load(p)
    obs = npz["observations"].astype(np.float32)
    act = npz["actions"].astype(np.float32)
    terms = npz["terminals"] if "terminals" in npz else None
    valids = npz["valids"] if "valids" in npz else None
    slices = extract_episode_slices(len(obs), terminals=terms, valids=valids)

    n = len(obs)
    next_idx = np.arange(n, dtype=np.int64)
    ep_end = np.zeros(n, dtype=np.int64)
    valid_step = np.zeros(n, dtype=bool)
    for a, b in slices:
        ep_end[a:b] = b
        if b - a > 1:
            next_idx[a : b - 1] = np.arange(a + 1, b, dtype=np.int64)
            next_idx[b - 1] = b - 1
            valid_step[a : b - 1] = True
    valid_indices = np.flatnonzero(valid_step)

    gpu_buf = {
        "obs": torch.tensor(obs, dtype=torch.float32, device=device),
        "act": torch.tensor(act, dtype=torch.float32, device=device),
        "next_idx": torch.tensor(next_idx, dtype=torch.long, device=device),
        "ep_end": torch.tensor(ep_end, dtype=torch.long, device=device),
        "valid_idx": torch.tensor(valid_indices, dtype=torch.long, device=device),
    }
    return gpu_buf, obs, act, slices


@torch.no_grad()
def evaluate_ogbench_policy(
    dataset_name: str,
    actor: nn.Module,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    device: torch.device,
    episodes_per_task: int = 20,
    eval_seed: int = 10001,
    cta_encoder: Optional[CTALatentEncoder] = None,
    cta_subgoal_actor: Optional[nn.Module] = None,
) -> Dict[str, object]:
    """Deterministic raw-state evaluation across all 5 official OGBench tasks (ZERO oraclerep)."""
    env = ogbench.make_env_and_datasets(dataset_name, env_only=True)
    actor.eval()
    if cta_encoder is not None:
        cta_encoder.eval()
    if cta_subgoal_actor is not None:
        cta_subgoal_actor.eval()

    mean_t = torch.tensor(obs_mean, dtype=torch.float32, device=device)
    inv_std_t = torch.tensor(1.0 / (obs_std + 1e-6), dtype=torch.float32, device=device)

    per_task_sr: Dict[str, float] = {}
    all_successes: List[float] = []

    for task_id in range(1, 6):
        task_succ = 0
        for ep_i in range(episodes_per_task):
            obs, info = env.reset(seed=eval_seed + task_id * 1000 + ep_i, options={"task_id": task_id})
            goal = info["goal"]
            done = False
            ep_success = 0.0
            while not done:
                s_t = (torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0) - mean_t) * inv_std_t
                g_t = (torch.tensor(goal, dtype=torch.float32, device=device).unsqueeze(0) - mean_t) * inv_std_t
                if cta_encoder is not None and cta_subgoal_actor is not None:
                    zs = cta_encoder.encode(s_t)
                    zg = cta_encoder.encode(g_t)
                    z_sub = F.normalize(cta_subgoal_actor(torch.cat([zs, zg], dim=-1)), dim=-1) * math.sqrt(zs.shape[-1])
                    act_t = actor(torch.cat([zs, z_sub], dim=-1))
                    action = torch.tanh(act_t).squeeze(0).cpu().numpy()
                else:
                    action = actor(s_t, g_t).squeeze(0).cpu().numpy()
                obs, _rew, terminated, truncated, info = env.step(action)
                if info.get("success", 0.0) > 0.5:
                    ep_success = 1.0
                done = bool(terminated or truncated)
            task_succ += int(ep_success > 0.5)
            all_successes.append(ep_success)
        per_task_sr[f"task{task_id}"] = round(100.0 * task_succ / max(episodes_per_task, 1), 2)

    env.close()
    return {
        "mean_sr_pct": round(100.0 * float(np.mean(all_successes)), 2),
        "per_task_sr_pct": per_task_sr,
        "total_episodes": len(all_successes),
    }


def train_ogbench_arm(
    arm_name: str,
    dataset_name: str,
    gpu_buf: Dict[str, torch.Tensor],
    discovery: DiscoveryResult,
    steps: int,
    batch_size: int,
    gamma: float,
    seed: int,
    device: torch.device,
    eval_episodes_per_task: int = 20,
    alpha_bc: float = 0.3,
    actor_p_randomgoal: float = 0.40,
    lr: float = 3e-4,
) -> Dict[str, object]:
    enforce_strict_fp32(seed)
    obs_gpu = gpu_buf["obs"]
    act_gpu = gpu_buf["act"]
    next_gpu = gpu_buf["next_idx"]
    ep_end_gpu = gpu_buf["ep_end"]
    valid_gpu = gpu_buf["valid_idx"]
    n_total, obs_dim = obs_gpu.shape
    act_dim = act_gpu.shape[1]
    n_valid = valid_gpu.shape[0]

    mean_t = torch.tensor(discovery.mean, dtype=torch.float32, device=device)
    inv_std_t = torch.tensor(1.0 / (discovery.std + 1e-6), dtype=torch.float32, device=device)

    def norm_s(x: torch.Tensor) -> torch.Tensor:
        return (x - mean_t) * inv_std_t

    hidden_dim = 512
    if arm_name == "gciql_equalwc":
        hidden_dim = 2048
    elif arm_name == "gtrl_equalwc":
        hidden_dim = 1536

    # Entity masks for CoDA-1Step, Factored Relabel, Naive Coord-Splice
    n_ent = len(discovery.entities)
    ent_masks_np = np.zeros((max(n_ent, 1), obs_dim), dtype=np.float32)
    for e_i, dims in enumerate(discovery.entities):
        ent_masks_np[e_i, dims] = 1.0
    ent_masks_gpu = torch.tensor(ent_masks_np, dtype=torch.float32, device=device)
    agent_mask_np = np.zeros(obs_dim, dtype=np.float32)
    if discovery.agent_dims:
        agent_mask_np[discovery.agent_dims] = 1.0
    agent_mask_gpu = torch.tensor(agent_mask_np, dtype=torch.float32, device=device)

    # Build arm-specific networks
    cta_enc: Optional[CTALatentEncoder] = None
    cta_sub_actor: Optional[nn.Module] = None
    sg_index: Optional[SupportGraftedIndex] = None

    if arm_name in ("gciql", "gciql_equalwc"):
        v_net = TwinValueNet(obs_dim, hidden_dim=hidden_dim, n_layers=4).to(device)
        q_net = TwinQScalarNet(obs_dim, act_dim, hidden_dim=hidden_dim, n_layers=4).to(device)
        q_target = copy.deepcopy(q_net).to(device)
        actor = DeterministicGCActor(obs_dim, act_dim, hidden_dim=hidden_dim, n_layers=4).to(device)
        opt_v = torch.optim.Adam(v_net.parameters(), lr=lr, fused=(device.type == "cuda"))
        opt_q = torch.optim.Adam(q_net.parameters(), lr=lr, fused=(device.type == "cuda"))
        opt_pi = torch.optim.Adam(actor.parameters(), lr=lr, fused=(device.type == "cuda"))
    elif arm_name == "cta":
        # CTA (ICML 2026, 2605.20609): 32D latent encoder + hierarchical HIQL/GCIVL + latent linear analogy transduction
        lat_d = 32
        cta_enc = CTALatentEncoder(obs_dim, latent_dim=lat_d, hidden_dim=512).to(device)
        cta_enc_target = copy.deepcopy(cta_enc).to(device)
        cta_sub_actor = LayerNormMLP(lat_d * 2, 512, lat_d, n_layers=4).to(device)
        actor = LayerNormMLP(lat_d * 2, 512, act_dim, n_layers=4).to(device)
        opt_cta = torch.optim.Adam(cta_enc.parameters(), lr=lr, fused=(device.type == "cuda"))
        opt_sub = torch.optim.Adam(cta_sub_actor.parameters(), lr=lr, fused=(device.type == "cuda"))
        opt_pi = torch.optim.Adam(actor.parameters(), lr=lr, fused=(device.type == "cuda"))
    else:
        # P0-2: Action-conditioned Q_logits(s, a, g) aligned with aoberai/trl!
        q_critic = TwinQLogitCritic(obs_dim, act_dim, hidden_dim=hidden_dim, n_layers=4).to(device)
        q_target = copy.deepcopy(q_critic).to(device)
        actor = DeterministicGCActor(obs_dim, act_dim, hidden_dim=hidden_dim, n_layers=4).to(device)
        actor_target = copy.deepcopy(actor).to(device)
        for p in q_target.parameters():
            p.requires_grad_(False)
        for p in actor_target.parameters():
            p.requires_grad_(False)
        opt_q = torch.optim.Adam(q_critic.parameters(), lr=lr, fused=(device.type == "cuda"))
        opt_pi = torch.optim.Adam(actor.parameters(), lr=lr, fused=(device.type == "cuda"))
        if arm_name == "sg_trl":
            sg_index = SupportGraftedIndex(
                discovery,
                device=device,
                use_collision_gate=True,
                use_ee_gate=True,
                use_gravity_gate=True,
                retrieval_mode="alt_fwd_bwd",
            )

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    graft_valid_sum = 0.0
    graft_calls = 0

    for step in range(steps):
        r_idx = valid_gpu[torch.randint(0, n_valid, (batch_size,), device=device)]
        s_raw = obs_gpu[r_idx]
        a_raw = act_gpu[r_idx]
        s_next_raw = obs_gpu[next_gpu[r_idx]]
        rem = (ep_end_gpu[r_idx] - 1 - r_idx).clamp_min(1)

        # Sample goals: 15% self, 45% in-trajectory geometric future, 40% cross-trajectory random (100% pure GPU!)
        u = torch.rand(batch_size, device=device)
        geo = torch.ceil(
            torch.log(torch.rand(batch_size, device=device).clamp_min(1e-7)) / math.log(gamma)
        ).long().clamp_min(1)
        off = torch.minimum(geo, rem)
        g_fut_idx = (r_idx + off).clamp_max(n_total - 1)
        w_mid_idx = (r_idx + (off // 2)).clamp_max(n_total - 1)
        g_rand_idx = torch.randint(0, n_total, (batch_size,), device=device)

        is_self = u < 0.15
        is_fut = (u >= 0.15) & (u < 0.60)
        is_traj_goal = is_self | is_fut
        g_raw = torch.where(
            is_self.unsqueeze(-1),
            s_raw,
            torch.where(is_fut.unsqueeze(-1), obs_gpu[g_fut_idx], obs_gpu[g_rand_idx]),
        )

        # P0-4 Steelman: GTRL + Factored Goal Relabeling
        if arm_name == "gtrl_factored_relabel" and n_ent > 0:
            half = batch_size // 2
            m_pick = (torch.rand((batch_size - half, n_ent), device=device) < 0.35).float()
            m_coord = (m_pick @ ent_masks_gpu).clamp_max(1.0)
            g_rel = m_coord * obs_gpu[g_rand_idx[half:]] + (1.0 - m_coord) * s_raw[half:]
            g_raw = torch.cat([g_raw[:half], g_rel], dim=0)
            is_traj_goal = torch.cat([is_traj_goal[:half], torch.zeros(batch_size - half, dtype=torch.bool, device=device)], dim=0)

        # P0-4 Steelman: CoDA-1Step + GTRL
        if arm_name == "coda_1step_gtrl" and n_ent > 0:
            half = batch_size // 2
            bg_s = obs_gpu[torch.randint(0, n_total, (batch_size - half,), device=device)]
            moved = (torch.abs(s_next_raw[half:] - s_raw[half:]) > 1e-3).float()
            m_coda = torch.clamp(moved + agent_mask_gpu.unsqueeze(0), 0.0, 1.0)
            s_raw = torch.cat([s_raw[:half], m_coda * s_raw[half:] + (1.0 - m_coda) * bg_s], dim=0)
            s_next_raw = torch.cat([s_next_raw[:half], m_coda * s_next_raw[half:] + (1.0 - m_coda) * bg_s], dim=0)

        s = norm_s(s_raw)
        s_next = norm_s(s_next_raw)
        g = norm_s(g_raw)
        reached = is_self | (torch.abs(s_raw - g_raw).max(dim=-1).values < 1e-4)

        if arm_name in ("gciql", "gciql_equalwc"):
            # Canonical OGBench GCIQL: V expectile (tau=0.9) + Q Bellman + DDPG+BC
            with torch.no_grad():
                q1_t, q2_t = q_target(s, a_raw, g)
                q_min_t = torch.minimum(q1_t, q2_t)
                v_next = v_net(s_next, g)
                rew = torch.where(reached, torch.zeros_like(v_next), torch.full_like(v_next, -1.0))
                mask_term = torch.where(reached, torch.zeros_like(v_next), torch.ones_like(v_next))
                q_y = rew + gamma * mask_term * v_next
            v_pred = v_net(s, g)
            loss_v = expectile_l2(q_min_t - v_pred, tau=0.9)
            opt_v.zero_grad(set_to_none=True)
            loss_v.backward()
            opt_v.step()

            q1, q2 = q_net(s, a_raw, g)
            loss_q = 0.5 * (F.mse_loss(q1, q_y) + F.mse_loss(q2, q_y))
            opt_q.zero_grad(set_to_none=True)
            loss_q.backward()
            opt_q.step()
            soft_update(q_target, q_net, tau=0.005)

            # Actor DDPG+BC with P0-2 cross-trajectory goal coverage + in-traj bc_mask
            pi_a = actor(s, g)
            q1_pi, q2_pi = q_net(s, pi_a, g)
            q_pi = torch.minimum(q1_pi, q2_pi)
            q_scale = q_pi.abs().mean().detach().clamp_min(1e-3)
            bc_err = ((pi_a - a_raw) ** 2).mean(dim=-1)
            bc_w = is_traj_goal.float()
            loss_bc = (bc_w * bc_err).sum() / bc_w.sum().clamp_min(1.0)
            loss_pi = -q_pi.mean() / q_scale + alpha_bc * loss_bc
            opt_pi.zero_grad(set_to_none=True)
            loss_pi.backward()
            opt_pi.step()

        elif arm_name == "cta":
            assert cta_enc is not None and cta_sub_actor is not None
            # CTA: 32D latent GCIVL + analogy transduction z_g' = z_s + (z_g_b - z_s_b) + hierarchical actor (b=8)
            sub_off = torch.minimum(torch.full_like(rem, 8), rem)
            s_sub_raw = obs_gpu[(r_idx + sub_off).clamp_max(n_total - 1)]
            s_sub = norm_s(s_sub_raw)

            zs = cta_enc.encode(s)
            zsn = cta_enc.encode(s_next)
            zg = cta_enc.encode(g)

            # Latent linear analogy transduction augmentation (half batch)
            perm_a = torch.randperm(batch_size, device=device)
            z_delta = zg[perm_a] - zs[perm_a]
            zg_analogy = F.normalize(zs + z_delta, dim=-1) * math.sqrt(zs.shape[-1])
            use_ana = (torch.rand(batch_size, device=device) < 0.35) & (~is_self)
            zg_eff = torch.where(use_ana.unsqueeze(-1), zg_analogy.detach(), zg)

            with torch.no_grad():
                zs_t = cta_enc_target.encode(s)
                zsn_t = cta_enc_target.encode(s_next)
                zg_t = cta_enc_target.encode(g)
                zg_t_eff = torch.where(use_ana.unsqueeze(-1), zg_analogy, zg_t)
                q1_t = cta_enc_target.q1_lat(torch.cat([zs_t, a_raw, zg_t_eff], dim=-1)).squeeze(-1)
                q2_t = cta_enc_target.q2_lat(torch.cat([zs_t, a_raw, zg_t_eff], dim=-1)).squeeze(-1)
                q_min_t = torch.minimum(q1_t, q2_t)
                v_next = cta_enc_target.v_lat(torch.cat([zsn_t, zg_t_eff], dim=-1)).squeeze(-1)
                rew = torch.where(reached, torch.zeros_like(v_next), torch.full_like(v_next, -1.0))
                m_term = torch.where(reached, torch.zeros_like(v_next), torch.ones_like(v_next))
                q_y = rew + gamma * m_term * v_next

            v_pred = cta_enc.v_lat(torch.cat([zs, zg_eff], dim=-1)).squeeze(-1)
            q1 = cta_enc.q1_lat(torch.cat([zs, a_raw, zg_eff], dim=-1)).squeeze(-1)
            q2 = cta_enc.q2_lat(torch.cat([zs, a_raw, zg_eff], dim=-1)).squeeze(-1)
            loss_cta = expectile_l2(q_min_t - v_pred, tau=0.9) + 0.5 * (F.mse_loss(q1, q_y) + F.mse_loss(q2, q_y))
            opt_cta.zero_grad(set_to_none=True)
            loss_cta.backward()
            torch.nn.utils.clip_grad_norm_(cta_enc.parameters(), 10.0)
            opt_cta.step()
            soft_update(cta_enc_target, cta_enc, tau=0.005)

            # High-level subgoal actor (predict z_sub = enc(s_{t+8}) weighted by advantage)
            with torch.no_grad():
                zs_d = cta_enc.encode(s)
                zsub_d = cta_enc.encode(s_sub)
                zg_d = cta_enc.encode(g)
                adv_hi = cta_enc.v_lat(torch.cat([zsub_d, zg_d], dim=-1)).squeeze(-1) - cta_enc.v_lat(torch.cat([zs_d, zg_d], dim=-1)).squeeze(-1)
                w_hi = torch.exp((adv_hi * 3.0).clamp(-10.0, 5.0))
            pred_sub = F.normalize(cta_sub_actor(torch.cat([zs_d, zg_d], dim=-1)), dim=-1) * math.sqrt(zs_d.shape[-1])
            loss_sub = (w_hi * ((pred_sub - zsub_d) ** 2).mean(dim=-1)).mean()
            opt_sub.zero_grad(set_to_none=True)
            loss_sub.backward()
            opt_sub.step()

            # Low-level actor conditioned on z_sub
            with torch.no_grad():
                adv_lo = cta_enc.v_lat(torch.cat([cta_enc.encode(s_next), zsub_d], dim=-1)).squeeze(-1) - cta_enc.v_lat(torch.cat([zs_d, zsub_d], dim=-1)).squeeze(-1)
                w_lo = torch.exp((adv_lo * 3.0).clamp(-10.0, 5.0))
            pi_a = torch.tanh(actor(torch.cat([zs_d, zsub_d], dim=-1)))
            loss_pi = (w_lo * ((pi_a - a_raw) ** 2).mean(dim=-1)).mean()
            opt_pi.zero_grad(set_to_none=True)
            loss_pi.backward()
            opt_pi.step()

        else:
            # P0-2: Action-conditioned Q_logits(s, a, g) for TRL / GTRL / GTRL-EqualWC / CoDA+GTRL / FactRel / NaiveSplice / SG-TRL
            with torch.no_grad():
                a_next = actor_target(s_next, g)
                s_next_surv = q_target.min_survival(s_next, a_next, g)
                y_td = torch.where(reached, torch.ones_like(s_next_surv), gamma * s_next_surv)

                if arm_name in ("trl", "gtrl", "gtrl_equalwc", "coda_1step_gtrl", "gtrl_factored_relabel"):
                    w_rand_raw = obs_gpu[torch.randint(0, n_total, (batch_size,), device=device)]
                    w_raw = torch.where(is_fut.unsqueeze(-1), obs_gpu[w_mid_idx], w_rand_raw)
                    w = norm_s(w_raw)
                    a_w = actor_target(w, g)
                    s_sw = q_target.min_survival(s, a_raw, w)
                    s_wg = q_target.min_survival(w, a_w, g)
                    b_tr = s_sw * s_wg
                    y_tr = torch.where(reached, torch.ones_like(b_tr), b_tr)
                elif arm_name == "naive_coord_splice_trl":
                    m_pick = (torch.rand((batch_size, max(n_ent, 1)), device=device) < 0.5).float()
                    m_coord = (m_pick @ ent_masks_gpu).clamp_max(1.0)
                    w_raw = m_coord * g_raw + (1.0 - m_coord) * s_raw
                    w = norm_s(w_raw)
                    a_w = actor_target(w, g)
                    b_tr = q_target.min_survival(s, a_raw, w) * q_target.min_survival(w, a_w, g)
                    y_tr = torch.where(reached, torch.ones_like(b_tr), b_tr)
                elif arm_name == "sg_trl":
                    assert sg_index is not None
                    g_out = sg_index.query_and_graft(s_raw, g_raw)
                    val_m = g_out["valid"]
                    graft_valid_sum += float(val_m.float().mean().item())
                    graft_calls += 1

                    w_fb_raw = torch.where(is_fut.unsqueeze(-1), obs_gpu[w_mid_idx], obs_gpu[torch.randint(0, n_total, (batch_size,), device=device)])
                    u0_eff = norm_s(torch.where(val_m.unsqueeze(-1), g_out["u0_tilde"], w_fb_raw))
                    uk_eff = norm_s(torch.where(val_m.unsqueeze(-1), g_out["uk_tilde"], w_fb_raw))
                    k_eff = torch.where(val_m, g_out["k_steps"], torch.zeros_like(g_out["k_steps"]))

                    # ONLY 2 target critic forwards (exact parity with GTRL H=512!)
                    a_uk = actor_target(uk_eff, g)
                    s_left = q_target.min_survival(s, a_raw, u0_eff)
                    s_right = q_target.min_survival(uk_eff, a_uk, g)
                    b_tr = s_left * (gamma ** k_eff) * s_right
                    y_tr = torch.where(reached, torch.ones_like(b_tr), b_tr)
                else:
                    raise ValueError(arm_name)

            z1, z2 = q_critic.logits(s, a_raw, g)
            if arm_name == "trl":
                # Pure TRL: transitive backup + 1-step anchor
                loss_q = 0.5 * (
                    expectile_bce_loss(z1, y_tr, tau_exp=0.50)
                    + expectile_bce_loss(z2, y_tr, tau_exp=0.50)
                )
            else:
                # GTRL / SG-TRL: G20-fixed separated loss terms (NO torch.maximum(y_td, y_tr) drowning!)
                loss_td = 0.5 * (
                    expectile_bce_loss(z1, y_td, tau_exp=0.50)
                    + expectile_bce_loss(z2, y_td, tau_exp=0.50)
                )
                loss_tr = 0.5 * (
                    expectile_bce_loss(z1, y_tr, tau_exp=0.50)
                    + expectile_bce_loss(z2, y_tr, tau_exp=0.50)
                )
                loss_q = 0.30 * loss_td + 0.70 * loss_tr

            # Boundary anchor: (s, a, s_next) -> gamma
            za1, za2 = q_critic.logits(s, a_raw, s_next)
            gam_t = torch.full_like(za1, gamma)
            loss_q = loss_q + 0.25 * (
                F.binary_cross_entropy_with_logits(za1, gam_t)
                + F.binary_cross_entropy_with_logits(za2, gam_t)
            )

            opt_q.zero_grad(set_to_none=True)
            loss_q.backward()
            torch.nn.utils.clip_grad_norm_(q_critic.parameters(), 10.0)
            opt_q.step()
            soft_update(q_target, q_critic, tau=0.005)

            # P0-2 Actor Extraction: Q_logits in log-odds linear space + actor_p_randomgoal + bc_mask=is_traj_goal!
            pi_a = actor(s, g)
            z_pi = q_critic.min_logit(s, pi_a, g)
            z_scale = z_pi.abs().mean().detach().clamp_min(1e-3)
            bc_err = ((pi_a - a_raw) ** 2).mean(dim=-1)
            bc_w = is_traj_goal.float()
            loss_bc = (bc_w * bc_err).sum() / bc_w.sum().clamp_min(1.0)
            loss_pi = -z_pi.mean() / z_scale + alpha_bc * loss_bc

            opt_pi.zero_grad(set_to_none=True)
            loss_pi.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
            opt_pi.step()
            soft_update(actor_target, actor, tau=0.005)

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_s = time.perf_counter() - t0
    sps = steps / max(train_s, 1e-6)

    eval_res = evaluate_ogbench_policy(
        dataset_name,
        actor,
        discovery.mean,
        discovery.std,
        device,
        episodes_per_task=eval_episodes_per_task,
        eval_seed=seed * 100 + 7,
        cta_encoder=cta_enc,
        cta_subgoal_actor=cta_sub_actor,
    )
    return {
        "arm": arm_name,
        "dataset": dataset_name,
        "seed": seed,
        "steps": steps,
        "gamma": gamma,
        "train_time_s": round(train_s, 2),
        "steps_per_sec": round(sps, 2),
        "valid_graft_rate": round(graft_valid_sum / max(graft_calls, 1), 4) if graft_calls > 0 else 0.0,
        **eval_res,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--arms", type=str, nargs="+", default=ALL_STAGE0B_ARMS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202])
    parser.add_argument("--steps", type=int, default=500000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--eval-eps-per-task", type=int, default=20)
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    enforce_strict_fp32(args.seeds[0])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    gpu_buf, obs_np, act_np, slices = load_ogbench_dataset_gpu(args.dataset, args.data_dir, device)
    obs_dim = obs_np.shape[1]
    act_dim = act_np.shape[1]

    arm_configs = {
        arm: {
            "action_dim": act_dim,
            "obs_dim": obs_dim,
            "max_steps": 1000,
            "action_limit": 1.0,
            "control_hz": 20.0,
        }
        for arm in args.arms
    }
    th.assert_arm_parity(arm_configs)

    # Run strictly zero-oracle offline discovery ONCE per dataset
    t_disc = time.time()
    disc = discover_co_movement_structure(
        obs_np,
        slices,
        actions=act_np,
        k_values=(25,),
        n_segments=30000,
        eta_disc=0.002,
        agent_freq_thresh=0.65,
        action_r2_thresh=0.50,
        jaccard_thresh=0.85,
        bucket_size=8192,
        excl_ratio_thresh=1.80,
        seed=args.seeds[0],
    )
    disc_s = round(time.time() - t_disc, 2)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    runs: List[Dict] = []

    for arm in args.arms:
        for sd in args.seeds:
            res = train_ogbench_arm(
                arm_name=arm,
                dataset_name=args.dataset,
                gpu_buf=gpu_buf,
                discovery=disc,
                steps=args.steps,
                batch_size=args.batch_size,
                gamma=args.gamma,
                seed=sd,
                device=device,
                eval_episodes_per_task=args.eval_eps_per_task,
            )
            runs.append(res)
            print(
                f"[{args.dataset} | {arm} | seed={sd}] SR={res['mean_sr_pct']}% "
                f"({res['per_task_sr_pct']}) | {res['steps_per_sec']} steps/s ({res['train_time_s']}s)"
            )
            # Atomic checkpoint save after every run so zero progress is ever lost
            agg = {}
            for a_name in args.arms:
                sub = [r for r in runs if r["arm"] == a_name]
                if sub:
                    agg[a_name] = {
                        "mean_sr_pct": round(float(np.mean([r["mean_sr_pct"] for r in sub])), 2),
                        "std_sr_pct": round(float(np.std([r["mean_sr_pct"] for r in sub])), 2),
                        "steps_per_sec": round(float(np.mean([r["steps_per_sec"] for r in sub])), 2),
                        "n_seeds": len(sub),
                    }
            payload = {
                "idea_id": "AR101-07",
                "stage": "stage0b_ogbench",
                "dataset": args.dataset,
                "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "fp32_strict": True,
                "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                "discovery_summary": {
                    "time_s": disc_s,
                    "n_agent_dims": len(disc.agent_dims),
                    "agent_ee_dims": disc.agent_ee_dims,
                    "n_entities": len(disc.entities),
                    "n_excl_pairs": len(disc.excl_pairs),
                },
                "arms_summary": agg,
                "runs": runs,
            }
            th.atomic_write_json_no_bom(str(out_p), payload)


if __name__ == "__main__":
    main()
