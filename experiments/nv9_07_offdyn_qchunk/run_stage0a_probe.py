#!/usr/bin/env python3
"""NV9-07 Stage-0a Probe: Off-Dynamics Offline-to-Online Action-Chunking RL on OGBench.

4 Arms (Strict FP32, Same Physical GPU, Paired CRN n=60, Zero t=0 Leakage):
  1. Oracle_Nominal_QCFQL_H5       : Matched dynamics QC-FQL (H=5) verifying full-strength oracle (>=0.60).
  2. Steelman_QCFQL_H5_Shifted     : Shifted real MuJoCo physics, standard QC-FQL (H=5).
  3. Steelman_FQL_H1_Shifted       : Shifted real MuJoCo physics, single-step FQL (H=1).
  4. Veto1_QCFQL_H2O_Reweight_Shifted : Shifted physics, QC-FQL (H=5) + H2O+ (2309.12716) H-step
                                        dynamics importance ratio reweighting + online ESS logging.
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import ogbench
import torch
import torch.nn as nn
import torch.nn.functional as F

# Import shared harness (repo path or sibling file on remote node)
_HERE = Path(__file__).resolve().parent
for _cand in [_HERE.parent / "common", _HERE]:
    if (_cand / "tier1_harness.py").exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
import tier1_harness as th  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Real MuJoCo Physical Dynamics Shift Wrapper (Zero t=0 Leakage Verified)
# ---------------------------------------------------------------------------
class ShiftedOGBenchEnv:
    """Applies pure MuJoCo physical parameter shift without altering t=0 initial state."""

    def __init__(self, env_id: str, shift_mode: str = "nominal"):
        self.env_id = env_id
        self.shift_mode = shift_mode
        self.env = ogbench.make_env_and_datasets(env_id, env_only=True)
        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space
        self._max_episode_steps = getattr(self.env, "_max_episode_steps", 200)
        self._apply_shift()

    def _apply_shift(self) -> None:
        if self.shift_mode == "nominal":
            return
        uw = self.env.unwrapped
        m = uw._model
        if self.shift_mode == "shifted_phys":
            # Softened UR5e joint servo + torque derating + heavier slippery object
            for i in range(6):
                m.actuator_gainprm[i, 0] *= 0.28
                m.actuator_biasprm[i, 1] *= 0.28
                m.actuator_forcerange[i, :] *= 0.50
            m.dof_damping[:6] += 8.0
            m.geom_friction[:, 0] *= 0.45
            for i in range(m.nbody):
                nm = m.body(i).name
                if "object" in nm or "cube" in nm:
                    if "target" not in nm:
                        m.body_mass[i] *= 3.0
            mujoco.mj_setConst(m, uw._data)
        else:
            raise ValueError(f"Unknown shift_mode={self.shift_mode}")

    def reset(self, seed: int | None = None):
        return self.env.reset(seed=seed)

    def step(self, action: np.ndarray):
        return self.env.step(action)

    def close(self) -> None:
        self.env.close()


# ---------------------------------------------------------------------------
# 2. Chunked Offline Dataset & Online Replay Buffer (GPU FP32 Resident)
# ---------------------------------------------------------------------------
class ChunkDatasetGPU:
    """Pre-indexes valid H-step chunks without crossing episode boundaries."""

    def __init__(self, raw_ds: dict[str, np.ndarray], chunk_size: int, discount: float, device: torch.device):
        obs = raw_ds["observations"].astype(np.float32)
        nxt = raw_ds["next_observations"].astype(np.float32)
        act = raw_ds["actions"].astype(np.float32)
        rew = raw_ds["rewards"].astype(np.float32)
        msk = raw_ds["masks"].astype(np.float32)
        trm = raw_ds["terminals"].astype(np.float32)

        self.obs_mean = obs.mean(axis=0, keepdims=True).astype(np.float32)
        self.obs_std = np.maximum(obs.std(axis=0, keepdims=True), 1e-3).astype(np.float32)
        obs_n = (obs - self.obs_mean) / self.obs_std
        nxt_n = (nxt - self.obs_mean) / self.obs_std

        N, obs_dim = obs_n.shape
        act_dim = act.shape[1]
        H = chunk_size
        # Valid start indices: no terminal inside [i, i+H-2]
        valid = np.ones(N, dtype=bool)
        valid[N - H + 1:] = False
        for k in range(H - 1):
            valid[:N - k] &= (trm[k:N] < 0.5)
        starts = np.nonzero(valid)[0]

        M = len(starts)
        a_chunks = np.zeros((M, H * act_dim), dtype=np.float32)
        r_chunks = np.zeros((M,), dtype=np.float32)
        g_chunks = np.zeros((M,), dtype=np.float32)

        cur_disc = np.ones((M,), dtype=np.float32)
        alive = np.ones((M,), dtype=np.float32)
        last_nxt = nxt_n[starts].copy()
        for k in range(H):
            idx = starts + k
            a_chunks[:, k * act_dim:(k + 1) * act_dim] = act[idx]
            r_chunks += cur_disc * alive * rew[idx]
            last_nxt = np.where(alive[:, None] > 0.5, nxt_n[idx], last_nxt)
            alive *= msk[idx]
            cur_disc *= discount
        g_chunks = cur_disc * alive
        next_obs_h = last_nxt

        self.device = device
        self.H = H
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.size = M
        self.starts = torch.from_numpy(starts.astype(np.int64)).to(device)
        self.offsets = torch.arange(H, dtype=torch.int64, device=device).unsqueeze(0)
        self.obs = torch.from_numpy(obs_n[starts]).to(device)
        self.act_chunk = torch.from_numpy(a_chunks).to(device)
        self.rew = torch.from_numpy(r_chunks).to(device)
        self.nxt = torch.from_numpy(next_obs_h).to(device)
        self.disc = torch.from_numpy(g_chunks).to(device)
        self.raw_obs = torch.from_numpy(obs_n).to(device)
        self.raw_act = torch.from_numpy(act).to(device)
        self.raw_nxt = torch.from_numpy(nxt_n).to(device)
        self.raw_size = N

    def norm_obs(self, obs: np.ndarray) -> np.ndarray:
        return ((obs.astype(np.float32) - self.obs_mean[0]) / self.obs_std[0]).astype(np.float32)

    def sample_chunks(self, batch_size: int, with_steps: bool = False):
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        if not with_steps:
            return self.obs[idx], self.act_chunk[idx], self.rew[idx], self.nxt[idx], self.disc[idx], None, None, None
        step_idx = self.starts[idx].unsqueeze(1) + self.offsets
        return (
            self.obs[idx],
            self.act_chunk[idx],
            self.rew[idx],
            self.nxt[idx],
            self.disc[idx],
            self.raw_obs[step_idx],
            self.raw_act[step_idx],
            self.raw_nxt[step_idx],
        )

    def sample_steps(self, batch_size: int):
        idx = torch.randint(0, self.raw_size, (batch_size,), device=self.device)
        return self.raw_obs[idx], self.raw_act[idx], self.raw_nxt[idx]


class OnlineReplayGPU:
    def __init__(self, cap_chunks: int, cap_steps: int, obs_dim: int, act_dim: int, H: int, device: torch.device):
        self.device = device
        self.cap_c = cap_chunks
        self.cap_s = cap_steps
        self.ptr_c = 0
        self.len_c = 0
        self.ptr_s = 0
        self.len_s = 0
        self.obs = torch.zeros((cap_chunks, obs_dim), dtype=torch.float32, device=device)
        self.act = torch.zeros((cap_chunks, H * act_dim), dtype=torch.float32, device=device)
        self.rew = torch.zeros((cap_chunks,), dtype=torch.float32, device=device)
        self.nxt = torch.zeros((cap_chunks, obs_dim), dtype=torch.float32, device=device)
        self.disc = torch.zeros((cap_chunks,), dtype=torch.float32, device=device)
        self.s_obs = torch.zeros((cap_steps, obs_dim), dtype=torch.float32, device=device)
        self.s_act = torch.zeros((cap_steps, act_dim), dtype=torch.float32, device=device)
        self.s_nxt = torch.zeros((cap_steps, obs_dim), dtype=torch.float32, device=device)

    def add_chunk(self, s: np.ndarray, a_chunk: np.ndarray, r: float, s_nxt: np.ndarray, g_eff: float) -> None:
        i = self.ptr_c
        self.obs[i] = torch.from_numpy(s).to(self.device)
        self.act[i] = torch.from_numpy(a_chunk).to(self.device)
        self.rew[i] = r
        self.nxt[i] = torch.from_numpy(s_nxt).to(self.device)
        self.disc[i] = g_eff
        self.ptr_c = (i + 1) % self.cap_c
        self.len_c = min(self.len_c + 1, self.cap_c)

    def add_step(self, s: np.ndarray, a: np.ndarray, s_nxt: np.ndarray) -> None:
        i = self.ptr_s
        self.s_obs[i] = torch.from_numpy(s).to(self.device)
        self.s_act[i] = torch.from_numpy(a).to(self.device)
        self.s_nxt[i] = torch.from_numpy(s_nxt).to(self.device)
        self.ptr_s = (i + 1) % self.cap_s
        self.len_s = min(self.len_s + 1, self.cap_s)

    def sample_chunks(self, batch_size: int):
        idx = torch.randint(0, self.len_c, (batch_size,), device=self.device)
        return self.obs[idx], self.act[idx], self.rew[idx], self.nxt[idx], self.disc[idx]

    def sample_steps(self, batch_size: int):
        idx = torch.randint(0, self.len_s, (batch_size,), device=self.device)
        return self.s_obs[idx], self.s_act[idx], self.s_nxt[idx]


# ---------------------------------------------------------------------------
# 3. Strict FP32 QC-FQL / FQL Models & H2O+ Dynamics Ratio Discriminators
# ---------------------------------------------------------------------------
def build_mlp(in_dim: int, out_dim: int, hidden: int = 512, depth: int = 4, layer_norm: bool = False) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for _ in range(depth):
        layers.append(nn.Linear(d, hidden))
        if layer_norm:
            layers.append(nn.LayerNorm(hidden))
        layers.append(nn.GELU())
        d = hidden
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


class QCFQLAgent(nn.Module):
    def __init__(self, obs_dim: int, chunk_act_dim: int, hidden: int = 512, alpha_bc: float = 30.0, lr: float = 3e-4):
        super().__init__()
        self.obs_dim = obs_dim
        self.chunk_act_dim = chunk_act_dim
        self.alpha_bc = alpha_bc
        self.q1 = build_mlp(obs_dim + chunk_act_dim, 1, hidden=hidden, depth=4, layer_norm=True)
        self.q2 = build_mlp(obs_dim + chunk_act_dim, 1, hidden=hidden, depth=4, layer_norm=True)
        self.q1_tgt = copy.deepcopy(self.q1)
        self.q2_tgt = copy.deepcopy(self.q2)
        for p in list(self.q1_tgt.parameters()) + list(self.q2_tgt.parameters()):
            p.requires_grad_(False)
        self.bc_flow = build_mlp(obs_dim + chunk_act_dim + 1, chunk_act_dim, hidden=hidden, depth=4, layer_norm=False)
        self.actor = build_mlp(obs_dim + chunk_act_dim, chunk_act_dim, hidden=hidden, depth=4, layer_norm=False)
        self._q_params = list(self.q1.parameters()) + list(self.q2.parameters())
        self._q_tgt_params = list(self.q1_tgt.parameters()) + list(self.q2_tgt.parameters())
        self._bc_params = list(self.bc_flow.parameters())
        self._pi_params = list(self.actor.parameters())
        use_fused = torch.cuda.is_available()
        self.opt_q = torch.optim.Adam(self._q_params, lr=lr, fused=use_fused)
        self.opt_bc = torch.optim.Adam(self._bc_params, lr=lr, fused=use_fused)
        self.opt_pi = torch.optim.Adam(self._pi_params, lr=lr, fused=use_fused)

    @torch.no_grad()
    def sample_bc_flow(self, obs: torch.Tensor, z: torch.Tensor, flow_steps: int = 10) -> torch.Tensor:
        x = z.clone()
        dt = 1.0 / flow_steps
        B = obs.shape[0]
        t_col = torch.empty((B, 1), dtype=torch.float32, device=obs.device)
        for k in range(flow_steps):
            t_col.fill_(k * dt)
            v = self.bc_flow(torch.cat([obs, x, t_col], dim=-1))
            x = x + dt * v
        return x.clamp(-1.0, 1.0)

    def sample_actor(self, obs: torch.Tensor, z: torch.Tensor | None = None, deterministic: bool = False) -> torch.Tensor:
        if z is None:
            if deterministic:
                z = torch.zeros((obs.shape[0], self.chunk_act_dim), dtype=torch.float32, device=obs.device)
            else:
                z = torch.randn((obs.shape[0], self.chunk_act_dim), dtype=torch.float32, device=obs.device)
        return self.actor(torch.cat([obs, z], dim=-1)).clamp(-1.0, 1.0)

    def update(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        nxt: torch.Tensor,
        disc: torch.Tensor,
        weights: torch.Tensor | None = None,
        tau: float = 0.005,
        return_metrics: bool = False,
    ) -> dict[str, float] | None:
        B = obs.shape[0]
        if weights is None:
            w = None
        else:
            w = weights

        # 1. Twin Q Critic Update
        with torch.no_grad():
            nxt_act = self.sample_actor(nxt, deterministic=False)
            nq1 = self.q1_tgt(torch.cat([nxt, nxt_act], dim=-1)).squeeze(-1)
            nq2 = self.q2_tgt(torch.cat([nxt, nxt_act], dim=-1)).squeeze(-1)
            target_q = (rew + disc * torch.minimum(nq1, nq2)).clamp(-100.0, 0.0)
        sa = torch.cat([obs, act], dim=-1)
        q1_val = self.q1(sa).squeeze(-1)
        q2_val = self.q2(sa).squeeze(-1)
        td_sq = (q1_val - target_q) ** 2 + (q2_val - target_q) ** 2
        q_loss = td_sq.mean() if w is None else (w * td_sq).mean()
        self.opt_q.zero_grad(set_to_none=True)
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(self._q_params, 10.0, foreach=True)
        self.opt_q.step()

        # 2. BC Flow Velocity Update
        z0 = torch.randn_like(act)
        t = torch.rand((B, 1), dtype=torch.float32, device=obs.device)
        x_t = (1.0 - t) * z0 + t * act
        v_pred = self.bc_flow(torch.cat([obs, x_t, t], dim=-1))
        bc_err = ((v_pred - (act - z0)) ** 2).mean(dim=-1)
        bc_loss = bc_err.mean() if w is None else (w * bc_err).mean()
        self.opt_bc.zero_grad(set_to_none=True)
        bc_loss.backward()
        torch.nn.utils.clip_grad_norm_(self._bc_params, 10.0, foreach=True)
        self.opt_bc.step()

        # 3. 1-Step Distilled Actor Update (FQL objective)
        z_pi = torch.randn_like(act)
        a_bc = self.sample_bc_flow(obs, z_pi, flow_steps=10)
        a_pi = self.sample_actor(obs, z=z_pi)
        q_pi = 0.5 * (self.q1(torch.cat([obs, a_pi], dim=-1)) + self.q2(torch.cat([obs, a_pi], dim=-1))).squeeze(-1)
        q_scale = q_pi.abs().mean().detach().clamp(min=1e-4)
        q_obj = -(q_pi / q_scale).mean()
        distill_err = ((a_pi - a_bc) ** 2).mean(dim=-1)
        pi_loss = q_obj + self.alpha_bc * (distill_err.mean() if w is None else (w * distill_err).mean())
        self.opt_pi.zero_grad(set_to_none=True)
        pi_loss.backward()
        torch.nn.utils.clip_grad_norm_(self._pi_params, 10.0, foreach=True)
        self.opt_pi.step()

        # 4. Single-kernel foreach soft target update (eliminates 36 per-tensor launches)
        with torch.no_grad():
            torch._foreach_lerp_(self._q_tgt_params, self._q_params, tau)

        if not return_metrics:
            return None
        return {"q_loss": float(q_loss.item()), "bc_loss": float(bc_loss.item()), "q_mean": float(q_pi.mean().item())}


class H2ODynamicsRatioEstimator(nn.Module):
    """H2O+ (2309.12716) / DARA 1-step dynamics ratio log P_on(s'|s,a)/P_off(s'|s,a)."""

    def __init__(self, obs_dim: int, act_dim: int, lr: float = 3e-4):
        super().__init__()
        self.d_sas = build_mlp(obs_dim + act_dim + obs_dim, 1, hidden=256, depth=3, layer_norm=True)
        self.d_sa = build_mlp(obs_dim + act_dim, 1, hidden=256, depth=3, layer_norm=True)
        self.opt = torch.optim.Adam(list(self.d_sas.parameters()) + list(self.d_sa.parameters()), lr=lr, fused=torch.cuda.is_available())

    def update(self, off_s, off_a, off_ns, on_s, on_a, on_ns) -> float:
        x_sas = torch.cat([torch.cat([off_s, off_a, off_ns], dim=-1), torch.cat([on_s, on_a, on_ns], dim=-1)], dim=0)
        x_sa = torch.cat([torch.cat([off_s, off_a], dim=-1), torch.cat([on_s, on_a], dim=-1)], dim=0)
        y = torch.cat([torch.zeros((off_s.shape[0], 1), device=off_s.device), torch.ones((on_s.shape[0], 1), device=on_s.device)], dim=0)
        logits_sas = self.d_sas(x_sas)
        logits_sa = self.d_sa(x_sa)
        loss = F.binary_cross_entropy_with_logits(logits_sas, y) + F.binary_cross_entropy_with_logits(logits_sa, y)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        with torch.no_grad():
            acc = ((torch.sigmoid(logits_sas) > 0.5).float() == y).float().mean().item()
        return float(acc)

    @torch.no_grad()
    def chunk_weights_and_ess(self, step_obs: torch.Tensor, step_act: torch.Tensor, step_nxt: torch.Tensor):
        # step_obs: (B, H, obs_dim)
        B, H, _ = step_obs.shape
        x_sas = torch.cat([step_obs, step_act, step_nxt], dim=-1).reshape(B * H, -1)
        x_sa = torch.cat([step_obs, step_act], dim=-1).reshape(B * H, -1)
        log_r1 = (self.d_sas(x_sas) - self.d_sa(x_sa)).reshape(B, H).clamp(-4.0, 4.0)
        # 1-step ESS vs H-step ESS
        w1 = torch.exp(log_r1[:, 0])
        ess1 = float(((w1.sum() ** 2) / (B * (w1 ** 2).sum().clamp(min=1e-12))).item())
        log_wH = log_r1.sum(dim=-1).clamp(-12.0, 12.0)
        wH = torch.exp(log_wH)
        essH = float(((wH.sum() ** 2) / (B * (wH ** 2).sum().clamp(min=1e-12))).item())
        # Normalize weights with mild floor so critic grads stay finite
        w_norm = (wH / wH.mean().clamp(min=1e-6)).clamp(0.05, 5.0)
        return w_norm, ess1, essH


# ---------------------------------------------------------------------------
# 4. Paired CRN Evaluation & Training Loop
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_agent(
    agent: QCFQLAgent,
    env: ShiftedOGBenchEnv,
    ds: ChunkDatasetGPU,
    eval_seeds: list[int],
    H: int,
    act_dim: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    agent.eval()
    episodes: list[dict[str, Any]] = []
    for ep_seed in eval_seeds:
        obs, _ = env.reset(seed=int(ep_seed))
        done = False
        ep_ret = 0.0
        steps = 0
        success = False
        while not done and steps < env._max_episode_steps:
            obs_t = torch.from_numpy(ds.norm_obs(obs)).unsqueeze(0).to(device)
            a_chunk = agent.sample_actor(obs_t, deterministic=True)[0].cpu().numpy().reshape(H, act_dim)
            for k in range(H):
                obs, r, term, trunc, info = env.step(a_chunk[k])
                ep_ret += float(r)
                steps += 1
                if info.get("success", False) or float(r) >= 0.0:
                    success = True
                if term or trunc or steps >= env._max_episode_steps:
                    done = True
                    break
        episodes.append({"seed": int(ep_seed), "task": env.env_id, "success": bool(success), "return": ep_ret, "steps": steps})
    agent.train()
    return episodes


def run_offline_pretrain(
    ds: ChunkDatasetGPU,
    H: int,
    offline_steps: int,
    batch_size: int,
    alpha_bc: float,
    seed: int,
    device: torch.device,
) -> QCFQLAgent:
    th.enforce_strict_fp32(seed=seed, deterministic=True)
    agent = QCFQLAgent(ds.obs_dim, H * ds.act_dim, hidden=512, alpha_bc=alpha_bc, lr=3e-4).to(device)
    t0 = time.time()
    for step in range(1, offline_steps + 1):
        obs, act, rew, nxt, disc, _, _, _ = ds.sample_chunks(batch_size)
        do_log = (step % 10000 == 0 or step == offline_steps)
        stats = agent.update(obs, act, rew, nxt, disc, return_metrics=do_log)
        if do_log and stats is not None:
            print(f"  [Offline H={H}] step={step}/{offline_steps} q_loss={stats['q_loss']:.4f} bc={stats['bc_loss']:.4f} q={stats['q_mean']:.2f} ({time.time()-t0:.1f}s)", flush=True)
    return agent


def run_online_finetune(
    arm_name: str,
    init_agent: QCFQLAgent,
    env_id: str,
    shift_mode: str,
    ds: ChunkDatasetGPU,
    H: int,
    online_steps: int,
    batch_size: int,
    eval_seeds: list[int],
    seed: int,
    use_h2o: bool,
    device: torch.device,
) -> dict[str, Any]:
    print(f"\n=== ARM: {arm_name} (shift={shift_mode}, H={H}, h2o={use_h2o}) ===", flush=True)
    th.enforce_strict_fp32(seed=seed + 1000, deterministic=True)
    agent = copy.deepcopy(init_agent).to(device)
    env = ShiftedOGBenchEnv(env_id, shift_mode=shift_mode)
    eval_env = ShiftedOGBenchEnv(env_id, shift_mode=shift_mode)
    replay = OnlineReplayGPU(cap_chunks=100000, cap_steps=150000, obs_dim=ds.obs_dim, act_dim=ds.act_dim, H=H, device=device)
    h2o = H2ODynamicsRatioEstimator(ds.obs_dim, ds.act_dim).to(device) if use_h2o else None

    # Zero-shot offline eval before any online adaptation
    zs_eps = evaluate_agent(agent, eval_env, ds, eval_seeds[:20], H, ds.act_dim, device)
    zs_sr = float(np.mean([e["success"] for e in zs_eps]))
    print(f"  [{arm_name}] Zero-shot offline SR (n=20): {zs_sr*100:.1f}%", flush=True)

    t0 = time.time()
    rng = np.random.default_rng(seed + 777)
    obs, _ = env.reset(seed=int(rng.integers(0, 50000)))
    env_steps = 0
    grad_steps = 0
    next_eval = 15000
    curve: list[dict[str, Any]] = [{"online_steps": 0, "sr_20": zs_sr}]
    ess1_hist: list[float] = []
    essH_hist: list[float] = []
    disc_acc_hist: list[float] = []
    half_b = batch_size // 2

    while env_steps < online_steps:
        obs_start_n = ds.norm_obs(obs)
        with torch.no_grad():
            obs_t = torch.from_numpy(obs_start_n).unsqueeze(0).to(device)
            a_chunk_flat = agent.sample_actor(obs_t, deterministic=False)[0].cpu().numpy()
        a_chunk = a_chunk_flat.reshape(H, ds.act_dim)

        r_sum = 0.0
        cur_g = 1.0
        alive = 1.0
        executed = 0
        last_obs_n = obs_start_n
        ep_done = False
        for k in range(H):
            prev_n = ds.norm_obs(obs)
            nxt_obs, r, term, trunc, info = env.step(a_chunk[k])
            nxt_n = ds.norm_obs(nxt_obs)
            replay.add_step(prev_n, a_chunk[k], nxt_n)
            r_sum += cur_g * alive * float(r)
            cur_g *= 0.99
            if info.get("success", False) or float(r) >= 0.0:
                alive = 0.0
            last_obs_n = nxt_n
            obs = nxt_obs
            executed += 1
            env_steps += 1
            if term or trunc:
                ep_done = True
                break

        g_eff = cur_g * alive
        replay.add_chunk(obs_start_n, a_chunk_flat, r_sum, last_obs_n, g_eff)
        if ep_done:
            obs, _ = env.reset(seed=int(rng.integers(0, 50000)))

        # UTD = 1.0 gradient step per environment step (identical across H=1 and H=5)
        if replay.len_c >= half_b:
            for _ in range(executed):
                grad_steps += 1
                o_off, a_off, r_off, n_off, d_off, so_off, sa_off, sn_off = ds.sample_chunks(half_b, with_steps=(h2o is not None))
                o_on, a_on, r_on, n_on, d_on = replay.sample_chunks(half_b)
                if h2o is not None and replay.len_s >= 256:
                    if grad_steps % 10 == 0:
                        os1, oa1, ons1 = ds.sample_steps(256)
                        ns1, na1, nns1 = replay.sample_steps(256)
                        acc = h2o.update(os1, oa1, ons1, ns1, na1, nns1)
                        disc_acc_hist.append(acc)
                    w_off, ess1, essH = h2o.chunk_weights_and_ess(so_off, sa_off, sn_off)
                    if grad_steps % 200 == 0:
                        ess1_hist.append(ess1)
                        essH_hist.append(essH)
                    w_all = torch.cat([w_off, torch.ones((half_b,), dtype=torch.float32, device=device)], dim=0)
                else:
                    w_all = None

                agent.update(
                    torch.cat([o_off, o_on], dim=0),
                    torch.cat([a_off, a_on], dim=0),
                    torch.cat([r_off, r_on], dim=0),
                    torch.cat([n_off, n_on], dim=0),
                    torch.cat([d_off, d_on], dim=0),
                    weights=w_all,
                )

        if env_steps >= next_eval:
            mid_eps = evaluate_agent(agent, eval_env, ds, eval_seeds[:20], H, ds.act_dim, device)
            mid_sr = float(np.mean([e["success"] for e in mid_eps]))
            curve.append({"online_steps": int(env_steps), "sr_20": mid_sr})
            extra = ""
            if essH_hist:
                extra = f" | ESS_H1={np.mean(ess1_hist[-20:]):.3f} ESS_H5={np.mean(essH_hist[-20:]):.3f} disc_acc={np.mean(disc_acc_hist[-50:]):.3f}"
            print(f"  [{arm_name}] step={env_steps}/{online_steps} SR(n=20)={mid_sr*100:.1f}% ({time.time()-t0:.1f}s){extra}", flush=True)
            next_eval += 15000

    final_eps = evaluate_agent(agent, eval_env, ds, eval_seeds, H, ds.act_dim, device)
    final_sr = float(np.mean([e["success"] for e in final_eps]))
    print(f"  >>> [{arm_name}] FINAL PAIRED CRN SR (n={len(eval_seeds)}): {final_sr*100:.2f}% (elapsed={time.time()-t0:.1f}s)", flush=True)
    env.close()
    eval_env.close()
    return {
        "arm": arm_name,
        "shift_mode": shift_mode,
        "chunk_size": H,
        "use_h2o": use_h2o,
        "zero_shot_sr_20": zs_sr,
        "final_sr": final_sr,
        "n_eval": len(final_eps),
        "elapsed_sec": round(time.time() - t0, 2),
        "learning_curve": curve,
        "h2o_ess_diagnostics": {
            "mean_ess_ratio_H1": float(np.mean(ess1_hist)) if ess1_hist else None,
            "mean_ess_ratio_H5": float(np.mean(essH_hist)) if essH_hist else None,
            "final_ess_ratio_H1": float(np.mean(ess1_hist[-20:])) if ess1_hist else None,
            "final_ess_ratio_H5": float(np.mean(essH_hist[-20:])) if essH_hist else None,
            "mean_disc_acc": float(np.mean(disc_acc_hist)) if disc_acc_hist else None,
        },
        "episodes": final_eps,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-id", default="cube-single-play-singletask-task2-v0")
    ap.add_argument("--dataset-dir", default="/root/autodl-tmp/ogbench_data")
    ap.add_argument("--out-json", default="experiments/nv9_07_offdyn_qchunk/stage0a_results.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--offline-steps", type=int, default=100000)
    ap.add_argument("--online-steps", type=int, default=100000)
    ap.add_argument("--eval-episodes", type=int, default=60)
    ap.add_argument("--chunk-size", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--alpha-bc", type=float, default=30.0)
    args = ap.parse_args()

    fp32_info = th.enforce_strict_fp32(seed=args.seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[NV9-07 Stage-0a] device={device} gpu={torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'} fp32={fp32_info}", flush=True)

    # Hard Assertion 1: Zero t=0 leakage across nominal vs shifted_phys
    env_nom = ShiftedOGBenchEnv(args.env_id, shift_mode="nominal")
    env_sh = ShiftedOGBenchEnv(args.env_id, shift_mode="shifted_phys")
    obs0_nom, _ = env_nom.reset(seed=42)
    obs0_sh, _ = env_sh.reset(seed=42)
    t0_report = th.assert_zero_t0_leakage({"nominal": obs0_nom, "shifted_phys": obs0_sh}, atol=1e-6)
    print(f"[Assertion 1 PASS] t=0 leakage report: {t0_report}", flush=True)

    # Hard Assertion 2: Arm parity across all 4 arms
    obs_dim = int(env_nom.observation_space.shape[0])
    act_dim = int(env_nom.action_space.shape[0])
    max_steps = int(env_nom._max_episode_steps)
    arm_configs = {
        k: {"action_dim": act_dim, "obs_dim": obs_dim, "max_steps": max_steps, "action_limit": 1.0, "control_hz": 20.0}
        for k in ["Oracle_Nominal_QCFQL_H5", "Steelman_QCFQL_H5_Shifted", "Steelman_FQL_H1_Shifted", "Veto1_QCFQL_H2O_Reweight_Shifted"]
    }
    parity_report = th.assert_arm_parity(arm_configs)
    print(f"[Assertion 2 PASS] arm parity: {parity_report}", flush=True)
    env_nom.close()
    env_sh.close()

    # Load offline dataset once (free raw numpy immediately to keep RAM lean on Colab 12GB)
    import gc
    _, train_ds, _ = ogbench.make_env_and_datasets(args.env_id, dataset_dir=args.dataset_dir, compact_dataset=False)
    ds_h5 = ChunkDatasetGPU(train_ds, chunk_size=args.chunk_size, discount=0.99, device=device)
    ds_h1 = ChunkDatasetGPU(train_ds, chunk_size=1, discount=0.99, device=device)
    del train_ds
    gc.collect()

    eval_seeds = [100000 + i for i in range(args.eval_episodes)]
    t_total = time.time()

    # Shared offline pretrain for H=5 (eliminates init variance across nominal/shifted/H2O+ arms)
    agent_h5_init = run_offline_pretrain(ds_h5, args.chunk_size, args.offline_steps, args.batch_size, args.alpha_bc, args.seed, device)
    agent_h1_init = run_offline_pretrain(ds_h1, 1, args.offline_steps, args.batch_size, args.alpha_bc, args.seed, device)

    res_oracle = run_online_finetune("Oracle_Nominal_QCFQL_H5", agent_h5_init, args.env_id, "nominal", ds_h5, args.chunk_size, args.online_steps, args.batch_size, eval_seeds, args.seed, False, device)
    res_qcfql_sh = run_online_finetune("Steelman_QCFQL_H5_Shifted", agent_h5_init, args.env_id, "shifted_phys", ds_h5, args.chunk_size, args.online_steps, args.batch_size, eval_seeds, args.seed, False, device)
    res_fql_h1 = run_online_finetune("Steelman_FQL_H1_Shifted", agent_h1_init, args.env_id, "shifted_phys", ds_h1, 1, args.online_steps, args.batch_size, eval_seeds, args.seed, False, device)
    res_h2o = run_online_finetune("Veto1_QCFQL_H2O_Reweight_Shifted", agent_h5_init, args.env_id, "shifted_phys", ds_h5, args.chunk_size, args.online_steps, args.batch_size, eval_seeds, args.seed, True, device)

    arms = {
        "Oracle_Nominal_QCFQL_H5": res_oracle,
        "Steelman_QCFQL_H5_Shifted": res_qcfql_sh,
        "Steelman_FQL_H1_Shifted": res_fql_h1,
        "Veto1_QCFQL_H2O_Reweight_Shifted": res_h2o,
    }
    baseline_srs = {
        "Steelman_QCFQL_H5_Shifted": res_qcfql_sh["final_sr"],
        "Steelman_FQL_H1_Shifted": res_fql_h1["final_sr"],
        "Veto1_QCFQL_H2O_Reweight_Shifted": res_h2o["final_sr"],
    }
    gate0 = th.evaluate_gate0_probe(
        oracle_or_nominal_sr=res_oracle["final_sr"],
        baseline_srs=baseline_srs,
        probe_seeds=[args.seed],
        tier1_holdout_seeds=[101, 202, 303],
        min_solvable_sr=0.60,
        min_headroom_sr=0.15,
    )
    mcnemar_vs_oracle = {
        k: th.exact_mcnemar_test([e["success"] for e in res_oracle["episodes"]], [e["success"] for e in arms[k]["episodes"]])
        for k in baseline_srs
    }
    payload = {
        "idea_id": "NV9-07",
        "stage": "stage0a",
        "env_id": args.env_id,
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "fp32_policy": fp32_info,
        "t0_leakage_check": t0_report,
        "arm_parity_check": parity_report,
        "config": vars(args),
        "total_elapsed_sec": round(time.time() - t_total, 2),
        "gate0_verdict": gate0,
        "mcnemar_oracle_vs_shifted": mcnemar_vs_oracle,
        "eval": {"arms": arms},
    }
    out_path = th.atomic_write_json_no_bom(args.out_json, payload)
    print("\n================ NV9-07 STAGE-0A SUMMARY ================", flush=True)
    for k, v in arms.items():
        print(f"  {k:34s}: SR={v['final_sr']*100:6.2f}% (0-shot={v['zero_shot_sr_20']*100:5.1f}%)", flush=True)
    print(f"  GATE-0 VERDICT: {gate0}", flush=True)
    print(f"  SAVED: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
