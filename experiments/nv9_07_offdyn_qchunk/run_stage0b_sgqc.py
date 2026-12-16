#!/usr/bin/env python3
"""NV9-07 Stage-0b Probe: Subgoal-Space Q-Chunking (SGQC) vs Steelman DQC+RH+H2O+TunedAlpha & Ablations.

All 4 arms run on identical real MuJoCo physical shift (`shifted_phys`), strict FP32,
same physical GPU, paired CRN n=60, zero t=0 leakage, UTD=1.0:
  1. Ours_SGQC                      : Subgoal-Space Q-Chunking Q(s, dg_H) + Reward-Free Online Hindsight
                                      Closed-Loop Tracker + Subgoal-Reachability Critic Reweighting.
  2. Ablation_SGQC_NoReachWeight    : SGQC without subgoal reachability reweighting (HIQL-style naive subgoal Q).
  3. Ablation_SGQC_NoOnlineLowAdapt : SGQC with frozen offline tracker (no reward-free online hindsight adapt).
  4. Steelman_DQC_RH_H2O_TunedAlpha : Action-space Q-Chunking (H=5) + Receding-Horizon closed-loop execution
                                      (h_exec=1) + H2O+ reweighting + annealed alpha_bc (30 -> 2).
"""
from __future__ import annotations

import argparse
import copy
import gc
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import ogbench
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
for _cand in [_HERE.parent / "common", _HERE]:
    if (_cand / "tier1_harness.py").exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
import tier1_harness as th  # noqa: E402
from run_stage0a_probe import (  # noqa: E402
    ChunkDatasetGPU,
    H2ODynamicsRatioEstimator,
    OnlineReplayGPU,
    QCFQLAgent,
    ShiftedOGBenchEnv,
    build_mlp,
)


# ---------------------------------------------------------------------------
# 1. Subgoal-Space Offline Dataset & Online Trajectory Hindsight Buffer
# ---------------------------------------------------------------------------
class SubgoalDatasetGPU:
    """Extends ChunkDatasetGPU with normalized H-step endpoint state displacement dg_H."""

    def __init__(self, base_ds: ChunkDatasetGPU, device: torch.device):
        self.base = base_ds
        self.device = device
        self.H = base_ds.H
        self.obs_dim = base_ds.obs_dim
        self.act_dim = base_ds.act_dim
        self.size = base_ds.size

        raw_dg = base_ds.nxt - base_ds.obs  # (M, obs_dim) in normalized obs space
        self.dg_std = raw_dg.std(dim=0, keepdim=True).clamp(min=0.05)  # (1, obs_dim)
        self.dg = (raw_dg / self.dg_std).clamp(-4.0, 4.0)
        # Keep episode-boundary mask on raw timeline for hindsight sampling
        self.starts = base_ds.starts
        self.raw_obs = base_ds.raw_obs
        self.raw_act = base_ds.raw_act
        self.raw_nxt = base_ds.raw_nxt

    def norm_obs(self, obs: np.ndarray) -> np.ndarray:
        return self.base.norm_obs(obs)

    def scale_dg(self, delta_obs_norm: torch.Tensor) -> torch.Tensor:
        return (delta_obs_norm / self.dg_std).clamp(-4.0, 4.0)

    def unscale_dg(self, dg_scaled: torch.Tensor) -> torch.Tensor:
        return dg_scaled * self.dg_std

    def sample_subgoal_chunks(self, batch_size: int):
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return self.base.obs[idx], self.dg[idx], self.base.rew[idx], self.base.nxt[idx], self.base.disc[idx]

    def sample_hindsight_tracker_batch(self, batch_size: int):
        """Sample valid (s_t, dg_rem=(s_{t+k}-s_t)/std, k/H) -> a_t from offline trajectories."""
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        s0_idx = self.starts[idx]
        # Random sub-step offset j in [0, H-1] and horizon k in [1, H-j]
        j = torch.randint(0, self.H, (batch_size,), device=self.device)
        max_k = self.H - j
        k = (torch.rand((batch_size,), device=self.device) * max_k.float()).long().clamp(min=0) + 1
        k = torch.minimum(k, max_k)
        cur_idx = s0_idx + j
        end_idx = cur_idx + k - 1  # strictly <= s0_idx + H - 1 < N, exact transition endpoint
        s_cur = self.raw_obs[cur_idx]
        s_goal = self.raw_nxt[end_idx]
        a_cur = self.raw_act[cur_idx]
        dg_rem = self.scale_dg(s_goal - s_cur)
        tau_rem = (k.float() / float(self.H)).unsqueeze(-1)
        return s_cur, dg_rem, tau_rem, a_cur


class OnlineSubgoalReplayGPU:
    """Stores online high-level subgoal chunks, reachability errors, and step trajectories for hindsight tracking."""

    def __init__(self, cap_chunks: int, cap_steps: int, obs_dim: int, act_dim: int, H: int, device: torch.device):
        self.device = device
        self.cap_c = cap_chunks
        self.cap_s = cap_steps
        self.H = H
        self.ptr_c = 0
        self.len_c = 0
        self.obs = torch.zeros((cap_chunks, obs_dim), dtype=torch.float32, device=device)
        self.dg = torch.zeros((cap_chunks, obs_dim), dtype=torch.float32, device=device)
        self.dg_cmd = torch.zeros((cap_chunks, obs_dim), dtype=torch.float32, device=device)
        self.reach_err = torch.zeros((cap_chunks,), dtype=torch.float32, device=device)
        self.rew = torch.zeros((cap_chunks,), dtype=torch.float32, device=device)
        self.nxt = torch.zeros((cap_chunks, obs_dim), dtype=torch.float32, device=device)
        self.disc = torch.zeros((cap_chunks,), dtype=torch.float32, device=device)

        # Ring buffer of contiguous online trajectories (ep_id prevents cross-episode hindsight pairing)
        self.ptr_s = 0
        self.len_s = 0
        self.s_obs = torch.zeros((cap_steps, obs_dim), dtype=torch.float32, device=device)
        self.s_act = torch.zeros((cap_steps, act_dim), dtype=torch.float32, device=device)
        self.s_nxt = torch.zeros((cap_steps, obs_dim), dtype=torch.float32, device=device)
        self.s_ep = torch.full((cap_steps,), -1, dtype=torch.int64, device=device)

    def add_chunk(self, s: np.ndarray, dg_achieved: np.ndarray, dg_cmd: np.ndarray, reach_err: float, r: float, s_nxt: np.ndarray, g_eff: float) -> None:
        i = self.ptr_c
        self.obs[i] = torch.from_numpy(s).to(self.device)
        self.dg[i] = torch.from_numpy(dg_achieved).to(self.device)
        self.dg_cmd[i] = torch.from_numpy(dg_cmd).to(self.device)
        self.reach_err[i] = reach_err
        self.rew[i] = r
        self.nxt[i] = torch.from_numpy(s_nxt).to(self.device)
        self.disc[i] = g_eff
        self.ptr_c = (i + 1) % self.cap_c
        self.len_c = min(self.len_c + 1, self.cap_c)

    def add_step(self, s: np.ndarray, a: np.ndarray, s_nxt: np.ndarray, ep_id: int) -> None:
        i = self.ptr_s
        self.s_obs[i] = torch.from_numpy(s).to(self.device)
        self.s_act[i] = torch.from_numpy(a).to(self.device)
        self.s_nxt[i] = torch.from_numpy(s_nxt).to(self.device)
        self.s_ep[i] = ep_id
        self.ptr_s = (i + 1) % self.cap_s
        self.len_s = min(self.len_s + 1, self.cap_s)

    def sample_chunks(self, batch_size: int):
        idx = torch.randint(0, self.len_c, (batch_size,), device=self.device)
        return self.obs[idx], self.dg[idx], self.rew[idx], self.nxt[idx], self.disc[idx]

    def sample_reach_pairs(self, batch_size: int):
        idx = torch.randint(0, self.len_c, (batch_size,), device=self.device)
        return self.obs[idx], self.dg_cmd[idx], self.reach_err[idx]

    def sample_hindsight_batch(self, batch_size: int, dg_std: torch.Tensor):
        """Reward-free online hindsight sampling: (s_t, (s_{t+k}-s_t)/std, k/H) -> a_t."""
        max_start = max(1, self.len_s - self.H)
        idx = torch.randint(0, max_start, (batch_size,), device=self.device)
        k = torch.randint(1, self.H + 1, (batch_size,), device=self.device)
        end_idx = (idx + k - 1).clamp(max=self.len_s - 1)
        # If episode boundary crossed, fall back to k=1 (always valid inside step transition)
        same_ep = (self.s_ep[idx] == self.s_ep[end_idx]) & (self.s_ep[idx] >= 0)
        k_eff = torch.where(same_ep, k, torch.ones_like(k))
        end_eff = torch.where(same_ep, end_idx, idx)
        s_cur = self.s_obs[idx]
        s_goal = self.s_nxt[end_eff]
        a_cur = self.s_act[idx]
        dg_rem = ((s_goal - s_cur) / dg_std).clamp(-4.0, 4.0)
        tau_rem = (k_eff.float() / float(self.H)).unsqueeze(-1)
        return s_cur, dg_rem, tau_rem, a_cur


# ---------------------------------------------------------------------------
# 2. High-Level Subgoal Q-Chunking + Low-Level Tracker + Reachability Predictor
# ---------------------------------------------------------------------------
class HighLevelSubgoalAgent(nn.Module):
    """Q-Chunking reparameterized in H-step endpoint state displacement space dg_H in [-4, 4]."""

    def __init__(self, obs_dim: int, dg_dim: int, hidden: int = 512, alpha_bc: float = 30.0, lr: float = 3e-4):
        super().__init__()
        self.obs_dim = obs_dim
        self.dg_dim = dg_dim
        self.alpha_bc = alpha_bc
        self.q1 = build_mlp(obs_dim + dg_dim, 1, hidden=hidden, depth=4, layer_norm=True)
        self.q2 = build_mlp(obs_dim + dg_dim, 1, hidden=hidden, depth=4, layer_norm=True)
        self.q1_tgt = copy.deepcopy(self.q1)
        self.q2_tgt = copy.deepcopy(self.q2)
        for p in list(self.q1_tgt.parameters()) + list(self.q2_tgt.parameters()):
            p.requires_grad_(False)
        self.bc_flow = build_mlp(obs_dim + dg_dim + 1, dg_dim, hidden=hidden, depth=4, layer_norm=False)
        self.actor = build_mlp(obs_dim + dg_dim, dg_dim, hidden=hidden, depth=4, layer_norm=False)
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
        t_col = torch.empty((obs.shape[0], 1), dtype=torch.float32, device=obs.device)
        for k in range(flow_steps):
            t_col.fill_(k * dt)
            x = x + dt * self.bc_flow(torch.cat([obs, x, t_col], dim=-1))
        return x.clamp(-4.0, 4.0)

    def sample_subgoal(self, obs: torch.Tensor, z: torch.Tensor | None = None, deterministic: bool = False) -> torch.Tensor:
        if z is None:
            z = torch.zeros((obs.shape[0], self.dg_dim), dtype=torch.float32, device=obs.device) if deterministic else torch.randn((obs.shape[0], self.dg_dim), dtype=torch.float32, device=obs.device)
        return self.actor(torch.cat([obs, z], dim=-1)).clamp(-4.0, 4.0)

    def update(self, obs, dg, rew, nxt, disc, weights=None, bc_obs=None, bc_dg=None, bc_weights=None, tau: float = 0.005, return_metrics: bool = False):
        B = obs.shape[0]
        w = weights
        with torch.no_grad():
            nxt_dg = self.sample_subgoal(nxt, deterministic=False)
            nq1 = self.q1_tgt(torch.cat([nxt, nxt_dg], dim=-1)).squeeze(-1)
            nq2 = self.q2_tgt(torch.cat([nxt, nxt_dg], dim=-1)).squeeze(-1)
            target_q = (rew + disc * torch.minimum(nq1, nq2)).clamp(-100.0, 0.0)
        sd = torch.cat([obs, dg], dim=-1)
        td_sq = (self.q1(sd).squeeze(-1) - target_q) ** 2 + (self.q2(sd).squeeze(-1) - target_q) ** 2
        q_loss = td_sq.mean() if w is None else (w * td_sq).mean()
        self.opt_q.zero_grad(set_to_none=True)
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(self._q_params, 10.0, foreach=True)
        self.opt_q.step()

        # Train BC flow only on clean (offline reachability-reweighted) prior when bc_obs is provided
        b_obs = obs if bc_obs is None else bc_obs
        b_dg = dg if bc_dg is None else bc_dg
        b_w = w if bc_obs is None else bc_weights
        z0 = torch.randn_like(b_dg)
        t = torch.rand((b_obs.shape[0], 1), dtype=torch.float32, device=obs.device)
        v_pred = self.bc_flow(torch.cat([b_obs, (1.0 - t) * z0 + t * b_dg, t], dim=-1))
        bc_err = ((v_pred - (b_dg - z0)) ** 2).mean(dim=-1)
        bc_loss = bc_err.mean() if b_w is None else (b_w * bc_err).mean()
        self.opt_bc.zero_grad(set_to_none=True)
        bc_loss.backward()
        torch.nn.utils.clip_grad_norm_(self._bc_params, 10.0, foreach=True)
        self.opt_bc.step()

        z_pi = torch.randn_like(dg)
        dg_bc = self.sample_bc_flow(obs, z_pi, flow_steps=10)
        dg_pi = self.sample_subgoal(obs, z=z_pi)
        q_pi = 0.5 * (self.q1(torch.cat([obs, dg_pi], dim=-1)) + self.q2(torch.cat([obs, dg_pi], dim=-1))).squeeze(-1)
        q_scale = q_pi.abs().mean().detach().clamp(min=1e-4)
        distill_err = ((dg_pi - dg_bc) ** 2).mean(dim=-1)
        pi_loss = -(q_pi / q_scale).mean() + self.alpha_bc * (distill_err.mean() if w is None else (w * distill_err).mean())
        self.opt_pi.zero_grad(set_to_none=True)
        pi_loss.backward()
        torch.nn.utils.clip_grad_norm_(self._pi_params, 10.0, foreach=True)
        self.opt_pi.step()

        with torch.no_grad():
            torch._foreach_lerp_(self._q_tgt_params, self._q_params, tau)
        if not return_metrics:
            return None
        return {"q_loss": float(q_loss.item()), "bc_loss": float(bc_loss.item()), "q_mean": float(q_pi.mean().item())}


class LowLevelHindsightTracker(nn.Module):
    """Closed-loop intra-chunk tracker: (s_cur, dg_rem, tau_rem) -> a_t in [-1, 1]."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 384, lr: float = 3e-4):
        super().__init__()
        self.net = build_mlp(obs_dim + obs_dim + 1, act_dim, hidden=hidden, depth=4, layer_norm=True)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr, fused=torch.cuda.is_available())

    def forward(self, s_cur: torch.Tensor, dg_rem: torch.Tensor, tau_rem: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(torch.cat([s_cur, dg_rem, tau_rem], dim=-1)))

    def update(self, s_cur: torch.Tensor, dg_rem: torch.Tensor, tau_rem: torch.Tensor, a_tgt: torch.Tensor, return_metric: bool = False) -> float | None:
        a_pred = self.forward(s_cur, dg_rem, tau_rem)
        loss = F.smooth_l1_loss(a_pred, a_tgt)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 10.0, foreach=True)
        self.opt.step()
        return float(loss.item()) if return_metric else None


class SubgoalReachabilityEstimator(nn.Module):
    """Predicts scale-invariant relative tracking residual rho(s, dg) = ||dg_ach - dg_cmd||^2 / (||dg_cmd||^2 + eps).

    Eliminates the zero-displacement bias of absolute MSE while preserving high ESS vs action-space H2O+.
    """

    def __init__(self, obs_dim: int, dg_dim: int, beta: float = 1.5, lr: float = 3e-4):
        super().__init__()
        self.beta = beta
        self.net = build_mlp(obs_dim + dg_dim, 1, hidden=256, depth=3, layer_norm=True)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr, fused=torch.cuda.is_available())
        self.ema_baseline = 0.35

    def update(self, obs: torch.Tensor, dg_cmd: torch.Tensor, rel_err_tgt: torch.Tensor) -> float:
        pred = F.softplus(self.net(torch.cat([obs, dg_cmd], dim=-1))).squeeze(-1)
        loss = F.smooth_l1_loss(pred, rel_err_tgt)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        self.ema_baseline = 0.95 * self.ema_baseline + 0.05 * float(rel_err_tgt.median().item())
        return float(loss.detach())

    @torch.no_grad()
    def subgoal_weights_and_ess(self, obs: torch.Tensor, dg_off: torch.Tensor):
        B = obs.shape[0]
        pred_err = F.softplus(self.net(torch.cat([obs, dg_off], dim=-1))).squeeze(-1)
        excess = (pred_err - self.ema_baseline).clamp(min=0.0, max=4.0)
        w = torch.exp(-self.beta * excess)
        ess = float(((w.sum() ** 2) / (B * (w ** 2).sum().clamp(min=1e-12))).item())
        w_norm = (w / w.mean().clamp(min=1e-6)).clamp(0.20, 2.0)
        return w_norm, ess


# ---------------------------------------------------------------------------
# 3. Evaluation & Training Runners
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_sgqc(high: HighLevelSubgoalAgent, low: LowLevelHindsightTracker, env: ShiftedOGBenchEnv, sg_ds: SubgoalDatasetGPU, eval_seeds: list[int], H: int, device: torch.device):
    high.eval(); low.eval()
    episodes: list[dict[str, Any]] = []
    for ep_seed in eval_seeds:
        obs, _ = env.reset(seed=int(ep_seed))
        done = False; ep_ret = 0.0; steps = 0; success = False
        while not done and steps < env._max_episode_steps:
            obs_n = sg_ds.norm_obs(obs)
            obs_t = torch.from_numpy(obs_n).unsqueeze(0).to(device)
            dg_cmd = high.sample_subgoal(obs_t, deterministic=True)
            s_goal = obs_t + sg_ds.unscale_dg(dg_cmd)
            for k in range(H):
                cur_t = torch.from_numpy(sg_ds.norm_obs(obs)).unsqueeze(0).to(device)
                dg_rem = sg_ds.scale_dg(s_goal - cur_t)
                tau_rem = torch.full((1, 1), float(H - k) / float(H), dtype=torch.float32, device=device)
                act = low(cur_t, dg_rem, tau_rem)[0].cpu().numpy()
                obs, r, term, trunc, info = env.step(act)
                ep_ret += float(r); steps += 1
                if info.get("success", False) or float(r) >= 0.0:
                    success = True
                if term or trunc or steps >= env._max_episode_steps:
                    done = True
                    break
        episodes.append({"seed": int(ep_seed), "task": env.env_id, "success": bool(success), "return": ep_ret, "steps": steps})
    high.train(); low.train()
    return episodes


@torch.no_grad()
def evaluate_dqc_rh(agent: QCFQLAgent, env: ShiftedOGBenchEnv, ds: ChunkDatasetGPU, eval_seeds: list[int], H: int, act_dim: int, device: torch.device):
    """Receding-Horizon closed-loop execution (h_exec=1): replan H-step chunk every step, execute first action."""
    agent.eval()
    episodes: list[dict[str, Any]] = []
    for ep_seed in eval_seeds:
        obs, _ = env.reset(seed=int(ep_seed))
        done = False; ep_ret = 0.0; steps = 0; success = False
        while not done and steps < env._max_episode_steps:
            obs_t = torch.from_numpy(ds.norm_obs(obs)).unsqueeze(0).to(device)
            a0 = agent.sample_actor(obs_t, deterministic=True)[0, :act_dim].cpu().numpy()
            obs, r, term, trunc, info = env.step(a0)
            ep_ret += float(r); steps += 1
            if info.get("success", False) or float(r) >= 0.0:
                success = True
            if term or trunc or steps >= env._max_episode_steps:
                done = True
        episodes.append({"seed": int(ep_seed), "task": env.env_id, "success": bool(success), "return": ep_ret, "steps": steps})
    agent.train()
    return episodes


def pretrain_sgqc_offline(sg_ds: SubgoalDatasetGPU, offline_steps: int, batch_size: int, alpha_bc: float, seed: int, device: torch.device):
    th.enforce_strict_fp32(seed=seed, deterministic=True)
    high = HighLevelSubgoalAgent(sg_ds.obs_dim, sg_ds.obs_dim, hidden=512, alpha_bc=alpha_bc, lr=3e-4).to(device)
    low = LowLevelHindsightTracker(sg_ds.obs_dim, sg_ds.act_dim, hidden=384, lr=3e-4).to(device)
    t0 = time.time()
    for step in range(1, offline_steps + 1):
        obs, dg, rew, nxt, disc = sg_ds.sample_subgoal_chunks(batch_size)
        do_log = (step % 10000 == 0 or step == offline_steps)
        st = high.update(obs, dg, rew, nxt, disc, return_metrics=do_log)
        s_cur, dg_rem, tau_rem, a_tgt = sg_ds.sample_hindsight_tracker_batch(batch_size)
        low_loss = low.update(s_cur, dg_rem, tau_rem, a_tgt, return_metric=do_log)
        if do_log and st is not None:
            print(f"  [Offline SGQC H={sg_ds.H}] step={step}/{offline_steps} q_loss={st['q_loss']:.3f} bc={st['bc_loss']:.3f} q={st['q_mean']:.2f} low_l1={low_loss:.4f} ({time.time()-t0:.1f}s)", flush=True)
    return high, low


def run_sgqc_arm(
    arm_name: str,
    init_high: HighLevelSubgoalAgent,
    init_low: LowLevelHindsightTracker,
    env_id: str,
    shift_mode: str,
    sg_ds: SubgoalDatasetGPU,
    H: int,
    online_steps: int,
    batch_size: int,
    eval_seeds: list[int],
    seed: int,
    use_reach_weight: bool,
    adapt_low_online: bool,
    device: torch.device,
) -> dict[str, Any]:
    print(f"\n=== ARM: {arm_name} (shift={shift_mode}, reach_w={use_reach_weight}, low_adapt={adapt_low_online}) ===", flush=True)
    th.enforce_strict_fp32(seed=seed + 2000, deterministic=True)
    high = copy.deepcopy(init_high).to(device)
    low = copy.deepcopy(init_low).to(device)
    # Lower online LR on tracker to prevent catastrophic forgetting while adapting smoothly to shifted physics
    for g in low.opt.param_groups:
        g["lr"] = 1e-4
    reach_est = SubgoalReachabilityEstimator(sg_ds.obs_dim, sg_ds.obs_dim, beta=1.5).to(device) if use_reach_weight else None
    env = ShiftedOGBenchEnv(env_id, shift_mode=shift_mode)
    eval_env = ShiftedOGBenchEnv(env_id, shift_mode=shift_mode)
    replay = OnlineSubgoalReplayGPU(100000, 150000, sg_ds.obs_dim, sg_ds.act_dim, H, device)

    zs_eps = evaluate_sgqc(high, low, eval_env, sg_ds, eval_seeds[:20], H, device)
    zs_sr = float(np.mean([e["success"] for e in zs_eps]))
    print(f"  [{arm_name}] Zero-shot offline SR (n=20): {zs_sr*100:.1f}%", flush=True)

    t0 = time.time()
    rng = np.random.default_rng(seed + 888)
    obs, _ = env.reset(seed=int(rng.integers(0, 50000)))
    ep_id = 0; env_steps = 0; grad_steps = 0; next_eval = 10000
    low_warmup_steps = 6000
    curve = [{"online_steps": 0, "sr_20": zs_sr}]
    ess_hist: list[float] = []
    reach_err_hist: list[float] = []
    half_b = batch_size // 2

    while env_steps < online_steps:
        obs_start_n = sg_ds.norm_obs(obs)
        obs_start_t = torch.from_numpy(obs_start_n).unsqueeze(0).to(device)
        with torch.no_grad():
            dg_cmd_t = high.sample_subgoal(obs_start_t, deterministic=False)
            s_goal_t = obs_start_t + sg_ds.unscale_dg(dg_cmd_t)
        dg_cmd_np = dg_cmd_t[0].cpu().numpy()

        # Excite shifted dynamics during warmup, then low-noise closed-loop tracking
        noise_std = 0.20 if env_steps < low_warmup_steps else 0.03
        r_sum = 0.0; cur_g = 1.0; alive = 1.0; executed = 0; last_obs_n = obs_start_n; ep_done = False
        for k in range(H):
            prev_n = sg_ds.norm_obs(obs)
            cur_t = torch.from_numpy(prev_n).unsqueeze(0).to(device)
            with torch.no_grad():
                dg_rem = sg_ds.scale_dg(s_goal_t - cur_t)
                tau_rem = torch.full((1, 1), float(H - k) / float(H), dtype=torch.float32, device=device)
                act = low(cur_t, dg_rem, tau_rem)[0].cpu().numpy()
            act = np.clip(act + rng.normal(0.0, noise_std, size=act.shape).astype(np.float32), -1.0, 1.0)
            nxt_obs, r, term, trunc, info = env.step(act)
            nxt_n = sg_ds.norm_obs(nxt_obs)
            replay.add_step(prev_n, act, nxt_n, ep_id)
            r_sum += cur_g * alive * float(r)
            cur_g *= 0.99
            if info.get("success", False) or float(r) >= 0.0:
                alive = 0.0
            last_obs_n = nxt_n; obs = nxt_obs; executed += 1; env_steps += 1
            if term or trunc:
                ep_done = True
                break

        dg_std_np = sg_ds.dg_std[0].cpu().numpy()
        dg_achieved = np.clip((last_obs_n - obs_start_n) / dg_std_np, -4.0, 4.0).astype(np.float32)
        # Scale-invariant relative tracking residual (eliminates zero-displacement bias)
        num = float(np.sum((dg_achieved - dg_cmd_np) ** 2))
        den = float(np.sum(dg_cmd_np ** 2)) + 0.25 * float(sg_ds.obs_dim)
        rel_reach_err = num / den
        reach_err_hist.append(rel_reach_err)
        replay.add_chunk(obs_start_n, dg_achieved, dg_cmd_np, rel_reach_err, r_sum, last_obs_n, cur_g * alive)
        if ep_done:
            ep_id += 1
            obs, _ = env.reset(seed=int(rng.integers(0, 50000)))

        # Phase 1 & Continuous: Reward-free online hindsight low-level tracking with 10% offline anchor against forgetting
        if adapt_low_online and replay.len_s >= 512:
            b_on = int(batch_size * 0.90)
            b_off = batch_size - b_on
            for _ in range(executed):
                sc1, dg1, tr1, at1 = replay.sample_hindsight_batch(b_on, sg_ds.dg_std)
                sc2, dg2, tr2, at2 = sg_ds.sample_hindsight_tracker_batch(b_off)
                low.update(torch.cat([sc1, sc2], 0), torch.cat([dg1, dg2], 0), torch.cat([tr1, tr2], 0), torch.cat([at1, at2], 0))

        # Phase 2 (Two-Timescale): Unfreeze high-level Q-chunking after tracker aligns; protect bc_flow from failed early rollouts
        if env_steps >= low_warmup_steps and replay.len_c >= half_b:
            for _ in range(executed):
                grad_steps += 1
                o_off, g_off, r_off, n_off, d_off = sg_ds.sample_subgoal_chunks(half_b)
                o_on, g_on, r_on, n_on, d_on = replay.sample_chunks(half_b)
                if reach_est is not None:
                    if grad_steps % 5 == 0:
                        ro, rg, re = replay.sample_reach_pairs(256)
                        reach_est.update(ro, rg, re)
                    w_off, ess_sg = reach_est.subgoal_weights_and_ess(o_off, g_off)
                    if grad_steps % 200 == 0:
                        ess_hist.append(ess_sg)
                    w_all = torch.cat([w_off, torch.ones((half_b,), dtype=torch.float32, device=device)], dim=0)
                    bc_w = w_off
                else:
                    w_all = None
                    bc_w = None
                high.update(
                    torch.cat([o_off, o_on], dim=0),
                    torch.cat([g_off, g_on], dim=0),
                    torch.cat([r_off, r_on], dim=0),
                    torch.cat([n_off, n_on], dim=0),
                    torch.cat([d_off, d_on], dim=0),
                    weights=w_all,
                    bc_obs=o_off,
                    bc_dg=g_off,
                    bc_weights=bc_w,
                )

        if env_steps >= next_eval:
            mid_eps = evaluate_sgqc(high, low, eval_env, sg_ds, eval_seeds[:20], H, device)
            mid_sr = float(np.mean([e["success"] for e in mid_eps]))
            curve.append({"online_steps": int(env_steps), "sr_20": mid_sr})
            ess_str = f" | ESS_sg={np.mean(ess_hist[-20:]):.3f}" if ess_hist else ""
            print(f"  [{arm_name}] step={env_steps}/{online_steps} SR(n=20)={mid_sr*100:.1f}% reach_mse={np.mean(reach_err_hist[-200:]):.3f}{ess_str} ({time.time()-t0:.1f}s)", flush=True)
            next_eval += 10000

    final_eps = evaluate_sgqc(high, low, eval_env, sg_ds, eval_seeds, H, device)
    final_sr = float(np.mean([e["success"] for e in final_eps]))
    print(f"  >>> [{arm_name}] FINAL PAIRED CRN SR (n={len(eval_seeds)}): {final_sr*100:.2f}% (elapsed={time.time()-t0:.1f}s)", flush=True)
    env.close(); eval_env.close()
    return {
        "arm": arm_name,
        "final_sr": final_sr,
        "zero_shot_sr_20": zs_sr,
        "n_eval": len(final_eps),
        "elapsed_sec": round(time.time() - t0, 2),
        "learning_curve": curve,
        "subgoal_ess_mean": float(np.mean(ess_hist)) if ess_hist else None,
        "subgoal_ess_final": float(np.mean(ess_hist[-20:])) if ess_hist else None,
        "final_reach_mse": float(np.mean(reach_err_hist[-500:])) if reach_err_hist else None,
        "episodes": final_eps,
    }


def run_dqc_rh_h2o_steelman(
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
    device: torch.device,
) -> dict[str, Any]:
    """Steelman: Receding-Horizon closed-loop execution (h_exec=1) + H2O+ reweighting + annealed alpha_bc (30->2)."""
    print(f"\n=== ARM: {arm_name} (shift={shift_mode}, RH h_exec=1 + H2O+ + alpha 30->2) ===", flush=True)
    th.enforce_strict_fp32(seed=seed + 3000, deterministic=True)
    agent = copy.deepcopy(init_agent).to(device)
    h2o = H2ODynamicsRatioEstimator(ds.obs_dim, ds.act_dim).to(device)
    env = ShiftedOGBenchEnv(env_id, shift_mode=shift_mode)
    eval_env = ShiftedOGBenchEnv(env_id, shift_mode=shift_mode)
    replay = OnlineReplayGPU(100000, 150000, ds.obs_dim, ds.act_dim, H, device)

    zs_eps = evaluate_dqc_rh(agent, eval_env, ds, eval_seeds[:20], H, ds.act_dim, device)
    zs_sr = float(np.mean([e["success"] for e in zs_eps]))
    print(f"  [{arm_name}] Zero-shot RH SR (n=20): {zs_sr*100:.1f}%", flush=True)

    t0 = time.time()
    rng = np.random.default_rng(seed + 999)
    obs, _ = env.reset(seed=int(rng.integers(0, 50000)))
    env_steps = 0; grad_steps = 0; next_eval = 15000
    curve = [{"online_steps": 0, "sr_20": zs_sr}]
    ess1_hist: list[float] = []; essH_hist: list[float] = []
    half_b = batch_size // 2
    ep_buf: list[tuple[np.ndarray, np.ndarray, float, np.ndarray, float]] = []

    while env_steps < online_steps:
        obs_n = ds.norm_obs(obs)
        with torch.no_grad():
            obs_t = torch.from_numpy(obs_n).unsqueeze(0).to(device)
            a0 = agent.sample_actor(obs_t, deterministic=False)[0, :ds.act_dim].cpu().numpy()
        nxt_obs, r, term, trunc, info = env.step(a0)
        nxt_n = ds.norm_obs(nxt_obs)
        alive = 0.0 if (info.get("success", False) or float(r) >= 0.0) else 1.0
        replay.add_step(obs_n, a0, nxt_n)
        ep_buf.append((obs_n, a0, float(r), nxt_n, alive))
        env_steps += 1
        obs = nxt_obs

        # Emit H-step closed-loop chunk transition whenever window reaches H
        if len(ep_buf) >= H:
            s0 = ep_buf[-H][0]
            a_cat = np.concatenate([ep_buf[-H + k][1] for k in range(H)], axis=0)
            r_sum = 0.0; cur_g = 1.0; al = 1.0; last_s = ep_buf[-H][3]
            for k in range(H):
                _, _, rk, nsk, alk = ep_buf[-H + k]
                r_sum += cur_g * al * rk
                if al > 0.5:
                    last_s = nsk
                al *= alk; cur_g *= 0.99
            replay.add_chunk(s0, a_cat, r_sum, last_s, cur_g * al)

        if term or trunc:
            ep_buf.clear()
            obs, _ = env.reset(seed=int(rng.integers(0, 50000)))

        # Anneal alpha_bc smoothly from 30.0 -> 2.0 so offline BC cannot lock out online adaptation
        frac = min(1.0, env_steps / float(online_steps))
        agent.alpha_bc = 30.0 * (1.0 - frac) + 2.0 * frac

        if replay.len_c >= half_b:
            grad_steps += 1
            o_off, a_off, r_off, n_off, d_off, so_off, sa_off, sn_off = ds.sample_chunks(half_b, with_steps=True)
            o_on, a_on, r_on, n_on, d_on = replay.sample_chunks(half_b)
            if replay.len_s >= 256:
                if grad_steps % 10 == 0:
                    os1, oa1, ons1 = ds.sample_steps(256)
                    ns1, na1, nns1 = replay.sample_steps(256)
                    h2o.update(os1, oa1, ons1, ns1, na1, nns1)
                w_off, ess1, essH = h2o.chunk_weights_and_ess(so_off, sa_off, sn_off)
                if grad_steps % 200 == 0:
                    ess1_hist.append(ess1); essH_hist.append(essH)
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
            mid_eps = evaluate_dqc_rh(agent, eval_env, ds, eval_seeds[:20], H, ds.act_dim, device)
            mid_sr = float(np.mean([e["success"] for e in mid_eps]))
            curve.append({"online_steps": int(env_steps), "sr_20": mid_sr})
            print(f"  [{arm_name}] step={env_steps}/{online_steps} SR(n=20)={mid_sr*100:.1f}% alpha={agent.alpha_bc:.1f} ESS_H5={np.mean(essH_hist[-20:]) if essH_hist else 0:.3f} ({time.time()-t0:.1f}s)", flush=True)
            next_eval += 15000

    final_eps = evaluate_dqc_rh(agent, eval_env, ds, eval_seeds, H, ds.act_dim, device)
    final_sr = float(np.mean([e["success"] for e in final_eps]))
    print(f"  >>> [{arm_name}] FINAL PAIRED CRN SR (n={len(eval_seeds)}): {final_sr*100:.2f}% (elapsed={time.time()-t0:.1f}s)", flush=True)
    env.close(); eval_env.close()
    return {
        "arm": arm_name,
        "final_sr": final_sr,
        "zero_shot_sr_20": zs_sr,
        "n_eval": len(final_eps),
        "elapsed_sec": round(time.time() - t0, 2),
        "learning_curve": curve,
        "ess_ratio_H1_mean": float(np.mean(ess1_hist)) if ess1_hist else None,
        "ess_ratio_H5_mean": float(np.mean(essH_hist)) if essH_hist else None,
        "episodes": final_eps,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-id", default="cube-single-play-singletask-task2-v0")
    ap.add_argument("--shift-mode", default="shifted_phys")
    ap.add_argument("--dataset-dir", default="/root/autodl-tmp/ogbench_data")
    ap.add_argument("--out-json", default="experiments/nv9_07_offdyn_qchunk/stage0b_results.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--offline-steps", type=int, default=40000)
    ap.add_argument("--online-steps", type=int, default=45000)
    ap.add_argument("--eval-episodes", type=int, default=60)
    ap.add_argument("--chunk-size", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--alpha-bc", type=float, default=30.0)
    ap.add_argument("--cache-pt", default="/root/autodl-tmp/nv9_07/offline_cache_s0.pt")
    args = ap.parse_args()

    fp32_info = th.enforce_strict_fp32(seed=args.seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[NV9-07 Stage-0b] device={device} gpu={torch.cuda.get_device_name(0) if device.type=='cuda' else 'cpu'} shift={args.shift_mode}", flush=True)

    env_nom = ShiftedOGBenchEnv(args.env_id, shift_mode="nominal")
    env_sh = ShiftedOGBenchEnv(args.env_id, shift_mode=args.shift_mode)
    o0_n, _ = env_nom.reset(seed=42); o0_s, _ = env_sh.reset(seed=42)
    t0_report = th.assert_zero_t0_leakage({"nominal": o0_n, args.shift_mode: o0_s}, atol=1e-6)
    obs_dim = int(env_nom.observation_space.shape[0]); act_dim = int(env_nom.action_space.shape[0]); max_steps = int(env_nom._max_episode_steps)
    arm_names = ["Ours_SGQC", "Ablation_SGQC_NoReachWeight", "Ablation_SGQC_NoOnlineLowAdapt", "Steelman_DQC_RH_H2O_TunedAlpha"]
    parity_report = th.assert_arm_parity({k: {"action_dim": act_dim, "obs_dim": obs_dim, "max_steps": max_steps, "action_limit": 1.0, "control_hz": 20.0} for k in arm_names})
    env_nom.close(); env_sh.close()

    _, train_ds, _ = ogbench.make_env_and_datasets(args.env_id, dataset_dir=args.dataset_dir, compact_dataset=False)
    ds_h5 = ChunkDatasetGPU(train_ds, chunk_size=args.chunk_size, discount=0.99, device=device)
    sg_ds = SubgoalDatasetGPU(ds_h5, device=device)
    del train_ds; gc.collect()

    eval_seeds = [100000 + i for i in range(args.eval_episodes)]
    t_total = time.time()

    # Shared offline pretraining (with cache so multi-regime probes skip redundant offline training)
    cache_path = Path(args.cache_pt) if args.cache_pt else None
    if cache_path is not None and cache_path.exists():
        print(f"  [Cache HIT] Loading offline pretrained SGQC & QCFQL from {cache_path}", flush=True)
        ck = torch.load(cache_path, map_location=device, weights_only=False)
        init_high = HighLevelSubgoalAgent(sg_ds.obs_dim, sg_ds.obs_dim, hidden=512, alpha_bc=min(args.alpha_bc, 10.0), lr=3e-4).to(device)
        init_low = LowLevelHindsightTracker(sg_ds.obs_dim, sg_ds.act_dim, hidden=384, lr=3e-4).to(device)
        init_act_agent = QCFQLAgent(ds_h5.obs_dim, args.chunk_size * ds_h5.act_dim, hidden=512, alpha_bc=args.alpha_bc, lr=3e-4).to(device)
        init_high.load_state_dict(ck["high"])
        init_low.load_state_dict(ck["low"])
        init_act_agent.load_state_dict(ck["act_agent"])
    else:
        init_high, init_low = pretrain_sgqc_offline(sg_ds, args.offline_steps, args.batch_size, min(args.alpha_bc, 10.0), args.seed, device)
        th.enforce_strict_fp32(seed=args.seed, deterministic=True)
        init_act_agent = QCFQLAgent(ds_h5.obs_dim, args.chunk_size * ds_h5.act_dim, hidden=512, alpha_bc=args.alpha_bc, lr=3e-4).to(device)
        t_off = time.time()
        for step in range(1, args.offline_steps + 1):
            obs, act, rew, nxt, disc, _, _, _ = ds_h5.sample_chunks(args.batch_size)
            do_log = (step % 10000 == 0 or step == args.offline_steps)
            st = init_act_agent.update(obs, act, rew, nxt, disc, return_metrics=do_log)
            if do_log and st is not None:
                print(f"  [Offline Action-QCFQL H={args.chunk_size}] step={step}/{args.offline_steps} q_loss={st['q_loss']:.3f} q={st['q_mean']:.2f} ({time.time()-t_off:.1f}s)", flush=True)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"high": init_high.state_dict(), "low": init_low.state_dict(), "act_agent": init_act_agent.state_dict()}, cache_path)
            print(f"  [Cache SAVED] {cache_path}", flush=True)
    # Verify lossless nominal zero-shot capability of Subgoal-Space Q-Chunking
    env_nom_chk = ShiftedOGBenchEnv(args.env_id, shift_mode="nominal")
    nom_zs_eps = evaluate_sgqc(init_high, init_low, env_nom_chk, sg_ds, eval_seeds[:20], args.chunk_size, device)
    nom_zs_sr = float(np.mean([e["success"] for e in nom_zs_eps]))
    print(f"  [Nominal Zero-Shot Sanity Check] Offline SGQC on matched dynamics SR(n=20)={nom_zs_sr*100:.1f}%", flush=True)
    env_nom_chk.close()

    r_ours = run_sgqc_arm("Ours_SGQC", init_high, init_low, args.env_id, args.shift_mode, sg_ds, args.chunk_size, args.online_steps, args.batch_size, eval_seeds, args.seed, True, True, device)
    r_noreach = run_sgqc_arm("Ablation_SGQC_NoReachWeight", init_high, init_low, args.env_id, args.shift_mode, sg_ds, args.chunk_size, args.online_steps, args.batch_size, eval_seeds, args.seed, False, True, device)
    r_nolow = run_sgqc_arm("Ablation_SGQC_NoOnlineLowAdapt", init_high, init_low, args.env_id, args.shift_mode, sg_ds, args.chunk_size, args.online_steps, args.batch_size, eval_seeds, args.seed, True, False, device)
    r_dqc = run_dqc_rh_h2o_steelman("Steelman_DQC_RH_H2O_TunedAlpha", init_act_agent, args.env_id, args.shift_mode, ds_h5, args.chunk_size, args.online_steps, args.batch_size, eval_seeds, args.seed, device)

    arms = {
        "Ours_SGQC": r_ours,
        "Ablation_SGQC_NoReachWeight": r_noreach,
        "Ablation_SGQC_NoOnlineLowAdapt": r_nolow,
        "Steelman_DQC_RH_H2O_TunedAlpha": r_dqc,
    }
    mcnemar_vs_ours = {
        k: th.exact_mcnemar_test([e["success"] for e in r_ours["episodes"]], [e["success"] for e in arms[k]["episodes"]])
        for k in arm_names if k != "Ours_SGQC"
    }
    payload = {
        "idea_id": "NV9-07",
        "stage": "stage0b",
        "env_id": args.env_id,
        "shift_mode": args.shift_mode,
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "fp32_policy": fp32_info,
        "t0_leakage_check": t0_report,
        "arm_parity_check": parity_report,
        "config": vars(args),
        "total_elapsed_sec": round(time.time() - t_total, 2),
        "mcnemar_ours_vs_others": mcnemar_vs_ours,
        "eval": {"arms": arms},
    }
    out_path = th.atomic_write_json_no_bom(args.out_json, payload)
    print("\n================ NV9-07 STAGE-0B SUMMARY ================", flush=True)
    for k, v in arms.items():
        print(f"  {k:34s}: SR={v['final_sr']*100:6.2f}% (0-shot={v['zero_shot_sr_20']*100:5.1f}%)", flush=True)
    for k, mc in mcnemar_vs_ours.items():
        print(f"  McNemar Ours vs {k}: {mc}", flush=True)
    print(f"  SAVED: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
