#!/usr/bin/env python3
"""AR110-01 Phase-0.0b Head-to-Head Duel: BarrierGuard-RL vs ALL Killer Steelmen (S1-S5, Veto-1a..1e).

Runs ALL comparison arms sequentially on the EXACT SAME physical RTX 4090 D under strict torch.float32
(allow_tf32=False, G20 sum-reduction PPO logprob/KL/entropy, assert_arm_parity 5 keys, assert_zero_t0_leakage):
  - ppo_xpbd8             (Veto-1a: Pure fast-sim PPO on GPU XPBD-8, 0% IPC)
  - veto1b_insim_dcd      (Veto-1b: In-simulator DCD penetration + velocity penalty PPO, 0% IPC)
  - s1s2_dr_xpbd16        (S1+S2: Strongest zero-IPC defense: 16 substeps + CFL clamp + DR + inflated OBB)
  - s3_traj_ipc_filter    (S3: 3-line equal-budget 9.4% t=0 full-trajectory IPC rejection filter)
  - s5_mfpg_ppo           (S5/Veto-1d: Faithful MFPG-PPO arXiv:2610.02505 control-variate at 9.4% IPC budget)
  - veto1c_uniform_fork   (Veto-1c: Equal-budget 9.4% uniform-random pre-contact IPC micro-forks, no p_psi)
  - s4_ttc_trigger        (S4: 1-line parameter-free Time-To-Collision trigger micro-forks at 9.4% IPC, no p_psi)
  - barrier_guard_rl      (Ours: 80/20 UCB+Random Risk Critic p_psi + Lazy Ring-Buffer Resident IPC Micro-Forks
                           + Absorbing-Bootstrap Counterfactual Advantage + Primal-Dual Lagrangian Constraint, 9.4% IPC)
  - ablation_naive_boot   (Surgical Ablation: BarrierGuard-RL WITHOUT Absorbing-Bootstrap GAE truncation)
  - pure_ipc_ppo          (Veto-1e: 100% Pure libuipc IPC PPO Oracle at equal wall-clock AND equal-update cap)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_DIR = SCRIPT_DIR.parent
REPO_ROOT = EXP_DIR.parent.parent
for p in (str(REPO_ROOT), str(SCRIPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from experiments.common import tier1_harness as th
from cloth_physics import SharedClothConfig, check_ipc_barrier_admissible, make_parallel_jaw_poses_np
from cloth_tasks import BatchedClothTaskEnv, make_arm_config
from run_phase00a_microscope import ActorCritic, RunningMeanStd, apply_s1_cfl_clamp, evaluate_policy_dual


class PenetrationRiskEnsemble(nn.Module):
    """3-member strict-FP32 MLP ensemble p_psi(obs, act) predicting physics divergence / barrier violation risk."""

    def __init__(self, obs_dim: int, act_dim: int, n_members: int = 3, hidden: int = 64):
        super().__init__()
        self.n_members = int(n_members)
        self.nets = nn.ModuleList([
            nn.Sequential(
                nn.Linear(obs_dim + act_dim, hidden),
                nn.Tanh(),
                nn.Linear(hidden, hidden),
                nn.Tanh(),
                nn.Linear(hidden, 1),
            )
            for _ in range(self.n_members)
        ])
        for net in self.nets:
            for m in net.modules():
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                    nn.init.zeros_(m.bias)
            nn.init.constant_(net[-1].bias, -1.5)  # start mildly optimistic (~0.18 prior)

    def predict_mean_std(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inp = torch.cat([obs, act], dim=-1)
        probs = torch.stack([torch.sigmoid(net(inp)).squeeze(-1) for net in self.nets], dim=0)
        return probs.mean(dim=0), probs.std(dim=0, unbiased=False)

    def forward_logits(self, obs: torch.Tensor, act: torch.Tensor) -> list[torch.Tensor]:
        inp = torch.cat([obs, act], dim=-1)
        return [net(inp).squeeze(-1) for net in self.nets]


class RiskReplayBuffer:
    """Bounded FIFO replay buffer of verified counterfactual (n_obs, act, y_viol, ips_weight) tuples."""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int, device: torch.device):
        self.capacity = int(capacity)
        self.device = device
        self.obs = torch.zeros((self.capacity, obs_dim), dtype=torch.float32, device=device)
        self.act = torch.zeros((self.capacity, act_dim), dtype=torch.float32, device=device)
        self.y = torch.zeros((self.capacity,), dtype=torch.float32, device=device)
        self.w = torch.ones((self.capacity,), dtype=torch.float32, device=device)
        self.size = 0
        self.ptr = 0

    def add(self, obs: torch.Tensor, act: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> None:
        n = int(obs.shape[0])
        if n == 0:
            return
        if n >= self.capacity:
            self.obs.copy_(obs[-self.capacity:])
            self.act.copy_(act[-self.capacity:])
            self.y.copy_(y[-self.capacity:])
            self.w.copy_(w[-self.capacity:])
            self.size = self.capacity
            self.ptr = 0
            return
        end = self.ptr + n
        if end <= self.capacity:
            self.obs[self.ptr:end] = obs
            self.act[self.ptr:end] = act
            self.y[self.ptr:end] = y
            self.w[self.ptr:end] = w
        else:
            k1 = self.capacity - self.ptr
            self.obs[self.ptr:] = obs[:k1]
            self.act[self.ptr:] = act[:k1]
            self.y[self.ptr:] = y[:k1]
            self.w[self.ptr:] = w[:k1]
            k2 = n - k1
            self.obs[:k2] = obs[k1:]
            self.act[:k2] = act[k1:]
            self.y[:k2] = y[k1:]
            self.w[:k2] = w[k1:]
        self.ptr = end % self.capacity
        self.size = min(self.capacity, self.size + n)


def _train_risk_ensemble(
    ensemble: PenetrationRiskEnsemble,
    opt: torch.optim.Optimizer,
    rb: RiskReplayBuffer,
    n_steps: int = 20,
    batch_size: int = 256,
) -> float:
    """Class-balanced minibatch BCE training so p_psi stays calibrated even when violations are <10%."""
    if rb.size < 32:
        return 0.0
    bce = nn.BCEWithLogitsLoss(reduction="none")
    y_all = rb.y[:rb.size]
    pos_idx = torch.nonzero(y_all > 0.5, as_tuple=False).squeeze(-1)
    neg_idx = torch.nonzero(y_all <= 0.5, as_tuple=False).squeeze(-1)
    has_both = (int(pos_idx.numel()) >= 8) and (int(neg_idx.numel()) >= 8)
    half_b = max(16, batch_size // 2)
    tot_loss = 0.0
    for _ in range(n_steps):
        if has_both:
            ip = pos_idx[torch.randint(0, int(pos_idx.numel()), (half_b,), device=rb.device)]
            in_ = neg_idx[torch.randint(0, int(neg_idx.numel()), (half_b,), device=rb.device)]
            idx = torch.cat([ip, in_], dim=0)
        else:
            idx = torch.randint(0, rb.size, (min(batch_size, rb.size),), device=rb.device)
        o_b, a_b, y_b, w_b = rb.obs[idx], rb.act[idx], rb.y[idx], rb.w[idx]
        logits_list = ensemble.forward_logits(o_b, a_b)
        loss = sum((bce(lg, y_b) * w_b).mean() for lg in logits_list) / float(len(logits_list))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(ensemble.parameters(), 2.0)
        opt.step()
        tot_loss += float(loss.item())
    return tot_loss / max(1, n_steps)


def _ppo_update(
    model: ActorCritic,
    opt: torch.optim.Optimizer,
    f_obs: torch.Tensor,
    f_act: torch.Tensor,
    f_logp: torch.Tensor,
    f_m0: torch.Tensor,
    f_s0: torch.Tensor,
    f_adv: torch.Tensor,
    f_ret: torch.Tensor,
    f_mask: torch.Tensor | None = None,
    *,
    ppo_epochs: int = 6,
    minibatch_size: int = 512,
    clip_eps: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.005,
) -> float:
    device = f_obs.device
    if f_mask is not None:
        keep = f_mask > 0.5
        if int(keep.sum().item()) < 32:
            keep = torch.ones_like(f_adv, dtype=torch.bool)
        f_obs, f_act, f_logp = f_obs[keep], f_act[keep], f_logp[keep]
        f_m0, f_s0, f_adv, f_ret = f_m0[keep], f_s0[keep], f_adv[keep], f_ret[keep]
    f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
    n_samples = int(f_obs.shape[0])
    upd_kl = 0.0
    n_mb = 0
    for _ in range(ppo_epochs):
        perm = torch.randperm(n_samples, device=device)
        for i0 in range(0, n_samples, minibatch_size):
            idx = perm[i0:i0 + minibatch_size]
            m1, s1, v1 = model.dist(f_obs[idx])
            new_logp = model.log_prob(m1, s1, f_act[idx])
            ratio = torch.exp(torch.clamp(new_logp - f_logp[idx], -10.0, 10.0))
            pg1 = -f_adv[idx] * ratio
            pg2 = -f_adv[idx] * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
            pg_loss = torch.maximum(pg1, pg2).mean()
            vf_loss = 0.5 * ((v1 - f_ret[idx]) ** 2).mean()
            ent = model.entropy_sum(s1).mean()
            loss = pg_loss + vf_coef * vf_loss - ent_coef * ent
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            with torch.no_grad():
                upd_kl += float(model.kl_div_sum(f_m0[idx], f_s0[idx], m1, s1).mean().item())
                n_mb += 1
    return upd_kl / max(1, n_mb)


def _compute_gae(
    buf_rew: torch.Tensor,
    buf_val: torch.Tensor,
    buf_done: torch.Tensor,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    T, B = buf_rew.shape
    device = buf_rew.device
    adv = torch.zeros((T, B), dtype=torch.float32, device=device)
    last_gae = torch.zeros((B,), dtype=torch.float32, device=device)
    last_val = torch.zeros((B,), dtype=torch.float32, device=device)
    for t in reversed(range(T)):
        non_term = 1.0 - buf_done[t]
        next_v = last_val if t == T - 1 else buf_val[t + 1]
        delta = buf_rew[t] + gamma * next_v * non_term - buf_val[t]
        last_gae = delta + gamma * gae_lambda * non_term * last_gae
        adv[t] = last_gae
    return adv, adv + buf_val


def _find_admissible_anchor_lazy(
    ring_snaps: list[dict[str, np.ndarray]],
    env_idx: int,
    t_star: int,
    env_fast: BatchedClothTaskEnv,
    cfg: SharedClothConfig,
) -> int:
    """Lazy backward binary search over ring buffer for nearest IPC-admissible pre-contact anchor t0 <= t_star."""
    if t_star <= 0:
        return 0
    # Quick check at t_star first
    def _is_adm(t_check: int) -> bool:
        if t_check <= 0:
            return True
        s = ring_snaps[t_check]
        f1, f2 = make_parallel_jaw_poses_np(s["tcp"][env_idx:env_idx + 1], s["yaw"][env_idx:env_idx + 1], s["half_gap"][env_idx:env_idx + 1])
        chk = check_ipc_barrier_admissible(
            s["cloth_x"][env_idx], env_fast.tris_np, env_fast.edges_np,
            f1[0], f2[0], env_fast.fv_np, env_fast.f_surf_np,
            half_thickness_m=cfg.half_thickness_m, grid_n=cfg.grid_n,
            extra_rigid_verts=env_fast.wall_verts_np, extra_rigid_tris=env_fast.wall_tris_np,
            wall_bounds=env_fast.wall_bounds, mesh_type=env_fast.mesh_type,
        )
        return bool(chk["admissible"])

    if _is_adm(t_star):
        return t_star
    lo, hi = 0, t_star - 1
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if _is_adm(mid):
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def train_duel_arm(
    task_name: str,
    arm_name: str,
    train_seed: int,
    device: torch.device,
    cfg: SharedClothConfig,
    *,
    num_envs: int = 128,
    n_updates: int = 42,
    max_wall_s: float | None = None,
    lr: float = 5.0e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    m_fork: int = 12,
    k_fork: int = 48,
    m_full_ipc: int = 12,
    tau_x_m: float = 0.040,
    tau_r: float = 5.0,
    ucb_beta: float = 0.5,
    risk_target_delta: float = 0.12,
    dual_lr: float = 0.25,
    lambda_init: float = 0.6,
    lambda_max: float = 2.5,
) -> tuple[ActorCritic, RunningMeanStd, dict[str, Any]]:
    """Train one arm of the Phase-0.0b head-to-head duel with strict FP32 and exact IPC budget accounting."""
    th.enforce_strict_fp32(seed=train_seed, deterministic=True)
    use_s1 = arm_name in ("s1s2_dr_xpbd16",)
    use_s2 = arm_name in ("s1s2_dr_xpbd16",)
    is_pure_ipc = arm_name in ("pure_ipc_ppo", "pure_ipc_small")
    xpbd_sub = 16 if use_s2 else 8
    obb_margin = 0.0020 if use_s2 else 0.0008

    # Primary training environment
    if is_pure_ipc:
        env_primary = BatchedClothTaskEnv(task_name, "ipc", num_envs, device, cfg=cfg, seed=train_seed)
    else:
        env_primary = BatchedClothTaskEnv(
            task_name, "xpbd", num_envs, device,
            xpbd_substeps=xpbd_sub, xpbd_obb_margin_m=obb_margin,
            xpbd_domain_randomize=use_s2, cfg=cfg, seed=train_seed,
        )

    # Persistent resident IPC oracle worker (allocated ONCE, zero per-update re-init overhead!)
    ipc_worker: BatchedClothTaskEnv | None = None
    if arm_name in ("s3_traj_ipc_filter", "s5_mfpg_ppo"):
        ipc_worker = BatchedClothTaskEnv(task_name, "ipc", m_full_ipc, device, cfg=cfg, seed=0)
    elif arm_name in ("veto1c_uniform_fork", "s4_ttc_trigger", "barrier_guard_rl", "ablation_naive_boot"):
        ipc_worker = BatchedClothTaskEnv(task_name, "ipc", m_fork, device, cfg=cfg, seed=0)

    model = ActorCritic(env_primary.OBS_DIM, env_primary.ACTION_DIM, hidden=128).to(device=device, dtype=torch.float32)
    obs_rms = RunningMeanStd(env_primary.OBS_DIM, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    # Time-Invariant Risk Critic Ensemble p_psi(s_phys, a): excludes clock feature obs[-1] (step_frac)
    # so RL cannot time-evade the barrier by delaying tunneling to late episode steps!
    phys_obs_dim = env_primary.OBS_DIM - 1
    use_risk_critic = arm_name in ("barrier_guard_rl", "ablation_naive_boot")
    use_absorbing = arm_name in ("veto1c_uniform_fork", "s4_ttc_trigger", "barrier_guard_rl")
    risk_ens = PenetrationRiskEnsemble(phys_obs_dim, env_primary.ACTION_DIM, n_members=3, hidden=64).to(device=device, dtype=torch.float32) if use_risk_critic else None
    risk_opt = torch.optim.Adam(risk_ens.parameters(), lr=2.0e-3) if risk_ens is not None else None
    risk_rb = RiskReplayBuffer(8192, phys_obs_dim, env_primary.ACTION_DIM, device) if use_risk_critic else None
    lambda_dual = float(lambda_init) if use_risk_critic else 0.0

    T = env_primary.MAX_STEPS
    B = num_envs
    t0_wall = time.perf_counter()
    rng_ep = np.random.default_rng(train_seed * 10_000 + 7)

    total_fast_steps = 0
    total_ipc_steps = 0
    total_ipc_wall_s = 0.0
    total_fork_windows = 0
    total_viol_windows = 0
    hist_sr: list[float] = []
    hist_lambda: list[float] = []
    hist_viol_rate: list[float] = []
    hist_trunc_pct: list[float] = []
    last_p_pos = 0.0
    last_p_neg = 0.0
    updates_done = 0

    try:
        for upd in range(n_updates):
            if max_wall_s is not None and upd > 0 and (time.perf_counter() - t0_wall) >= max_wall_s:
                break
            init_seeds = rng_ep.integers(1, 9_000, size=B).tolist()
            states = env_primary.sample_initial_states(init_seeds)
            obs = env_primary.reset_to_states(states)

            buf_obs = torch.zeros((T, B, env_primary.OBS_DIM), dtype=torch.float32, device=device)
            buf_act = torch.zeros((T, B, env_primary.ACTION_DIM), dtype=torch.float32, device=device)
            buf_exec_act = torch.zeros((T, B, env_primary.ACTION_DIM), dtype=torch.float32, device=device)
            buf_logp = torch.zeros((T, B), dtype=torch.float32, device=device)
            buf_mean = torch.zeros((T, B, env_primary.ACTION_DIM), dtype=torch.float32, device=device)
            buf_std = torch.zeros((T, B, env_primary.ACTION_DIM), dtype=torch.float32, device=device)
            buf_rew = torch.zeros((T, B), dtype=torch.float32, device=device)
            buf_val = torch.zeros((T, B), dtype=torch.float32, device=device)
            buf_done = torch.zeros((T, B), dtype=torch.float32, device=device)
            buf_mask = torch.ones((T, B), dtype=torch.float32, device=device)
            buf_com = np.zeros((T, B, 3), dtype=np.float32)
            buf_ttc = torch.zeros((T, B), dtype=torch.float32, device=device)
            need_ring = arm_name in ("veto1c_uniform_fork", "s4_ttc_trigger", "barrier_guard_rl", "ablation_naive_boot")
            ring_snaps: list[dict[str, np.ndarray]] = []

            prev_act = torch.zeros((B, env_primary.ACTION_DIM), dtype=torch.float32, device=device)
            last_succ = torch.zeros((B,), dtype=torch.bool, device=device)

            with torch.no_grad():
                for t in range(T):
                    if need_ring and (t == 0 or t % 4 == 0):
                        ring_snaps.append({
                            "t": t,
                            "cloth_x": env_primary.cloth_x.detach().cpu().numpy().astype(np.float64),
                            "tcp": (env_primary.sim.phys_tcp if env_primary.backend == "xpbd" else env_primary.tcp).detach().cpu().numpy().astype(np.float64),
                            "yaw": env_primary.yaw.detach().cpu().numpy().astype(np.float64),
                            "half_gap": (env_primary.sim.phys_gap if env_primary.backend == "xpbd" else env_primary.half_gap).detach().cpu().numpy().astype(np.float64),
                        })
                    obs_rms.update(obs)
                    n_obs = obs_rms.normalize(obs)
                    raw_act, logp, val, m0, s0 = model.act(n_obs, deterministic=False)
                    exec_act = apply_s1_cfl_clamp(raw_act, prev_act) if use_s1 else raw_act
                    next_obs, rew, done, info = env_primary.step(exec_act)

                    if use_s1:
                        rew = rew - (0.25 * ((raw_act - prev_act) ** 2).sum(dim=-1) + 0.05 * (raw_act ** 2).sum(dim=-1))
                    elif arm_name == "veto1b_insim_dcd":
                        # Veto-1b (DexGarmentLab-style in-sim DCD penetration depth + squeeze + velocity penalty, 0 IPC)
                        pen_mm = info.get("in_sim_pen_depth", torch.zeros_like(rew)) * 1000.0
                        vel_sq = (exec_act[:, :3] ** 2).sum(dim=-1)
                        rew = rew - 0.35 * pen_mm - 0.20 * vel_sq

                    # Analytical Time-To-Collision proxy ||v_rel|| / (d_min + eps) for S4 TTC-Trigger
                    if arm_name == "s4_ttc_trigger":
                        v_mag = torch.linalg.norm(env_primary.tcp_vel, dim=-1)
                        d_min = obs[:, -3].clamp(min=0.002)  # min_dist to cloth in obs
                        buf_ttc[t] = v_mag / (d_min + 0.005)

                    prev_act = exec_act
                    buf_obs[t] = n_obs
                    buf_act[t] = raw_act
                    buf_exec_act[t] = exec_act
                    buf_logp[t] = logp
                    buf_mean[t] = m0
                    buf_std[t] = s0
                    buf_rew[t] = rew
                    buf_val[t] = val
                    buf_done[t] = done.float()
                    buf_com[t] = env_primary.cloth_x.mean(dim=1).detach().cpu().numpy()
                    last_succ = info["success"]
                    obs = next_obs

            if is_pure_ipc:
                total_ipc_steps += T * B
            else:
                total_fast_steps += T * B

            # -------------------- Multi-Fidelity / Selective IPC Branches --------------------
            if arm_name == "s3_traj_ipc_filter":
                # S3: 3-line equal-budget (9.4%) t=0 full-trajectory IPC rejection filter on envs 0..m_full_ipc-1
                assert ipc_worker is not None
                t_ipc0 = time.perf_counter()
                sub_states = {k: v[:m_full_ipc] for k, v in states.items()}
                ipc_obs = ipc_worker.reset_to_states(sub_states)
                with torch.no_grad():
                    for t in range(T):
                        n_iobs = obs_rms.normalize(ipc_obs)
                        act_i, lp_i, v_i, m_i, s_i = model.act(n_iobs, deterministic=False)
                        next_iobs, rew_i, done_i, _ = ipc_worker.step(act_i)
                        buf_obs[t, :m_full_ipc] = n_iobs
                        buf_act[t, :m_full_ipc] = act_i
                        buf_logp[t, :m_full_ipc] = lp_i
                        buf_mean[t, :m_full_ipc] = m_i
                        buf_std[t, :m_full_ipc] = s_i
                        buf_rew[t, :m_full_ipc] = rew_i
                        buf_val[t, :m_full_ipc] = v_i
                        buf_done[t, :m_full_ipc] = done_i.float()
                        ipc_obs = next_iobs
                total_ipc_steps += T * m_full_ipc
                total_ipc_wall_s += time.perf_counter() - t_ipc0

            elif arm_name == "s5_mfpg_ppo":
                # S5 (Faithful MFPG-PPO arXiv:2610.02505): paired HF+LF control-variate on envs 0..m_full_ipc-1
                # + unpaired LF on envs m_full_ipc..B-1; exact MFMC gradient estimator g_MF = g_HF + alpha*(g_LF_all - g_LF_pair)
                assert ipc_worker is not None
                t_ipc0 = time.perf_counter()
                sub_states = {k: v[:m_full_ipc] for k, v in states.items()}
                ipc_obs = ipc_worker.reset_to_states(sub_states)
                hf_obs = torch.zeros((T, m_full_ipc, env_primary.OBS_DIM), dtype=torch.float32, device=device)
                hf_act = torch.zeros((T, m_full_ipc, env_primary.ACTION_DIM), dtype=torch.float32, device=device)
                hf_logp = torch.zeros((T, m_full_ipc), dtype=torch.float32, device=device)
                hf_rew = torch.zeros((T, m_full_ipc), dtype=torch.float32, device=device)
                hf_val = torch.zeros((T, m_full_ipc), dtype=torch.float32, device=device)
                hf_done = torch.zeros((T, m_full_ipc), dtype=torch.float32, device=device)
                with torch.no_grad():
                    for t in range(T):
                        n_iobs = obs_rms.normalize(ipc_obs)
                        act_i, lp_i, v_i, _, _ = model.act(n_iobs, deterministic=False)
                        next_iobs, rew_i, done_i, _ = ipc_worker.step(act_i)
                        hf_obs[t] = n_iobs
                        hf_act[t] = act_i
                        hf_logp[t] = lp_i
                        hf_rew[t] = rew_i
                        hf_val[t] = v_i
                        hf_done[t] = done_i.float()
                        ipc_obs = next_iobs
                total_ipc_steps += T * m_full_ipc
                total_ipc_wall_s += time.perf_counter() - t_ipc0

                # Compute paired GAE on HF(12) and LF(128)
                adv_lf, ret_lf = _compute_gae(buf_rew, buf_val, buf_done, gamma=gamma, gae_lambda=gae_lambda)
                adv_hf, ret_hf = _compute_gae(hf_rew, hf_val, hf_done, gamma=gamma, gae_lambda=gae_lambda)
                # Optimal MFMC correlation coefficient alpha_cv from paired episode returns
                r_hf_ep = hf_rew.sum(dim=0)
                r_lf_ep = buf_rew[:, :m_full_ipc].sum(dim=0)
                var_lf = float(r_lf_ep.var().item()) + 1e-6
                cov_hl = float(((r_hf_ep - r_hf_ep.mean()) * (r_lf_ep - r_lf_ep.mean())).mean().item())
                alpha_cv = float(np.clip(cov_hl / var_lf, 0.0, 1.0))

                # Multi-fidelity control-variate PPO update: L_MF = L_HF(12) + alpha_cv * (L_LF(128) - L_LF(12))
                f_hf_o = hf_obs.reshape(-1, env_primary.OBS_DIM)
                f_hf_a = hf_act.reshape(-1, env_primary.ACTION_DIM)
                f_hf_lp = hf_logp.reshape(-1)
                f_hf_adv = (adv_hf.reshape(-1) - adv_hf.mean()) / (adv_hf.std() + 1e-8)
                f_hf_ret = ret_hf.reshape(-1)

                f_lp_o = buf_obs[:, :m_full_ipc].reshape(-1, env_primary.OBS_DIM)
                f_lp_a = buf_act[:, :m_full_ipc].reshape(-1, env_primary.ACTION_DIM)
                f_lp_lp = buf_logp[:, :m_full_ipc].reshape(-1)
                f_lp_adv = (adv_lf[:, :m_full_ipc].reshape(-1) - adv_lf.mean()) / (adv_lf.std() + 1e-8)
                f_lp_ret = ret_lf[:, :m_full_ipc].reshape(-1)

                f_la_o = buf_obs.reshape(-1, env_primary.OBS_DIM)
                f_la_a = buf_act.reshape(-1, env_primary.ACTION_DIM)
                f_la_lp = buf_logp.reshape(-1)
                f_la_adv = (adv_lf.reshape(-1) - adv_lf.mean()) / (adv_lf.std() + 1e-8)
                f_la_ret = ret_lf.reshape(-1)

                def _ppo_loss_batch(ob, ac, lp_old, av, rt):
                    m1, s1, v1 = model.dist(ob)
                    lp1 = model.log_prob(m1, s1, ac)
                    rat = torch.exp(torch.clamp(lp1 - lp_old, -10.0, 10.0))
                    pg = torch.maximum(-av * rat, -av * torch.clamp(rat, 0.8, 1.2)).mean()
                    vf = 0.5 * ((v1 - rt) ** 2).mean()
                    ent = model.entropy_sum(s1).mean()
                    return pg + 0.5 * vf - 0.005 * ent

                for _ in range(6):
                    idx_a = torch.randperm(f_la_o.shape[0], device=device)[:512]
                    l_hf = _ppo_loss_batch(f_hf_o, f_hf_a, f_hf_lp, f_hf_adv, f_hf_ret)
                    l_lp = _ppo_loss_batch(f_lp_o, f_lp_a, f_lp_lp, f_lp_adv, f_lp_ret)
                    l_la = _ppo_loss_batch(f_la_o[idx_a], f_la_a[idx_a], f_la_lp[idx_a], f_la_adv[idx_a], f_la_ret[idx_a])
                    loss_mf = l_hf + alpha_cv * (l_la - l_lp)
                    opt.zero_grad()
                    loss_mf.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    opt.step()

                hist_sr.append(round(100.0 * float(last_succ.float().mean().item()), 2))
                updates_done += 1
                continue

            elif arm_name in ("veto1c_uniform_fork", "s4_ttc_trigger", "barrier_guard_rl", "ablation_naive_boot"):
                assert ipc_worker is not None
                # Dual-Channel Resident IPC (total = m_fork=12 envs x T=48 = 576 IPC steps = exact 8.57% budget, identical to S3 & S5!):
                #   For barrier_guard_rl & ablation_naive_boot:
                #     - Slots 0..m_anchor-1 (6 envs = 4.3% IPC): Closed-loop on-policy IPC anchors (true contact guidance!)
                #     - Slots m_anchor..m_fork-1 (6 envs = 4.3% IPC): 80/20 UCB+Random paired counterfactual forks on fast envs 6..B-1
                #   For veto1c_uniform_fork & s4_ttc_trigger: all 12 slots audit fast envs via random / TTC trigger.
                is_dual_channel = arm_name in ("barrier_guard_rl", "ablation_naive_boot")
                m_anchor = (m_fork // 2) if is_dual_channel else 0
                m_audit = m_fork - m_anchor
                pool_start = m_anchor

                if arm_name == "veto1c_uniform_fork":
                    sel_envs = rng_ep.choice(np.arange(pool_start, B), size=m_audit, replace=False).tolist()
                    sel_prop = [float(m_audit) / float(B - pool_start)] * m_audit
                elif arm_name == "s4_ttc_trigger":
                    ttc_peak = buf_ttc[:k_fork, pool_start:].max(dim=0).values.detach().cpu().numpy()
                    sel_envs = (pool_start + np.argsort(-ttc_peak)[:m_audit]).tolist()
                    sel_prop = [1.0] * m_audit
                else:
                    assert risk_ens is not None
                    with torch.no_grad():
                        p_all, s_all = risk_ens.predict_mean_std(
                            buf_obs[:k_fork, pool_start:, :-1].reshape(-1, phys_obs_dim),
                            buf_exec_act[:k_fork, pool_start:].reshape(-1, env_primary.ACTION_DIM),
                        )
                        p_grid = p_all.reshape(k_fork, B - pool_start)
                        s_grid = s_all.reshape(k_fork, B - pool_start)
                        ucb_env = (p_grid + ucb_beta * s_grid).max(dim=0).values.detach().cpu().numpy()
                    n_rand = max(1, int(round(0.20 * m_audit)))
                    n_ucb = m_audit - n_rand
                    if upd == 0:
                        sel_envs = rng_ep.choice(np.arange(pool_start, B), size=m_audit, replace=False).tolist()
                        sel_prop = [float(m_audit) / float(B - pool_start)] * m_audit
                    else:
                        order = np.argsort(-ucb_env)
                        ucb_pick = (pool_start + order[:n_ucb]).tolist()
                        ucb_set = set(ucb_pick)
                        rem = [e for e in range(pool_start, B) if e not in ucb_set]
                        rand_pick = rng_ep.choice(rem, size=n_rand, replace=False).tolist()
                        sel_envs = ucb_pick + rand_pick
                        q_rand = float(n_rand) / max(1.0, float(len(rem)))
                        sel_prop = [1.0] * n_ucb + [q_rand] * n_rand

                # Single batched 12-env resident IPC rollout: slots [0..m_anchor) closed-loop, slots [m_anchor..m_fork) counterfactual replay!
                t_ipc0 = time.perf_counter()
                all_ipc_ids = list(range(m_anchor)) + sel_envs
                all_ipc_arr = np.asarray(all_ipc_ids, dtype=np.int64)
                anchor_states = {k: v[all_ipc_arr] for k, v in states.items()}
                ipc_obs = ipc_worker.reset_to_states(anchor_states)
                ipc_rew = torch.zeros((k_fork, m_fork), dtype=torch.float32, device=device)
                ipc_com = np.zeros((k_fork, m_fork, 3), dtype=np.float32)
                with torch.no_grad():
                    for k in range(k_fork):
                        act_batch = torch.zeros((m_fork, env_primary.ACTION_DIM), dtype=torch.float32, device=device)
                        if m_anchor > 0:
                            n_anc_obs = obs_rms.normalize(ipc_obs[:m_anchor])
                            a_anc, lp_anc, v_anc, m_anc, s_anc = model.act(n_anc_obs, deterministic=False)
                            act_batch[:m_anchor] = a_anc
                        act_batch[m_anchor:] = buf_exec_act[k, sel_envs]
                        next_iobs, r_k, d_k, _ = ipc_worker.step(act_batch)
                        ipc_rew[k] = r_k
                        ipc_com[k] = ipc_worker.cloth_x.mean(dim=1).detach().cpu().numpy()
                        if m_anchor > 0:
                            # Replace envs 0..m_anchor-1 in PPO buffer with true closed-loop IPC transitions!
                            buf_obs[k, :m_anchor] = n_anc_obs
                            buf_act[k, :m_anchor] = a_anc
                            buf_exec_act[k, :m_anchor] = a_anc
                            buf_logp[k, :m_anchor] = lp_anc
                            buf_mean[k, :m_anchor] = m_anc
                            buf_std[k, :m_anchor] = s_anc
                            buf_rew[k, :m_anchor] = r_k[:m_anchor]
                            buf_val[k, :m_anchor] = v_anc
                            buf_done[k, :m_anchor] = d_k[:m_anchor].float()
                            buf_mask[k, :m_anchor] = 1.0
                        ipc_obs = next_iobs
                total_ipc_steps += k_fork * m_fork
                total_ipc_wall_s += time.perf_counter() - t_ipc0

                # 3. General Physics Divergence Counterfactual Attribution on audited slots [m_anchor..m_fork)
                sel_arr = np.asarray(sel_envs, dtype=np.int64)
                fast_com_sel = buf_com[:k_fork, sel_arr, :]  # (K, m_audit, 3)
                pos_err = np.linalg.norm(fast_com_sel - ipc_com[:, m_anchor:, :], axis=-1)  # (K, m_audit)
                rew_diff = (buf_rew[:k_fork, sel_envs] - ipc_rew[:, m_anchor:]).detach().cpu().numpy()  # (K, m_audit)

                viol_obs_list, viol_act_list, viol_y_list, viol_w_list = [], [], [], []
                upd_viol_cnt = 0
                verified_set = set(all_ipc_ids)

                for m_i, e_idx in enumerate(sel_envs):
                    err_e = pos_err[:, m_i]
                    rd_e = rew_diff[:, m_i]
                    step_viol = (err_e > tau_x_m) & (np.cumsum(np.maximum(rd_e, 0.0)) > tau_r)
                    win_viol = bool(np.any(step_viol))
                    total_fork_windows += 1
                    if win_viol:
                        total_viol_windows += 1
                        upd_viol_cnt += 1
                        first_v = int(np.argmax(step_viol))
                        y_steps = np.zeros(k_fork, dtype=np.float32)
                        lead_start = max(0, first_v - 5)
                        y_steps[lead_start:min(k_fork, first_v + 6)] = 1.0
                        buf_rew[:k_fork, e_idx] = ipc_rew[:, m_anchor + m_i]
                        if use_absorbing:
                            buf_done[first_v, e_idx] = 1.0
                            if first_v + 1 < T:
                                buf_mask[first_v + 1:, e_idx] = 0.0
                    else:
                        y_steps = np.zeros(k_fork, dtype=np.float32)
                        buf_rew[:k_fork, e_idx] = ipc_rew[:, m_anchor + m_i]

                    if use_risk_critic:
                        k_end = min(k_fork, first_v + 3) if win_viol else k_fork
                        ips_w = min(4.0, 1.0 / max(sel_prop[m_i], 0.25))
                        viol_obs_list.append(buf_obs[:k_end, e_idx, :-1])
                        viol_act_list.append(buf_exec_act[:k_end, e_idx])
                        viol_y_list.append(torch.as_tensor(y_steps[:k_end], dtype=torch.float32, device=device))
                        viol_w_list.append(torch.full((k_end,), ips_w, dtype=torch.float32, device=device))

                hist_viol_rate.append(round(100.0 * upd_viol_cnt / max(1, m_audit), 1))

                # 4. Update Time-Invariant Risk Critic p_psi(s_phys, a) & apply First-Hitting-Time Absorbing-Barrier CMDP to unverified envs!
                if use_risk_critic and risk_ens is not None and risk_opt is not None and risk_rb is not None:
                    risk_rb.add(
                        torch.cat(viol_obs_list, dim=0),
                        torch.cat(viol_act_list, dim=0),
                        torch.cat(viol_y_list, dim=0),
                        torch.cat(viol_w_list, dim=0),
                    )
                    _train_risk_ensemble(risk_ens, risk_opt, risk_rb, n_steps=20, batch_size=256)
                    with torch.no_grad():
                        p_full, _ = risk_ens.predict_mean_std(
                            buf_obs[:, :, :-1].reshape(-1, phys_obs_dim),
                            buf_exec_act.reshape(-1, env_primary.ACTION_DIM),
                        )
                        p_full = p_full.reshape(T, B)
                        unver_mask = torch.ones((B,), dtype=torch.float32, device=device)
                        for e_idx in verified_set:
                            unver_mask[e_idx] = 0.0
                        excess_p = torch.clamp(p_full - 0.30, min=0.0)
                        if use_absorbing:
                            # Survival-Weighted First-Hitting-Time Absorbing Barrier on unverified fast-sim trajectories
                            hazard = torch.clamp((p_full - 0.35) / 0.65, 0.0, 0.90)
                            log_surv = torch.cumsum(torch.log(1.0 - hazard), dim=0)
                            surv = torch.exp(log_surv)  # (T, B) in (0, 1]
                            pos_rew = torch.clamp(buf_rew, min=0.0)
                            neg_rew = torch.clamp(buf_rew, max=0.0)
                            unver_r = neg_rew + surv * pos_rew - lambda_dual * excess_p
                            m_u = unver_mask.unsqueeze(0)
                            buf_rew = m_u * unver_r + (1.0 - m_u) * buf_rew
                            # First-hitting-time absorbing truncation where survival drops below 0.25 (eliminates ghost V_LF bootstrap!)
                            hit_mask = (surv < 0.25) & (unver_mask.unsqueeze(0) > 0.5)
                            any_hit = hit_mask.any(dim=0)  # (B,)
                            first_hit = hit_mask.float().argmax(dim=0)  # (B,)
                            n_trunc = int(any_hit.sum().item())
                            hist_trunc_pct.append(round(100.0 * n_trunc / max(1, B - len(verified_set)), 1))
                            for e_u in torch.nonzero(any_hit, as_tuple=False).squeeze(-1).tolist():
                                fh = int(first_hit[e_u].item())
                                buf_done[fh, e_u] = 1.0
                                if fh + 1 < T:
                                    buf_mask[fh + 1:, e_u] = 0.0
                        else:
                            m_u = unver_mask.unsqueeze(0)
                            buf_rew = buf_rew - m_u * (lambda_dual * excess_p)
                        # Calibration check on replay buffer positive vs negative transitions
                        if risk_rb.size >= 32:
                            n_chk = min(512, risk_rb.size)
                            p_chk, _ = risk_ens.predict_mean_std(risk_rb.obs[:n_chk], risk_rb.act[:n_chk])
                            y_chk = risk_rb.y[:n_chk]
                            pos_m = y_chk > 0.5
                            neg_m = ~pos_m
                            last_p_pos = float(p_chk[pos_m].mean().item()) if pos_m.any() else 0.0
                            last_p_neg = float(p_chk[neg_m].mean().item()) if neg_m.any() else 0.0
                        # Episode-level violation rate for dual ascent: E[max_t p_psi(s_phys_t, a_t)] <= delta
                        ep_max_p = float(p_full.max(dim=0).values.mean().item())
                    lambda_dual = float(np.clip(lambda_dual + dual_lr * (ep_max_p - risk_target_delta), 0.2, lambda_max))
                    hist_lambda.append(round(lambda_dual, 3))

            # Standard GAE + PPO update
            adv, ret = _compute_gae(buf_rew, buf_val, buf_done, gamma=gamma, gae_lambda=gae_lambda)
            _ppo_update(
                model, opt,
                buf_obs.reshape(T * B, env_primary.OBS_DIM),
                buf_act.reshape(T * B, env_primary.ACTION_DIM),
                buf_logp.reshape(T * B),
                buf_mean.reshape(T * B, env_primary.ACTION_DIM),
                buf_std.reshape(T * B, env_primary.ACTION_DIM),
                adv.reshape(T * B),
                ret.reshape(T * B),
                buf_mask.reshape(T * B),
            )
            hist_sr.append(round(100.0 * float(last_succ.float().mean().item()), 2))
            updates_done += 1
    finally:
        env_primary.close()
        if ipc_worker is not None:
            ipc_worker.close()

    wall_s = time.perf_counter() - t0_wall
    tot_steps = total_fast_steps + total_ipc_steps
    return model, obs_rms, {
        "arm": arm_name,
        "updates_done": updates_done,
        "train_wall_s": round(wall_s, 2),
        "ipc_wall_s": round(total_ipc_wall_s, 2),
        "total_fast_steps": int(total_fast_steps),
        "total_ipc_steps": int(total_ipc_steps),
        "ipc_step_fraction_pct": round(100.0 * total_ipc_steps / max(1, tot_steps), 2),
        "fork_windows": int(total_fork_windows),
        "viol_windows": int(total_viol_windows),
        "final_lambda_dual": round(lambda_dual, 3),
        "p_pos_mean": round(last_p_pos, 3),
        "p_neg_mean": round(last_p_neg, 3),
        "trunc_pct_5pt": [hist_trunc_pct[int(i * (len(hist_trunc_pct) - 1) / 4)] for i in range(5)] if len(hist_trunc_pct) >= 5 else hist_trunc_pct,
        "final_train_sr_pct": hist_sr[-1] if hist_sr else 0.0,
        "sr_curve_5pt": [hist_sr[int(i * (len(hist_sr) - 1) / 4)] for i in range(5)] if len(hist_sr) >= 5 else hist_sr,
        "viol_rate_5pt": [hist_viol_rate[int(i * (len(hist_viol_rate) - 1) / 4)] for i in range(5)] if len(hist_viol_rate) >= 5 else hist_viol_rate,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_json", type=str, required=True)
    ap.add_argument("--task", type=str, default="unthread_sleeve_bin")
    ap.add_argument("--arms", type=str, default="ppo_xpbd8,veto1b_insim_dcd,s1s2_dr_xpbd16,s3_traj_ipc_filter,s5_mfpg_ppo,veto1c_uniform_fork,s4_ttc_trigger,barrier_guard_rl,ablation_naive_boot,pure_ipc_ppo")
    ap.add_argument("--seeds", type=str, default="101,102")
    ap.add_argument("--n_updates", type=int, default=42)
    ap.add_argument("--num_envs", type=int, default=128)
    ap.add_argument("--m_full_ipc", type=int, default=12)
    ap.add_argument("--n_eval", type=int, default=32)
    args = ap.parse_args()

    t_global = time.perf_counter()
    fp32_meta = th.enforce_strict_fp32(seed=101, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = SharedClothConfig()
    arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    probe_seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    eval_seeds = [10_000 + i for i in range(int(args.n_eval))]

    print(f"[AR110-01 Phase-0.0b Duel] GPU={fp32_meta['gpu_name']} allow_tf32={fp32_meta['tf32_matmul']} task={args.task} arms={arm_list}", flush=True)

    # 5-key Arm Parity + Zero t=0 Leakage Hard Assertions
    arm_configs = {a: make_arm_config(args.task, a) for a in set(arm_list) | {"xpbd_ref", "ipc_ref"}}
    th.assert_arm_parity(arm_configs)
    obs_by_regime: dict[str, np.ndarray] = {}
    for rname, bk, sub in (("xpbd_8", "xpbd", 8), ("xpbd_16", "xpbd", 16), ("ipc_oracle", "ipc", 8)):
        env_tmp = BatchedClothTaskEnv(args.task, bk, 8, device, xpbd_substeps=sub, cfg=cfg, seed=0)
        try:
            st = env_tmp.sample_initial_states(eval_seeds[:8])
            obs_by_regime[rname] = env_tmp.reset_to_states(st).detach().cpu().numpy()
        finally:
            env_tmp.close()
    th.assert_zero_t0_leakage(obs_by_regime, atol=1e-6)
    print("[PASS] assert_arm_parity(5 keys) & assert_zero_t0_leakage(atol=1e-6)", flush=True)

    runs: dict[str, Any] = {}
    summary: dict[str, Any] = {}
    bg_wall_by_seed: dict[int, float] = {}

    # Run barrier_guard_rl before pure_ipc_ppo if both present so pure_ipc_ppo can also be capped at equal wall-clock!
    ordered_arms = [a for a in arm_list if a != "pure_ipc_ppo"] + (["pure_ipc_ppo"] if "pure_ipc_ppo" in arm_list else [])

    for arm_name in ordered_arms:
        ipc_srs, fast_srs, gaps, topo_brks, walls = [], [], [], [], []
        for tr_seed in probe_seeds:
            run_key = f"{args.task}__{arm_name}__s{tr_seed}"
            cap_wall = bg_wall_by_seed.get(tr_seed) if arm_name == "pure_ipc_ppo" else None
            model, obs_rms, tr_meta = train_duel_arm(
                args.task, arm_name, tr_seed, device, cfg,
                num_envs=(args.m_full_ipc if arm_name == "pure_ipc_small" else args.num_envs),
                n_updates=args.n_updates,
                m_full_ipc=args.m_full_ipc,
                max_wall_s=cap_wall,
            )
            if arm_name == "barrier_guard_rl":
                bg_wall_by_seed[tr_seed] = float(tr_meta["train_wall_s"])
            use_s1 = arm_name == "s1s2_dr_xpbd16"
            xpbd_sub = 16 if arm_name == "s1s2_dr_xpbd16" else 8
            ev = evaluate_policy_dual(
                args.task, model, obs_rms, xpbd_substeps=xpbd_sub, eval_seeds=eval_seeds,
                device=device, cfg=cfg, use_s1_cfl=use_s1, scripted=False,
            )
            runs[run_key] = {"train": tr_meta, "eval": ev}
            ipc_srs.append(ev["ipc_sr_pct"])
            fast_srs.append(ev["fast_sr_pct"])
            gaps.append(ev["collapse_gap_pp"])
            topo_brks.append(ev["fast_topo_break_ep_rate_pct"])
            walls.append(tr_meta["train_wall_s"])
            print(
                f"[DUEL {run_key}] IPC-SR={ev['ipc_sr_pct']:.1f}% (Fast={ev['fast_sr_pct']:.1f}%, GAP={ev['collapse_gap_pp']:+.1f}pp) "
                f"| TopoBrk={ev['fast_topo_break_ep_rate_pct']:.1f}% | wall={tr_meta['train_wall_s']:.1f}s "
                f"(ipc={tr_meta['ipc_wall_s']:.1f}s, frac={tr_meta['ipc_step_fraction_pct']:.1f}%, upd={tr_meta['updates_done']}, lam={tr_meta['final_lambda_dual']}, p+={tr_meta['p_pos_mean']}/p-={tr_meta['p_neg_mean']})",
                flush=True,
            )
        summary[arm_name] = {
            "mean_ipc_sr_pct": round(float(np.mean(ipc_srs)), 2),
            "mean_fast_sr_pct": round(float(np.mean(fast_srs)), 2),
            "mean_collapse_gap_pp": round(float(np.mean(gaps)), 2),
            "mean_topo_break_pct": round(float(np.mean(topo_brks)), 2),
            "mean_train_wall_s": round(float(np.mean(walls)), 2),
        }

    total_wall_s = time.perf_counter() - t_global
    payload = {
        "idea_id": "AR110-01",
        "phase": "phase00b_head_to_head_duel",
        "task": args.task,
        "hardware": fp32_meta,
        "kl_reduction_mode": "sum",
        "probe_seeds": probe_seeds,
        "eval_seeds": eval_seeds,
        "summary_by_arm": summary,
        "runs": runs,
        "total_wall_s": round(total_wall_s, 2),
        "total_gpuh": round(total_wall_s / 3600.0, 4),
    }
    th.atomic_write_json_no_bom(args.out_json, payload)
    print(f"[DONE] Phase-0.0b Duel wall={total_wall_s:.1f}s ({total_wall_s/3600.0:.4f} GPUh)", flush=True)
    for a, st in summary.items():
        print(f"  {a:22s} | IPC-SR={st['mean_ipc_sr_pct']:5.1f}% | Fast-SR={st['mean_fast_sr_pct']:5.1f}% | GAP={st['mean_collapse_gap_pp']:+6.1f}pp | TopoBrk={st['mean_topo_break_pct']:5.1f}% | wall={st['mean_train_wall_s']:5.1f}s", flush=True)


if __name__ == "__main__":
    main()
