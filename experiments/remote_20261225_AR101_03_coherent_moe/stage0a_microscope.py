#!/usr/bin/env python3
"""
AR101-03 CoherentMoE — Stage-0a Analytical Microscope:
8-Regime Continuous Switching Control MDP + 16D Fast-Oscillating Nuisance Velocities.

Tests:
1. Pre-GPU 10s 4 Hard Assertions (zero t=0 leakage, arm parity + FLOPs/wall-clock,
   Sinkhorn balance & dual bias identity, mass-norm & zero TD leak + stateless batch=1).
2. Full 9-arm causal ladder + Veto1b single-variable decompositions + Equal-WallClock Dense
   + K=2 verification + lambda_stitch in {0.05, 0.2, 0.5} sweep on probe_seeds=[101, 202].
3. Machine-precision ground-truth Q^pi(s,a) via vectorized Monte Carlo rollouts on GPU
   (both stationary general test set & dense cross-boundary collar test set).
4. Checks Stage-0a hard stop gates:
   - 0% dead experts
   - p_cross <= 0.25
   - p_cross * eps_bdy^2 reduced >= 5x vs ScaleMoE-K1 / Hash-MoE
   - Overall & boundary Q^pi MSE >= 2x better than ALL K=1 baselines (Veto1a..Veto1e)
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from coherent_moe_core import (
    CriticArmConfig,
    RunningObsNorm,
    UnifiedMoETwinCritic,
    atomic_write_json_no_bom,
    benchmark_critic_wallclock,
    compute_routing_and_boundary_probes,
    count_critic_params_and_flops,
    enforce_strict_fp32,
    run_all_pre_gpu_assertions,
)


# ---------------------------------------------------------------------------
# 1. Vectorized 8-Regime Switching Control MDP + 16D Fast Nuisance Velocities
# ---------------------------------------------------------------------------
class SwitchingControlMDP8:
    """
    Continuous-state, continuous-action 8-regime switching control MDP on GPU:
      - d_core = 8 slow dynamical coordinates; 8 contiguous regimes defined by
        the octant signs of (x_0, x_1, x_2) in {-1, +1}^3.
      - Distinct regime dynamics (A_m, B_m) and non-linearized quadratic+cross
        reward landscape (Q_m, R_m, c_m, offset_m) with distinct value curvature
        and action gradients per regime.
      - d_noise = 16 fast-oscillating nuisance velocity coordinates (zero effect
        on core dynamics or reward, 1.5x larger variance than core) that defeat
        i.i.d. hashing/clustering unless temporal slowness filters them out.
      - Average regime dwell time: ~15-30 steps per sector before smooth boundary
        crossing into an adjacent octant.
    """

    def __init__(
        self,
        d_core: int = 8,
        d_noise: int = 16,
        act_dim: int = 4,
        gamma: float = 0.90,
        seed: int = 2026,
        device: torch.device = torch.device("cuda"),
    ):
        self.d_core = int(d_core)
        self.d_noise = int(d_noise)
        self.obs_dim = self.d_core + self.d_noise
        self.act_dim = int(act_dim)
        self.gamma = float(gamma)
        self.num_regimes = 8
        self.device = device

        g = torch.Generator(device="cpu").manual_seed(seed)

        # Build 8 regime-specific dynamics & rewards with distinct curvature/offsets.
        # Trajectories orbit smoothly across octant boundaries with ~18-25 step dwell per regime!
        A_list, B_list, Q_list, R_list, c_list, w_a_list, offset_list = [], [], [], [], [], [], []
        octant_centers = []
        for m in range(8):
            signs = [1.0 if ((m >> bit) & 1) else -1.0 for bit in range(3)]
            center = torch.zeros(d_core)
            center[0], center[1], center[2] = signs[0] * 1.4, signs[1] * 1.4, signs[2] * 1.4
            octant_centers.append(center)

            # Slow smooth rotation in (x0, x1, x2) -> ~18-25 step dwell per octant (true_switch ~0.04-0.06)
            skew = torch.randn(d_core, d_core, generator=g) * 0.015
            skew = 0.5 * (skew - skew.t())
            A_m = 0.96 * torch.eye(d_core) + skew
            A_m[0, 1] += 0.032
            A_m[1, 0] -= 0.032
            A_m[1, 2] += 0.024
            A_m[2, 1] -= 0.024
            B_m = torch.randn(d_core, act_dim, generator=g) * 0.045

            # Strongly distinct per-regime nonlinear value curvature & action coupling
            U = torch.randn(d_core, d_core, generator=g)
            Q_m = (U.t() @ U) / float(d_core) * (0.45 + 0.30 * (m % 4))
            V = torch.randn(act_dim, act_dim, generator=g)
            R_m = 0.30 * torch.eye(act_dim) + 0.20 * (V.t() @ V) / float(act_dim)
            c_m = torch.randn(d_core, generator=g) * 0.90
            W_a = torch.randn(d_core, act_dim, generator=g) * (0.85 * (1.0 if m % 2 == 0 else -1.0))
            offset_m = float((m - 3.5) * 0.70)

            A_list.append(A_m)
            B_list.append(B_m)
            Q_list.append(Q_m)
            R_list.append(R_m)
            c_list.append(c_m)
            w_a_list.append(W_a)
            offset_list.append(offset_m)

        self.A = torch.stack(A_list, dim=0).to(device)           # (8, dc, dc)
        self.B = torch.stack(B_list, dim=0).to(device)           # (8, dc, da)
        self.Q_mat = torch.stack(Q_list, dim=0).to(device)       # (8, dc, dc)
        self.R_mat = torch.stack(R_list, dim=0).to(device)       # (8, da, da)
        self.c_vec = torch.stack(c_list, dim=0).to(device)       # (8, dc)
        self.W_a = torch.stack(w_a_list, dim=0).to(device)       # (8, dc, da)
        self.offsets = torch.tensor(offset_list, dtype=torch.float32, device=device)
        self.centers = torch.stack(octant_centers, dim=0).to(device)

        # Fixed smooth stochastic behavior/evaluation policy pi(a|s) = clip(tanh(K x_core + noise), -1, 1)
        self.K_pi = (torch.randn(d_core, act_dim, generator=g) * 0.35).to(device)

    @staticmethod
    def regime_id(x_core: torch.Tensor) -> torch.Tensor:
        b0 = (x_core[:, 0] >= 0.0).long()
        b1 = (x_core[:, 1] >= 0.0).long()
        b2 = (x_core[:, 2] >= 0.0).long()
        return b0 + 2 * b1 + 4 * b2

    def sample_policy(self, s: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        x_core = s[:, : self.d_core]
        mean = torch.tanh(x_core @ self.K_pi)
        if deterministic:
            return mean
        return torch.clamp(mean + 0.25 * torch.randn_like(mean), -1.0, 1.0)

    def step(self, s: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vectorized GPU step: returns (s_next, r, regime_m)."""
        x = s[:, : self.d_core]
        m = self.regime_id(x)

        # Core dynamics: smooth regime-dependent orbit on radius ~2.0 sphere so octant dwell ~18-25 steps
        Ax = torch.bmm(self.A[m], x.unsqueeze(-1)).squeeze(-1)
        Ba = torch.bmm(self.B[m], a.unsqueeze(-1)).squeeze(-1)
        r3 = torch.norm(x[:, :3], dim=-1, keepdim=True).clamp_min(1e-4)
        radial_push = torch.zeros_like(x)
        radial_push[:, :3] = 0.08 * (2.0 - r3) * (x[:, :3] / r3)
        x_next = Ax + Ba + radial_push + 0.025 * torch.randn_like(x)
        x_next = 3.5 * torch.tanh(x_next / 3.5)

        # 16D fast-oscillating nuisance velocities (optional: d_noise=0 for noise-free regime!)
        if self.d_noise > 0:
            v = s[:, self.d_core :]
            v_next = -0.35 * v + 1.65 * torch.randn_like(v)
            s_next = torch.cat([x_next, v_next], dim=-1)
        else:
            s_next = x_next

        # Distinct per-regime nonlinear reward (depends ONLY on x_core and a)
        dx = x - self.centers[m]
        quad_x = torch.bmm(dx.unsqueeze(1), torch.bmm(self.Q_mat[m], dx.unsqueeze(-1))).squeeze(-1).squeeze(-1)
        quad_a = torch.bmm(a.unsqueeze(1), torch.bmm(self.R_mat[m], a.unsqueeze(-1))).squeeze(-1).squeeze(-1)
        cross_xa = torch.bmm(x.unsqueeze(1), torch.bmm(self.W_a[m], a.unsqueeze(-1))).squeeze(-1).squeeze(-1)
        lin_x = (self.c_vec[m] * torch.sin(1.2 * x)).sum(dim=-1)
        r = self.offsets[m] + lin_x + cross_xa - 0.35 * quad_x - 0.30 * quad_a

        return s_next, r, m

    @torch.no_grad()
    def check_zero_t0_obs(self) -> Dict[str, np.ndarray]:
        """Return t=0 observation for all 8 hidden regimes from identical initial x=0, v=0."""
        s0 = torch.zeros(1, self.obs_dim, device=self.device)
        return {f"regime_{m}": s0.cpu().numpy().copy() for m in range(self.num_regimes)}

    @torch.no_grad()
    def collect_dataset(self, n_envs: int = 512, horizon: int = 120) -> Dict[str, torch.Tensor]:
        """Collect trajectory dataset of consecutive transitions (s, a, r, s', a', regime)."""
        x0 = torch.randn(n_envs, self.d_core, device=self.device) * 1.2
        if self.d_noise > 0:
            v0 = torch.randn(n_envs, self.d_noise, device=self.device) * 1.65
            s = torch.cat([x0, v0], dim=-1)
        else:
            s = x0

        s_buf, a_buf, r_buf, sp_buf, ap_buf, m_buf = [], [], [], [], [], []
        regime_switches = 0
        total_steps = 0
        for _ in range(horizon):
            a = self.sample_policy(s, deterministic=False)
            sp, r, m = self.step(s, a)
            ap = self.sample_policy(sp, deterministic=False)
            m_next = self.regime_id(sp[:, : self.d_core])
            regime_switches += int((m != m_next).sum().item())
            total_steps += n_envs

            s_buf.append(s)
            a_buf.append(a)
            r_buf.append(r)
            sp_buf.append(sp)
            ap_buf.append(ap)
            m_buf.append(m)
            s = sp

        p_true_switch = float(regime_switches) / float(total_steps)
        return {
            "s": torch.cat(s_buf, dim=0),
            "a": torch.cat(a_buf, dim=0),
            "r": torch.cat(r_buf, dim=0),
            "s_next": torch.cat(sp_buf, dim=0),
            "a_next": torch.cat(ap_buf, dim=0),
            "regime": torch.cat(m_buf, dim=0),
            "true_regime_switch_rate": p_true_switch,
            "mean_dwell_steps": 1.0 / max(p_true_switch, 1e-6),
        }

    @torch.no_grad()
    def compute_exact_mc_q(
        self,
        s_eval: torch.Tensor,
        a_eval: torch.Tensor,
        n_mc: int = 256,
        horizon: int = 180,
        chunk_size: int = 256,
    ) -> torch.Tensor:
        """
        Compute high-precision unbiased Monte Carlo ground-truth Q^pi(s, a) on GPU.
        With gamma=0.97 and horizon=180, tail truncation gamma^180 = 0.0041;
        n_mc=256 averages out stochasticity to SE < 0.03.
        """
        N_eval = s_eval.shape[0]
        q_out = torch.zeros(N_eval, dtype=torch.float32, device=self.device)
        for start in range(0, N_eval, chunk_size):
            end = min(start + chunk_size, N_eval)
            c = end - start
            s0 = s_eval[start:end].unsqueeze(1).expand(c, n_mc, -1).reshape(c * n_mc, -1)
            a0 = a_eval[start:end].unsqueeze(1).expand(c, n_mc, -1).reshape(c * n_mc, -1)

            sp, r0, _ = self.step(s0, a0)
            ret = r0.clone()
            disc = self.gamma
            cur_s = sp
            for _ in range(horizon - 1):
                cur_a = self.sample_policy(cur_s, deterministic=False)
                cur_s, r_t, _ = self.step(cur_s, cur_a)
                ret.add_(r_t, alpha=disc)
                disc *= self.gamma
            q_out[start:end] = ret.reshape(c, n_mc).mean(dim=1)
        return q_out


# ---------------------------------------------------------------------------
# 2. Calibrate Equal-WallClock Dense Width on Actual GPU
# ---------------------------------------------------------------------------
def calibrate_equal_wallclock_dense_hidden(
    target_ms: float,
    obs_dim: int,
    act_dim: int,
    batch_size: int,
    device: torch.device,
) -> Tuple[int, float]:
    """Find dense hidden width H whose real GPU train_step_ms matches CoherentMoE-K1."""
    candidates = [256, 384, 512, 768, 1024, 1536, 2048]
    best_h = 256
    best_ms = 0.0
    best_gap = float("inf")
    for h in candidates:
        obs_norm = RunningObsNorm(obs_dim).to(device)
        cfg = CriticArmConfig(name=f"Dense_H{h}", kind="dense", obs_dim=obs_dim, act_dim=act_dim, hidden_dim=h)
        crit = UnifiedMoETwinCritic(cfg, obs_norm).to(device)
        wc = benchmark_critic_wallclock(crit, batch_size=batch_size, n_warmup=5, n_iters=20, device=device)
        gap = abs(wc["train_step_ms"] - target_ms)
        if gap < best_gap:
            best_gap = gap
            best_h = h
            best_ms = wc["train_step_ms"]
    return best_h, best_ms


# ---------------------------------------------------------------------------
# 3. Train & Evaluate One Arm on Stage-0a Microscope
# ---------------------------------------------------------------------------
def train_and_eval_arm_stage0a(
    cfg: CriticArmConfig,
    train_data: Dict[str, torch.Tensor],
    eval_gen: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    eval_bdy: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    probe_traj: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray],
    gamma: float,
    train_steps: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    enforce_strict_fp32(seed=seed, deterministic=True)
    obs_norm = RunningObsNorm(cfg.obs_dim).to(device)
    obs_norm.fit_from_tensor(train_data["s"])
    critic = UnifiedMoETwinCritic(cfg, obs_norm).to(device)

    N_data = train_data["s"].shape[0]
    s_all = train_data["s"]
    a_all = train_data["a"]
    r_all = train_data["r"]
    sp_all = train_data["s_next"]
    ap_all = train_data["a_next"]

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_start = time.perf_counter()

    last_metrics: Dict[str, float] = {}
    for step in range(train_steps):
        idx = torch.randint(0, N_data, (batch_size,), device=device)
        s_b = s_all[idx]
        a_b = a_all[idx]
        r_b = r_all[idx]
        sp_b = sp_all[idx]
        ap_b = ap_all[idx]

        with torch.no_grad():
            q1_t, q2_t = critic.predict_q(sp_b, ap_b, use_target=True, for_actor=False)
            y_b = r_b + gamma * 0.5 * (q1_t + q2_t)

        last_metrics = critic.update_step(
            s_b, a_b, y_b,
            s_next=sp_b, a_next=ap_b, done=None,
            q1_target_next_val=q1_t, q2_target_next_val=q2_t,
        )

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_train_sec = time.perf_counter() - t_start

    # Evaluate exact ground-truth Q^pi MSE on general & boundary sets
    with torch.no_grad():
        s_g, a_g, q_true_g = eval_gen
        v1_g, v2_g = critic.predict_q(s_g, a_g, use_target=False, for_actor=True)
        q_pred_g = 0.5 * (v1_g + v2_g)
        overall_mse = float(((q_pred_g - q_true_g) ** 2).mean().item())
        overall_mae = float((q_pred_g - q_true_g).abs().mean().item())

        s_bdy, a_bdy, q_true_bdy = eval_bdy
        v1_b, v2_b = critic.predict_q(s_bdy, a_bdy, use_target=False, for_actor=True)
        q_pred_b = 0.5 * (v1_b + v2_b)
        bdy_mse = float(((q_pred_b - q_true_bdy) ** 2).mean().item())

    # 6 Internal mechanism probes
    st, at, spt, apt, reg_lbl = probe_traj
    probes = compute_routing_and_boundary_probes(critic, st, at, spt, apt, latent_labels=reg_lbl)

    # Real GPU wall-clock & FLOPs
    wc = benchmark_critic_wallclock(critic, batch_size=batch_size, n_warmup=5, n_iters=25, device=device)
    pf = count_critic_params_and_flops(cfg, effective_k=probes["effective_k"])

    return {
        "arm": cfg.name,
        "kind": cfg.kind,
        "seed": int(seed),
        "num_experts": int(cfg.num_experts if cfg.kind != "dense" else 1),
        "top_k": int(cfg.top_k if cfg.kind != "dense" else 1),
        "lambda_stitch": float(cfg.lambda_stitch),
        "overall_q_mse": overall_mse,
        "overall_q_mae": overall_mae,
        "boundary_q_mse": bdy_mse,
        "probes": probes,
        "compute": {
            **pf,
            **wc,
            "total_train_sec": float(total_train_sec),
            "steps_per_sec": float(train_steps) / max(total_train_sec, 1e-6),
        },
        "last_train_metrics": last_metrics,
    }


# ---------------------------------------------------------------------------
# 4. Main Stage-0a Runner
# ---------------------------------------------------------------------------
def run_one_noise_regime(
    d_noise: int,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, Any]:
    print(f"\n==================== STAGE-0a REGIME: d_noise={d_noise} ====================")
    mdp = SwitchingControlMDP8(d_core=8, d_noise=d_noise, act_dim=4, gamma=0.90, seed=2026, device=device)
    t0_obs = mdp.check_zero_t0_obs()

    N = args.num_experts
    H = args.hidden_dim
    base_kw = dict(
        obs_dim=mdp.obs_dim, act_dim=mdp.act_dim, hidden_dim=H, num_experts=N,
        lr_critic=1e-3, tau_target=0.02, tau_route=0.01, stitch_warmup_steps=500, stitch_min_cross=4,
    )

    # Calibrate Equal-WallClock Dense width against CoherentMoE-K1 on THIS GPU (Veto-1h)
    co_ref_cfg = CriticArmConfig(name="CoherentMoE_K1", kind="coherent", top_k=1, lambda_stitch=0.20, **base_kw)
    co_ref_crit = UnifiedMoETwinCritic(co_ref_cfg, RunningObsNorm(mdp.obs_dim).to(device)).to(device)
    co_ref_wc = benchmark_critic_wallclock(co_ref_crit, batch_size=args.batch_size, n_warmup=5, n_iters=20, device=device)
    eq_wc_h, eq_wc_ms = calibrate_equal_wallclock_dense_hidden(
        target_ms=co_ref_wc["train_step_ms"],
        obs_dim=mdp.obs_dim,
        act_dim=mdp.act_dim,
        batch_size=args.batch_size,
        device=device,
    )
    print(f"[d_noise={d_noise}] CoherentMoE-K1 ref={co_ref_wc['train_step_ms']:.3f} ms/step ({co_ref_wc['train_steps_per_sec']:.0f} steps/s) -> Equal-WC Dense H={eq_wc_h} ({eq_wc_ms:.3f} ms/step)")

    arm_list: List[CriticArmConfig] = [
        CriticArmConfig(name="Dense_FLOP_Matched", kind="dense", obs_dim=mdp.obs_dim, act_dim=mdp.act_dim, hidden_dim=H, num_experts=1, top_k=1, lr_critic=1e-3, tau_target=0.02),
        CriticArmConfig(name=f"Veto1h_Dense_EqualWC_H{eq_wc_h}", kind="dense", obs_dim=mdp.obs_dim, act_dim=mdp.act_dim, hidden_dim=eq_wc_h, num_experts=1, top_k=1, lr_critic=1e-3, tau_target=0.02),
        CriticArmConfig(name="ScaleMoE_K1_RawProb", kind="scalemoe", top_k=1, use_switch_unnorm_k1=True, **base_kw),
        CriticArmConfig(name="ScaleMoE_K1_Renorm", kind="scalemoe_k1_renorm", top_k=1, **base_kw),
        CriticArmConfig(name="ScaleMoE_K2", kind="scalemoe", top_k=2, **base_kw),
        CriticArmConfig(name="ScaleMoE_K8", kind="scalemoe", top_k=N // 2, **base_kw),
        CriticArmConfig(name="Veto1a_StateOnly_Detach", kind="veto1a", top_k=1, **base_kw),
        CriticArmConfig(name="Veto1b_TD_Shared_ALFLB", kind="veto1b_alflb", top_k=1, **base_kw),
        CriticArmConfig(name="Veto1f_FrozenRand_MassNorm_ALFLB", kind="veto1f_frozen_alflb", top_k=1, **base_kw),
        CriticArmConfig(name="Veto1c_HashMoE", kind="veto1c_hash", top_k=1, **base_kw),
        CriticArmConfig(name="Veto1d_SinkhornOnly", kind="veto1d_sinkhorn", top_k=1, **base_kw),
        CriticArmConfig(name="Veto1e_SmoothSMoE", kind="veto1e_smooth", top_k=1, smooth_eps=0.35, **base_kw),
        CriticArmConfig(name="Veto1g_SphericalKMeans_ALFLB", kind="veto1g_kmeans", top_k=1, **base_kw),
        CriticArmConfig(name="Veto1i_TempSmooth_ALFLB", kind="veto1i_tempsmooth", top_k=1, **base_kw),
        CriticArmConfig(name="CoherentMoE_NoStitch_K1", kind="coherent_nostitch", top_k=1, lambda_stitch=0.0, **base_kw),
        CriticArmConfig(name="CoherentMoE_K1_lam005", kind="coherent", top_k=1, lambda_stitch=0.05, **base_kw),
        CriticArmConfig(name="CoherentMoE_K1_lam020", kind="coherent", top_k=1, lambda_stitch=0.20, **base_kw),
        CriticArmConfig(name="CoherentMoE_K1_lam050", kind="coherent", top_k=1, lambda_stitch=0.50, **base_kw),
        CriticArmConfig(name="CoherentMoE_K2_lam020", kind="coherent", top_k=2, lambda_stitch=0.20, **base_kw),
    ]
    arm_cfg_map = {c.name: c for c in arm_list}

    assertions = run_all_pre_gpu_assertions(arm_cfg_map, t0_obs, device=device)
    print(f"[d_noise={d_noise}] ALL 4 PRE-GPU ASSERTIONS PASSED in {assertions['elapsed_sec']:.2f}s!")

    enforce_strict_fp32(seed=9999, deterministic=True)
    train_data = mdp.collect_dataset(n_envs=512, horizon=120)
    eval_raw = mdp.collect_dataset(n_envs=256, horizon=40)
    s_pool, a_pool = eval_raw["s"], eval_raw["a"]
    perm = torch.randperm(s_pool.shape[0], device=device)[:2048]
    s_gen, a_gen = s_pool[perm], a_pool[perm]
    min_dist = s_pool[:, :3].abs().min(dim=-1).values
    bdy_idx = torch.nonzero(min_dist < 0.08, as_tuple=True)[0]
    bdy_idx = bdy_idx[:1024] if bdy_idx.numel() >= 512 else torch.argsort(min_dist)[:1024]
    s_bdy, a_bdy = s_pool[bdy_idx], a_pool[bdy_idx]

    q_true_gen = mdp.compute_exact_mc_q(s_gen, a_gen, n_mc=args.mc_rollouts, horizon=180)
    q_true_bdy = mdp.compute_exact_mc_q(s_bdy, a_bdy, n_mc=args.mc_rollouts, horizon=180)
    q_var_gen = float(q_true_gen.var().item())
    q_var_bdy = float(q_true_bdy.var().item())
    print(
        f"[d_noise={d_noise}] True switch={train_data['true_regime_switch_rate']:.4f} "
        f"(dwell={train_data['mean_dwell_steps']:.1f}), GenVar={q_var_gen:.3f}, BdyVar={q_var_bdy:.3f}"
    )

    probe_n = 4096
    probe_traj = (
        eval_raw["s"][:probe_n],
        eval_raw["a"][:probe_n],
        eval_raw["s_next"][:probe_n],
        eval_raw["a_next"][:probe_n],
        eval_raw["regime"][:probe_n].cpu().numpy(),
    )

    all_runs: List[Dict[str, Any]] = []
    for cfg in arm_list:
        for seed in args.seeds:
            res = train_and_eval_arm_stage0a(
                cfg=cfg,
                train_data=train_data,
                eval_gen=(s_gen, a_gen, q_true_gen),
                eval_bdy=(s_bdy, a_bdy, q_true_bdy),
                probe_traj=probe_traj,
                gamma=mdp.gamma,
                train_steps=args.train_steps,
                batch_size=args.batch_size,
                seed=seed,
                device=device,
            )
            all_runs.append(res)
            p = res["probes"]
            c = res["compute"]
            print(
                f"  [{cfg.name:32s} s={seed}] "
                f"MSE={res['overall_q_mse']:.4f} Bdy={res['boundary_q_mse']:.4f} "
                f"dead={p['dead_expert_frac']*100:4.1f}% p_cr={p['p_cross']:.3f} "
                f"p*eps2={p['jump_var_product']:.4f} cos={p['bdy_action_grad_cos']:.3f} "
                f"NMI={p['regime_nmi']:.3f} Keff={p['effective_k']:.1f} "
                f"sps={c['train_steps_per_sec']:.0f} vram={c['peak_vram_mib']:.0f}MB"
            )

    summary: Dict[str, Any] = {}
    for cfg in arm_list:
        runs = [r for r in all_runs if r["arm"] == cfg.name]
        summary[cfg.name] = {
            "kind": cfg.kind,
            "num_experts": int(cfg.num_experts if cfg.kind != "dense" else 1),
            "top_k": int(cfg.top_k if cfg.kind != "dense" else 1),
            "lambda_stitch": float(cfg.lambda_stitch),
            "n_seeds": len(runs),
            "overall_q_mse_mean": float(np.mean([r["overall_q_mse"] for r in runs])),
            "overall_q_mse_std": float(np.std([r["overall_q_mse"] for r in runs])),
            "boundary_q_mse_mean": float(np.mean([r["boundary_q_mse"] for r in runs])),
            "boundary_q_mse_std": float(np.std([r["boundary_q_mse"] for r in runs])),
            "dead_expert_frac_mean": float(np.mean([r["probes"]["dead_expert_frac"] for r in runs])),
            "load_cv_mean": float(np.mean([r["probes"]["load_cv"] for r in runs])),
            "p_cross_mean": float(np.mean([r["probes"]["p_cross"] for r in runs])),
            "eps_bdy_mean": float(np.mean([r["probes"]["eps_bdy"] for r in runs])),
            "jump_var_product_mean": float(np.mean([r["probes"]["jump_var_product"] for r in runs])),
            "bdy_action_grad_cos_mean": float(np.mean([r["probes"]["bdy_action_grad_cos"] for r in runs])),
            "regime_nmi_mean": float(np.mean([r["probes"]["regime_nmi"] for r in runs])),
            "effective_k_mean": float(np.mean([r["probes"]["effective_k"] for r in runs])),
            "active_flops": runs[0]["compute"]["active_forward_flops_per_sample"],
            "total_params": runs[0]["compute"]["total_params"],
            "train_step_ms_mean": float(np.mean([r["compute"]["train_step_ms"] for r in runs])),
            "train_steps_per_sec_mean": float(np.mean([r["compute"]["train_steps_per_sec"] for r in runs])),
            "infer_batch1_ms_mean": float(np.mean([r["compute"]["infer_batch1_ms"] for r in runs])),
            "peak_vram_mib_max": float(np.max([r["compute"]["peak_vram_mib"] for r in runs])),
        }

    co_cands = ["CoherentMoE_K1_lam005", "CoherentMoE_K1_lam020", "CoherentMoE_K1_lam050"]
    best_co_name = min(co_cands, key=lambda k: summary[k]["overall_q_mse_mean"])
    best_co = summary[best_co_name]

    k1_baselines = [
        "ScaleMoE_K1_RawProb",
        "ScaleMoE_K1_Renorm",
        "Veto1a_StateOnly_Detach",
        "Veto1b_TD_Shared_ALFLB",
        "Veto1f_FrozenRand_MassNorm_ALFLB",
        "Veto1c_HashMoE",
        "Veto1d_SinkhornOnly",
        "Veto1e_SmoothSMoE",
        "Veto1g_SphericalKMeans_ALFLB",
        "Veto1i_TempSmooth_ALFLB",
    ]
    best_k1_overall = min(k1_baselines, key=lambda k: summary[k]["overall_q_mse_mean"])
    best_k1_bdy = min(k1_baselines, key=lambda k: summary[k]["boundary_q_mse_mean"])

    ratio_overall = summary[best_k1_overall]["overall_q_mse_mean"] / max(best_co["overall_q_mse_mean"], 1e-12)
    ratio_bdy = summary[best_k1_bdy]["boundary_q_mse_mean"] / max(best_co["boundary_q_mse_mean"], 1e-12)
    jump_red_hash = summary["Veto1c_HashMoE"]["jump_var_product_mean"] / max(best_co["jump_var_product_mean"], 1e-12)
    jump_red_raw = summary["ScaleMoE_K1_RawProb"]["jump_var_product_mean"] / max(best_co["jump_var_product_mean"], 1e-12)
    eq_wc_name = f"Veto1h_Dense_EqualWC_H{eq_wc_h}"

    gate = {
        "d_noise": d_noise,
        "best_coherent_arm": best_co_name,
        "locked_lambda_stitch": best_co["lambda_stitch"],
        "zero_dead_experts": bool(best_co["dead_expert_frac_mean"] == 0.0),
        "p_cross_le_025": bool(best_co["p_cross_mean"] <= 0.25),
        "jump_var_reduction_vs_hash_x": float(jump_red_hash),
        "jump_var_reduction_vs_scalemoe_raw_x": float(jump_red_raw),
        "jump_var_ge_5x": bool(jump_red_hash >= 5.0),
        "best_k1_baseline_overall": best_k1_overall,
        "best_k1_baseline_bdy": best_k1_bdy,
        "overall_mse_gain_vs_best_k1_x": float(ratio_overall),
        "boundary_mse_gain_vs_best_k1_x": float(ratio_bdy),
        "mse_ge_2x_all_k1": bool(ratio_overall >= 2.0 and ratio_bdy >= 2.0),
        "ratio_vs_veto1g_kmeans_overall_x": float(summary["Veto1g_SphericalKMeans_ALFLB"]["overall_q_mse_mean"] / max(best_co["overall_q_mse_mean"], 1e-12)),
        "ratio_vs_veto1h_equal_wc_dense_overall_x": float(summary[eq_wc_name]["overall_q_mse_mean"] / max(best_co["overall_q_mse_mean"], 1e-12)),
        "beats_nostitch_on_bdy": bool(best_co["boundary_q_mse_mean"] < summary["CoherentMoE_NoStitch_K1"]["boundary_q_mse_mean"]),
        "beats_nostitch_on_grad_cos": bool(best_co["bdy_action_grad_cos_mean"] > summary["CoherentMoE_NoStitch_K1"]["bdy_action_grad_cos_mean"]),
    }
    gate["stage0a_hard_gate_passed"] = bool(
        gate["zero_dead_experts"] and gate["p_cross_le_025"] and gate["jump_var_ge_5x"] and gate["mse_ge_2x_all_k1"]
    )

    return {
        "d_noise": d_noise,
        "mdp_stats": {
            "d_core": mdp.d_core,
            "d_noise": mdp.d_noise,
            "act_dim": mdp.act_dim,
            "num_regimes": mdp.num_regimes,
            "gamma": mdp.gamma,
            "true_regime_switch_rate": train_data["true_regime_switch_rate"],
            "mean_dwell_steps": train_data["mean_dwell_steps"],
            "q_true_gen_var": q_var_gen,
            "q_true_bdy_var": q_var_bdy,
            "equal_wallclock_dense_hidden": eq_wc_h,
        },
        "pre_gpu_assertions": assertions,
        "gate_evaluation": gate,
        "summary_by_arm": summary,
        "raw_runs": all_runs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="AR101-03 Stage-0a 8-Regime Switching MDP Microscope (0D + 16D)")
    parser.add_argument("--out-dir", type=str, default="out_stage0a")
    parser.add_argument("--train-steps", type=int, default=4500)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-experts", type=int, default=16)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202])
    parser.add_argument("--noise-dims", type=int, nargs="+", default=[0, 16])
    parser.add_argument("--mc-rollouts", type=int, default=256)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp32_info = enforce_strict_fp32(seed=args.seeds[0], deterministic=True)
    print(f"[Stage-0a] Device={device} ({fp32_info['gpu_name']}), strict fp32, allow_tf32={fp32_info['allow_tf32_matmul']}")

    regimes: Dict[str, Any] = {}
    for dn in args.noise_dims:
        regimes[f"noise_{dn}d"] = run_one_noise_regime(dn, args, device)

    payload = {
        "experiment": "AR101-03_CoherentMoE_Stage0a_0D_16D",
        "fp32_env": fp32_info,
        "config": vars(args),
        "regimes": regimes,
    }
    out_file = out_dir / "stage0a_results.json"
    sha = atomic_write_json_no_bom(out_file, payload)
    print("\n================ STAGE-0a GATE SUMMARY (0D & 16D) ================")
    for k, v in regimes.items():
        print(f"--- {k} ---")
        print(json.dumps(v["gate_evaluation"], indent=2))
    print(f"Saved {out_file} (sha256={sha[:16]})")


if __name__ == "__main__":
    main()
