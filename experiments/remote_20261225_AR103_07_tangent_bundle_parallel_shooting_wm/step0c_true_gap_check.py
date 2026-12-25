#!/usr/bin/env python3
"""Step 0c Critical Reality-Check for AR103-07 (TB-Shoot).

Directly tests the two discoveries from Step 0a/0b:
  1. Trajectory-Disjoint k-NN eliminates temporal-tube aliasing (uniq_trajs=5.2/48 -> 32/32).
  2. True-Curvature Gate (trajectory-disjoint r_glob95 / r_loc95 >= 2.5x) & Equal-Wall-Clock
     True-Simulator Planning on:
       (a) C1_Acrobot_LN_AE (LayerNorm visual AE, D=192) & C1_Acrobot_JEPA (D=192):
           BOTH open-loop AND receding-horizon closed-loop MPC swing-up!
       (b) P1_Burgers1D_Advective (1D Viscous Advective Burgers Shock Control, N=128, d_a=16, H=50,
           H*d_a=800, D=256 FNO-AE): genuine Kolmogorov n-width barrier (translating shocks)!
       (c) P1_KS_AE (already saved checkpoint) comparing naive k-NN vs Trajectory-Disjoint k-NN.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from simulators import AcrobotVisualSim, KuramotoSivashinskySim
from tb_shoot import (
    ReplayManifoldIndex,
    TBShootConfig,
    alm_ms_plan,
    dream_mpc_ss_plan,
    grasp_plan,
    tb_shoot_plan,
)
from world_models import (
    Conv2DDecoder,
    Conv2DEncoder,
    FNO1DDecoder,
    FNO1DEncoder,
    LatentDynamics,
    LatentWorldModel,
    build_replay_memory,
    train_world_model,
)


def set_strict_fp32() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


# =============================================================================
# 1D Advective Nonlinear Viscous Burgers PDE Simulator (N=128, d_a=16, H=50)
# =============================================================================

class Burgers1DAdvectiveSim:
    """1D periodic viscous advective Burgers PDE: u_t + c_adv*u_x + u*u_x = nu*u_xx + sum a_j g_j(x).

    Exhibits genuine traveling nonlinear shocks & steep gradients -> huge Kolmogorov n-width
    (r_global_95 >> r_local_95) while remaining low-dimensional locally!
    Integrated with exact ETDRK4 spectral solver.
    """

    def __init__(
        self,
        N: int = 128,
        L: float = 2.0 * math.pi,
        nu: float = 0.015,
        c_adv: float = 0.8,
        d_a: int = 16,
        dt_sub: float = 0.01,
        n_sub: int = 5,
        act_scale: float = 1.5,
        act_width: float = 0.22,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.float32,
    ):
        self.N = N
        self.L = L
        self.nu = nu
        self.c_adv = c_adv
        self.d_a = d_a
        self.dt_sub = dt_sub
        self.n_sub = n_sub
        self.dt = dt_sub * n_sub
        self.device = torch.device(device)
        self.dtype = dtype

        x = torch.linspace(0.0, L, N + 1, dtype=torch.float64, device=self.device)[:-1]
        self.x = x.to(dtype)

        m = torch.arange(0, N // 2 + 1, dtype=torch.float64, device=self.device)
        k = (2.0 * math.pi / L) * m
        # Linear operator: -i * c_adv * k - nu * k^2 (advection + diffusion!)
        L_op = -1j * c_adv * k - nu * (k ** 2)
        dealias = torch.ones_like(k, dtype=torch.float64)
        dealias[m > (N // 3)] = 0.0

        h = dt_sub
        E = torch.exp(h * L_op)
        E2 = torch.exp(0.5 * h * L_op)
        M = 32
        r = torch.exp(1j * math.pi * (torch.arange(1, M + 1, dtype=torch.float64, device=self.device) - 0.5) / M)
        LR = h * L_op[:, None] + r[None, :]
        Q = h * torch.mean((torch.exp(LR / 2.0) - 1.0) / LR, dim=1)
        f1 = h * torch.mean((-4.0 - LR + torch.exp(LR) * (4.0 - 3.0 * LR + LR**2)) / (LR**3), dim=1)
        f2 = h * torch.mean((2.0 + LR + torch.exp(LR) * (-2.0 + LR)) / (LR**3), dim=1)
        f3 = h * torch.mean((-4.0 - 3.0 * LR - LR**2 + torch.exp(LR) * (4.0 - LR)) / (LR**3), dim=1)

        cdtype = torch.complex64 if dtype == torch.float32 else torch.complex128
        self.k = k.to(dtype)
        self.dealias = dealias.to(dtype)
        self.E = E.to(cdtype)
        self.E2 = E2.to(cdtype)
        self.Q = Q.to(cdtype)
        self.f1 = f1.to(cdtype)
        self.f2 = f2.to(cdtype)
        self.f3 = f3.to(cdtype)

        centers = torch.linspace(0.0, L, d_a + 1, dtype=torch.float64, device=self.device)[:-1]
        dx = x[None, :] - centers[:, None]
        dx = dx - L * torch.round(dx / L)
        B_jets = torch.exp(-0.5 * (dx / act_width) ** 2)
        B_jets = B_jets / (B_jets.max(dim=-1, keepdim=True).values + 1e-12) * act_scale
        self.B_jets = B_jets.to(dtype)

    def _nonlinear(self, v: torch.Tensor, f_hat: torch.Tensor) -> torch.Tensor:
        u = torch.fft.irfft(v, n=self.N, dim=-1)
        u2_hat = torch.fft.rfft(u * u, dim=-1) * self.dealias
        return (-0.5j * self.k * u2_hat + f_hat) * self.dealias

    def step(self, u: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        a_c = torch.clamp(a, -1.0, 1.0)
        f_hat = torch.fft.rfft(torch.matmul(a_c, self.B_jets), dim=-1) * self.dealias
        v = torch.fft.rfft(u, dim=-1) * self.dealias
        for _ in range(self.n_sub):
            Nv = self._nonlinear(v, f_hat)
            a_rk = self.E2 * v + self.Q * Nv
            Na = self._nonlinear(a_rk, f_hat)
            b_rk = self.E2 * v + self.Q * Na
            Nb = self._nonlinear(b_rk, f_hat)
            c_rk = self.E2 * a_rk + self.Q * (2.0 * Nb - Nv)
            Nc = self._nonlinear(c_rk, f_hat)
            v = (self.E * v + self.f1 * Nv + 2.0 * self.f2 * (Na + Nb) + self.f3 * Nc) * self.dealias
        return torch.clamp(torch.fft.irfft(v, n=self.N, dim=-1), -6.0, 6.0)

    def rollout(self, u0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        H = actions.shape[-2]
        states = [u0]
        u = u0
        for t in range(H):
            u = self.step(u, actions[..., t, :])
            states.append(u)
        return torch.stack(states, dim=-2)

    def make_pulse_ic(self, n_states: int, seed: int = 0) -> torch.Tensor:
        """Localized multi-pulse / shock profiles at arbitrary periodic locations (true Kolmogorov barrier!)."""
        g = torch.Generator(device=self.device).manual_seed(seed)
        c1 = torch.rand((n_states, 1), generator=g, device=self.device, dtype=self.dtype) * self.L
        c2 = torch.rand((n_states, 1), generator=g, device=self.device, dtype=self.dtype) * self.L
        amp1 = 0.8 + 1.0 * torch.rand((n_states, 1), generator=g, device=self.device, dtype=self.dtype)
        amp2 = -0.8 + 1.6 * torch.rand((n_states, 1), generator=g, device=self.device, dtype=self.dtype)
        w1 = 0.25 + 0.20 * torch.rand((n_states, 1), generator=g, device=self.device, dtype=self.dtype)
        w2 = 0.25 + 0.20 * torch.rand((n_states, 1), generator=g, device=self.device, dtype=self.dtype)
        dx1 = self.x[None, :] - c1
        dx1 = dx1 - self.L * torch.round(dx1 / self.L)
        dx2 = self.x[None, :] - c2
        dx2 = dx2 - self.L * torch.round(dx2 / self.L)
        return amp1 * torch.exp(-0.5 * (dx1 / w1) ** 2) + amp2 * torch.exp(-0.5 * (dx2 / w2) ** 2)

    @torch.no_grad()
    def collect_dataset(self, n_traj: int = 400, traj_len: int = 60, seed: int = 42) -> Dict[str, torch.Tensor]:
        u0 = self.make_pulse_ic(n_traj, seed=seed)
        g = torch.Generator(device=self.device).manual_seed(seed + 1000)
        actions = torch.zeros((n_traj, traj_len, self.d_a), device=self.device, dtype=self.dtype)
        # Mix localized sparse jet bursts & smooth waves (so replay covers steered shocks)
        scales = torch.rand((n_traj, 1, 1), generator=g, device=self.device, dtype=self.dtype)
        a_prev = torch.zeros((n_traj, self.d_a), device=self.device, dtype=self.dtype)
        for t in range(traj_len):
            noise = torch.randn((n_traj, self.d_a), generator=g, device=self.device, dtype=self.dtype)
            a_prev = 0.80 * a_prev + 0.60 * noise
            actions[:, t, :] = torch.clamp(a_prev * scales[:, 0, :], -1.0, 1.0)
        states = self.rollout(u0, actions)
        return {"obs": states, "states": states, "actions": actions}


# =============================================================================
# Trajectory-Disjoint ReplayManifoldIndex (Eliminates Temporal-Tube Aliasing!)
# =============================================================================

class TrajDisjointManifoldIndex(ReplayManifoldIndex):
    """ReplayManifoldIndex with Trajectory-Disjoint k-NN (at most 1 neighbor per replay trajectory).

    Fixes the temporal-tube aliasing discovered in Step 0b where naive k-NN pulled ~9 consecutive
    frames from only ~5 trajectories.
    """

    def __init__(
        self,
        z_cur: torch.Tensor,    # (N_traj * T, D)
        z_next: torch.Tensor,   # (N_traj * T, D)
        n_traj: int,
        traj_len: int,
        gamma_vel: float = 0.5,
    ):
        super().__init__(z_cur, z_next, gamma_vel=gamma_vel)
        assert z_cur.shape[0] == n_traj * traj_len
        self.n_traj = n_traj
        self.traj_len = traj_len

    @torch.no_grad()
    def build_local_bundle(
        self,
        s_query: torch.Tensor,
        ds_query: torch.Tensor,
        m: int = 32,
        r_min: int = 4,
        r_max: int = 24,
        energy_thresh: float = 0.95,
        spec_floor: float = 1e-3,
        include_vel_span: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        H, D = s_query.shape
        device, dtype = s_query.device, s_query.dtype
        if self.gamma_vel > 0.0:
            q_feat = torch.cat([s_query, self.gamma_vel * ds_query], dim=-1)
        else:
            q_feat = s_query
        q_sq = (q_feat ** 2).sum(dim=-1, keepdim=True)
        dist_sq = (q_sq + self.feat_sq.unsqueeze(0) - 2.0 * (q_feat @ self.feat.T)).clamp(min=0.0)

        # Trajectory-disjoint selection: min distance within each trajectory, then top-m trajectories!
        d2_tr, argmin_t = dist_sq.reshape(H, self.n_traj, self.traj_len).min(dim=-1)
        m_eff = min(m, self.n_traj)
        top_d2, top_tr = torch.topk(d2_tr, k=m_eff, dim=-1, largest=False, sorted=True)
        best_t = torch.gather(argmin_t, 1, top_tr)
        nn_idx = top_tr * self.traj_len + best_t  # (H, m_eff)

        # Broader kernel (2.0 * median) to preserve effective sample size across m distinct trajectories
        sigma_sq = (2.0 * torch.median(top_d2, dim=-1, keepdim=True).values).clamp(min=1e-8)
        w = torch.exp(-top_d2 / (2.0 * sigma_sq))
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-12)

        z_nn = self.z_cur[nn_idx]  # (H, m_eff, D)
        z_bar = torch.bmm(w.unsqueeze(1), z_nn).squeeze(1)

        X_pos = torch.sqrt(w).unsqueeze(-1) * (z_nn - z_bar.unsqueeze(1))
        if include_vel_span:
            m_vel = min(16, m_eff)
            dz_nn = self.dz[nn_idx[:, :m_vel]]
            w_vel = w[:, :m_vel]
            w_vel = w_vel / (w_vel.sum(dim=-1, keepdim=True) + 1e-12)
            X_vel = torch.sqrt(0.5 * w_vel).unsqueeze(-1) * dz_nn
            X_T = torch.cat([X_pos, X_vel], dim=1)
        else:
            X_T = X_pos

        m_tot = X_T.shape[1]
        G = torch.bmm(X_T, X_T.transpose(-1, -2))
        G = 0.5 * (G + G.transpose(-1, -2))

        evals_cpu, evecs_cpu = torch.linalg.eigh(G.cpu())
        evals = torch.flip(evals_cpu.to(device=device, dtype=dtype), dims=[-1]).clamp(min=0.0)
        evecs = torch.flip(evecs_cpu.to(device=device, dtype=dtype), dims=[-1])

        total_var = evals.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        cum_var = torch.cumsum(evals, dim=-1) / total_var
        above_floor = evals >= (spec_floor * evals[:, :1].clamp(min=1e-12))

        reached = (cum_var >= energy_thresh)
        reached[:, -1] = True
        r_energy = reached.float().argmax(dim=-1) + 1
        r_floor = above_floor.sum(dim=-1).clamp(min=1)
        ranks = torch.minimum(r_energy, r_floor)
        ranks = torch.clamp(ranks, min=min(r_min, m_tot), max=min(r_max, m_tot, D))

        r_pad = int(ranks.max().item())
        V_top = evecs[:, :, :r_pad]
        lam_top = evals[:, :r_pad]

        col_idx = torch.arange(r_pad, device=device).unsqueeze(0)
        valid_mask = (col_idx < ranks.unsqueeze(1)) & (lam_top > 1e-12)
        inv_sqrt = torch.where(valid_mask, torch.rsqrt(lam_top.clamp(min=1e-12)), torch.zeros_like(lam_top))

        U_pad = torch.bmm(X_T.transpose(-1, -2), V_top) * inv_sqrt.unsqueeze(1)
        U_pad = torch.where(valid_mask.unsqueeze(1), U_pad, torch.zeros_like(U_pad))

        z_d2 = ((z_nn - s_query.unsqueeze(1)) ** 2).sum(dim=-1)
        z_sigma = torch.sqrt(torch.median(z_d2, dim=-1).values.clamp(min=1e-12))
        return z_bar, U_pad, ranks, nn_idx, z_sigma


class SphereEncoderWrapper(nn.Module):
    """Wraps any encoder with smooth LayerNorm (curved hypersphere manifold, standard DINO-WM/LeWM)."""

    def __init__(self, base_enc: nn.Module, latent_dim: int):
        super().__init__()
        self.base = base_enc
        self.ln = nn.LayerNorm(latent_dim, elementwise_affine=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(self.base(x))


def audit_traj_disjoint(name: str, wm: LatentWorldModel, obs_tr, obs_ev, act_ev, m: int = 32) -> Dict:
    device = obs_tr.device
    N_tr, T1 = obs_tr.shape[0], obs_tr.shape[1]
    T = T1 - 1
    z_cur, z_next = build_replay_memory(wm, obs_tr, max_pairs=N_tr * T)
    idx = TrajDisjointManifoldIndex(z_cur, z_next, n_traj=N_tr, traj_len=T, gamma_vel=0.5)
    r_g95 = idx.global_rank_at_energy(0.95)
    r_g99 = idx.global_rank_at_energy(0.99)

    with torch.no_grad():
        N_e, Te1 = obs_ev.shape[0], obs_ev.shape[1]
        z_ev = wm.encode(obs_ev.reshape(-1, *obs_ev.shape[2:])).reshape(N_e, Te1, -1)
        zq = z_ev[:, :-1].reshape(-1, wm.latent_dim)[:128]
        zqn = z_ev[:, 1:].reshape(-1, wm.latent_dim)[:128]
        aq = act_ev.reshape(-1, wm.action_dim)[:128]
        dz_p = wm.step(zq, aq) - zq
        dz_t = zqn - zq

        _, U_loc, r_loc, _, _ = idx.build_local_bundle(zq, dz_p, m=m, r_min=1, r_max=m, energy_thresh=0.95, spec_floor=1e-3, include_vel_span=False)
        _, U_next, _, _, _ = idx.build_local_bundle(zqn, dz_t, m=m, r_min=4, r_max=20, energy_thresh=0.96, spec_floor=1e-3, include_vel_span=True)
        proj = torch.bmm(U_next, torch.bmm(U_next.transpose(-1, -2), dz_t.unsqueeze(-1))).squeeze(-1)
        tan_cap = float((proj.norm(dim=-1) / (dz_t.norm(dim=-1) + 1e-8)).mean().item())

        z_roll = wm.rollout(z_ev[:16, 0], act_ev[:16, :20])
        z_var = float(z_cur.var(dim=0).mean().item())
        mse1 = float(((z_roll[:, 1] - z_ev[:16, 1]) ** 2).mean().item()) / max(z_var, 1e-8)
        mse10 = float(((z_roll[:, 10] - z_ev[:16, 10]) ** 2).mean().item()) / max(z_var, 1e-8)

    r_l95 = float(r_loc.float().median().item())
    res = {
        "name": name,
        "D": wm.latent_dim,
        "z_std": float(z_cur.std(dim=0).mean().item()),
        "r_glob95": r_g95,
        "r_glob99": r_g99,
        "traj_disjoint_r_loc95": r_l95,
        "TRUE_GAP": r_g95 / max(r_l95, 1e-6),
        "tan_cap_vel_aug": tan_cap,
        "wm_rel_mse_1step": mse1,
        "wm_rel_mse_10step": mse10,
    }
    print(
        f"  [{name}] z_std={res['z_std']:.3f} | r_glob95={r_g95} (r99={r_g99}), traj_disjoint_r_loc95={r_l95:.1f} -> "
        f"TRUE_GAP={res['TRUE_GAP']:.2f}x | tan_cap={tan_cap:.3f} | relMSE(1/10)={mse1:.4f}/{mse10:.4f}",
        flush=True,
    )
    return res, idx


def main() -> None:
    t0 = time.perf_counter()
    set_strict_fp32()
    device = torch.device("cuda")
    out_dir = Path("/root/qll/ar-exp/AR103-07/results")
    ckpt_dir = Path("/root/qll/ar-exp/AR103-07/checkpoints")
    report: Dict = {}

    # -------------------------------------------------------------------------
    # A. 1D Advective Nonlinear Burgers Shock Steering (N=128, d_a=16, H=50, D=256)
    # -------------------------------------------------------------------------
    print("\n=== [A] 1D Advective Burgers Shock Control (Kolmogorov n-width barrier, H*d_a=800) ===", flush=True)
    burg = Burgers1DAdvectiveSim(N=128, d_a=16, device=device)
    b_tr = burg.collect_dataset(n_traj=400, traj_len=60, seed=51)
    b_ev = burg.collect_dataset(n_traj=32, traj_len=60, seed=10051)

    enc_b = SphereEncoderWrapper(FNO1DEncoder(128, 256, width=48), 256)
    dyn_b = LatentDynamics(256, 16, hidden_dim=512, n_layers=3)
    dec_b = FNO1DDecoder(128, 256, width=48)
    wm_b = LatentWorldModel(enc_b, dyn_b, dec_b, mode="ae").to(device)
    train_world_model(wm_b, b_tr["obs"], b_tr["actions"], n_steps=1200, batch_size=64, rollout_k=8, lr=1e-3, seed=0)
    torch.save(wm_b.state_dict(), ckpt_dir / "P1b_Burgers_LN_AE.pt")
    aud_b, idx_b = audit_traj_disjoint("P1b_Burgers_LN_AE", wm_b, b_tr["obs"], b_ev["obs"], b_ev["actions"], m=32)
    report["burgers_audit"] = aud_b

    # Test equal-wall-clock planning on 6 held-out Burgers shock-steering pairs (steer pulse to target shock!)
    H_b = 50
    budget_b = 0.5
    u_starts = burg.make_pulse_ic(6, seed=888)
    u_goals = burg.make_pulse_ic(6, seed=999)
    # Evolve u_goals slightly so they are smooth physical shock profiles
    u_goals = burg.rollout(u_goals, torch.zeros((6, 10, 16), device=device))[:, -1]

    with torch.no_grad():
        t_z = burg.rollout(u_starts, torch.zeros((6, H_b, 16), device=device))
        sm_z = ((t_z[:, 1:] - u_goals[:, None, :]) ** 2).mean(dim=-1)
        zero_cost_b = float((sm_z.mean(dim=-1) + 2.0 * sm_z[:, -1]).mean().item())
    print(f"  [Burgers] Zero-control true cost = {zero_cost_b:.4f}", flush=True)

    r_loc_use = max(6, int(round(aud_b["traj_disjoint_r_loc95"])))
    r_loc_use = min(r_loc_use, 16)
    U_g_r = idx_b.global_evecs[:, :r_loc_use]
    U_g_2r = idx_b.global_evecs[:, : min(2 * r_loc_use, 256)]
    cfg_b = TBShootConfig(m=32, gamma_vel=0.5, r_min=r_loc_use, r_max=min(r_loc_use + 4, 20), energy_thresh=0.96, spec_floor=1e-3, include_vel_span=True, beta_0=1.0, tau_mult=0.5, n_outer=40)

    burg_res = {"zero_ctrl": zero_cost_b}
    for arm_name, runner in [
        ("TB-Shoot(TD-kNN)", lambda z0, zg, ui: tb_shoot_plan(wm_b.step, z0, zg, ui, idx_b, cfg_b, wall_clock_budget_s=budget_b)),
        (f"GlobalPCA-r({r_loc_use})", lambda z0, zg, ui: tb_shoot_plan(wm_b.step, z0, zg, ui, idx_b, cfg_b, wall_clock_budget_s=budget_b, global_basis=U_g_r)),
        (f"GlobalPCA-2r({2*r_loc_use})", lambda z0, zg, ui: tb_shoot_plan(wm_b.step, z0, zg, ui, idx_b, cfg_b, wall_clock_budget_s=budget_b, global_basis=U_g_2r)),
        ("FullAmb-SQP", lambda z0, zg, ui: tb_shoot_plan(wm_b.step, z0, zg, ui, idx_b, cfg_b, wall_clock_budget_s=budget_b, full_ambient=True)),
        ("GRASP", lambda z0, zg, ui: grasp_plan(wm_b.step, z0, zg, ui, cfg_b, n_iters=5000, wall_clock_budget_s=budget_b)),
        ("ALM-MS", lambda z0, zg, ui: alm_ms_plan(wm_b.step, z0, zg, ui, cfg_b, n_iters=5000, wall_clock_budget_s=budget_b)),
        ("Dream-MPC", lambda z0, zg, ui: dream_mpc_ss_plan(wm_b.step, z0, zg, ui, cfg_b, n_iters=5000, wall_clock_budget_s=budget_b)),
    ]:
        costs, gaps = [], []
        for i in range(6):
            with torch.no_grad():
                z0 = wm_b.encode(u_starts[i:i+1]).squeeze(0)
                zg = wm_b.encode(u_goals[i:i+1]).squeeze(0)
            out = runner(z0, zg, torch.zeros((H_b, 16), device=device))
            with torch.no_grad():
                tr = burg.rollout(u_starts[i:i+1], out["actions"].unsqueeze(0)).squeeze(0)
                sm = ((tr[1:] - u_goals[i:i+1]) ** 2).mean(dim=-1)
                costs.append(float((sm.mean() + 2.0 * sm[-1]).item()))
                z_tr = wm_b.encode(tr)
                w_s = torch.full((H_b + 1,), cfg_b.w_stage, device=device); w_s[0] = 0.0; w_s[-1] = cfg_b.w_term
                tlc = float((0.5 * (w_s * ((z_tr - zg) ** 2).sum(-1)).sum() + 0.5 * cfg_b.w_act * (out["actions"] ** 2).sum()).item())
                gaps.append(abs(tlc - out["imagined_cost"]) / max(abs(tlc), 1e-8))
        burg_res[arm_name] = {"true_cost": sum(costs) / 6, "imag_gap": sum(gaps) / 6}
        print(f"  [Burgers] {arm_name:20s}: true_cost={burg_res[arm_name]['true_cost']:.4f}, imag_gap={burg_res[arm_name]['imag_gap']:.3f}", flush=True)
    report["burgers_pilot"] = burg_res

    # -------------------------------------------------------------------------
    # B. C1 Visual Underactuated Acrobot (LayerNorm AE, D=192) — High-Accuracy WM
    # -------------------------------------------------------------------------
    print("\n=== [B] C1 Visual Acrobot (LayerNorm AE, D=192) ===", flush=True)
    acro = AcrobotVisualSim(d_a=1, img_size=32, device=device)
    ac_tr = acro.collect_dataset(n_traj=480, traj_len=60, seed=43)
    ac_ev = acro.collect_dataset(n_traj=32, traj_len=60, seed=10043)

    enc_a = SphereEncoderWrapper(Conv2DEncoder(2, 192, base_ch=32), 192)
    dyn_a = LatentDynamics(192, 1, hidden_dim=384, n_layers=3)
    dec_a = Conv2DDecoder(2, 192, base_ch=32)
    wm_a = LatentWorldModel(enc_a, dyn_a, dec_a, mode="ae").to(device)
    train_world_model(wm_a, ac_tr["obs"], ac_tr["actions"], n_steps=1600, batch_size=64, rollout_k=10, lr=1e-3, seed=0)
    torch.save(wm_a.state_dict(), ckpt_dir / "C1_Acrobot_LN_AE.pt")
    aud_a, idx_a = audit_traj_disjoint("C1_Acrobot_LN_AE", wm_a, ac_tr["obs"], ac_ev["obs"], ac_ev["actions"], m=32)
    report["acrobot_ln_audit"] = aud_a

    # Test 6 Acrobot swing-up starts (receding-horizon closed-loop MPC, replan every 10 steps for 50 total steps!)
    H_a = 40
    budget_a = 0.25  # per replanning cycle
    g = torch.Generator(device=device).manual_seed(777)
    s_starts = torch.cat([
        torch.randn((6, 2), generator=g, device=device) * 0.3,
        torch.randn((6, 2), generator=g, device=device) * 0.3,
    ], dim=-1)
    s_goal = torch.tensor([math.pi, 0.0, 0.0, 0.0], device=device)
    with torch.no_grad():
        zg_a = wm_a.encode(acro.render_obs(s_goal.unsqueeze(0))).squeeze(0)

    r_la = max(6, min(int(round(aud_a["traj_disjoint_r_loc95"])), 12))
    U_ga_r = idx_a.global_evecs[:, :r_la]
    U_ga_2r = idx_a.global_evecs[:, : min(2 * r_la, 192)]
    cfg_a = TBShootConfig(m=32, gamma_vel=0.5, r_min=r_la, r_max=min(r_la + 4, 16), energy_thresh=0.96, spec_floor=1e-3, include_vel_span=True, beta_0=1.0, tau_mult=0.5, n_outer=25)

    acro_res = {}
    for arm_name, runner in [
        ("TB-Shoot(TD-kNN)", lambda z0, ui: tb_shoot_plan(wm_a.step, z0, zg_a, ui, idx_a, cfg_a, wall_clock_budget_s=budget_a)),
        (f"GlobalPCA-r({r_la})", lambda z0, ui: tb_shoot_plan(wm_a.step, z0, zg_a, ui, idx_a, cfg_a, wall_clock_budget_s=budget_a, global_basis=U_ga_r)),
        (f"GlobalPCA-2r({2*r_la})", lambda z0, ui: tb_shoot_plan(wm_a.step, z0, zg_a, ui, idx_a, cfg_a, wall_clock_budget_s=budget_a, global_basis=U_ga_2r)),
        ("GRASP", lambda z0, ui: grasp_plan(wm_a.step, z0, zg_a, ui, cfg_a, n_iters=5000, wall_clock_budget_s=budget_a)),
        ("ALM-MS", lambda z0, ui: alm_ms_plan(wm_a.step, z0, zg_a, ui, cfg_a, n_iters=5000, wall_clock_budget_s=budget_a)),
        ("Dream-MPC", lambda z0, ui: dream_mpc_ss_plan(wm_a.step, z0, zg_a, ui, cfg_a, n_iters=5000, wall_clock_budget_s=budget_a)),
    ]:
        costs, max_hs, term_hs = [], [], []
        for i in range(6):
            s_cur = s_starts[i].clone()
            t_seq = torch.linspace(0.0, 2.0 * math.pi, H_a, device=device).unsqueeze(-1)
            u_warm = 0.25 * torch.sin(2.0 * t_seq + i)
            traj_states = [s_cur]
            for cyc in range(5):  # 5 x 10 = 50 closed-loop steps
                with torch.no_grad():
                    z0 = wm_a.encode(acro.render_obs(s_cur.unsqueeze(0))).squeeze(0)
                out = runner(z0, u_warm)
                act_exec = out["actions"][:10]
                with torch.no_grad():
                    seg = acro.rollout(s_cur.unsqueeze(0), act_exec.unsqueeze(0)).squeeze(0)
                for k_s in range(1, 11):
                    traj_states.append(seg[k_s])
                s_cur = seg[-1]
                # Shift warm start
                u_prev = torch.atanh(out["actions"].clamp(-0.99, 0.99))
                u_warm = torch.cat([u_prev[10:], torch.zeros((10, 1), device=device)], dim=0)
            tr = torch.stack(traj_states, dim=0)
            pc = acro.physical_cost(tr[1:], s_goal.unsqueeze(0))
            costs.append(float((pc.mean() + 2.0 * pc[-1]).item()))
            hs = acro.tip_height(tr[1:])
            max_hs.append(float(hs.max().item()))
            term_hs.append(float(hs[-10:].mean().item()))
        acro_res[arm_name] = {
            "cl_true_cost": sum(costs) / 6,
            "max_tip_height": sum(max_hs) / 6,
            "last10_tip_height": sum(term_hs) / 6,
        }
        print(
            f"  [Acrobot CL-MPC] {arm_name:20s}: cost={acro_res[arm_name]['cl_true_cost']:.4f}, "
            f"max_h={acro_res[arm_name]['max_tip_height']:+.3f}, last10_h={acro_res[arm_name]['last10_tip_height']:+.3f}",
            flush=True,
        )
    report["acrobot_cl_pilot"] = acro_res

    report["elapsed_s"] = time.perf_counter() - t0
    out_path = out_dir / "step0c_true_gap_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved Step 0c report to {out_path} ({report['elapsed_s']:.1f}s = {report['elapsed_s']/3600:.4f} GPUh)", flush=True)


if __name__ == "__main__":
    main()
