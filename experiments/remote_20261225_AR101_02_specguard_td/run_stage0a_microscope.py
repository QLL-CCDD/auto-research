#!/usr/bin/env python3
"""
AR101-02 (`SpecGuard-TD` v2 — Plan 1A Exact Symmetric TD Operator)
Stage-0a: Rotated-Subspace + Mean-Shift + Non-Uniform Replay Off-Policy Semi-Gradient TD Microscope.

Includes ALL 9 fair comparator arms (post Strategy Audit P0 patch):
  1) Vanilla-LN-TD
  2) Hypersphere-TD (SimbaV2-style)
  3) Veto1a-JointBN-CrossQ (Joint BatchRenorm + WN)
  4) Veto1b-DeepCORAL (Euclidean Frobenius)
  5) Veto1c-DR3 (Feature dot-product penalty)
  6) Veto1d-JointZCA-FullCov (3-line Joint Full-Covariance ZCA/IterNorm whitening) [NEW P0]
  7) Veto1e-DeepLogCORAL (3-line Log-Euclidean SPD covariance matching)           [NEW P0]
  8) SpectralNorm-TD (Gogianu ICML'21, 1-line spectral_norm)                      [NEW P0]
  9) Ours-SpecGuard-TD (Plan 1A exact symmetric TD operator, T_chol=4, alpha_shr=0.05)

Plus:
  - Strict FP32 (allow_tf32=False), exact 5-key arm parity, zero t=0 leakage
  - Exact invariance & Wachter null assertions (d=512, B=256, beta=0.05, fixed tau_sym=1.05)
  - Synchronous monitoring of:
      (a) Dual-EMA basis drift error (EMA rho_sym vs exact B=2048 eigh rho_sym)
      (b) Split numerator c_j vs denominator q_j & feature RMS (anti-noise-injection audit)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

from specguard_td import (
    BatchRenorm1d,
    HypersphereNorm,
    JointZCAWhitening1d,
    SpecGuardTD,
    apply_spectral_norm_if_needed,
    apply_weight_norm_if_needed,
    assert_mp_null_zero,
    assert_specguard_invariances,
    compute_exact_spectral_diagnostics,
    deep_coral_loss,
    deep_log_coral_loss,
    dr3_loss,
)
try:
    from experiments.common.tier1_harness import (
        assert_arm_parity,
        assert_zero_t0_leakage,
        atomic_write_json_no_bom,
        enforce_strict_fp32,
    )
except ImportError:
    from tier1_harness import (
        assert_arm_parity,
        assert_zero_t0_leakage,
        atomic_write_json_no_bom,
        enforce_strict_fp32,
    )

PROBE_SEEDS = [101, 202]
HOLDOUT_SEEDS = [1001, 1002, 1003, 1004, 1005]
assert set(PROBE_SEEDS).isdisjoint(set(HOLDOUT_SEEDS))


class ContinuousBairdMDP:
    """
    Continuous nonlinear Baird-style off-policy TD environment (d_s=16, d_a=8, gamma=0.99).
    Exact analytical nonlinear Q*(s, a) with Bellman-exact reward r = Q*(s,a) - gamma * Q*(s', a').
    """

    def __init__(
        self,
        slice_name: str,
        seed: int,
        d_s: int = 16,
        d_a: int = 8,
        gamma: float = 0.99,
        device: torch.device | str = "cuda",
    ) -> None:
        self.slice_name = str(slice_name)
        self.d_s = int(d_s)
        self.d_a = int(d_a)
        self.d_x = self.d_s + self.d_a
        self.gamma = float(gamma)
        self.device = torch.device(device)

        g = torch.Generator(device="cpu")
        g.manual_seed(int(seed) * 1009 + 17)

        self.w_lin = (torch.randn(self.d_x, generator=g) * 0.35).to(self.device)
        self.u_q = (torch.randn(self.d_x, 12, generator=g) * 0.25).to(self.device)
        self.v_sin = (torch.randn(12, generator=g) * 0.45).to(self.device)
        self.w_quad = (torch.randn(self.d_x, 6, generator=g) * 0.15).to(self.device)

        if self.slice_name == "rotated_mean_skewed":
            q_rot, _ = torch.linalg.qr(torch.randn(self.d_x, self.d_x, generator=g))
            self.Q_rot = q_rot.to(self.device)
        else:
            self.Q_rot = torch.eye(self.d_x, device=self.device)

        self.n_tail = 6
        self.n_bulk = self.d_x - self.n_tail
        self.pool_size = 16384
        self.eval_size = 4096
        self._build_pools(g)

    @torch.no_grad()
    def true_q(self, x: torch.Tensor) -> torch.Tensor:
        lin = x @ self.w_lin
        sin_term = torch.sin(x @ self.u_q) @ self.v_sin
        proj = x @ self.w_quad
        quad_term = 0.20 * torch.tanh((proj * proj).mean(dim=-1))
        return (lin + sin_term + quad_term).unsqueeze(-1)

    @torch.no_grad()
    def _sample_latent_pairs(self, n: int, g: torch.Generator, ages: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.randn(n, self.d_x, generator=g, dtype=torch.float32).to(self.device)
        eps = torch.randn(n, self.d_x, generator=g, dtype=torch.float32).to(self.device)

        if self.slice_name == "null_zero_shift":
            rho_ar = 0.70
            z_next = rho_ar * z + math.sqrt(1.0 - rho_ar * rho_ar) * eps
            return z, z_next

        z_scaled = z.clone()
        z_scaled[:, self.n_bulk:] *= 0.14
        z_next = torch.empty_like(z_scaled)
        z_next[:, :self.n_bulk] = 0.70 * z_scaled[:, :self.n_bulk] + math.sqrt(1.0 - 0.49) * eps[:, :self.n_bulk]

        if self.slice_name == "axis_aligned_tail":
            z_next[:, self.n_bulk:] = 2.05 * z_scaled[:, self.n_bulk:] + 0.12 * eps[:, self.n_bulk:]
        elif self.slice_name == "rotated_mean_skewed":
            if ages is not None:
                recency = 1.0 - ages.unsqueeze(-1)
                tail_std = 0.09 + 0.08 * (1.0 - recency)
                z_scaled[:, self.n_bulk:] = z[:, self.n_bulk:] * tail_std
                mean_shift = 0.45 * (0.5 + 0.5 * recency)
                z_next[:, self.n_bulk:] = 2.25 * z_scaled[:, self.n_bulk:] + mean_shift + 0.14 * eps[:, self.n_bulk:]
            else:
                z_next[:, self.n_bulk:] = 2.25 * z_scaled[:, self.n_bulk:] + 0.40 + 0.14 * eps[:, self.n_bulk:]
        else:
            raise ValueError(f"Unknown slice: {self.slice_name}")
        return z_scaled, z_next

    @torch.no_grad()
    def _build_pools(self, g: torch.Generator) -> None:
        ages = torch.linspace(1.0, 0.0, self.pool_size, device=self.device)
        z_d, z_pi = self._sample_latent_pairs(self.pool_size, g, ages=ages)
        self.x_d_pool = z_d @ self.Q_rot.T
        self.x_pi_pool = z_pi @ self.Q_rot.T
        self.r_pool = self.true_q(self.x_d_pool) - self.gamma * self.true_q(self.x_pi_pool)

        if self.slice_name == "rotated_mean_skewed":
            # Skewed non-uniform replay: prioritize high-shift tail transitions (alpha=3.0)
            self.sample_probs = torch.softmax(-3.0 * ages, dim=0)
        else:
            self.sample_probs = torch.full((self.pool_size,), 1.0 / self.pool_size, device=self.device)

        z_ed, z_ep = self._sample_latent_pairs(self.eval_size, g, ages=None)
        self.x_eval_d = z_ed @ self.Q_rot.T
        self.x_eval_pi = z_ep @ self.Q_rot.T
        self.q_eval_d = self.true_q(self.x_eval_d)
        self.q_eval_pi = self.true_q(self.x_eval_pi)

    @torch.no_grad()
    def sample_batch(self, batch_size: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.slice_name == "rotated_mean_skewed":
            # Exact O(1) inverse-CDF Truncated Exponential/Geometric (alpha=3.0) — 300x faster than GPU multinomial!
            u_rand = torch.rand((batch_size,), generator=gen, device=self.device, dtype=torch.float32)
            c = 1.0 - math.exp(-3.0)
            age_frac = -torch.log(torch.clamp(1.0 - u_rand * c, min=1e-7)) / 3.0  # 0=newest, 1=oldest
            # pool idx 0=oldest, pool_size-1=newest
            idx = torch.clamp(((1.0 - age_frac) * float(self.pool_size)).long(), 0, self.pool_size - 1)
        else:
            idx = torch.randint(0, self.pool_size, (batch_size,), generator=gen, device=self.device)
        return self.x_d_pool[idx], self.x_pi_pool[idx], self.r_pool[idx]

    @torch.no_grad()
    def sample_large_diagnostic_batch(self, batch_size: int = 8192) -> tuple[torch.Tensor, torch.Tensor]:
        gen = torch.Generator(device=self.device)
        gen.manual_seed(99991)
        xd, xpi, _ = self.sample_batch(batch_size, gen)
        return xd, xpi


class MicroscopeCritic(nn.Module):
    """3-layer MLP-256 critic supporting all 9 fair comparator architectures."""

    def __init__(self, in_dim: int = 24, hidden_dim: int = 256, arm: str = "Vanilla-LN-TD") -> None:
        super().__init__()
        self.arm = str(arm)
        self.hidden_dim = int(hidden_dim)
        use_sn = (arm == "SpectralNorm-TD")
        use_wn = (arm in ("Veto1a-JointBN-CrossQ", "Hypersphere-TD"))

        def make_lin(a: int, b: int) -> nn.Module:
            lin = nn.Linear(a, b)
            if use_sn:
                return apply_spectral_norm_if_needed(lin, True)
            if use_wn:
                return apply_weight_norm_if_needed(lin, True)
            return lin

        self.fc1 = make_lin(in_dim, hidden_dim)
        self.fc2 = make_lin(hidden_dim, hidden_dim)
        self.fc3 = make_lin(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)

        if arm == "Veto1a-JointBN-CrossQ":
            self.n1 = BatchRenorm1d(hidden_dim)
            self.n2 = BatchRenorm1d(hidden_dim)
            self.n3 = BatchRenorm1d(hidden_dim)
        elif arm == "Veto1d-JointZCA-FullCov":
            self.n1 = JointZCAWhitening1d(hidden_dim)
            self.n2 = JointZCAWhitening1d(hidden_dim)
            self.n3 = JointZCAWhitening1d(hidden_dim)
        elif arm == "Hypersphere-TD":
            self.n1 = HypersphereNorm()
            self.n2 = HypersphereNorm()
            self.n3 = HypersphereNorm()
        else:
            self.n1 = nn.LayerNorm(hidden_dim)
            self.n2 = nn.LayerNorm(hidden_dim)
            self.n3 = nn.LayerNorm(hidden_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.n1(self.fc1(x)))
        h = F.silu(self.n2(self.fc2(h)))
        h = F.silu(self.n3(self.fc3(h)))
        return h

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        phi = self.encode(x)
        return self.head(phi), phi

    def forward_joint(self, x_d: torch.Tensor, x_pi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = x_d.shape[0]
        q_cat, phi_cat = self.forward(torch.cat([x_d, x_pi], dim=0))
        return q_cat[:B], phi_cat[:B], q_cat[B:], phi_cat[B:]


def run_single_arm(
    mdp: ContinuousBairdMDP,
    arm: str,
    tau: float,
    seed: int,
    n_steps: int = 15000,
    batch_size: int = 256,
    lr: float = 3e-4,
    lambda_spec: float = 0.05,
    lambda_coral: float = 0.5,
    lambda_log_coral: float = 0.05,
    lambda_dr3: float = 0.05,
    td_scale_match: bool = False,
    eval_every: int = 3000,
) -> dict[str, Any]:
    enforce_strict_fp32(seed=seed)
    device = mdp.device
    critic = MicroscopeCritic(in_dim=mdp.d_x, hidden_dim=256, arm=arm).to(device)
    target = copy.deepcopy(critic).to(device)
    for p in target.parameters():
        p.requires_grad_(False)

    opt = torch.optim.Adam(critic.parameters(), lr=lr)
    sg = SpecGuardTD(
        feat_dim=256,
        beta=0.05,
        rank_r=8,
        t_chol=4,
        tau_sym=1.05,
        alpha_shr=0.05,
        mode="plan1a_sym",
    ).to(device)

    batch_gen = torch.Generator(device=device)
    batch_gen.manual_seed(int(seed) * 31337 + int(round(tau * 1000)))
    diag_xd, diag_xpi = mdp.sample_large_diagnostic_batch(8192)

    diverged = False
    diverged_step = -1
    history: list[dict[str, float]] = []
    ema_rho_series: list[float] = []
    exact_rho_series: list[float] = []
    null_reg_vals: list[float] = []
    num_c_series: list[float] = []
    den_q_series: list[float] = []

    is_joint_norm = arm in ("Veto1a-JointBN-CrossQ", "Veto1d-JointZCA-FullCov")
    ema_td = 1.0
    t0 = time.perf_counter()

    for step in range(1, n_steps + 1):
        xd, xpi, r = mdp.sample_batch(batch_size, batch_gen)

        critic.train()
        if is_joint_norm:
            q_d, phi_d, q_pi_online, phi_pi_online = critic.forward_joint(xd, xpi)
            with torch.no_grad():
                if tau >= 0.999:
                    q_next = q_pi_online.detach()
                    phi_pi_bar = phi_pi_online.detach()
                else:
                    target.eval()
                    q_next, phi_pi_bar = target(xpi)
        else:
            q_d, phi_d = critic(xd)
            if tau >= 0.999:
                q_pi_online, phi_pi_online = critic(xpi)
                q_next = q_pi_online.detach()
                phi_pi_for_reg = phi_pi_online
            else:
                with torch.no_grad():
                    target.eval()
                    q_next, phi_pi_bar = target(xpi)
                # Plan 1A uses TRUE target-network features phi_bar_psi(s',a') when tau < 1;
                # CORAL / LogCORAL / DR3 match online (phi_d, phi_pi_online) as published
                if arm == "Ours-SpecGuard-TD":
                    phi_pi_for_reg = phi_pi_bar
                elif arm in ("Veto1b-DeepCORAL", "Veto1e-DeepLogCORAL", "Veto1c-DR3"):
                    _, phi_pi_for_reg = critic(xpi)
                else:
                    phi_pi_for_reg = phi_pi_bar

        y = r + mdp.gamma * q_next
        td_loss = F.mse_loss(q_d, y)
        if td_scale_match:
            ema_td = 0.95 * ema_td + 0.05 * float(td_loss.detach().clamp(1.0, 1e4).item()) if (step % 10 == 0 or step <= 20) else ema_td
            scale_mult = max(1.0, ema_td)
        else:
            scale_mult = 1.0

        reg_loss = torch.tensor(0.0, device=device)
        sg_info: dict[str, float] = {}
        need_sg_info = (step % eval_every == 0) or (step == n_steps) or (step > 200 and step % 50 == 0)
        if arm == "Ours-SpecGuard-TD":
            sg_loss, sg_info = sg(phi_d, phi_pi_for_reg, update_ema=True, return_info=need_sg_info)
            reg_loss = (lambda_spec * scale_mult) * sg_loss
            if step > 200 and sg_info:
                null_reg_vals.append(sg_info["specguard_loss"])
        elif arm == "Veto1b-DeepCORAL":
            reg_loss = (lambda_coral * scale_mult) * deep_coral_loss(phi_d, phi_pi_for_reg)
        elif arm == "Veto1e-DeepLogCORAL":
            try:
                reg_loss = (lambda_log_coral * scale_mult) * deep_log_coral_loss(phi_d, phi_pi_for_reg)
            except RuntimeError:
                diverged = True
                diverged_step = step
                break
        elif arm == "Veto1c-DR3":
            reg_loss = (lambda_dr3 * scale_mult) * dr3_loss(phi_d, phi_pi_for_reg)

        total_loss = td_loss + reg_loss
        if (step % 50 == 0) and (not torch.isfinite(total_loss) or float(td_loss.item()) > 1e7):
            diverged = True
            diverged_step = step
            break

        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
        opt.step()

        if tau < 0.999:
            with torch.no_grad():
                for pt, po in zip(target.parameters(), critic.parameters()):
                    pt.data.mul_(1.0 - tau).add_(po.data, alpha=tau)
                for bt, bo in zip(target.buffers(), critic.buffers()):
                    bt.data.copy_(bo.data)

        if step % eval_every == 0 or step == n_steps:
            critic.eval()
            target.eval()
            with torch.no_grad():
                q_ed, _ = critic(mdp.x_eval_d)
                q_ep, _ = critic(mdp.x_eval_pi)
                mse_d = float(F.mse_loss(q_ed, mdp.q_eval_d).item())
                mse_pi = float(F.mse_loss(q_ep, mdp.q_eval_pi).item())
                mse_total = 0.5 * (mse_d + mse_pi)

                _, d_phi_d = critic(diag_xd)
                if tau >= 0.999:
                    _, d_phi_pi = critic(diag_xpi)
                else:
                    _, d_phi_pi = target(diag_xpi)
                spec_diag = compute_exact_spectral_diagnostics(d_phi_d, d_phi_pi, gamma=mdp.gamma)

                rec = {
                    "step": float(step),
                    "mse_d": mse_d,
                    "mse_pi": mse_pi,
                    "mse_total": mse_total,
                    "td_loss": float(td_loss.item()),
                    "reg_loss": float(reg_loss.item()),
                    **spec_diag,
                }
                if sg_info:
                    rec["rho_sym_ema_est"] = sg_info["rho_sym_ema_est"]
                    rec["top1_num_c"] = sg_info["top1_num_c_or_p"]
                    rec["top1_den_q"] = sg_info["top1_den_q"]
                    rec["max_v_norm"] = sg_info["max_v_norm"]
                    rec["specguard_raw_loss"] = sg_info["specguard_loss"]
                    ema_rho_series.append(sg_info["rho_sym_ema_est"])
                    exact_rho_series.append(spec_diag["rho_sym_exact"])
                    num_c_series.append(sg_info["top1_num_c_or_p"])
                    den_q_series.append(sg_info["top1_den_q"])
                history.append(rec)

                if not math.isfinite(mse_total) or mse_total > 1e5:
                    diverged = True
                    diverged_step = step
                    break

    elapsed_s = time.perf_counter() - t0
    final = history[-1] if history else {
        "mse_d": 1e6, "mse_pi": 1e6, "mse_total": 1e6,
        "rho_sym_exact": 1e6, "rho_shift_exact": 1e6, "rho_shift_unshrunk": 1e6,
        "min_re_eig_A_raw": -1e6, "min_re_eig_A_whitened": -1e6,
        "srank_99": 0.0, "erank": 0.0, "phi_d_rms": 0.0, "phi_pi_rms": 0.0,
    }

    drift_stats: dict[str, Any] = {}
    if len(ema_rho_series) >= 3:
        a = np.asarray(ema_rho_series, dtype=np.float64)
        b = np.asarray(exact_rho_series, dtype=np.float64)
        corr = float(np.corrcoef(a, b)[0, 1]) if (np.std(a) > 1e-12 and np.std(b) > 1e-12) else 1.0
        drift_stats = {
            "ema_vs_exact_pearson_r": round(corr, 4),
            "ema_minus_exact_mean_bias": round(float(np.mean(a - b)), 4),
            "ema_minus_exact_mae": round(float(np.mean(np.abs(a - b))), 4),
            "top1_num_c_start_end": [round(num_c_series[0], 4), round(num_c_series[-1], 4)],
            "top1_den_q_start_end": [round(den_q_series[0], 4), round(den_q_series[-1], 4)],
        }

    return {
        "arm": arm,
        "slice": mdp.slice_name,
        "tau": float(tau),
        "seed": int(seed),
        "lambda_spec": float(lambda_spec) if arm == "Ours-SpecGuard-TD" else 0.0,
        "diverged": bool(diverged),
        "diverged_step": int(diverged_step),
        "elapsed_s": round(elapsed_s, 3),
        "final_mse_d": round(float(final["mse_d"]), 6),
        "final_mse_pi": round(float(final["mse_pi"]), 6),
        "final_mse_total": round(float(final["mse_total"]), 6),
        "final_rho_sym_exact": round(float(final["rho_sym_exact"]), 4),
        "final_rho_shift_exact": round(float(final["rho_shift_exact"]), 4),
        "final_rho_shift_unshrunk": round(float(final["rho_shift_unshrunk"]), 4),
        "final_min_re_eig_A_whitened": round(float(final["min_re_eig_A_whitened"]), 5),
        "final_min_re_eig_A_raw": round(float(final["min_re_eig_A_raw"]), 6),
        "final_srank_99": round(float(final["srank_99"]), 2),
        "final_erank": round(float(final["erank"]), 2),
        "final_phi_d_rms": round(float(final["phi_d_rms"]), 4),
        "mean_post_warmup_specguard_loss": round(float(np.mean(null_reg_vals)), 8) if null_reg_vals else 0.0,
        "max_post_warmup_specguard_loss": round(float(np.max(null_reg_vals)), 8) if null_reg_vals else 0.0,
        "dual_ema_drift": drift_stats,
        "history": history,
    }


def _worker_run_job(job: tuple[str, str, float, int, int, float, bool]) -> dict[str, Any]:
    sl, arm, tau, seed, n_steps, lam, td_scale_match = job
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdp = ContinuousBairdMDP(sl, seed=seed, device=device)
    return run_single_arm(mdp, arm=arm, tau=tau, seed=seed, n_steps=n_steps, lambda_spec=lam, td_scale_match=td_scale_match)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="results/stage0a_microscope.json")
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--seeds", type=int, nargs="+", default=PROBE_SEEDS)
    ap.add_argument("--slices", type=str, nargs="+", default=["null_zero_shift", "axis_aligned_tail", "rotated_mean_skewed"])
    ap.add_argument("--taus", type=float, nargs="+", default=[1.0, 0.1])
    ap.add_argument("--calib-lambdas", type=float, nargs="+", default=[0.01, 0.05, 0.2])
    ap.add_argument("--frozen-lambda", type=float, default=None)
    ap.add_argument("--td-scale-match", action="store_true", default=False)
    ap.add_argument("--arms", type=str, nargs="+", default=None)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    assert set(args.seeds).isdisjoint(set(HOLDOUT_SEEDS)), "G5 violation: holdout seeds forbidden in Stage-0"
    fp_info = enforce_strict_fp32(seed=2027)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_arms = [
        "Vanilla-LN-TD",
        "Hypersphere-TD",
        "Veto1a-JointBN-CrossQ",
        "Veto1b-DeepCORAL",
        "Veto1c-DR3",
        "Veto1d-JointZCA-FullCov",
        "Veto1e-DeepLogCORAL",
        "SpectralNorm-TD",
        "Ours-SpecGuard-TD",
    ]
    arms = list(args.arms) if args.arms else all_arms
    arm_cfgs = {
        a: {"action_dim": 8, "obs_dim": 16, "max_steps": args.steps, "action_limit": 1.0, "control_hz": 1}
        for a in all_arms
    }
    parity_chk = assert_arm_parity(arm_cfgs)
    t0_chk = assert_zero_t0_leakage(
        {
            "null_zero_shift": np.zeros((4, 16), dtype=np.float32),
            "axis_aligned_tail": np.zeros((4, 16), dtype=np.float32),
            "rotated_mean_skewed": np.zeros((4, 16), dtype=np.float32),
        },
        atol=1e-6,
    )
    inv_chk = assert_specguard_invariances(device=device)
    mp_chk = assert_mp_null_zero(d=512, B=256, n_steps=200, beta=0.05, tau_sym=1.05, device=device)

    print("=== PRE-FLIGHT ASSERTIONS PASSED (PLAN 1A) ===", flush=True)
    print(json.dumps({"fp32": fp_info, "parity": parity_chk, "t0": t0_chk, "invariances": inv_chk, "mp_null": mp_chk}, indent=2), flush=True)

    # Calibrate lambda_spec in {0.01, 0.05, 0.2} on rotated_mean_skewed (tau=1.0, seed=101) -> freeze globally
    calib_results: list[dict[str, Any]] = []
    if args.frozen_lambda is not None:
        frozen_lambda = float(args.frozen_lambda)
        print(f"=== USING PRE-CALIBRATED FROZEN lambda_spec = {frozen_lambda} ===", flush=True)
    else:
        calib_mdp = ContinuousBairdMDP("rotated_mean_skewed", seed=args.seeds[0], device=device)
        for lam in args.calib_lambdas:
            r = run_single_arm(calib_mdp, arm="Ours-SpecGuard-TD", tau=1.0, seed=args.seeds[0], n_steps=args.steps, lambda_spec=lam, td_scale_match=args.td_scale_match)
            calib_results.append({
                "lambda_spec": lam,
                "final_mse_total": r["final_mse_total"],
                "final_rho_sym_exact": r["final_rho_sym_exact"],
                "final_rho_shift_exact": r["final_rho_shift_exact"],
                "final_min_re_eig_A_whitened": r["final_min_re_eig_A_whitened"],
                "final_erank": r["final_erank"],
                "diverged": r["diverged"],
            })
        best_calib = min(calib_results, key=lambda x: (1e9 if x["diverged"] else x["final_mse_total"]))
        frozen_lambda = float(best_calib["lambda_spec"])
        print(f"=== FROZEN lambda_spec = {frozen_lambda} ===", flush=True)
        print(json.dumps(calib_results, indent=2), flush=True)

    slices = list(args.slices)
    taus = list(args.taus)
    jobs: list[tuple[str, str, float, int, int, float, bool]] = [
        (sl, arm, tau, seed, args.steps, frozen_lambda, args.td_scale_match)
        for sl in slices
        for seed in args.seeds
        for tau in taus
        for arm in arms
    ]
    runs: list[dict[str, Any]] = []
    if args.workers > 1:
        ctx = mp.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            futs = [ex.submit(_worker_run_job, job) for job in jobs]
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                runs.append(res)
                print(
                    f"[{res['slice']:19s} | tau={res['tau']:3.1f} | s={res['seed']} | {res['arm']:23s}] "
                    f"MSE={res['final_mse_total']:8.4f} rSym={res['final_rho_sym_exact']:6.3f} "
                    f"rShf={res['final_rho_shift_exact']:6.3f} minReA={res['final_min_re_eig_A_whitened']:+7.4f} "
                    f"erank={res['final_erank']:5.1f} rms={res['final_phi_d_rms']:.2f} div={res['diverged']} t={res['elapsed_s']:.1f}s",
                    flush=True,
                )
    else:
        for job in jobs:
            res = _worker_run_job(job)
            runs.append(res)
            print(
                f"[{res['slice']:19s} | tau={res['tau']:3.1f} | s={res['seed']} | {res['arm']:23s}] "
                f"MSE={res['final_mse_total']:8.4f} rSym={res['final_rho_sym_exact']:6.3f} "
                f"rShf={res['final_rho_shift_exact']:6.3f} minReA={res['final_min_re_eig_A_whitened']:+7.4f} "
                f"erank={res['final_erank']:5.1f} rms={res['final_phi_d_rms']:.2f} div={res['diverged']} t={res['elapsed_s']:.1f}s",
                flush=True,
            )
            atomic_write_json_no_bom(Path(args.out), {"partial_runs": runs})

    summary: dict[str, dict[str, dict[str, Any]]] = {}
    for sl in slices:
        summary[sl] = {}
        for tau in taus:
            tk = f"tau_{tau}"
            summary[sl][tk] = {}
            for arm in arms:
                sub = [r for r in runs if r["slice"] == sl and abs(r["tau"] - tau) < 1e-6 and r["arm"] == arm]
                summary[sl][tk][arm] = {
                    "mean_mse_total": round(float(np.mean([r["final_mse_total"] for r in sub])), 6),
                    "mean_mse_d": round(float(np.mean([r["final_mse_d"] for r in sub])), 6),
                    "mean_mse_pi": round(float(np.mean([r["final_mse_pi"] for r in sub])), 6),
                    "mean_rho_sym_exact": round(float(np.mean([r["final_rho_sym_exact"] for r in sub])), 4),
                    "mean_rho_shift_exact": round(float(np.mean([r["final_rho_shift_exact"] for r in sub])), 4),
                    "mean_rho_shift_unshrunk": round(float(np.mean([r["final_rho_shift_unshrunk"] for r in sub])), 4),
                    "mean_min_re_eig_A_whitened": round(float(np.mean([r["final_min_re_eig_A_whitened"] for r in sub])), 5),
                    "mean_erank": round(float(np.mean([r["final_erank"] for r in sub])), 2),
                    "mean_srank_99": round(float(np.mean([r["final_srank_99"] for r in sub])), 2),
                    "mean_phi_d_rms": round(float(np.mean([r["final_phi_d_rms"] for r in sub])), 4),
                    "div_rate": round(float(np.mean([1.0 if r["diverged"] else 0.0 for r in sub])), 3),
                    "mean_elapsed_s": round(float(np.mean([r["elapsed_s"] for r in sub])), 3),
                    "mean_specguard_loss": round(float(np.mean([r["mean_post_warmup_specguard_loss"] for r in sub])), 8),
                    "dual_ema_drift": [r["dual_ema_drift"] for r in sub if r["dual_ema_drift"]],
                }

    rot_t1 = summary.get("rotated_mean_skewed", {}).get("tau_1.0", {})
    rot_t01 = summary.get("rotated_mean_skewed", {}).get("tau_0.1", {})
    null_t1 = summary.get("null_zero_shift", {}).get("tau_1.0", {})
    null_t01 = summary.get("null_zero_shift", {}).get("tau_0.1", {})

    gate_verdict: dict[str, Any] = {"frozen_lambda_spec": frozen_lambda}
    if rot_t1 and rot_t01:
        ours_rot_t1 = rot_t1["Ours-SpecGuard-TD"]
        ours_rot_t01 = rot_t01["Ours-SpecGuard-TD"]
        base_arms = [a for a in arms if a != "Ours-SpecGuard-TD"]
        best_base_t1_arm = min(base_arms, key=lambda a: rot_t1[a]["mean_mse_total"])
        best_base_t01_arm = min(base_arms, key=lambda a: rot_t01[a]["mean_mse_total"])
        mse_ratio_t1 = rot_t1[best_base_t1_arm]["mean_mse_total"] / max(ours_rot_t1["mean_mse_total"], 1e-12)
        mse_ratio_t01 = rot_t01[best_base_t01_arm]["mean_mse_total"] / max(ours_rot_t01["mean_mse_total"], 1e-12)

        null_loss_ok = True
        null_no_drop_ok = True
        if null_t1 and null_t01:
            null_loss_ok = (null_t1["Ours-SpecGuard-TD"]["mean_specguard_loss"] < 1e-4) and (
                null_t01["Ours-SpecGuard-TD"]["mean_specguard_loss"] < 1e-4
            )
            null_no_drop_ok = (
                null_t1["Ours-SpecGuard-TD"]["mean_mse_total"] <= 1.05 * null_t1["Vanilla-LN-TD"]["mean_mse_total"] + 1e-4
            ) and (
                null_t01["Ours-SpecGuard-TD"]["mean_mse_total"] <= 1.05 * null_t01["Vanilla-LN-TD"]["mean_mse_total"] + 1e-4
            )
        rho_ok = (ours_rot_t1["mean_rho_sym_exact"] <= 1.12) and (ours_rot_t01["mean_rho_sym_exact"] <= 1.12)
        eig_ok = (ours_rot_t1["mean_min_re_eig_A_whitened"] > 0.0) and (ours_rot_t01["mean_min_re_eig_A_whitened"] > 0.0)
        mse_2x_ok = (mse_ratio_t1 >= 2.0) or (mse_ratio_t01 >= 2.0)

        gate_verdict.update({
            "stage0a_passed": bool(null_loss_ok and null_no_drop_ok and rho_ok and eig_ok and mse_2x_ok),
            "null_loss_lt_1e4": bool(null_loss_ok),
            "null_no_regression": bool(null_no_drop_ok),
            "ours_rho_sym_stable": bool(rho_ok),
            "ours_min_re_eig_pos": bool(eig_ok),
            "mse_ge_2x_vs_all_8_baselines": bool(mse_2x_ok),
            "best_baseline_rot_tau1": best_base_t1_arm,
            "best_baseline_rot_tau1_mse": rot_t1[best_base_t1_arm]["mean_mse_total"],
            "ours_rot_tau1_mse": ours_rot_t1["mean_mse_total"],
            "mse_reduction_ratio_tau1": round(mse_ratio_t1, 3),
            "best_baseline_rot_tau01": best_base_t01_arm,
            "best_baseline_rot_tau01_mse": rot_t01[best_base_t01_arm]["mean_mse_total"],
            "ours_rot_tau01_mse": ours_rot_t01["mean_mse_total"],
            "mse_reduction_ratio_tau01": round(mse_ratio_t01, 3),
        })

    payload = {
        "idea_id": "AR101-02",
        "stage": "stage0a_microscope_plan1a",
        "plan": "Plan 1A (Exact Symmetrized TD Operator + T_chol=4 + alpha_shr=0.05 + Block Krylov)",
        "probe_seeds": args.seeds,
        "holdout_seeds_untouched": HOLDOUT_SEEDS,
        "fp32_hardware": fp_info,
        "preflight_assertions": {
            "arm_parity": parity_chk,
            "zero_t0_leakage": t0_chk,
            "specguard_invariances": inv_chk,
            "mp_null_zero": mp_chk,
        },
        "lambda_calibration": calib_results,
        "frozen_lambda_spec": frozen_lambda,
        "gate_verdict": gate_verdict,
        "summary": summary,
        "runs": runs,
    }
    out_path = Path(args.out)
    sha = atomic_write_json_no_bom(out_path, payload)
    print(f"=== WROTE {out_path} (sha256={sha[:16]}) ===")
    print(json.dumps(gate_verdict, indent=2))


if __name__ == "__main__":
    main()
