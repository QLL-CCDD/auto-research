#!/usr/bin/env python3
"""
Strict FP64 Pseudo-Spectral 2D Kolmogorov Flow DNS Generator (AR103-03)

Protocol (matching DySLIM ICML 2024 & PDE-Refiner NeurIPS 2023):
  - Domain: [0, 2*pi]^2 periodic, 256^2 DNS downsampled cleanly in Fourier space to 64^2
  - PDE: d_t omega + u . grad(omega) = nu * Laplacian(omega) - mu * omega - k_f * cos(k_f * y)
    with Re = 1000 (nu = 1e-3), linear Ekman drag mu = 0.1, forcing k_f = 4
  - Integrator: Strict FP64 Integrating-Factor RK4 (exact viscous+drag exponential) with
    2/3 Orszag dealiasing, fine step dt_sim = 0.001, macro step Delta_t = 0.1 (100 fine steps)
  - Attractor spin-up: 20.0 s (20,000 fine steps) before t=0 recording
  - Splits (strictly disjoint seeds):
      * train: 128 trajectories, T=200 macro-steps
      * val  : 16 trajectories,  T=500 macro-steps
      * test : 32 trajectories,  T=1000 macro-steps
  - Verification saved to audit JSON:
      * Leading Lyapunov exponent lambda_1 (s^-1) & tau_lambda = 1/lambda_1
      * Radially-averaged energy spectrum E_kin(k) & vorticity power |omega_hat(k)|^2 + k_d(eta=0.95)
      * Zero train/val/test initial-condition overlap verified at t=0, t=10, t=50 macro-steps
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from dm_gtf_core import compute_radial_spectrum_2d, determine_kd_from_spectrum  # noqa: E402


class KolmogorovDNSFP64:
    """Strict FP64 2D pseudo-spectral vorticity solver with 2/3 Orszag dealiasing & IFRK4."""

    def __init__(
        self,
        N: int = 256,
        Re: float = 1000.0,
        mu: float = 0.1,
        k_f: int = 4,
        dt: float = 0.001,
        device: torch.device | str = "cuda",
    ):
        self.N = N
        self.nu = 1.0 / Re
        self.mu = mu
        self.k_f = k_f
        self.dt = dt
        self.device = torch.device(device)

        kx = torch.fft.fftfreq(N, d=1.0 / N, dtype=torch.float64, device=self.device)
        ky = torch.fft.rfftfreq(N, d=1.0 / N, dtype=torch.float64, device=self.device)
        KX, KY = torch.meshgrid(kx, ky, indexing="ij")
        self.KX = KX
        self.KY = KY
        self.K2 = KX * KX + KY * KY
        self.inv_K2 = torch.where(self.K2 > 0.0, 1.0 / torch.where(self.K2 > 0.0, self.K2, torch.ones_like(self.K2)), torch.zeros_like(self.K2))

        # 2/3 Orszag dealiasing mask
        k_cut = N / 3.0
        self.dealias = ((KX.abs() < k_cut) & (KY.abs() < k_cut)).to(torch.float64)

        # Linear operator L(k) = -(nu * k^2 + mu) and exact exponential factors for IFRK4
        L = -(self.nu * self.K2 + self.mu)
        self.E_half = torch.exp(0.5 * dt * L)
        self.E_full = torch.exp(dt * L)

        # Kolmogorov forcing f(x,y) = -k_f * cos(k_f * y) (curl of [sin(k_f * y), 0])
        y = torch.linspace(0.0, 2.0 * math.pi, N + 1, dtype=torch.float64, device=self.device)[:-1]
        x = torch.linspace(0.0, 2.0 * math.pi, N + 1, dtype=torch.float64, device=self.device)[:-1]
        _, Y = torch.meshgrid(x, y, indexing="ij")
        forcing_phys = -float(k_f) * torch.cos(float(k_f) * Y)
        self.f_hat = torch.fft.rfft2(forcing_phys) * self.dealias

    def nonlinear_rhs_hat(self, w_hat: torch.Tensor) -> torch.Tensor:
        """Compute -F(u . grad(omega)) + f_hat in spectral space with 2/3 dealiasing."""
        w_d = w_hat * self.dealias
        psi_hat = w_d * self.inv_K2
        # u_x = d_y psi, u_y = -d_x psi
        ux = torch.fft.irfft2(1j * self.KY * psi_hat, s=(self.N, self.N))
        uy = torch.fft.irfft2(-1j * self.KX * psi_hat, s=(self.N, self.N))
        wx = torch.fft.irfft2(1j * self.KX * w_d, s=(self.N, self.N))
        wy = torch.fft.irfft2(1j * self.KY * w_d, s=(self.N, self.N))
        adv_hat = torch.fft.rfft2(ux * wx + uy * wy) * self.dealias
        return -adv_hat + self.f_hat

    def step(self, w_hat: torch.Tensor) -> torch.Tensor:
        """Single Integrating-Factor RK4 step in strict FP64."""
        dt = self.dt
        E = self.E_half
        E2 = self.E_full
        k1 = dt * self.nonlinear_rhs_hat(w_hat)
        k2 = dt * self.nonlinear_rhs_hat(E * (w_hat + 0.5 * k1))
        k3 = dt * self.nonlinear_rhs_hat(E * w_hat + 0.5 * k2)
        k4 = dt * self.nonlinear_rhs_hat(E2 * w_hat + E * k3)
        w_next = E2 * w_hat + (E2 * k1 + 2.0 * E * (k2 + k3) + k4) / 6.0
        w_next[..., 0, 0] = 0.0  # preserve zero mean vorticity
        return w_next

    def downsample_to_physical(self, w_hat: torch.Tensor, N_out: int = 64) -> torch.Tensor:
        """
        Spectral low-pass truncation from N x (N//2+1) to N_out x (N_out//2+1) -> irfft2.
        Scales Fourier amplitudes by (N_out / N)^2 so physical-space vorticity amplitude is exact.
        """
        B = w_hat.shape[0]
        half = N_out // 2
        out_hat = torch.zeros((B, N_out, half + 1), dtype=torch.complex128, device=w_hat.device)
        out_hat[:, :half, : half + 1] = w_hat[:, :half, : half + 1]
        out_hat[:, half:, : half + 1] = w_hat[:, -half:, : half + 1]
        # Zero Nyquist row/col for exact clean Hermitian projection
        out_hat[:, half, :] = 0.0
        out_hat[:, :, half] = 0.0
        scale = (float(N_out) / float(self.N)) ** 2
        return torch.fft.irfft2(out_hat * scale, s=(N_out, N_out)).to(torch.float32)

    def random_initial_vorticity(self, seeds: list[int]) -> torch.Tensor:
        """Generate smooth random zero-mean initial vorticity fields in FP64 from disjoint integer seeds."""
        B = len(seeds)
        w_init = torch.empty((B, self.N, self.N), dtype=torch.float64)
        # Smooth Gaussian random field with power ~ (k^2 + 4)^(-2.5)
        kx = torch.fft.fftfreq(self.N, d=1.0 / self.N, dtype=torch.float64)
        ky = torch.fft.rfftfreq(self.N, d=1.0 / self.N, dtype=torch.float64)
        KX, KY = torch.meshgrid(kx, ky, indexing="ij")
        K2 = KX * KX + KY * KY
        amp = torch.where(K2 > 0.0, (K2 + 4.0) ** (-2.0), torch.zeros_like(K2))
        for i, s in enumerate(seeds):
            g = torch.Generator(device="cpu").manual_seed(int(s))
            noise = torch.randn((self.N, self.N), generator=g, dtype=torch.float64)
            w_h = torch.fft.rfft2(noise) * amp
            w_p = torch.fft.irfft2(w_h, s=(self.N, self.N))
            w_p = w_p / (w_p.std() + 1e-12) * 3.0
            w_init[i] = w_p
        return torch.fft.rfft2(w_init.to(self.device)) * self.dealias


def generate_split(
    solver: KolmogorovDNSFP64,
    seeds: list[int],
    T_macro: int,
    spinup_sec: float = 20.0,
    dt_macro: float = 0.1,
    N_out: int = 64,
    batch_size: int = 32,
    split_name: str = "train",
) -> np.ndarray:
    n_spin = int(round(spinup_sec / solver.dt))
    n_sub = int(round(dt_macro / solver.dt))
    N_traj = len(seeds)
    out = np.empty((N_traj, T_macro + 1, N_out, N_out), dtype=np.float32)

    t0 = time.time()
    for start in range(0, N_traj, batch_size):
        end = min(N_traj, start + batch_size)
        b_seeds = seeds[start:end]
        with torch.no_grad():
            w_hat = solver.random_initial_vorticity(b_seeds)
            for _ in range(n_spin):
                w_hat = solver.step(w_hat)
            assert torch.isfinite(w_hat.real).all() and torch.isfinite(w_hat.imag).all(), f"NaN during {split_name} spinup"
            out[start:end, 0] = solver.downsample_to_physical(w_hat, N_out=N_out).cpu().numpy()
            for t in range(1, T_macro + 1):
                for _ in range(n_sub):
                    w_hat = solver.step(w_hat)
                out[start:end, t] = solver.downsample_to_physical(w_hat, N_out=N_out).cpu().numpy()
            assert np.all(np.isfinite(out[start:end])), f"NaN in {split_name} batch {start}:{end}"
        print(f"[{split_name}] batch {start:3d}..{end:3d}/{N_traj} done ({time.time() - t0:.1f}s)", flush=True)
    return out


def measure_lyapunov_fp64(
    solver: KolmogorovDNSFP64,
    seeds: list[int],
    spinup_sec: float = 20.0,
    dt_macro: float = 0.1,
    n_renorm: int = 120,
) -> dict[str, float]:
    """Benettin leading Lyapunov exponent measurement in strict FP64 on the 256^2 attractor."""
    n_spin = int(round(spinup_sec / solver.dt))
    n_sub = int(round(dt_macro / solver.dt))
    with torch.no_grad():
        w = solver.random_initial_vorticity(seeds)
        for _ in range(n_spin):
            w = solver.step(w)
        # Perturb with small FP64 random field
        eps0 = 1e-6
        g = torch.Generator(device="cpu").manual_seed(99999)
        pert_phys = torch.randn((len(seeds), solver.N, solver.N), generator=g, dtype=torch.float64).to(solver.device)
        dw = torch.fft.rfft2(pert_phys) * solver.dealias
        dw[..., 0, 0] = 0.0
        norm_dw = torch.sqrt(torch.fft.irfft2(dw, s=(solver.N, solver.N)).pow(2).mean(dim=(-2, -1))).view(-1, 1, 1)
        w_p = w + eps0 * dw / (norm_dw + 1e-30)

        logs = []
        for step_idx in range(n_renorm):
            for _ in range(n_sub):
                w = solver.step(w)
                w_p = solver.step(w_p)
            diff_phys = torch.fft.irfft2(w_p - w, s=(solver.N, solver.N))
            dist = torch.sqrt(diff_phys.pow(2).mean(dim=(-2, -1)))
            logs.append((torch.log(dist / eps0) / dt_macro).mean().item())
            w_p = w + (w_p - w) * (eps0 / (dist + 1e-30)).view(-1, 1, 1)

    lam1 = float(np.mean(logs[20:]))
    return {
        "lambda1_per_sec": lam1,
        "lambda1_per_macro_step": float(lam1 * dt_macro),
        "tau_lambda_sec": float(1.0 / lam1) if lam1 > 0 else float("inf"),
        "tau_lambda_macro_steps": float(1.0 / (lam1 * dt_macro)) if lam1 > 0 else float("inf"),
        "alpha_min_theory": float(max(0.0, 1.0 - math.exp(-max(lam1 * dt_macro, 0.0)))),
    }


def verify_disjoint_fingerprints(train: np.ndarray, val: np.ndarray, test: np.ndarray) -> dict[str, Any]:
    """Verify zero IC overlap across train/val/test at t=0, t=10, t=50 macro-steps."""
    out: dict[str, Any] = {}
    for t in (0, 10, 50):
        a = torch.from_numpy(train[:, t].reshape(train.shape[0], -1).astype(np.float32))
        b = torch.from_numpy(val[:, t].reshape(val.shape[0], -1).astype(np.float32))
        c = torch.from_numpy(test[:, t].reshape(test.shape[0], -1).astype(np.float32))
        d_tv = float(torch.cdist(a, b).min().item())
        d_tt = float(torch.cdist(a, c).min().item())
        d_vt = float(torch.cdist(b, c).min().item())
        assert min(d_tv, d_tt, d_vt) > 1e-1, f"Overlap at t={t}: {d_tv}, {d_tt}, {d_vt}"
        out[f"t{t}"] = {"min_l2_train_val": d_tv, "min_l2_train_test": d_tt, "min_l2_val_test": d_vt}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Strict FP64 2D Kolmogorov Re=1000 DNS Generator")
    parser.add_argument("--data-dir", type=str, required=True, help="Persistent directory to save .npy trajectories")
    parser.add_argument("--audit-json", type=str, required=True, help="Path to save DNS verification JSON")
    parser.add_argument("--n-train", type=int, default=128)
    parser.add_argument("--n-val", type=int, default=16)
    parser.add_argument("--n-test", type=int, default=32)
    parser.add_argument("--t-train", type=int, default=200)
    parser.add_argument("--t-val", type=int, default=500)
    parser.add_argument("--t-test", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    solver = KolmogorovDNSFP64(N=256, Re=1000.0, mu=0.1, k_f=4, dt=0.001, device=device)

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    train_seeds = list(range(1000, 1000 + args.n_train))
    val_seeds = list(range(2000, 2000 + args.n_val))
    test_seeds = list(range(3000, 3000 + args.n_test))
    assert set(train_seeds).isdisjoint(val_seeds) and set(train_seeds).isdisjoint(test_seeds) and set(val_seeds).isdisjoint(test_seeds)

    print("Measuring FP64 leading Lyapunov exponent on 256^2 attractor...", flush=True)
    lyap = measure_lyapunov_fp64(solver, seeds=[9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008])
    print(f"Lyapunov: {lyap}", flush=True)

    train_arr = generate_split(solver, train_seeds, args.t_train, batch_size=args.batch_size, split_name="train")
    val_arr = generate_split(solver, val_seeds, args.t_val, batch_size=args.batch_size, split_name="val")
    test_arr = generate_split(solver, test_seeds, args.t_test, batch_size=args.batch_size, split_name="test")

    np.save(data_dir / "kolmogorov_re1000_train.npy", train_arr)
    np.save(data_dir / "kolmogorov_re1000_val.npy", val_arr)
    np.save(data_dir / "kolmogorov_re1000_test.npy", test_arr)

    # Anti-leakage fingerprint verification
    fp_check = verify_disjoint_fingerprints(train_arr, val_arr, test_arr)

    # Compute isotropic Fourier spectra from train split ONLY
    tr_sub = torch.from_numpy(train_arr[:, ::5])  # (128, 41, 64, 64)
    ks, E_vort = compute_radial_spectrum_2d(tr_sub, mode="field_power")
    _, E_kin = compute_radial_spectrum_2d(tr_sub, mode="kinetic_from_vorticity")

    kd_vort_95, cum_vort_95 = determine_kd_from_spectrum(ks, E_vort, eta=0.95)
    kd_kin_95, cum_kin_95 = determine_kd_from_spectrum(ks, E_kin, eta=0.95)

    # Estimate inertial slope of E_kin(k) over k in [6, 18]
    k_fit = ks[(ks >= 6) & (ks <= 18)]
    e_fit = E_kin[(ks >= 6) & (ks <= 18)]
    slope_kin = float(np.polyfit(np.log(k_fit.astype(np.float64)), np.log(e_fit + 1e-30), 1)[0])

    # Mode fraction on 64x64 grid
    k_rad_64 = np.sqrt(
        np.fft.fftfreq(64, d=1.0 / 64)[:, None] ** 2 + np.fft.fftfreq(64, d=1.0 / 64)[None, :] ** 2
    )
    frac_vort_95 = float(np.mean(k_rad_64 <= kd_vort_95))
    frac_kin_95 = float(np.mean(k_rad_64 <= kd_kin_95))

    audit = {
        "benchmark": "2D_Kolmogorov_Re1000_kf4_drag01",
        "solver_precision": "float64",
        "grid_dns": 256,
        "grid_saved": 64,
        "Re": 1000.0,
        "mu_drag": 0.1,
        "k_f": 4,
        "dt_sim": 0.001,
        "dt_macro": 0.1,
        "spinup_sec": 20.0,
        "splits": {
            "train": {"n_traj": args.n_train, "T": args.t_train, "seed_range": [train_seeds[0], train_seeds[-1]]},
            "val": {"n_traj": args.n_val, "T": args.t_val, "seed_range": [val_seeds[0], val_seeds[-1]]},
            "test": {"n_traj": args.n_test, "T": args.t_test, "seed_range": [test_seeds[0], test_seeds[-1]]},
        },
        "train_vorticity_mean": float(train_arr.mean()),
        "train_vorticity_std": float(train_arr.std()),
        "lyapunov": lyap,
        "energy_spectrum": {
            "k_shells": [int(k) for k in ks],
            "E_vorticity_power": [float(v) for v in E_vort],
            "E_kinetic": [float(v) for v in E_kin],
            "kinetic_inertial_slope_k6_18": slope_kin,
            "kd_vorticity_eta95": kd_vort_95,
            "cum_vorticity_eta95": cum_vort_95,
            "mode_frac_vorticity_eta95": frac_vort_95,
            "kd_kinetic_eta95": kd_kin_95,
            "cum_kinetic_eta95": cum_kin_95,
            "mode_frac_kinetic_eta95": frac_kin_95,
        },
        "disjoint_fingerprints": fp_check,
        "elapsed_sec": float(time.time() - t0),
    }

    audit_path = Path(args.audit_json)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = audit_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    os.replace(tmp, audit_path)
    print(f"DNS generation complete in {audit['elapsed_sec']:.1f}s. Audit saved to {audit_path}", flush=True)
    print(
        f"  vort std={audit['train_vorticity_std']:.3f}, slope(k=6..18)={slope_kin:.2f}, "
        f"kd_vort(95%)={kd_vort_95} ({100*frac_vort_95:.1f}% modes), "
        f"kd_kin(95%)={kd_kin_95} ({100*frac_kin_95:.1f}% modes)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
