#!/usr/bin/env python3
"""
DM-GTF Core Spectral & Baseline Operators (AR103-03)

Strict FP32 neural operator utilities:
  - Data-driven radial raised-cosine determining-mode mask M_det(|k|) via rfft2
  - Exact rfft2 Hermitian / conjugate-symmetry verification (< 1e-6 on k_y in {0, N_y/2})
  - Spectral-split nudging modes for 2x2 mechanism factorial & sign-flip falsifier:
      * dm_gtf          : Full DM-GTF (forward low-k AOT nudge + backward low-k contraction)
      * forward_only    : Detached low-k nudge (forward AOT phase-lock, uncontracted backward)
      * backward_only   : Backward spectral contraction hook on free forward rollout
      * high_pass_gtf   : Sign-flip falsifier (nudge ONLY |k| > k_d)
      * isotropic_gtf   : Uniform spatial/spectral contraction (Hess et al. ICML 2023)
      * agtf_scalar     : Model-adaptive scalar GTF (Hess et al. ICML 2023)
      * agtf_shell      : Per-shell model-adaptive GTF
      * stf             : Sparse Teacher Forcing (Mikhaeil et al. NeurIPS 2022)
      * bptt            : Standard unrolled BPTT
      * stable_bptt     : Gradient-renormalized backward pass (Schnell & Thuerey ICLR 2024)
  - Losses: Standard MSE, Sobolev H1, Log-Spectrum MSE, DySLIM MMD-like spectral/moment reg, MNO dissipativity
  - Turbulence diagnostics: Decorrelation VPT (Corr > 0.8), High-k Log-Spec MSE, Vorticity W1, Survival %
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Reuse shared tier1_harness when available (repo or local copy)
_HERE = Path(__file__).resolve().parent
for _cand in (_HERE.parent / "common", _HERE):
    if (_cand / "tier1_harness.py").exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

try:
    import tier1_harness  # type: ignore
except ImportError:
    tier1_harness = None


def setup_strict_fp32(seed: int = 0, deterministic: bool = True) -> dict[str, Any]:
    """Enforce strict FP32 (allow_tf32=False for matmul and cuDNN) and set seeds."""
    if tier1_harness is not None:
        info = tier1_harness.enforce_strict_fp32(seed=seed, deterministic=deterministic)
    else:
        import random

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.set_default_dtype(torch.float32)
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.deterministic = bool(deterministic)
            torch.backends.cudnn.benchmark = False
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        info = {
            "seed": int(seed),
            "dtype": "float32",
            "tf32_matmul": False,
            "tf32_cudnn": False,
            "cudnn_deterministic": bool(deterministic),
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        }
    assert torch.backends.cuda.matmul.allow_tf32 is False, "G12 violation: TF32 matmul enabled"
    assert torch.backends.cudnn.allow_tf32 is False, "G12 violation: TF32 cuDNN enabled"
    return info


def rfft2_wavenumber_grid(H: int, W: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """Return radial wavenumber |k| = sqrt(kx^2 + ky^2) on rfft2 grid of shape (H, W//2 + 1)."""
    kx = torch.fft.fftfreq(H, d=1.0 / H, device=device)  # integer frequencies -H/2..H/2-1
    ky = torch.fft.rfftfreq(W, d=1.0 / W, device=device)  # integer frequencies 0..W/2
    KX, KY = torch.meshgrid(kx, ky, indexing="ij")
    return torch.sqrt(KX * KX + KY * KY).to(torch.float32)


def compute_radial_spectrum_2d(
    u: torch.Tensor,
    mode: str = "field_power",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute isotropic radially-summed 2D Fourier spectrum E(k) from training snapshots u.
    u shape: (..., H, W), real float32/float64.
    mode:
      - 'field_power': sum_{|k| in shell} |u_hat(k)|^2 (completely PDE-agnostic L2 energy)
      - 'kinetic_from_vorticity': sum_{|k| in shell, k>0} |omega_hat(k)|^2 / |k|^2
    Accounts for rfft2 one-sided multiplicity (2x for 0 < ky < W/2, 1x for ky in {0, W/2}).
    Returns (k_shells [0..k_max], E_k).
    """
    H, W = u.shape[-2], u.shape[-1]
    u_hat = torch.fft.rfft2(u.to(torch.float64), norm="ortho")
    power = (u_hat.real ** 2 + u_hat.imag ** 2)
    # Multiplicity for Hermitian rfft2 half-plane
    mult = torch.full((1, W // 2 + 1), 2.0, dtype=torch.float64, device=u.device)
    mult[0, 0] = 1.0
    if W % 2 == 0:
        mult[0, -1] = 1.0
    power = power * mult

    k_rad = rfft2_wavenumber_grid(H, W, device=u.device).to(torch.float64)
    if mode == "kinetic_from_vorticity":
        inv_k2 = torch.where(k_rad > 0.5, 1.0 / (k_rad * k_rad + 1e-30), torch.zeros_like(k_rad))
        power = power * inv_k2

    # Average over all leading batch/time/channel dims
    lead_dims = tuple(range(power.ndim - 2))
    mean_power = power.mean(dim=lead_dims) if lead_dims else power

    k_int = torch.round(k_rad).to(torch.long)
    k_max = int(min(H, W) // 2)
    E_k = np.zeros(k_max + 1, dtype=np.float64)
    for k in range(k_max + 1):
        E_k[k] = float(mean_power[k_int == k].sum().item())
    return np.arange(k_max + 1, dtype=np.int64), E_k


def determine_kd_from_spectrum(
    k_shells: np.ndarray,
    E_k: np.ndarray,
    eta: float = 0.95,
    exclude_dc: bool = True,
) -> tuple[float, float]:
    """
    Find smallest integer wavenumber shell k_d capturing cumulative energy fraction >= eta.
    Returns (k_d, realized_cum_energy).
    """
    E = E_k.copy()
    if exclude_dc and len(E) > 0:
        E[0] = 0.0
    total = float(E.sum())
    if total <= 0.0:
        raise ValueError("Zero spectral energy in training data")
    if eta <= 0.0:
        return 0.0, 0.0
    if eta >= 1.0:
        return float(k_shells[-1]), 1.0
    cum = np.cumsum(E) / total
    idx = int(np.searchsorted(cum, eta, side="left"))
    idx = min(idx, len(k_shells) - 1)
    return float(k_shells[idx]), float(cum[idx])


def compute_frozen_delta_k(k_d: float) -> float:
    """Frozen taper half-width per External Review P0 #3: delta_k = max(1, floor(0.15 * k_d))."""
    return float(max(1, int(math.floor(0.15 * float(k_d)))))


def build_spectral_mask_2d(
    H: int,
    W: int,
    k_d: float,
    delta_k: float | None = None,
    mask_type: str = "raised_cosine",
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """
    Construct strictly real, radially even 2D rfft2 spectral mask M_det(|k|) in [0, 1].
    Shape: (H, W//2 + 1), dtype float32.
    When delta_k is None, uses frozen rule delta_k = max(1, floor(0.15 * k_d)).
    """
    if delta_k is None:
        delta_k = compute_frozen_delta_k(k_d)
    k_rad = rfft2_wavenumber_grid(H, W, device=device)
    if k_d <= 0.0:
        return torch.zeros_like(k_rad, dtype=torch.float32)
    k_nyq = float(min(H, W) // 2)
    if k_d >= k_nyq and mask_type != "high_pass":
        return torch.ones_like(k_rad, dtype=torch.float32)

    if mask_type == "sharp":
        mask = (k_rad <= k_d).to(torch.float32)
    elif mask_type == "raised_cosine":
        k_lo = max(0.0, k_d - delta_k)
        k_hi = k_d + delta_k
        t = torch.clamp((k_rad - k_lo) / max(k_hi - k_lo, 1e-6), 0.0, 1.0)
        mask = 0.5 * (1.0 + torch.cos(math.pi * t))
        mask = torch.where(k_rad <= k_lo, torch.ones_like(mask), mask)
        mask = torch.where(k_rad >= k_hi, torch.zeros_like(mask), mask)
        mask = mask.to(torch.float32)
    elif mask_type == "high_pass":
        base = build_spectral_mask_2d(H, W, k_d, delta_k=delta_k, mask_type="raised_cosine", device=device)
        mask = (1.0 - base).to(torch.float32)
    else:
        raise ValueError(f"Unknown mask_type: {mask_type}")
    return mask


def verify_rfft2_conjugate_symmetry(
    mask: torch.Tensor,
    H: int,
    W: int,
    n_trials: int = 8,
    atol: float = 1e-6,
) -> dict[str, Any]:
    """
    Hard contract assertion: verify real-even mask preserves exact Hermitian conjugate
    symmetry on the rfft2 self-conjugate last axis k_x in {0, W/2} and zero imaginary
    residual upon full ifft2 (< 1e-6).
    """
    assert mask.shape == (H, W // 2 + 1), f"Mask shape {mask.shape} != {(H, W // 2 + 1)}"
    assert not torch.is_complex(mask), "Mask must be strictly real"
    dev = mask.device
    gen = torch.Generator(device="cpu").manual_seed(12345)
    x = torch.randn((n_trials, 2, H, W), generator=gen, dtype=torch.float32).to(dev)

    X = torch.fft.rfft2(x, norm="ortho")
    Y = mask * X
    # Check k_y = 0 and k_y = W//2 Hermitian symmetry: Y[..., kx, ky] == conj(Y[..., (-kx)%H, ky])
    kx_neg = (-torch.arange(H, device=dev)) % H
    err_ky0 = (Y[..., :, 0] - torch.conj(Y[..., kx_neg, 0])).abs().max().item()
    err_ky_nyq = 0.0
    if W % 2 == 0:
        err_ky_nyq = (Y[..., :, -1] - torch.conj(Y[..., kx_neg, -1])).abs().max().item()

    # Check exact mask evenness on kx
    mask_even_err = (mask - mask[kx_neg]).abs().max().item()

    # Check round-trip rfft2(irfft2(Y)) == Y (verifies no silent Hermitian projection error)
    y_real = torch.fft.irfft2(Y, s=(H, W), norm="ortho")
    Y_rt = torch.fft.rfft2(y_real, norm="ortho")
    rt_err = (Y - Y_rt).abs().max().item()

    # Full fft2/ifft2 imaginary residual check
    Y_full = torch.fft.fft2(y_real, norm="ortho")
    imag_res = torch.fft.ifft2(Y_full, norm="ortho").imag.abs().max().item()

    max_err = max(err_ky0, err_ky_nyq, mask_even_err, rt_err, imag_res)
    passed = bool(max_err < atol)
    assert passed, f"rfft2 conjugate symmetry error {max_err:.3e} >= {atol}"
    return {
        "passed": passed,
        "max_err": float(max_err),
        "mask_even_err": float(mask_even_err),
        "err_ky0": float(err_ky0),
        "err_ky_nyq": float(err_ky_nyq),
        "roundtrip_err": float(rt_err),
        "imag_residual": float(imag_res),
        "atol": float(atol),
    }


def spectral_project_2d(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Apply real-even radial Fourier mask via rfft2 -> mask -> irfft2."""
    H, W = x.shape[-2], x.shape[-1]
    return torch.fft.irfft2(mask * torch.fft.rfft2(x), s=(H, W))


def apply_teacher_forcing_2d(
    u_hat: torch.Tensor,
    u_gt: torch.Tensor,
    mode: str,
    alpha: float,
    mask: torch.Tensor | None = None,
    step_idx: int = 0,
    stf_interval: int = 4,
    agtf_alpha_per_shell: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Apply training-time teacher forcing between autoregressive unroll steps.
    NOTE: Loss is ALWAYS evaluated on pre-nudged u_hat; this only forms u_tilde = input to next step.
    """
    if mode in ("bptt", "1step"):
        return u_hat
    if mode == "pushforward":
        return u_hat.detach()
    if mode == "isotropic_gtf":
        return (1.0 - alpha) * u_hat + alpha * u_gt
    if mode == "stf":
        # Sparse Teacher Forcing: full reset every stf_interval steps
        if stf_interval > 0 and ((step_idx + 1) % stf_interval == 0):
            return u_gt
        return u_hat
    if mode == "dm_gtf":
        assert mask is not None
        return u_hat + alpha * spectral_project_2d(u_gt - u_hat, mask)
    if mode == "forward_only_dm":
        # (1,0): Identical forward AOT nudge, ZERO backward contraction (d u_tilde / d u_hat = I)
        assert mask is not None
        nudge = (alpha * spectral_project_2d(u_gt - u_hat, mask)).detach()
        return u_hat + nudge
    if mode == "backward_only_dm":
        # (0,1): Free-running forward rollout, IDENTICAL backward low-k contraction (I - alpha P_det)
        assert mask is not None
        delta = u_hat - u_hat.detach()
        return u_hat.detach() + delta - alpha * spectral_project_2d(delta, mask)
    if mode == "high_pass_gtf":
        # Sign-flip falsifier: mask is already high-pass (1 - M_det)
        assert mask is not None
        return u_hat + alpha * spectral_project_2d(u_gt - u_hat, mask)
    if mode == "agtf_scalar":
        return (1.0 - alpha) * u_hat + alpha * u_gt
    if mode == "agtf_shell":
        assert agtf_alpha_per_shell is not None
        return u_hat + spectral_project_2d(u_gt - u_hat, agtf_alpha_per_shell)
    raise ValueError(f"Unknown teacher forcing mode: {mode}")


def sobolev_h1_loss_2d(u_hat: torch.Tensor, u_gt: torch.Tensor, weight: float = 0.1) -> torch.Tensor:
    """MSE + weighted H1 gradient semi-norm (Fourier k^2 weighting) — Veto-1B/1C."""
    mse = F.mse_loss(u_hat, u_gt)
    H, W = u_hat.shape[-2], u_hat.shape[-1]
    k_rad = rfft2_wavenumber_grid(H, W, device=u_hat.device)
    k_norm = (k_rad / (min(H, W) / 2.0)) ** 2
    diff_hat = torch.fft.rfft2(u_hat - u_gt, norm="ortho")
    h1_term = ((diff_hat.real ** 2 + diff_hat.imag ** 2) * k_norm).mean()
    return mse + weight * h1_term


def log_spectrum_loss_2d(u_hat: torch.Tensor, u_gt: torch.Tensor, weight: float = 0.05) -> torch.Tensor:
    """MSE + radially-averaged log-power spectrum matching — Veto-1B."""
    mse = F.mse_loss(u_hat, u_gt)
    p_hat = torch.fft.rfft2(u_hat, norm="ortho")
    p_gt = torch.fft.rfft2(u_gt, norm="ortho")
    e_hat = torch.log(p_hat.real ** 2 + p_hat.imag ** 2 + 1e-8)
    e_gt = torch.log(p_gt.real ** 2 + p_gt.imag ** 2 + 1e-8)
    return mse + weight * F.mse_loss(e_hat, e_gt)


def dyslim_mmd_reg_2d(u_hat: torch.Tensor, u_gt: torch.Tensor, weight: float = 0.05) -> torch.Tensor:
    """
    DySLIM-style (Schiff et al. ICML 2024) distribution / multi-scale RBF MMD regularizer
    over spatial states & Fourier shell energies across the batch/unroll horizon.
    """
    # Flatten spatial states per sample (B*T, D)
    x = u_hat.reshape(-1, u_hat.shape[-2] * u_hat.shape[-1])
    y = u_gt.reshape(-1, u_gt.shape[-2] * u_gt.shape[-1])
    # Subsample up to 64 states for O(N^2) efficiency
    if x.shape[0] > 64:
        x = x[:64]
        y = y[:64]
    d_xx = torch.cdist(x, x, p=2).pow(2) / x.shape[1]
    d_yy = torch.cdist(y, y, p=2).pow(2) / y.shape[1]
    d_xy = torch.cdist(x, y, p=2).pow(2) / x.shape[1]
    mmd = 0.0
    for bw in (0.1, 0.5, 2.0, 8.0):
        k_xx = torch.exp(-d_xx / bw).mean()
        k_yy = torch.exp(-d_yy / bw).mean()
        k_xy = torch.exp(-d_xy / bw).mean()
        mmd = mmd + (k_xx + k_yy - 2.0 * k_xy)
    return weight * mmd


def highk_jvp_dissipative_reg_2d(
    model: nn.Module,
    u: torch.Tensor,
    high_pass_mask: torch.Tensor,
    eps: float = 5e-3,
    weight: float = 0.05,
) -> torch.Tensor:
    """
    Veto-1H (External Review P0 #2): Single random high-k unit perturbation JVP dissipative regularizer.
    Penalizes ReLU(||J(u) v_H||_2 / ||v_H||_2 - 1)^2 where v_H = (1 - M_det) * noise.
    Uses exact differentiable finite-difference directional derivative (strict FP32).
    """
    u_det = u.detach()
    noise = torch.randn_like(u_det)
    v_h = spectral_project_2d(noise, high_pass_mask)
    v_norm = v_h.flatten(1).norm(dim=1, keepdim=True).clamp(min=1e-6)
    v_unit = v_h / v_norm.view(-1, 1, 1, 1)
    f0 = model(u_det)
    f1 = model(u_det + eps * v_unit)
    jvp = (f1 - f0) / eps
    jvp_norm = jvp.flatten(1).norm(dim=1)
    return weight * F.relu(jvp_norm - 1.0).pow(2).mean()


def estimate_spectral_norm_power_iter(
    model: nn.Module,
    u0: torch.Tensor,
    n_iters: int = 3,
) -> float:
    """
    3-step JVP/VJP power iteration to estimate leading Jacobian singular value ||J(u0)||_2
    for Model-Adaptive aGTF (External Review P0 #2).
    """
    u_in = u0.detach().clone().requires_grad_(True)
    v = torch.randn_like(u_in)
    v = v / (v.flatten(1).norm(dim=1, keepdim=True).view(-1, 1, 1, 1) + 1e-8)
    sigma = 1.0
    eps = 5e-3
    for _ in range(n_iters):
        # JVP via forward difference
        with torch.no_grad():
            jv = (model(u_in.detach() + eps * v) - model(u_in.detach())) / eps
        jv_norm = jv.flatten(1).norm(dim=1)
        sigma = float(jv_norm.max().item())
        w = jv / (jv_norm.view(-1, 1, 1, 1) + 1e-8)
        # VJP via autograd.grad
        u_req = u0.detach().clone().requires_grad_(True)
        out = model(u_req)
        jtw = torch.autograd.grad(out, u_req, grad_outputs=w, retain_graph=False, create_graph=False)[0].detach()
        v = jtw / (jtw.flatten(1).norm(dim=1, keepdim=True).view(-1, 1, 1, 1) + 1e-8)
    return float(sigma)


def compute_rollout_metrics_2d(
    preds: np.ndarray,
    truths: np.ndarray,
    k_d: float,
    corr_threshold: float = 0.8,
    blowup_factor: float = 5.0,
) -> dict[str, Any]:
    """
    Compute full turbulence rollout diagnostics on (N_traj, T, C, H, W) arrays (numpy float32/64):
      - Decorrelation VPT (steps until Pearson Corr drops below corr_threshold)
      - Survival rate at T (finite & RMS < blowup_factor * truth_rms)
      - High-wavenumber (|k| > k_d) Log-Spectrum MSE averaged over surviving rollouts
      - Vorticity/PV marginal distribution Wasserstein-1 distance over late horizon (T/2 .. T)
      - Full-spectrum Log-Spectrum MSE and relative L2 at key checkpoints
    """
    from scipy.stats import wasserstein_distance

    N, T, C, H, W = truths.shape
    truth_rms = float(np.sqrt(np.mean(truths ** 2))) + 1e-12

    vpts = []
    survived = []
    corr_curves = np.zeros((N, T), dtype=np.float64)

    for i in range(N):
        p_i = preds[i]
        g_i = truths[i]
        finite = np.all(np.isfinite(p_i))
        rms_t = np.sqrt(np.mean(p_i ** 2, axis=(1, 2, 3))) if finite else np.full(T, np.inf)
        ok_t = np.isfinite(rms_t) & (rms_t < blowup_factor * truth_rms)
        surv_i = bool(np.all(ok_t))
        survived.append(1.0 if surv_i else 0.0)

        vpt_i = T
        for t in range(T):
            if not ok_t[t]:
                corr_curves[i, t:] = 0.0
                if vpt_i == T:
                    vpt_i = t
                break
            pf = p_i[t].ravel().astype(np.float64)
            gf = g_i[t].ravel().astype(np.float64)
            pf = pf - pf.mean()
            gf = gf - gf.mean()
            denom = np.linalg.norm(pf) * np.linalg.norm(gf)
            c_val = float(np.dot(pf, gf) / denom) if denom > 1e-12 else 0.0
            corr_curves[i, t] = c_val
            if vpt_i == T and c_val < corr_threshold:
                vpt_i = t
        vpts.append(float(vpt_i))

    # Spectral and W1 metrics over late horizon [T//2, T) for surviving trajectories
    # (If a trajectory blew up, mark it penalized in all-traj summary AND report surviving-only too)
    surv_idx = [i for i, s in enumerate(survived) if s > 0.5]
    t_start = max(1, T // 2)
    t_slice = slice(t_start, T, max(1, (T - t_start) // 25))

    _, E_gt = compute_radial_spectrum_2d(torch.from_numpy(truths[:, t_slice]), mode="field_power")
    ks_arr = np.arange(len(E_gt))
    hi_mask = ks_arr > k_d
    lo_mask = (ks_arr >= 1) & (ks_arr <= k_d)

    # Low-k inverse-cascade energy drift monitoring across rollout quartiles (External Review P0 #1)
    q_indices = sorted(set([max(0, T // 4 - 1), max(0, T // 2 - 1), max(0, (3 * T) // 4 - 1), T - 1]))
    lowk_drift_curve: dict[str, float] = {}

    if len(surv_idx) > 0:
        p_surv = preds[surv_idx][:, t_slice]
        g_surv = truths[surv_idx][:, t_slice]
        _, E_pred = compute_radial_spectrum_2d(torch.from_numpy(p_surv), mode="field_power")
        log_diff_sq = (np.log10(E_pred + 1e-12) - np.log10(E_gt + 1e-12)) ** 2
        highk_log_spec_mse = float(np.mean(log_diff_sq[hi_mask])) if np.any(hi_mask) else float("nan")
        lowk_log_spec_mse = float(np.mean(log_diff_sq[lo_mask])) if np.any(lo_mask) else float("nan")
        full_log_spec_mse = float(np.mean(log_diff_sq[1:]))
        lowk_gt_e = float(np.sum(E_gt[lo_mask])) + 1e-12
        lowk_pred_e = float(np.sum(E_pred[lo_mask]))
        lowk_energy_drift_rel = float((lowk_pred_e - lowk_gt_e) / lowk_gt_e)

        for qi in q_indices:
            _, E_gt_q = compute_radial_spectrum_2d(torch.from_numpy(truths[surv_idx, qi : qi + 1]), mode="field_power")
            _, E_pr_q = compute_radial_spectrum_2d(torch.from_numpy(preds[surv_idx, qi : qi + 1]), mode="field_power")
            g_lo = float(np.sum(E_gt_q[lo_mask])) + 1e-12
            p_lo = float(np.sum(E_pr_q[lo_mask]))
            lowk_drift_curve[f"t{qi + 1}"] = float((p_lo - g_lo) / g_lo)

        # Vorticity/PV marginal W1 on subsampled points (deterministic stride)
        p_vals = p_surv[:, :, 0, ::2, ::2].ravel().astype(np.float64)
        g_vals = g_surv[:, :, 0, ::2, ::2].ravel().astype(np.float64)
        w1_dist = float(wasserstein_distance(p_vals, g_vals))
        E_pred_list = [float(v) for v in E_pred]
    else:
        highk_log_spec_mse = float("inf")
        lowk_log_spec_mse = float("inf")
        full_log_spec_mse = float("inf")
        lowk_energy_drift_rel = float("inf")
        w1_dist = float("inf")
        E_pred_list = []

    return {
        "n_traj": int(N),
        "horizon_T": int(T),
        "vpt_mean": float(np.mean(vpts)),
        "vpt_std": float(np.std(vpts)),
        "vpt_median": float(np.median(vpts)),
        "survival_rate_pct": float(100.0 * np.mean(survived)),
        "n_survived": int(len(surv_idx)),
        "highk_log_spec_mse": highk_log_spec_mse,
        "lowk_log_spec_mse": lowk_log_spec_mse,
        "lowk_energy_drift_rel": lowk_energy_drift_rel,
        "lowk_energy_drift_curve": lowk_drift_curve,
        "full_log_spec_mse": full_log_spec_mse,
        "vorticity_w1": w1_dist,
        "corr_at_t10": float(np.mean(corr_curves[:, min(9, T - 1)])),
        "corr_at_t30": float(np.mean(corr_curves[:, min(29, T - 1)])),
        "corr_at_t50": float(np.mean(corr_curves[:, min(49, T - 1)])),
        "E_gt": [float(v) for v in E_gt],
        "E_pred": E_pred_list,
    }
