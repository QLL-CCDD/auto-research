"""Evaluation metrics, physical diagnostics, timing benchmarks, and atomic JSON I/O."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch


def write_json_atomic(path: str | Path, payload: Dict[str, Any]) -> None:
    """Write BOM-free UTF-8 JSON atomically."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, p)


@torch.no_grad()
def compute_rollout_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    channel_std: torch.Tensor,
    vpt_corr_thresh: float = 0.8,
) -> Dict[str, Any]:
    """Compute comprehensive multi-field rollout metrics in physical coordinates.

    pred, target: (B, T, C, H, W) float32 tensors on CPU or GPU.
    channel_std: (C,) float32 tensor (train-only std for per-channel normalized RMSE).
    """
    assert pred.shape == target.shape
    b, t_len, c, h, w = pred.shape
    std = channel_std.to(pred.device).view(1, 1, c, 1, 1) + 1e-8

    # Normalized per-step error (normalized by train channel std so channels are equally weighted)
    diff_norm = (pred - target) / std
    tgt_norm = target / std

    # Per-step nRMSE: sqrt(mean(diff_norm^2)) / sqrt(mean(tgt_norm^2)) averaged over batch
    num_t = torch.sqrt(diff_norm.pow(2).mean(dim=(2, 3, 4)) + 1e-12)  # (B, T)
    den_t = torch.sqrt(tgt_norm.pow(2).mean(dim=(2, 3, 4)) + 1e-12)  # (B, T)
    nrmse_bt = num_t / den_t  # (B, T)
    nrmse_curve = nrmse_bt.mean(dim=0)  # (T,)

    # Check NaN/Inf explosion
    has_nan = bool(not torch.isfinite(pred).all().item())
    nrmse_clamped = torch.where(torch.isfinite(nrmse_curve), nrmse_curve, torch.full_like(nrmse_curve, 1e3))
    nrmse_clamped = torch.clamp(nrmse_clamped, min=1e-9, max=1e3)

    # Geometric mean nRMSE over horizon (APEBench / SGNO standard)
    gmean_nrmse = float(torch.exp(torch.log(nrmse_clamped).mean()).item())
    mean_nrmse = float(nrmse_clamped.mean().item())
    final_nrmse = float(nrmse_clamped[-1].item())

    # Second-half error growth slope (linear regression of nRMSE on second half)
    half = max(1, t_len // 2)
    y_half = nrmse_clamped[half:].cpu().numpy()
    x_half = np.arange(len(y_half), dtype=np.float64)
    if len(x_half) >= 2:
        slope_2nd = float(np.polyfit(x_half, y_half, 1)[0])
    else:
        slope_2nd = 0.0

    # Valid Prediction Time (VPT@0.8 Pearson correlation over flattened channels+space)
    p_centered = (pred / std) - (pred / std).mean(dim=(2, 3, 4), keepdim=True)
    t_centered = tgt_norm - tgt_norm.mean(dim=(2, 3, 4), keepdim=True)
    corr_bt = (p_centered * t_centered).sum(dim=(2, 3, 4)) / (
        torch.sqrt(p_centered.pow(2).sum(dim=(2, 3, 4)) * t_centered.pow(2).sum(dim=(2, 3, 4)) + 1e-12)
    )
    vpts = []
    for i in range(b):
        below = torch.where((corr_bt[i] < vpt_corr_thresh) | (~torch.isfinite(corr_bt[i])))[0]
        vpts.append(int(below[0].item()) if len(below) > 0 else t_len)
    vpt_mean = float(np.mean(vpts))

    # Spectral diagnostics on second half of rollout (or final 10 steps)
    eval_slice = slice(max(0, t_len - min(20, max(1, t_len // 4))), t_len)
    p_fft = torch.fft.rfft2(pred[:, eval_slice] / std, norm="ortho")
    t_fft = torch.fft.rfft2(target[:, eval_slice] / std, norm="ortho")

    p_amp = torch.abs(p_fft)
    t_amp = torch.abs(t_fft)
    amp_err = float(
        (torch.sqrt((p_amp - t_amp).pow(2).mean()) / (torch.sqrt(t_amp.pow(2).mean()) + 1e-8)).item()
    )

    # Energy-weighted phase error: 1 - Re(sum p_fft * conj(t_fft)) / sum(|p_fft| * |t_fft|)
    cross_re = (p_fft.real * t_fft.real + p_fft.imag * t_fft.imag).sum()
    denom_ph = (p_amp * t_amp).sum() + 1e-12
    weighted_phase_err = float(torch.clamp(1.0 - cross_re / denom_ph, min=0.0, max=2.0).item())

    # High-wavenumber energy spectrum E(k) log-spectral distortion
    ky = torch.fft.fftfreq(h, d=1.0 / h, device=pred.device)
    kx = torch.fft.rfftfreq(w, d=1.0 / w, device=pred.device)
    ky2, kx2 = torch.meshgrid(ky, kx, indexing="ij")
    kr = torch.sqrt(ky2**2 + kx2**2)
    k_max = int(min(h, w) // 2)
    k_bins = torch.clamp(kr.long(), 0, k_max - 1)
    p_pow = (p_amp**2).mean(dim=(0, 1, 2))  # (H, W_r)
    t_pow = (t_amp**2).mean(dim=(0, 1, 2))
    e_p = torch.zeros(k_max, device=pred.device)
    e_t = torch.zeros(k_max, device=pred.device)
    e_p.scatter_add_(0, k_bins.reshape(-1), p_pow.reshape(-1))
    e_t.scatter_add_(0, k_bins.reshape(-1), t_pow.reshape(-1))
    hi_start = max(2, k_max // 3)
    log_spec_dist_high_k = float(
        torch.abs(torch.log10(e_p[hi_start:] + 1e-10) - torch.log10(e_t[hi_start:] + 1e-10))
        .mean()
        .item()
    )
    log_spec_dist_all_k = float(
        torch.abs(torch.log10(e_p[1:] + 1e-10) - torch.log10(e_t[1:] + 1e-10)).mean().item()
    )

    # Compact sampled curve for JSON (20 points + key horizons)
    sample_idx = sorted(set(np.linspace(0, t_len - 1, min(25, t_len)).round().astype(int).tolist()))
    sampled_curve = {str(i + 1): round(float(nrmse_clamped[i].item()), 6) for i in sample_idx}

    return {
        "has_nan": has_nan,
        "gmean_nrmse": gmean_nrmse,
        "mean_nrmse": mean_nrmse,
        "final_nrmse": final_nrmse,
        "second_half_slope": slope_2nd,
        "vpt_corr_08": vpt_mean,
        "fourier_amp_err": amp_err,
        "weighted_phase_err": weighted_phase_err,
        "high_k_log_spectral_distortion": log_spec_dist_high_k,
        "all_k_log_spectral_distortion": log_spec_dist_all_k,
        "nrmse_curve_sampled": sampled_curve,
    }


@torch.no_grad()
def benchmark_step_latency_ms(
    model: torch.nn.Module,
    sample_input: torch.Tensor,
    warmup: int = 20,
    repeats: int = 100,
    use_cache: bool = True,
    cond: torch.Tensor | None = None,
) -> float:
    """Measure strict-FP32 single-step inference wall-clock latency in ms on the active GPU."""
    model.eval()
    if hasattr(model, "clear_cache"):
        model.clear_cache()
    for _ in range(warmup):
        if hasattr(model, "step"):
            _ = model.step(sample_input, cond=cond, use_cache=use_cache)
        else:
            _ = model(sample_input)
    if sample_input.is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeats):
        if hasattr(model, "step"):
            _ = model.step(sample_input, cond=cond, use_cache=use_cache)
        else:
            _ = model(sample_input)
    if sample_input.is_cuda:
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / repeats
    if hasattr(model, "clear_cache"):
        model.clear_cache()
    return float(elapsed_ms)
