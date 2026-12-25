#!/usr/bin/env python3
"""
Stage-0a Part 0a-2 & Stage-0b Runner: 2D Chaotic PDE Neural Operator Gauntlet (AR103-03 DM-GTF)

Supports:
  - Benchmark 1: 2D Kolmogorov Flow Re=1000 (64^2 vorticity, T=200/500/1000)
  - Benchmark 2: 2D Two-Layer Quasi-Geostrophic Turbulence (64^2 2-channel PV, T=500/4000)
  - Backbones  : FNO-2D, Modern U-Net, SGNO-2D (all strictly 1.00x inference latency, 0 extra params)
  - Strict FP32 (`allow_tf32=False`, `cudnn.allow_tf32=False`), single physical GPU, identical init
  - Full Veto-1 gauntlet + 2x2 factorial + High-Pass sign-flip + continuous eta sweep
  - Per-shell BPTT gradient SNR forensic probe + exact CUDA-event inference latency audit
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
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
for _cand in (_HERE.parent / "common", _HERE):
    if str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import tier1_harness  # noqa: E402
from dm_gtf_core import (  # noqa: E402
    apply_teacher_forcing_2d,
    build_spectral_mask_2d,
    compute_frozen_delta_k,
    compute_radial_spectrum_2d,
    compute_rollout_metrics_2d,
    determine_kd_from_spectrum,
    dyslim_mmd_reg_2d,
    estimate_spectral_norm_power_iter,
    highk_jvp_dissipative_reg_2d,
    log_spectrum_loss_2d,
    rfft2_wavenumber_grid,
    setup_strict_fp32,
    sobolev_h1_loss_2d,
    spectral_project_2d,
    verify_rfft2_conjugate_symmetry,
)
from models_2d import build_backbone  # noqa: E402


def measure_inference_latency_ms(
    model: nn.Module,
    sample_input: torch.Tensor,
    n_warmup: int = 30,
    n_iters: int = 200,
) -> dict[str, float]:
    """Exact single-step CUDA-event inference latency (strict FP32, batch=sample_input.shape[0])."""
    model.eval()
    device = sample_input.device
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(sample_input)
        if device.type == "cuda":
            torch.cuda.synchronize()
            times = []
            for _ in range(n_iters):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                _ = model(sample_input)
                e.record()
                torch.cuda.synchronize()
                times.append(s.elapsed_time(e))
            arr = np.array(times, dtype=np.float64)
        else:
            times = []
            for _ in range(n_iters):
                t0 = time.perf_counter()
                _ = model(sample_input)
                times.append((time.perf_counter() - t0) * 1000.0)
            arr = np.array(times, dtype=np.float64)
    return {
        "mean_ms": float(arr.mean()),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "n_params": int(sum(p.numel() for p in model.parameters())),
    }


def estimate_agtf_alphas_2d(
    model: nn.Module,
    u0: torch.Tensor,
    shell_mode: bool,
    k_int: torch.Tensor,
    k_max: int,
) -> tuple[float, torch.Tensor | None]:
    """
    Model-adaptive GTF (Hess et al. ICML 2023 + External Review P0 #2):
      - scalar: 3-step JVP/VJP power iteration estimating ||J||_2 -> alpha = clip(1 - 1/||J||_2, 0.05, 0.55)
      - shell : per-shell Fourier amplification ratio s(k) -> alpha(k) = clip(1 - 1/s(k), 0.0, 0.55)
    """
    if not shell_mode:
        s_max = estimate_spectral_norm_power_iter(model, u0, n_iters=3)
        alpha_s = float(np.clip(1.0 - 1.0 / max(s_max, 1.0), 0.05, 0.55))
        return alpha_s, None
    eps = 1e-3
    with torch.no_grad():
        f0 = model(u0)
        d = torch.randn_like(u0)
        d = d / (d.flatten(1).norm(dim=1).view(-1, 1, 1, 1) + 1e-8)
        df = (model(u0 + eps * d) - f0) / eps
        d_hat = torch.fft.rfft2(d, norm="ortho")
        df_hat = torch.fft.rfft2(df, norm="ortho")
        d_pow = (d_hat.real ** 2 + d_hat.imag ** 2).mean(dim=(0, 1))
        df_pow = (df_hat.real ** 2 + df_hat.imag ** 2).mean(dim=(0, 1))
        alpha_map = torch.zeros_like(k_int, dtype=torch.float32)
        for k in range(k_max + 1):
            sel = k_int == k
            if sel.any():
                num = float(df_pow[sel].sum().item())
                den = float(d_pow[sel].sum().item()) + 1e-12
                s_k = math.sqrt(num / den)
                a_k = float(np.clip(1.0 - 1.0 / max(s_k, 1.0), 0.0, 0.55))
                alpha_map[sel] = a_k
        return float(alpha_map.mean().item()), alpha_map


def measure_shell_grad_spectrum(
    model: nn.Module,
    seq: torch.Tensor,
    mode: str,
    K: int,
    alpha: float,
    mask: torch.Tensor | None,
    k_d: float,
) -> dict[str, Any]:
    """
    Forensic probe: compute per-wavenumber-shell BPTT gradient energy |dL / d u_0(k)|^2
    over K steps, separating low-k (|k| <= k_d) vs high-k (|k| > k_d) gradient flow.
    """
    model.eval()
    u0 = seq[:8, 0].detach().clone().requires_grad_(True)
    u_cur = u0
    loss = torch.tensor(0.0, device=seq.device)
    for t in range(K):
        u_hat = model(u_cur)
        u_gt = seq[:8, t + 1]
        loss = loss + F.mse_loss(u_hat, u_gt) / K
        if t < K - 1:
            u_cur = apply_teacher_forcing_2d(u_hat, u_gt, mode=mode, alpha=alpha, mask=mask, step_idx=t)
    grad_u0 = torch.autograd.grad(loss, u0, retain_graph=False)[0].detach()
    ks, E_g = compute_radial_spectrum_2d(grad_u0, mode="field_power")
    lo = float(E_g[(ks >= 1) & (ks <= k_d)].sum())
    hi = float(E_g[ks > k_d].sum())
    return {
        "k_shells": [int(k) for k in ks],
        "grad_shell_energy": [float(v) for v in E_g],
        "lowk_grad_energy": lo,
        "highk_grad_energy": hi,
        "highk_to_lowk_grad_ratio": float(hi / (lo + 1e-30)),
    }


def rollout_eval_2d(
    model: nn.Module,
    data_norm: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    horizons: list[int],
    k_d: float,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Free-running (alpha=0) rollout evaluation in strict FP32; returns metrics per horizon."""
    model.eval()
    N, T_p1, C, H, W = data_norm.shape
    T_max = max(horizons)
    assert T_p1 - 1 >= T_max, f"Requested horizon {T_max} > available {T_p1 - 1}"
    preds_all = np.empty((N, T_max, C, H, W), dtype=np.float32)
    mean_np = mean.cpu().numpy()
    std_np = std.cpu().numpy()
    truths_phys = data_norm[:, 1 : T_max + 1].cpu().numpy() * std_np + mean_np

    device = next(model.parameters()).device
    with torch.no_grad():
        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            u = data_norm[s:e, 0].to(device)
            for t in range(T_max):
                u = model(u)
                preds_all[s:e, t] = u.cpu().numpy() * std_np + mean_np

    out = {}
    for h in horizons:
        out[f"T{h}"] = compute_rollout_metrics_2d(preds_all[:, :h], truths_phys[:, :h], k_d=k_d)
    return out


def train_arm_2d(
    arm_cfg: dict[str, Any],
    backbone_name: str,
    backbone_kwargs: dict[str, Any],
    init_sd: dict[str, torch.Tensor],
    train_norm: torch.Tensor,
    val_norm: torch.Tensor,
    test_norm: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    k_d_default: float,
    k_shells: np.ndarray,
    E_train: np.ndarray,
    val_horizons: list[int],
    test_horizons: list[int],
    seed: int = 0,
    lr: float = 1e-3,
    grad_clip: float = 2.0,
    save_ckpt_path: Path | None = None,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    t0 = time.time()
    setup_strict_fp32(seed=seed)
    N_tr, T_tr_p1, C, H, W = train_norm.shape
    model = build_backbone(backbone_name, in_channels=C, out_channels=C, **backbone_kwargs).to(device)
    model.load_state_dict(init_sd)

    arm_name = arm_cfg["name"]
    mode = arm_cfg["mode"]
    K = int(arm_cfg["K"])
    alpha = float(arm_cfg.get("alpha", 0.0))
    loss_type = arm_cfg.get("loss", "mse")
    n_steps = int(arm_cfg["steps"])
    batch_size = int(arm_cfg["batch_size"])
    mask_type = arm_cfg.get("mask_type", "raised_cosine")
    eta = arm_cfg.get("eta", None)
    stf_interval = int(arm_cfg.get("stf_interval", 4))
    use_stable_bptt = bool(arm_cfg.get("stable_bptt", False))
    use_mno = bool(arm_cfg.get("mno", False))
    use_dyslim = bool(arm_cfg.get("dyslim", False))
    anneal_mode = arm_cfg.get("anneal", None)  # None | "cosine" | "ft0_15pct"
    input_noise_std = float(arm_cfg.get("input_noise_std", 0.0))
    input_noise_highpass = bool(arm_cfg.get("input_noise_highpass", False))
    highk_jvp_weight = float(arm_cfg.get("highk_jvp_weight", 0.0))
    use_grad_ckpt = bool(arm_cfg.get("grad_checkpoint", False))

    # Build mask using frozen delta_k = max(1, floor(0.15 * k_d)) (External Review P0 #3)
    mask = None
    k_d_used = k_d_default
    if eta is not None:
        k_d_used, _ = determine_kd_from_spectrum(k_shells, E_train, eta=float(eta))
    delta_k_used = compute_frozen_delta_k(k_d_used)
    hp_mask = build_spectral_mask_2d(H, W, k_d=k_d_used, delta_k=delta_k_used, mask_type="high_pass", device=device)
    if mode in ("dm_gtf", "forward_only_dm", "backward_only_dm", "high_pass_gtf"):
        mt = "high_pass" if mode == "high_pass_gtf" else mask_type
        mask = build_spectral_mask_2d(H, W, k_d=k_d_used, delta_k=delta_k_used, mask_type=mt, device=device)

    k_rad = rfft2_wavenumber_grid(H, W, device=device)
    k_int = torch.round(k_rad).to(torch.long)
    k_max = int(min(H, W) // 2)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.05)
    rng = torch.Generator(device="cpu").manual_seed(seed + 2026)

    raw_gns = []
    train_losses = []
    agtf_alpha_hist = []
    nan_steps = 0

    model.train()
    for step in range(n_steps):
        idx_tr = torch.randint(0, N_tr, (batch_size,), generator=rng)
        max_t0 = T_tr_p1 - K - 1
        idx_t0 = torch.randint(0, max_t0, (batch_size,), generator=rng)
        seq = torch.stack([train_norm[idx_tr[b], idx_t0[b] : idx_t0[b] + K + 1] for b in range(batch_size)], dim=0).to(device)

        if mode == "pushforward":
            # Brandstetter et al. ICLR 2022: m in {0..K-1} detached unroll steps + 1 differentiable step
            m_unroll = int(torch.randint(0, K, (1,), generator=rng).item())
            u_cur = seq[:, 0]
            if input_noise_std > 0.0:
                eps_n = torch.randn_like(u_cur)
                if input_noise_highpass:
                    eps_n = spectral_project_2d(eps_n, hp_mask)
                u_cur = u_cur + input_noise_std * eps_n
            if m_unroll > 0:
                with torch.no_grad():
                    for t in range(m_unroll):
                        u_cur = model(u_cur)
            u_hat = model(u_cur)
            loss = F.mse_loss(u_hat, seq[:, m_unroll + 1])
        else:
            alpha_step = alpha
            if anneal_mode == "cosine":
                # Veto-1F: cosine anneal alpha from alpha_0 -> 0 over training
                prog = float(step) / max(1, n_steps - 1)
                alpha_step = 0.5 * alpha * (1.0 + math.cos(math.pi * prog))
            elif anneal_mode == "ft0_15pct":
                # Veto-1F: final 15% steps fine-tune at alpha=0
                alpha_step = 0.0 if step >= int(0.85 * n_steps) else alpha
            agtf_shell_map = None
            if mode in ("agtf_scalar", "agtf_shell"):
                alpha_step, agtf_shell_map = estimate_agtf_alphas_2d(
                    model, seq[:4, 0], shell_mode=(mode == "agtf_shell"), k_int=k_int, k_max=k_max
                )
                agtf_alpha_hist.append(alpha_step)

            u_cur = seq[:, 0]
            if input_noise_std > 0.0:
                eps_n = torch.randn_like(u_cur)
                if input_noise_highpass:
                    eps_n = spectral_project_2d(eps_n, hp_mask)
                u_cur = u_cur + input_noise_std * eps_n
            loss = torch.tensor(0.0, device=device)
            preds_seq = [] if use_dyslim else None
            for t in range(K):
                if use_grad_ckpt:
                    u_hat = torch.utils.checkpoint.checkpoint(model, u_cur, use_reentrant=False)
                else:
                    u_hat = model(u_cur)
                u_gt = seq[:, t + 1]
                if loss_type == "mse":
                    step_loss = F.mse_loss(u_hat, u_gt)
                elif loss_type == "sobolev_h1":
                    step_loss = sobolev_h1_loss_2d(u_hat, u_gt, weight=0.15)
                elif loss_type == "logspec":
                    step_loss = log_spectrum_loss_2d(u_hat, u_gt, weight=0.05)
                else:
                    raise ValueError(f"Unknown loss_type: {loss_type}")
                loss = loss + step_loss / K
                if preds_seq is not None:
                    preds_seq.append(u_hat)
                if t < K - 1:
                    u_next = apply_teacher_forcing_2d(
                        u_hat,
                        u_gt,
                        mode=mode,
                        alpha=alpha_step,
                        mask=mask,
                        step_idx=t,
                        stf_interval=stf_interval,
                        agtf_alpha_per_shell=agtf_shell_map,
                    )
                    if use_stable_bptt and u_next.requires_grad:
                        # Schnell & Thuerey (ICLR 2024 Poster): bound backward Jacobian norm per step
                        def _clip_bwd_hook(g: torch.Tensor) -> torch.Tensor:
                            gn = g.flatten(1).norm(dim=1, keepdim=True).view(-1, 1, 1, 1)
                            scale = torch.clamp(0.5 / (gn + 1e-8), max=1.0)
                            return g * scale

                        u_next.register_hook(_clip_bwd_hook)
                    u_cur = u_next

            if highk_jvp_weight > 0.0:
                # Veto-1H (External Review P0 #2): High-k stochastic perturbation JVP dissipative regularizer
                loss = loss + highk_jvp_dissipative_reg_2d(model, seq[:8, 0], hp_mask, eps=5e-3, weight=highk_jvp_weight)

            if use_dyslim and preds_seq is not None:
                p_cat = torch.cat(preds_seq, dim=0)
                g_cat = seq[:, 1:].reshape(-1, C, H, W)
                loss = loss + dyslim_mmd_reg_2d(p_cat, g_cat, weight=0.05)

            if use_mno:
                # Li et al. NeurIPS 2022: Markov dissipativity outside attractor ball (R = 3.5)
                u_rad = seq[:8, 0]
                u_rad = u_rad / (u_rad.flatten(1).norm(dim=1).view(-1, 1, 1, 1) + 1e-6) * (3.5 * math.sqrt(C * H * W))
                f_rad = model(u_rad)
                n_in = u_rad.flatten(1).norm(dim=1)
                n_out = f_rad.flatten(1).norm(dim=1)
                diss_loss = F.relu(n_out - 0.98 * n_in).pow(2).mean() / (C * H * W)
                loss = loss + 0.2 * diss_loss

        if not torch.isfinite(loss):
            nan_steps += 1
            opt.zero_grad(set_to_none=True)
            continue

        opt.zero_grad(set_to_none=True)
        loss.backward()

        tot_gn = math.sqrt(sum(float(p.grad.detach().pow(2).sum().item()) for p in model.parameters() if p.grad is not None))
        if not math.isfinite(tot_gn):
            nan_steps += 1
            opt.zero_grad(set_to_none=True)
            continue
        if step >= n_steps // 2:
            raw_gns.append(tot_gn)
            train_losses.append(float(loss.item()))

        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        sched.step()

    # Forensic per-shell gradient flow probe on fixed val sequence (only for unrolled K>=5 arms)
    grad_probe = None
    if mode not in ("pushforward", "1step", "agtf_scalar", "agtf_shell") and K >= 5:
        try:
            grad_probe = measure_shell_grad_spectrum(
                model, val_norm[:8, : K + 1].to(device), mode=mode, K=K, alpha=alpha, mask=mask, k_d=k_d_default
            )
        except Exception:
            grad_probe = None

    # Exact inference latency measurement
    lat = measure_inference_latency_ms(model, test_norm[:1, 0].to(device))

    # Free-running rollout evaluation on val & test
    val_metrics = rollout_eval_2d(model, val_norm, mean, std, horizons=val_horizons, k_d=k_d_default)
    test_metrics = rollout_eval_2d(model, test_norm, mean, std, horizons=test_horizons, k_d=k_d_default)

    if save_ckpt_path is not None:
        save_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state_dict": model.state_dict(), "arm_cfg": arm_cfg}, save_ckpt_path)

    elapsed = time.time() - t0
    t_main = f"T{test_horizons[0]}"
    t_long = f"T{test_horizons[-1]}"
    tm0, tmL = test_metrics[t_main], test_metrics[t_long]
    print(
        f"[{backbone_name} s={seed}] {arm_name:22s} | {t_main} VPT={tm0['vpt_mean']:6.2f} HiSpec={tm0['highk_log_spec_mse']:6.3f} W1={tm0['vorticity_w1']:.3f} | "
        f"{t_long} surv={tmL['survival_rate_pct']:5.1f}% HiSpec={tmL['highk_log_spec_mse']:6.3f} W1={tmL['vorticity_w1']:.3f} | "
        f"lat={lat['mean_ms']:.3f}ms ({elapsed:.1f}s)",
        flush=True,
    )

    return {
        "arm": arm_name,
        "cfg": arm_cfg,
        "k_d_used": float(k_d_used),
        "elapsed_sec": float(elapsed),
        "nan_steps": int(nan_steps),
        "train_loss_tail_mean": float(np.mean(train_losses)) if train_losses else float("nan"),
        "raw_grad_norm_median": float(np.median(raw_gns)) if raw_gns else float("nan"),
        "raw_grad_norm_p95": float(np.percentile(raw_gns, 95)) if raw_gns else float("nan"),
        "agtf_alpha_mean": float(np.mean(agtf_alpha_hist)) if agtf_alpha_hist else None,
        "inference_latency": lat,
        "grad_shell_probe": grad_probe,
        "val": val_metrics,
        "test": test_metrics,
    }


def make_shared_warmstart(
    backbone_name: str,
    backbone_kwargs: dict[str, Any],
    train_norm: torch.Tensor,
    seed: int = 0,
    warm_steps: int = 250,
    batch_size: int = 32,
    lr: float = 1.5e-3,
    device: torch.device | str = "cuda",
) -> dict[str, torch.Tensor]:
    """Identical 1-step warmstart checkpoint shared verbatim across ALL arms for fair comparison."""
    setup_strict_fp32(seed=seed)
    N_tr, T_tr_p1, C, H, W = train_norm.shape
    model = build_backbone(backbone_name, in_channels=C, out_channels=C, **backbone_kwargs).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    rng = torch.Generator(device="cpu").manual_seed(seed + 101)
    model.train()
    for _ in range(warm_steps):
        bi = torch.randint(0, N_tr, (batch_size,), generator=rng)
        bt = torch.randint(0, T_tr_p1 - 1, (batch_size,), generator=rng)
        u0 = train_norm[bi, bt].to(device)
        u1 = train_norm[bi, bt + 1].to(device)
        loss = F.mse_loss(model(u0), u1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def default_stage0a_arms(
    K_long: int = 32,
    steps_long: int = 1000,
    steps_short: int = 1200,
    preset: str = "stage0a_core",
    grad_checkpoint: bool = False,
) -> list[dict[str, Any]]:
    """
    Stage-0a/0b arm presets incorporating all External Review P0/P1 surgical patches:
      - stage0a_core: High-leverage lethal steelmen (Veto-1A/B/C/D/F/G/H) + 2x2 factorial + High-Pass + DM-GTF
      - full: Complete matrix including Pushforward, STF, StableBPTT, DySLIM, MNO, Sharp mask
    """
    bs_long = 12 if K_long >= 32 else 16
    core = [
        # Core short & long baselines
        {"name": "1step", "mode": "1step", "K": 1, "alpha": 0.0, "steps": steps_short, "batch_size": 32},
        {"name": "bptt_K5", "mode": "bptt", "K": 5, "alpha": 0.0, "steps": steps_short, "batch_size": 24},
        {"name": f"bptt_K{K_long}", "mode": "bptt", "K": K_long, "alpha": 0.0, "steps": steps_long, "batch_size": bs_long},
        # Veto-1A: Isotropic GTF sweep
        {"name": "iso_gtf_a015", "mode": "isotropic_gtf", "K": K_long, "alpha": 0.15, "steps": steps_long, "batch_size": bs_long},
        {"name": "iso_gtf_a025", "mode": "isotropic_gtf", "K": K_long, "alpha": 0.25, "steps": steps_long, "batch_size": bs_long},
        {"name": "iso_gtf_a035", "mode": "isotropic_gtf", "K": K_long, "alpha": 0.35, "steps": steps_long, "batch_size": bs_long},
        # Veto-1F (External Review P0 #2): Annealed Isotropic GTF (cosine -> 0 and final 15% alpha=0)
        {"name": "annealed_iso_gtf_a025", "mode": "isotropic_gtf", "K": K_long, "alpha": 0.25, "anneal": "cosine", "steps": steps_long, "batch_size": bs_long},
        {"name": "iso_gtf_ft0_a025", "mode": "isotropic_gtf", "K": K_long, "alpha": 0.25, "anneal": "ft0_15pct", "steps": steps_long, "batch_size": bs_long},
        # Veto-1G (External Review P0 #2): BPTT-5 + Input Noise (Gaussian 1e-3, 1e-2 & High-k 1e-2)
        {"name": "bptt_K5_noise_g1e3", "mode": "bptt", "K": 5, "alpha": 0.0, "input_noise_std": 1e-3, "steps": steps_short, "batch_size": 24},
        {"name": "bptt_K5_noise_g1e2", "mode": "bptt", "K": 5, "alpha": 0.0, "input_noise_std": 1e-2, "steps": steps_short, "batch_size": 24},
        {"name": "bptt_K5_noise_hp1e2", "mode": "bptt", "K": 5, "alpha": 0.0, "input_noise_std": 1e-2, "input_noise_highpass": True, "steps": steps_short, "batch_size": 24},
        # Veto-1B/1C: Sobolev H1
        {"name": "bptt_K5_sobolev_h1", "mode": "bptt", "K": 5, "alpha": 0.0, "loss": "sobolev_h1", "steps": steps_short, "batch_size": 24},
        {"name": "iso_gtf_a025_h1", "mode": "isotropic_gtf", "K": K_long, "alpha": 0.25, "loss": "sobolev_h1", "steps": steps_long, "batch_size": bs_long},
        # Veto-1H (External Review P0 #2): BPTT-5 + High-k JVP Dissipative Regularizer
        {"name": "bptt_K5_highk_jvp", "mode": "bptt", "K": 5, "alpha": 0.0, "highk_jvp_weight": 0.05, "steps": steps_short, "batch_size": 24},
        # Veto-1D: Model-Adaptive aGTF with 3-step JVP/VJP power iteration
        {"name": "agtf_power3", "mode": "agtf_scalar", "K": K_long, "alpha": 0.25, "steps": steps_long, "batch_size": bs_long},
        # 2x2 Mechanism Factorial & Sign-Flip Falsifier
        {"name": "forward_only_dm_a025", "mode": "forward_only_dm", "K": K_long, "alpha": 0.25, "steps": steps_long, "batch_size": bs_long},
        {"name": "backward_only_dm_a025", "mode": "backward_only_dm", "K": K_long, "alpha": 0.25, "steps": steps_long, "batch_size": bs_long},
        {"name": "high_pass_gtf_a025", "mode": "high_pass_gtf", "K": K_long, "alpha": 0.25, "steps": steps_long, "batch_size": bs_long},
        {"name": "dm_gtf_sharp_a025", "mode": "dm_gtf", "K": K_long, "alpha": 0.25, "mask_type": "sharp", "steps": steps_long, "batch_size": bs_long},
        # Ours: DM-GTF (raised cosine, frozen delta_k = max(1, floor(0.15 * k_d)))
        {"name": "dm_gtf_a015", "mode": "dm_gtf", "K": K_long, "alpha": 0.15, "mask_type": "raised_cosine", "steps": steps_long, "batch_size": bs_long},
        {"name": "dm_gtf_a025", "mode": "dm_gtf", "K": K_long, "alpha": 0.25, "mask_type": "raised_cosine", "steps": steps_long, "batch_size": bs_long},
        {"name": "dm_gtf_a035", "mode": "dm_gtf", "K": K_long, "alpha": 0.35, "mask_type": "raised_cosine", "steps": steps_long, "batch_size": bs_long},
    ]
    extra = [
        {"name": "pushforward_K4", "mode": "pushforward", "K": 4, "alpha": 0.0, "steps": steps_short, "batch_size": 32},
        {"name": "pushforward_K16", "mode": "pushforward", "K": 16, "alpha": 0.0, "steps": steps_short, "batch_size": 24},
        {"name": "iso_gtf_a005", "mode": "isotropic_gtf", "K": K_long, "alpha": 0.05, "steps": steps_long, "batch_size": bs_long},
        {"name": "bptt_K5_logspec", "mode": "bptt", "K": 5, "alpha": 0.0, "loss": "logspec", "steps": steps_short, "batch_size": 24},
        {"name": "stf_Klong_tau4", "mode": "stf", "K": K_long, "alpha": 0.0, "stf_interval": 4, "steps": steps_long, "batch_size": bs_long},
        {"name": "agtf_shell", "mode": "agtf_shell", "K": K_long, "alpha": 0.25, "steps": steps_long, "batch_size": bs_long},
        {"name": "stable_bptt", "mode": "bptt", "K": K_long, "alpha": 0.0, "stable_bptt": True, "steps": steps_long, "batch_size": bs_long},
        {"name": "dyslim_K5", "mode": "bptt", "K": 5, "alpha": 0.0, "dyslim": True, "steps": steps_short, "batch_size": 24},
        {"name": "mno_K5", "mode": "bptt", "K": 5, "alpha": 0.0, "loss": "sobolev_h1", "mno": True, "steps": steps_short, "batch_size": 24},
    ]
    arms = core if preset == "stage0a_core" else (core + extra)
    for a in arms:
        a["grad_checkpoint"] = bool(grad_checkpoint)
    return arms


def main() -> int:
    parser = argparse.ArgumentParser(description="AR103-03 2D Chaotic PDE Neural Operator Runner")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="kolmogorov_re1000", choices=["kolmogorov_re1000", "qg_2layer"])
    parser.add_argument("--backbone", type=str, default="fno2d", choices=["fno2d", "modern_unet", "sgno"])
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--k-long", type=int, default=32)
    parser.add_argument("--stride", type=int, default=1, help="Temporal subsample stride on saved DNS trajectories")
    parser.add_argument("--steps-k24", type=int, default=1000)
    parser.add_argument("--steps-short", type=int, default=1200)
    parser.add_argument("--preset", type=str, default="stage0a_core", choices=["stage0a_core", "full"])
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--kd-mode", type=str, default="field_power", choices=["field_power", "kinetic_from_vorticity"])
    parser.add_argument("--eta", type=float, default=0.95)
    parser.add_argument("--arms", type=str, default="all", help="Comma-separated arm subset or 'all'")
    parser.add_argument("--val-horizons", type=str, default="150,250")
    parser.add_argument("--test-horizons", type=str, default="200,330")
    args = parser.parse_args()

    t0 = time.time()
    fp32_info = setup_strict_fp32(seed=args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = Path(args.data_dir)
    prefix = "kolmogorov_re1000" if args.dataset == "kolmogorov_re1000" else "qg_2layer"
    train_np = np.load(data_dir / f"{prefix}_train.npy")
    val_np = np.load(data_dir / f"{prefix}_val.npy")
    test_np = np.load(data_dir / f"{prefix}_test.npy")

    if args.stride > 1:
        train_np = train_np[:, :: args.stride]
        val_np = val_np[:, :: args.stride]
        test_np = test_np[:, :: args.stride]

    # Ensure shape (N, T+1, C, H, W)
    if train_np.ndim == 4:
        train_np = train_np[:, :, None, :, :]
        val_np = val_np[:, :, None, :, :]
        test_np = test_np[:, :, None, :, :]

    train_t = torch.from_numpy(train_np.astype(np.float32))
    val_t = torch.from_numpy(val_np.astype(np.float32))
    test_t = torch.from_numpy(test_np.astype(np.float32))

    # Per-channel normalization from train split ONLY
    mean = train_t.mean(dim=(0, 1, 3, 4), keepdim=True)
    std = train_t.std(dim=(0, 1, 3, 4), keepdim=True).clamp(min=1e-5)
    train_norm = (train_t - mean) / std
    val_norm = (val_t - mean) / std
    test_norm = (test_t - mean) / std

    _, _, C, H, W = train_norm.shape
    ks, E_train = compute_radial_spectrum_2d(train_t[:, :: max(1, train_t.shape[1] // 40)], mode=args.kd_mode)
    k_d, cum_energy = determine_kd_from_spectrum(ks, E_train, eta=args.eta)
    delta_k_frozen = compute_frozen_delta_k(k_d)
    mask_ref = build_spectral_mask_2d(H, W, k_d=k_d, delta_k=delta_k_frozen, mask_type="raised_cosine", device=device)
    sym_audit = verify_rfft2_conjugate_symmetry(mask_ref, H, W, atol=1e-6)
    k_rad_np = rfft2_wavenumber_grid(H, W).numpy()
    active_mode_frac = float((k_rad_np <= k_d).mean())
    print(
        f"Dataset={args.dataset} stride={args.stride} K_long={args.k_long} shape={tuple(train_norm.shape)} | "
        f"kd_mode={args.kd_mode} eta={args.eta} -> k_d={k_d:.1f} delta_k={delta_k_frozen:.1f} "
        f"(cum={cum_energy:.4f}, mode_frac={100*active_mode_frac:.1f}%) | rfft2_sym_err={sym_audit['max_err']:.2e}",
        flush=True,
    )

    backbone_kwargs: dict[str, Any] = {}
    if args.backbone == "fno2d":
        backbone_kwargs = {"modes": 16, "width": 36, "n_layers": 4}
    elif args.backbone == "modern_unet":
        backbone_kwargs = {"base_ch": 32}
    elif args.backbone == "sgno":
        backbone_kwargs = {"modes": 16, "width": 32, "n_layers": 3, "grid_size": H}

    init_sd = make_shared_warmstart(args.backbone, backbone_kwargs, train_norm, seed=args.seed, device=device)
    val_horizons = [int(x) for x in args.val_horizons.split(",")]
    test_horizons = [int(x) for x in args.test_horizons.split(",")]

    all_arms = default_stage0a_arms(
        K_long=args.k_long,
        steps_long=args.steps_k24,
        steps_short=args.steps_short,
        preset=args.preset,
        grad_checkpoint=(args.grad_checkpoint or args.backbone == "modern_unet"),
    )
    if args.arms != "all":
        wanted = {x.strip() for x in args.arms.split(",")}
        all_arms = [a for a in all_arms if a["name"] in wanted]

    results = {}
    for arm_cfg in all_arms:
        res = train_arm_2d(
            arm_cfg=arm_cfg,
            backbone_name=args.backbone,
            backbone_kwargs=backbone_kwargs,
            init_sd=init_sd,
            train_norm=train_norm,
            val_norm=val_norm,
            test_norm=test_norm,
            mean=mean,
            std=std,
            k_d_default=k_d,
            k_shells=ks,
            E_train=E_train,
            val_horizons=val_horizons,
            test_horizons=test_horizons,
            seed=args.seed,
            device=device,
        )
        results[arm_cfg["name"]] = res

        # Checkpoint partial JSON after every arm so zero work is ever lost
        out_obj = {
            "experiment": f"AR103-03_{args.dataset}_{args.backbone}_seed{args.seed}",
            "dataset": args.dataset,
            "stride": int(args.stride),
            "K_long": int(args.k_long),
            "backbone": args.backbone,
            "backbone_kwargs": backbone_kwargs,
            "seed": int(args.seed),
            "fp32_info": fp32_info,
            "spectral_mask_meta": {
                "kd_mode": args.kd_mode,
                "eta": float(args.eta),
                "k_d": float(k_d),
                "delta_k_frozen": float(delta_k_frozen),
                "cum_energy": float(cum_energy),
                "active_mode_frac": float(active_mode_frac),
                "rfft2_symmetry": sym_audit,
            },
            "arms": results,
            "elapsed_sec": float(time.time() - t0),
        }
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
        os.replace(tmp, out_path)

    print(f"Completed {len(results)} arms in {time.time() - t0:.1f}s -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
