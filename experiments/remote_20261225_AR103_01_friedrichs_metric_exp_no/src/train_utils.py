"""Shared fair training & evaluation utilities for AR103-01 (Stage-0a & Stage-0b).

Ensures strict G8/G12 fairness across all arms:
- Same physical GPU, strict torch.float32, allow_tf32=False
- Identical train-only normalization stats and conditioning channels
- Identical optimizer, LR schedule, batch size, total gradient steps
- Records linear-branch energy ratio (Auditor Check #5) and per-t_cool stratification
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from fno_backbone import CoupledPDENeuralOperator, count_parameters
from metrics_utils import benchmark_step_latency_ms, compute_rollout_metrics


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def train_and_eval_nonlinear_arm(
    arm: str,
    ds: Dict[str, Any],
    seed: int,
    fno_width: int = 36,
    modes_y: int = 12,
    modes_x: int = 12,
    etd_modes_y: int = 12,
    etd_modes_x: int = 12,
    steps: int = 800,
    batch_size: int = 16,
    lr: float = 2e-3,
    rollout_k: int = 4,
    ssp_weight: float = 0.05,
) -> Dict[str, Any]:
    """Train one arm on a nonlinear coupled PDE dataset and return full diagnostics."""
    set_seed(seed)
    dev = ds["train"].device
    n_tr, t_tr_p1, c, h, w = ds["train"].shape
    mean = ds["mean"].view(1, 1, c, 1, 1)
    std = ds["std"].view(1, 1, c, 1, 1)
    tr_norm = (ds["train"] - mean) / std
    te_phys = ds["test"]
    te_ic_norm = (te_phys[:, 0] - ds["mean"].view(1, c, 1, 1)) / ds["std"].view(1, c, 1, 1)

    tr_cond = ds.get("train_cond", None)
    te_cond = ds.get("test_cond", None)
    cond_ch = int(ds.get("cond_channels", 0))
    mirror_y = bool(ds.get("mirror_y", False))

    model = CoupledPDENeuralOperator(
        arm=arm,
        channels=c,
        height=h,
        width=w,
        fno_width=fno_width,
        fno_modes_y=modes_y,
        fno_modes_x=modes_x,
        etd_modes_y=etd_modes_y,
        etd_modes_x=etd_modes_x,
        dt=float(ds.get("dt", 1.0)),
        mirror_y=mirror_y,
        cond_channels=cond_ch,
        linear_only=False,
        ssp_weight=ssp_weight,
    ).to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    t0 = time.perf_counter()
    model.train()
    k_bptt = 5 if arm == "fno2d_bptt5" else rollout_k
    max_start = max(1, t_tr_p1 - max(k_bptt, 5) - 1)

    for step in range(steps):
        bi = torch.randint(0, n_tr, (batch_size,), device=dev)
        ti = torch.randint(0, max_start, (batch_size,), device=dev)
        cb = tr_cond[bi] if tr_cond is not None else None

        if arm == "fno2d":
            pred = model(tr_norm[bi, ti], cond=cb)
            loss = F.mse_loss(pred, tr_norm[bi, ti + 1])
        elif arm == "fno2d_pf":
            u0 = tr_norm[bi, ti]
            loss1 = F.mse_loss(model(u0, cond=cb), tr_norm[bi, ti + 1])
            if step < int(0.2 * steps):
                loss = loss1
            else:
                k_pf = 1 + int(step % 3)
                u_pf = u0
                with torch.no_grad():
                    for _ in range(k_pf):
                        u_pf = model(u_pf, cond=cb)
                loss = 0.5 * loss1 + 0.5 * F.mse_loss(model(u_pf, cond=cb), tr_norm[bi, ti + k_pf + 1])
        elif arm == "fno2d_bptt5":
            # Steelman residual FNO-2D + 5-step unrolled BPTT (1-step warmup then 5-step unrolled)
            k_cur = 1 if step < int(0.2 * steps) else 5
            u = tr_norm[bi, ti]
            loss = torch.zeros((), device=dev)
            for j in range(k_cur):
                u = model(u, cond=cb)
                loss = loss + F.mse_loss(u, tr_norm[bi, ti + j + 1]) / k_cur
        else:
            # Uniform recipe across ALL ETD arms (SGNO, SSP, Unconstrained, Veto-1A/B/C/D, FME-NO):
            # 15% linear spectral warmup -> 1-step joint -> k-step unrolled BPTT
            lin_only = step < int(0.15 * steps)
            k_cur = 1 if step < int(0.30 * steps) else rollout_k
            u = tr_norm[bi, ti]
            loss = torch.zeros((), device=dev)
            for j in range(k_cur):
                u = model(u, cond=cb, use_linear_only=lin_only)
                loss = loss + F.mse_loss(u, tr_norm[bi, ti + j + 1]) / k_cur
            loss = loss + model.reg_loss()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    train_s = time.perf_counter() - t0

    # Rollout evaluation + Auditor Check #5 linear branch energy ratio
    t_roll = te_phys.shape[1] - 1
    pred_norm, branch_stats = model.rollout(
        te_ic_norm, steps=t_roll, cond=te_cond, use_cache=True, track_branch_ratio=True
    )
    pred_phys = pred_norm * std + mean
    metrics = compute_rollout_metrics(pred_phys, te_phys[:, 1:], ds["std"])
    metrics.update(branch_stats)
    metrics["num_params"] = count_parameters(model)
    metrics["train_time_s"] = round(train_s, 2)

    # Per-t_cool stratification when available (The Well)
    if "test_tcool_raw" in ds:
        tc_arr = np.asarray(ds["test_tcool_raw"])
        strat = {}
        for val in sorted(set(round(float(x), 6) for x in tc_arr)):
            idx = np.where(np.isclose(tc_arr, val, rtol=1e-3, atol=1e-6))[0]
            if len(idx) > 0:
                idx_t = torch.tensor(idx, dtype=torch.long, device=dev)
                sub_m = compute_rollout_metrics(pred_phys[idx_t], te_phys[idx_t, 1:], ds["std"])
                strat[str(val)] = {
                    "n_traj": int(len(idx)),
                    "gmean_nrmse": round(sub_m["gmean_nrmse"], 5),
                    "vpt_corr_08": round(sub_m["vpt_corr_08"], 2),
                }
        metrics["per_tcool_stratified"] = strat

    # Strict FP32 single-step latency on same GPU (batch=1)
    sample_b1 = te_ic_norm[:1].contiguous()
    cond_b1 = te_cond[:1].contiguous() if te_cond is not None else None
    metrics["latency_ms_cached"] = round(
        benchmark_step_latency_ms(
            model, sample_b1, use_cache=True, cond=cond_b1
        ),
        4,
    )
    metrics["latency_ms_uncached"] = round(
        benchmark_step_latency_ms(
            model, sample_b1, use_cache=False, cond=cond_b1
        ),
        4,
    )

    if model.propagator is not None and hasattr(model.propagator, "spectral_diagnostics"):
        metrics["spectral_diagnostics"] = model.propagator.spectral_diagnostics(
            channel_std=ds["std"], max_power=200
        )
    return metrics
