#!/usr/bin/env python3
"""NV103-02 (Complex-BBL) Stage-0a Phenomenon-First Probe on 1D KS + 1D Burgers.

Verifies before Stage-0b full 6-arm Veto-1 duel:
  1. Exact analytic properties on real ETD-RK4 data:
       - Strict shift invariance of Complex Analytic Bicoherence (max|dT| < 1e-6);
       - Real-Only bandpass triple product blind to antisymmetric shocks (Im(B) cancellation);
       - Dominance of imaginary bicoherence Im(B) in Burgers shocks & KS energy cascade.
  2. Phenomenon-first headroom & early triadic decoherence window (Fig. 1 data):
       Trains Oracle (4-step unrolled BPTT), Pushforward+L2, and Pushforward+BSP
       with identical FNO-1D residual architecture, identical initial weights, identical
       training trajectories, strict FP32 (allow_tf32=False), and disjoint probe/holdout splits.
       Measures step-by-step PSD error vs Complex Bicoherence error (Re/Im split),
       pre-collapse decoherence ratio, lead-time before collapse, and partial correlation
       between early bicoherence error and future coherent horizon controlling for PSD & L2.
  3. Synchronized 100-step timing & gradient safety benchmark across ALL 7 Stage-0b arms
     (pf_l2, pf_h1, pf_bsp, pf_ffl, pf_skew, pf_real_bbl, pf_complex_bbl) on the same GPU.
  4. Full Tier-1 harness compliance: enforce_strict_fp32, assert_zero_t0_leakage,
     assert_arm_parity, evaluate_gate0_probe (disjoint probe_seeds vs holdout_seeds
     with SHA-256 initial-state fingerprints).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

try:
    from experiments.common import tier1_harness as th
except ImportError:
    import tier1_harness as th  # type: ignore[no-redef]

try:
    from experiments.nv103_02_bbl_pde import pde_core as pc
except ImportError:
    import pde_core as pc  # type: ignore[no-redef]


DEFAULT_STAGE0A_ARMS = ("oracle_unrolled_bptt", "pf_l2", "pf_bsp")
BENCH_ARMS = (
    "pf_l2",
    "pf_h1",
    "pf_bsp",
    "pf_log_power_rms",
    "pf_ffl",
    "pf_amp_phase",
    "pf_skew",
    "pf_s3",
    "pf_real_bbl",
    "pf_complex_bbl_re_only",
    "pf_complex_bbl_im_only",
    "pf_complex_bbl",
)


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 3:
        return 0.0
    xc = x - x.mean()
    yc = y - y.mean()
    denom = float(np.linalg.norm(xc) * np.linalg.norm(yc))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(xc, yc) / denom)


def _rankdata(a: np.ndarray) -> np.ndarray:
    """P0-5: Exact average-rank tie handling (equivalent to scipy.stats.rankdata(method='average'))."""
    arr = np.asarray(a, dtype=np.float64)
    n = arr.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sorted_arr = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_arr[j] == sorted_arr[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 3:
        return 0.0
    return _pearson(_rankdata(x), _rankdata(y))


def _partial_corr_and_r2(x: np.ndarray, y: np.ndarray, controls: np.ndarray) -> tuple[float, float]:
    """Return (partial Pearson corr(x, y | controls), residual_var_frac of x after controls)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    C = np.asarray(controls, dtype=np.float64)
    if x.size < 5:
        return 0.0, 0.0
    if C.ndim == 1:
        C = C[:, None]
    X_design = np.concatenate([np.ones((x.size, 1), dtype=np.float64), C], axis=1)
    bx, *_ = np.linalg.lstsq(X_design, x, rcond=None)
    by, *_ = np.linalg.lstsq(X_design, y, rcond=None)
    rx = x - X_design @ bx
    ry = y - X_design @ by
    var_x = float(np.var(x))
    res_var_frac = float(np.var(rx) / var_x) if var_x > 1e-18 else 0.0
    return _pearson(rx, ry), res_var_frac


def _partial_corr_bootstrap_ci(
    x: np.ndarray,
    y: np.ndarray,
    controls: np.ndarray,
    n_boot: int = 1000,
    rng_seed: int = 2027,
) -> dict[str, Any]:
    """P0-5 / G29: Partial Pearson & Rank-Spearman correlation with trajectory-level
    resample-AND-refit bootstrap 95% CI, plus residual variance fraction of x."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    C = np.asarray(controls, dtype=np.float64)
    if C.ndim == 1:
        C = C[:, None]
    n = x.size
    if n < 6:
        return {
            "n_samples": int(n),
            "partial_pearson": 0.0,
            "partial_pearson_ci95": [0.0, 0.0],
            "partial_spearman": 0.0,
            "partial_spearman_ci95": [0.0, 0.0],
            "x_residual_var_frac": 0.0,
        }
    p_pt, res_vf = _partial_corr_and_r2(x, y, C)
    # Rank-based partial correlation (robust to right-censoring ties)
    rx_all = _rankdata(x)
    ry_all = _rankdata(y)
    rC_all = np.column_stack([_rankdata(C[:, j]) for j in range(C.shape[1])])
    s_pt, _ = _partial_corr_and_r2(rx_all, ry_all, rC_all)

    rng = np.random.default_rng(rng_seed)
    p_boots = np.empty(n_boot, dtype=np.float64)
    s_boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        xb, yb, Cb = x[idx], y[idx], C[idx]
        p_boots[b], _ = _partial_corr_and_r2(xb, yb, Cb)
        rxb = _rankdata(xb)
        ryb = _rankdata(yb)
        rCb = np.column_stack([_rankdata(Cb[:, j]) for j in range(Cb.shape[1])])
        s_boots[b], _ = _partial_corr_and_r2(rxb, ryb, rCb)
    return {
        "n_samples": int(n),
        "partial_pearson": round(float(p_pt), 4),
        "partial_pearson_ci95": [round(float(np.quantile(p_boots, 0.025)), 4), round(float(np.quantile(p_boots, 0.975)), 4)],
        "partial_spearman": round(float(s_pt), 4),
        "partial_spearman_ci95": [round(float(np.quantile(s_boots, 0.025)), 4), round(float(np.quantile(s_boots, 0.975)), 4)],
        "x_residual_var_frac": round(float(res_vf), 4),
    }


def _bootstrap_paired_mean_ci(
    vals: np.ndarray,
    n_boot: int = 2000,
    rng_seed: int = 2027,
) -> tuple[float, list[float]]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return 0.0, [0.0, 0.0]
    pt = float(np.mean(arr))
    if arr.size < 3:
        return round(pt, 5), [round(pt, 5), round(pt, 5)]
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    bmeans = arr[idx].mean(axis=1)
    return round(pt, 5), [round(float(np.quantile(bmeans, 0.025)), 5), round(float(np.quantile(bmeans, 0.975)), 5)]


def build_pde_dataset(
    cfg: pc.PDEConfig,
    pde_idx: int,
    seed: int,
    n_train: int,
    n_val: int,
) -> dict[str, Any]:
    """Generate strictly disjoint train & val trajectories with SHA-256 fingerprint checks."""
    seed_tr = 100_000 + pde_idx * 10_000 + int(seed) * 100 + 1
    seed_va = 100_000 + pde_idx * 10_000 + int(seed) * 100 + 2

    tr_traj, tr_fps = pc.generate_pde_trajectories_np(
        cfg, n_traj=n_train, seed=seed_tr, n_steps=cfg.n_steps_train
    )
    va_traj, va_fps = pc.generate_pde_trajectories_np(
        cfg, n_traj=n_val, seed=seed_va, n_steps=cfg.n_steps_eval
    )
    overlap = set(tr_fps) & set(va_fps)
    if overlap:
        raise AssertionError(f"Train/Val initial-state fingerprint overlap on {cfg.name} seed={seed}: {len(overlap)}")

    # Compute normalization scale & blowup cap STRICTLY from train split only (P0-6 zero val leakage)
    u_std = float(np.std(tr_traj, dtype=np.float64))
    if u_std < 1e-8:
        raise RuntimeError(f"Degenerate train std={u_std} on {cfg.name}")
    tr_norm = (tr_traj / u_std).astype(np.float32)
    va_norm = (va_traj / u_std).astype(np.float32)
    train_abs_max = float(np.max(np.abs(tr_norm)))

    # Aggregate split fingerprint for Gate-0 receipt
    split_fp = pc.fingerprint_array(va_traj[:, 0, :])
    return {
        "train_raw": tr_traj,
        "val_raw": va_traj,
        "train_norm": tr_norm,
        "val_norm": va_norm,
        "u_std": u_std,
        "train_abs_max": train_abs_max,
        "train_fps": tr_fps,
        "val_fps": va_fps,
        "val_split_fingerprint": split_fp,
    }


def make_holdout_fingerprints(
    cfg: pc.PDEConfig,
    pde_idx: int,
    holdout_seeds: list[int],
    n_val: int,
) -> list[str]:
    """Generate t=0 initial-state fingerprints for holdout seeds (zero training/eval touch)."""
    fps: list[str] = []
    for h_seed in holdout_seeds:
        seed_ho = 100_000 + pde_idx * 10_000 + int(h_seed) * 100 + 2
        # Only integrate 1 step after burn-in? Even cleaner: same IC + burn-in t=0 snapshot (n_steps=0)
        ho_t0, _ = pc.generate_pde_trajectories_np(cfg, n_traj=n_val, seed=seed_ho, n_steps=0)
        fps.append(pc.fingerprint_array(ho_t0[:, 0, :]))
    return fps


def prebuild_training_schedule(
    n_traj: int,
    n_steps_train: int,
    epochs: int,
    batch_size: int,
    max_unroll: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """Build deterministic shared (traj_idx, t_start, pf_steps) mini-batches so ALL
    Pushforward arms see the exact same data order and pushforward depth sequence.
    P0-7 fix: max_t0 = n_steps_train - max_unroll (includes last valid start index)."""
    rng = np.random.default_rng(int(seed) * 9973 + 17)
    max_t0 = n_steps_train - max_unroll
    if max_t0 < 1:
        raise ValueError(f"n_steps_train={n_steps_train} too short for max_unroll={max_unroll}")

    all_pairs_tr = np.repeat(np.arange(n_traj, dtype=np.int64), max_t0 + 1)
    all_pairs_t0 = np.tile(np.arange(max_t0 + 1, dtype=np.int64), n_traj)
    n_total = all_pairs_tr.size
    schedule: list[tuple[np.ndarray, np.ndarray, int]] = []

    for ep in range(epochs):
        perm = rng.permutation(n_total)
        frac = ep / float(max(1, epochs))
        for start in range(0, n_total - batch_size + 1, batch_size):
            idx = perm[start : start + batch_size]
            if frac < 0.20:
                pf_k = 0
            elif frac < 0.50:
                pf_k = int(rng.integers(0, 2))  # {0, 1}
            else:
                pf_k = int(rng.integers(0, max_unroll))  # {0, 1, 2, 3}
            schedule.append((all_pairs_tr[idx], all_pairs_t0[idx], pf_k))
    return schedule


def _check_params_grad_finite_and_norm(model: nn.Module) -> tuple[bool, float]:
    """P0-7: Inspect EVERY parameter gradient p.grad for finiteness and compute pre-clip L2 norm."""
    sq_sum = 0.0
    for p in model.parameters():
        if p.grad is None:
            continue
        if not bool(torch.isfinite(p.grad).all().item()):
            return False, float("inf")
        gn = float(torch.linalg.vector_norm(p.grad.detach()).item())
        sq_sum += gn * gn
    return True, math.sqrt(sq_sum)


def train_single_arm(
    arm_name: str,
    cfg: pc.PDEConfig,
    train_norm: np.ndarray,
    init_state_dict: dict[str, torch.Tensor],
    schedule: list[tuple[np.ndarray, np.ndarray, int]],
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    aux_weight: float,
    bsp_eps: float,
    width: int,
    modes: int,
    n_layers: int,
    device: torch.device,
) -> tuple[pc.FNO1dResidual, dict[str, Any]]:
    """Train one arm from identical initial weights and shared batch schedule,
    with P0-7 per-parameter gradient finiteness check and blocked abnormal updates."""
    model = pc.FNO1dResidual(width=width, modes=modes, n_layers=n_layers).to(device=device, dtype=torch.float32)
    model.load_state_dict(copy.deepcopy(init_state_dict))
    criterion = pc.PDELossSuite(
        n_grid=cfg.n_grid,
        domain_length=cfg.domain_length,
        arm_name=arm_name,
        aux_weight=aux_weight,
        bsp_eps=bsp_eps,
    ).to(device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = len(schedule)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps), eta_min=lr * 0.02)

    train_t = torch.from_numpy(train_norm).to(device=device, dtype=torch.float32)
    steps_per_epoch = max(1, total_steps // max(1, epochs))

    _sync_cuda(device)
    t_start = time.perf_counter()

    tail_l2: list[float] = []
    tail_aux: list[float] = []
    pre_clip_norms: list[float] = []
    nonfinite_loss_steps = 0
    nonfinite_grad_steps = 0
    blocked_updates = 0

    model.train()
    for step_idx, (tr_idx_np, t0_np, pf_k) in enumerate(schedule):
        tr_idx = torch.from_numpy(tr_idx_np).to(device=device)
        t0 = torch.from_numpy(t0_np).to(device=device)
        u_cur = train_t[tr_idx, t0]

        optimizer.zero_grad(set_to_none=True)

        if arm_name == "oracle_unrolled_bptt":
            ep_frac = (step_idx // steps_per_epoch) / float(max(1, epochs))
            k_roll = 1 if ep_frac < 0.20 else (2 if ep_frac < 0.50 else 4)
            total_loss = torch.zeros((), device=device, dtype=torch.float32)
            l2_acc = torch.zeros((), device=device, dtype=torch.float32)
            aux_acc = torch.zeros((), device=device, dtype=torch.float32)
            u_step = u_cur
            for s in range(1, k_roll + 1):
                u_step = model(u_step)
                u_tgt = train_t[tr_idx, t0 + s]
                ls, l2_s, aux_s = criterion(u_step, u_tgt)
                total_loss = total_loss + ls / float(k_roll)
                l2_acc = l2_acc + l2_s.detach() / float(k_roll)
                aux_acc = aux_acc + aux_s.detach() / float(k_roll)
            loss = total_loss
            l2_val = l2_acc
            aux_val = aux_acc
        else:
            if pf_k > 0:
                with torch.no_grad():
                    u_pf = u_cur
                    for _ in range(pf_k):
                        u_pf = model(u_pf)
                u_in = u_pf.detach()
            else:
                u_in = u_cur
            u_pred = model(u_in)
            u_tgt = train_t[tr_idx, t0 + pf_k + 1]
            loss, l2_val, aux_val = criterion(u_pred, u_tgt)

        if not bool(torch.isfinite(loss).item()):
            nonfinite_loss_steps += 1
            blocked_updates += 1
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            continue

        loss.backward()
        # P0-7: explicit per-parameter p.grad finiteness check & pre-clip norm logging
        grads_ok, pre_norm = _check_params_grad_finite_and_norm(model)
        if not grads_ok:
            nonfinite_grad_steps += 1
            blocked_updates += 1
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            continue

        pre_clip_norms.append(pre_norm)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        if step_idx >= total_steps - min(100, total_steps):
            tail_l2.append(float(l2_val.detach().item()))
            tail_aux.append(float(aux_val.detach().item()))

    _sync_cuda(device)
    wall_s = time.perf_counter() - t_start

    mean_tail_l2 = float(np.mean(tail_l2)) if tail_l2 else float("nan")
    mean_tail_aux = float(np.mean(tail_aux)) if tail_aux else 0.0
    gn_arr = np.asarray(pre_clip_norms, dtype=np.float64) if pre_clip_norms else np.zeros(1)
    train_meta = {
        "arm_name": arm_name,
        "aux_weight": round(float(aux_weight), 5),
        "bsp_eps": bsp_eps if arm_name == "pf_bsp" else None,
        "total_steps": total_steps,
        "train_wall_s": round(wall_s, 3),
        "nonfinite_loss_steps": int(nonfinite_loss_steps),
        "nonfinite_grad_steps": int(nonfinite_grad_steps),
        "blocked_updates": int(blocked_updates),
        "pre_clip_grad_norm_quantiles": {
            "p50": round(float(np.quantile(gn_arr, 0.50)), 4),
            "p95": round(float(np.quantile(gn_arr, 0.95)), 4),
            "max": round(float(np.max(gn_arr)), 4),
        },
        "tail_l2_loss": round(mean_tail_l2, 6),
        "tail_aux_loss": round(mean_tail_aux, 6),
        "tail_weighted_aux_to_l2_ratio": round(
            (aux_weight * mean_tail_aux) / max(mean_tail_l2, 1e-8), 4
        )
        if arm_name not in ("pf_l2", "oracle_unrolled_bptt")
        else 0.0,
    }
    return model, train_meta


def calibrate_bsp_on_inner_train(
    cfg: pc.PDEConfig,
    train_norm: np.ndarray,
    train_abs_max: float,
    init_state_dict: dict[str, torch.Tensor],
    seed: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    width: int,
    modes: int,
    n_layers: int,
    device: torch.device,
    cal_epochs: int = 15,
) -> tuple[float, float, list[dict[str, Any]]]:
    """P0-3: Screen 2 stable bsp_eps x 2 aux_weight strictly inside train_norm
    (85% sub_train / 15% inner_cal, ZERO val touch) to prevent under-tuned BSP Eq.7."""
    n_tot = train_norm.shape[0]
    n_sub = max(16, int(round(0.85 * n_tot)))
    sub_tr = train_norm[:n_sub]
    inner_cal = train_norm[n_sub:]
    if inner_cal.shape[0] < 4:
        return 1e-5, 0.25, []

    cal_sched = prebuild_training_schedule(
        n_traj=sub_tr.shape[0],
        n_steps_train=cfg.n_steps_train,
        epochs=cal_epochs,
        batch_size=min(batch_size, sub_tr.shape[0] * 4),
        max_unroll=4,
        seed=seed * 3571 + 29,
    )

    grid = [
        (1e-5, 0.10),
        (1e-5, 0.50),
        (1e-4, 0.10),
        (1e-4, 0.50),
    ]
    records: list[dict[str, Any]] = []
    best_cfg = (1e-5, 0.10)
    best_score = -1e9
    blowup_cap = 10.0 * float(train_abs_max)
    inner_t = torch.from_numpy(inner_cal).to(device=device, dtype=torch.float32)
    T_cal = inner_cal.shape[1] - 1

    for eps_c, w_c in grid:
        m, tr_m = train_single_arm(
            arm_name="pf_bsp",
            cfg=cfg,
            train_norm=sub_tr,
            init_state_dict=init_state_dict,
            schedule=cal_sched,
            epochs=cal_epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            aux_weight=w_c,
            bsp_eps=eps_c,
            width=width,
            modes=modes,
            n_layers=n_layers,
            device=device,
        )
        m.eval()
        with torch.no_grad():
            u_cur = inner_t[:, 0, :]
            blown = torch.zeros((inner_t.shape[0],), dtype=torch.bool, device=device)
            corr_mat = np.zeros((inner_t.shape[0], T_cal), dtype=np.float64)
            for t in range(1, T_cal + 1):
                u_cur = m(u_cur)
                bad = (~torch.isfinite(u_cur).all(dim=-1)) | (u_cur.abs().amax(dim=-1) > blowup_cap)
                blown = blown | bad
                u_cur = torch.where(blown.unsqueeze(-1), torch.clamp(torch.nan_to_num(u_cur, 0.0), -blowup_cap, blowup_cap), u_cur)
                ut = inner_t[:, t, :]
                ac = u_cur - u_cur.mean(dim=-1, keepdim=True)
                bc = ut - ut.mean(dim=-1, keepdim=True)
                cv = ((ac * bc).sum(dim=-1) / (torch.linalg.vector_norm(ac, dim=-1).clamp_min(1e-8) * torch.linalg.vector_norm(bc, dim=-1).clamp_min(1e-8))).cpu().numpy()
                corr_mat[:, t - 1] = np.where((~blown).cpu().numpy(), cv, 0.0)
            h_list = []
            for i in range(corr_mat.shape[0]):
                bd = np.where(corr_mat[i] < 0.80)[0]
                h_list.append(float(bd[0]) if bd.size > 0 else float(T_cal))
            norm_h = float(np.mean(h_list)) / float(T_cal)
            b_rate = float(blown.float().mean().item())
        safe_ok = (tr_m["nonfinite_grad_steps"] == 0 and tr_m["blocked_updates"] == 0 and b_rate <= 0.05)
        score = norm_h - 2.0 * b_rate if safe_ok else -10.0
        rec = {
            "bsp_eps": eps_c,
            "aux_weight": w_c,
            "inner_cal_norm_horizon": round(norm_h, 5),
            "inner_cal_blowup_rate": round(b_rate, 5),
            "tail_weighted_aux_to_l2_ratio": tr_m["tail_weighted_aux_to_l2_ratio"],
            "safe_ok": safe_ok,
        }
        records.append(rec)
        if score > best_score:
            best_score = score
            best_cfg = (eps_c, w_c)
    return best_cfg[0], best_cfg[1], records


@torch.no_grad()
def _compute_attractor_stats_np(pred_late: np.ndarray, true_late: np.ndarray, cfg: pc.PDEConfig) -> dict[str, Any]:
    """Compute late-rollout ensemble PSD, Complex-BBL (Re/Im), gradient moments,
    and Burgers shock-steepness / dissipation diagnostics."""
    N = pred_late.shape[-1]
    res_p_ens = pc.compute_complex_and_real_bicoherence_np(pred_late, eps=1e-5, ensemble=True)
    res_t_ens = pc.compute_complex_and_real_bicoherence_np(true_late, eps=1e-5, ensemble=True)

    pp_ens = res_p_ens["band_power"].mean(axis=0)
    pt_ens = res_t_ens["band_power"].mean(axis=0)
    att_psd_err = float(np.linalg.norm(pp_ens - pt_ens) / (np.linalg.norm(pt_ens) + 1e-12))
    Tp_e = res_p_ens["T_complex"]
    Tt_e = res_t_ens["T_complex"]
    att_bbl_err = float(np.linalg.norm(Tp_e - Tt_e) / (np.linalg.norm(Tt_e) + 1e-12))
    att_bbl_im_err = float(np.linalg.norm(np.imag(Tp_e - Tt_e)) / (np.linalg.norm(Tt_e) + 1e-12))
    att_bbl_re_err = float(np.linalg.norm(np.real(Tp_e - Tt_e)) / (np.linalg.norm(Tt_e) + 1e-12))

    # Multi-scale 3rd-order structure function S3(r) error (independent physical 3rd-order stat)
    def s3_profile(arr2d: np.ndarray) -> np.ndarray:
        vals = []
        for r in (1, 2, 4, 8, 16):
            du = np.roll(arr2d, -r, axis=-1) - arr2d
            s2 = float(np.mean(du * du))
            s3 = float(np.mean(du * du * du))
            vals.append(s3 / ((s2 + 1e-8) ** 1.5))
        return np.asarray(vals, dtype=np.float64)

    s3_p = s3_profile(pred_late)
    s3_t = s3_profile(true_late)
    att_s3_rel_err = float(np.linalg.norm(s3_p - s3_t) / (np.linalg.norm(s3_t) + 1e-12))

    dx = cfg.domain_length / float(N)
    du_p = (np.roll(pred_late, -1, axis=-1) - pred_late) / dx
    du_t = (np.roll(true_late, -1, axis=-1) - true_late) / dx

    def grad_moments(du: np.ndarray) -> tuple[float, float]:
        duc = du - du.mean()
        sd = float(np.std(duc)) + 1e-12
        z = duc / sd
        return float(np.mean(z**3)), float(np.mean(z**4))

    sp_sk, sp_ku = grad_moments(du_p)
    st_sk, st_ku = grad_moments(du_t)
    # Shock steepness & dissipation rate (for Burgers shock companion)
    max_slope_p = float(np.mean(np.max(np.abs(du_p), axis=-1)))
    max_slope_t = float(np.mean(np.max(np.abs(du_t), axis=-1)))
    diss_p = float(np.mean(du_p**2))
    diss_t = float(np.mean(du_t**2))
    return {
        "ens_psd_rel_err": round(att_psd_err, 5),
        "ens_bbl_rel_err": round(att_bbl_err, 5),
        "ens_bbl_re_err": round(att_bbl_re_err, 5),
        "ens_bbl_im_err": round(att_bbl_im_err, 5),
        "ens_s3_rel_err": round(att_s3_rel_err, 5),
        "grad_skew_abs_err": round(abs(sp_sk - st_sk), 5),
        "grad_kurt_abs_err": round(abs(sp_ku - st_ku), 5),
        "shock_max_slope_rel_err": round(abs(max_slope_p - max_slope_t) / max(max_slope_t, 1e-8), 5),
        "dissipation_rate_rel_err": round(abs(diss_p - diss_t) / max(diss_t, 1e-8), 5),
    }


@torch.no_grad()
def _compute_bbl_metrics_batch(
    bbl_mod: pc.BandedBicoherenceModule,
    up: torch.Tensor,
    ut: torch.Tensor,
    coh_true_thresh: float = 0.05,
    coh_pred_zero_thresh: float = 1e-3,
) -> dict[str, np.ndarray | dict[str, float]]:
    """Unified floor-free gated BBL error + P0-4 zero-coherence-safe biphase angle error."""
    Tp, _, Pp = bbl_mod.complex_bicoherence(up)
    Tt, prod_et, Pt = bbl_mod.complex_bicoherence(ut)
    w, sample_active = bbl_mod.compute_gate_weights(prod_et)
    e_true = prod_et.detach().clamp_min(0.0).sqrt()

    psd_rel = (
        torch.linalg.vector_norm(Pp - Pt, dim=-1)
        / torch.linalg.vector_norm(Pt, dim=-1).clamp_min(1e-8)
    ).cpu().numpy()
    log_psd = torch.sqrt(
        ((torch.log(Pp + 1e-6) - torch.log(Pt + 1e-6)) ** 2).mean(dim=-1) + 1e-12
    ).cpu().numpy()

    diff = Tp - Tt
    num_all = torch.sqrt((w * (diff.real**2 + diff.imag**2)).sum(dim=-1) + 1e-12)
    den_all = torch.sqrt((w * (Tt.real**2 + Tt.imag**2)).sum(dim=-1) + 1e-12).clamp_min(1e-4)
    num_re = torch.sqrt((w * (diff.real**2)).sum(dim=-1) + 1e-12)
    num_im = torch.sqrt((w * (diff.imag**2)).sum(dim=-1) + 1e-12)

    bbl_rel = (num_all / den_all).cpu().numpy()
    bbl_re = (num_re / den_all).cpu().numpy()
    bbl_im = (num_im / den_all).cpu().numpy()

    # P0-4 fix: NEVER report 0 rad angle error when |Tp| ~ 0 (coherence collapse)!
    mag_p = torch.abs(Tp)
    mag_t = torch.abs(Tt)
    true_active = (mag_t >= coh_true_thresh) & (w > 0.0)
    pred_collapsed = true_active & (mag_p < coh_pred_zero_thresh)
    both_defined = true_active & (mag_p >= coh_pred_zero_thresh)

    # True angular difference via normalized unit phasors (only valid on both_defined)
    dot = (Tp.real * Tt.real + Tp.imag * Tt.imag) / (mag_p * mag_t + 1e-12)
    ang_raw = torch.acos(torch.clamp(dot, -1.0, 1.0))  # [0, pi]

    w_true = w * mag_t * true_active.to(w.dtype)
    w_true_sum = w_true.sum(dim=-1, keepdim=True)
    collapse_rate = (
        (w_true * pred_collapsed.to(w.dtype)).sum(dim=-1) / w_true_sum.squeeze(-1).clamp_min(1e-12)
    ).cpu().numpy()

    # Defined-only weighted biphase error (NaN -> pi/2 fallback only if ALL active triads collapsed)
    w_def = w * mag_t * both_defined.to(w.dtype)
    w_def_sum = w_def.sum(dim=-1, keepdim=True)
    bp_defined = torch.where(
        w_def_sum.squeeze(-1) > 1e-12,
        (w_def * ang_raw).sum(dim=-1) / w_def_sum.squeeze(-1).clamp_min(1e-12),
        torch.full((up.shape[0],), 0.5 * math.pi, device=up.device, dtype=torch.float32),
    ).cpu().numpy()

    # Penalized biphase error: collapsed coherence gets uniform-phase expectation pi/2 (never 0!)
    ang_pen = torch.where(both_defined, ang_raw, torch.full_like(ang_raw, 0.5 * math.pi))
    bp_penalized = torch.where(
        w_true_sum.squeeze(-1) > 1e-12,
        (w_true * ang_pen).sum(dim=-1) / w_true_sum.squeeze(-1).clamp_min(1e-12),
        torch.zeros((up.shape[0],), device=up.device, dtype=torch.float32),
    ).cpu().numpy()

    gate_diag = bbl_mod.gate_weight_diagnostics(w, e_true, sample_active)
    return {
        "psd_rel": psd_rel,
        "log_psd": log_psd,
        "bbl_rel": bbl_rel,
        "bbl_re": bbl_re,
        "bbl_im": bbl_im,
        "bp_defined": bp_defined,
        "bp_penalized": bp_penalized,
        "coherence_collapse_rate": collapse_rate,
        "gate_diag": gate_diag,
    }


@torch.no_grad()
def _run_randomized_null_calibrations(
    bbl_mod: pc.BandedBicoherenceModule,
    up_alive: torch.Tensor,
    ut_alive: torch.Tensor,
    obs_bbl_alive: np.ndarray,
    obs_psd_alive: np.ndarray,
    n_rand: int = 24,
    rng_seed: int = 202701,
) -> dict[str, Any]:
    """P0-4: Two rigorous randomized null calibrations on ALIVE trajectories only:
      (1) Residual iso-spectrum random-phase null: preserves exact per-mode |r_hat(k)|
          of residual r = u_pred - u_true (exact L2 & per-mode residual amplitude match).
      (2) Pure-phase perturbation null: preserves exact per-mode |u_true_hat(k)|
          (zero PSD distortion; NEVER divides by near-zero PSD!) with matched per-sample L2.
    Reports paired excess ratios, paired diffs, null quantiles, and trajectory bootstrap 95% CI."""
    B_a, N = ut_alive.shape
    if B_a < 4:
        return {"n_alive": int(B_a), "valid": False}
    device = ut_alive.device
    gen = torch.Generator(device="cpu").manual_seed(rng_seed)

    # Precompute target bicoherence & floor-free weights once
    Tt, prod_et, Pt = bbl_mod.complex_bicoherence(ut_alive)
    w, _ = bbl_mod.compute_gate_weights(prod_et)
    den_t = torch.sqrt((w * (Tt.real**2 + Tt.imag**2)).sum(dim=-1) + 1e-12).clamp_min(1e-4)
    pt_norm = torch.linalg.vector_norm(Pt, dim=-1).clamp_min(1e-8)

    def eval_bbl_and_psd(u_cand: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        Tc, _, Pc = bbl_mod.complex_bicoherence(u_cand)
        d = Tc - Tt
        bbl_e = (torch.sqrt((w * (d.real**2 + d.imag**2)).sum(dim=-1) + 1e-12) / den_t).cpu().numpy()
        psd_e = (torch.linalg.vector_norm(Pc - Pt, dim=-1) / pt_norm).cpu().numpy()
        return bbl_e, psd_e

    # Null 1: Residual iso-spectrum random-phase null (exact per-mode |r_hat(k)|)
    res = up_alive - ut_alive
    res_hat = torch.fft.rfft(res, dim=-1)  # [B_a, N//2+1]
    res_amp = torch.abs(res_hat)
    n_rfft = res_hat.shape[-1]

    null1_bbl = np.zeros((n_rand, B_a), dtype=np.float64)
    null1_psd = np.zeros((n_rand, B_a), dtype=np.float64)
    for r_i in range(n_rand):
        phi = torch.rand((B_a, n_rfft), generator=gen, dtype=torch.float32).to(device) * (2.0 * math.pi)
        # Keep DC & Nyquist real-valued with random sign
        r_hat_null = res_amp * torch.complex(torch.cos(phi), torch.sin(phi))
        sgn0 = torch.where(torch.rand((B_a,), generator=gen).to(device) > 0.5, 1.0, -1.0)
        sgnN = torch.where(torch.rand((B_a,), generator=gen).to(device) > 0.5, 1.0, -1.0)
        r_hat_null[:, 0] = torch.complex(res_amp[:, 0] * sgn0, torch.zeros_like(sgn0))
        r_hat_null[:, -1] = torch.complex(res_amp[:, -1] * sgnN, torch.zeros_like(sgnN))
        r_null = torch.fft.irfft(r_hat_null, n=N, dim=-1)
        u_null = ut_alive + r_null
        be, pe = eval_bbl_and_psd(u_null)
        null1_bbl[r_i] = be
        null1_psd[r_i] = pe

    null1_bbl_mean_i = null1_bbl.mean(axis=0)
    null1_psd_mean_i = null1_psd.mean(axis=0)
    excess_ratio_i = obs_bbl_alive / np.maximum(null1_bbl_mean_i, 1e-6)
    diff_bbl_i = obs_bbl_alive - null1_bbl_mean_i
    diff_psd_i = obs_psd_alive - null1_psd_mean_i

    ex_ratio_pt, ex_ratio_ci = _bootstrap_paired_mean_ci(excess_ratio_i, rng_seed=rng_seed + 1)
    diff_bbl_pt, diff_bbl_ci = _bootstrap_paired_mean_ci(diff_bbl_i, rng_seed=rng_seed + 2)
    diff_psd_pt, diff_psd_ci = _bootstrap_paired_mean_ci(diff_psd_i, rng_seed=rng_seed + 3)
    # Also compute ratio-of-means with paired trajectory bootstrap CI (more stable than mean of ratios)
    rng_b = np.random.default_rng(rng_seed + 4)
    idx_b = rng_b.integers(0, B_a, size=(2000, B_a))
    rom_boots = obs_bbl_alive[idx_b].mean(axis=1) / np.maximum(null1_bbl_mean_i[idx_b].mean(axis=1), 1e-6)
    rom_pt = float(obs_bbl_alive.mean() / max(float(null1_bbl_mean_i.mean()), 1e-6))
    rom_ci = [round(float(np.quantile(rom_boots, 0.025)), 5), round(float(np.quantile(rom_boots, 0.975)), 5)]

    # Null 2: Pure-phase perturbation null (preserves exact |u_true_hat(k)|, matched L2 via bisection)
    ut_hat = torch.fft.rfft(ut_alive, dim=-1)
    ut_amp = torch.abs(ut_hat)
    ut_phi = torch.angle(ut_hat)
    tgt_l2 = torch.linalg.vector_norm(up_alive - ut_alive, dim=-1)  # [B_a]
    ut_norm = torch.linalg.vector_norm(ut_alive, dim=-1).clamp_min(1e-6)

    null2_bbl = np.zeros((n_rand, B_a), dtype=np.float64)
    matched_l2_rel_gap = []
    for r_i in range(n_rand):
        z_dir = torch.randn((B_a, n_rfft), generator=gen, dtype=torch.float32).to(device)
        z_dir[:, 0] = 0.0
        z_dir[:, -1] = 0.0
        lo = torch.zeros((B_a,), device=device, dtype=torch.float32)
        hi = torch.full((B_a,), math.pi, device=device, dtype=torch.float32)
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            ph_c = ut_phi + mid.unsqueeze(-1) * z_dir
            u_c = torch.fft.irfft(ut_amp * torch.complex(torch.cos(ph_c), torch.sin(ph_c)), n=N, dim=-1)
            cur_l2 = torch.linalg.vector_norm(u_c - ut_alive, dim=-1)
            too_big = cur_l2 > tgt_l2
            hi = torch.where(too_big, mid, hi)
            lo = torch.where(too_big, lo, mid)
        sig = 0.5 * (lo + hi)
        ph_f = ut_phi + sig.unsqueeze(-1) * z_dir
        u_ph = torch.fft.irfft(ut_amp * torch.complex(torch.cos(ph_f), torch.sin(ph_f)), n=N, dim=-1)
        l2_gap = float(((torch.linalg.vector_norm(u_ph - ut_alive, dim=-1) - tgt_l2).abs() / ut_norm).mean().item())
        matched_l2_rel_gap.append(l2_gap)
        be2, _ = eval_bbl_and_psd(u_ph)
        null2_bbl[r_i] = be2

    null2_bbl_mean_i = null2_bbl.mean(axis=0)
    diff_ph_i = obs_bbl_alive - null2_bbl_mean_i
    diff_ph_pt, diff_ph_ci = _bootstrap_paired_mean_ci(diff_ph_i, rng_seed=rng_seed + 5)
    rom2_boots = obs_bbl_alive[idx_b].mean(axis=1) / np.maximum(null2_bbl_mean_i[idx_b].mean(axis=1), 1e-6)
    rom2_pt = float(obs_bbl_alive.mean() / max(float(null2_bbl_mean_i.mean()), 1e-6))
    rom2_ci = [round(float(np.quantile(rom2_boots, 0.025)), 5), round(float(np.quantile(rom2_boots, 0.975)), 5)]

    return {
        "valid": True,
        "n_alive": int(B_a),
        "n_rand": int(n_rand),
        "residual_iso_phase_null": {
            "null_bbl_mean": round(float(null1_bbl_mean_i.mean()), 5),
            "null_bbl_q50": round(float(np.quantile(null1_bbl, 0.50)), 5),
            "null_bbl_q95": round(float(np.quantile(null1_bbl, 0.95)), 5),
            "null_psd_mean": round(float(null1_psd_mean_i.mean()), 5),
            "paired_excess_bbl_ratio_of_means": round(rom_pt, 4),
            "paired_excess_bbl_ratio_of_means_ci95": rom_ci,
            "paired_mean_of_ratios": ex_ratio_pt,
            "paired_mean_of_ratios_ci95": ex_ratio_ci,
            "paired_diff_bbl": diff_bbl_pt,
            "paired_diff_bbl_ci95": diff_bbl_ci,
            "paired_diff_psd": diff_psd_pt,
            "paired_diff_psd_ci95": diff_psd_ci,
        },
        "pure_phase_matched_l2_null": {
            "matched_l2_rel_gap_mean": round(float(np.mean(matched_l2_rel_gap)), 5),
            "null_bbl_mean": round(float(null2_bbl_mean_i.mean()), 5),
            "null_bbl_q50": round(float(np.quantile(null2_bbl, 0.50)), 5),
            "null_bbl_q95": round(float(np.quantile(null2_bbl, 0.95)), 5),
            "paired_bbl_ratio_of_means": round(rom2_pt, 4),
            "paired_bbl_ratio_of_means_ci95": rom2_ci,
            "paired_diff_bbl": diff_ph_pt,
            "paired_diff_bbl_ci95": diff_ph_ci,
        },
    }


@torch.no_grad()
def evaluate_rollout_phenomenon(
    model: pc.FNO1dResidual,
    val_norm: np.ndarray,
    train_abs_max: float,
    cfg: pc.PDEConfig,
    device: torch.device,
    n_null_rand: int = 24,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Comprehensive autoregressive rollout evaluation & Fig. 1 amplitude-phase separation audit.
    Returns (eval_dict, pred_roll_np, alive_full_mask_np) for common-survivor cross-arm stats."""
    model.eval()
    n_val, t_plus_1, N = val_norm.shape
    T = t_plus_1 - 1
    bbl_mod = pc.BandedBicoherenceModule(n_grid=N, eps=1e-5, gate_tau=1e-3).to(device=device)
    val_t = torch.from_numpy(val_norm).to(device=device, dtype=torch.float32)

    # (1) Teacher-forced 1-step accuracy (solvability guard)
    u_in_tf = val_t[:, :-1, :].reshape(-1, N)
    u_tgt_tf = val_t[:, 1:, :].reshape(-1, N)
    u_pred_tf = model(u_in_tf)
    tf_rel_l2 = float(
        (
            torch.linalg.vector_norm(u_pred_tf - u_tgt_tf, dim=-1)
            / torch.linalg.vector_norm(u_tgt_tf, dim=-1).clamp_min(1e-6)
        )
        .mean()
        .item()
    )
    a0 = u_pred_tf - u_pred_tf.mean(dim=-1, keepdim=True)
    b0 = u_tgt_tf - u_tgt_tf.mean(dim=-1, keepdim=True)
    tf_corr = float(
        (
            (a0 * b0).sum(dim=-1)
            / (
                torch.linalg.vector_norm(a0, dim=-1).clamp_min(1e-8)
                * torch.linalg.vector_norm(b0, dim=-1).clamp_min(1e-8)
            )
        )
        .mean()
        .item()
    )

    # (2) Full autoregressive rollout; P0-6: blowup_cap strictly from TRAIN statistics only!
    pred_roll = torch.empty_like(val_t)
    pred_roll[:, 0, :] = val_t[:, 0, :]
    u_cur = val_t[:, 0, :]
    blowup_cap = 10.0 * float(train_abs_max)

    blown_mask = torch.zeros((n_val,), dtype=torch.bool, device=device)
    blowup_step = torch.full((n_val,), T + 1, dtype=torch.long, device=device)

    for t in range(1, T + 1):
        u_next = model(u_cur)
        bad = (~torch.isfinite(u_next).all(dim=-1)) | (u_next.abs().amax(dim=-1) > blowup_cap)
        newly_bad = bad & (~blown_mask)
        blowup_step[newly_bad] = t
        blown_mask = blown_mask | bad
        u_safe = torch.where(
            blown_mask.unsqueeze(-1),
            torch.clamp(torch.nan_to_num(u_next, nan=0.0, posinf=blowup_cap, neginf=-blowup_cap), -blowup_cap, blowup_cap),
            u_next,
        )
        pred_roll[:, t, :] = u_safe
        u_cur = u_safe

    # (3) Step-by-step metrics on [n_val, T] using unified floor-free gate
    corr_mat = np.zeros((n_val, T), dtype=np.float64)
    l2_mat = np.zeros((n_val, T), dtype=np.float64)
    psd_rel_mat = np.zeros((n_val, T), dtype=np.float64)
    log_psd_rms_mat = np.zeros((n_val, T), dtype=np.float64)
    bbl_rel_mat = np.zeros((n_val, T), dtype=np.float64)
    bbl_re_mat = np.zeros((n_val, T), dtype=np.float64)
    bbl_im_mat = np.zeros((n_val, T), dtype=np.float64)
    bp_def_mat = np.zeros((n_val, T), dtype=np.float64)
    bp_pen_mat = np.zeros((n_val, T), dtype=np.float64)
    coh_col_mat = np.zeros((n_val, T), dtype=np.float64)
    alive_mat = np.zeros((n_val, T), dtype=bool)
    gate_diag_samples: list[dict[str, float]] = []

    for t in range(1, T + 1):
        up = pred_roll[:, t, :]
        ut = val_t[:, t, :]
        alive = (blowup_step > t).cpu().numpy()
        alive_mat[:, t - 1] = alive

        upc = up - up.mean(dim=-1, keepdim=True)
        utc = ut - ut.mean(dim=-1, keepdim=True)
        c_vec = (
            (upc * utc).sum(dim=-1)
            / (
                torch.linalg.vector_norm(upc, dim=-1).clamp_min(1e-8)
                * torch.linalg.vector_norm(utc, dim=-1).clamp_min(1e-8)
            )
        ).cpu().numpy()
        corr_mat[:, t - 1] = np.where(alive, c_vec, 0.0)

        l2_vec = (
            torch.linalg.vector_norm(up - ut, dim=-1)
            / torch.linalg.vector_norm(ut, dim=-1).clamp_min(1e-6)
        ).cpu().numpy()
        l2_mat[:, t - 1] = np.where(alive, l2_vec, 10.0)

        bm = _compute_bbl_metrics_batch(bbl_mod, up, ut)
        psd_rel_mat[:, t - 1] = np.where(alive, bm["psd_rel"], 5.0)
        log_psd_rms_mat[:, t - 1] = np.where(alive, bm["log_psd"], 5.0)
        bbl_rel_mat[:, t - 1] = np.where(alive, bm["bbl_rel"], 2.0)
        bbl_re_mat[:, t - 1] = np.where(alive, bm["bbl_re"], 2.0)
        bbl_im_mat[:, t - 1] = np.where(alive, bm["bbl_im"], 2.0)
        bp_def_mat[:, t - 1] = np.where(alive, bm["bp_defined"], 0.5 * math.pi)
        bp_pen_mat[:, t - 1] = np.where(alive, bm["bp_penalized"], 0.5 * math.pi)
        coh_col_mat[:, t - 1] = np.where(alive, bm["coherence_collapse_rate"], 1.0)
        if t in (5, 10, 20):
            gate_diag_samples.append(bm["gate_diag"])  # type: ignore[arg-type]

    # (4) Coherent horizons (contiguous steps from t=1 before first drop below threshold)
    def contiguous_horizon(cond_mat: np.ndarray) -> np.ndarray:
        out = np.zeros(cond_mat.shape[0], dtype=np.float64)
        for i in range(cond_mat.shape[0]):
            bad = np.where(~cond_mat[i])[0]
            out[i] = float(bad[0]) if bad.size > 0 else float(cond_mat.shape[1])
        return out

    h_corr08 = contiguous_horizon(corr_mat >= 0.80)
    h_corr05 = contiguous_horizon(corr_mat >= 0.50)
    h_l2_02 = contiguous_horizon(l2_mat <= 0.20)
    mean_h08 = float(np.mean(h_corr08))
    norm_h08 = mean_h08 / float(T)
    blowup_rate = float(blown_mask.float().mean().item())
    alive_full = (~blown_mask).cpu().numpy()

    # Curves (averaged across alive trajectories at each step, plus overall)
    curve_corr = corr_mat.mean(axis=0)
    curve_l2 = l2_mat.mean(axis=0)
    curve_psd = psd_rel_mat.mean(axis=0)
    curve_log_psd = log_psd_rms_mat.mean(axis=0)
    curve_bbl = bbl_rel_mat.mean(axis=0)
    curve_bbl_re = bbl_re_mat.mean(axis=0)
    curve_bbl_im = bbl_im_mat.mean(axis=0)
    curve_bp_def = bp_def_mat.mean(axis=0)
    curve_bp_pen = bp_pen_mat.mean(axis=0)
    curve_coh_col = coh_col_mat.mean(axis=0)

    def first_cross(curve: np.ndarray, thresh: float) -> int:
        idx = np.where(curve >= thresh)[0]
        return int(idx[0] + 1) if idx.size > 0 else int(T + 1)

    t_cross_bbl_025 = first_cross(curve_bbl, 0.25)
    t_cross_psd_025 = first_cross(curve_psd, 0.25)
    t_cross_collapse = first_cross(1.0 - curve_corr, 0.20)

    # (5) P0-4 & P0-5: Preregistered FIXED physical checkpoints (t=5, 10 primary; t=20 companion)
    # Zero post-hoc arm-dependent window selection!
    fixed_steps = [s for s in (5, 10, 20) if s <= T]
    fixed_step_diag: dict[str, Any] = {}
    for fs in fixed_steps:
        idx = fs - 1
        alive_fs = alive_mat[:, idx]
        n_alive_fs = int(np.sum(alive_fs))

        # Alive-only summary at step fs (no blowup contamination)
        if n_alive_fs > 0:
            obs_psd_fs = psd_rel_mat[alive_fs, idx]
            obs_bbl_fs = bbl_rel_mat[alive_fs, idx]
            obs_bbl_im_fs = bbl_im_mat[alive_fs, idx]
            obs_bbl_re_fs = bbl_re_mat[alive_fs, idx]
            obs_l2_fs = l2_mat[alive_fs, idx]
            obs_corr_fs = corr_mat[alive_fs, idx]
            obs_bp_def_fs = bp_def_mat[alive_fs, idx]
            obs_bp_pen_fs = bp_pen_mat[alive_fs, idx]
            obs_col_fs = coh_col_mat[alive_fs, idx]
            null_cal = _run_randomized_null_calibrations(
                bbl_mod=bbl_mod,
                up_alive=pred_roll[alive_fs, fs, :],
                ut_alive=val_t[alive_fs, fs, :],
                obs_bbl_alive=obs_bbl_fs,
                obs_psd_alive=obs_psd_fs,
                n_rand=n_null_rand,
                rng_seed=202700 + fs * 13,
            )
        else:
            obs_psd_fs = obs_bbl_fs = obs_bbl_im_fs = obs_bbl_re_fs = np.array([2.0])
            obs_l2_fs = np.array([10.0])
            obs_corr_fs = np.array([0.0])
            obs_bp_def_fs = obs_bp_pen_fs = np.array([0.5 * math.pi])
            obs_col_fs = np.array([1.0])
            null_cal = {"valid": False, "n_alive": 0}

        # P0-5: At-risk set ONLY (alive at step fs AND still coherent up to fs: h_corr08 >= fs)
        # Predict STRICTLY FUTURE remaining horizon R_i(fs) = h_corr08 - fs >= 0
        at_risk = alive_fs & (h_corr08 >= float(fs))
        n_at_risk = int(np.sum(at_risk))
        n_already_collapsed = int(n_val - n_at_risk)
        if n_at_risk > 0:
            rem_horizon = h_corr08[at_risk] - float(fs)
            right_censored_rate = float(np.mean(h_corr08[at_risk] >= float(T)))
            bbl_risk = bbl_rel_mat[at_risk, idx]
            psd_risk = psd_rel_mat[at_risk, idx]
            l2_risk = l2_mat[at_risk, idx]
            pcorr_bbl = _partial_corr_bootstrap_ci(
                bbl_risk, rem_horizon, np.column_stack([psd_risk, l2_risk]), n_boot=1000, rng_seed=2027 + fs
            )
            pcorr_psd = _partial_corr_bootstrap_ci(
                psd_risk, rem_horizon, np.column_stack([bbl_risk, l2_risk]), n_boot=1000, rng_seed=3027 + fs
            )
        else:
            right_censored_rate = 0.0
            pcorr_bbl = {"n_samples": 0, "partial_pearson": 0.0, "partial_pearson_ci95": [0.0, 0.0], "partial_spearman": 0.0, "partial_spearman_ci95": [0.0, 0.0], "x_residual_var_frac": 0.0}
            pcorr_psd = {"n_samples": 0, "partial_pearson": 0.0, "partial_pearson_ci95": [0.0, 0.0], "partial_spearman": 0.0, "partial_spearman_ci95": [0.0, 0.0], "x_residual_var_frac": 0.0}

        fixed_step_diag[f"t{fs}"] = {
            "step": int(fs),
            "n_alive": n_alive_fs,
            "alive_rate": round(n_alive_fs / float(n_val), 5),
            "corr_alive_mean": round(float(np.mean(obs_corr_fs)), 5),
            "rel_l2_alive_mean": round(float(np.mean(obs_l2_fs)), 5),
            "psd_rel_err_alive_mean": round(float(np.mean(obs_psd_fs)), 5),
            "bbl_rel_err_alive_mean": round(float(np.mean(obs_bbl_fs)), 5),
            "bbl_re_err_alive_mean": round(float(np.mean(obs_bbl_re_fs)), 5),
            "bbl_im_err_alive_mean": round(float(np.mean(obs_bbl_im_fs)), 5),
            "biphase_rad_defined_only": round(float(np.mean(obs_bp_def_fs)), 5),
            "biphase_rad_penalized": round(float(np.mean(obs_bp_pen_fs)), 5),
            "coherence_collapse_rate": round(float(np.mean(obs_col_fs)), 5),
            "null_calibrations": null_cal,
            "at_risk_predictability": {
                "n_at_risk": n_at_risk,
                "n_already_collapsed": n_already_collapsed,
                "right_censored_rate": round(right_censored_rate, 5),
                "bbl_predicting_remaining_horizon_given_psd_l2": pcorr_bbl,
                "psd_predicting_remaining_horizon_given_bbl_l2": pcorr_psd,
            },
        }

    # (6) Long-horizon attractor ensemble statistics (second half t in [T//2, T]) + survival rate
    half = max(1, T // 2)
    if np.any(alive_full):
        pred_late = pred_roll[alive_full, half:, :].cpu().numpy().reshape(-1, N)
        true_late = val_t[alive_full, half:, :].cpu().numpy().reshape(-1, N)
        att_stats = _compute_attractor_stats_np(pred_late, true_late, cfg=cfg)
    else:
        att_stats = {
            "ens_psd_rel_err": 9.99,
            "ens_bbl_rel_err": 9.99,
            "ens_bbl_re_err": 9.99,
            "ens_bbl_im_err": 9.99,
            "ens_s3_rel_err": 9.99,
            "grad_skew_abs_err": 9.99,
            "grad_kurt_abs_err": 9.99,
            "shock_max_slope_rel_err": 9.99,
            "dissipation_rate_rel_err": 9.99,
        }
    att_stats["survivor_count"] = int(np.sum(alive_full))
    att_stats["survivor_rate"] = round(float(np.mean(alive_full)), 5)

    # Gate weight diagnostics summary across t=5,10,20
    gate_diag_mean = {
        k: round(float(np.mean([d[k] for d in gate_diag_samples])), 5)
        for k in gate_diag_samples[0].keys()
    } if gate_diag_samples else {}

    # Compact 20-point curves for Fig. 1
    pts = np.unique(np.round(np.linspace(0, T - 1, min(20, T))).astype(int)).tolist()
    curves_compact = {
        "steps": [int(i + 1) for i in pts],
        "corr": [round(float(curve_corr[i]), 5) for i in pts],
        "rel_l2": [round(float(curve_l2[i]), 5) for i in pts],
        "psd_rel_err": [round(float(curve_psd[i]), 5) for i in pts],
        "log_psd_rms": [round(float(curve_log_psd[i]), 5) for i in pts],
        "bbl_rel_err": [round(float(curve_bbl[i]), 5) for i in pts],
        "bbl_re_err": [round(float(curve_bbl_re[i]), 5) for i in pts],
        "bbl_im_err": [round(float(curve_bbl_im[i]), 5) for i in pts],
        "biphase_rad_defined": [round(float(curve_bp_def[i]), 5) for i in pts],
        "biphase_rad_penalized": [round(float(curve_bp_pen[i]), 5) for i in pts],
        "coherence_collapse_rate": [round(float(curve_coh_col[i]), 5) for i in pts],
    }

    eval_out = {
        "n_val_trajectories": int(n_val),
        "t_eval_steps": int(T),
        "blowup_cap_from_train": round(blowup_cap, 5),
        "tf_1step_corr": round(tf_corr, 6),
        "tf_1step_rel_l2": round(tf_rel_l2, 6),
        "mean_horizon_corr08_steps": round(mean_h08, 4),
        "std_horizon_corr08_steps": round(float(np.std(h_corr08)), 4),
        "median_horizon_corr08_steps": round(float(np.median(h_corr08)), 4),
        "norm_horizon_corr08": round(norm_h08, 5),
        "saturated_horizon_guard": bool(norm_h08 >= 0.85),
        "mean_horizon_corr05_steps": round(float(np.mean(h_corr05)), 4),
        "mean_horizon_l2_02_steps": round(float(np.mean(h_l2_02)), 4),
        "rollout_rel_l2_mid": round(float(curve_l2[half - 1]), 5),
        "rollout_rel_l2_mean": round(float(np.mean(l2_mat)), 5),
        "rollout_rel_l2_median": round(float(np.median(l2_mat)), 5),
        "blowup_rate": round(blowup_rate, 5),
        "gate_weight_diagnostics": gate_diag_mean,
        "early_decoherence": {
            "t_cross_bbl_025": int(t_cross_bbl_025),
            "t_cross_psd_025": int(t_cross_psd_025),
            "t_cross_collapse_corr08": int(t_cross_collapse),
            "bbl_lead_over_psd_steps": int(t_cross_psd_025 - t_cross_bbl_025),
            "bbl_lead_over_collapse_steps": int(t_cross_collapse - t_cross_bbl_025),
            "fixed_step_diagnostics": fixed_step_diag,
        },
        "attractor_late_stats": att_stats,
        "curves": curves_compact,
    }
    return eval_out, pred_roll.cpu().numpy(), alive_full


def run_gradient_safety_audit(
    cfg: pc.PDEConfig,
    real_snap: np.ndarray,
    width: int,
    modes: int,
    n_layers: int,
    aux_weight: float,
    device: torch.device,
) -> dict[str, Any]:
    """P0-7: Standalone gradient finiteness & auxiliary grad-norm quantile audit
    (completely decoupled from throughput timing). Tests real PDE fields, zero fields,
    u=2cos(2x) single-triad edge case, and linear Gaussian fields."""
    N = cfg.n_grid
    x = np.linspace(0.0, 2.0 * math.pi, N, endpoint=False, dtype=np.float32)
    u_real_t = torch.from_numpy(real_snap[:16].astype(np.float32)).to(device)
    u_zero_t = torch.zeros((4, N), dtype=torch.float32, device=device)
    u_cos2_t = torch.from_numpy((2.0 * np.cos(2.0 * x))[None, :].repeat(4, axis=0)).to(device)
    rng_g = torch.Generator(device="cpu").manual_seed(2027)
    u_gauss_t = torch.randn((16, N), generator=rng_g, dtype=torch.float32).to(device)

    test_cases = [
        ("real_pde", u_real_t[:-1], u_real_t[1:]),
        ("all_zero", u_zero_t, u_zero_t),
        ("cos2_single_triad", u_cos2_t, u_cos2_t),
        ("linear_gaussian", u_gauss_t[:-1], u_gauss_t[1:]),
    ]

    arm_reports: dict[str, Any] = {}
    total_nonfinite = 0
    for arm in BENCH_ARMS:
        model = pc.FNO1dResidual(width=width, modes=modes, n_layers=n_layers).to(device=device, dtype=torch.float32)
        crit = pc.PDELossSuite(cfg.n_grid, cfg.domain_length, arm_name=arm, aux_weight=aux_weight).to(device)
        case_ok: dict[str, bool] = {}
        aux_norms: list[float] = []
        nonfinite_cnt = 0
        for cname, ui, ut in test_cases:
            model.zero_grad(set_to_none=True)
            pred = model(ui)
            total_l, l2_l, aux_l = crit(pred, ut)
            if not bool(torch.isfinite(total_l).item()):
                nonfinite_cnt += 1
                case_ok[cname] = False
                continue
            total_l.backward()
            ok, gn = _check_params_grad_finite_and_norm(model)
            if not ok:
                nonfinite_cnt += 1
            case_ok[cname] = ok
            # Measure pure aux gradient norm on real_pde & linear_gaussian
            if arm != "pf_l2" and cname in ("real_pde", "linear_gaussian"):
                model.zero_grad(set_to_none=True)
                _, _, aux_only = crit(model(ui), ut)
                if aux_only.requires_grad:
                    aux_only.backward()
                    ok_a, gn_a = _check_params_grad_finite_and_norm(model)
                    if not ok_a:
                        nonfinite_cnt += 1
                    else:
                        aux_norms.append(gn_a)
        total_nonfinite += nonfinite_cnt
        # Gate diagnostics on real_pde & cos2
        with torch.no_grad():
            _, prod_real, _ = crit.bbl.complex_bicoherence(u_real_t[1:])
            w_r, act_r = crit.bbl.compute_gate_weights(prod_real)
            gdiag_real = crit.bbl.gate_weight_diagnostics(w_r, prod_real.clamp_min(0.0).sqrt(), act_r)
        an = np.asarray(aux_norms, dtype=np.float64) if aux_norms else np.zeros(1)
        arm_reports[arm] = {
            "all_cases_finite": bool(nonfinite_cnt == 0),
            "nonfinite_grad_count": int(nonfinite_cnt),
            "cases": case_ok,
            "aux_grad_norm_p50": round(float(np.quantile(an, 0.50)), 4),
            "aux_grad_norm_p95": round(float(np.quantile(an, 0.95)), 4),
            "aux_grad_norm_max": round(float(np.max(an)), 4),
            "real_pde_gate_diag": gdiag_real if arm in ("pf_complex_bbl", "pf_real_bbl") else None,
        }
    return {
        "total_nonfinite_grad_count": int(total_nonfinite),
        "all_arms_grad_safe": bool(total_nonfinite == 0),
        "arms": arm_reports,
    }


def benchmark_all_arms_sync_throughput(
    cfg: pc.PDEConfig,
    width: int,
    modes: int,
    n_layers: int,
    batch_size: int,
    aux_weight: float,
    device: torch.device,
    pf_depth: int = 2,
    n_warmup: int = 20,
    n_timed: int = 100,
) -> dict[str, Any]:
    """P0-7: Pure synchronized throughput benchmark COMPLETELY DECOUPLED from safety checks.
    Zero .item() / isfinite Python syncs inside the timed loop; mirrors real Pushforward
    (pf_depth detached rollout steps + 1 grad step + loss + backward + clip_grad_norm_ + AdamW.step)."""
    rng_g = torch.Generator(device="cpu").manual_seed(2027)
    u_in = torch.randn((batch_size, cfg.n_grid), generator=rng_g, dtype=torch.float32).to(device)
    u_tgt = torch.randn((batch_size, cfg.n_grid), generator=rng_g, dtype=torch.float32).to(device)

    results: dict[str, Any] = {}
    base_train_ms = None
    base_infer_ms = None
    base_params = None

    for arm in BENCH_ARMS:
        model = pc.FNO1dResidual(width=width, modes=modes, n_layers=n_layers).to(device=device, dtype=torch.float32)
        n_params = sum(p.numel() for p in model.parameters())
        crit = pc.PDELossSuite(cfg.n_grid, cfg.domain_length, arm_name=arm, aux_weight=aux_weight).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

        def one_real_pf_step() -> None:
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                u_pf = u_in
                for _ in range(pf_depth):
                    u_pf = model(u_pf)
            loss, _, _ = crit(model(u_pf.detach()), u_tgt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()

        model.train()
        for _ in range(n_warmup):
            one_real_pf_step()

        _sync_cuda(device)
        t0 = time.perf_counter()
        for _ in range(n_timed):
            one_real_pf_step()
        _sync_cuda(device)
        train_ms = (time.perf_counter() - t0) * 1000.0 / float(n_timed)

        model.eval()
        with torch.no_grad():
            for _ in range(n_warmup):
                _ = model(u_in)
            _sync_cuda(device)
            ti0 = time.perf_counter()
            for _ in range(n_timed):
                _ = model(u_in)
            _sync_cuda(device)
            infer_ms = (time.perf_counter() - ti0) * 1000.0 / float(n_timed)

        if arm == "pf_l2":
            base_train_ms = train_ms
            base_infer_ms = infer_ms
            base_params = n_params

        results[arm] = {
            "param_count": int(n_params),
            "extra_params_vs_l2": int(n_params - (base_params or n_params)),
            "train_ms_per_step": round(train_ms, 4),
            "train_overhead_pct_vs_l2": round(
                100.0 * (train_ms - (base_train_ms or train_ms)) / max(base_train_ms or 1e-6, 1e-6),
                2,
            ),
            "infer_ms_per_step": round(infer_ms, 4),
            "infer_overhead_pct_vs_l2": round(
                100.0 * (infer_ms - (base_infer_ms or infer_ms)) / max(base_infer_ms or 1e-6, 1e-6),
                2,
            ),
        }

    return {
        "pf_depth_in_bench": int(pf_depth),
        "n_warmup": int(n_warmup),
        "n_timed": int(n_timed),
        "batch_size": int(batch_size),
        "n_grid": int(cfg.n_grid),
        "modes": int(modes),
        "arms": results,
    }


def evaluate_phenomenon_gate(
    arm_summary: dict[str, Any],
    seed_records: list[dict[str, Any]],
    safety_audit: dict[str, Any],
    arms: list[str],
) -> dict[str, Any]:
    """P0-6: Preregistered NV103-02 Stage-0a hard gate (ALL 3 sub-gates must pass)."""
    has_oracle = "oracle_unrolled_bptt" in arm_summary
    bl_arms = [a for a in arms if a != "oracle_unrolled_bptt"]
    if not has_oracle or len(bl_arms) < 2:
        return {"all_passed": False, "reason": "requires oracle_unrolled_bptt and >=2 baseline arms"}

    oracle_nh = arm_summary["oracle_unrolled_bptt"]["norm_horizon_corr08_mean"]
    best_bl_arm = max(bl_arms, key=lambda a: arm_summary[a]["norm_horizon_corr08_mean"])
    best_bl_nh = arm_summary[best_bl_arm]["norm_horizon_corr08_mean"]
    abs_headroom = oracle_nh - best_bl_nh
    bl_healthy = all(
        arm_summary[a]["tf_1step_corr_mean"] >= 0.98 and arm_summary[a]["blowup_rate_mean"] <= 0.05
        for a in bl_arms
    )
    base_gate_ok = bool(oracle_nh >= 0.60 and abs_headroom >= 0.15 and bl_healthy)

    # Check preregistered early fixed checkpoints t=5, 10 across baseline arms (focus pf_bsp & pf_l2)
    step_checks: dict[str, Any] = {}
    any_checkpoint_passes = False
    for target_arm in bl_arms:
        for step_key in ("t5", "t10"):
            psd_vals = []
            bbl_vals = []
            ex_ratios = []
            ex_ci_lows = []
            pcorr_p_vals = []
            pcorr_s_vals = []
            for sr in seed_records:
                fsd = sr["eval"][target_arm]["early_decoherence"]["fixed_step_diagnostics"].get(step_key)
                if not fsd:
                    continue
                psd_vals.append(fsd["psd_rel_err_alive_mean"])
                bbl_vals.append(fsd["bbl_rel_err_alive_mean"])
                nc = fsd["null_calibrations"]
                if nc.get("valid"):
                    r_null = nc["residual_iso_phase_null"]
                    ex_ratios.append(r_null["paired_excess_bbl_ratio_of_means"])
                    ex_ci_lows.append(r_null["paired_excess_bbl_ratio_of_means_ci95"][0])
                ar = fsd["at_risk_predictability"]["bbl_predicting_remaining_horizon_given_psd_l2"]
                pcorr_p_vals.append(ar["partial_pearson"])
                pcorr_s_vals.append(ar["partial_spearman"])
            if not psd_vals:
                continue
            m_psd = float(np.mean(psd_vals))
            m_bbl = float(np.mean(bbl_vals))
            m_ex = float(np.mean(ex_ratios)) if ex_ratios else 0.0
            min_ci_lo = float(np.min(ex_ci_lows)) if ex_ci_lows else 0.0
            mean_ci_lo = float(np.mean(ex_ci_lows)) if ex_ci_lows else 0.0
            m_pc_p = float(np.mean(pcorr_p_vals))
            m_pc_s = float(np.mean(pcorr_s_vals))
            neg_p_seeds = sum(1 for v in pcorr_p_vals if v < 0.0)
            neg_s_seeds = sum(1 for v in pcorr_s_vals if v < 0.0)
            req_seeds = max(1, math.ceil(2.0 * len(pcorr_p_vals) / 3.0))

            sep_ok = bool(m_psd <= 0.15 and m_bbl >= 0.25)
            excess_ok = bool(m_ex >= 1.50 and mean_ci_lo > 1.0)
            pred_ok = bool(
                (m_pc_p <= -0.30 and neg_p_seeds >= req_seeds)
                or (m_pc_s <= -0.30 and neg_s_seeds >= req_seeds)
            )
            passed_this = bool(sep_ok and excess_ok and pred_ok)
            if passed_this:
                any_checkpoint_passes = True
            step_checks[f"{target_arm}_{step_key}"] = {
                "psd_rel_err_mean": round(m_psd, 5),
                "bbl_rel_err_mean": round(m_bbl, 5),
                "excess_ratio_mean": round(m_ex, 4),
                "excess_ci_low_mean": round(mean_ci_lo, 4),
                "excess_ci_low_min": round(min_ci_lo, 4),
                "partial_pearson_mean": round(m_pc_p, 4),
                "partial_spearman_mean": round(m_pc_s, 4),
                "neg_seeds_pearson": f"{neg_p_seeds}/{len(pcorr_p_vals)}",
                "neg_seeds_spearman": f"{neg_s_seeds}/{len(pcorr_s_vals)}",
                "sep_ok": sep_ok,
                "excess_ok": excess_ok,
                "pred_ok": pred_ok,
                "passed": passed_this,
            }

    # Numeric safety gate: zero non-finite grads & zero blocked updates across ALL training + audit
    train_nonfinite = sum(
        sr["train_meta"][a]["nonfinite_grad_steps"] + sr["train_meta"][a]["nonfinite_loss_steps"]
        for sr in seed_records
        for a in arms
    )
    train_blocked = sum(sr["train_meta"][a]["blocked_updates"] for sr in seed_records for a in arms)
    safety_gate_ok = bool(
        train_nonfinite == 0
        and train_blocked == 0
        and safety_audit.get("all_arms_grad_safe", False)
    )

    all_passed = bool(base_gate_ok and any_checkpoint_passes and safety_gate_ok)
    return {
        "all_passed": all_passed,
        "verdict": "PASS_STAGE0A_GO_STAGE0B" if all_passed else "FAIL_STAGE0A_PHENOMENON_GATE",
        "base_headroom_gate": {
            "passed": base_gate_ok,
            "oracle_norm_horizon": round(oracle_nh, 5),
            "best_baseline_arm": best_bl_arm,
            "best_baseline_norm_horizon": round(best_bl_nh, 5),
            "abs_headroom": round(abs_headroom, 5),
            "baselines_healthy": bl_healthy,
        },
        "early_decoherence_gate": {
            "passed": any_checkpoint_passes,
            "checkpoint_details": step_checks,
        },
        "numeric_safety_gate": {
            "passed": safety_gate_ok,
            "train_nonfinite_steps": int(train_nonfinite),
            "train_blocked_updates": int(train_blocked),
            "audit_all_arms_grad_safe": bool(safety_audit.get("all_arms_grad_safe", False)),
        },
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="NV103-02 (Complex-BBL) P0-Hardened Stage-0a Phenomenon Probe")
    p.add_argument("--out", "--out_json", dest="out_json", type=str, default="experiments/nv103_02_bbl_pde/results/stage0a_probe.json")
    p.add_argument("--arms", type=str, default=",".join(DEFAULT_STAGE0A_ARMS))
    p.add_argument("--pdes", type=str, default="ks_1d")
    p.add_argument("--probe-seeds", type=str, default="0,1,2")
    p.add_argument("--holdout-seeds", type=str, default="100,101,102,103,104")
    p.add_argument("--n-train", type=int, default=160)
    p.add_argument("--n-val", type=int, default=64)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--aux-weight", type=float, default=0.10)
    p.add_argument("--bsp-eps", type=float, default=1e-5)
    p.add_argument("--skip-bsp-cal", action="store_true", help="Skip inner-train BSP Eq.7 calibration grid")
    p.add_argument("--cal-epochs", type=int, default=15)
    p.add_argument("--n-null-rand", type=int, default=24)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--modes", type=int, default=43)
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    pde_names = [x.strip() for x in args.pdes.split(",") if x.strip()]
    probe_seeds = [int(x.strip()) for x in args.probe_seeds.split(",") if x.strip()]
    holdout_seeds = [int(x.strip()) for x in args.holdout_seeds.split(",") if x.strip()]

    fp32_receipt = th.enforce_strict_fp32(seed=probe_seeds[0], deterministic=True)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    pde_registry = {
        "ks_1d": pc.KS_DEFAULT_CFG,
        "burgers_1d": pc.BURGERS_DEFAULT_CFG,
    }
    for pname in pde_names:
        if pname not in pde_registry:
            raise ValueError(f"Unknown PDE {pname}; choose from {list(pde_registry)}")

    t_global = time.perf_counter()

    # 1. Exact mathematical theorem verification (incl. P0-1 cos(2x) & P0-2 N_sim=256 Burgers)
    ks_chk, _ = pc.generate_pde_trajectories_np(pc.KS_DEFAULT_CFG, n_traj=16, seed=9001, n_steps=60)
    bg_chk, _ = pc.generate_pde_trajectories_np(pc.BURGERS_DEFAULT_CFG, n_traj=16, seed=9002, n_steps=30)
    theorem_receipt = pc.verify_analytic_bicoherence_theorems_np(bg_chk, ks_chk)
    if (
        not theorem_receipt["shift_invariance_ok"]
        or not theorem_receipt["real_only_blind_to_pure_shock_verified"]
        or not theorem_receipt["p01_floor_free_gate_verified"]
    ):
        raise AssertionError(f"Analytic bicoherence theorem check failed: {theorem_receipt}")

    # 2. P0-7: Standalone gradient safety audit DECOUPLED from pure throughput timing
    ks_chk_norm = ks_chk[:, 20, :] / (float(np.std(ks_chk)) + 1e-12)
    safety_audit = run_gradient_safety_audit(
        cfg=pc.KS_DEFAULT_CFG,
        real_snap=ks_chk_norm,
        width=args.width,
        modes=args.modes,
        n_layers=args.n_layers,
        aux_weight=args.aux_weight,
        device=device,
    )
    timing_bench = benchmark_all_arms_sync_throughput(
        cfg=pc.KS_DEFAULT_CFG,
        width=args.width,
        modes=args.modes,
        n_layers=args.n_layers,
        batch_size=args.batch_size,
        aux_weight=args.aux_weight,
        device=device,
        pf_depth=2,
    )

    # 3. Main Stage-0a Phenomenon-First Probe per PDE
    pde_results: dict[str, Any] = {}
    all_parity_receipts: dict[str, Any] = {}
    all_t0_receipts: dict[str, Any] = {}

    proto_model = pc.FNO1dResidual(width=args.width, modes=args.modes, n_layers=args.n_layers)
    shared_param_count = sum(p.numel() for p in proto_model.parameters())
    del proto_model

    for pde_idx, pname in enumerate(pde_names):
        cfg = pde_registry[pname]

        arm_configs: dict[str, dict[str, Any]] = {}
        for arm in arms:
            arm_configs[arm] = {
                "obs_dim": cfg.n_grid,
                "action_dim": cfg.n_grid,
                "max_steps": cfg.n_steps_eval,
                "action_limit": 1.0,
                "control_hz": round(1.0 / cfg.dt_out, 6),
                "param_count": shared_param_count,
                "width": args.width,
                "modes": args.modes,
                "n_layers": args.n_layers,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
            }
        parity_receipt = th.assert_arm_parity(
            arm_configs,
            required_equal_keys=(
                "action_dim",
                "obs_dim",
                "max_steps",
                "action_limit",
                "control_hz",
                "param_count",
                "width",
                "modes",
                "n_layers",
                "epochs",
                "batch_size",
                "lr",
            ),
        )
        all_parity_receipts[pname] = parity_receipt

        holdout_state_ids = make_holdout_fingerprints(cfg, pde_idx, holdout_seeds, n_val=args.n_val)
        probe_state_ids: list[str] = []
        seed_records: list[dict[str, Any]] = []
        bsp_cal_summary: dict[str, Any] = {}
        chosen_bsp_eps = args.bsp_eps
        chosen_bsp_weight = args.aux_weight

        for s_pos, seed in enumerate(probe_seeds):
            th.enforce_strict_fp32(seed=seed, deterministic=True)
            ds = build_pde_dataset(cfg, pde_idx=pde_idx, seed=seed, n_train=args.n_train, n_val=args.n_val)
            probe_state_ids.append(ds["val_split_fingerprint"])

            obs_t0_by_arm = {arm: ds["val_norm"][:, 0, :].copy() for arm in arms}
            t0_rec = th.assert_zero_t0_leakage(obs_t0_by_arm, atol=1e-6, window_name=f"{pname}_seed{seed}_t0")
            all_t0_receipts[f"{pname}_seed{seed}"] = t0_rec

            th.enforce_strict_fp32(seed=seed * 1009 + pde_idx * 37, deterministic=True)
            init_model = pc.FNO1dResidual(width=args.width, modes=args.modes, n_layers=args.n_layers)
            init_state = copy.deepcopy(init_model.state_dict())
            del init_model

            # P0-3: Inner-train BSP Eq.7 calibration on first probe seed (zero val touch!)
            if s_pos == 0 and ("pf_bsp" in arms) and (not args.skip_bsp_cal):
                chosen_bsp_eps, chosen_bsp_weight, cal_recs = calibrate_bsp_on_inner_train(
                    cfg=cfg,
                    train_norm=ds["train_norm"],
                    train_abs_max=ds["train_abs_max"],
                    init_state_dict=init_state,
                    seed=seed,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    width=args.width,
                    modes=args.modes,
                    n_layers=args.n_layers,
                    device=device,
                    cal_epochs=args.cal_epochs,
                )
                bsp_cal_summary = {
                    "chosen_bsp_eps": chosen_bsp_eps,
                    "chosen_bsp_weight": chosen_bsp_weight,
                    "inner_cal_grid": cal_recs,
                }
                print(
                    f"[{pname} inner-train BSP Eq.7 cal] chosen eps={chosen_bsp_eps}, weight={chosen_bsp_weight}",
                    flush=True,
                )

            schedule = prebuild_training_schedule(
                n_traj=args.n_train,
                n_steps_train=cfg.n_steps_train,
                epochs=args.epochs,
                batch_size=args.batch_size,
                max_unroll=4,
                seed=seed * 1009 + pde_idx * 37,
            )

            arm_evals: dict[str, Any] = {}
            arm_train_meta: dict[str, Any] = {}
            arm_pred_rolls: dict[str, np.ndarray] = {}
            arm_alive_masks: dict[str, np.ndarray] = {}
            for arm in arms:
                eff_w = chosen_bsp_weight if arm == "pf_bsp" else args.aux_weight
                model, tr_meta = train_single_arm(
                    arm_name=arm,
                    cfg=cfg,
                    train_norm=ds["train_norm"],
                    init_state_dict=init_state,
                    schedule=schedule,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                    aux_weight=eff_w,
                    bsp_eps=chosen_bsp_eps,
                    width=args.width,
                    modes=args.modes,
                    n_layers=args.n_layers,
                    device=device,
                )
                ev, pred_np, alive_np = evaluate_rollout_phenomenon(
                    model,
                    ds["val_norm"],
                    train_abs_max=ds["train_abs_max"],
                    cfg=cfg,
                    device=device,
                    n_null_rand=args.n_null_rand,
                )
                arm_evals[arm] = ev
                arm_train_meta[arm] = tr_meta
                arm_pred_rolls[arm] = pred_np
                arm_alive_masks[arm] = alive_np

                t10 = ev["early_decoherence"]["fixed_step_diagnostics"].get("t10", {})
                nc10 = t10.get("null_calibrations", {}).get("residual_iso_phase_null", {})
                ar10 = t10.get("at_risk_predictability", {}).get("bbl_predicting_remaining_horizon_given_psd_l2", {})
                print(
                    f"[{pname} seed={seed} arm={arm}] "
                    f"1st_corr={ev['tf_1step_corr']:.5f} | "
                    f"h08={ev['mean_horizon_corr08_steps']:.2f}/{cfg.n_steps_eval} ({ev['norm_horizon_corr08']*100:.1f}%) | "
                    f"t10 PSD={t10.get('psd_rel_err_alive_mean', 0):.3f} BBL={t10.get('bbl_rel_err_alive_mean', 0):.3f} "
                    f"ex={nc10.get('paired_excess_bbl_ratio_of_means', 0):.2f}x | "
                    f"pcorr10(P/S)={ar10.get('partial_pearson', 0):+.3f}/{ar10.get('partial_spearman', 0):+.3f} "
                    f"(n_risk={t10.get('at_risk_predictability', {}).get('n_at_risk', 0)}) | "
                    f"blow={ev['blowup_rate']*100:.1f}% nf_g={tr_meta['nonfinite_grad_steps']} wall={tr_meta['train_wall_s']:.1f}s",
                    flush=True,
                )

            # P0-6: Common-survivor attractor ensemble stats across ALL arms for this seed
            common_alive = np.ones((args.n_val,), dtype=bool)
            for arm in arms:
                common_alive &= arm_alive_masks[arm]
            half = max(1, cfg.n_steps_eval // 2)
            common_surv_stats: dict[str, Any] = {
                "common_survivor_count": int(np.sum(common_alive)),
                "common_survivor_rate": round(float(np.mean(common_alive)), 5),
                "arms": {},
            }
            if np.any(common_alive):
                true_common_late = ds["val_norm"][common_alive, half:, :].reshape(-1, cfg.n_grid)
                for arm in arms:
                    pred_common_late = arm_pred_rolls[arm][common_alive, half:, :].reshape(-1, cfg.n_grid)
                    common_surv_stats["arms"][arm] = _compute_attractor_stats_np(pred_common_late, true_common_late, cfg=cfg)

            seed_records.append({
                "seed": int(seed),
                "u_std": round(ds["u_std"], 6),
                "train_abs_max": round(ds["train_abs_max"], 6),
                "val_split_fingerprint": ds["val_split_fingerprint"],
                "train_meta": arm_train_meta,
                "eval": arm_evals,
                "common_survivor_attractor_stats": common_surv_stats,
            })

        # Aggregate across probe_seeds
        arm_summary: dict[str, Any] = {}
        for arm in arms:
            h08_list = [sr["eval"][arm]["mean_horizon_corr08_steps"] for sr in seed_records]
            nh08_list = [sr["eval"][arm]["norm_horizon_corr08"] for sr in seed_records]
            tf_corr_list = [sr["eval"][arm]["tf_1step_corr"] for sr in seed_records]
            l2_mid_list = [sr["eval"][arm]["rollout_rel_l2_mid"] for sr in seed_records]
            blow_list = [sr["eval"][arm]["blowup_rate"] for sr in seed_records]
            att_psd_list = [sr["eval"][arm]["attractor_late_stats"]["ens_psd_rel_err"] for sr in seed_records]
            att_bbl_list = [sr["eval"][arm]["attractor_late_stats"]["ens_bbl_rel_err"] for sr in seed_records]
            att_s3_list = [sr["eval"][arm]["attractor_late_stats"]["ens_s3_rel_err"] for sr in seed_records]

            fixed_agg: dict[str, Any] = {}
            for sk in ("t5", "t10", "t20"):
                fs_list = [
                    sr["eval"][arm]["early_decoherence"]["fixed_step_diagnostics"][sk]
                    for sr in seed_records
                    if sk in sr["eval"][arm]["early_decoherence"]["fixed_step_diagnostics"]
                ]
                if not fs_list:
                    continue
                ex_list = [
                    f["null_calibrations"]["residual_iso_phase_null"]["paired_excess_bbl_ratio_of_means"]
                    for f in fs_list
                    if f["null_calibrations"].get("valid")
                ]
                fixed_agg[sk] = {
                    "psd_rel_err_mean": round(float(np.mean([f["psd_rel_err_alive_mean"] for f in fs_list])), 5),
                    "bbl_rel_err_mean": round(float(np.mean([f["bbl_rel_err_alive_mean"] for f in fs_list])), 5),
                    "bbl_im_err_mean": round(float(np.mean([f["bbl_im_err_alive_mean"] for f in fs_list])), 5),
                    "coherence_collapse_rate_mean": round(float(np.mean([f["coherence_collapse_rate"] for f in fs_list])), 5),
                    "residual_null_excess_ratio_mean": round(float(np.mean(ex_list)), 4) if ex_list else 0.0,
                    "partial_pearson_mean": round(
                        float(np.mean([f["at_risk_predictability"]["bbl_predicting_remaining_horizon_given_psd_l2"]["partial_pearson"] for f in fs_list])), 4
                    ),
                    "partial_spearman_mean": round(
                        float(np.mean([f["at_risk_predictability"]["bbl_predicting_remaining_horizon_given_psd_l2"]["partial_spearman"] for f in fs_list])), 4
                    ),
                }

            arm_summary[arm] = {
                "tf_1step_corr_mean": round(float(np.mean(tf_corr_list)), 6),
                "horizon_corr08_mean": round(float(np.mean(h08_list)), 4),
                "horizon_corr08_std": round(float(np.std(h08_list)), 4),
                "norm_horizon_corr08_mean": round(float(np.mean(nh08_list)), 5),
                "saturated_horizon_guard": bool(float(np.mean(nh08_list)) >= 0.85),
                "rollout_rel_l2_mid_mean": round(float(np.mean(l2_mid_list)), 5),
                "blowup_rate_mean": round(float(np.mean(blow_list)), 5),
                "fixed_checkpoints": fixed_agg,
                "attractor_ens_psd_err_mean": round(float(np.mean(att_psd_list)), 5),
                "attractor_ens_bbl_err_mean": round(float(np.mean(att_bbl_list)), 5),
                "attractor_ens_s3_err_mean": round(float(np.mean(att_s3_list)), 5),
            }

        # Standard harness Gate-0 receipt (pure SR gap only; alt_metric_ratio=None so it cannot bypass SR gap!)
        gate0_receipt = None
        if "oracle_unrolled_bptt" in arm_summary and len(arms) >= 3:
            oracle_sr = arm_summary["oracle_unrolled_bptt"]["norm_horizon_corr08_mean"]
            baseline_srs = {
                a: arm_summary[a]["norm_horizon_corr08_mean"]
                for a in arms
                if a != "oracle_unrolled_bptt"
            }
            gate0_receipt = th.evaluate_gate0_probe(
                oracle_or_nominal_sr=oracle_sr,
                baseline_srs=baseline_srs,
                probe_seeds=probe_seeds,
                tier1_holdout_seeds=holdout_seeds,
                min_solvable_sr=0.60,
                min_headroom_sr=0.15,
                alt_metric_ratio=None,
                probe_state_ids=probe_state_ids,
                holdout_state_ids=holdout_state_ids,
            )

        # P0-6: Strict NV103-02 phenomenon_gate (base + early_decoherence + numeric_safety ALL must pass)
        phenom_gate = evaluate_phenomenon_gate(
            arm_summary=arm_summary,
            seed_records=seed_records,
            safety_audit=safety_audit,
            arms=arms,
        )

        pde_results[pname] = {
            "pde_config": {
                "name": cfg.name,
                "n_grid": cfg.n_grid,
                "n_grid_sim": cfg.n_grid_sim,
                "domain_length": cfg.domain_length,
                "dt_sim": cfg.dt_sim,
                "dt_out": cfg.dt_out,
                "burn_in_time": cfg.burn_in_time,
                "n_steps_train": cfg.n_steps_train,
                "n_steps_eval": cfg.n_steps_eval,
                "viscosity": cfg.viscosity,
            },
            "bsp_inner_train_calibration": bsp_cal_summary,
            "arm_summary": arm_summary,
            "gate0_receipt": gate0_receipt,
            "phenomenon_gate": phenom_gate,
            "seed_records": seed_records,
        }

    total_wall_s = time.perf_counter() - t_global

    primary_pde = "ks_1d" if "ks_1d" in pde_results else pde_names[0]
    primary_gate0 = pde_results[primary_pde]["gate0_receipt"]
    primary_phenom = pde_results[primary_pde]["phenomenon_gate"]

    payload = {
        "idea_id": "NV103-02",
        "stage": "stage0a_phenomenon_probe_p0_hardened",
        "benchmark": "Primary: 1D Kuramoto-Sivashinsky (ETD-RK4, L=64, N=128); Companion: 1D Viscous Burgers (N_sim=256->128 proj, nu=0.015), Residual FNO-1D (modes=43)",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" and torch.cuda.is_available() else str(device),
        "total_wall_s": round(total_wall_s, 2),
        "fp32_receipt": fp32_receipt,
        "theorem_verification": theorem_receipt,
        "gradient_safety_audit": safety_audit,
        "parity_receipts": all_parity_receipts,
        "t0_leakage_receipts": all_t0_receipts,
        "probe_seeds": probe_seeds,
        "holdout_seeds": holdout_seeds,
        "config": vars(args),
        "timing_bench_100step_sync": timing_bench,
        "pdes": pde_results,
        "probe_receipt": primary_gate0,
        "phenomenon_gate": primary_phenom,
    }

    out_path = Path(args.out_json)
    th.atomic_write_json_no_bom(out_path, payload)

    compact_summary = {
        "out_json": str(out_path),
        "total_wall_s": round(total_wall_s, 2),
        "grad_safety_all_ok": safety_audit["all_arms_grad_safe"],
        "c_bbl_train_overhead_pct": timing_bench["arms"]["pf_complex_bbl"]["train_overhead_pct_vs_l2"],
        "s3_train_overhead_pct": timing_bench["arms"]["pf_s3"]["train_overhead_pct_vs_l2"],
        "c_bbl_extra_params": timing_bench["arms"]["pf_complex_bbl"]["extra_params_vs_l2"],
        "primary_pde": primary_pde,
        "primary_gate0": primary_gate0,
        "primary_phenomenon_gate": primary_phenom,
        "ks_summary": pde_results.get("ks_1d", {}).get("arm_summary"),
        "burgers_summary": pde_results.get("burgers_1d", {}).get("arm_summary"),
    }
    print("STAGE0A_NV103_02_DONE", json.dumps(compact_summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
