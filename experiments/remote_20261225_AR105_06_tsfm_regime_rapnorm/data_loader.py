"""Public dataset loaders, disjoint probe/holdout window slicing, regime-shift injection,
and forecast metrics (MAE, MASE, CRPS/WQL, 80% coverage) for AR105-06.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import math
import numpy as np
import pandas as pd


@dataclass
class EvalWindow:
    dataset: str
    series_id: str
    window_idx: int
    period: int
    x_full: np.ndarray     # full available history up to context_end (len >= max_L)
    y_true: np.ndarray     # future horizon (len H)
    mase_denom: float      # strictly causal seasonal naive MAE on lookback context
    pre_std: float         # lookback context std (for normalized MAE)
    natural_shift: bool    # causal within-window shift flag
    shift_severity: float  # causal max(|delta_mu|/sd, |log(sd_rec/sd_pre)|)
    linear_r2: float       # causal R^2 of linear trend fit on x[-512:]
    acf_at_p: float        # causal FFT ACF at nominal period on x[-512:]


def _compute_mase_denom(x: np.ndarray, period: int) -> float:
    x = np.asarray(x, dtype=np.float64)
    p = max(1, int(period))
    if len(x) <= p:
        p = 1
    diffs = np.abs(x[p:] - x[:-p])
    val = float(np.mean(diffs)) if len(diffs) > 0 else 1.0
    if not math.isfinite(val) or val < 1e-6:
        val = max(float(np.std(x)), 1e-6)
    return val


def _causal_window_diagnostics(x: np.ndarray, period: int) -> Tuple[bool, float, float, float]:
    """Strictly causal lookback-only diagnostics (G29: zero target usage)."""
    x = np.asarray(x, dtype=np.float64)
    L = len(x)
    split = int(0.75 * L)
    pre = x[:split]
    rec = x[split:]
    mu_pre = float(np.mean(pre))
    sd_pre = max(float(np.std(pre)), 1e-6)
    mu_rec = float(np.mean(rec))
    sd_rec = max(float(np.std(rec)), 1e-6)
    mean_z = abs(mu_rec - mu_pre) / sd_pre
    scale_ratio = sd_rec / sd_pre
    log_sr = abs(math.log(max(scale_ratio, 1e-6)))
    nat_shift = bool((mean_z > 1.5) or (scale_ratio < 0.5) or (scale_ratio > 2.0))
    severity = max(mean_z, log_sr / math.log(2.0) * 1.5)

    # Linear trend R^2 on lookback window
    t = np.arange(L, dtype=np.float64)
    t_c = t - np.mean(t)
    x_c = x - np.mean(x)
    ss_tot = float(np.dot(x_c, x_c))
    if ss_tot < 1e-12:
        r2 = 0.0
    else:
        slope = float(np.dot(t_c, x_c) / max(float(np.dot(t_c, t_c)), 1e-12))
        resid = x_c - slope * t_c
        r2 = float(max(0.0, 1.0 - float(np.dot(resid, resid)) / ss_tot))

    # ACF at nominal period
    if period >= 2 and L > period + 4:
        xc_p = x_c - (float(np.dot(t_c, x_c) / max(float(np.dot(t_c, t_c)), 1e-12)) * t_c)
        v0 = float(np.dot(xc_p, xc_p))
        acf_p = float(np.dot(xc_p[:-period], xc_p[period:]) / v0) if v0 > 1e-12 else 0.0
    else:
        acf_p = 0.0

    return nat_shift, float(severity), float(r2), float(acf_p)


def _extract_windows_from_series(
    dataset: str,
    series_id: str,
    arr: np.ndarray,
    period: int,
    max_context: int,
    horizon: int,
    split: str = "probe",
    stride: int = 96,
    max_windows_per_series: int = 40,
) -> List[EvalWindow]:
    """Extract non-leaking disjoint probe (first 50%) vs holdout (last 50%) windows."""
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 1 or len(arr) < max_context + horizon + 2:
        return []
    if np.isnan(arr).any():
        s = pd.Series(arr).interpolate(limit_direction="both").to_numpy(dtype=np.float64)
        if np.isnan(s).any():
            return []
        arr = s

    valid_starts = list(range(max_context, len(arr) - horizon + 1, stride))
    if len(valid_starts) < 2:
        return []
    mid = max(1, len(valid_starts) // 2)
    if split == "probe":
        chosen = valid_starts[:mid]
    elif split == "holdout":
        chosen = [t for t in valid_starts[mid:] if t >= valid_starts[mid - 1] + horizon]
    else:
        raise ValueError(f"Unknown split: {split}")

    if len(chosen) > max_windows_per_series:
        idx = np.linspace(0, len(chosen) - 1, max_windows_per_series, dtype=int)
        chosen = [chosen[i] for i in idx]

    out: List[EvalWindow] = []
    for wi, t_end in enumerate(chosen):
        x_full = arr[t_end - max_context : t_end].copy()
        y_true = arr[t_end : t_end + horizon].copy()
        ctx_ref = x_full[-512:] if len(x_full) >= 512 else x_full
        pre_std = float(np.std(ctx_ref))
        if pre_std < 1e-6:
            continue
        mase_d = _compute_mase_denom(ctx_ref, period)
        nat_shift, sev, lin_r2, acf_p = _causal_window_diagnostics(ctx_ref, period)
        out.append(
            EvalWindow(
                dataset=dataset,
                series_id=series_id,
                window_idx=wi,
                period=period,
                x_full=x_full,
                y_true=y_true,
                mase_denom=mase_d,
                pre_std=pre_std,
                natural_shift=nat_shift,
                shift_severity=sev,
                linear_r2=lin_r2,
                acf_at_p=acf_p,
            )
        )
    return out


def load_uci_bike_windows(
    data_root: Path,
    max_context: int = 1024,
    horizon: int = 48,
    split: str = "probe",
    stride: int = 96,
    max_windows: int = 40,
) -> List[EvalWindow]:
    csv_path = data_root / "uci_bike" / "hour.csv"
    df = pd.read_csv(csv_path)
    arr = df["cnt"].to_numpy(dtype=np.float64)
    return _extract_windows_from_series(
        dataset="uci_bike",
        series_id="cnt",
        arr=arr,
        period=24,
        max_context=max_context,
        horizon=horizon,
        split=split,
        stride=stride,
        max_windows_per_series=max_windows,
    )


def load_gifteval_subset_windows(
    data_root: Path,
    subset_rel: str,
    period: int,
    max_context: int = 512,
    horizon: int = 48,
    split: str = "probe",
    stride: int = 96,
    max_series: int = 30,
    max_windows_per_series: int = 12,
) -> List[EvalWindow]:
    from datasets import load_from_disk

    ds_path = data_root / "gifteval" / subset_rel
    if not (ds_path / "dataset_info.json").exists():
        return []
    ds = load_from_disk(str(ds_path))
    windows: List[EvalWindow] = []
    series_count = 0
    for row_i, row in enumerate(ds):
        target = np.asarray(row["target"], dtype=np.float64)
        item_id = str(row.get("item_id", f"row{row_i}"))
        if target.ndim == 1:
            channels = [(item_id, target)]
        elif target.ndim == 2:
            channels = [(f"{item_id}_ch{c}", target[c]) for c in range(target.shape[0])]
        else:
            continue
        for sid, ch_arr in channels:
            ws = _extract_windows_from_series(
                dataset=subset_rel.replace("/", "_"),
                series_id=sid,
                arr=ch_arr,
                period=period,
                max_context=max_context,
                horizon=horizon,
                split=split,
                stride=stride,
                max_windows_per_series=max_windows_per_series,
            )
            if ws:
                windows.extend(ws)
                series_count += 1
                if series_count >= max_series:
                    return windows
    return windows


def apply_persistent_shift(
    x_ctx: np.ndarray,
    y_true: np.ndarray,
    *,
    shift_m: int,
    delta_sd: float = 0.0,
    scale_gamma: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Apply persistent affine regime shift starting at tau = L - shift_m into y_true."""
    x_ctx = np.asarray(x_ctx, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)
    L = len(x_ctx)
    tau = L - int(shift_m)
    assert 4 <= tau <= L - 4, f"Invalid tau={tau} for L={L}, shift_m={shift_m}"
    mu_pre = float(np.mean(x_ctx[:tau]))
    sd_pre = max(float(np.std(x_ctx[:tau])), 1e-6)
    delta = delta_sd * sd_pre

    x_out = x_ctx.copy()
    x_out[tau:] = (mu_pre + delta) + scale_gamma * (x_ctx[tau:] - mu_pre)
    y_out = (mu_pre + delta) + scale_gamma * (y_true - mu_pre)
    return x_out, y_out, tau


def compute_metrics(
    y_true: np.ndarray,
    y_point: np.ndarray,
    y_quantiles: np.ndarray,
    mase_denom: float,
    scale_norm: float,
    quantile_levels: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
) -> Dict[str, float]:
    """Compute MAE, Norm-MAE, MASE, CRPS (2*mean decile pinball), and 80% coverage."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_point = np.asarray(y_point, dtype=np.float64)
    y_quantiles = np.asarray(y_quantiles, dtype=np.float64)  # (9, H)

    mae = float(np.mean(np.abs(y_true - y_point)))
    nmae = mae / max(scale_norm, 1e-6)
    mase = mae / max(mase_denom, 1e-6)

    qs = np.asarray(quantile_levels, dtype=np.float64)[:, None]
    diff = y_true[None, :] - y_quantiles
    pinball = np.maximum(qs * diff, (qs - 1.0) * diff)
    crps = float(2.0 * np.mean(pinball))
    ncrps = crps / max(scale_norm, 1e-6)
    mcrps = crps / max(mase_denom, 1e-6)

    cov80 = float(np.mean((y_true >= y_quantiles[0]) & (y_true <= y_quantiles[-1])))
    width80 = float(np.mean(y_quantiles[-1] - y_quantiles[0])) / max(scale_norm, 1e-6)

    return {
        "mae": mae,
        "nmae": nmae,
        "mase": mase,
        "crps": crps,
        "ncrps": ncrps,
        "mcrps": mcrps,
        "cov80": cov80,
        "width80_norm": width80,
    }
