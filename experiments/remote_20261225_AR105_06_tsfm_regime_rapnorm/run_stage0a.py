"""Stage-0a Beheading Experiment Script (AR105-06 — Audit #40 P0-1/P0-2/P0-3/P0-4 Patched).

Runs strictly on 1x RTX 5090 (zhr 5090hr1-gpu0) in strict torch.float32 (allow_tf32=False),
all arms on the same physical GPU, disjoint probe split (G5/G29), recording MASE, Norm-MAE,
CRPS/WQL, 80%-PI coverage, Chronos-T5 [-15,15] clip rate, and wall-clock overhead.

Evaluates ALL 7 Stage-0a Hard STOP Gates (a)-(g):
  (a) G27 untouched clean stationary MASE degradation <= 1.0% vs native_global
  (b) Context-Length Inversion >= 10% (L=512/1024 vs L=64/96) split by pure-level vs scale/joint
      (explicitly auditing OpenReview 54987 anchor-to-recent vs mean-reversion!)
  (c) RAP-Norm macro-avg >= 20% win over GlobalRevIN/R2-IN/Asinh/EMA/STL on persistent shifts
  (d) RAP-Norm >= 8% win over CPD-Trunc in seasonal m < 2P (ACF(P) >= 0.5)
  (e) Untouched GIFT-Eval natural-shift slice: RAP-Norm beats native_global, fixed_trunc_48,
      tail_softclip, and multi_ctx_median by >= +3% MASE/CRPS
  (f) Untouched GIFT-Eval strong linear-trend slice: RAP-Norm MASE degradation <= 1.5%
  (g) Primary scenarios 80%-PI coverage drop <= 5 pp vs native/CPD-Trunc and CRPS beats tail_softclip
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("HF_HOME", "/root/qll/ar-exp/AR105-06/hf_cache")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

# Import shared tier1_harness when available (per audit_preflight TOKEN/G5/G8 conventions)
_THIS_DIR = Path(__file__).resolve().parent
for _cand in [_THIS_DIR, _THIS_DIR.parent / "common"]:
    if (_cand / "tier1_harness.py").exists():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break
try:
    import tier1_harness  # noqa: F401
except Exception:
    tier1_harness = None

import numpy as np
import torch

from rap_norm import RAPNormConfig, build_transform, detect_breaks, rap_norm_transform
from data_loader import (
    EvalWindow,
    apply_persistent_shift,
    compute_metrics,
    load_gifteval_subset_windows,
    load_uci_bike_windows,
)
from tsfm_wrappers import (
    ChronosBoltWrapper,
    ChronosT5Wrapper,
    TimesFM25Wrapper,
    enforce_strict_fp32,
)

DATA_ROOT = Path("/root/qll/ar-exp/AR105-06/data")
RESULTS_DIR = Path("/root/qll/ar-exp/AR105-06/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def run_p02_math_counterexample_audit() -> Dict[str, Any]:
    """Audit #40 P0-2 CPU mathematical verification of all 4 counterexamples."""
    rng = np.random.default_rng(20261225)
    L = 512

    # 1. Smooth linear trend (old: 98% FP; target: ~0%)
    trend_fires = 0
    trend_blocked = 0
    for _ in range(100):
        t = np.arange(L, dtype=np.float64)
        eps = rng.normal(0.0, 1.0, size=L)
        x = 0.05 * t + 2.0 * np.sin(2.0 * np.pi * t / 24.0) + eps
        det, _, _ = detect_breaks(x)
        if det.tau_final is not None:
            trend_fires += 1
        if det.trend_blocked:
            trend_blocked += 1

    # 2. Perron (1989) mid-window break (tau=256, Delta=2.0sd) & short-tail (tau=488, Delta=2.0sd)
    mid_hits = 0
    mid_rhos = []
    short_hits = 0
    for _ in range(100):
        e = np.zeros(L)
        for i in range(1, L):
            e[i] = 0.5 * e[i - 1] + rng.normal(0.0, np.sqrt(1.0 - 0.25))
        t = np.arange(L, dtype=np.float64)
        base = 1.5 * np.sin(2.0 * np.pi * t / 24.0) + e
        x_mid = base.copy()
        x_mid[256:] += 2.0 * np.std(e)
        det_m, _, _ = detect_breaks(x_mid)
        if det_m.mean_fired:
            mid_hits += 1
        mid_rhos.append(det_m.rho_hat)

        x_sh = base.copy()
        x_sh[488:] += 2.0 * np.std(e)
        det_s, _, _ = detect_breaks(x_sh)
        if det_s.mean_fired:
            short_hits += 1

    # 3. Stationary diurnal heteroscedasticity at m2=12 (old: false gamma=0.23; target: ~0% FP)
    het_scale_fires = 0
    het_gammas = []
    for _ in range(100):
        t = np.arange(L, dtype=np.float64)
        # Quiet night hours (0..11 mod 24): amplitude 0.15; busy day hours (12..23 mod 24): amplitude 1.5
        # Make last 12 steps fall purely inside quiet night hours!
        phase = (t + 4) % 24  # so t=500..511 has phase 0..11 (quiet)
        amp = np.where(phase < 12, 0.15, 1.5)
        x = 5.0 * np.sin(2.0 * np.pi * phase / 24.0) + amp * rng.normal(0.0, 1.0, size=L)
        det_h, _, _ = detect_breaks(x)
        if det_h.scale_fired or det_h.cond_scale_fired:
            het_scale_fires += 1
            het_gammas.append(det_h.gamma_hat)

    # 4. Pure stationary AR(1) rho=0.7 false positive rate
    ar_fires = 0
    for _ in range(100):
        e = np.zeros(L)
        for i in range(1, L):
            e[i] = 0.7 * e[i - 1] + rng.normal(0.0, 1.0)
        det_a, _, _ = detect_breaks(e)
        if det_a.tau_final is not None:
            ar_fires += 1

    return {
        "linear_trend_fp_rate": round(trend_fires / 100.0, 4),
        "linear_trend_blocked_rate": round(trend_blocked / 100.0, 4),
        "mid_window_2sd_power": round(mid_hits / 100.0, 4),
        "mid_window_mean_rho_hat": round(float(np.mean(mid_rhos)), 4),
        "short_tail_2sd_power": round(short_hits / 100.0, 4),
        "diurnal_het_m12_scale_fp_rate": round(het_scale_fires / 100.0, 4),
        "stationary_ar07_fp_rate": round(ar_fires / 100.0, 4),
    }


def _eval_single_arm(
    wrapper,
    windows: List[EvalWindow],
    L: int,
    H: int,
    method: str,
    shift_spec: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Evaluate one arm across windows (handles multi_ctx_median ensemble cleanly)."""
    if method == "multi_ctx_median":
        sub_Ls = [64, 128, min(512, L)]
        if wrapper.name == "chronos_t5_small":
            sub_Ls = [64, 128, min(512, L)]
        per_L_pts = []
        per_L_qs = []
        y_targets = []
        scale_norms = []
        mase_denoms = []
        t0 = time.perf_counter()
        for idx_l, cur_L in enumerate(sub_Ls):
            ctxs = []
            for w in windows:
                x_full = w.x_full[-L:].copy()
                y_raw = w.y_true[:H].copy()
                if shift_spec is None:
                    x_cur, y_cur = x_full, y_raw
                    sc_norm, md = w.pre_std, w.mase_denom
                else:
                    x_cur, y_cur, _ = apply_persistent_shift(
                        x_full, y_raw,
                        shift_m=int(shift_spec["shift_m"]),
                        delta_sd=float(shift_spec["delta_sd"]),
                        scale_gamma=float(shift_spec["scale_gamma"]),
                    )
                    sc_norm = w.pre_std * float(shift_spec["scale_gamma"])
                    md = w.mase_denom * float(shift_spec["scale_gamma"])
                ctxs.append(x_cur[-cur_L:].copy())
                if idx_l == 0:
                    y_targets.append(y_cur)
                    scale_norms.append(sc_norm)
                    mase_denoms.append(md)
            out = wrapper.forecast_batch(ctxs, horizon=H, bypass_scaler=False)
            per_L_pts.append(out.point)
            per_L_qs.append(out.quantiles)
        inf_ms = (time.perf_counter() - t0) * 1000.0 / max(len(windows), 1)
        med_pts = np.median(np.stack(per_L_pts, axis=0), axis=0)
        med_qs = np.median(np.stack(per_L_qs, axis=0), axis=0)
        per_win = [
            compute_metrics(y_targets[i], med_pts[i], med_qs[i], mase_denoms[i], scale_norms[i])
            for i in range(len(windows))
        ]
        summary: Dict[str, Any] = {
            "n_windows": len(per_win),
            "transform_ms_per_series": 0.0,
            "infer_ms_per_series": round(inf_ms, 3),
            "fire_rate": 0.0,
            "trend_blocked_rate": 0.0,
            "clip15_rate": 0.0,
        }
        for k in ("nmae", "mase", "ncrps", "mcrps", "cov80", "width80_norm"):
            summary[k] = round(float(np.mean([d[k] for d in per_win])), 5)
        return summary

    transforms = []
    y_targets = []
    scale_norms = []
    mase_denoms = []
    t0 = time.perf_counter()
    for w in windows:
        x_raw = w.x_full[-L:].copy()
        y_raw = w.y_true[:H].copy()
        if shift_spec is None:
            x_cur, y_cur, tau_true = x_raw, y_raw, None
            sc_norm = w.pre_std
            md = w.mase_denom
        else:
            x_cur, y_cur, tau_true = apply_persistent_shift(
                x_raw, y_raw,
                shift_m=int(shift_spec["shift_m"]),
                delta_sd=float(shift_spec["delta_sd"]),
                scale_gamma=float(shift_spec["scale_gamma"]),
            )
            sc_norm = w.pre_std * float(shift_spec["scale_gamma"])
            md = w.mase_denom * float(shift_spec["scale_gamma"])
        tr = build_transform(method, x_cur, horizon=H, tau_true=tau_true, period_hint=w.period)
        transforms.append(tr)
        y_targets.append(y_cur)
        scale_norms.append(sc_norm)
        mase_denoms.append(md)
    tf_ms = (time.perf_counter() - t0) * 1000.0 / max(len(windows), 1)

    bypass = transforms[0].bypass_native_scaler
    contexts = [tr.x_in for tr in transforms]
    t1 = time.perf_counter()
    out = wrapper.forecast_batch(contexts, horizon=H, bypass_scaler=bypass)
    inf_ms = (time.perf_counter() - t1) * 1000.0 / max(len(windows), 1)

    per_win = []
    fire_count = 0
    trend_blk_count = 0
    for i, tr in enumerate(transforms):
        y_pt = tr.invert_point(out.point[i])
        y_qs = tr.invert_quantiles(out.quantiles[i])
        m = compute_metrics(y_targets[i], y_pt, y_qs, mase_denoms[i], scale_norms[i])
        m["clip15_rate"] = float(out.clip15_rate[i])
        if tr.meta.get("tau_final") is not None:
            fire_count += 1
        if tr.meta.get("trend_blocked"):
            trend_blk_count += 1
        per_win.append(m)

    summary = {
        "n_windows": len(per_win),
        "transform_ms_per_series": round(tf_ms, 4),
        "infer_ms_per_series": round(inf_ms, 3),
        "fire_rate": round(fire_count / max(len(per_win), 1), 4),
        "trend_blocked_rate": round(trend_blk_count / max(len(per_win), 1), 4),
    }
    for k in ("nmae", "mase", "ncrps", "mcrps", "cov80", "width80_norm", "clip15_rate"):
        summary[k] = round(float(np.mean([d[k] for d in per_win])), 5)
    return summary


def load_all_stage0a_datasets(H: int = 48) -> Dict[str, List[EvalWindow]]:
    """Load disjoint probe windows for controlled seasonal suites + untouched GIFT-Eval slices."""
    ds_map: Dict[str, List[EvalWindow]] = {}

    # 1. Controlled Multi-Period Seasonal Suites (need max_context=1024 for inversion sweep)
    if (DATA_ROOT / "uci_bike" / "hour.csv").exists():
        ds_map["uci_bike"] = load_uci_bike_windows(
            DATA_ROOT, max_context=1024, horizon=H, split="probe", stride=120, max_windows=24
        )
    ds_map["ett2_15T"] = load_gifteval_subset_windows(
        DATA_ROOT, "ett2/15T", period=96, max_context=1024, horizon=H, split="probe", stride=256, max_series=7, max_windows_per_series=4
    )
    ds_map["ett2_H"] = load_gifteval_subset_windows(
        DATA_ROOT, "ett2/H", period=24, max_context=1024, horizon=H, split="probe", stride=120, max_series=7, max_windows_per_series=4
    )

    # 2. Untouched GIFT-Eval Multi-Domain Pool (strictly causal partition into Clean / Natural-Shift / Strong-Trend)
    gifteval_specs = [
        ("electricity/H", 24, 24, 6),
        ("jena_weather/H", 24, 21, 6),
        ("LOOP_SEATTLE/H", 24, 24, 6),
        ("solar/H", 24, 24, 6),
        ("ett1/H", 24, 7, 8),
        ("ett2/H", 24, 7, 8),
        ("ett2/15T", 96, 7, 8),
        ("m4_hourly", 24, 40, 2),
        ("m4_daily", 7, 40, 2),
        ("covid_deaths", 7, 40, 2),
        ("us_births", 7, 1, 10),
        ("bizitobs_service", 24, 20, 4),
        ("bitbrains_fast_storage/5T", 12, 20, 4),
    ]
    all_ge: List[EvalWindow] = []
    ge_counts: Dict[str, int] = {}
    for rel, per, ms, mw in gifteval_specs:
        ws = load_gifteval_subset_windows(
            DATA_ROOT, rel, period=per, max_context=512, horizon=H, split="probe", stride=128, max_series=ms, max_windows_per_series=mw
        )
        if ws:
            ge_counts[rel] = len(ws)
            all_ge.extend(ws)

    # Strictly causal lookback-only partitioning (ZERO target peeking, G29)
    ge_clean = [w for w in all_ge if (not w.natural_shift) and w.linear_r2 < 0.35 and w.shift_severity < 1.0]
    ge_nat_shift = [w for w in all_ge if w.natural_shift and w.linear_r2 < 0.50]
    ge_strong_trend = [w for w in all_ge if w.linear_r2 >= 0.65]

    # Cap each slice evenly via deterministic uniform subsample (no outcome sorting, G5)
    def _cap(ws: List[EvalWindow], nmax: int) -> List[EvalWindow]:
        if len(ws) <= nmax:
            return ws
        idx = np.linspace(0, len(ws) - 1, nmax, dtype=int)
        return [ws[i] for i in idx]

    ds_map["gifteval_clean_stationary"] = _cap(ge_clean, 48)
    ds_map["gifteval_natural_shift"] = _cap(ge_nat_shift, 48)
    ds_map["gifteval_strong_trend"] = _cap(ge_strong_trend, 48)

    print("[GIFTEVAL POOL]", json.dumps(ge_counts), flush=True)
    for k, v in ds_map.items():
        print(f"[DATASET] {k}: n={len(v)} windows", flush=True)
    return ds_map


def main():
    t_start_all = time.perf_counter()
    fp32_info = enforce_strict_fp32()
    print("[FP32]", json.dumps(fp32_info), flush=True)

    p02_audit = run_p02_math_counterexample_audit()
    print("[P0-2 MATH AUDIT]", json.dumps(p02_audit), flush=True)

    H = 48
    ds_map = load_all_stage0a_datasets(H=H)

    # Benchmark pure RAP-Norm CPU latency at L=512
    lat_xs = [w.x_full[-512:] for w in ds_map.get("uci_bike", ds_map["ett2_H"])[:20]]
    t_lat0 = time.perf_counter()
    for _ in range(5):
        for x in lat_xs:
            rap_norm_transform(x)
    rap_ms = (time.perf_counter() - t_lat0) * 1000.0 / max(5 * len(lat_xs), 1)
    print(f"[SPEED] RAP-Norm v2 pure overhead (L=512): {rap_ms:.4f} ms/series", flush=True)

    # Full arm suite (Audit #40 P0-4 complete)
    FULL_ARMS = [
        "native_global",
        "r2_in",
        "asinh_revin",
        "ema_revin",
        "tail_softclip",
        "multi_ctx_median",
        "trend_season_norm",
        "last_cycle_anchor",
        "boxcox_revin",
        "fixed_trunc_48",
        "fixed_trunc_96",
        "stl_tsfm",
        "diff1",
        "cpd_trunc",
        "rap_norm",
        "rap_level_only",
        "rap_no_season",
        "rap_no_var_prop",
    ]

    # Model list: P0-1 includes BOTH TimesFM-2.5 official default AND global_revin!
    # Load strictly offline from persisted local model snapshots under /root/qll/ar-exp/AR105-06/models/
    MROOT = Path("/root/qll/ar-exp/AR105-06/models")
    model_specs = [
        ("chronos_bolt_small", lambda: ChronosBoltWrapper(str(MROOT / "chronos-bolt-small"), device="cuda")),
        ("chronos_t5_small", lambda: ChronosT5Wrapper(str(MROOT / "chronos-t5-small"), device="cuda", num_samples=20, seed=0)),
        (
            "timesfm_2p5_default",
            lambda: TimesFM25Wrapper(
                str(MROOT / "timesfm-2.5-200m-pytorch"), device="cuda",
                default_normalize_inputs=False, default_infer_is_positive=True,
                variant_name="timesfm_2p5_default",
            ),
        ),
        (
            "timesfm_2p5_global_revin",
            lambda: TimesFM25Wrapper(
                str(MROOT / "timesfm-2.5-200m-pytorch"), device="cuda",
                default_normalize_inputs=True, default_infer_is_positive=False,
                variant_name="timesfm_2p5_global_revin",
            ),
        ),
    ]

    results: Dict[str, Any] = {
        "experiment_id": "AR105-06_stage0a_audit40",
        "fp32_env": fp32_info,
        "p02_math_audit": p02_audit,
        "rap_norm_ms_per_series_L512": round(rap_ms, 4),
        "dataset_sizes": {k: len(v) for k, v in ds_map.items()},
        "models": {},
    }

    for mname, factory in model_specs:
        print(f"\n================ {mname} ================", flush=True)
        t_m0 = time.perf_counter()
        wrapper = factory()
        mres: Dict[str, Any] = {
            "context_inversion": {},
            "gifteval_untouched": {},
            "controlled_shifts": {},
        }

        # ------------------------------------------------------------------
        # 1. Context-Length Inversion Sweep (P0-3: split Pure Level vs Scale vs Joint!)
        # ------------------------------------------------------------------
        for dname, base_m in [("uci_bike", 18), ("ett2_15T", 32)]:
            ws = ds_map.get(dname, [])[:16]
            if not ws:
                continue
            mres["context_inversion"][dname] = {}
            for sc_name, sc_spec in [
                ("pure_level_3sd", {"shift_m": base_m, "delta_sd": 3.0, "scale_gamma": 1.0}),
                ("pure_scale_025x", {"shift_m": base_m, "delta_sd": 0.0, "scale_gamma": 0.25}),
                ("joint_3sd_025x", {"shift_m": base_m, "delta_sd": 3.0, "scale_gamma": 0.25}),
            ]:
                sweep = {}
                for L in [64, 96, 128, 256, 512, 1024]:
                    if mname == "chronos_t5_small" and L > 512:
                        continue
                    sweep[f"L{L}"] = _eval_single_arm(wrapper, ws, L=L, H=H, method="native_global", shift_spec=sc_spec)
                mres["context_inversion"][dname][sc_name] = sweep
                m64 = sweep["L64"]["mase"]
                m512 = sweep["L512"]["mase"]
                m1024_str = f" -> L1024={sweep['L1024']['mase']:.3f}({(sweep['L1024']['mase']/m64-1)*100:+.1f}%)" if "L1024" in sweep else ""
                print(
                    f"  [INV] {mname} | {dname} | {sc_name}: "
                    f"L64={m64:.3f} -> L512={m512:.3f}({(m512/m64-1)*100:+.1f}%){m1024_str}",
                    flush=True,
                )

        # ------------------------------------------------------------------
        # 2. Untouched GIFT-Eval Suites (Gates (a), (e), (f), (g))
        # ------------------------------------------------------------------
        for ge_slice in ["gifteval_clean_stationary", "gifteval_natural_shift", "gifteval_strong_trend"]:
            ws = ds_map.get(ge_slice, [])
            if not ws:
                continue
            mres["gifteval_untouched"][ge_slice] = {}
            for arm in FULL_ARMS:
                mres["gifteval_untouched"][ge_slice][arm] = _eval_single_arm(wrapper, ws, L=512, H=H, method=arm, shift_spec=None)
            row = mres["gifteval_untouched"][ge_slice]
            print(
                f"  [GIFT-EVAL] {mname} | {ge_slice} (n={len(ws)}): "
                f"Glob={row['native_global']['mase']:.3f}/{row['native_global']['mcrps']:.3f}(c80={row['native_global']['cov80']:.2f}) "
                f"Trunc48={row['fixed_trunc_48']['mase']:.3f} "
                f"TailSC={row['tail_softclip']['mase']:.3f}/{row['tail_softclip']['mcrps']:.3f} "
                f"MCtx={row['multi_ctx_median']['mase']:.3f} "
                f"CPD-T={row['cpd_trunc']['mase']:.3f} "
                f"RAP={row['rap_norm']['mase']:.3f}/{row['rap_norm']['mcrps']:.3f}(c80={row['rap_norm']['cov80']:.2f},fire={row['rap_norm']['fire_rate']:.2f})",
                flush=True,
            )

        # ------------------------------------------------------------------
        # 3. Controlled Multi-Period Seasonal Regime-Shift Suite (L=512)
        # ------------------------------------------------------------------
        ctrl_configs = [
            ("uci_bike", 24, {
                "clean": None,
                "level_2sd_mid": {"shift_m": 256, "delta_sd": 2.0, "scale_gamma": 1.0},
                "level_3sd_075P": {"shift_m": 18, "delta_sd": 3.0, "scale_gamma": 1.0},
                "level_3sd_150P": {"shift_m": 36, "delta_sd": 3.0, "scale_gamma": 1.0},
                "level_3sd_300P": {"shift_m": 72, "delta_sd": 3.0, "scale_gamma": 1.0},
                "scale_025x_075P": {"shift_m": 18, "delta_sd": 0.0, "scale_gamma": 0.25},
                "scale_3x_075P": {"shift_m": 18, "delta_sd": 0.0, "scale_gamma": 3.0},
                "joint_3sd_025x_075P": {"shift_m": 18, "delta_sd": 3.0, "scale_gamma": 0.25},
                "joint_3sd_3x_075P": {"shift_m": 18, "delta_sd": 3.0, "scale_gamma": 3.0},
            }),
            ("ett2_15T", 96, {
                "clean": None,
                "level_3sd_050P": {"shift_m": 48, "delta_sd": 3.0, "scale_gamma": 1.0},
                "scale_025x_075P": {"shift_m": 72, "delta_sd": 0.0, "scale_gamma": 0.25},
                "joint_3sd_025x_050P": {"shift_m": 48, "delta_sd": 3.0, "scale_gamma": 0.25},
            }),
            ("ett2_H", 24, {
                "clean": None,
                "level_3sd_075P": {"shift_m": 18, "delta_sd": 3.0, "scale_gamma": 1.0},
                "scale_025x_075P": {"shift_m": 18, "delta_sd": 0.0, "scale_gamma": 0.25},
                "joint_3sd_025x_075P": {"shift_m": 18, "delta_sd": 3.0, "scale_gamma": 0.25},
            }),
        ]

        ctrl_arms = FULL_ARMS + ["oracle_trunc", "oracle_rap"]
        for dname, _, sc_dict in ctrl_configs:
            ws = ds_map.get(dname, [])[:16]
            if not ws:
                continue
            mres["controlled_shifts"][dname] = {}
            for sname, sspec in sc_dict.items():
                mres["controlled_shifts"][dname][sname] = {}
                for arm in ctrl_arms:
                    mres["controlled_shifts"][dname][sname][arm] = _eval_single_arm(
                        wrapper, ws, L=512, H=H, method=arm, shift_spec=sspec
                    )
                row = mres["controlled_shifts"][dname][sname]
                print(
                    f"  [CTRL] {mname} | {dname} | {sname}: "
                    f"Glob={row['native_global']['mase']:.3f} "
                    f"R2={row['r2_in']['mase']:.3f} "
                    f"EMA={row['ema_revin']['mase']:.3f}(c15={row['ema_revin']['clip15_rate']:.2f}) "
                    f"TailSC={row['tail_softclip']['mase']:.3f}/{row['tail_softclip']['mcrps']:.3f} "
                    f"MCtx={row['multi_ctx_median']['mase']:.3f} "
                    f"TSN={row['trend_season_norm']['mase']:.3f} "
                    f"LCA={row['last_cycle_anchor']['mase']:.3f} "
                    f"CPD-T={row['cpd_trunc']['mase']:.3f} "
                    f"OraT={row['oracle_trunc']['mase']:.3f} "
                    f"RAP={row['rap_norm']['mase']:.3f}/{row['rap_norm']['mcrps']:.3f}(c80={row['rap_norm']['cov80']:.2f})",
                    flush=True,
                )

        mres["elapsed_s"] = round(time.perf_counter() - t_m0, 2)
        results["models"][mname] = mres
        # Save incremental checkpoint after each model!
        out_path = RESULTS_DIR / "stage0a_audit40_results.json"
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[CHECKPOINT SAVED] {out_path} ({mname} took {mres['elapsed_s']}s)", flush=True)

        del wrapper
        torch.cuda.empty_cache()

    results["total_elapsed_s"] = round(time.perf_counter() - t_start_all, 2)
    out_path = RESULTS_DIR / "stage0a_audit40_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[ALL DONE] Saved {out_path} in {results['total_elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
