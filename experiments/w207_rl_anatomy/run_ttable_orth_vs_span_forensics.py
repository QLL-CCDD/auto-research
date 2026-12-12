#!/usr/bin/env python3
"""
W2-07 RL-ANATOMY — Pure 0-GPU Universal 5-Benchmark x 8-Pair Forensic Dissection:
Delta-T_parallel (span(T_sft)) vs Delta-T_orth (Orthogonal Complement)
=================================================================================
Strictly CPU-only (CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS=2, nice -n 10).
Reuses the HTTP-206 8-way parallel Range streaming loader from
`run_universal_5bench_ttable_audit.py` (zero full-checkpoint downloads, zero GPU touch).

For ALL 8 strict-frozen-VLM RLinf Pi0.5 checkpoints across 5 benchmarks
(LIBERO-130, MetaWorld-MT50, ManiSkill-25Main, CALVIN-ABC-D, RoboTwin-ALOHA):
  1. Decomposes exact active K=5 (and native K) T-Table update dT = dT_span + dT_orth
     where dT_span = Proj_{span(T_sft[0..K-1])}(dT) (K^2 scalars) and dT_orth = dT - dT_span.
  2. Contrasts dT_full vs dT_span vs dT_orth across:
     - L2 norm & energy share
     - Channel breakdown: scale / shift / gate
     - Depth breakdown: L0-5 / L6-11 / L12-17 / final_norm
     - Sub-block breakdown: Attn-LN vs MLP-LN
     - Static mean vs dynamic time-varying energy share
     - Per-step energy & SVD singular-value spectrum (r90)
  3. Cross-algorithm (FlowSDE vs FlowNoise) alignment on MetaWorld, ManiSkill, and CALVIN:
     compares cos(dT_full), cos(dT_span), and cos(dT_orth) overall, per-channel, static/dynamic, per-step.
  4. 8x8 cross-benchmark cosine matrices separately for dT_full, dT_span25, and dT_orth,
     exposing whether high cross-embodiment cosine is a radial span(T_sft) artifact or persists in dT_orth.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import pathlib
import sys
import time
from typing import Any, Dict, List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import torch
from huggingface_hub import HfApi

torch.set_num_threads(2)

THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from run_universal_5bench_ttable_audit import (  # noqa: E402
    ACTIVE_MASK,
    PI05_GROUPS,
    W207_ROOT,
    _cos,
    _load_spec,
    compute_exact_ttable,
)

OUT_JSON = W207_ROOT / "results" / "ttable_orth_vs_span_forensics.json"


def _decompose_span_orth(T_sft: torch.Tensor, T_rl: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns (dT_full_masked, dT_span_masked, dT_orth_masked) with shape (K, 37, 3072) float64,
    where final_norm unused gate [:, 36, 2048:] is strictly zeroed out (exact 112,640 active coords/step).
    """
    mask3d = ACTIVE_MASK.unsqueeze(0).expand_as(T_sft)
    Ts = T_sft.to(torch.float64) * mask3d.to(torch.float64)
    dT = (T_rl - T_sft).to(torch.float64) * mask3d.to(torch.float64)

    Ts_act = Ts[:, ACTIVE_MASK]  # (K, 112640)
    dT_act = dT[:, ACTIVE_MASK]  # (K, 112640)
    Q, _ = torch.linalg.qr(Ts_act.T, mode="reduced")  # (112640, K)
    span_act = (dT_act @ Q) @ Q.T
    orth_act = dT_act - span_act

    dT_span = torch.zeros_like(dT)
    dT_orth = torch.zeros_like(dT)
    dT_span[:, ACTIVE_MASK] = span_act
    dT_orth[:, ACTIVE_MASK] = orth_act

    # Hard orthogonality check
    dot_check = float((span_act * orth_act).sum().item())
    assert abs(dot_check) < 1e-6 * max(1.0, float((dT_act**2).sum().item())), f"Orthogonality check failed: {dot_check}"
    return dT, dT_span, dT_orth


def _summarize_3d(X: torch.Tensor) -> Dict[str, Any]:
    """Summarize active masked (K, 37, 3072) float64 tensor."""
    K = int(X.shape[0])
    e_tot = float((X**2).sum().item())
    e_scale = float((X[:, :, 0:1024] ** 2).sum().item())
    e_shift = float((X[:, :, 1024:2048] ** 2).sum().item())
    e_gate = float((X[:, 0:36, 2048:3072] ** 2).sum().item())

    e_l0 = float((X[:, 0:12, :] ** 2).sum().item())
    e_l1 = float((X[:, 12:24, :] ** 2).sum().item())
    e_l2 = float((X[:, 24:36, :] ** 2).sum().item())
    e_fin = float((X[:, 36:37, :] ** 2).sum().item())

    e_attn = float((X[:, 0:36:2, :] ** 2).sum().item())
    e_mlp = float((X[:, 1:36:2, :] ** 2).sum().item())

    X_act = X[:, ACTIVE_MASK]  # (K, 112640)
    mean_t = X_act.mean(dim=0, keepdim=True)
    e_static = float((mean_t.expand_as(X_act) ** 2).sum().item())
    per_step = [round(100.0 * float((X_act[s] ** 2).sum().item()) / max(1e-12, e_tot), 2) for s in range(K)]

    sv = torch.linalg.svdvals(X_act)
    sv_e = (sv**2) / (sv**2).sum().clamp(min=1e-12)
    c = torch.cumsum(sv_e, dim=0)
    r90 = int((c < 0.90).sum().item()) + 1

    return {
        "l2_norm": round(math.sqrt(e_tot), 4),
        "channel_pct": {
            "scale": round(100.0 * e_scale / max(1e-12, e_tot), 2),
            "shift": round(100.0 * e_shift / max(1e-12, e_tot), 2),
            "gate": round(100.0 * e_gate / max(1e-12, e_tot), 2),
            "multiplicative": round(100.0 * (e_scale + e_gate) / max(1e-12, e_tot), 2),
        },
        "depth_pct": {
            "L0_5": round(100.0 * e_l0 / max(1e-12, e_tot), 2),
            "L6_11": round(100.0 * e_l1 / max(1e-12, e_tot), 2),
            "L12_17": round(100.0 * e_l2 / max(1e-12, e_tot), 2),
            "final": round(100.0 * e_fin / max(1e-12, e_tot), 2),
        },
        "subblock_pct": {
            "attn_ln": round(100.0 * e_attn / max(1e-12, e_tot), 2),
            "mlp_ln": round(100.0 * e_mlp / max(1e-12, e_tot), 2),
            "final": round(100.0 * e_fin / max(1e-12, e_tot), 2),
        },
        "static_pct": round(100.0 * e_static / max(1e-12, e_tot), 2),
        "dynamic_pct": round(100.0 * max(0.0, e_tot - e_static) / max(1e-12, e_tot), 2),
        "per_step_pct": per_step,
        "svd_energy_pct": [round(100.0 * float(v), 2) for v in sv_e[:5].tolist()],
        "svd_r90": r90,
    }


def _cross_algo_detail(A: torch.Tensor, B: torch.Tensor) -> Dict[str, Any]:
    K = int(A.shape[0])
    A_st = A.mean(dim=0)
    B_st = B.mean(dim=0)
    A_dy = A - A_st.unsqueeze(0)
    B_dy = B - B_st.unsqueeze(0)
    return {
        "overall": _cos(A, B),
        "by_channel": {
            "scale": _cos(A[:, :, 0:1024], B[:, :, 0:1024]),
            "shift": _cos(A[:, :, 1024:2048], B[:, :, 1024:2048]),
            "gate": _cos(A[:, 0:36, 2048:3072], B[:, 0:36, 2048:3072]),
        },
        "static_mean": _cos(A_st, B_st),
        "dynamic": _cos(A_dy, B_dy),
        "by_depth": {
            "L0_5": _cos(A[:, 0:12, :], B[:, 0:12, :]),
            "L6_11": _cos(A[:, 12:24, :], B[:, 12:24, :]),
            "L12_17": _cos(A[:, 24:36, :], B[:, 24:36, :]),
        },
        "by_step": [_cos(A[s], B[s]) for s in range(K)],
    }


def main() -> None:
    t0 = time.time()
    api = HfApi()

    pairs_out: Dict[str, Any] = {}
    cross_algo_out: Dict[str, Any] = {}

    full_k5: Dict[str, torch.Tensor] = {}
    span_k5: Dict[str, torch.Tensor] = {}
    orth_k5: Dict[str, torch.Tensor] = {}

    for grp in PI05_GROUPS:
        bench = grp["benchmark"]
        native_K = grp["native_K"]
        print(f"\n=== [{bench}] (native K={native_K}) ===", flush=True)
        sft_sd = _load_spec(grp["sft"], api)
        T_sft_5 = compute_exact_ttable(sft_sd, 5)
        T_sft_nat = T_sft_5 if native_K == 5 else compute_exact_ttable(sft_sd, native_K)

        bench_store: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for rl_spec in grp["rls"]:
            algo = rl_spec["algo"]
            pid = f"{bench}_pi05_{algo}"
            rl_sd = _load_spec(rl_spec, api)
            T_rl_5 = compute_exact_ttable(rl_sd, 5)
            dF5, dS5, dO5 = _decompose_span_orth(T_sft_5, T_rl_5)
            e_tot5 = float((dF5**2).sum().item())
            orth_pct5 = round(100.0 * float((dO5**2).sum().item()) / max(1e-12, e_tot5), 2)

            entry: Dict[str, Any] = {
                "benchmark": bench,
                "algo": algo,
                "native_K": native_K,
                "K5": {
                    "span_energy_pct": round(100.0 - orth_pct5, 2),
                    "orth_energy_pct": orth_pct5,
                    "full": _summarize_3d(dF5),
                    "span25": _summarize_3d(dS5),
                    "orth": _summarize_3d(dO5),
                },
            }
            if native_K != 5:
                T_rl_nat = compute_exact_ttable(rl_sd, native_K)
                dFn, dSn, dOn = _decompose_span_orth(T_sft_nat, T_rl_nat)
                e_totn = float((dFn**2).sum().item())
                orth_pctn = round(100.0 * float((dOn**2).sum().item()) / max(1e-12, e_totn), 2)
                entry[f"K{native_K}_native"] = {
                    "span_energy_pct": round(100.0 - orth_pctn, 2),
                    "orth_energy_pct": orth_pctn,
                    "full": _summarize_3d(dFn),
                    "span_K2": _summarize_3d(dSn),
                    "orth": _summarize_3d(dOn),
                }

            pairs_out[pid] = entry
            full_k5[pid] = dF5
            span_k5[pid] = dS5
            orth_k5[pid] = dO5
            bench_store[algo] = (dF5, dS5, dO5)

            s_sp = entry["K5"]["span25"]
            s_or = entry["K5"]["orth"]
            print(
                f"  [{pid:30s}] orth%={orth_pct5:5.2f}% | "
                f"SHIFT: span={s_sp['channel_pct']['shift']:4.2f}% -> orth={s_or['channel_pct']['shift']:5.2f}% | "
                f"AttnLN: span={s_sp['subblock_pct']['attn_ln']:5.2f}% -> orth={s_or['subblock_pct']['attn_ln']:5.2f}% | "
                f"r90: span={s_sp['svd_r90']} -> orth={s_or['svd_r90']}",
                flush=True,
            )
            del rl_sd
            gc.collect()

        if "FlowSDE" in bench_store and "FlowNoise" in bench_store:
            fA, sA, oA = bench_store["FlowSDE"]
            fB, sB, oB = bench_store["FlowNoise"]
            cross_algo_out[bench] = {
                "full": _cross_algo_detail(fA, fB),
                "span25": _cross_algo_detail(sA, sB),
                "orth": _cross_algo_detail(oA, oB),
            }
            print(
                f"  [CROSS-ALGO {bench:16s}] cos(full)={cross_algo_out[bench]['full']['overall']:+.4f} | "
                f"cos(span25)={cross_algo_out[bench]['span25']['overall']:+.4f} | "
                f"cos(orth)={cross_algo_out[bench]['orth']['overall']:+.4f} "
                f"(shift={cross_algo_out[bench]['orth']['by_channel']['shift']:+.4f}, "
                f"static={cross_algo_out[bench]['orth']['static_mean']:+.4f})",
                flush=True,
            )
        del sft_sd
        gc.collect()

    pids = list(full_k5.keys())

    def _mat(store: Dict[str, torch.Tensor]) -> List[List[float]]:
        return [[_cos(store[pi], store[pj]) for pj in pids] for pi in pids]

    def _mean_offdiag_abs(mat: List[List[float]], same_bench_only: bool = False, diff_bench_only: bool = False) -> float:
        vals = []
        for i in range(len(pids)):
            bi = pairs_out[pids[i]]["benchmark"]
            for j in range(i + 1, len(pids)):
                bj = pairs_out[pids[j]]["benchmark"]
                if same_bench_only and bi != bj:
                    continue
                if diff_bench_only and bi == bj:
                    continue
                vals.append(abs(mat[i][j]))
        return round(float(np.mean(vals)), 4) if vals else 0.0

    m_full = _mat(full_k5)
    m_span = _mat(span_k5)
    m_orth = _mat(orth_k5)

    # Aggregate 8/8 summary comparing span25 vs orth
    k5_list = [v["K5"] for v in pairs_out.values()]
    summary = {
        "num_pairs": len(k5_list),
        "mean_span25_energy_pct": round(float(np.mean([x["span_energy_pct"] for x in k5_list])), 2),
        "mean_orth_energy_pct": round(float(np.mean([x["orth_energy_pct"] for x in k5_list])), 2),
        "span25_mean_channel_pct": {
            c: round(float(np.mean([x["span25"]["channel_pct"][c] for x in k5_list])), 2)
            for c in ["scale", "shift", "gate", "multiplicative"]
        },
        "orth_mean_channel_pct": {
            c: round(float(np.mean([x["orth"]["channel_pct"][c] for x in k5_list])), 2)
            for c in ["scale", "shift", "gate", "multiplicative"]
        },
        "shift_enrichment_orth_over_span_x": round(
            float(np.mean([x["orth"]["channel_pct"]["shift"] for x in k5_list]))
            / max(1e-6, float(np.mean([x["span25"]["channel_pct"]["shift"] for x in k5_list]))),
            2,
        ),
        "span25_mean_subblock_pct": {
            c: round(float(np.mean([x["span25"]["subblock_pct"][c] for x in k5_list])), 2)
            for c in ["attn_ln", "mlp_ln", "final"]
        },
        "orth_mean_subblock_pct": {
            c: round(float(np.mean([x["orth"]["subblock_pct"][c] for x in k5_list])), 2)
            for c in ["attn_ln", "mlp_ln", "final"]
        },
        "span25_mean_depth_pct": {
            c: round(float(np.mean([x["span25"]["depth_pct"][c] for x in k5_list])), 2)
            for c in ["L0_5", "L6_11", "L12_17", "final"]
        },
        "orth_mean_depth_pct": {
            c: round(float(np.mean([x["orth"]["depth_pct"][c] for x in k5_list])), 2)
            for c in ["L0_5", "L6_11", "L12_17", "final"]
        },
        "span25_mean_r90": round(float(np.mean([x["span25"]["svd_r90"] for x in k5_list])), 2),
        "orth_mean_r90": round(float(np.mean([x["orth"]["svd_r90"] for x in k5_list])), 2),
        "cross_benchmark_diff_bench_mean_abs_cos": {
            "full": _mean_offdiag_abs(m_full, diff_bench_only=True),
            "span25": _mean_offdiag_abs(m_span, diff_bench_only=True),
            "orth": _mean_offdiag_abs(m_orth, diff_bench_only=True),
        },
        "same_benchmark_cross_algo_mean_abs_cos": {
            "full": _mean_offdiag_abs(m_full, same_bench_only=True),
            "span25": _mean_offdiag_abs(m_span, same_bench_only=True),
            "orth": _mean_offdiag_abs(m_orth, same_bench_only=True),
        },
        "elapsed_s": round(time.time() - t0, 2),
    }

    payload = {
        "meta": {
            "script": "run_ttable_orth_vs_span_forensics.py",
            "mode": "0-GPU_CPU_HTTP206_STREAMING_FP64_ORTH_DECOMP",
            "active_dim_per_step": 112640,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "summary": summary,
        "cross_algo_pairs_k5": cross_algo_out,
        "cross_benchmark_k5": {
            "pair_ids": pids,
            "full_cosine_matrix": m_full,
            "span25_cosine_matrix": m_span,
            "orth_cosine_matrix": m_orth,
        },
        "pairs": pairs_out,
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".json.tmp")
    raw_bytes = json.dumps(payload, indent=2).encode("utf-8")
    tmp.write_bytes(raw_bytes)
    os.replace(tmp, OUT_JSON)
    print(f"\n=== ALL 8/8 DONE in {summary['elapsed_s']}s | SHA256={hashlib.sha256(raw_bytes).hexdigest()[:16]} ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
