#!/usr/bin/env python3
"""Stage-0a Patched Verification Suite (absorbing External Review #56 P0-1..P1-5 + Honest STOP Gate).

Strictly enforces:
- torch.float32 (allow_tf32=False) for GPU feature/affinity ops; FP64 for exact spectral eigs.
- Zero label leakage (G29); G7 strict table separation (Natural Missing / Real Homogeneous
  Multimodal / Homogeneous All-kNN / Isolated Heterogeneous Stress-Test).
- All 5 Review #56 patches (P0-1 K-1 + residual convergence + conditional Step 4,
  P0-2 G27 MSHI_excess + feature-permutation counterfactual Delta_MSHI,
  P0-3 faithful verbatim NEMO / EE-IMVC / PIC-PNG / SCoGF-Anchor / FIMVC-VIA,
  P1-4 training-free spectral view weighting + Coordinator Honest STOP Gate,
  P1-5 exact Pattern-Grouped Matrix-Free Lanczos anchor operator on ALOI n=10,800).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io as sio

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
for cand in (HERE.parent / "common", HERE.parent.parent / "experiments" / "common"):
    if cand.exists():
        sys.path.insert(0, str(cand))

from tier1_harness import enforce_strict_fp32
from baselines_modern import run_fimvc_via
from datasets import load_complete_dataset, load_real_incomplete_dataset
from debias_imsc_core import (
    _build_all_view_parts,
    _embed_matrix,
    eigh_top_k,
    get_device,
    normalized_adj_and_perron,
)
from protocols import generate_protocol
from stage0a_patched_core import (
    build_cosine_knn_affinity,
    eval_embedding,
    mshi_excess_diagnostic,
    run_debias_imsc_patched,
    run_ee_imvc_kernel,
    run_nemo_verbatim,
    run_pattern_grouped_anchor_debias,
    run_pic_png_verbatim,
)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def _make_cohort_bridge_mask(n: int, V: int, bridge_frac: float, seed: int) -> np.ndarray:
    """Orthogonal multi-cohort mask with tunable bridge fraction (testing C_ij=0 hole threshold)."""
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n)
    n_bridge = max(4, int(round(n * bridge_frac)))
    bridge_idx = perm[:n_bridge]
    rest = perm[n_bridge:]
    mask = np.zeros((n, V), dtype=bool)
    mask[bridge_idx, :] = True
    n_groups = 3 if V >= 3 else 2
    splits = np.array_split(rest, n_groups)
    v_groups = np.array_split(np.arange(V), n_groups)
    for grp, vg in zip(splits, v_groups):
        mask[np.ix_(grp, vg)] = True
    return mask


def _parts_from_affinities(W_obs_list: list[np.ndarray], M: np.ndarray) -> list[dict[str, Any]]:
    parts = []
    for v, W_o in enumerate(W_obs_list):
        obs = np.where(M[:, v])[0]
        p = normalized_adj_and_perron(W_o)
        p["obs_idx"] = obs
        p["W_o"] = W_o
        parts.append(p)
    return parts


def _run_all_methods_once(
    views: list[np.ndarray],
    M: np.ndarray,
    view_modes: list[str],
    y: np.ndarray,
    K: int,
    is_text: bool,
    eval_seeds: list[int],
    device: Any,
    use_cosine_knn: bool = False,
    include_heavy_baselines: bool = True,
) -> dict[str, Any]:
    n, V = M.shape
    if use_cosine_knn:
        W_obs_list = [
            build_cosine_knn_affinity(views[v][M[:, v]], k_nn=15, device=device)
            for v in range(V)
        ]
        parts = _parts_from_affinities(W_obs_list, M)
    else:
        parts = _build_all_view_parts(views, M, view_modes, is_text=is_text, k_nn=15, device=device)
        W_obs_list = [p["W_o"] for p in parts]

    M_int = M.astype(np.int64)
    C = M_int @ M_int.T
    C_safe = np.maximum(C, 1).astype(np.float64)
    hole_mask = C == 0
    np.fill_diagonal(hole_mask, False)
    hole_frac = float(hole_mask.sum() / max(n * n, 1))

    # Standard baselines (NormZero, NormAvail)
    sum_A = sum(_embed_matrix(parts[v]["A_o"], parts[v]["obs_idx"], n) for v in range(V))
    op_nz = sum_A / float(V)
    op_na = np.where(C > 0, sum_A / C_safe, 0.0)
    op_na = 0.5 * (op_na + op_na.T)
    _, U_nz = eigh_top_k(op_nz, k=K, device=device)
    _, U_na = eigh_top_k(op_na, k=K, device=device)

    out: dict[str, Any] = {
        "meta": {
            "missing_rate": float(1.0 - M.mean()),
            "complete_frac": float(M.all(axis=1).mean()),
            "hole_frac": hole_frac,
        },
        "methods": {},
    }
    out["methods"]["NormZero"] = eval_embedding(U_nz, K, y, M, eval_seeds)
    out["methods"]["NormAvail"] = eval_embedding(U_na, K, y, M, eval_seeds)

    # Faithful Upstream Baselines (P0-3)
    nemo_res = run_nemo_verbatim(W_obs_list, M, K, k_nn=15, device=device)
    out["methods"]["NEMO_Verbatim"] = eval_embedding(nemo_res["U"], K, y, M, eval_seeds)

    ee_knn = run_ee_imvc_kernel(views, W_obs_list, M, K, kernel_mode="knn", is_text=is_text, device=device)
    out["methods"]["EE_IMVC_kNN"] = eval_embedding(ee_knn["U"], K, y, M, eval_seeds)

    if include_heavy_baselines:
        ee_dot = run_ee_imvc_kernel(views, W_obs_list, M, K, kernel_mode="dot", is_text=is_text, device=device)
        out["methods"]["EE_IMVC_Dot"] = eval_embedding(ee_dot["U"], K, y, M, eval_seeds)

        pic_res = run_pic_png_verbatim(views, M, K, k_nn=15, is_text=is_text, device=device)
        out["methods"]["PIC_PNG_Verbatim"] = eval_embedding(pic_res["U"], K, y, M, eval_seeds)

        fimvc_res = run_fimvc_via(views, M, K, n_anchors=min(64, max(K * 3, 20)), is_text=is_text, seed=eval_seeds[0])
        out["methods"]["FIMVC_VIA"] = eval_embedding(fimvc_res["U"], K, y, M, eval_seeds)

    # Patched Ours & Ablations (P0-1 + P1-4)
    ca_km1 = run_debias_imsc_patched(parts, M, K, weight_scheme="uniform", use_step4=False, n_eigs_mode="K-1", device=device)
    db_km1 = run_debias_imsc_patched(parts, M, K, weight_scheme="uniform", use_step4=True, hole_gate_threshold=0.25, n_eigs_mode="K-1", device=device)
    db_sg = run_debias_imsc_patched(parts, M, K, weight_scheme="specgap", use_step4=True, hole_gate_threshold=0.25, n_eigs_mode="K-1", device=device)
    db_er = run_debias_imsc_patched(parts, M, K, weight_scheme="effrank", use_step4=True, hole_gate_threshold=0.25, n_eigs_mode="K-1", device=device)
    db_old_k = run_debias_imsc_patched(parts, M, K, weight_scheme="uniform", use_step4=True, hole_gate_threshold=0.25, n_eigs_mode="K", device=device)

    for name, res, rn in [
        ("CentAvail_Km1", ca_km1, True),
        ("CentAvail_Km1_Raw", ca_km1, False),
        ("DeBias_Uniform_Km1", db_km1, True),
        ("DeBias_Uniform_Km1_Raw", db_km1, False),
        ("DeBias_SpecGap_Km1", db_sg, True),
        ("DeBias_EffRank_Km1", db_er, True),
        ("DeBias_Old_K", db_old_k, True),
    ]:
        ev = eval_embedding(res["U"], K, y, M, eval_seeds, row_normalize=rn)
        ev["step4_activated"] = res["step4_activated"]
        ev["step4_iters"] = res["step4_iters"]
        ev["step4_final_res_inf"] = res["step4_final_res_inf"]
        ev["view_weights"] = res["weights"]
        out["methods"][name] = ev

    return out


def _feature_permutation_counterfactual(
    views: list[np.ndarray],
    M: np.ndarray,
    view_modes: list[str],
    K: int,
    is_text: bool,
    device: Any,
    use_cosine_knn: bool = False,
    perm_seed: int = 999,
) -> dict[str, Any]:
    """P0-2: Label-free feature-permutation counterfactual Delta_MSHI = MSHI_ex(obs) - MSHI_ex(perm)."""
    rng = np.random.default_rng(perm_seed)
    n, V = M.shape
    views_perm = []
    for v in range(V):
        Xv = views[v].copy()
        obs = np.where(M[:, v])[0]
        perm_obs = rng.permutation(obs)
        Xv[obs] = Xv[perm_obs]
        views_perm.append(Xv)

    def _get_mshi_pair(v_list):
        if use_cosine_knn:
            W_o = [build_cosine_knn_affinity(v_list[v][M[:, v]], k_nn=15, device=device) for v in range(V)]
            parts = _parts_from_affinities(W_o, M)
        else:
            parts = _build_all_view_parts(v_list, M, view_modes, is_text=is_text, k_nn=15, device=device)
        sum_A = sum(_embed_matrix(parts[v]["A_o"], parts[v]["obs_idx"], n) for v in range(V))
        _, U_nz = eigh_top_k(sum_A / float(V), k=K, device=device)
        db = run_debias_imsc_patched(parts, M, K, weight_scheme="uniform", use_step4=False, n_eigs_mode="K-1", device=device)
        nz_n = U_nz / np.maximum(np.linalg.norm(U_nz, axis=1, keepdims=True), 1e-12)
        db_n = db["U"] / np.maximum(np.linalg.norm(db["U"], axis=1, keepdims=True), 1e-12)
        return mshi_excess_diagnostic(nz_n, M)["mshi_excess"], mshi_excess_diagnostic(db_n, M)["mshi_excess"]

    nz_obs, db_obs = _get_mshi_pair(views)
    nz_perm, db_perm = _get_mshi_pair(views_perm)
    return {
        "NormZero_mshi_excess_obs": nz_obs,
        "NormZero_mshi_excess_perm": nz_perm,
        "NormZero_delta_mshi": float(nz_obs - nz_perm),
        "DeBias_Km1_mshi_excess_obs": db_obs,
        "DeBias_Km1_mshi_excess_perm": db_perm,
        "DeBias_Km1_delta_mshi": float(db_obs - db_perm),
        "mnar_informative_flag_debias": bool(db_obs - db_perm > 0.03),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default="/root/qll/ar-exp/AR105-08")
    ap.add_argument("--out", type=str, default="/root/qll/ar-exp/AR105-08/results/stage0a_patched.json")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()

    t_start = time.perf_counter()
    hw = enforce_strict_fp32(seed=args.seeds[0], deterministic=True)
    device = get_device(prefer_cuda=True)
    root = Path(args.data_root)
    print(f"[Stage0a-Patched] Device={device} HW={hw}", flush=True)

    # ------------------------------------------------------------------
    # SUITE 1: 3 Official Real Naturally Incomplete Benchmarks + UCI-Heart-4Hospital
    # ------------------------------------------------------------------
    print("\n================ SUITE 1: REAL NATURAL-MISSING BENCHMARKS ================", flush=True)
    suite1_real_natural: dict[str, Any] = {}
    for dname in ("3Sources-Natural", "BBCSport-Natural", "BBC-Natural", "UCI-Heart-4Hospital"):
        ds = load_real_incomplete_dataset(dname, root=root)
        res = _run_all_methods_once(
            ds["views"], ds["M"], ["knn"] * len(ds["views"]), ds["y"], ds["K"],
            ds["is_text"], args.seeds, device, use_cosine_knn=False, include_heavy_baselines=True,
        )
        # Also run SCoGF-Anchor + Pattern-Grouped Anchor on the exact same real mask
        anc = run_pattern_grouped_anchor_debias(
            ds["views"], ds["M"], ["knn"] * len(ds["views"]), ds["K"],
            n_anchors=min(128, max(32, len(ds["y"]) // 8)), is_text=ds["is_text"], seed=args.seeds[0], device=device
        )
        res["methods"]["SCoGF_Anchor"] = eval_embedding(anc["SCoGF_Anchor"]["U"], ds["K"], ds["y"], ds["M"], args.seeds)
        res["methods"]["PatternGrouped_DeBias_Km1"] = eval_embedding(anc["PatternGrouped_DeBias_Km1"]["U"], ds["K"], ds["y"], ds["M"], args.seeds)
        res["counterfactual_delta_mshi"] = _feature_permutation_counterfactual(
            ds["views"], ds["M"], ["knn"] * len(ds["views"]), ds["K"], ds["is_text"], device
        )
        suite1_real_natural[dname] = res
        m = res["methods"]
        print(
            f"  [{dname:20s}] "
            f"EE_Dot={m['EE_IMVC_Dot']['acc_mean']:.3f} EE_kNN={m['EE_IMVC_kNN']['acc_mean']:.3f} "
            f"NEMO={m['NEMO_Verbatim']['acc_mean']:.3f} PIC={m['PIC_PNG_Verbatim']['acc_mean']:.3f} "
            f"NZ={m['NormZero']['acc_mean']:.3f} CA_Km1={m['CentAvail_Km1']['acc_mean']:.3f} "
            f"DB_Uni={m['DeBias_Uniform_Km1']['acc_mean']:.3f} DB_SG={m['DeBias_SpecGap_Km1']['acc_mean']:.3f} "
            f"DB_ER={m['DeBias_EffRank_Km1']['acc_mean']:.3f} (OldK={m['DeBias_Old_K']['acc_mean']:.3f})",
            flush=True,
        )

    # ------------------------------------------------------------------
    # SUITE 2: Real Homogeneous Frozen Multimodal Foundation Views (DINOv2 + CLIP + BGE)
    # ------------------------------------------------------------------
    print("\n================ SUITE 2: REAL HOMOGENEOUS FROZEN MULTIMODAL (DINOv2+CLIP+BGE) ================", flush=True)
    suite2_multimodal: dict[str, Any] = {}
    mm_path = root / "data" / "flowers20_dinov2_clip_bge.npz"
    if mm_path.exists():
        npz = np.load(mm_path)
        mm_views = [npz["dinov2"].astype(np.float32), npz["clip"].astype(np.float32), npz["bge"].astype(np.float32)]
        mm_y = npz["y"].astype(np.int64)
        mm_K = int(len(np.unique(mm_y)))
        mm_n, mm_V = len(mm_y), len(mm_views)
        print(f"  Loaded Flowers20 Multimodal: n={mm_n}, V={mm_V}, K={mm_K}, dims={[v.shape[1] for v in mm_views]}", flush=True)
        mm_protocols = [
            ("Complete_G27", None),
            ("Continuity_r002", 0.002),
            ("MCAR_50", None),
            ("Unbalanced_Views", None),
            ("Cohort_kNN_bridge20", 0.20),
            ("Cohort_kNN_bridge10", 0.10),
            ("Cohort_kNN_bridge05", 0.05),
            ("Class_Corr_MNAR", None),
            ("Class_Corr_MNAR_PureNoise", None),
        ]
        for pname, param in mm_protocols:
            seed_runs = []
            for s in args.seeds[:3]:  # 3 independent mask seeds x 5 kmeans seeds
                if pname == "Continuity_r002":
                    rng_c = np.random.default_rng(s)
                    M = rng_c.random((mm_n, mm_V)) >= float(param)
                    empty = np.where(M.sum(axis=1) == 0)[0]
                    if empty.size:
                        M[empty, 0] = True
                elif pname.startswith("Cohort_kNN_bridge"):
                    M = _make_cohort_bridge_mask(mm_n, mm_V, float(param), seed=s)
                else:
                    M, _ = generate_protocol(pname, mm_n, mm_V, mm_y, seed=s)
                if pname == "Class_Corr_MNAR_PureNoise":
                    rng_n = np.random.default_rng(20000 + s)
                    v_use = [rng_n.standard_normal(v.shape).astype(np.float32) for v in mm_views]
                else:
                    v_use = mm_views
                r_out = _run_all_methods_once(
                    v_use, M, ["knn"] * mm_V, mm_y, mm_K, is_text=False,
                    eval_seeds=args.seeds, device=device, use_cosine_knn=True,
                    include_heavy_baselines=(pname not in ("Continuity_r002",)),
                )
                if s == args.seeds[0] and pname in ("Cohort_kNN_bridge10", "Class_Corr_MNAR", "Class_Corr_MNAR_PureNoise"):
                    r_out["counterfactual_delta_mshi"] = _feature_permutation_counterfactual(
                        v_use, M, ["knn"] * mm_V, mm_K, False, device, use_cosine_knn=True
                    )
                seed_runs.append(r_out)
                if pname == "Complete_G27":
                    break
            # Aggregate across mask seeds
            agg_m: dict[str, Any] = {}
            mnames = list(seed_runs[0]["methods"].keys())
            for mn in mnames:
                agg_m[mn] = {
                    "acc_mean": float(np.mean([sr["methods"][mn]["acc_mean"] for sr in seed_runs])),
                    "nmi_mean": float(np.mean([sr["methods"][mn]["nmi_mean"] for sr in seed_runs])),
                    "mshi_excess_mean": float(np.mean([sr["methods"][mn]["mshi_excess"] for sr in seed_runs])),
                    "mshi_raw_mean": float(np.mean([sr["methods"][mn]["mshi_raw"] for sr in seed_runs])),
                }
            suite2_multimodal[pname] = {
                "hole_frac_mean": float(np.mean([sr["meta"]["hole_frac"] for sr in seed_runs])),
                "methods": agg_m,
                "counterfactual_delta_mshi": seed_runs[0].get("counterfactual_delta_mshi"),
            }
            print(
                f"  [{pname:25s}] hole={suite2_multimodal[pname]['hole_frac_mean']:.3f} | "
                f"NZ={agg_m['NormZero']['acc_mean']:.3f}({agg_m['NormZero']['mshi_excess_mean']:.3f}) "
                f"NEMO={agg_m['NEMO_Verbatim']['acc_mean']:.3f}({agg_m['NEMO_Verbatim']['mshi_excess_mean']:.3f}) "
                f"EEk={agg_m['EE_IMVC_kNN']['acc_mean']:.3f}({agg_m['EE_IMVC_kNN']['mshi_excess_mean']:.3f}) "
                f"CA={agg_m['CentAvail_Km1']['acc_mean']:.3f}({agg_m['CentAvail_Km1']['mshi_excess_mean']:.3f}) "
                f"DB_Uni={agg_m['DeBias_Uniform_Km1']['acc_mean']:.3f} "
                f"DB_SG={agg_m['DeBias_SpecGap_Km1']['acc_mean']:.3f}",
                flush=True,
            )
    else:
        print(f"  [WARN] Multimodal feature file not found at {mm_path}", flush=True)

    # ------------------------------------------------------------------
    # SUITE 3: P0-1 Continuity & Bridge Sweep + P0-2 Counterfactual + Isolated Hetero Stress
    # ------------------------------------------------------------------
    print("\n================ SUITE 3: P0-1 BRIDGE SWEEP & P0-2 COUNTERFACTUAL ================", flush=True)
    suite3_diagnostics: dict[str, Any] = {
        "continuity_r0_to_r002": {},
        "bridge_sweep_homogeneous_knn": {},
        "isolated_hetero_stress_test": {},
        "counterfactual_mnar_vs_ortho": {},
        "g27_finite_sample_null_n200_v20": {},
    }
    # G27 finite-sample null check (n=200, V=20, 50 Monte Carlo draws)
    rng_null = np.random.default_rng(42)
    raw_nulls, ex_nulls = [], []
    for _ in range(50):
        M_n = rng_null.random((200, 20)) >= 0.5
        U_n = rng_null.standard_normal((200, 10))
        d_n = mshi_excess_diagnostic(U_n, M_n)
        raw_nulls.append(d_n["mshi_raw"])
        ex_nulls.append(d_n["mshi_excess"])
    suite3_diagnostics["g27_finite_sample_null_n200_v20"] = {
        "n": 200, "V": 20, "K": 10, "trials": 50,
        "raw_mshi_mean": float(np.mean(raw_nulls)),
        "raw_mshi_std": float(np.std(raw_nulls)),
        "excess_mshi_mean": float(np.mean(ex_nulls)),
        "excess_mshi_std": float(np.std(ex_nulls)),
    }
    print(f"  [G27 Null n=200,V=20] raw_MSHI={np.mean(raw_nulls):.4f} -> MSHI_excess={np.mean(ex_nulls):.4f}", flush=True)

    for dname in ("Handwritten-6V", "Optdigits-4V", "ImageSeg-3V", "Caltech101-7"):
        ds = load_complete_dataset(dname, root=root)
        views, y, K, is_text = ds["views"], ds["y"], ds["K"], ds["is_text"]
        n, V = len(y), len(views)
        # 3a. Continuity r=0.000 vs r=0.002 (K-1 vs old K)
        cont = {}
        for r_val in (0.0, 0.002, 0.01):
            if r_val == 0.0:
                M_c = np.ones((n, V), dtype=bool)
            else:
                rng_c = np.random.default_rng(0)
                M_c = rng_c.random((n, V)) >= r_val
                empty = np.where(M_c.sum(axis=1) == 0)[0]
                if empty.size:
                    M_c[empty, 0] = True
            parts_c = _build_all_view_parts(views, M_c, ["knn"] * V, is_text=is_text, k_nn=15, device=device)
            r_km1 = run_debias_imsc_patched(parts_c, M_c, K, use_step4=True, n_eigs_mode="K-1", device=device)
            r_old = run_debias_imsc_patched(parts_c, M_c, K, use_step4=True, n_eigs_mode="K", device=device)
            cont[f"r={r_val:.3f}"] = {
                "Km1_acc": eval_embedding(r_km1["U"], K, y, M_c, args.seeds)["acc_mean"],
                "OldK_acc": eval_embedding(r_old["U"], K, y, M_c, args.seeds)["acc_mean"],
            }
        suite3_diagnostics["continuity_r0_to_r002"][dname] = cont

        # 3b. Bridge sweep (bridge = 0.05, 0.10, 0.20) on Homogeneous all-kNN (3 mask seeds)
        bsweep = {}
        for bf in (0.05, 0.10, 0.20):
            sruns = []
            for s in args.seeds[:3]:
                Mb = _make_cohort_bridge_mask(n, V, bf, seed=s)
                sruns.append(_run_all_methods_once(
                    views, Mb, ["knn"] * V, y, K, is_text, args.seeds, device, include_heavy_baselines=(bf == 0.10)
                ))
            agg_b = {}
            for mn in sruns[0]["methods"]:
                agg_b[mn] = {
                    "acc_mean": float(np.mean([sr["methods"][mn]["acc_mean"] for sr in sruns])),
                    "mshi_excess_mean": float(np.mean([sr["methods"][mn]["mshi_excess"] for sr in sruns])),
                }
            bsweep[f"bridge_{int(bf*100):02d}pct"] = {
                "hole_frac": float(np.mean([sr["meta"]["hole_frac"] for sr in sruns])),
                "step4_iters_mean": float(np.mean([sr["methods"]["DeBias_Uniform_Km1"]["step4_iters"] for sr in sruns])),
                "step4_res_inf_mean": float(np.mean([sr["methods"]["DeBias_Uniform_Km1"]["step4_final_res_inf"] for sr in sruns])),
                "methods": agg_b,
            }
            print(
                f"  [{dname:14s} br={int(bf*100):02d}% hole={bsweep[f'bridge_{int(bf*100):02d}pct']['hole_frac']:.3f}] "
                f"NEMO={agg_b['NEMO_Verbatim']['acc_mean']:.3f} EEk={agg_b['EE_IMVC_kNN']['acc_mean']:.3f} "
                f"CA_Km1={agg_b['CentAvail_Km1']['acc_mean']:.3f} DB_Km1={agg_b['DeBias_Uniform_Km1']['acc_mean']:.3f} "
                f"DB_SG={agg_b['DeBias_SpecGap_Km1']['acc_mean']:.3f} "
                f"(it={bsweep[f'bridge_{int(bf*100):02d}pct']['step4_iters_mean']:.1f}, res={bsweep[f'bridge_{int(bf*100):02d}pct']['step4_res_inf_mean']:.1e})",
                flush=True,
            )
        suite3_diagnostics["bridge_sweep_homogeneous_knn"][dname] = bsweep

        # 3c. Isolated Hetero_Cohort stress test (NEVER pooled with homogeneous!)
        M_h, vm_h = generate_protocol("Hetero_Cohort", n, V, y, seed=0)
        suite3_diagnostics["isolated_hetero_stress_test"][dname] = _run_all_methods_once(
            views, M_h, vm_h, y, K, is_text, args.seeds, device, include_heavy_baselines=False
        )

        # 3d. P0-2 Counterfactual Delta_MSHI on Handwritten-6V & Optdigits-4V
        if dname in ("Handwritten-6V", "Optdigits-4V"):
            cf_map = {}
            for cname in ("Cohort_kNN_br10", "Hetero_Cohort", "Class_Corr_MNAR", "Class_Corr_MNAR_PureNoise"):
                if cname == "Cohort_kNN_br10":
                    Mc, vmc = _make_cohort_bridge_mask(n, V, 0.10, seed=0), ["knn"] * V
                else:
                    Mc, vmc = generate_protocol(cname, n, V, y, seed=0)
                if cname == "Class_Corr_MNAR_PureNoise":
                    vu = [np.random.default_rng(777).standard_normal(v.shape).astype(np.float32) for v in views]
                else:
                    vu = views
                cf_map[cname] = _feature_permutation_counterfactual(vu, Mc, vmc, K, is_text, device)
            suite3_diagnostics["counterfactual_mnar_vs_ortho"][dname] = cf_map

    # ------------------------------------------------------------------
    # SUITE 4: P1-5 Exact Pattern-Grouped Matrix-Free Anchor Operator (ALOI n=10,800)
    # ------------------------------------------------------------------
    print("\n================ SUITE 4: P1-5 PATTERN-GROUPED ANCHOR (ALOI n=10,800) ================", flush=True)
    suite4_anchor: dict[str, Any] = {}
    # 4a. Machine-precision verification against dense on Handwritten-6V subset (n=1000)
    hw_ds = load_complete_dataset("Handwritten-6V", root=root)
    idx_sub = np.arange(0, 2000, 2)
    M_sub = _make_cohort_bridge_mask(len(idx_sub), 6, 0.10, seed=0)
    anc_chk = run_pattern_grouped_anchor_debias(
        [v[idx_sub] for v in hw_ds["views"]], M_sub, ["knn"] * 6, 10,
        n_anchors=100, is_text=False, seed=0, device=device, verify_dense_on_n_le=1200
    )
    suite4_anchor["dense_equivalence_check_n1000"] = {
        "n": 1000,
        "V": 6,
        "n_patterns_P": anc_chk["PatternGrouped_DeBias_Km1"]["n_patterns_P"],
        "max_perron_residual": anc_chk["PatternGrouped_DeBias_Km1"]["max_perron_residual"],
        "dense_matvec_rel_err": anc_chk["PatternGrouped_DeBias_Km1"]["dense_matvec_rel_err"],
    }
    print(
        f"  [Dense Equivalence n=1000] P={anc_chk['PatternGrouped_DeBias_Km1']['n_patterns_P']} "
        f"matvec_rel_err={anc_chk['PatternGrouped_DeBias_Km1']['dense_matvec_rel_err']:.2e} "
        f"perron_res={anc_chk['PatternGrouped_DeBias_Km1']['max_perron_residual']:.2e}",
        flush=True,
    )

    # 4b. Large-Scale ALOI (n=10,800, V=4, K=100)
    aloi_mat = sio.loadmat(root / "refs" / "Multi-view-datasets" / "ALOI.mat")
    aloi_views = [np.asarray(aloi_mat["X"].flat[v], dtype=np.float32) for v in range(max(aloi_mat["X"].shape))]
    aloi_y = np.asarray(aloi_mat["y"]).ravel().astype(np.int64)
    uniq_a = np.unique(aloi_y)
    aloi_y = np.array([int(np.where(uniq_a == v)[0][0]) for v in aloi_y], dtype=np.int64)
    aloi_n, aloi_V, aloi_K = len(aloi_y), len(aloi_views), len(uniq_a)
    suite4_anchor["ALOI_10800"] = {}
    for reg_a, mode_a in [("Cohort_kNN_br10", ["knn"] * aloi_V), ("Hetero_Cohort", ["rbf", "rbf", "knn", "knn"])]:
        M_a = _make_cohort_bridge_mask(aloi_n, aloi_V, 0.10, seed=0)
        anc_a = run_pattern_grouped_anchor_debias(
            aloi_views, M_a, mode_a, aloi_K, n_anchors=256, k_anchor=10,
            is_text=False, seed=0, device=device, verify_dense_on_n_le=0
        )
        ev_sc = eval_embedding(anc_a["SCoGF_Anchor"]["U"], aloi_K, aloi_y, M_a, seeds=[0, 1, 2], n_init=5)
        ev_pg = eval_embedding(anc_a["PatternGrouped_DeBias_Km1"]["U"], aloi_K, aloi_y, M_a, seeds=[0, 1, 2], n_init=5)
        ev_sc["elapsed_s"] = anc_a["SCoGF_Anchor"]["elapsed_s"]
        ev_pg["elapsed_s"] = anc_a["PatternGrouped_DeBias_Km1"]["elapsed_s"]
        ev_pg["n_patterns_P"] = anc_a["PatternGrouped_DeBias_Km1"]["n_patterns_P"]
        suite4_anchor["ALOI_10800"][reg_a] = {"SCoGF_Anchor": ev_sc, "PatternGrouped_DeBias_Km1": ev_pg}
        print(
            f"  [ALOI n=10800 {reg_a:15s}] "
            f"SCoGF={ev_sc['acc_mean']:.3f}(MSHI_ex={ev_sc['mshi_excess']:.3f}, {ev_sc['elapsed_s']:.2f}s) | "
            f"PG_DeBias={ev_pg['acc_mean']:.3f}(MSHI_ex={ev_pg['mshi_excess']:.3f}, {ev_pg['elapsed_s']:.2f}s, P={ev_pg['n_patterns_P']})",
            flush=True,
        )

    payload = {
        "meta": {
            "experiment": "AR105-08_Stage0a_Patched_Review56",
            "hardware": hw,
            "tensor_ops_dtype": "float32",
            "allow_tf32": False,
            "spectral_eig_dtype": "float64",
            "seeds": args.seeds,
            "total_elapsed_s": time.perf_counter() - t_start,
        },
        "suite1_real_natural_missing": suite1_real_natural,
        "suite2_real_homogeneous_multimodal": suite2_multimodal,
        "suite3_diagnostics": suite3_diagnostics,
        "suite4_pattern_grouped_anchor": suite4_anchor,
    }
    _atomic_write_json(Path(args.out), payload)
    print(f"\n[Stage0a-Patched] DONE in {time.perf_counter() - t_start:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
