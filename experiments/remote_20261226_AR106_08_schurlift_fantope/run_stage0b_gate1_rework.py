#!/usr/bin/env python3
"""
AR106-08 (SchurLift-Fantope) — Gate 1 Round 1 Surgical Rework (A1 + A2 + A3 + A4, <= 1.20 GPUh).

Locked on NVIDIA A100-SXM4-80GB (strict torch.float64, allow_tf32=False).
Freezes part0, part1, stage0b_full, and novelty_audit_log 100% 0-byte untouched;
writes exclusively to results/stage0b_gate1_rework.json.

Blocks:
  R1 (A2 — 100% Zero-Handicap Theorem 1 Binary Verdict):
      SchurLift vs Veto1a_NaiveClip vs Veto1j_AltProj3 with fair_parity=True (identical rnd<=2
      pruning + identical multi-round inexact_active_set=True, plus inexact=False control)
      across RCV1_Raw, RCV1_Corr_OffDiag, PBMC3k_Corr_OffDiag, 20Newsgroups, StdCorr_p4k (3 seeds),
      and LowLam_p2k (3 seeds).
  R2 (A1 — Textbook SVD-Initialized TPower & Multi-Start SVD GPower_L1):
      Re-evaluates OverlappingDistractor (3 seeds) + RCV1_Corr_OffDiag + PBMC3k_Corr_OffDiag
      + RCV1_Raw + PBMC3k_Raw with Truncated-SVD init (Yuan & Zhang 2013; Journee et al. 2010)
      to test whether G24 gains survive zero-degeneracy initialization.
  R3 (A3 — Mathematically Sound Veto-1d Static Safe Screening across ALL 8 Real Datasets):
      Uses exact row-max & Cauchy-Schwarz sound safe rules (zero false pruning, verified via p_obj
      parity) and removes artificial 10k cap — actually runs p=13,845 on 80GB A100 (45s cap).
  R4 (A4 — Clean Peak HBM StdCorr p=2k..8k + Same-Algorithm inexact=True GPU vs 32-Core CPU):
      Clean reset_peak_memory_stats() per arm + 0-GPUh --cpu-only pass (180s cap) for converged
      same-algorithm GPU vs 32-core Xeon CPU speedup.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
try:
    from experiments.common import tier1_harness  # noqa: F401
except Exception:
    tier1_harness = None

from schurlift_core import (
    run_gpower_l1_svd_multistart,
    run_tpower_svd_multistart,
    run_tpower_union_matched_svd,
    solve_fantope_matrix_free,
    solve_static_safe_screening_sound,
    sync_device,
)


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if tier1_harness is not None and hasattr(tier1_harness, "write_json_atomic"):
        tier1_harness.write_json_atomic(path, payload)
    else:
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)


def clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def peak_mb(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize()
        return float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
    return 0.0


def subspace_frob_err(Q_est: torch.Tensor, U_true: torch.Tensor) -> float:
    if Q_est.numel() == 0:
        return math.sqrt(2.0 * U_true.shape[1])
    QtU = Q_est.T @ U_true
    sq = max(0.0, float(Q_est.shape[1] + U_true.shape[1]) - 2.0 * float((QtU * QtU).sum().item()))
    return math.sqrt(sq)


def compute_fantope_subspace(
    A: torch.Tensor, S_idx: torch.Tensor, X_SS: torch.Tensor, k: int
) -> Tuple[dict, torch.Tensor]:
    p = A.shape[1]
    device = A.device
    if S_idx is None or X_SS is None or S_idx.numel() == 0 or X_SS.shape[0] != S_idx.numel():
        return {"raw_fantope_var": 0.0, "subspace_adj_var": 0.0, "union_support": 0}, torch.zeros((p, 0), dtype=torch.float64, device=device)
    A_S = A[:, S_idx]
    Sig_SS = 0.5 * (A_S.T @ A_S + (A_S.T @ A_S).T)
    raw_var = float((Sig_SS * X_SS).sum().item())
    _, evecs_X = torch.linalg.eigh(0.5 * (X_SS + X_SS.T))
    k_eff = min(k, evecs_X.shape[1])
    V_S = evecs_X[:, -k_eff:]
    AV = A_S @ V_S
    subspace_var = float((AV * AV).sum().item())
    s_supp = int((X_SS.diagonal() > 1e-5).sum().item())
    Q_full = torch.zeros((p, k_eff), dtype=torch.float64, device=device)
    Q_full[S_idx, :] = V_S
    return {"raw_fantope_var": raw_var, "subspace_adj_var": subspace_var, "union_support": s_supp}, Q_full


def mean_std(vals: List[float]) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()) if arr.size else float("nan"),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "min": float(arr.min()) if arr.size else float("nan"),
        "max": float(arr.max()) if arr.size else float("nan"),
    }


def make_highdim_spiked(
    p: int, N: int, k: int = 3, support_per_factor: int = 12,
    standardized_corr: bool = False, seed: int = 101,
    signal_scale: float = 16.0, bg_rank: int = 0, bg_scale: float = 1.5,
    lam_override: Optional[float] = None,
) -> Tuple[np.ndarray, float, bool]:
    rng = np.random.default_rng(seed)
    U = np.zeros((p, k), dtype=np.float64)
    stride = max(4, support_per_factor - 2)
    for r in range(k):
        idx = np.arange(r * stride, min(p, r * stride + support_per_factor))
        v = rng.normal(size=len(idx))
        v /= max(np.linalg.norm(v), 1e-12)
        U[idx, r] = v
    U, _ = np.linalg.qr(U)
    eigs = np.linspace(signal_scale, signal_scale * 0.65, k)
    Z = rng.normal(size=(N, k)) * np.sqrt(eigs)
    E = rng.normal(size=(N, p))
    if bg_rank > 0:
        B_u = rng.normal(size=(p, bg_rank)) / math.sqrt(p)
        Z_b = rng.normal(size=(N, bg_rank)) * bg_scale
        X = Z @ U.T + Z_b @ B_u.T + E
    else:
        X = Z @ U.T + E
    A = X / math.sqrt(N)
    if standardized_corr:
        A = A / np.maximum(np.linalg.norm(A, axis=0, keepdims=True), 1e-12)
        lam = lam_override if lam_override is not None else (0.25 if p <= 4000 else 0.28)
        return A, lam, True
    lam = lam_override if lam_override is not None else (0.45 if p <= 4000 else (0.50 if p <= 16000 else 0.55))
    return A, lam, False


def make_overlapping_distractor_benchmark(
    p: int = 2000, N: int = 600, k: int = 3, seed: int = 101
) -> Tuple[np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(seed)
    U_raw = np.zeros((p, k), dtype=np.float64)
    blocks = [np.arange(0, 18), np.arange(12, 30), np.arange(24, 42)]
    for r, idx in enumerate(blocks):
        v = rng.normal(size=len(idx))
        v = np.sign(v) * (0.6 + 0.4 * np.abs(v))
        v /= np.linalg.norm(v)
        U_raw[idx, r] = v
    U_true, _ = np.linalg.qr(U_raw)
    C_f = np.array([[1.0, 0.55, 0.35], [0.55, 1.0, 0.55], [0.35, 0.55, 1.0]], dtype=np.float64)
    L_f = np.linalg.cholesky(C_f)
    scales = np.sqrt(np.array([10.5, 9.0, 7.5], dtype=np.float64))
    Z_sig = (rng.normal(size=(N, k)) @ L_f.T) * scales
    d_idx = np.arange(100, 350)
    u_dist = rng.normal(size=(len(d_idx), 2))
    u_dist, _ = np.linalg.qr(u_dist)
    z_dist = rng.normal(size=(N, 2)) * np.sqrt(np.array([13.0, 11.5]))
    X = Z_sig @ U_true.T + rng.normal(size=(N, p))
    X[:, d_idx] += z_dist @ u_dist.T
    A = X / math.sqrt(N)
    A = A / np.maximum(np.linalg.norm(A, axis=0, keepdims=True), 1e-12)
    return A, U_true, 0.22


def load_real_dataset_dict(data_dir: Path) -> Dict[str, Tuple[np.ndarray, bool, str]]:
    """Load all 8 public real datasets cleanly into dict[name] = (A_np, off_diag_only, desc)."""
    out: Dict[str, Tuple[np.ndarray, bool, str]] = {}

    # 1. RCV1 Raw & Corr_OffDiag
    try:
        from sklearn.datasets import fetch_rcv1
        rcv = fetch_rcv1(subset="train", data_home=str(data_dir))
        X = rcv.data[:2000].toarray().astype(np.float64)
        X = X - X.mean(axis=0, keepdims=True)
        col_var = (X * X).sum(axis=0) / X.shape[0]
        ref_var = float(np.mean(col_var[col_var > 0]))
        A_raw = X / math.sqrt(X.shape[0] * max(ref_var, 1e-12))
        out["RCV1_p47k_N2000_Raw"] = (A_raw, False, "sklearn RCV1 train[:2000] (N=2000, p=47,236)")
        X_nz = X[:, col_var > 1e-12]
        A_corr = X_nz / np.maximum(np.linalg.norm(X_nz, axis=0, keepdims=True), 1e-12)
        out["RCV1_p13845_N2000_Corr_OffDiag"] = (A_corr, True, f"RCV1 nonzero cols unit-var off_diag (N=2000, p={A_corr.shape[1]})")
    except Exception as e:
        print(f"  [WARN] RCV1 load failed: {e}", flush=True)

    # 2. PBMC3k Raw & Corr_OffDiag
    try:
        pbmc_mtx = data_dir / "pbmc3k" / "filtered_gene_bc_matrices" / "hg19" / "matrix.mtx"
        pbmc_tgz = data_dir / "pbmc3k.tar.gz"
        if not pbmc_mtx.exists() and pbmc_tgz.exists():
            import tarfile
            with tarfile.open(pbmc_tgz) as tf:
                tf.extractall(data_dir / "pbmc3k")
        if pbmc_mtx.exists():
            from scipy.io import mmread
            mat = mmread(str(pbmc_mtx)).tocsc().T
            gene_counts = np.asarray((mat > 0).sum(axis=0)).ravel()
            mat = mat[:, gene_counts >= 3].astype(np.float64)
            cell_sums = np.asarray(mat.sum(axis=1)).ravel()
            mat = sp.diags(1e4 / np.maximum(cell_sums, 1.0)) @ mat
            mat.data = np.log1p(mat.data)
            X = mat.toarray()
            X = X - X.mean(axis=0, keepdims=True)
            col_var = (X * X).sum(axis=0) / X.shape[0]
            A_raw = X / math.sqrt(X.shape[0] * max(float(col_var.mean()), 1e-12))
            out["PBMC3k_p13714_Raw"] = (A_raw, False, f"10x PBMC3k Raw (N={A_raw.shape[0]}, p={A_raw.shape[1]})")
            A_corr = X / np.maximum(np.linalg.norm(X, axis=0, keepdims=True), 1e-12)
            out["PBMC3k_p13714_Corr_OffDiag"] = (A_corr, True, f"10x PBMC3k Corr OffDiag (N={A_corr.shape[0]}, p={A_corr.shape[1]})")
    except Exception as e:
        print(f"  [WARN] PBMC3k load failed: {e}", flush=True)

    # 3. Gisette
    try:
        gis_bz2 = data_dir / "uci" / "gisette_scale.bz2"
        from sklearn.datasets import load_svmlight_file
        X_sp, _ = load_svmlight_file(str(gis_bz2), n_features=5000)
        X = X_sp[:2000].toarray().astype(np.float64)
        X = X - X.mean(axis=0, keepdims=True)
        col_var = (X * X).sum(axis=0) / X.shape[0]
        A_g = X / math.sqrt(X.shape[0] * max(float(col_var[col_var > 0].mean()), 1e-12))
        out["Gisette_p5000_N1000_Raw"] = (A_g, False, f"LIBSVM Gisette (N={A_g.shape[0]}, p={A_g.shape[1]})")
    except Exception as e:
        print(f"  [WARN] Gisette load failed: {e}", flush=True)

    # 4. Arcene
    try:
        from sklearn.datasets import fetch_openml
        ds = fetch_openml(data_id=41157, as_frame=False, data_home=str(data_dir), parser="liac-arff")
        X = np.asarray(ds.data, dtype=np.float64)
        X = X - X.mean(axis=0, keepdims=True)
        col_var = (X * X).sum(axis=0) / X.shape[0]
        A_a = X / math.sqrt(X.shape[0] * max(float(col_var.mean()), 1e-12))
        out["Arcene_p10k_N100_Calibrated"] = (A_a, False, "OpenML-41157 Arcene (N=100, p=10,000)")
    except Exception as e:
        print(f"  [WARN] Arcene load failed: {e}", flush=True)

    # 5. Dorothea
    try:
        dor_tr = data_dir / "uci" / "dorothea_train.data"
        dor_va = data_dir / "uci" / "dorothea_valid.data"
        rows_idx, cols_idx = [], []
        n_rows = 0
        for fp in ([dor_tr, dor_va] if dor_va.exists() else [dor_tr]):
            with open(fp, "r", encoding="utf-8") as fh:
                for line in fh:
                    toks = line.strip().split()
                    if not toks:
                        continue
                    for tok in toks:
                        c = int(tok) - 1
                        if 0 <= c < 100000:
                            rows_idx.append(n_rows)
                            cols_idx.append(c)
                    n_rows += 1
        X = sp.csr_matrix((np.ones(len(rows_idx), dtype=np.float64), (rows_idx, cols_idx)), shape=(n_rows, 100000)).toarray()
        X = X - X.mean(axis=0, keepdims=True)
        col_var = (X * X).sum(axis=0) / X.shape[0]
        A_d = X / math.sqrt(X.shape[0] * max(float(col_var[col_var > 0].mean()), 1e-12))
        out["Dorothea_p100000_N1150_Raw"] = (A_d, False, f"UCI-169 Dorothea (N={A_d.shape[0]}, p={A_d.shape[1]})")
    except Exception as e:
        print(f"  [WARN] Dorothea load failed: {e}", flush=True)

    # 6. 20Newsgroups
    try:
        from sklearn.datasets import fetch_20newsgroups_vectorized
        ng = fetch_20newsgroups_vectorized(subset="train", data_home=str(data_dir))
        X = ng.data[:2000].toarray().astype(np.float64)
        X = X - X.mean(axis=0, keepdims=True)
        col_var = (X * X).sum(axis=0) / X.shape[0]
        A_ng = X / math.sqrt(X.shape[0] * max(float(col_var[col_var > 0].mean()), 1e-12))
        out["20Newsgroups_p130107_N2000_Raw"] = (A_ng, False, f"sklearn 20Newsgroups[:2000] (N=2000, p={A_ng.shape[1]})")
    except Exception as e:
        print(f"  [WARN] 20Newsgroups load failed: {e}", flush=True)

    return out


# ---------------------------------------------------------------------------
# Block R1 (A2): 100% Zero-Handicap Theorem 1 Binary Verdict
# ---------------------------------------------------------------------------

def run_block_r1_a2_theorem1_fair(
    device: torch.device, real_dict: Dict[str, Tuple[np.ndarray, bool, str]],
    save_cb, existing: Optional[dict] = None,
) -> dict:
    print("\n=== BLOCK R1 (A2): 100% Zero-Handicap Theorem 1 Parity (SchurLift vs NaiveClip vs AltProj3) ===", flush=True)
    rows = list(existing.get("rows", [])) if existing else []
    done_keys = {r["case_key"] for r in rows}

    def _run_3arms(
        case_key: str, A_gpu: torch.Tensor, k: int, lam: float, off_diag: bool,
        inexact: bool, max_rds: int, add_r: int, wall_cap: float,
    ) -> dict:
        p = A_gpu.shape[1]
        arms = {}
        for label, lm in [
            ("SchurLift_SSN", "schurlift"),
            ("Veto1a_NaiveClip_Fair", "naive_clip"),
            ("Veto1j_AltProj3_Fair", "veto1j_altproj3"),
        ]:
            clear_cuda()
            r = solve_fantope_matrix_free(
                A=A_gpu, k=k, lam=lam, off_diag_only=off_diag, tol=1e-6,
                inner_solver="hybrid", lift_method=lm,
                inexact_active_set=inexact, fair_parity=True,
                init_size=min(p, 64), add_per_round=add_r, max_rounds=max_rds,
                tile_size=4096, max_nnz=45_000_000, use_zero_lanczos=True,
                inner_cpu_offload_threshold=0, inner_wall_limit_s=15.0,
                total_wall_limit_s=wall_cap,
            )
            mb = peak_mb(device)
            arms[label] = {
                "total_s": r["total_s"], "t_inner_s": r["t_inner_s"], "t_lift_s": r["t_lift_s"],
                "t_extract_s": r["t_extract_s"], "t_lanczos_s": r["t_lanczos_s"],
                "rel_gap": r["rel_gap"], "p_obj": r["p_obj"], "d_obj_cert": r["d_obj_cert"],
                "converged": r["converged"], "timed_out": bool(r.get("timed_out", False)),
                "weak_duality_ok": r["weak_duality_ok"], "cert_tier": r["cert_tier"],
                "s_support": r["s_support"], "s_final": r["s_final"], "rounds": r["rounds"],
                "peak_gpu_mb": mb,
            }
        t_sl = max(arms["SchurLift_SSN"]["total_s"], 1e-6)
        row = {
            "case_key": case_key, "p": p, "N": int(A_gpu.shape[0]), "k": k, "lam": lam,
            "off_diag_only": off_diag, "inexact_active_set": inexact, "fair_parity": True,
            "arms": arms,
            "speedup_vs_naive_fair": arms["Veto1a_NaiveClip_Fair"]["total_s"] / t_sl,
            "speedup_vs_altproj3_fair": arms["Veto1j_AltProj3_Fair"]["total_s"] / t_sl,
            "s_final_ratio_naive_over_sl": arms["Veto1a_NaiveClip_Fair"]["s_final"] / max(1, arms["SchurLift_SSN"]["s_final"]),
            "s_final_ratio_alt3_over_sl": arms["Veto1j_AltProj3_Fair"]["s_final"] / max(1, arms["SchurLift_SSN"]["s_final"]),
        }
        sl = arms["SchurLift_SSN"]
        nv = arms["Veto1a_NaiveClip_Fair"]
        ap = arms["Veto1j_AltProj3_Fair"]
        print(
            f"  [R1 {case_key}] SL={sl['total_s']:.2f}s(c={sl['converged']},sf={sl['s_final']},r={sl['rounds']},g={sl['rel_gap']:.1e}) | "
            f"NaiveFair={nv['total_s']:.2f}s(c={nv['converged']},sf={nv['s_final']},r={nv['rounds']},g={nv['rel_gap']:.1e})[{row['speedup_vs_naive_fair']:.2f}x] | "
            f"Alt3Fair={ap['total_s']:.2f}s(c={ap['converged']},sf={ap['s_final']},r={ap['rounds']},g={ap['rel_gap']:.1e})[{row['speedup_vs_altproj3_fair']:.2f}x]",
            flush=True,
        )
        return row

    # Real datasets multi-lambda parity tests (inexact=True + exact=False controls on key RCV1)
    real_cases = [
        ("RCV1_p47k_N2000_Raw", 5.0, True, 16, 24, 50.0),
        ("RCV1_p47k_N2000_Raw", 3.0, True, 16, 24, 50.0),
        ("RCV1_p47k_N2000_Raw", 1.8, True, 16, 24, 50.0),
        ("RCV1_p47k_N2000_Raw", 1.8, False, 16, 24, 50.0),
        ("RCV1_p13845_N2000_Corr_OffDiag", 0.75, True, 30, 64, 55.0),
        ("RCV1_p13845_N2000_Corr_OffDiag", 0.75, False, 30, 64, 55.0),
        ("RCV1_p13845_N2000_Corr_OffDiag", 0.55, True, 30, 64, 65.0),
        ("RCV1_p13845_N2000_Corr_OffDiag", 0.45, True, 30, 64, 65.0),
        ("PBMC3k_p13714_Corr_OffDiag", 0.55, True, 20, 32, 60.0),
        ("PBMC3k_p13714_Corr_OffDiag", 0.45, True, 22, 32, 65.0),
        ("20Newsgroups_p130107_N2000_Raw", 25.0, True, 18, 32, 75.0),
        ("20Newsgroups_p130107_N2000_Raw", 12.0, True, 18, 32, 75.0),
    ]
    for ds_name, lam, inex, max_rds, add_r, wcap in real_cases:
        if ds_name not in real_dict:
            continue
        ck = f"{ds_name}_lam{lam}_{'inex' if inex else 'exact'}"
        if ck in done_keys:
            print(f"  [RESUME skip R1 {ck}]", flush=True)
            continue
        A_np, off_diag, _ = real_dict[ds_name]
        A_gpu = torch.tensor(A_np, dtype=torch.float64, device=device)
        row = _run_3arms(ck, A_gpu, 3, lam, off_diag, inex, max_rds, add_r, wcap)
        rows.append(row)
        del A_gpu
        clear_cuda()
        save_cb({"rows": rows})

    # Synthetic LowLam & StdCorr stress tests (3 seeds)
    for seed in [101, 102, 103]:
        for name_s, p_s, std_c, lam_ov in [
            ("StdCorr_OffDiag_p4k", 4000, True, 0.25),
            ("LowLam_DenseBg_p2k", 2000, False, 0.30),
        ]:
            ck = f"{name_s}_s{seed}_inex"
            if ck in done_keys:
                continue
            A_np, lam, off_diag = make_highdim_spiked(
                p_s, 600, 3, support_per_factor=14, standardized_corr=std_c, seed=seed,
                signal_scale=18.0 if std_c else 14.0, bg_rank=0 if std_c else 6,
                lam_override=lam_ov,
            )
            A_gpu = torch.tensor(A_np, dtype=torch.float64, device=device)
            row = _run_3arms(ck, A_gpu, 3, lam, off_diag, True, 18, 24, 35.0)
            rows.append(row)
            del A_gpu
            clear_cuda()
            save_cb({"rows": rows})

    # Summarize Theorem 1 binary verdict objectively
    real_inex = [r for r in rows if r["inexact_active_set"] and not r["case_key"].startswith(("StdCorr_", "LowLam_"))]
    n_sl_conv = sum(1 for r in real_inex if r["arms"]["SchurLift_SSN"]["converged"])
    n_nv_conv = sum(1 for r in real_inex if r["arms"]["Veto1a_NaiveClip_Fair"]["converged"])
    n_ap_conv = sum(1 for r in real_inex if r["arms"]["Veto1j_AltProj3_Fair"]["converged"])
    summary = {
        "n_real_inexact_cases": len(real_inex),
        "n_converged_schurlift": n_sl_conv,
        "n_converged_naive_fair": n_nv_conv,
        "n_converged_altproj3_fair": n_ap_conv,
        "speedup_vs_naive_fair_real": mean_std([r["speedup_vs_naive_fair"] for r in real_inex]),
        "speedup_vs_altproj3_fair_real": mean_std([r["speedup_vs_altproj3_fair"] for r in real_inex]),
        "s_final_bloat_naive_over_sl_real": mean_std([r["s_final_ratio_naive_over_sl"] for r in real_inex]),
        "s_final_bloat_alt3_over_sl_real": mean_std([r["s_final_ratio_alt3_over_sl"] for r in real_inex]),
    }
    print(f"  [R1 SUMMARY] real conv: SL={n_sl_conv}/{len(real_inex)}, NaiveFair={n_nv_conv}/{len(real_inex)}, Alt3Fair={n_ap_conv}/{len(real_inex)} | "
          f"mean speedup vs NaiveFair={summary['speedup_vs_naive_fair_real']['mean']:.2f}x, vs Alt3Fair={summary['speedup_vs_altproj3_fair_real']['mean']:.2f}x", flush=True)
    return {"rows": rows, "summary": summary}


# ---------------------------------------------------------------------------
# Block R2 (A1): Textbook SVD-Initialized TPower & Multi-Start SVD GPower_L1
# ---------------------------------------------------------------------------

def run_gpower_svd_matched(
    A: torch.Tensor, k: int, target_union: int, pca_var_k: float,
    U_true: Optional[torch.Tensor] = None, n_grid: int = 12,
) -> dict:
    g_max = float(torch.linalg.norm(A, dim=0).max().item())
    # Also include leading singular value scale for standardized correlation matrices
    fracs = np.geomspace(0.03, 0.70, n_grid).tolist()
    grid_rows = []
    best_le = None
    best_ge = None
    for frac in fracs:
        gp = run_gpower_l1_svd_multistart(A, k=k, gamma=g_max * frac, n_restarts=5, return_V=(U_true is not None))
        Q_gp = gp.pop("_Q", None)
        gp.pop("_V", None)
        gp["pct_of_pca"] = 100.0 * gp["adj_var"] / max(pca_var_k, 1e-12)
        if U_true is not None and Q_gp is not None:
            gp["subspace_err"] = subspace_frob_err(Q_gp, U_true)
        grid_rows.append(gp)
        if gp["union_support"] <= target_union and gp["union_support"] >= k:
            if best_le is None or gp["adj_var"] > best_le["adj_var"]:
                best_le = gp
        if gp["union_support"] >= target_union:
            if best_ge is None or gp["union_support"] < best_ge["union_support"] or (
                gp["union_support"] == best_ge["union_support"] and gp["adj_var"] > best_ge["adj_var"]
            ):
                best_ge = gp
    if best_le is None:
        non_empty = [r for r in grid_rows if r["union_support"] > 0]
        best_le = min(non_empty, key=lambda r: abs(r["union_support"] - target_union)) if non_empty else grid_rows[0]
    if best_ge is None:
        best_ge = max(grid_rows, key=lambda r: r["adj_var"])
    return {"matched_le": best_le, "matched_ge": best_ge}


def run_block_r2_a1_svd_steelmen(
    device: torch.device, real_dict: Dict[str, Tuple[np.ndarray, bool, str]],
    save_cb, existing: Optional[dict] = None,
) -> dict:
    print("\n=== BLOCK R2 (A1): Textbook SVD-Init TPower & Multi-Start SVD GPower_L1 Re-Verification ===", flush=True)
    s2_rows = list(existing.get("overlapping_distractor_3seed", [])) if existing else []
    real_rows = list(existing.get("real_datasets_svd_steelmen", [])) if existing else []
    done_s2 = {r["seed"] for r in s2_rows}
    done_real = {(r["dataset"], r["lam"]) for r in real_rows}

    # 1. Re-run OverlappingDistractor (3 seeds) with textbook SVD-initialized TPower & GPower_L1
    for seed in [101, 102, 103]:
        if seed in done_s2:
            continue
        A_np, U_true_np, lam = make_overlapping_distractor_benchmark(p=2000, N=600, k=3, seed=seed)
        A_gpu = torch.tensor(A_np, dtype=torch.float64, device=device)
        U_true = torch.tensor(U_true_np, dtype=torch.float64, device=device)
        k = 3
        G_N = A_gpu @ A_gpu.T
        ev_pca, evec_N = torch.linalg.eigh(0.5 * (G_N + G_N.T))
        pca_var_k = float(ev_pca[-k:].sum().item())
        Q_pca, _ = torch.linalg.qr(A_gpu.T @ evec_N[:, -k:], mode="reduced")
        err_pca = subspace_frob_err(Q_pca, U_true)

        clear_cuda()
        r_f = solve_fantope_matrix_free(
            A=A_gpu, k=k, lam=lam, off_diag_only=True, tol=1e-6,
            inner_solver="hybrid", lift_method="schurlift", inexact_active_set=True, fair_parity=True,
            init_size=64, add_per_round=24, max_rounds=16, tile_size=2048,
            inner_wall_limit_s=15.0, total_wall_limit_s=45.0,
        )
        f_var, Q_f = compute_fantope_subspace(A_gpu, r_f["S_idx"], r_f["X_SS"], k)
        err_f = subspace_frob_err(Q_f, U_true)
        target_u = max(k, f_var["union_support"])

        tp_um = run_tpower_union_matched_svd(A_gpu, k=k, target_union=target_u, n_restarts=5, return_V=True)
        err_tp_um = subspace_frob_err(tp_um.pop("_Q"), U_true); tp_um.pop("_V", None)
        tp_um["pct_of_pca"] = 100.0 * tp_um["adj_var"] / max(pca_var_k, 1e-12)
        tp_um["subspace_err"] = err_tp_um

        tp_pc = run_tpower_svd_multistart(A_gpu, k=k, card=max(1, target_u // k), n_restarts=5, return_V=True)
        err_tp_pc = subspace_frob_err(tp_pc.pop("_Q"), U_true); tp_pc.pop("_V", None)
        tp_pc["method"] = "TPower_PerComp_SVD_Best5"
        tp_pc["pct_of_pca"] = 100.0 * tp_pc["adj_var"] / max(pca_var_k, 1e-12)
        tp_pc["subspace_err"] = err_tp_pc

        gp_m = run_gpower_svd_matched(A_gpu, k=k, target_union=target_u, pca_var_k=pca_var_k, U_true=U_true, n_grid=14)

        row = {
            "seed": seed, "true_union_support": 42, "pca_top_k_var": pca_var_k,
            "dense_pca": {"subspace_err": err_pca, "pct_of_pca": 100.0, "union_support": 2000},
            "ours_fantope": {
                "subspace_err": err_f, "pct_of_pca": 100.0 * f_var["subspace_adj_var"] / max(pca_var_k, 1e-12),
                "union_support": target_u, "rel_gap": r_f["rel_gap"], "converged": r_f["converged"],
                "weak_duality_ok": r_f["weak_duality_ok"],
            },
            "tpower_um_svd_best5": tp_um,
            "tpower_pc_svd_best5": tp_pc,
            "gpower_svd_matched": gp_m,
            "err_reduction_vs_tpower_um_svd_pct": 100.0 * (err_tp_um - err_f) / max(err_tp_um, 1e-12),
            "err_reduction_vs_gpower_ge_svd_pct": 100.0 * (gp_m["matched_ge"]["subspace_err"] - err_f) / max(gp_m["matched_ge"]["subspace_err"], 1e-12),
        }
        s2_rows.append(row)
        print(
            f"  [R2-Synth s={seed}] SubspaceErr: Ours={err_f:.3f}(u={target_u}) | "
            f"TP-UM-SVD={err_tp_um:.3f}(u={tp_um['union_support']},init={tp_um['winning_init']}) | "
            f"TP-PC-SVD={err_tp_pc:.3f}(u={tp_pc['union_support']}) | "
            f"GP-GE-SVD={gp_m['matched_ge']['subspace_err']:.3f}(u={gp_m['matched_ge']['union_support']},init={gp_m['matched_ge']['winning_init']}) | "
            f"DensePCA={err_pca:.3f} | Reduc vs TP-UM={row['err_reduction_vs_tpower_um_svd_pct']:+.1f}%",
            flush=True,
        )
        del A_gpu, U_true
        clear_cuda()
        save_cb({"overlapping_distractor_3seed": s2_rows, "real_datasets_svd_steelmen": real_rows})

    # 2. Re-run RCV1_Corr_OffDiag, PBMC3k_Corr_OffDiag, RCV1_Raw, PBMC3k_Raw with SVD-init steelmen
    real_specs = [
        ("RCV1_p13845_N2000_Corr_OffDiag", [0.75, 0.55, 0.45], 30, 64),
        ("PBMC3k_p13714_Corr_OffDiag", [0.55, 0.45], 22, 32),
        ("RCV1_p47k_N2000_Raw", [5.0, 3.0, 1.8], 16, 24),
        ("PBMC3k_p13714_Raw", [9.5, 5.5, 2.9], 18, 24),
    ]
    for ds_name, lams, max_rds, add_r in real_specs:
        if ds_name not in real_dict:
            continue
        A_np, off_diag, _ = real_dict[ds_name]
        A_gpu = torch.tensor(A_np, dtype=torch.float64, device=device)
        k = 3
        G_N = A_gpu @ A_gpu.T
        ev_pca = torch.linalg.eigvalsh(0.5 * (G_N + G_N.T))
        pca_var_k = float(ev_pca[-k:].sum().item())
        for lam in lams:
            if (ds_name, lam) in done_real:
                continue
            clear_cuda()
            r_f = solve_fantope_matrix_free(
                A=A_gpu, k=k, lam=lam, off_diag_only=off_diag, tol=1e-6,
                inner_solver="hybrid", lift_method="schurlift", inexact_active_set=True, fair_parity=True,
                init_size=min(A_gpu.shape[1], 64), add_per_round=add_r, max_rounds=max_rds,
                tile_size=4096, max_nnz=45_000_000, use_zero_lanczos=True,
                inner_wall_limit_s=20.0, total_wall_limit_s=65.0,
            )
            f_var, _ = compute_fantope_subspace(A_gpu, r_f["S_idx"], r_f["X_SS"], k)
            pct_f = 100.0 * f_var["subspace_adj_var"] / max(pca_var_k, 1e-12)
            target_u = max(k, f_var["union_support"])

            tp_um = run_tpower_union_matched_svd(A_gpu, k=k, target_union=target_u, n_restarts=5)
            tp_um["pct_of_pca"] = 100.0 * tp_um["adj_var"] / max(pca_var_k, 1e-12)
            tp_pc = run_tpower_svd_multistart(A_gpu, k=k, card=min(A_gpu.shape[1], max(1, target_u // k)), n_restarts=5)
            tp_pc["method"] = "TPower_PerComp_SVD_Best5"
            tp_pc["pct_of_pca"] = 100.0 * tp_pc["adj_var"] / max(pca_var_k, 1e-12)
            gp_m = run_gpower_svd_matched(A_gpu, k=k, target_union=target_u, pca_var_k=pca_var_k, n_grid=12)

            rr = {
                "dataset": ds_name, "lam": lam, "off_diag_only": off_diag,
                "ours_union_support": target_u, "ours_pct_of_pca": pct_f,
                "ours_rel_gap": r_f["rel_gap"], "ours_converged": r_f["converged"],
                "ours_weak_duality_ok": r_f["weak_duality_ok"],
                "tpower_um_svd_best5": tp_um, "tpower_pc_svd_best5": tp_pc,
                "gpower_svd_matched": gp_m,
                "delta_vs_tp_um_svd_pp": pct_f - tp_um["pct_of_pca"],
                "delta_vs_gp_ge_svd_pp": pct_f - gp_m["matched_ge"]["pct_of_pca"],
            }
            real_rows.append(rr)
            print(
                f"  [R2-Real {ds_name} lam={lam}] Ours={pct_f:.2f}%(u={target_u},g={r_f['rel_gap']:.1e}) | "
                f"TP-UM-SVD={tp_um['pct_of_pca']:.2f}%(u={tp_um['union_support']},init={tp_um['winning_init']}) [{rr['delta_vs_tp_um_svd_pp']:+.2f}pp] | "
                f"TP-PC-SVD={tp_pc['pct_of_pca']:.2f}%(u={tp_pc['union_support']}) | "
                f"GP-GE-SVD={gp_m['matched_ge']['pct_of_pca']:.2f}%(u={gp_m['matched_ge']['union_support']},init={gp_m['matched_ge']['winning_init']})",
                flush=True,
            )
            save_cb({"overlapping_distractor_3seed": s2_rows, "real_datasets_svd_steelmen": real_rows})
        del A_gpu
        clear_cuda()

    s2_summary = {
        "ours_subspace_err": mean_std([r["ours_fantope"]["subspace_err"] for r in s2_rows]),
        "tpower_um_svd_subspace_err": mean_std([r["tpower_um_svd_best5"]["subspace_err"] for r in s2_rows]),
        "tpower_pc_svd_subspace_err": mean_std([r["tpower_pc_svd_best5"]["subspace_err"] for r in s2_rows]),
        "gpower_ge_svd_subspace_err": mean_std([r["gpower_svd_matched"]["matched_ge"]["subspace_err"] for r in s2_rows]),
        "dense_pca_subspace_err": mean_std([r["dense_pca"]["subspace_err"] for r in s2_rows]),
        "err_reduction_vs_tpower_um_svd_pct": mean_std([r["err_reduction_vs_tpower_um_svd_pct"] for r in s2_rows]),
        "err_reduction_vs_gpower_ge_svd_pct": mean_std([r["err_reduction_vs_gpower_ge_svd_pct"] for r in s2_rows]),
    }
    return {
        "overlapping_distractor_3seed": s2_rows,
        "overlapping_distractor_summary_3seed": s2_summary,
        "real_datasets_svd_steelmen": real_rows,
    }


# ---------------------------------------------------------------------------
# Block R3 (A3): Mathematically Sound Veto-1d across ALL 8 Real Datasets
# ---------------------------------------------------------------------------

def run_block_r3_a3_sound_veto1d_all8(
    device: torch.device, real_dict: Dict[str, Tuple[np.ndarray, bool, str]],
    save_cb, existing: Optional[dict] = None,
) -> dict:
    print("\n=== BLOCK R3 (A3): Sound Rank-k Static Safe Screening (Veto-1d) across ALL 8 Real Datasets ===", flush=True)
    rows = list(existing.get("rows", [])) if existing else []
    done_keys = {(r["dataset"], r["lam"]) for r in rows}

    # Representative operating lambda for EVERY SINGLE ONE of the 8 real datasets!
    specs = [
        ("RCV1_p47k_N2000_Raw", 1.8, 16, 24),
        ("RCV1_p13845_N2000_Corr_OffDiag", 0.75, 30, 64),
        ("PBMC3k_p13714_Raw", 2.9, 18, 24),
        ("PBMC3k_p13714_Corr_OffDiag", 0.55, 22, 32),
        ("Gisette_p5000_N1000_Raw", 2.0, 18, 32),
        ("Arcene_p10k_N100_Calibrated", 8.0, 20, 48),
        ("Dorothea_p100000_N1150_Raw", 6.071, 18, 32),
        ("20Newsgroups_p130107_N2000_Raw", 25.0, 18, 32),
    ]
    for ds_name, lam, max_rds, add_r in specs:
        if ds_name not in real_dict or (ds_name, lam) in done_keys:
            continue
        A_np, off_diag, _ = real_dict[ds_name]
        A_gpu = torch.tensor(A_np, dtype=torch.float64, device=device)
        p = A_gpu.shape[1]

        # Ours (SchurLift-Fantope)
        clear_cuda()
        r_ours = solve_fantope_matrix_free(
            A=A_gpu, k=3, lam=lam, off_diag_only=off_diag, tol=1e-6,
            inner_solver="hybrid", lift_method="schurlift", inexact_active_set=True, fair_parity=True,
            init_size=min(p, 64), add_per_round=add_r, max_rounds=max_rds,
            tile_size=4096, max_nnz=45_000_000, use_zero_lanczos=True,
            inner_wall_limit_s=20.0, total_wall_limit_s=75.0,
        )
        mb_ours = peak_mb(device)

        # Veto-1d Sound Static Safe Screening (ZERO fake 10k cap; 45s wall cap; real 80GB HBM check)
        clear_cuda()
        r_v1d = solve_static_safe_screening_sound(
            A_gpu, k=3, lam=lam, off_diag_only=off_diag, tol=1e-6,
            wall_limit_s=45.0, tile_size=2048, hbm_budget_gb=74.0,
        )
        mb_v1d = peak_mb(device)
        r_v1d["peak_gpu_mb"] = mb_v1d

        p_diff = (
            abs(r_ours["p_obj"] - r_v1d["p_obj"])
            if (not r_v1d.get("dense_oom") and "p_obj" in r_v1d and math.isfinite(r_ours["p_obj"]))
            else None
        )
        row = {
            "dataset": ds_name, "p": p, "N": int(A_gpu.shape[0]), "lam": lam, "off_diag_only": off_diag,
            "ours_schurlift": {
                "total_s": r_ours["total_s"], "p_obj": r_ours["p_obj"], "rel_gap": r_ours["rel_gap"],
                "converged": r_ours["converged"], "weak_duality_ok": r_ours["weak_duality_ok"],
                "cert_tier": r_ours["cert_tier"], "s_support": r_ours["s_support"],
                "s_final": r_ours["s_final"], "peak_gpu_mb": mb_ours,
            },
            "veto1d_sound": r_v1d,
            "p_obj_diff_when_converged": p_diff,
            "sound_support_preserved": bool(r_v1d["s_surviving"] >= r_ours["s_support"]),
            "speedup_ours_vs_veto1d": None if r_v1d.get("dense_oom") else (r_v1d["total_s"] / max(r_ours["total_s"], 1e-6)),
        }
        rows.append(row)
        v1d_s = "REAL_OOM" if r_v1d.get("dense_oom") else f"{r_v1d['total_s']:.2f}s(g={r_v1d['rel_gap']:.1e},c={r_v1d['converged']},MB={mb_v1d:.0f})"
        print(
            f"  [R3 {ds_name} lam={lam}] Ours={r_ours['total_s']:.2f}s(|S*|={r_ours['s_support']},g={r_ours['rel_gap']:.1e},MB={mb_ours:.0f}) | "
            f"Veto1d_Sound: s_surv={r_v1d['s_surviving']}(CS={r_v1d['cs_safe_pruned_pct']:.1f}%,RowMax={r_v1d['exact_rowmax_pruned_pct']:.1f}%) "
            f"{v1d_s} | supp_ok={row['sound_support_preserved']}",
            flush=True,
        )
        del A_gpu
        clear_cuda()
        save_cb({"rows": rows})

    return {"rows": rows}


# ---------------------------------------------------------------------------
# Block R4 (A4): Clean Peak HBM StdCorr + Same-Algorithm inexact=True GPU vs CPU32
# ---------------------------------------------------------------------------

def run_block_r4_a4_clean_hbm_and_cpu_parity(
    device: torch.device, real_dict: Dict[str, Tuple[np.ndarray, bool, str]],
    save_cb, existing: Optional[dict] = None,
) -> dict:
    print("\n=== BLOCK R4 (A4): Clean Peak HBM (StdCorr p=2k..8k) & Same-Algorithm GPU Pass ===", flush=True)
    rows = list(existing.get("rows", [])) if existing else []
    done_keys = {r["label"] for r in rows}

    cases = [
        ("StdCorr_OffDiag_p2k", 2000, 600, 3, True, 18.0, None),
        ("StdCorr_OffDiag_p4k", 4000, 600, 3, True, 18.0, None),
        ("StdCorr_OffDiag_p8k", 8000, 600, 3, True, 18.0, None),
        ("Synth_p20k_N1000_k4", 20000, 1000, 4, False, 16.0, None),
    ]
    for label, p, N, k, std_c, sig_sc, _ in cases:
        if label in done_keys:
            continue
        A_np, lam, off_diag = make_highdim_spiked(
            p, N, k, support_per_factor=12 if k == 3 else 15, standardized_corr=std_c, seed=101, signal_scale=sig_sc
        )
        clear_cuda()
        A_gpu = torch.tensor(A_np, dtype=torch.float64, device=device)
        mb_input = peak_mb(device)
        clear_cuda()
        # Keep A_gpu resident; measure clean peak_mb including A_gpu + solver workspace
        r = solve_fantope_matrix_free(
            A=A_gpu, k=k, lam=lam, off_diag_only=off_diag, tol=1e-6,
            inner_solver="hybrid", lift_method="schurlift", inexact_active_set=True, fair_parity=True,
            init_size=64, add_per_round=24, max_rounds=16, tile_size=4096,
            max_nnz=45_000_000, use_zero_lanczos=True, inner_wall_limit_s=15.0,
            total_wall_limit_s=45.0,
        )
        mb_clean = peak_mb(device)
        row = {
            "label": label, "p": p, "N": N, "k": k, "lam": lam, "off_diag_only": off_diag,
            "pure_a100_inexact": {
                "total_s": r["total_s"], "t_inner_s": r["t_inner_s"], "t_extract_s": r["t_extract_s"],
                "rel_gap": r["rel_gap"], "converged": r["converged"], "weak_duality_ok": r["weak_duality_ok"],
                "cert_tier": r["cert_tier"], "s_support": r["s_support"], "s_final": r["s_final"],
                "peak_gpu_mb_clean": mb_clean, "input_tensor_mb": mb_input,
            },
            "cpu32_inexact": None,
        }
        rows.append(row)
        print(
            f"  [R4 {label}] PureA100={r['total_s']:.2f}s | clean_peak_MB={mb_clean:.1f} (A={mb_input:.1f}MB) | "
            f"gap={r['rel_gap']:.1e} ({r['cert_tier']})",
            flush=True,
        )
        del A_gpu
        clear_cuda()
        save_cb({"rows": rows})

    if "RCV1_Corr_OffDiag_lam0.75" not in done_keys and "RCV1_p13845_N2000_Corr_OffDiag" in real_dict:
        A_np, off_diag, _ = real_dict["RCV1_p13845_N2000_Corr_OffDiag"]
        clear_cuda()
        A_gpu = torch.tensor(A_np, dtype=torch.float64, device=device)
        mb_input = peak_mb(device)
        clear_cuda()
        r = solve_fantope_matrix_free(
            A=A_gpu, k=3, lam=0.75, off_diag_only=True, tol=1e-6,
            inner_solver="hybrid", lift_method="schurlift", inexact_active_set=True, fair_parity=True,
            init_size=64, add_per_round=64, max_rounds=30, tile_size=4096,
            max_nnz=45_000_000, use_zero_lanczos=True, inner_wall_limit_s=15.0,
            total_wall_limit_s=45.0,
        )
        mb_clean = peak_mb(device)
        rows.append({
            "label": "RCV1_Corr_OffDiag_lam0.75", "p": int(A_gpu.shape[1]), "N": int(A_gpu.shape[0]),
            "k": 3, "lam": 0.75, "off_diag_only": True,
            "pure_a100_inexact": {
                "total_s": r["total_s"], "t_inner_s": r["t_inner_s"], "t_extract_s": r["t_extract_s"],
                "rel_gap": r["rel_gap"], "converged": r["converged"], "weak_duality_ok": r["weak_duality_ok"],
                "cert_tier": r["cert_tier"], "s_support": r["s_support"], "s_final": r["s_final"],
                "peak_gpu_mb_clean": mb_clean, "input_tensor_mb": mb_input,
            },
            "cpu32_inexact": None,
        })
        print(f"  [R4 RCV1_Corr_OffDiag_lam0.75] PureA100={r['total_s']:.2f}s | clean_peak_MB={mb_clean:.1f} | gap={r['rel_gap']:.1e}", flush=True)
        del A_gpu
        clear_cuda()
        save_cb({"rows": rows})

    return {"rows": rows}


def run_r4_cpu_only_backfill(payload: dict, data_dir: Path, cpu_threads: int, save_cb) -> None:
    """Zero-GPUh CPU-only pass (same algorithm inexact_active_set=True, generous 180s cap)
    so CPU32 converges cleanly without timing out!
    """
    print(f"\n=== BLOCK R4 CPU-ONLY BACKFILL (CUDA disabled, {cpu_threads} threads, inexact=True, cap=180s) ===", flush=True)
    torch.set_num_threads(cpu_threads)
    real_dict = load_real_dataset_dict(data_dir)
    for row in payload.get("blockR4_clean_hbm_cpu_parity", {}).get("rows", []):
        if row.get("cpu32_inexact") is not None:
            continue
        label = row["label"]
        if label == "RCV1_Corr_OffDiag_lam0.75":
            A_np, off_diag, _ = real_dict["RCV1_p13845_N2000_Corr_OffDiag"]
            add_r, max_rds = 64, 30
        else:
            p, N, k, off_diag = row["p"], row["N"], row["k"], row["off_diag_only"]
            A_np, _, _ = make_highdim_spiked(
                p, N, k, support_per_factor=12 if k == 3 else 15,
                standardized_corr=off_diag, seed=101, signal_scale=18.0 if off_diag else 16.0,
            )
            add_r, max_rds = 24, 16
        A_cpu = torch.tensor(A_np, dtype=torch.float64, device=torch.device("cpu"))
        r = solve_fantope_matrix_free(
            A=A_cpu, k=row["k"], lam=row["lam"], off_diag_only=off_diag, tol=1e-6,
            inner_solver="hybrid", lift_method="schurlift", inexact_active_set=True, fair_parity=True,
            init_size=64, add_per_round=add_r, max_rounds=max_rds, tile_size=4096,
            max_nnz=45_000_000, use_zero_lanczos=True, inner_wall_limit_s=30.0,
            total_wall_limit_s=180.0,
        )
        row["cpu32_inexact"] = {
            "cpu_threads": cpu_threads, "total_s": r["total_s"], "t_inner_s": r["t_inner_s"],
            "t_extract_s": r["t_extract_s"], "rel_gap": r["rel_gap"], "converged": r["converged"],
            "timed_out": bool(r.get("timed_out", False)), "weak_duality_ok": r["weak_duality_ok"],
            "s_final": r["s_final"], "rounds": r["rounds"],
        }
        row["speedup_gpu_vs_cpu32_same_algo"] = r["total_s"] / max(row["pure_a100_inexact"]["total_s"], 1e-6)
        print(
            f"  [R4-CPU32 {label}] CPU32={r['total_s']:.2f}s(c={r['converged']},to={r.get('timed_out',False)}) vs "
            f"PureA100={row['pure_a100_inexact']['total_s']:.2f}s -> {row['speedup_gpu_vs_cpu32_same_algo']:.2f}x",
            flush=True,
        )
        save_cb()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="/home/ma-user/work/qll/ar-exp/AR106-08/data")
    ap.add_argument("--out", type=str, default="results/stage0b_gate1_rework.json")
    ap.add_argument("--cpu-threads", type=int, default=32)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--cpu-only", action="store_true")
    args = ap.parse_args()

    t_global = time.perf_counter()
    out_path = Path(args.out)

    if args.cpu_only:
        assert out_path.exists()
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        def save_c() -> None:
            payload["meta"]["cpu_backfill_wall_s"] = time.perf_counter() - t_global
            payload["meta"]["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            atomic_write_json(out_path, payload)
        run_r4_cpu_only_backfill(payload, Path(args.data_dir), args.cpu_threads, save_c)
        save_c()
        print(f"\nREWORK CPU-ONLY BACKFILL DONE! ({payload['meta']['cpu_backfill_wall_s']:.1f}s, 0.0000 GPUh)", flush=True)
        return

    assert torch.cuda.is_available(), "Rework GPU pass MUST run on A100 GPU!"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"AR106-08 Gate 1 Rework starting on {device} ({gpu_name}), torch={torch.__version__}, allow_tf32={torch.backends.cuda.matmul.allow_tf32}", flush=True)

    prev_wall_s = 0.0
    payload = None
    if args.resume and out_path.exists():
        try:
            payload = json.loads(out_path.read_text(encoding="utf-8"))
            prev_wall_s = float(payload.get("meta", {}).get("total_wall_s", 0.0))
        except Exception:
            payload = None
    if payload is None:
        payload = {
            "meta": {
                "idea_id": "AR106-08",
                "stage": "stage0b_gate1_rework_a100_fp64",
                "device": str(device),
                "gpu_name": gpu_name,
                "torch_version": torch.__version__,
                "dtype": "torch.float64",
                "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                "probe_seeds": [101, 102, 103],
                "tier1_harness_imported": tier1_harness is not None,
                "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        }

    def save_ckpt() -> None:
        payload["meta"]["total_wall_s"] = prev_wall_s + (time.perf_counter() - t_global)
        payload["meta"]["est_gpuh"] = payload["meta"]["total_wall_s"] / 3600.0
        payload["meta"]["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        atomic_write_json(out_path, payload)

    real_dict = load_real_dataset_dict(Path(args.data_dir))
    print(f"  Loaded {len(real_dict)} real datasets: {list(real_dict.keys())}", flush=True)

    payload["blockR1_a2_theorem1_fair_parity"] = run_block_r1_a2_theorem1_fair(
        device, real_dict, save_cb=lambda d: (payload.__setitem__("blockR1_a2_theorem1_fair_parity", d), save_ckpt()),
        existing=payload.get("blockR1_a2_theorem1_fair_parity"),
    )
    save_ckpt()

    payload["blockR2_a1_svd_steelmen"] = run_block_r2_a1_svd_steelmen(
        device, real_dict, save_cb=lambda d: (payload.__setitem__("blockR2_a1_svd_steelmen", d), save_ckpt()),
        existing=payload.get("blockR2_a1_svd_steelmen"),
    )
    save_ckpt()

    payload["blockR3_a3_sound_veto1d_all8"] = run_block_r3_a3_sound_veto1d_all8(
        device, real_dict, save_cb=lambda d: (payload.__setitem__("blockR3_a3_sound_veto1d_all8", d), save_ckpt()),
        existing=payload.get("blockR3_a3_sound_veto1d_all8"),
    )
    save_ckpt()

    payload["blockR4_clean_hbm_cpu_parity"] = run_block_r4_a4_clean_hbm_and_cpu_parity(
        device, real_dict, save_cb=lambda d: (payload.__setitem__("blockR4_clean_hbm_cpu_parity", d), save_ckpt()),
        existing=payload.get("blockR4_clean_hbm_cpu_parity"),
    )
    save_ckpt()

    tot = payload["meta"]["total_wall_s"]
    print(f"\nGATE 1 REWORK GPU PASS DONE! Saved to {out_path} (total={tot:.1f}s = {tot/3600.0:.4f} GPUh)", flush=True)


if __name__ == "__main__":
    main()
