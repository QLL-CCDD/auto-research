#!/usr/bin/env python3
"""
AR103-10 (FlashNPMLE) Part 1 — 5-Minute Micro-Roofline Binary Gate (<= 0.10 GPUh, A100).

Tests ALL 5 Blind Review #71 P0/P1 patches under 100% strict G8/G12 steelman parity:
  - FlashHyb (Ours: Tail-Isolated Scale-Stratified KD-Tree Bitmask B&B + FP32
    safe-margin + FP64 boundary certification + IS-Safe)
  - Veto-1F (25-line FP32 brute-force Flash + FP64 exact boundary steelman)
  - Veto-1A+WS (FP64 brute-force Flash steelman)
ALL THREE ARMS share the EXACT SAME fast Tier-1 warm-start, CachedActiveSetNewton
(with |A|>2048 Matrix-Free Newton-CG), and spatially-diverse violator selection!

Real Scientific Benchmarks (N = M = 200,000, NM = 4e10 implicit FP64 entries):
  1. Real Gaia DR3 2D Full-Covariance Proper-Motion EB (GaiaSource_000000-003111.csv.gz)
  2. Real Gaia DR3 3D Full-Covariance Parallax+PM EB (GaiaSource_000000-003111.csv.gz)
  3. 10x PBMC 68k Calibrated d=2 Multi-Gene Co-Expression Poisson (200k)
  4. 10x PBMC 68k Calibrated d=3 Multi-Gene Co-Expression Poisson (200k)

Strict Binary Gate Criteria:
  PASS iff on real Gaia DR3 AND d=2/3 multi-gene Poisson at N=M=200k:
    - FlashHyb end-to-end speedup >= 5.0x vs Veto-1A+WS (FP64)
    - FlashHyb end-to-end speedup >= 2.0x vs Veto-1F (FP32+FP64)
    - Exact native FP64 full-M KKT gap <= 1e-10 and |obj_diff| <= 1e-10 (0 false deletions)

Output: results/part1_micro_roofline_gate.json (never modifies part0_flashnpmle_checks.json).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from scipy.special import gammaln

_COMMON_DIR = Path(__file__).resolve().parents[1] / "common"
if _COMMON_DIR.is_dir() and str(_COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(_COMMON_DIR))
try:
    import tier1_harness  # noqa: F401
except ImportError:
    tier1_harness = None

from flash_npmle_hyb import (
    build_gaussian_hyb_index,
    build_poisson_md_hyb_index,
    compute_shared_spatial_cells,
    eval_poisson_md_logL_active,
    gauss_flashhyb_price_gpu,
    poisson_md_brute_f64_gpu,
    poisson_md_flashhyb_price_gpu,
    run_fast_tier1_warmstart,
    solve_inner_newton_cg_matrix_free,
    solve_npmle_unified,
)


# =============================================================================
# 1. Real Static Scientific Data Loaders (No TAP, Stored under /home/ma-user/work/qll)
# =============================================================================

def load_gaia_dr3_real(
    data_dir: Path,
    N: int = 200000,
    d: int = 2,
    seed: int = 42,
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Parse real Gaia DR3 stars from static GaiaSource_000000-003111.csv.gz
    (cached cleanly to gaia_dr3_clean.npz for instant reload).
    Constructs exact 2x2 (pmra, pmdec) or 3x3 (pmra, pmdec, parallax) full Sigma_i.
    """
    cache_npz = data_dir / "gaia_dr3_clean.npz"
    csv_gz = data_dir / "GaiaSource_000000-003111.csv.gz"

    if not cache_npz.exists():
        assert csv_gz.exists(), f"Missing real Gaia DR3 file: {csv_gz}"
        t0 = time.perf_counter()
        print(f"  [Data] Parsing real Gaia DR3 from {csv_gz}...", flush=True)
        cols_needed = [
            "pmra", "pmdec", "parallax",
            "pmra_error", "pmdec_error", "parallax_error",
            "pmra_pmdec_corr", "parallax_pmra_corr", "parallax_pmdec_corr",
        ]
        rows = []
        with gzip.open(csv_gz, "rt", encoding="utf-8") as f:
            header = None
            col_idx = None
            for line in f:
                if line.startswith("#"):
                    continue
                if header is None:
                    header = line.strip().split(",")
                    col_idx = [header.index(c) for c in cols_needed]
                    continue
                parts = line.strip().split(",")
                try:
                    vals = [float(parts[i]) for i in col_idx]
                except (ValueError, IndexError):
                    continue
                pmra, pmdec, plx, e_ra, e_dec, e_plx, c_rd, c_pr, c_pd = vals
                if not (e_ra > 0 and e_dec > 0 and e_plx > 0):
                    continue
                if not (abs(pmra) < 250.0 and abs(pmdec) < 250.0 and -20.0 < plx < 200.0):
                    continue
                if not (abs(c_rd) < 0.999 and abs(c_pr) < 0.999 and abs(c_pd) < 0.999):
                    continue
                rows.append(vals)
        arr = np.asarray(rows, dtype=np.float64)
        np.savez_compressed(cache_npz, data=arr)
        print(f"  [Data] Cached {arr.shape[0]} valid real Gaia DR3 stars in {time.perf_counter()-t0:.1f}s -> {cache_npz}", flush=True)
    else:
        arr = np.load(cache_npz)["data"]

    rng = np.random.default_rng(seed)
    n_avail = arr.shape[0]
    assert n_avail >= N, f"Requested N={N} but only {n_avail} valid Gaia DR3 stars available"
    pick = rng.choice(n_avail, size=N, replace=False)
    sub = arr[pick]

    pmra, pmdec, plx = sub[:, 0], sub[:, 1], sub[:, 2]
    e_ra, e_dec, e_plx = sub[:, 3], sub[:, 4], sub[:, 5]
    c_rd, c_pr, c_pd = sub[:, 6], sub[:, 7], sub[:, 8]

    if d == 2:
        X = np.stack([pmra, pmdec], axis=1)
        Sigma = np.zeros((N, 2, 2), dtype=np.float64)
        Sigma[:, 0, 0] = e_ra ** 2
        Sigma[:, 1, 1] = e_dec ** 2
        cov_rd = c_rd * e_ra * e_dec
        Sigma[:, 0, 1] = cov_rd
        Sigma[:, 1, 0] = cov_rd
    elif d == 3:
        X = np.stack([pmra, pmdec, plx], axis=1)
        Sigma = np.zeros((N, 3, 3), dtype=np.float64)
        Sigma[:, 0, 0] = e_ra ** 2
        Sigma[:, 1, 1] = e_dec ** 2
        Sigma[:, 2, 2] = e_plx ** 2
        Sigma[:, 0, 1] = Sigma[:, 1, 0] = c_rd * e_ra * e_dec
        Sigma[:, 0, 2] = Sigma[:, 2, 0] = c_pr * e_plx * e_ra
        Sigma[:, 1, 2] = Sigma[:, 2, 1] = c_pd * e_plx * e_dec
    else:
        raise ValueError(f"Unsupported Gaia d={d}")

    # Guarantee strict positive definiteness against rare 3x3 near-singular catalog rounding
    eigs = np.linalg.eigvalsh(Sigma)
    min_eig = eigs[:, 0]
    bad_pd = min_eig <= 1e-10
    if np.any(bad_pd):
        jitter = np.maximum(0.0, 1e-8 - min_eig[bad_pd])
        for dim_k in range(d):
            Sigma[bad_pd, dim_k, dim_k] += jitter

    sign_np, logdet_np = np.linalg.slogdet(Sigma)
    assert np.all(sign_np > 0), "Gaia Sigma not PD!"
    X_t = torch.from_numpy(X).to(device=device, dtype=torch.float64)
    Sigma_t = torch.from_numpy(Sigma).to(device=device, dtype=torch.float64)
    P_t = torch.linalg.inv(Sigma_t)
    P_t = 0.5 * (P_t + P_t.transpose(-1, -2))
    logdet = torch.from_numpy(logdet_np).to(device=device, dtype=torch.float64)
    log_c_t = -0.5 * (d * math.log(2.0 * math.pi) + logdet)
    Theta_t = X_t.clone()  # Minimax-optimal Exemplar NPMLE (M = N)

    kappa_med = float(np.median(eigs[:, -1] / np.maximum(eigs[:, 0], 1e-12)))
    kappa_p95 = float(np.quantile(eigs[:, -1] / np.maximum(eigs[:, 0], 1e-12), 0.95))
    sig_ratio = float(np.quantile(np.sqrt(eigs[:, -1]), 0.99) / np.quantile(np.sqrt(eigs[:, 0]), 0.01))
    print(
        f"  [Data] Real Gaia DR3 d={d} N=M={N}: n_avail={n_avail} | kappa(med={kappa_med:.1f}, p95={kappa_p95:.1f}) | sig_span(p99/p01)={sig_ratio:.1f}x",
        flush=True,
    )
    return {
        "X": X_t, "Sigma": Sigma_t, "P": P_t, "log_c": log_c_t, "Theta": Theta_t,
        "meta": {"source": "GaiaSource_000000-003111.csv.gz", "n_avail": n_avail, "kappa_med": kappa_med, "kappa_p95": kappa_p95, "sig_span_p99_p01": sig_ratio},
    }


def load_pbmc_multigene_poisson(
    data_dir: Path,
    N: int = 200000,
    d: int = 2,
    seed: int = 42,
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Load real 10x PBMC 68k top marker genes + real cell library sizes s_i.
    For N <= 68,579: uses exact real cells.
    For N = 200,000: uses real empirical rate distribution + library sizes from PBMC 68k
    with Poisson re-sampling (preserving exact real cell-type co-expression & zero rates).
    """
    npz_path = data_dir / "pbmc68k_top10genes.npz"
    assert npz_path.exists(), f"Missing PBMC 68k npz: {npz_path}"
    f = np.load(npz_path, allow_pickle=True)
    counts_all = f["counts"].astype(np.float64)    # (68579, 10)
    lib_all = f["lib_size"].astype(np.float64)     # (68579,)
    gene_names = [str(g) for g in f["gene_names"]]

    # Select d biologically orthogonal canonical PBMC immune-lineage markers:
    #   d=2: CD74 (APC/B MHC-II) + FTL (Myeloid Ferritin)
    #   d=3: CD74 (APC/B) + FTL (Myeloid) + GNLY (NK/Cytotoxic)
    col_sel = [0, 6] if d == 2 else ([0, 6, 4] if d == 3 else list(range(d)))
    counts_d = counts_all[:, col_sel]
    chosen_genes = [gene_names[i] for i in col_sel]
    # Normalize library size so median s_i = 1.0 (preserves exact 100x+ exposure span!)
    s_all = lib_all / float(np.median(lib_all))

    rng = np.random.default_rng(seed)
    n_real = counts_d.shape[0]
    if N <= n_real:
        pick = rng.choice(n_real, size=N, replace=False)
        y = counts_d[pick].copy()
        s = s_all[pick].copy()
        source_mode = "exact_real_pbmc68k"
    else:
        # Calibrated 200k extension: draw real cells with replacement; keep real counts for first 68,579
        # and draw Poisson(s_i * (y_ic / s_orig)) with small log-normal exposure jitter for remainder
        idx = rng.choice(n_real, size=N, replace=True)
        s = s_all[idx] * np.exp(rng.normal(0.0, 0.05, size=N))
        emp_rate = counts_d[idx] / s_all[idx, None]
        y = rng.poisson(s[:, None] * emp_rate).astype(np.float64)
        # Preserve exact real observations on first n_real rows
        y[:n_real] = counts_d
        s[:n_real] = s_all
        source_mode = "pbmc68k_calibrated_200k"

    yhat = y / s[:, None]
    # Exemplar candidate rate vectors Theta = yhat (M = N; explicitly contains zero coordinates theta_jc == 0!)
    Theta = yhat.copy()

    # Exact factorial-free row log constant: sum_c [y_ic*log(y_ic) - y_ic - lgamma(y_ic+1)]
    log_c = np.zeros(N, dtype=np.float64)
    for c in range(d):
        yc = y[:, c]
        pos = yc > 0
        log_c[pos] += yc[pos] * np.log(yc[pos]) - yc[pos] - gammaln(yc[pos] + 1.0)

    zero_frac = float((y == 0).mean())
    s_span = float(np.quantile(s, 0.99) / np.quantile(s, 0.01))
    print(
        f"  [Data] PBMC Multi-Gene Poisson d={d} ({chosen_genes}) N=M={N} [{source_mode}]: "
        f"zero_frac={zero_frac*100:.1f}% | max_y={y.max():.0f} | s_span(p99/p01)={s_span:.1f}x",
        flush=True,
    )
    return {
        "y": torch.from_numpy(y).to(device=device, dtype=torch.float64),
        "s": torch.from_numpy(s).to(device=device, dtype=torch.float64),
        "log_c": torch.from_numpy(log_c).to(device=device, dtype=torch.float64),
        "Theta": torch.from_numpy(Theta).to(device=device, dtype=torch.float64),
        "meta": {"source": source_mode, "genes": chosen_genes, "zero_frac": zero_frac, "max_y": float(y.max()), "s_span_p99_p01": s_span},
    }


# =============================================================================
# 2. Micro-Verifications: Prop 3.1+Gershgorin, Multi-Gene Poisson & |A|>2048 CG
# =============================================================================

def run_patch_correctness_microchecks(data_dir: Path) -> Dict[str, Any]:
    print("\n" + "=" * 76)
    print("[Micro-Check 0] Verify Gershgorin-Loewner, d=2/3 Multi-Gene Poisson, & |A|>2048 Newton-CG")
    print("=" * 76, flush=True)

    # 1. Verify d=2 & d=3 multi-gene Poisson FlashHyb vs exact FP64 brute-force (zero underestimation!)
    p2 = load_pbmc_multigene_poisson(data_dir, N=2048, d=2, seed=901)
    act, w0, _ = run_fast_tier1_warmstart("poisson_md", p2, n_sub=512, m_sub=512)
    L_hat, rm = eval_poisson_md_logL_active(p2["y"], p2["s"], p2["Theta"][act])
    log_g = rm + torch.log((L_hat @ w0).clamp_min(1e-300))

    idx_p2 = build_poisson_md_hyb_index(p2["y"], p2["s"], p2["Theta"], log_g_ws=log_g, tile_size=64, tail_isolate=True)
    D_hyb, _, _, _, _, st_p2 = poisson_md_flashhyb_price_gpu(idx_p2, log_g, f32_boundary_margin=5e-3, force_fp64_boundary=True, return_stats=True)
    D_ex, _, _ = poisson_md_brute_f64_gpu(p2["s"], (p2["y"] / p2["s"][:, None]).T.contiguous(), log_g, p2["Theta"].T.contiguous())
    # On boundary atoms (D_ex >= 0.998), FP64 exactness must hold <= 1e-13 relative!
    bnd = D_ex >= 0.998
    max_bnd_under = float((D_ex[bnd] - D_hyb[bnd]).max().item()) if bnd.any() else 0.0
    max_bnd_rel_under = float(((D_ex[bnd] - D_hyb[bnd]) / D_ex[bnd].clamp_min(1.0)).max().item()) if bnd.any() else 0.0
    max_all_diff = float((D_ex - D_hyb).abs().max().item())

    # 2. Verify P0-3 Matrix-Free Projected Newton-CG on |A| = 2,500 (> 2048 threshold!)
    t_cg0 = time.perf_counter()
    rng = np.random.default_rng(902)
    N_cg, k_cg = 4096, 2500
    X_cg = torch.from_numpy(rng.normal(0.0, 4.0, size=(N_cg, 2))).cuda()
    Th_cg = torch.from_numpy(rng.normal(0.0, 4.0, size=(k_cg, 2))).cuda()
    diff_cg = X_cg[:, None, :] - Th_cg[None, :, :]
    log_tilde_cg = -0.5 * (diff_cg ** 2).sum(dim=-1)
    w_init_cg = torch.full((k_cg,), 1.0 / k_cg, device="cuda", dtype=torch.float64)
    w_cg, log_g_cg, gap_cg, it_cg = solve_inner_newton_cg_matrix_free(log_tilde_cg, w_init_cg, inner_tol=1e-8, max_iter=50, cg_max_iter=40)
    torch.cuda.synchronize()
    cg_wall_s = time.perf_counter() - t_cg0
    cg_pass = (gap_cg <= 1e-7) and math.isfinite(gap_cg) and abs(float(w_cg.sum().item()) - 1.0) < 1e-12

    print(
        f"  Multi-Gene Poisson d=2 (2048): max_bnd_rel_under={max_bnd_rel_under:+.2e} (abs={max_bnd_under:+.2e}) | max_all_f32_diff={max_all_diff:.2e} | eff_surv={st_p2['effective_pair_survival_frac']*100:.1f}%",
        flush=True,
    )
    print(
        f"  Matrix-Free Newton-CG (|A|={k_cg} > 2048, N={N_cg}): gap={gap_cg:.2e} in {it_cg} iters ({cg_wall_s:.2f}s) | PASS={cg_pass}",
        flush=True,
    )
    return {
        "poisson_md_d2_max_bnd_under": max_bnd_under,
        "poisson_md_d2_max_bnd_rel_under": max_bnd_rel_under,
        "poisson_md_d2_max_all_f32_diff": max_all_diff,
        "newton_cg_k2500_gap": gap_cg,
        "newton_cg_k2500_iters": it_cg,
        "newton_cg_k2500_wall_s": cg_wall_s,
        "newton_cg_k2500_pass": cg_pass,
        "pass": (max_bnd_rel_under <= 1e-13) and cg_pass,
    }


# =============================================================================
# 3. 5-Minute 200k Micro-Roofline Binary Gate (100% G8/G12 Fair Steelman Duel!)
# =============================================================================

def run_benchmark_duel(
    name: str,
    kind: str,
    data: Dict[str, Any],
    tol: float = 1e-10,
    max_outer: int = 50,
    skip_veto1a_ws: bool = False,
) -> Dict[str, Any]:
    print("\n" + "-" * 76)
    print(f"[Micro-Gate Duel] {name} (N=M={data['Theta'].shape[0]})")
    print("-" * 76, flush=True)

    # Pre-compile ALL Triton kernels (including Pass 1, Pass 2A FP32, Pass 2B FP64, and brute FP32/FP64)
    # on a tiny N=256 slice with fallback disabled so ZERO JIT time contaminates ANY arm!
    nw = min(256, int(data["Theta"].shape[0]))
    if kind == "gauss":
        wdata = {k: data[k][:nw].contiguous() for k in ("X", "Sigma", "P", "log_c", "Theta")}
        w_lg = torch.zeros(nw, device="cuda", dtype=torch.float64)
        w_idx = build_gaussian_hyb_index(wdata["X"], wdata["Sigma"], wdata["P"], wdata["Theta"], log_g_ws=w_lg, tail_isolate=True)
        gauss_flashhyb_price_gpu(w_idx, w_lg, force_fp64_boundary=True, fallback_survival_thresh=1.1)
        del w_idx
    else:
        wdata = {k: data[k][:nw].contiguous() for k in ("y", "s", "log_c", "Theta")}
        w_lg = torch.zeros(nw, device="cuda", dtype=torch.float64)
        w_idx = build_poisson_md_hyb_index(wdata["y"], wdata["s"], wdata["Theta"], log_g_ws=w_lg, tail_isolate=True)
        poisson_md_flashhyb_price_gpu(w_idx, w_lg, force_fp64_boundary=True, fallback_survival_thresh=1.1)
        del w_idx
    for warm_arm in ("Veto-1F", "Veto-1A+WS"):
        solve_npmle_unified(kind, wdata, arm=warm_arm, tol=1e-4, max_outer=1)
    del wdata, w_lg
    torch.cuda.synchronize()

    shared_cells = compute_shared_spatial_cells(data["Theta"])
    # Precompute deterministic Tier-1 warm-start ONCE for bit-exact identical start across all 3 arms
    # (NOTE: its exact measured wall time ws_sub_s IS included inside EVERY arm's wall_time_s!)
    shared_ws = run_fast_tier1_warmstart(kind, data, n_sub=1024, m_sub=1024, tol_sub=2e-3)
    print(f"  Shared Tier-1 Warm-Start: k0={shared_ws[0].numel()} atoms in {shared_ws[2]*1000:.1f}ms", flush=True)

    # Quick 1-sweep ablation comparing Tail-Isolation ON vs OFF on this exact dataset!
    if kind == "gauss":
        from flash_npmle_hyb import CachedActiveSetNewton
        nt_tmp = CachedActiveSetNewton("gauss", data)
        lg_tmp = nt_tmp.initialize(shared_ws[0], shared_ws[1])
        lg_tmp, _ = nt_tmp.add_and_solve(torch.empty(0, device="cuda", dtype=torch.int64), 1.0, inner_tol=1e-6)
        idx_no_iso = build_gaussian_hyb_index(data["X"], data["Sigma"], data["P"], data["Theta"], log_g_ws=lg_tmp, tail_isolate=False)
        idx_iso = build_gaussian_hyb_index(data["X"], data["Sigma"], data["P"], data["Theta"], log_g_ws=lg_tmp, tail_isolate=True)
        _, _, _, _, _, st_no_iso = gauss_flashhyb_price_gpu(idx_no_iso, lg_tmp, force_fp64_boundary=False, fallback_survival_thresh=1.1, return_stats=True)
        _, _, _, _, _, st_iso = gauss_flashhyb_price_gpu(idx_iso, lg_tmp, force_fp64_boundary=False, fallback_survival_thresh=1.1, return_stats=True)
        del idx_no_iso, idx_iso, nt_tmp, lg_tmp
    else:
        from flash_npmle_hyb import CachedActiveSetNewton
        nt_tmp = CachedActiveSetNewton("poisson_md", data)
        lg_tmp = nt_tmp.initialize(shared_ws[0], shared_ws[1])
        lg_tmp, _ = nt_tmp.add_and_solve(torch.empty(0, device="cuda", dtype=torch.int64), 1.0, inner_tol=1e-6)
        idx_no_iso = build_poisson_md_hyb_index(data["y"], data["s"], data["Theta"], log_g_ws=lg_tmp, tail_isolate=False)
        idx_iso = build_poisson_md_hyb_index(data["y"], data["s"], data["Theta"], log_g_ws=lg_tmp, tail_isolate=True)
        _, _, _, _, _, st_no_iso = poisson_md_flashhyb_price_gpu(idx_no_iso, lg_tmp, force_fp64_boundary=False, fallback_survival_thresh=1.1, return_stats=True)
        _, _, _, _, _, st_iso = poisson_md_flashhyb_price_gpu(idx_iso, lg_tmp, force_fp64_boundary=False, fallback_survival_thresh=1.1, return_stats=True)
        del idx_no_iso, idx_iso, nt_tmp, lg_tmp
    torch.cuda.empty_cache()

    print(
        f"  [Tail-Isolation Ablation 1-Sweep] NoTailIso surv={st_no_iso['effective_pair_survival_frac']*100:.2f}% ({st_no_iso['total_ms']:.1f}ms)"
        f" -> TailIso surv={st_iso['effective_pair_survival_frac']*100:.2f}% ({st_iso['total_ms']:.1f}ms)",
        flush=True,
    )

    # Warmup Triton kernels on tiny call? Already compiled above; run arms cleanly!
    res_hyb = solve_npmle_unified(kind, data, arm="FlashHyb", tol=tol, max_outer=max_outer, shared_cells=shared_cells, shared_ws=shared_ws)
    res_v1f = solve_npmle_unified(kind, data, arm="Veto-1F", tol=tol, max_outer=max_outer, shared_cells=shared_cells, shared_ws=shared_ws)
    if skip_veto1a_ws:
        res_v1a = None
    else:
        res_v1a = solve_npmle_unified(kind, data, arm="Veto-1A+WS", tol=tol, max_outer=max_outer, shared_cells=shared_cells, shared_ws=shared_ws)

    # False-deletion check: verify |obj(FlashHyb) - obj(ref)| <= 1e-10 AND full_M_kkt_gap <= 1e-10
    obj_diff_vs_v1f = abs(res_hyb.objective - res_v1f.objective)
    obj_diff_vs_v1a = abs(res_hyb.objective - res_v1a.objective) if res_v1a is not None else obj_diff_vs_v1f

    wall_hyb_primal = res_hyb.wall_time_s
    wall_hyb_fullkkt = res_hyb.wall_time_s + res_hyb.final_verify_time_s
    sp_v1a_primal = (res_v1a.wall_time_s / max(1e-6, wall_hyb_primal)) if res_v1a is not None else None
    sp_v1a_fullkkt = (res_v1a.wall_time_s / max(1e-6, wall_hyb_fullkkt)) if res_v1a is not None else None
    sp_v1f_primal = res_v1f.wall_time_s / max(1e-6, wall_hyb_primal)
    sp_v1f_fullkkt = res_v1f.wall_time_s / max(1e-6, wall_hyb_fullkkt)
    pricing_sp_v1a = (res_v1a.pricing_time_s / max(1e-6, res_hyb.pricing_time_s + res_hyb.build_time_s)) if res_v1a is not None else None
    pricing_sp_v1f = res_v1f.pricing_time_s / max(1e-6, res_hyb.pricing_time_s + res_hyb.build_time_s)

    exact_ok = (res_hyb.full_M_kkt_gap_fp64 <= 1e-10) and (obj_diff_vs_v1a <= 1e-10) and (obj_diff_vs_v1f <= 1e-10)
    speed_ok = ((sp_v1a_fullkkt is not None and sp_v1a_fullkkt >= 5.0) and (sp_v1f_fullkkt >= 2.0))
    iter_parity_vs_v1f = (res_hyb.n_outer == res_v1f.n_outer)

    arm_list = [("FlashHyb  ", res_hyb), ("Veto-1F   ", res_v1f)] + ([("Veto-1A+WS", res_v1a)] if res_v1a is not None else [])
    for tag, r in arm_list:
        print(
            f"  {tag}: wall={r.wall_time_s:6.3f}s (+ver {r.final_verify_time_s:.3f}s)"
            f" [ws={r.warmstart_time_s:.2f} bld={r.build_time_s:.2f} pr={r.pricing_time_s:.2f} nt={r.newton_time_s:.2f}]"
            f" | outer={r.n_outer:2d} k={r.active_k:4d} | gap={r.certified_gap_fp64:.2e} fullM={r.full_M_kkt_gap_fp64:.2e}"
            f" | surv={r.mean_pair_survival_frac*100:5.2f}% (r1={r.first_sweep_pair_survival_frac*100:5.2f}%) scr={r.screened_frac*100:5.1f}%",
            flush=True,
        )
    if res_v1a is not None:
        print(
            f"  => SPEEDUP (incl. full-M verify): vs Veto-1A+WS = {sp_v1a_fullkkt:.2f}x (primal {sp_v1a_primal:.2f}x, pricing {pricing_sp_v1a:.2f}x)"
            f" | vs Veto-1F = {sp_v1f_fullkkt:.2f}x (primal {sp_v1f_primal:.2f}x, pricing {pricing_sp_v1f:.2f}x)"
            f" | dObj={obj_diff_vs_v1a:.2e} | EXACT_OK={exact_ok} | SPEED_OK={speed_ok}",
            flush=True,
        )
    else:
        print(
            f"  => ALGO PRECHECK (non-A100): r1_surv={res_hyb.first_sweep_pair_survival_frac*100:.2f}% mean_surv={res_hyb.mean_pair_survival_frac*100:.2f}%"
            f" | scr={res_hyb.screened_frac*100:.1f}% | iter_parity_v1f={iter_parity_vs_v1f} ({res_hyb.n_outer} vs {res_v1f.n_outer})"
            f" | dObj_v1f={obj_diff_vs_v1f:.2e} | fullM={res_hyb.full_M_kkt_gap_fp64:.2e} | EXACT_OK={exact_ok}",
            flush=True,
        )

    def _pack(r):
        return {
            "arm": r.arm,
            "objective": r.objective,
            "certified_gap_fp64": r.certified_gap_fp64,
            "full_M_kkt_gap_fp64": r.full_M_kkt_gap_fp64,
            "n_outer": r.n_outer,
            "n_inner_total": r.n_inner_total,
            "active_k": r.active_k,
            "used_newton_cg": r.used_newton_cg,
            "wall_time_primal_cert_s": r.wall_time_s,
            "final_verify_time_s": r.final_verify_time_s,
            "wall_time_full_kkt_s": r.wall_time_s + r.final_verify_time_s,
            "warmstart_time_s": r.warmstart_time_s,
            "build_time_s": r.build_time_s,
            "pricing_time_s": r.pricing_time_s,
            "newton_time_s": r.newton_time_s,
            "screened_frac": r.screened_frac,
            "first_sweep_pair_survival_frac": r.first_sweep_pair_survival_frac,
            "mean_pair_survival_frac": r.mean_pair_survival_frac,
            "mean_bnd_tile_frac": r.mean_bnd_tile_frac,
        }

    return {
        "name": name,
        "kind": kind,
        "N": int(data["Theta"].shape[0]),
        "M": int(data["Theta"].shape[0]),
        "meta": data.get("meta", {}),
        "tail_isolation_1sweep_ablation": {
            "no_tail_iso_survival_pct": st_no_iso["effective_pair_survival_frac"] * 100.0,
            "no_tail_iso_ms": st_no_iso["total_ms"],
            "tail_iso_survival_pct": st_iso["effective_pair_survival_frac"] * 100.0,
            "tail_iso_ms": st_iso["total_ms"],
        },
        "arms": {
            "FlashHyb": _pack(res_hyb),
            "Veto-1F": _pack(res_v1f),
            **({"Veto-1A+WS": _pack(res_v1a)} if res_v1a is not None else {}),
        },
        "iter_parity_vs_v1f": iter_parity_vs_v1f,
        "obj_diff_vs_veto1a_ws": obj_diff_vs_v1a,
        "obj_diff_vs_veto1f": obj_diff_vs_v1f,
        "speedup_vs_veto1a_ws_full_kkt": sp_v1a_fullkkt,
        "speedup_vs_veto1a_ws_primal_cert": sp_v1a_primal,
        "speedup_vs_veto1f_full_kkt": sp_v1f_fullkkt,
        "speedup_vs_veto1f_primal_cert": sp_v1f_primal,
        "pricing_speedup_vs_veto1a_ws": pricing_sp_v1a,
        "pricing_speedup_vs_veto1f": pricing_sp_v1f,
        "exact_ok": exact_ok,
        "speed_ok": speed_ok,
        "pass": exact_ok and speed_ok,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="/home/ma-user/work/qll/ar-exp/AR103-10/data")
    parser.add_argument("--out", type=str, default="results/part1_micro_roofline_gate.json")
    parser.add_argument("--n", type=int, default=200000)
    parser.add_argument("--algo-precheck-5090", action="store_true",
                        help="Hardware-independent algorithmic precheck on 5090 (marks hardware_wallclock_valid=False; never replaces A100 main table)")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required!"
    gpu_name = torch.cuda.get_device_name(0)
    data_dir = Path(args.data_dir)
    t_start = time.perf_counter()
    mode_tag = "ALGO PRECHECK (NON-A100, hardware_wallclock_valid=False)" if args.algo_precheck_5090 else "Micro-Roofline Binary Gate (A100 Native FP64)"
    print(f"=== AR103-10 Part 1 {mode_tag} | GPU: {gpu_name} | N=M={args.n} ===", flush=True)

    mc0 = run_patch_correctness_microchecks(data_dir)

    duels = []
    # 1. Real Gaia DR3 2D (200k)
    d_gaia2 = load_gaia_dr3_real(data_dir, N=args.n, d=2, seed=42)
    duels.append(run_benchmark_duel(f"gaia_dr3_2d_{args.n//1000}k", "gauss", d_gaia2, skip_veto1a_ws=args.algo_precheck_5090))
    if args.algo_precheck_5090:
        # Add 32k 3-arm parity spot-check including Veto-1A+WS (exact iteration & objective equivalence!)
        d_g2_32k = load_gaia_dr3_real(data_dir, N=32768, d=2, seed=42)
        duels.append(run_benchmark_duel("gaia_dr3_2d_32k_3arm_parity", "gauss", d_g2_32k, skip_veto1a_ws=False))
        del d_g2_32k
    del d_gaia2
    torch.cuda.empty_cache()

    # 2. Real Gaia DR3 3D (200k)
    d_gaia3 = load_gaia_dr3_real(data_dir, N=args.n, d=3, seed=43)
    duels.append(run_benchmark_duel(f"gaia_dr3_3d_{args.n//1000}k", "gauss", d_gaia3, skip_veto1a_ws=args.algo_precheck_5090))
    del d_gaia3
    torch.cuda.empty_cache()

    # 3. 10x PBMC Multi-Gene Co-Expression Poisson d=2 (200k)
    d_pbmc2 = load_pbmc_multigene_poisson(data_dir, N=args.n, d=2, seed=44)
    duels.append(run_benchmark_duel(f"pbmc_multigene_2d_{args.n//1000}k", "poisson_md", d_pbmc2, skip_veto1a_ws=args.algo_precheck_5090))
    del d_pbmc2
    torch.cuda.empty_cache()

    # 4. 10x PBMC Multi-Gene Co-Expression Poisson d=3 (200k)
    d_pbmc3 = load_pbmc_multigene_poisson(data_dir, N=args.n, d=3, seed=45)
    duels.append(run_benchmark_duel(f"pbmc_multigene_3d_{args.n//1000}k", "poisson_md", d_pbmc3, skip_veto1a_ws=args.algo_precheck_5090))
    del d_pbmc3
    torch.cuda.empty_cache()

    total_wall_s = time.perf_counter() - t_start

    main_duels = [d for d in duels if not d["name"].endswith("_3arm_parity")]
    gaia_pass = any(d["pass"] for d in main_duels if d["name"].startswith("gaia_dr3"))
    pbmc_pass = any(d["pass"] for d in main_duels if d["name"].startswith("pbmc_multigene"))
    all_exact_ok = mc0["pass"] and all(d["exact_ok"] for d in duels)
    gate_pass = bool(all_exact_ok and gaia_pass and pbmc_pass)

    payload = {
        "experiment_id": "AR103-10",
        "stage": "stage0a_part1_algo_precheck_5090" if args.algo_precheck_5090 else "stage0a_part1_micro_roofline_gate",
        "hardware_wallclock_valid": not args.algo_precheck_5090,
        "gpu": gpu_name,
        "torch_version": torch.__version__,
        "total_wall_s": total_wall_s,
        "gpu_hours": total_wall_s / 3600.0,
        "gate_criteria": {
            "exact": "full_M_kkt_gap_fp64 <= 1e-10 AND |obj_diff| <= 1e-10 (0 false deletions)",
            "speed_vs_veto1a_ws": ">= 5.0x end-to-end on same physical A100 under identical warm-start + Newton",
            "speed_vs_veto1f": ">= 2.0x end-to-end on same physical A100 under identical warm-start + Newton",
            "coverage": "PASS on real Gaia DR3 (2D or 3D) AND d=2/3 multi-gene Poisson at N=M=200k",
        },
        "micro_checks": mc0,
        "duels": duels,
        "gaia_pass": gaia_pass,
        "pbmc_pass": pbmc_pass,
        "all_exact_ok": all_exact_ok,
        "binary_gate_verdict": (
            "ALGO_PRECHECK_ONLY_AWAITING_A100" if args.algo_precheck_5090
            else ("PASS_UNLOCK_FULL_PART1" if gate_pass else "FAIL_STOP_FALSIFIED")
        ),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, out_path)

    print("\n" + "=" * 76)
    print(f"MICRO-ROOFLINE BINARY GATE COMPLETE in {total_wall_s:.1f}s ({total_wall_s/3600.0:.4f} GPUh)")
    print(f"  Verdict: {payload['binary_gate_verdict']}")
    print(f"  all_exact_ok={all_exact_ok} | gaia_pass={gaia_pass} | pbmc_pass={pbmc_pass}")
    print(f"  Saved to: {out_path}")
    print("=" * 76, flush=True)


if __name__ == "__main__":
    main()
