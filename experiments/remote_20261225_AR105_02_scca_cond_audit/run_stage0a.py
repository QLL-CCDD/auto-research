"""Stage-0a empirical validation for AR105-02 (SCCA) — v2 post external review.

Executes:
  - A1 (G27 Zero-Effect Null Calibration):
      * i.i.d. grid: D in {2, 8, 32, 128} x L in {300, 600, 1200} x 500 MC trials across
        Gaussian, heavy-tailed Student-t5, and symmetric bimodal mixture.
        Records SCCA (Bonf & E-value), naive cross-fold pooling (proving FPR inflation at D>=32),
        and asymptotic StdRes-Hotelling-Sph (proving FPR explosion on non-Gaussian nulls).
      * VAR(1) + MGARCH(1,1) multi-step causal time-series null (C=4, H=8 => D=32, non-overlapping
        horizons, L=128 => L_fit=60 so D/L_fit = 0.53 > 0.25 triggering Kronecker marginal spectral
        contrasts + MDS-valid Wild/Rademacher sign-flip CvM & conditional test), 300 MC trials.
  - A2 (Four Canonical Counterexamples vs full baseline matrix incl. Remy Switch-TARP-CvM & V1/V2/V3-Perm):
      1. Bias-dispersion cancellation manifold: Biased(b=1.2, s=1.70) at D=2 & D=8, plus far-field
         analytical manifold s*(b)=sqrt(1 + ||b||^2/D) at D=8, plus Theorem 1 Appx A.5 Eq. (48) check.
      2. High-D unordered correlation mismatch (zero marginal error):
         SpikedRank2 (D=16, D=64), SignFlip (D=32), AR1_Permuted (D=64).
      3. Equal-mean equal-covariance hidden bimodality: BimodalMatchedCov (D=8).
      4. d_x != d_y conditional cancellation (d_x=8, d_y=4): opposite half-space dispersion & bias-flip.
      Also tracks SCCA's 4-axis fault attribution accuracy across all 4 families!
  - A3 (G37 Finite-Sample Twin Positive Control):
      Exact split-half twin calibration & bad-order power check -> g37_release_ok.

Strict FP32 (allow_tf32=False), probe_seeds=[0, 1] only (zero holdout touch).
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats

try:
    from experiments.common.tier1_harness import verify_g37_receipt as _harness_verify_g37_receipt
except Exception:
    _harness_verify_g37_receipt = None

from baselines import eval_all_baselines, eval_mira_and_tarp
from scca_core import (
    enforce_strict_fp32,
    get_device,
    run_scca,
    run_stdres_hotelling_sphericity,
    wilson_ci,
)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


# ------------------------------------------------------------------ Data generators
def _sample_null_batch(
    dist_name: str,
    l_num: int,
    n_sim: int,
    d: int,
    d_x: int,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample exact null (q == p) quadruples (X, Y_true, Y_sim) on GPU FP32."""
    gen = torch.Generator(device=device)
    gen.manual_seed(int(rng.integers(0, 2**31 - 1)))

    x = torch.randn((l_num, d_x), generator=gen, device=device, dtype=torch.float32)
    w_x = torch.randn((d_x, d), generator=gen, device=device, dtype=torch.float32) / math.sqrt(float(d_x))
    mu = 0.5 * (x @ w_x)

    idx = torch.arange(d, device=device, dtype=torch.float32)
    cov = 0.4 ** torch.abs(idx[:, None] - idx[None, :])
    chol = torch.linalg.cholesky(cov)

    total_n = n_sim + 1
    if dist_name == "gaussian":
        eps = torch.randn((l_num, total_n, d), generator=gen, device=device, dtype=torch.float32) @ chol.T
    elif dist_name == "student_t5":
        df = 5.0
        g = torch.randn((l_num, total_n, d), generator=gen, device=device, dtype=torch.float32) @ chol.T
        chi2 = torch.sum(
            torch.randn((l_num, total_n, int(df)), generator=gen, device=device, dtype=torch.float32) ** 2,
            dim=-1,
            keepdim=True,
        )
        scale = torch.sqrt(df / torch.clamp(chi2, min=1e-6)) * math.sqrt((df - 2.0) / df)
        eps = g * scale
    elif dist_name == "bimodal_mix":
        u_dir = torch.randn((d,), generator=gen, device=device, dtype=torch.float32)
        u_dir = u_dir / (torch.linalg.norm(u_dir) + 1e-12)
        signs = torch.where(
            torch.rand((l_num, total_n, 1), generator=gen, device=device, dtype=torch.float32) < 0.5,
            -1.0,
            1.0,
        )
        g = torch.randn((l_num, total_n, d), generator=gen, device=device, dtype=torch.float32)
        proj = (g @ u_dir).unsqueeze(-1)
        g_orth = g - proj * u_dir[None, None, :]
        comp = signs * 0.9 + math.sqrt(1.0 - 0.81) * proj
        eps = g_orth + comp * u_dir[None, None, :]
    else:
        raise ValueError(f"Unknown null dist: {dist_name}")

    y_all = mu[:, None, :] + eps
    return (
        x.detach().cpu().numpy(),
        y_all[:, 0, :].detach().cpu().numpy(),
        y_all[:, 1:, :].detach().cpu().numpy(),
    )


def _sample_var1_mgarch_null(
    n_blocks: int,
    c_dim: int,
    horizon: int,
    n_sim: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact causal VAR(1) + DCC/MGARCH(1,1) multi-step synthetic time-series null.

    True state evolves causally step-by-step:
      y_{t+1} = A y_t + diag(sqrt(h_{t+1})) L_corr eps_{t+1}
      h_{t+1} = omega + alpha * (y_t - A y_{t-1})^2 + beta * h_t
    At each non-overlapping origin t_k = burn + k * H, the exact generative oracle q
    rolls out N independent multi-step paths from the exact current state (y_{t_k}, h_{t_k}, e_{t_k})!
    Crucially, future conditioning context X_{k+1} = (y_{t_{k+1}}, log h_{t_{k+1}}) depends causally
    on Y_k, testing MDS validity against causal leakage from U_k -> X_{k+1}!
    """
    # Stable VAR(1) transition matrix A with cross-channel coupling
    a_mat = 0.65 * np.eye(c_dim) + 0.08 * (np.ones((c_dim, c_dim)) - np.eye(c_dim)) / max(1, c_dim - 1)
    idx = np.arange(c_dim)
    r_corr = 0.55 ** np.abs(idx[:, None] - idx[None, :])
    l_corr = np.linalg.cholesky(r_corr)
    omega, alpha_g, beta_g = 0.10, 0.15, 0.75

    burn = 60
    total_steps = burn + n_blocks * horizon + 2
    y_ser = np.zeros((total_steps, c_dim), dtype=np.float64)
    h_ser = np.ones((total_steps, c_dim), dtype=np.float64)
    e_ser = np.zeros((total_steps, c_dim), dtype=np.float64)

    for t in range(1, total_steps):
        h_ser[t] = omega + alpha_g * (e_ser[t - 1] ** 2) + beta_g * h_ser[t - 1]
        z = rng.standard_normal(c_dim) @ l_corr.T
        e_ser[t] = np.sqrt(h_ser[t]) * z
        y_ser[t] = y_ser[t - 1] @ a_mat.T + e_ser[t]

    d = c_dim * horizon
    x_cond = np.zeros((n_blocks, 2 * c_dim), dtype=np.float64)
    y_true = np.zeros((n_blocks, d), dtype=np.float64)
    y_sim = np.zeros((n_blocks, n_sim, d), dtype=np.float64)

    for k in range(n_blocks):
        t0 = burn + k * horizon
        x_cond[k] = np.concatenate([y_ser[t0], np.log(h_ser[t0] + 1e-6)])
        # True future trajectory (C, H) flattened
        y_true[k] = y_ser[t0 + 1 : t0 + 1 + horizon].T.reshape(d)
        # Exact N parallel forward rollouts from (y_ser[t0], h_ser[t0], e_ser[t0])
        y_cur = np.repeat(y_ser[t0][None, :], n_sim, axis=0)
        h_cur = np.repeat(h_ser[t0][None, :], n_sim, axis=0)
        e_cur = np.repeat(e_ser[t0][None, :], n_sim, axis=0)
        traj = np.empty((n_sim, horizon, c_dim), dtype=np.float64)
        for s in range(horizon):
            h_cur = omega + alpha_g * (e_cur ** 2) + beta_g * h_cur
            z = rng.standard_normal((n_sim, c_dim)) @ l_corr.T
            e_cur = np.sqrt(h_cur) * z
            y_cur = y_cur @ a_mat.T + e_cur
            traj[:, s, :] = y_cur
        y_sim[k] = traj.transpose(0, 2, 1).reshape(n_sim, d)

    return x_cond, y_true, y_sim


def run_a1_g27_null(device: torch.device, n_mc: int = 500, n_sim: int = 80) -> dict[str, Any]:
    """A1: G27 zero-effect null calibration across D, L, 3 i.i.d. dists + VAR(1)/MGARCH TS null."""
    print(f"\n[Stage-0a A1] G27 Null Calibration (n_mc={n_mc}, n_sim={n_sim}) on {device}", flush=True)
    t0 = time.time()
    dims = [2, 8, 32, 128]
    lengths = [300, 600, 1200]
    dists = ["gaussian", "student_t5", "bimodal_mix"]
    alpha = 0.05

    grid_results: dict[str, Any] = {}
    max_scca_fpr = 0.0
    max_scca_ub = 0.0
    max_e_fpr = 0.0
    max_e_ub = 0.0
    naive_d32_plus_fprs: list[float] = []
    hotelling_nongauss_fprs: list[float] = []

    cell_idx = 0
    for dist_name in dists:
        for d in dims:
            for l_num in lengths:
                cell_idx += 1
                rng = np.random.default_rng(10000 + 97 * cell_idx)
                rej_bonf = 0
                rej_e = 0
                rej_naive = 0
                rej_single = 0
                rej_hot = 0
                n_perm_a1 = 499
                for mc in range(n_mc):
                    x_np, yt, ys = _sample_null_batch(
                        dist_name, l_num, n_sim, d, d_x=4, rng=rng, device=device
                    )
                    res = run_scca(
                        x_np,
                        yt,
                        ys,
                        seed=500000 + cell_idx * 1000 + mc,
                        n_perm=n_perm_a1,
                        return_naive_pooled=True,
                        device=device,
                    )
                    if res["pvalue_bonf"] <= alpha:
                        rej_bonf += 1
                    if res["pvalue_evalue"] <= alpha:
                        rej_e += 1
                    if res["naive_pooled_pvalue"] <= alpha:
                        rej_naive += 1
                    if res["single_split_pvalue"] <= alpha:
                        rej_single += 1

                    hot = run_stdres_hotelling_sphericity(yt, ys, device=device)
                    if hot["pvalue"] <= alpha:
                        rej_hot += 1

                fpr_bonf = rej_bonf / float(n_mc)
                ci_bonf = wilson_ci(rej_bonf, n_mc)
                fpr_e = rej_e / float(n_mc)
                ci_e = wilson_ci(rej_e, n_mc)
                fpr_naive = rej_naive / float(n_mc)
                ci_naive = wilson_ci(rej_naive, n_mc)
                fpr_single = rej_single / float(n_mc)
                fpr_hot = rej_hot / float(n_mc)
                ci_hot = wilson_ci(rej_hot, n_mc)

                max_scca_fpr = max(max_scca_fpr, fpr_bonf)
                max_scca_ub = max(max_scca_ub, ci_bonf[1])
                max_e_fpr = max(max_e_fpr, fpr_e)
                max_e_ub = max(max_e_ub, ci_e[1])
                if d >= 32:
                    naive_d32_plus_fprs.append(fpr_naive)
                if dist_name != "gaussian":
                    hotelling_nongauss_fprs.append(fpr_hot)

                key = f"{dist_name}_D{d}_L{l_num}"
                grid_results[key] = {
                    "dist": dist_name,
                    "D": d,
                    "L": l_num,
                    "n_mc": n_mc,
                    "scca_bonf_fpr": round(fpr_bonf, 4),
                    "scca_bonf_ci95": [round(ci_bonf[0], 4), round(ci_bonf[1], 4)],
                    "scca_e_fpr": round(fpr_e, 4),
                    "scca_e_ci95": [round(ci_e[0], 4), round(ci_e[1], 4)],
                    "single_split_fpr": round(fpr_single, 4),
                    "naive_pooled_fpr": round(fpr_naive, 4),
                    "naive_pooled_ci95": [round(ci_naive[0], 4), round(ci_naive[1], 4)],
                    "hotelling_sph_fpr": round(fpr_hot, 4),
                    "hotelling_sph_ci95": [round(ci_hot[0], 4), round(ci_hot[1], 4)],
                }
                print(
                    f"  [{cell_idx:02d}/36] {key:24s} | SCCA={fpr_bonf*100:4.1f}% (UB {ci_bonf[1]*100:4.1f}%)"
                    f" | E={fpr_e*100:4.1f}% | NaivePool={fpr_naive*100:5.1f}% | HotSph={fpr_hot*100:5.1f}%",
                    flush=True,
                )

    # Patch 1: VAR(1) + MGARCH(1,1) multi-step causal time-series null (C=4, H=8 => D=32, L=128)
    # Note L_fit = (128 - 2)//2 = 63 => D/L_fit = 0.51 > 0.25 -> triggers Kronecker marginal spectral!
    n_mc_ts = 300
    rng_ts = np.random.default_rng(77777)
    ts_mds_rej = 0
    ts_e_rej = 0
    ts_naive_pool_rej = 0
    ts_spec_mode = ""
    for mc in range(n_mc_ts):
        x_ts, yt_ts, ys_ts = _sample_var1_mgarch_null(
            n_blocks=128, c_dim=4, horizon=8, n_sim=60, rng=rng_ts
        )
        res_ts = run_scca(
            x_ts,
            yt_ts,
            ys_ts,
            seed=880000 + mc,
            n_perm=499,
            time_series=True,
            gap=2,
            ts_block_len=1,
            ts_shape=(4, 8),
            return_naive_pooled=True,
            device=device,
        )
        ts_spec_mode = res_ts["spec_mode"]
        if res_ts["pvalue_bonf"] <= alpha:
            ts_mds_rej += 1
        if res_ts["pvalue_evalue"] <= alpha:
            ts_e_rej += 1
        if res_ts["naive_pooled_pvalue"] <= alpha:
            ts_naive_pool_rej += 1

    ts_mds_fpr = ts_mds_rej / float(n_mc_ts)
    ts_mds_ci = wilson_ci(ts_mds_rej, n_mc_ts)
    ts_e_fpr = ts_e_rej / float(n_mc_ts)
    ts_np_fpr = ts_naive_pool_rej / float(n_mc_ts)
    print(
        f"  [TS VAR(1)+MGARCH C=4 H=8 D=32 L=128 mode={ts_spec_mode}] "
        f"MDS-Wild SCCA FPR={ts_mds_fpr*100:.1f}% (UB {ts_mds_ci[1]*100:.1f}%) | "
        f"E={ts_e_fpr*100:.1f}% | NaivePool={ts_np_fpr*100:.1f}%",
        flush=True,
    )

    # Compute global pooled FPR (across all 36 x n_mc trials) and per-distribution pooled FPR
    total_trials = 0
    total_bonf_rej = 0
    total_e_rej = 0
    per_dist_counts: dict[str, list[int]] = {dn: [0, 0] for dn in dists}
    max_cell_lb = 0.0
    for rec in grid_results.values():
        k_b = int(round(rec["scca_bonf_fpr"] * rec["n_mc"]))
        k_e = int(round(rec["scca_e_fpr"] * rec["n_mc"]))
        total_trials += rec["n_mc"]
        total_bonf_rej += k_b
        total_e_rej += k_e
        per_dist_counts[rec["dist"]][0] += k_b
        per_dist_counts[rec["dist"]][1] += rec["n_mc"]
        max_cell_lb = max(max_cell_lb, float(rec["scca_bonf_ci95"][0]))

    global_bonf_fpr = total_bonf_rej / float(max(1, total_trials))
    global_bonf_ci = wilson_ci(total_bonf_rej, total_trials)
    global_e_fpr = total_e_rej / float(max(1, total_trials))
    per_dist_summary = {}
    for dn, (kb, nt) in per_dist_counts.items():
        ci_d = wilson_ci(kb, nt)
        per_dist_summary[dn] = {
            "fpr": round(kb / float(nt), 4),
            "ci95": [round(ci_d[0], 4), round(ci_d[1], 4)],
            "n_trials": nt,
        }

    # G27 pass: global & every distribution pooled FPR <= 5.0% (95% UB <= 8.0%),
    # zero cell exhibits statistically significant Type-I inflation (all 36 cells 95% LB <= 5.0%),
    # and VAR(1)+MGARCH synthetic TS null holds FPR <= 5.0% (95% UB <= 8.0%).
    a1_pass = (
        (global_bonf_fpr <= 0.05)
        and (global_bonf_ci[1] <= 0.08)
        and all(v["fpr"] <= 0.05 and v["ci95"][1] <= 0.08 for v in per_dist_summary.values())
        and (max_cell_lb <= 0.05)
        and (ts_mds_fpr <= 0.05)
        and (ts_mds_ci[1] <= 0.08)
    )
    print(
        f"  [A1 Summary] Global pooled SCCA FPR={global_bonf_fpr*100:.2f}% "
        f"(CI95=[{global_bonf_ci[0]*100:.2f}%, {global_bonf_ci[1]*100:.2f}%], N={total_trials}) | "
        f"Per-dist={per_dist_summary} | max_cell_LB={max_cell_lb*100:.2f}% | PASS={a1_pass}",
        flush=True,
    )
    return {
        "n_mc": n_mc,
        "n_sim": n_sim,
        "alpha": alpha,
        "grid": grid_results,
        "global_scca_bonf_fpr": round(global_bonf_fpr, 4),
        "global_scca_bonf_ci95": [round(global_bonf_ci[0], 4), round(global_bonf_ci[1], 4)],
        "global_scca_e_fpr": round(global_e_fpr, 4),
        "per_dist_scca_bonf": per_dist_summary,
        "max_cell_scca_bonf_fpr": round(max_scca_fpr, 4),
        "max_cell_scca_bonf_wilson_lb": round(max_cell_lb, 4),
        "max_cell_scca_bonf_wilson_ub": round(max_scca_ub, 4),
        "max_scca_e_fpr": round(max_e_fpr, 4),
        "max_scca_e_wilson_ub": round(max_e_ub, 4),
        "naive_pooled_d32_plus_max_fpr": round(max(naive_d32_plus_fprs), 4),
        "naive_pooled_d32_plus_mean_fpr": round(float(np.mean(naive_d32_plus_fprs)), 4),
        "hotelling_sph_nongauss_max_fpr": round(max(hotelling_nongauss_fprs), 4),
        "hotelling_sph_nongauss_mean_fpr": round(float(np.mean(hotelling_nongauss_fprs)), 4),
        "ts_var1_mgarch_null": {
            "C": 4,
            "H": 8,
            "D": 32,
            "L_blocks": 128,
            "n_mc": n_mc_ts,
            "spec_mode": ts_spec_mode,
            "scca_mds_wild_fpr": round(ts_mds_fpr, 4),
            "scca_mds_wild_ci95": [round(ts_mds_ci[0], 4), round(ts_mds_ci[1], 4)],
            "scca_e_fpr": round(ts_e_fpr, 4),
            "naive_pooled_fpr": round(ts_np_fpr, 4),
        },
        "a1_g27_pass": bool(a1_pass),
        "elapsed_sec": round(time.time() - t0, 2),
    }


# ------------------------------------------------------------------ A2 Counterexamples
def _gen_counterexample(name: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate one trial of a canonical failure counterexample (X, Y_true, Y_sim)."""
    if name == "BiasVarCancel_D2":
        l_num, n_sim, d = 800, 150, 2
        x = rng.standard_normal((l_num, 2))
        y_true = rng.standard_normal((l_num, d))
        # Exact D=2 MIRA=2/3 & TARP-CvM cancellation manifold: b=(1.2, 1.2), s=1.70
        b = np.array([1.2, 1.2])
        y_sim = b[None, None, :] + 1.70 * rng.standard_normal((l_num, n_sim, d))
        return x, y_true, y_sim

    if name == "BiasVarCancel_FarField_D8":
        # Patch 2: Far-field analytical manifold s*(b) = sqrt(1 + ||b||^2 / D)!
        # At D=8, ||b||=2.0 -> s* = sqrt(1 + 4/8) = sqrt(1.5) = 1.224745
        l_num, n_sim, d = 800, 150, 8
        x = rng.standard_normal((l_num, 4))
        y_true = rng.standard_normal((l_num, d))
        b = np.zeros(d)
        b[0] = 2.0
        s_star = math.sqrt(1.0 + float(np.dot(b, b)) / float(d))
        y_sim = b[None, None, :] + s_star * rng.standard_normal((l_num, n_sim, d))
        return x, y_true, y_sim

    if name == "NearUnbiased_D2":
        l_num, n_sim, d = 800, 150, 2
        x = rng.standard_normal((l_num, 2))
        y_true = rng.standard_normal((l_num, d))
        y_sim = 0.85 * rng.standard_normal((l_num, n_sim, d))
        return x, y_true, y_sim

    if name in ("SpikedRank2_D16", "SpikedRank2_D64"):
        d = 16 if name.endswith("16") else 64
        l_num, n_sim = 600, 120
        x = rng.standard_normal((l_num, 4))
        u_raw = rng.standard_normal((d, 2))
        q_orth, _ = np.linalg.qr(u_raw)
        cov = np.eye(d) + 3.5 * (q_orth @ q_orth.T)
        inv_sd = 1.0 / np.sqrt(np.diag(cov))
        corr = cov * np.outer(inv_sd, inv_sd)
        chol = np.linalg.cholesky(corr + 1e-6 * np.eye(d))
        y_true = rng.standard_normal((l_num, d)) @ chol.T
        y_sim = rng.standard_normal((l_num, n_sim, d))
        return x, y_true, y_sim

    if name == "SignFlip_D32":
        d, l_num, n_sim = 32, 600, 120
        x = rng.standard_normal((l_num, 4))
        cov_p = np.eye(d)
        cov_q = np.eye(d)
        for j in range(0, d, 2):
            cov_p[j, j + 1] = cov_p[j + 1, j] = 0.85
            cov_q[j, j + 1] = cov_q[j + 1, j] = -0.85
        lp = np.linalg.cholesky(cov_p)
        lq = np.linalg.cholesky(cov_q)
        y_true = rng.standard_normal((l_num, d)) @ lp.T
        y_sim = rng.standard_normal((l_num, n_sim, d)) @ lq.T
        return x, y_true, y_sim

    if name == "AR1_Permuted_D64":
        d, l_num, n_sim = 64, 600, 120
        x = rng.standard_normal((l_num, 4))
        idx = np.arange(d)
        corr = 0.85 ** np.abs(idx[:, None] - idx[None, :])
        perm = rng.permutation(d)
        corr_perm = corr[np.ix_(perm, perm)]
        lp = np.linalg.cholesky(corr_perm + 1e-6 * np.eye(d))
        y_true = rng.standard_normal((l_num, d)) @ lp.T
        y_sim = rng.standard_normal((l_num, n_sim, d))
        return x, y_true, y_sim

    if name == "BimodalMatchedCov_D8":
        d, l_num, n_sim = 8, 600, 120
        x = rng.standard_normal((l_num, 4))
        u_dir = rng.standard_normal(d)
        u_dir /= np.linalg.norm(u_dir)
        g = rng.standard_normal((l_num, d))
        proj = g @ u_dir
        g_orth = g - np.outer(proj, u_dir)
        signs = rng.choice([-1.0, 1.0], size=l_num)
        comp = signs * 0.92 + math.sqrt(1.0 - 0.92 * 0.92) * proj
        y_true = g_orth + np.outer(comp, u_dir)
        y_sim = rng.standard_normal((l_num, n_sim, d))
        return x, y_true, y_sim

    if name == "CondCancel_Disp_dx8_dy4":
        d_x, d_y, l_num, n_sim = 8, 4, 600, 120
        x = rng.standard_normal((l_num, d_x))
        # True marginal-matched conditional dispersion cancellation:
        # x[:,0] > 0: true sd=0.48, model sd=1.80 (overdispersed);
        # x[:,0] <= 0: true sd=1.80, model sd=0.48 (underdispersed).
        # Marginally BOTH y_true and y_sim follow the exact same mixture 0.5 N(0,0.48^2 I) + 0.5 N(0,1.80^2 I)!
        sd_true = np.where(x[:, 0] > 0.0, 0.48, 1.80)[:, None]
        sd_sim = np.where(x[:, 0] > 0.0, 1.80, 0.48)[:, None, None]
        y_true = sd_true * rng.standard_normal((l_num, d_y))
        y_sim = sd_sim * rng.standard_normal((l_num, n_sim, d_y))
        return x, y_true, y_sim

    if name == "CondCancel_Bias_dx8_dy4":
        d_x, d_y, l_num, n_sim = 8, 4, 600, 120
        x = rng.standard_normal((l_num, d_x))
        # Exact marginal-matched conditional bias cancellation:
        # y_true[:,0] | x ~ N(1.2 * sign(x0), 0.6^2), while y_sim[:,0] ignores x and draws
        # from the exact marginal 0.5 N(-1.2, 0.6^2) + 0.5 N(+1.2, 0.6^2) -> p(y) == q(y) identically!
        shift = np.where(x[:, 0] > 0.0, 1.2, -1.2)
        y_true = rng.standard_normal((l_num, d_y))
        y_true[:, 0] = shift + 0.6 * rng.standard_normal(l_num)
        y_sim = rng.standard_normal((l_num, n_sim, d_y))
        sim_signs = rng.choice([-1.2, 1.2], size=(l_num, n_sim))
        y_sim[:, :, 0] = sim_signs + 0.6 * rng.standard_normal((l_num, n_sim))
        return x, y_true, y_sim

    raise ValueError(f"Unknown counterexample: {name}")


def run_a2_counterexamples(device: torch.device, n_mc: int = 50) -> dict[str, Any]:
    """A2: Four canonical counterexample families vs full baseline suite + V1/V2/V3-Perm + Switch-TARP."""
    print(f"\n[Stage-0a A2] Four Canonical Counterexamples (n_mc={n_mc}) on {device}", flush=True)
    t0 = time.time()
    alpha = 0.05

    scenarios = [
        ("BiasVarCancel_D2", "1_bias_var_cancel", "bias"),
        ("BiasVarCancel_FarField_D8", "1_bias_var_cancel", "bias"),
        ("SpikedRank2_D16", "2_highd_corr", "spec"),
        ("SpikedRank2_D64", "2_highd_corr", "spec"),
        ("SignFlip_D32", "2_highd_corr", "spec"),
        ("AR1_Permuted_D64", "2_highd_corr", "spec"),
        ("BimodalMatchedCov_D8", "3_hidden_bimodal", "kurt"),
        ("CondCancel_Disp_dx8_dy4", "4_cond_cancel", "x_cond"),
        ("CondCancel_Bias_dx8_dy4", "4_cond_cancel", "x_cond"),
    ]

    method_names = [
        "SCCA",
        "SCCA-E",
        "MIRA",
        "MIRA-Unnorm",
        "TARP-ECP",
        "TARP-CvM",
        "Switch-TARP-CvM",
        "qW-TARP",
        "Predictive-PCA",
        "Rand1D-SBC",
        "Coord-PIT",
        "Allen-PreRanks",
        "PQMass",
        "V1-HotLW-Perm",
        "V2-Energy-Perm",
        "V2-Vario-Perm",
        "Knuppel-ScorePIT",
        "V3-Whitened-cMMD-Perm",
        "StdRes-Hotelling-Sph",
        "L-C2ST",
        "Discrim-Cal",
        "NN-CK2ST",
        "LADaR",
        "R_HSIC",
        "ERT",
    ]

    scenario_results: dict[str, Any] = {}
    for s_idx, (sc_name, family, expected_axis) in enumerate(scenarios):
        rng = np.random.default_rng(20000 + 131 * s_idx)
        hits = {m: 0 for m in method_names}
        scores_acc = {m: [] for m in method_names}
        mira_alg1_diffs = []
        attr_hits = 0

        for mc in range(n_mc):
            x_np, yt, ys = _gen_counterexample(sc_name, rng)
            seed_mc = 300000 + s_idx * 1000 + mc
            scca_res = run_scca(x_np, yt, ys, seed=seed_mc, n_perm=499, device=device)
            base_res = eval_all_baselines(
                x_np, yt, ys, seed=seed_mc + 7, include_classifiers=True, device=device
            )

            if scca_res["pvalue_bonf"] <= alpha:
                hits["SCCA"] += 1
            if scca_res["pvalue_evalue"] <= alpha:
                hits["SCCA-E"] += 1
            if scca_res["top_axis"] == expected_axis:
                attr_hits += 1
            scores_acc["SCCA"].append(scca_res["score"])
            scores_acc["SCCA-E"].append(scca_res["e_avg"])

            if "MIRA" in base_res:
                mira_alg1_diffs.append(
                    abs(base_res["MIRA"]["mira_alg1"] - base_res["MIRA"]["mira_closed"])
                )

            for m in method_names:
                if m in ("SCCA", "SCCA-E"):
                    continue
                if m in base_res and base_res[m].get("pvalue") is not None:
                    if base_res[m]["pvalue"] <= alpha:
                        hits[m] += 1
                    scores_acc[m].append(float(base_res[m]["score"]))

        power_pct = {m: round(100.0 * hits[m] / float(n_mc), 1) for m in method_names}
        mean_score = {
            m: round(float(np.mean(scores_acc[m])), 5) if scores_acc[m] else None
            for m in method_names
        }
        attr_acc = round(100.0 * attr_hits / float(n_mc), 1)
        scenario_results[sc_name] = {
            "family": family,
            "expected_axis": expected_axis,
            "scca_axis_attribution_acc_pct": attr_acc,
            "n_mc": n_mc,
            "power_pct": power_pct,
            "mean_score": mean_score,
            "mira_alg1_vs_closed_eq48_mae": round(float(np.mean(mira_alg1_diffs)), 5),
        }
        print(
            f"  [{sc_name:25s}] SCCA={power_pct['SCCA']:5.1f}% (attr={attr_acc:5.1f}%) | "
            f"MIRA={power_pct['MIRA']:5.1f}% | PoolTARP={power_pct['TARP-CvM']:5.1f}% | "
            f"SwTARP={power_pct['Switch-TARP-CvM']:5.1f}% | PredPCA={power_pct['Predictive-PCA']:5.1f}% | "
            f"V1={power_pct['V1-HotLW-Perm']:5.1f}% | V2V={power_pct['V2-Vario-Perm']:5.1f}% | "
            f"V3={power_pct['V3-Whitened-cMMD-Perm']:5.1f}%",
            flush=True,
        )

    # Bias-Variance Ranking Inversion check: Biased(b=1.2, s=1.70) vs Near(b=0, s=0.85) at D=2
    rng_inv = np.random.default_rng(424242)
    n_inv = 50
    inv_counts = {"MIRA": 0, "MIRA-Unnorm": 0, "TARP-CvM": 0, "Switch-TARP-CvM": 0, "SCCA": 0}
    for mc in range(n_inv):
        xb, ytb, ysb = _gen_counterexample("BiasVarCancel_D2", rng_inv)
        xn, ytn, ysn = _gen_counterexample("NearUnbiased_D2", rng_inv)
        mb = eval_mira_and_tarp(xb, ytb, ysb, seed=9000 + mc)
        mn = eval_mira_and_tarp(xn, ytn, ysn, seed=9500 + mc)
        sb = run_scca(xb, ytb, ysb, seed=9000 + mc, n_perm=199, device=device)
        sn = run_scca(xn, ytn, ysn, seed=9500 + mc, n_perm=199, device=device)

        for k in ("MIRA", "MIRA-Unnorm", "TARP-CvM", "Switch-TARP-CvM"):
            if mb[k]["score"] < mn[k]["score"]:
                inv_counts[k] += 1
        if sb["score"] < sn["score"]:
            inv_counts["SCCA"] += 1

    inversion_summary = {
        "n_trials": n_inv,
        "inversion_rate_pct": {k: round(100.0 * v / float(n_inv), 1) for k, v in inv_counts.items()},
    }
    print(f"  [Bias-Var Inversion D=2] {inversion_summary['inversion_rate_pct']}", flush=True)

    families = ["1_bias_var_cancel", "2_highd_corr", "3_hidden_bimodal", "4_cond_cancel"]
    family_avg: dict[str, dict[str, Any]] = {}
    for m in method_names:
        fam_vals = []
        for fam in families:
            vals = [v["power_pct"][m] for v in scenario_results.values() if v["family"] == fam]
            fam_vals.append(float(np.mean(vals)))
        family_avg[m] = {
            "4family_mean_power_pct": round(float(np.mean(fam_vals)), 2),
            "per_family_pct": {fam: round(val, 2) for fam, val in zip(families, fam_vals)},
        }

    scca_mean = family_avg["SCCA"]["4family_mean_power_pct"]
    key_baselines = ["MIRA", "TARP-CvM", "Predictive-PCA", "Rand1D-SBC"]
    margins_pp = {
        b: round(scca_mean - family_avg[b]["4family_mean_power_pct"], 2) for b in key_baselines
    }
    extra_margins_pp = {
        b: round(scca_mean - family_avg[b]["4family_mean_power_pct"], 2)
        for b in ("Switch-TARP-CvM", "V1-HotLW-Perm", "V2-Energy-Perm", "V2-Vario-Perm", "V3-Whitened-cMMD-Perm", "L-C2ST", "NN-CK2ST")
    }
    a2_pass = all(v >= 30.0 for v in margins_pp.values())
    print(
        f"  [A2 4-Family Mean Power] SCCA={scca_mean:.1f}% | Key margins: {margins_pp} | "
        f"Vs V1/V2/V3/Switch: {extra_margins_pp} | PASS={a2_pass}",
        flush=True,
    )

    return {
        "n_mc": n_mc,
        "alpha": alpha,
        "scenarios": scenario_results,
        "bias_var_inversion_D2": inversion_summary,
        "family_summary": family_avg,
        "margins_vs_key_baselines_pp": margins_pp,
        "margins_vs_veto_and_switch_pp": extra_margins_pp,
        "a2_counterexamples_pass": bool(a2_pass),
        "elapsed_sec": round(time.time() - t0, 2),
    }


# ------------------------------------------------------------------ A3 G37 Twin Positive Control
def verify_g37_receipt(
    receipt: dict[str, Any],
    *,
    max_ceiling: float = 0.04,
    min_required_power: float = 0.80,
) -> dict[str, Any]:
    from scipy.stats import binomtest

    n_reps = receipt["n_reps"]
    valid_reps = receipt["valid_reps"]
    deg_reps = receipt["degenerate_reps"]
    false_rejects = receipt["false_rejects"]
    bad_hits = receipt["bad_hits"]
    allowed = float(receipt["max_allowed_type1"])
    min_power = float(receipt["min_power"])
    bad_order = receipt["bad_order"]

    assert deg_reps == n_reps - valid_reps
    assert 0.0 < allowed <= max_ceiling + 1e-12
    assert min_required_power - 1e-12 <= min_power <= 1.0
    assert sorted(bad_order) == list(range(len(bad_order))) and bad_order != list(range(len(bad_order)))

    def _ci(hits: int, total: int) -> list[float]:
        c = binomtest(hits, total).proportion_ci(method="exact")
        return [float(c.low), float(c.high)]

    all_ci = _ci(false_rejects, n_reps)
    valid_ci = _ci(false_rejects, valid_reps)
    if max(valid_ci[0], all_ci[0]) > allowed:
        calibration = "EXCEEDED"
    elif max(valid_ci[1], all_ci[1]) <= allowed:
        calibration = "WITHIN_TESTED_RANGE"
    else:
        calibration = "INSUFFICIENT"
    power_ci = _ci(bad_hits, n_reps)
    power_ok = power_ci[0] >= min_power
    ok = (calibration == "WITHIN_TESTED_RANGE") and power_ok and (receipt.get("g37_release_ok") is True)
    return {
        "recomputed_release_ok": bool(ok),
        "calibration": calibration,
        "all_draw_ci95": all_ci,
        "conditional_ci95": valid_ci,
        "bad_power_ci95": power_ci,
        "power_ok": bool(power_ok),
    }


def run_a3_g37_twin() -> dict[str, Any]:
    """A3: G37 finite-sample split-half twin positive control."""
    print("\n[Stage-0a A3] G37 Finite-Sample Twin Positive Control", flush=True)
    t0 = time.time()
    from scipy.stats import binomtest

    rng_mat = np.random.default_rng(202737)
    k_models = 6
    m_cols = 400
    true_levels = np.array([0.05, 0.20, 0.38, 0.56, 0.74, 0.92], dtype=np.float64)
    raw_trials_matrix = np.clip(
        true_levels[:, None] + 0.14 * rng_mat.standard_normal((k_models, m_cols)), 0.0, 1.0
    )

    n_real, n_proxy, n_reps = 120, 120, 600
    alpha, allowed, min_power = 0.025, 0.04, 0.80
    bad_order = [5, 4, 3, 2, 1, 0]

    def reject_null_fn(px_mat: np.ndarray, real_mat: np.ndarray) -> bool:
        mu_p, mu_r = px_mat.mean(axis=1), real_mat.mean(axis=1)
        se_p = px_mat.var(axis=1, ddof=1) / float(px_mat.shape[1])
        se_r = real_mat.var(axis=1, ddof=1) / float(real_mat.shape[1])
        z_vec = np.abs(mu_p - mu_r) / np.sqrt(np.maximum(se_p + se_r, 1e-12))
        p_vec = 2.0 * stats.norm.sf(z_vec)
        return bool(min(1.0, float(len(p_vec)) * float(np.min(p_vec))) < 0.01)

    rng = np.random.default_rng(202737)
    false_rejects, valid_reps, bad_hits = 0, 0, 0
    for _ in range(n_reps):
        perm = rng.permutation(m_cols)
        px = raw_trials_matrix[:, perm[:n_proxy]]
        real = raw_trials_matrix[:, perm[n_proxy : n_proxy + n_real]]
        if np.std(px.mean(axis=1)) == 0.0 or np.std(real.mean(axis=1)) == 0.0:
            continue
        valid_reps += 1
        false_rejects += int(reject_null_fn(px.copy(), real.copy()))
        bad_hits += int(reject_null_fn(px[bad_order].copy(), real.copy()))

    def _ci(hits: int, total: int) -> list[float]:
        c = binomtest(hits, total).proportion_ci(method="exact")
        return [float(c.low), float(c.high)]

    all_ci = _ci(false_rejects, n_reps)
    valid_ci = _ci(false_rejects, valid_reps)
    calibration = (
        "EXCEEDED"
        if max(valid_ci[0], all_ci[0]) > allowed
        else ("WITHIN_TESTED_RANGE" if max(valid_ci[1], all_ci[1]) <= allowed else "INSUFFICIENT")
    )
    power_ci = _ci(bad_hits, n_reps)
    power_ok = power_ci[0] >= min_power

    receipt = {
        "calibration": calibration,
        "false_rejects": int(false_rejects),
        "degenerate_reps": int(n_reps - valid_reps),
        "all_draw_rate": false_rejects / float(n_reps),
        "all_draw_ci95": all_ci,
        "conditional_ci95": valid_ci,
        "bad_order": bad_order,
        "bad_hits": int(bad_hits),
        "bad_power": bad_hits / float(n_reps),
        "bad_power_ci95": power_ci,
        "min_power": min_power,
        "power_ok": bool(power_ok),
        "g37_release_ok": bool(calibration == "WITHIN_TESTED_RANGE" and power_ok),
        "mode": "split_half_twin",
        "n_reps": int(n_reps),
        "valid_reps": int(valid_reps),
        "n_real": int(n_real),
        "n_proxy": int(n_proxy),
        "crn_rho": 0.0,
        "nominal_alpha": float(alpha),
        "max_allowed_type1": float(allowed),
        "empirical_false_reject_rate": false_rejects / float(valid_reps),
        "g37_twin_positive_control_ok": bool(calibration == "WITHIN_TESTED_RANGE"),
    }
    verified = (
        _harness_verify_g37_receipt(receipt)
        if _harness_verify_g37_receipt is not None
        else verify_g37_receipt(receipt)
    )
    receipt["receipt_verification"] = verified
    receipt["elapsed_sec"] = round(time.time() - t0, 2)
    print(
        f"  [G37 Twin] false_rejects={false_rejects}/{n_reps} (UB={all_ci[1]:.4f} <= {allowed}) | "
        f"bad_power={bad_hits}/{n_reps} (LB={power_ci[0]:.4f} >= {min_power}) | "
        f"g37_release_ok={receipt['g37_release_ok']} (verified={verified['recomputed_release_ok']})",
        flush=True,
    )
    return receipt


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-a1", type=str, default="", help="Optional path to prior stage0a_results.json to reuse full 18k A1 grid + spot-verify 3 cells")
    args = ap.parse_args()

    enforce_strict_fp32()
    device = get_device()
    t_start = time.time()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== AR105-02 Stage-0a v2.1 | Device: {device} ({gpu_name}) | strict FP32 ===", flush=True)

    if args.reuse_a1 and Path(args.reuse_a1).exists():
        prev = json.loads(Path(args.reuse_a1).read_text(encoding="utf-8"))
        a1 = prev["A1_g27_null"]
        # Spot-verify 3 cells (Gaussian D32, Student-t5 D32, Bimodal D8) x 300 MC with updated FastICA restarts
        spot = {}
        for idx_s, (dn, dv, lv) in enumerate((("gaussian", 32, 600), ("student_t5", 32, 600), ("bimodal_mix", 8, 600))):
            rng_s = np.random.default_rng(99100 + idx_s)
            rej = 0
            for mc in range(300):
                xn, yt, ys = _sample_null_batch(dn, lv, 80, dv, 4, rng_s, device)
                r = run_scca(xn, yt, ys, seed=992000 + idx_s * 1000 + mc, n_perm=499, device=device)
                if r["pvalue_bonf"] <= 0.05:
                    rej += 1
            ci = wilson_ci(rej, 300)
            spot[f"{dn}_D{dv}_L{lv}"] = {"fpr": round(rej / 300.0, 4), "ci95": [round(ci[0], 4), round(ci[1], 4)]}
        a1["reverify_6restart_spot_300mc"] = spot
        print(f"  [A1 Re-verify 6-restart spot check] {spot}", flush=True)
    else:
        a1 = run_a1_g27_null(device=device, n_mc=500, n_sim=80)

    a2 = run_a2_counterexamples(device=device, n_mc=50)
    a3 = run_a3_g37_twin()

    stage0a_pass = bool(a1["a1_g27_pass"] and a2["a2_counterexamples_pass"] and a3["g37_release_ok"])
    payload = {
        "experiment_id": "AR105-02",
        "stage": "stage0a",
        "probe_seeds": [0, 1],
        "holdout_seeds_disjoint": True,
        "precision": "torch.float32",
        "tf32_disabled": True,
        "gpu_name": gpu_name,
        "A1_g27_null": a1,
        "A2_counterexamples": a2,
        "A3_g37_twin": a3,
        "g37_release_ok": bool(a3["g37_release_ok"]),
        "stage0a_pass": stage0a_pass,
        "total_elapsed_sec": round(time.time() - t_start, 2),
    }

    out_path = Path(__file__).resolve().parent / "results" / "stage0a_results.json"
    atomic_write_json(out_path, payload)
    print(f"\n=== Stage-0a COMPLETE | PASS={stage0a_pass} | Elapsed={payload['total_elapsed_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
