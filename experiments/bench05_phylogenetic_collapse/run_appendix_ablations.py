#!/usr/bin/env python3
"""
BENCH-05 Appendix Ablations & Theoretical Verification (0-GPU, FP64):
  1. Convergence & Wall-Clock Runtime of Iter-R^2-Kish-IRT (t = 1..12) on RB2 (188), RB1 (151), LiveBench (57).
  2. Hyperparameter Sensitivity Sweep over null chi^2 threshold c in {1.0, 2.706, 3.841, 6.635} and damping eta in {0.4, 0.6, 0.8}.
  3. Controlled Synthetic Ground-Truth Verification of Theorems 1-3 (Appendix only, strictly separated from real main tables):
     - Theorem 1: Clone Absorption attenuation factor vs exact (1 - alpha)^2 prediction.
     - Theorem 3: Shared phylogenetic noise correlation rho_f -> exact over-decisiveness multiplier kappa_f = (1 - rho_f)^(-1/2).
"""
from __future__ import annotations

import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy import optimize, special, stats

import sys
BASE = Path(r"c:\Users\33539\Desktop\auto\auto-research\experiments\bench05_phylogenetic_collapse")
sys.path.insert(0, str(BASE))
from run_irt_iter_kish_v2 import fit_1pl_irt_weighted, infer_lineage_general, load_livebench_matrix, residual_corr
from run_irt_r2_kish_v3 import iter_r2_kish_weights

DATA_DIR = BASE / "data"
OUT_DIR = BASE / "results"


def convergence_and_sensitivity() -> dict[str, Any]:
    rb2 = json.loads((DATA_DIR / "rb2_all_binary.json").read_text(encoding="utf-8"))
    rb2_m = sorted(rb2["models"].keys())
    nt = np.array([str(s).lower() != "ties" for s in rb2["meta"]["subset"]], dtype=bool)
    Y_rb2 = np.array([rb2["models"][m] for m in rb2_m], dtype=np.float64)[:, nt]

    rb1 = json.loads((DATA_DIR / "rb1_all_binary.json").read_text(encoding="utf-8"))
    rb1_m = sorted(rb1["models"].keys())
    Y_rb1 = np.array([rb1["models"][m] for m in rb1_m], dtype=np.float64)

    lb_m, Y_lb = load_livebench_matrix()

    def get_core_ref(models, Y):
        N = Y.shape[0]
        fams = [infer_lineage_general(m) for m in models]
        core_idx, seen = [], {}
        for i in sorted(range(N), key=lambda i: (1 if ("open_instruct_dev" in models[i] or "archangel" in models[i]) else 0, models[i])):
            f = fams[i]
            if f != "other" and seen.get(f, 0) < 2:
                core_idx.append(i); seen[f] = seen.get(f, 0) + 1
        _, b_ref = fit_1pl_irt_weighted(Y[core_idx], np.ones(len(core_idx)))
        return b_ref

    b_ref_rb2 = get_core_ref(rb2_m, Y_rb2)
    b_ref_rb1 = get_core_ref(rb1_m, Y_rb1)
    b_ref_lb = get_core_ref(lb_m, Y_lb)

    # 1. Convergence trajectory & runtime on RB2 (188 x 1763)
    N, M = Y_rb2.shape
    null_r2 = 3.841 / (M - 1)
    w = np.ones(N, dtype=np.float64)
    conv_trace = []
    t0 = time.perf_counter()
    for it in range(1, 13):
        th, b = fit_1pl_irt_weighted(Y_rb2, w, n_iter=25)
        C = residual_corr(Y_rb2, th, b)
        pos = np.maximum(0.0, C); np.fill_diagonal(pos, 0.0)
        r2_ex = np.maximum(0.0, pos * pos - null_r2) / (1.0 - null_r2)
        w_new = 1.0 / (1.0 + np.sum(r2_ex, axis=1)); w_new /= np.mean(w_new)
        w_next = 0.4 * w + 0.6 * w_new; w_next /= np.mean(w_next)
        dw = float(np.max(np.abs(w_next - w)))
        mae = float(np.mean(np.abs(b - b_ref_rb2)))
        w = w_next
        conv_trace.append({"iter": it, "max_dw": round(dw, 5), "rb2_1pl_mae": round(mae, 4), "elapsed_s": round(time.perf_counter() - t0, 3)})

    # Timing full 10-iter call on all 3 benchmarks
    runtimes = {}
    for name, Y in [("LiveBench_57", Y_lb), ("RB1_151", Y_rb1), ("RB2_188", Y_rb2)]:
        ts = time.perf_counter()
        iter_r2_kish_weights(Y, n_outer=10, c_null=3.841, damp=0.6)
        runtimes[name] = round(time.perf_counter() - ts, 3)

    # 2. Sensitivity sweep over c_null and damping on RB2, RB1, LiveBench
    c_sweep = []
    for c_val, clbl in [(1.0, "c=1.0 (unbiased)"), (2.706, "c=2.706 (p=0.10)"), (3.841, "c=3.841 (p=0.05, default)"), (6.635, "c=6.635 (p=0.01)")]:
        row = {"c_null": c_val, "label": clbl}
        for name, Y, bref in [("RB2", Y_rb2, b_ref_rb2), ("RB1", Y_rb1, b_ref_rb1), ("LiveBench", Y_lb, b_ref_lb)]:
            wc, _ = iter_r2_kish_weights(Y, n_outer=10, c_null=c_val, damp=0.6)
            _, bc = fit_1pl_irt_weighted(Y, wc)
            row[f"{name}_1pl_mae"] = round(float(np.mean(np.abs(bc - bref))), 4)
        c_sweep.append(row)

    damp_sweep = []
    for d_val in [0.4, 0.6, 0.8]:
        row = {"damp": d_val}
        for name, Y, bref in [("RB2", Y_rb2, b_ref_rb2), ("RB1", Y_rb1, b_ref_rb1), ("LiveBench", Y_lb, b_ref_lb)]:
            wd, _ = iter_r2_kish_weights(Y, n_outer=10, c_null=3.841, damp=d_val)
            _, bd = fit_1pl_irt_weighted(Y, wd)
            row[f"{name}_1pl_mae"] = round(float(np.mean(np.abs(bd - bref))), 4)
        damp_sweep.append(row)

    return {"convergence_trace_rb2": conv_trace, "cpu_runtimes_sec": runtimes, "c_null_sensitivity": c_sweep, "damping_sensitivity": damp_sweep}


def synthetic_theorem_verification() -> dict[str, Any]:
    """Verify closed-form constants in Theorem 1 (Clone Absorption) and Theorem 3 (Luce Over-Decisiveness)."""
    rng = np.random.default_rng(20261213)

    # Theorem 1 synthetic check: N_indep=10 independent families + k_clone siblings sharing latent family item-shift u_i ~ N(0, sigma_u^2)
    # In linearized probit/logit model, clone block fraction alpha = k / (10 + k) hijacks b_i by alpha * u_i,
    # shrinking the clones' own residual shift to (1 - alpha) * u_i => residual variance attenuation (1 - alpha)^2!
    M = 2000
    b_true = rng.normal(0.0, 1.0, size=M)
    u_clone = rng.normal(0.0, 1.2, size=M)  # lineage-specific item shift shared by clones
    thm1_rows = []
    for k_clone in [2, 5, 10, 20, 40]:
        N_ind = 10
        N = N_ind + k_clone
        alpha = k_clone / N
        theta_true = np.concatenate([rng.normal(0.0, 0.8, size=N_ind), rng.normal(0.0, 0.3, size=k_clone)])
        # Generate binary responses: independent models follow b_true; clones follow b_true - u_clone + small indep noise
        Z = np.zeros((N, M))
        Z[:N_ind] = theta_true[:N_ind, None] - b_true[None, :]
        Z[N_ind:] = theta_true[N_ind:, None] - b_true[None, :] + u_clone[None, :]
        Y = (rng.random((N, M)) < special.expit(Z)).astype(np.float64)

        # Standard IRT fit
        th_s, b_s = fit_1pl_irt_weighted(Y, np.ones(N))
        C_s = residual_corr(Y, th_s, b_s)
        c_idx = np.arange(N_ind, N)
        std_clone_corr = float(np.mean([C_s[i, j] for a, i in enumerate(c_idx) for j in c_idx[a + 1 :]]))
        std_mae = float(np.mean(np.abs(b_s - b_true)))

        # Iter-R^2-Kish fit
        w_ik, C_u = iter_r2_kish_weights(Y, n_outer=10, c_null=3.841, damp=0.6)
        th_ik, b_ik = fit_1pl_irt_weighted(Y, w_ik)
        unm_clone_corr = float(np.mean([C_u[i, j] for a, i in enumerate(c_idx) for j in c_idx[a + 1 :]]))
        ik_mae = float(np.mean(np.abs(b_ik - b_true)))

        thm1_rows.append(
            {
                "k_clone": k_clone,
                "alpha": round(alpha, 3),
                "theory_attenuation_1_minus_alpha_sq": round((1.0 - alpha) ** 2, 4),
                "std_clone_res_corr": round(std_clone_corr, 4),
                "unmasked_clone_res_corr": round(unm_clone_corr, 4),
                "std_b_mae_vs_true": round(std_mae, 4),
                "iter_r2_kish_b_mae_vs_true": round(ik_mae, 4),
                "mae_reduction_pct": round(100.0 * (std_mae - ik_mae) / std_mae, 1),
            }
        )

    # Theorem 3 synthetic check: Shared phylogenetic Gaussian utility noise
    # U_m = theta_m + sqrt(rho_f) * Z_{fam(m)} + sqrt(1 - rho_f) * eps_m
    # Cross-family diff noise variance = 2; Same-family diff noise variance = 2*(1 - rho_f) => exact slope ratio kappa_f = (1 - rho_f)^(-1/2)!
    thm3_rows = []
    n_pairs = 50_000
    for rho_f in [0.0, 0.2, 0.4, 0.6]:
        diff = rng.normal(0.0, 1.0, size=n_pairs)
        # Cross-family battles: Var(eps_a - eps_b) = 2
        y_cross = (diff + rng.normal(0.0, math.sqrt(2.0), size=n_pairs) > 0).astype(np.float64)
        # Same-family battles: Z_fam cancels! Var(noise_a - noise_b) = 2*(1 - rho_f)
        y_same = (diff + rng.normal(0.0, math.sqrt(2.0 * (1.0 - rho_f)), size=n_pairs) > 0).astype(np.float64)

        def fit_slope(d, y):
            res = optimize.minimize(
                lambda w: (float(np.sum(np.logaddexp(0.0, np.where(y == 1, -w[0] * d, w[0] * d)))),
                           np.array([float(np.sum((special.expit(w[0] * d) - y) * d))])),
                np.array([1.0]), jac=True, method="BFGS"
            )
            return float(res.x[0])

        bc = fit_slope(diff, y_cross)
        bs = fit_slope(diff, y_same)
        emp_kappa = bs / bc
        theory_kappa = 1.0 / math.sqrt(1.0 - rho_f)
        thm3_rows.append(
            {
                "rho_f": rho_f,
                "theory_kappa": round(theory_kappa, 4),
                "empirical_kappa": round(emp_kappa, 4),
                "rel_err_pct": round(100.0 * abs(emp_kappa - theory_kappa) / theory_kappa, 2),
            }
        )

    return {"theorem1_synthetic_clone_absorption": thm1_rows, "theorem3_synthetic_overdecisiveness": thm3_rows}


def main() -> None:
    res = {
        "experiment": "bench05_appendix_ablations_and_theory_checks",
        "real_ablations": convergence_and_sensitivity(),
        "synthetic_theory_checks": synthetic_theorem_verification(),
    }
    out_path = OUT_DIR / "appendix_ablations.json"
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    print("CPU Runtimes (10 outer iters, sec):", res["real_ablations"]["cpu_runtimes_sec"])
    print("\n--- Convergence trace on RB2 (188 x 1763) ---")
    for r in res["real_ablations"]["convergence_trace_rb2"]:
        print(" ", r)
    print("\n--- Threshold c_null Sensitivity ---")
    for r in res["real_ablations"]["c_null_sensitivity"]:
        print(" ", r)
    print("\n--- Damping Sensitivity ---")
    for r in res["real_ablations"]["damping_sensitivity"]:
        print(" ", r)
    print("\n--- Synthetic Theorem 1 Check (Clone Absorption) ---")
    for r in res["synthetic_theory_checks"]["theorem1_synthetic_clone_absorption"]:
        print(" ", r)
    print("\n--- Synthetic Theorem 3 Check (Shared Utility Noise -> kappa_f) ---")
    for r in res["synthetic_theory_checks"]["theorem3_synthetic_overdecisiveness"]:
        print(" ", r)


if __name__ == "__main__":
    main()
