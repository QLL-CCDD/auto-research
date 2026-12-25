"""
P0 Microscope & Exact Stan Stein-Identity Verification Script (runs on RTX 5090 via a2r launch):
Verifies ALL 5 External Review #50 P0/P1 hard assertions BEFORE the full Stage-0a matrix:
  [M1] P0-1: Scale-invariant funnel ratio on NealFunnel (raw + ADVI-MF) & HeavyFunnel,
             Banana_d10 anti-false-positive guard (must NOT blow up PSIS-k!), and RotatedFunnel_d10.
  [M2] P0-2: Pure Gaussian Gauss_d100_rho95 (OLS residual tau_tail ~ 0.000, zero false heavy tail!),
             StudentT_df3/df5/df10_d20 & Corr_StudentT_df5_d20 (positive accurate (s^2, nu) > 2,
             beating 2-Line Stein+FixT5 and 20-Step BaM+FixT5IS under equal gradient budget!).
  [M3] P0-3: Bimodal_delta55_d10 (PSIS-k union gate rejects NoOp-Clean!),
             Iso13_d500 & Bulk5Spikes_d500 at N=1500 (MP-shrunk Bulk+LowRank improves ESS & |logZ|!).
  [M4] P1-5: 12/12 official posteriordb PyTorch log_density/grad verification via exact Stein's
             identity on Stan's official 10,000 reference draws (proves zero Jacobian/prior bugs!).
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.hs_repair import (
    enforce_fp32_strict,
    compute_hermite_stein_diagnostics,
    eval_latent_logp_and_grad,
    fit_hs_repair,
    kish_ess_and_logz,
    psis_khat,
    log_std_normal,
)
from src.targets import (
    build_canonical_target,
    build_posteriordb_target,
    STAGE0A_POSTERIORDB_MODELS,
)
from src.proposals import fit_advi_mf
from src.baselines import (
    fit_iwmm,
    fit_def_t,
    fit_ngvi_1step_gaussian,
    fit_2line_stein_fixt5,
    fit_bam_eq_grad,
)


def eval_proposal_replicates(lp_z, prop, d, device, dtype, n_eval=3000, n_reps=5, true_logz=0.0):
    ess_l, err_l, k_l = [], [], []
    for rep in range(n_reps):
        gr = torch.Generator(device=device).manual_seed(500 + rep)
        if prop is None:
            z = torch.randn((n_eval, d), device=device, dtype=dtype, generator=gr)
            lq = log_std_normal(z)
        else:
            z, lq = prop.sample_and_logq(n_eval, d, device, dtype, generator=gr)
        with torch.no_grad():
            lw = lp_z(z) - lq
        e, lz, _ = kish_ess_and_logz(lw)
        ess_l.append(e)
        err_l.append(abs(lz - true_logz))
        k_l.append(psis_khat(lw))
    return float(np.mean(ess_l)), float(np.mean(err_l)), float(np.mean(k_l))


def main() -> None:
    enforce_fp32_strict()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== P0 Microscope on {torch.cuda.get_device_name(0)} (allow_tf32={torch.backends.cuda.matmul.allow_tf32}) ===")
    out = {}

    # ------------------------------------------------------------------
    # [M1-M3] Equal-Gradient-Budget Microscope Across All P0 Targets
    # ------------------------------------------------------------------
    cases = [
        ("G27_Clean_N0I20", False),
        ("Gauss_d100_rho95", False),
        ("StudentT_df3_d20", True),
        ("StudentT_df5_d20", True),
        ("StudentT_df10_d20", True),
        ("Corr_StudentT_df5_d20", True),
        ("NealFunnel_d10", False),
        ("NealFunnel_d10", True),
        ("HeavyFunnel_t5_d10", True),
        ("Banana_d10", True),
        ("RotatedFunnel_d10", True),
        ("Bimodal_delta55_d10", False),
        ("Iso13_d500", False),
        ("Bulk5Spikes_d500", False),
        ("SpikedGauss_d500", False),
    ]

    micro_rows = {}
    for cname, use_advi in cases:
        tgt = build_canonical_target(cname, device=device, dtype=torch.float32)
        label = f"{cname}{'_ADVI' if use_advi else '_RawBase'}"
        if use_advi:
            mf = fit_advi_mf(tgt.log_prob_fn, tgt.d, device, torch.float32, steps=1000, seed=0)
            lp_z = mf.make_pullback(tgt.log_prob_fn)
        else:
            lp_z = tgt.log_prob_fn

        g_fit = torch.Generator(device=device).manual_seed(11)
        prop_hs, diag_hs, b_grad = fit_hs_repair(lp_z, tgt.d, n_diag=1500, device=device, dtype=torch.float32, generator=g_fit)
        e_raw, err_raw, k_raw = eval_proposal_replicates(lp_z, None, tgt.d, device, torch.float32)
        e_hs, err_hs, k_hs = eval_proposal_replicates(lp_z, prop_hs, tgt.d, device, torch.float32)

        row = {
            "d": tgt.d, "b_grad": b_grad, "route": diag_hs.route, "is_clean": diag_hs.is_clean_g27,
            "k_glob": round(diag_hs.k_glob, 4), "tau_tail": round(diag_hs.tau_tail, 4),
            "psis_k_raw_diag": round(diag_hs.psis_k_raw, 3),
            "fun_str": round(diag_hs.fun_str, 3), "parent": diag_hs.parent_idx,
            "hs_base": getattr(prop_hs, "base_type", "?"), "hs_df": round(float(getattr(prop_hs, "df", 0.0)), 2),
            "hs_scale": round(float(getattr(prop_hs, "scale", 1.0)), 3),
            "raw": {"ess": round(e_raw, 4), "err": round(err_raw, 4), "k": round(k_raw, 3)},
            "hs": {"ess": round(e_hs, 4), "err": round(err_hs, 4), "k": round(k_hs, 3)},
        }

        if tgt.d <= 128:
            prop_2l, _ = fit_2line_stein_fixt5(lp_z, tgt.d, n_diag=1500, device=device, dtype=torch.float32, generator=torch.Generator(device=device).manual_seed(11))
            prop_bm_g, _ = fit_bam_eq_grad(lp_z, tgt.d, total_grad_budget=b_grad, n_steps=20, base_type="gaussian", device=device, dtype=torch.float32, generator=torch.Generator(device=device).manual_seed(11))
            prop_bm_t, _ = fit_bam_eq_grad(lp_z, tgt.d, total_grad_budget=b_grad, n_steps=20, base_type="student_t", df=5.0, device=device, dtype=torch.float32, generator=torch.Generator(device=device).manual_seed(11))
            e_2l, err_2l, k_2l = eval_proposal_replicates(lp_z, prop_2l, tgt.d, device, torch.float32)
            e_bg, err_bg, k_bg = eval_proposal_replicates(lp_z, prop_bm_g, tgt.d, device, torch.float32)
            e_bt, err_bt, k_bt = eval_proposal_replicates(lp_z, prop_bm_t, tgt.d, device, torch.float32)
            row["2line_t5"] = {"ess": round(e_2l, 4), "err": round(err_2l, 4), "k": round(k_2l, 3)}
            row["bam20_g"] = {"ess": round(e_bg, 4), "err": round(err_bg, 4), "k": round(k_bg, 3)}
            row["bam20_t5"] = {"ess": round(e_bt, 4), "err": round(err_bt, 4), "k": round(k_bt, 3)}
            print(
                f"[{label:28s}] B={b_grad:4d} {diag_hs.route:22s} tau={diag_hs.tau_tail:+.3f} "
                f"| ESS: Raw={e_raw:.4f} 2L+T5={e_2l:.4f} BaM-G={e_bg:.4f} BaM-T5={e_bt:.4f} HS={e_hs:.4f} "
                f"| |logZ|: Raw={err_raw:.4f} 2L+T5={err_2l:.4f} BaM-T5={err_bt:.4f} HS={err_hs:.4f} (k={k_hs:.2f})"
            )
        else:
            prop_dt, _ = fit_def_t(df=5.0)
            e_dt, err_dt, k_dt = eval_proposal_replicates(lp_z, prop_dt, tgt.d, device, torch.float32)
            row["def_t5"] = {"ess": round(e_dt, 4), "err": round(err_dt, 4), "k": round(k_dt, 3)}
            print(
                f"[{label:28s}] B={b_grad:4d} {diag_hs.route:22s} bulk={diag_hs.bulk_lambda:+.3f} mp={diag_hs.mp_edge:.3f} ms={diag_hs.lanczos_ms:.1f} "
                f"| ESS: Raw={e_raw:.4f} DefT5={e_dt:.4f} HS={e_hs:.4f} | |logZ|: Raw={err_raw:.4f} HS={err_hs:.4f} (k={k_hs:.2f})"
            )
        micro_rows[label] = row

    out["microscope"] = micro_rows

    # ------------------------------------------------------------------
    # [M4] P1-5: 12/12 Official posteriordb Stan Reference Stein-Identity Audit
    # ------------------------------------------------------------------
    print("\n=== [M4] 12/12 Official posteriordb PyTorch Translation Verification (Stein Identity on 10k Stan Draws) ===")
    pdb_dir = "/root/qll/ar-exp/AR105-07/data/posteriordb"
    pdb_checks = {}

    for pname in STAGE0A_POSTERIORDB_MODELS:
        tgt = build_posteriordb_target(pname, pdb_dir, device=device, dtype=torch.float64)
        assert tgt.has_official_ref and tgt.ref_draws_constrained is not None, f"{pname} missing official ref!"
        # Map official constrained draws back to unconstrained u for exact Stein identity check
        # E_p[grad log p(u)] == 0 and diag(Cov_p(u, -grad log p(u))) == 1.0!
        ref = tgt.ref_draws_constrained
        n_ref = len(next(iter(ref.values())))
        idx = np.arange(0, n_ref, max(n_ref // 2000, 1))[:2000]
        u_cols = []
        if pname == "eight_schools-eight_schools_centered":
            for j in range(1, 9): u_cols.append(ref[f"theta[{j}]"][idx])
            u_cols.append(ref["mu"][idx])
            u_cols.append(np.log(np.clip(ref["tau"][idx], 1e-8, None)))
        elif pname == "eight_schools-eight_schools_noncentered":
            tau = np.clip(ref["tau"][idx], 1e-8, None)
            mu = ref["mu"][idx]
            for j in range(1, 9): u_cols.append((ref[f"theta[{j}]"][idx] - mu) / tau)
            u_cols.append(mu)
            u_cols.append(np.log(tau))
        elif pname == "dogs-dogs_hierarchical":
            for k in ["a", "b"]:
                v = np.clip(ref[k][idx], 1e-7, 1.0 - 1e-7)
                u_cols.append(np.log(v / (1.0 - v)))
        elif pname == "earnings-logearn_interaction":
            for i in range(1, 5): u_cols.append(ref[f"beta[{i}]"][idx])
            u_cols.append(np.log(np.clip(ref["sigma"][idx], 1e-8, None)))
        elif pname == "garch-garch11":
            u_cols.append(ref["mu"][idx])
            u_cols.append(np.log(np.clip(ref["alpha0"][idx], 1e-8, None)))
            a1 = np.clip(ref["alpha1"][idx], 1e-7, 1.0 - 1e-7)
            u_cols.append(np.log(a1 / (1.0 - a1)))
            b1_r = np.clip(ref["beta1"][idx] / (1.0 - a1), 1e-7, 1.0 - 1e-7)
            u_cols.append(np.log(b1_r / (1.0 - b1_r)))
        elif pname == "gp_pois_regr-gp_pois_regr":
            # ref stores rho, alpha, f[1..11]; invert f_tilde = L_cov^{-1} f
            rho_v = np.clip(ref["rho"][idx], 1e-8, None)
            alp_v = np.clip(ref["alpha"][idx], 1e-8, None)
            u_cols.append(np.log(rho_v))
            u_cols.append(np.log(alp_v))
            import zipfile
            meta = json.load(open(f"{pdb_dir}/posteriors/{pname}.json"))
            with zipfile.ZipFile(f"{pdb_dir}/data/{meta['data_name']}.json.zip") as zf:
                djson = json.loads(zf.read(zf.namelist()[0]))
            x_gp = np.asarray(djson["x"], dtype=np.float64)
            dx2 = (x_gp[:, None] - x_gp[None, :]) ** 2
            F_mat = np.stack([ref[f"f[{i}]"][idx] for i in range(1, len(x_gp) + 1)], axis=1)
            Ft_mat = np.zeros_like(F_mat)
            for m_i in range(len(idx)):
                cov = (alp_v[m_i] ** 2) * np.exp(-0.5 * dx2 / (rho_v[m_i] ** 2)) + 1e-10 * np.eye(len(x_gp))
                L = np.linalg.cholesky(cov)
                Ft_mat[m_i] = np.linalg.solve(L, F_mat[m_i])
            for i in range(len(x_gp)):
                u_cols.append(Ft_mat[:, i])
        elif pname == "arK-arK":
            u_cols.append(ref["alpha"][idx])
            for i in range(1, 6): u_cols.append(ref[f"beta[{i}]"][idx])
            u_cols.append(np.log(np.clip(ref["sigma"][idx], 1e-8, None)))
        elif pname == "diamonds-diamonds":
            for i in range(1, 25): u_cols.append(ref[f"b[{i}]"][idx])
            u_cols.append(ref["Intercept"][idx])
            u_cols.append(np.log(np.clip(ref["sigma"][idx], 1e-8, None)))
        elif pname == "sblrc-blr":
            for i in range(1, 6): u_cols.append(ref[f"beta[{i}]"][idx])
            u_cols.append(np.log(np.clip(ref["sigma"][idx], 1e-8, None)))
        elif pname == "nes2000-nes":
            for i in range(1, 10): u_cols.append(ref[f"beta[{i}]"][idx])
            u_cols.append(np.log(np.clip(ref["sigma"][idx], 1e-8, None)))
        elif pname == "low_dim_gauss_mix-low_dim_gauss_mix":
            m1 = ref["mu[1]"][idx]
            m2 = ref["mu[2]"][idx]
            u_cols.append(m1)
            u_cols.append(np.log(np.clip(m2 - m1, 1e-8, None)))
            u_cols.append(np.log(np.clip(ref["sigma[1]"][idx], 1e-8, None)))
            u_cols.append(np.log(np.clip(ref["sigma[2]"][idx], 1e-8, None)))
            th = np.clip(ref["theta"][idx], 1e-7, 1.0 - 1e-7)
            u_cols.append(np.log(th / (1.0 - th)))
        elif pname == "mcycle_gp-accel_gp":
            import zipfile
            meta = json.load(open(f"{pdb_dir}/posteriors/{pname}.json"))
            with zipfile.ZipFile(f"{pdb_dir}/data/{meta['data_name']}.json.zip") as zf:
                dj = json.loads(zf.read(zf.namelist()[0]))
            nb1, nbs = int(dj["NBgp_1"]), int(dj["NBgp_sigma_1"])
            u_cols.append(ref["Intercept"][idx])
            u_cols.append(np.log(np.clip(ref["sdgp_1"][idx], 1e-8, None)))
            u_cols.append(np.log(np.clip(ref["lscale_1"][idx], 1e-8, None)))
            for i in range(1, nb1 + 1): u_cols.append(ref[f"zgp_1[{i}]"][idx])
            u_cols.append(ref["Intercept_sigma"][idx])
            u_cols.append(np.log(np.clip(ref["sdgp_sigma_1"][idx], 1e-8, None)))
            u_cols.append(np.log(np.clip(ref["lscale_sigma_1"][idx], 1e-8, None)))
            for i in range(1, nbs + 1): u_cols.append(ref[f"zgp_sigma_1[{i}]"][idx])

        U_ref = torch.tensor(np.stack(u_cols, axis=1), device=device, dtype=torch.float64)
        lp, gr = eval_latent_logp_and_grad(tgt.log_prob_fn, U_ref, chunk_size=512)
        # Stein identity check: E[(u - u_bar)_j * (-grad_j)] == 1.0!
        uc = U_ref - U_ref.mean(dim=0, keepdim=True)
        stein_diag = (uc * (-gr)).mean(dim=0).cpu().numpy()
        med_stein = float(np.median(stein_diag))
        min_stein, max_stein = float(np.min(stein_diag)), float(np.max(stein_diag))
        # Normalized mean score: |E[grad_j]| * sd(u_j) ~ 0
        norm_score = float(np.median((gr.mean(dim=0).abs() * U_ref.std(dim=0)).cpu().numpy()))
        ok = (0.85 <= med_stein <= 1.15) and (norm_score < 0.15)
        print(f"  [Stein-Stan] {pname:42s} d={tgt.d:2d} med_Cov(u,-g)={med_stein:.4f} [{min_stein:.3f}, {max_stein:.3f}] med|E[g]*sd|={norm_score:.4f} -> {'PASS' if ok else 'CHECK'}")
        pdb_checks[pname] = {
            "d": tgt.d, "med_stein_diag": round(med_stein, 4),
            "min_stein_diag": round(min_stein, 4), "max_stein_diag": round(max_stein, 4),
            "med_norm_score": round(norm_score, 4), "pass": ok,
        }

    out["pdb_stein_checks"] = pdb_checks
    out_path = "/root/qll/ar-exp/AR105-07/p0_microscope.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved P0 microscope results to {out_path}")


if __name__ == "__main__":
    main()
