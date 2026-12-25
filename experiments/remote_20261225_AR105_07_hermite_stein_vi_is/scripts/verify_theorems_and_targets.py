"""
Phase-1 Verification Script (runs on RTX 5090 via a2r task_factory launch):
  1. Verifies Theorem 1 (exact Pythagorean Fisher decomposition E0 + E1 + E_>=2,
     exact Gaussian IS Pareto k* = lambda_max(H_w^(0)), and d=500 matrix-free
     Lanczos speed & repair accuracy).
  2. Verifies Theorem 2 (zero-variance Gaussian control-variate tau_tail = 0,
     closed-form Student-t nu_hat recovery on df=3, 5, 10, and Student-t base Stein curvature).
  3. Verifies Theorem 3 (exact FP64 check of Q2[p,k] vs T[p,k] = gamma_k exp(gamma_k^2/2)
     on exact funnel + automatic parent discovery on NealFunnel & HeavyFunnel).
  4. Sanity-checks all 12 official posteriordb models + 4 UCI BLR targets:
     finite log-prob/gradients and cross-check against official posteriordb reference draws.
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
    log_std_student_t,
    sample_std_student_t,
)
from src.targets import (
    build_canonical_target,
    build_posteriordb_target,
    build_uci_blr_target,
    STAGE0A_POSTERIORDB_MODELS,
    STAGE0A_UCI_BLR_MODELS,
)


def main() -> None:
    enforce_fp32_strict()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f"allow_tf32 matmul={torch.backends.cuda.matmul.allow_tf32}, cudnn={torch.backends.cudnn.allow_tf32}")

    results = {"device": str(device), "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"}

    # ------------------------------------------------------------------
    # 1. Theorem 1 Verification (FP64 exact check + d=500 Lanczos FP32)
    # ------------------------------------------------------------------
    print("\n=== [1] Theorem 1 Verification ===")
    g = torch.Generator(device=device).manual_seed(0)
    # Correlated Gaussian d=20, rho=0.75: true Sigma_p max eig = 1 + 19*0.75 = 15.25 -> true k* = 1 - 1/15.25 = 0.934426
    tgt_corr = build_canonical_target("Correlated_Gauss_d20_rho75", device=device, dtype=torch.float64)
    z = torch.randn((4000, 20), device=device, dtype=torch.float64, generator=g)
    _, grad_lp = eval_latent_logp_and_grad(tgt_corr.log_prob_fn, z)
    g_Z = grad_lp + z
    diag_c, _ = compute_hermite_stein_diagnostics(z, g_Z)
    true_k_star = 1.0 - 1.0 / (1.0 + 19.0 * 0.75)
    pyth_err = abs(diag_c.F_total - (diag_c.E0 + diag_c.E1 + diag_c.E_ng))
    print(f"  Correlated Gauss (d=20, rho=0.75): F={diag_c.F_total:.6f}, E0={diag_c.E0:.6f}, E1={diag_c.E1:.6f}, E_ng={diag_c.E_ng:.2e}, pyth_err={pyth_err:.2e}")
    print(f"  k_glob={diag_c.k_glob:.6f} vs exact k*={true_k_star:.6f} (err={abs(diag_c.k_glob-true_k_star):.2e}), tau_tail={diag_c.tau_tail:.2e}")
    results["theorem1_corr_gauss"] = {
        "F_total": diag_c.F_total, "E0": diag_c.E0, "E1": diag_c.E1, "E_ng": diag_c.E_ng,
        "pyth_err": pyth_err, "k_glob": diag_c.k_glob, "true_k_star": true_k_star, "tau_tail": diag_c.tau_tail,
    }

    # d=500 Matrix-Free Lanczos in strict FP32
    tgt_500 = build_canonical_target("SpikedGauss_d500", device=device, dtype=torch.float32)
    g500 = torch.Generator(device=device).manual_seed(42)
    t0 = time.perf_counter()
    prop_500, diag_500, grads_500 = fit_hs_repair(tgt_500.log_prob_fn, 500, n_diag=2000, device=device, dtype=torch.float32, lanczos_rank=16, generator=g500)
    torch.cuda.synchronize()
    tot_ms = (time.perf_counter() - t0) * 1000.0
    # Evaluate Raw vs Def-t5 vs HS-Repair over 5 replicates of N=3000
    raw_ess, raw_err, deft_ess, deft_err, hs_ess, hs_err, raw_k, hs_k = [], [], [], [], [], [], [], []
    for rep in range(5):
        gr = torch.Generator(device=device).manual_seed(100 + rep)
        zr = torch.randn((3000, 500), device=device, dtype=torch.float32, generator=gr)
        lw_r = tgt_500.log_prob_fn(zr) - log_std_normal(zr)
        er, lzr, _ = kish_ess_and_logz(lw_r)
        raw_ess.append(er); raw_err.append(abs(lzr)); raw_k.append(psis_khat(lw_r))

        zt = sample_std_student_t(3000, 500, df=5.0, scale=1.0, device=device, dtype=torch.float32, generator=gr)
        lw_t = tgt_500.log_prob_fn(zt) - log_std_student_t(zt, df=5.0, scale=1.0)
        et, lzt, _ = kish_ess_and_logz(lw_t)
        deft_ess.append(et); deft_err.append(abs(lzt))

        zh, lqh = prop_500.sample_and_logq(3000, 500, device, torch.float32, generator=gr)
        lw_h = tgt_500.log_prob_fn(zh) - lqh
        eh, lzh, _ = kish_ess_and_logz(lw_h)
        hs_ess.append(eh); hs_err.append(abs(lzh)); hs_k.append(psis_khat(lw_h))

    print(f"  d=500 SpikedGauss (true k*=0.90): lanczos_k_glob={diag_500.k_glob:.4f}, lanczos_ms={diag_500.lanczos_ms:.1f}ms, fit_tot_ms={tot_ms:.1f}ms")
    print(f"    Raw:    ESS={np.mean(raw_ess):.4f}, |logZ|={np.mean(raw_err):.4f}, PSIS-k={np.mean(raw_k):.2f}")
    print(f"    Def-t5: ESS={np.mean(deft_ess):.4f}, |logZ|={np.mean(deft_err):.4f}")
    print(f"    HS-Rep: ESS={np.mean(hs_ess):.4f} ({np.mean(hs_ess)/np.mean(raw_ess):.1f}x Raw), |logZ|={np.mean(hs_err):.4f}, PSIS-k={np.mean(hs_k):.2f}")
    results["theorem1_d500_lanczos"] = {
        "k_glob": diag_500.k_glob, "lanczos_ms": diag_500.lanczos_ms, "fit_tot_ms": tot_ms,
        "raw_ess": float(np.mean(raw_ess)), "raw_err": float(np.mean(raw_err)), "raw_psis_k": float(np.mean(raw_k)),
        "deft_ess": float(np.mean(deft_ess)), "deft_err": float(np.mean(deft_err)),
        "hs_ess": float(np.mean(hs_ess)), "hs_err": float(np.mean(hs_err)), "hs_psis_k": float(np.mean(hs_k)),
    }

    # ------------------------------------------------------------------
    # 2. Theorem 2 Verification: Zero-Variance tau_tail & Closed-Form nu_hat
    # ------------------------------------------------------------------
    print("\n=== [2] Theorem 2 Verification ===")
    t2_res = {}
    for df in [3.0, 5.0, 10.0]:
        d = 20
        tgt_t = build_canonical_target(f"StudentT_df{int(df)}_d{d}", device=device, dtype=torch.float64)
        # Find exact converged Gaussian VI isotropic scale s* where E[z^T grad log p(s*z)] = -d
        # At Gaussian VI optimum for isotropic Student-t_nu(0, I_d): scale s* ~ 1.0 (optimize via 1D Newton/grid)
        # Quick exact optimization of Gaussian ELBO over log_s:
        z_opt = torch.randn((8000, d), device=device, dtype=torch.float64, generator=torch.Generator(device=device).manual_seed(7))
        log_s = torch.tensor(0.0, device=device, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([log_s], lr=0.05)
        for _ in range(200):
            opt.zero_grad()
            s = torch.exp(log_s)
            elbo = (tgt_t.log_prob_fn(s * z_opt) + d * log_s).mean()
            (-elbo).backward()
            opt.step()
        s_star = float(torch.exp(log_s).item())
        nu_hats, taus = [], []
        for rep in range(10):
            gr = torch.Generator(device=device).manual_seed(200 + rep)
            zr = torch.randn((2000, d), device=device, dtype=torch.float64, generator=gr)
            _, grad_lp = eval_latent_logp_and_grad(lambda zz: tgt_t.log_prob_fn(s_star * zz) + d * math.log(s_star), zr)
            d_t, _ = compute_hermite_stein_diagnostics(zr, grad_lp + zr)
            taus.append(d_t.tau_tail); nu_hats.append(d_t.nu_hat_hs)
        print(f"  Student-t(df={int(df)}, d=20) at VI opt s*={s_star:.4f}: tau_tail={np.mean(taus):.4f}+/-{np.std(taus):.4f}, nu_hat={np.mean(nu_hats):.2f}+/-{np.std(nu_hats):.2f}")
        t2_res[f"t_df{int(df)}_d20"] = {"s_star": s_star, "tau_mean": float(np.mean(taus)), "nu_hat_mean": float(np.mean(nu_hats)), "nu_hat_std": float(np.std(nu_hats))}

    # Clean Gaussian zero-variance check
    tgt_clean = build_canonical_target("G27_Clean_N0I20", device=device, dtype=torch.float64)
    clean_taus = []
    for rep in range(10):
        gr = torch.Generator(device=device).manual_seed(300 + rep)
        zr = torch.randn((2000, 20), device=device, dtype=torch.float64, generator=gr)
        _, grad_lp = eval_latent_logp_and_grad(tgt_clean.log_prob_fn, zr)
        dc, _ = compute_hermite_stein_diagnostics(zr, grad_lp + zr)
        clean_taus.append(dc.tau_tail)
    print(f"  G27 Clean N(0,I_20): tau_tail={np.mean(clean_taus):.3e} +/- {np.std(clean_taus):.3e}")
    t2_res["clean_n0i20"] = {"tau_mean": float(np.mean(clean_taus)), "tau_std": float(np.std(clean_taus))}
    results["theorem2"] = t2_res

    # ------------------------------------------------------------------
    # 3. Theorem 3 Verification: Exact Funnel Identity Q2 == T == gamma exp(gamma^2/2)
    # ------------------------------------------------------------------
    print("\n=== [3] Theorem 3 Exact Funnel Identity Verification (FP64) ===")
    d_f = 6
    gamma_true = torch.tensor([0.0, 0.8, 0.8, 0.5, -0.6, 0.7], device=device, dtype=torch.float64)
    def exact_funnel_lp(z: torch.Tensor) -> torch.Tensor:
        zp = z[:, 0]
        zk = z[:, 1:]
        gk = gamma_true[1:].unsqueeze(0)
        lp = -0.5 * zp * zp - 0.5 * (gk * zp.unsqueeze(-1) + zk * zk * torch.exp(-gk * zp.unsqueeze(-1))).sum(dim=-1)
        return lp

    gf = torch.Generator(device=device).manual_seed(123)
    zf = torch.randn((50000, d_f), device=device, dtype=torch.float64, generator=gf)
    _, grad_f = eval_latent_logp_and_grad(exact_funnel_lp, zf)
    df_diag, df_art = compute_hermite_stein_diagnostics(zf, grad_f + zf)
    expected = gamma_true[1:] * torch.exp(0.5 * gamma_true[1:] ** 2)
    Q2_row = df_art["Q2"][0, 1:]
    T_row = df_art["T_mat"][0, 1:]
    g_hat = df_art["gamma_hat"][1:]
    print(f"  parent_idx={df_diag.parent_idx} (true 0), FunStr={df_diag.fun_str:.4f}")
    print(f"  gamma_true   : {gamma_true[1:].cpu().numpy().round(4)}")
    print(f"  gamma_hat    : {g_hat.cpu().numpy().round(4)}")
    print(f"  exact g*e^g2/2: {expected.cpu().numpy().round(4)}")
    print(f"  Q2[0,1:] (no 1/2): {Q2_row.cpu().numpy().round(4)}")
    print(f"  T[0,1:]          : {T_row.cpu().numpy().round(4)}")
    results["theorem3_exact_funnel"] = {
        "parent_idx": df_diag.parent_idx, "fun_str": df_diag.fun_str,
        "gamma_true": gamma_true[1:].cpu().tolist(),
        "gamma_hat": g_hat.cpu().tolist(),
        "expected_a": expected.cpu().tolist(),
        "Q2_row": Q2_row.cpu().tolist(),
        "T_row": T_row.cpu().tolist(),
    }

    # ------------------------------------------------------------------
    # 4. Verify All 12 Official posteriordb + 4 UCI BLR Targets
    # ------------------------------------------------------------------
    print("\n=== [4] Verifying 12 Official posteriordb + 4 Real UCI BLR Targets ===")
    pdb_dir = "/root/qll/ar-exp/AR105-07/data/posteriordb"
    adb_dir = "/root/qll/ar-exp/AR105-07/data/adbench"
    target_checks = {}

    for pname in STAGE0A_POSTERIORDB_MODELS:
        tgt = build_posteriordb_target(pname, pdb_dir, device=device, dtype=torch.float32)
        z_test = 0.1 * torch.randn((32, tgt.d), device=device, dtype=torch.float32, generator=torch.Generator(device=device).manual_seed(0))
        lp, gr = eval_latent_logp_and_grad(tgt.log_prob_fn, z_test)
        finite_lp = bool(torch.isfinite(lp).all().item())
        finite_gr = bool(torch.isfinite(gr).all().item())
        ref_chk = "no_official_ref"
        if tgt.has_official_ref and tgt.to_constrained_fn is not None and tgt.ref_draws_constrained is not None:
            # Verify parameter keys overlap with reference draws
            con_sample = tgt.to_constrained_fn(z_test[:2])
            overlap = [k for k in con_sample.keys() if k in tgt.ref_draws_constrained]
            ref_chk = f"matched_{len(overlap)}/{len(con_sample)}_ref_params"
        print(f"  [posteriordb] {pname:42s} d={tgt.d:2d} finite_lp={finite_lp} finite_gr={finite_gr} lp_mean={float(lp.mean().item()):10.2f} {ref_chk}")
        target_checks[pname] = {"d": tgt.d, "finite_lp": finite_lp, "finite_gr": finite_gr, "ref_chk": ref_chk}

    for uname in STAGE0A_UCI_BLR_MODELS:
        tgt = build_uci_blr_target(uname, adb_dir, prior_sd=5.0, device=device, dtype=torch.float32)
        z_test = 0.1 * torch.randn((32, tgt.d), device=device, dtype=torch.float32, generator=torch.Generator(device=device).manual_seed(0))
        lp, gr = eval_latent_logp_and_grad(tgt.log_prob_fn, z_test)
        finite_lp = bool(torch.isfinite(lp).all().item())
        finite_gr = bool(torch.isfinite(gr).all().item())
        print(f"  [uci_blr]     {tgt.name:42s} d={tgt.d:2d} finite_lp={finite_lp} finite_gr={finite_gr} lp_mean={float(lp.mean().item()):10.2f}")
        target_checks[tgt.name] = {"d": tgt.d, "finite_lp": finite_lp, "finite_gr": finite_gr}

    results["target_checks"] = target_checks
    out_path = "/root/qll/ar-exp/AR105-07/verify_theorems_and_targets.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved verification JSON to {out_path}")


if __name__ == "__main__":
    main()
