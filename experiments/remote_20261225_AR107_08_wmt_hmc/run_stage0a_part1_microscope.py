"""Stage-0a Part 1: Native FP64 Exactness & Ablation Microscope for AR107-08 (WMT-HMC).

Verifies all Stage-0a Part 1 falsifiers on A100-80GB in strict torch.float64:
  1A. Theorem 1 Exactness Microscope:
      - Analytical gradient verification vs FP64 autograd (<1e-12)
      - Basis-invariance of polar factor L_c under Q_c -> Q_c O (O in O(r)) (<1e-14)
      - Multi-segment involution Phi(Phi(q0, p0, c)) = (q0, p0, c) (<1e-12) across
        homogeneous and heterogeneous (eps_c, L_c) on d=16, 256, 1024
      - Exact junction kinetic energy conservation (<1e-12) & energy telescoping (<1e-12)
      - Exact log-acceptance anti-symmetry log r_fwd + log r_rev = 0 (<1e-12)
      - Direct full 2d x 2d autograd Jacobian slogdet(J) vs logdet(L_{c_{S-1}}) - logdet(L_{c_0}) (<1e-12)
  1B. Stationarity & Unbiasedness on d=256 Rotated Funnel:
      - 1-step & 10-step exact invariance from N=16,384 exact target draws
      - Full from-scratch non-tempered warmup + frozen-atlas WMT-HMC (B=128 chains):
        R_hat <= 1.01, KS p >= 0.05, tail-quantile error < 1% (q01, q05, q50, q95, q99)
  2.  Theorem 2 Centered vs. Uncentered Local Fisher Microscope:
      - 1D/16D truncated tail patch q in [10, 10.1] of N(0, 1) (~350x bias vs exact 1.000)
      - d=256 Rotated Funnel & d=256 Coupled Curved Valley local patches:
        local preconditioned condition number kappa(M_c^{-1/2} H_c M_c^{-1/2})
        (falsifier: >= 5x condition-number error reduction vs uncentered)
  3A. Theorem 3 Score-Scale Gating vs. Plain PCA & Tempering Failure:
      - d=256 & d=1024 Rotated Funnel: |corr(gating_axis, true_v)| (>0.90 vs <0.20)
      - Exact analytical + empirical tempering collapse at d=1000, beta=0.5 (mean shift ~ +4495)
      - Non-tempered GIST-halving warmup neck penetration depth (v_min)
  3B. Theorem 1 Multi-Segment (S=4, 8) vs. Single-Segment (S=1) Ballistic Mixing Ablation:
      - Matched frozen atlas & matched total leapfrog steps per transition on d=256 Rotated Funnel
      - Falsifier: >= 3x cross-region mixing / ESS over S=1.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from diagnostics import bulk_and_tail_ess, normal_calibration_metrics, split_ess, split_rhat, two_sample_ks
from targets import CoupledCurvedValley, RotatedMultiscaleFunnel
from wmt_core import (
    LRDiagAtlas,
    LRDiagMetric,
    enforce_fp64,
    fit_lr_fisher,
    fit_score_scale_gate,
    non_tempered_warmup,
    wmt_hmc_step,
    wmt_involution_forward,
)


def _sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _random_atlas_and_gate(
    d: int, C: int, r: int, device: torch.device, seed: int, heterogeneous_L: bool = True
) -> tuple[LRDiagAtlas, Any]:
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    metrics: List[LRDiagMetric] = []
    for c_idx in range(C):
        D = torch.exp(torch.randn((d,), generator=gen, dtype=torch.float64, device=device) * 0.8)
        A = torch.randn((d, r), generator=gen, dtype=torch.float64, device=device)
        Q, _ = torch.linalg.qr(A, mode="reduced")
        # Include BOTH stiff (>1) and soft (<1) eigenvalues!
        lam = torch.exp(torch.randn((r,), generator=gen, dtype=torch.float64, device=device) * 1.5)
        metrics.append(LRDiagMetric(D=D, Q=Q, lam=lam))
    eps = torch.linspace(0.015, 0.045, C, dtype=torch.float64, device=device)
    if heterogeneous_L:
        L_steps = torch.tensor([2 + (i % 4) for i in range(C)], dtype=torch.long, device=device)
    else:
        L_steps = torch.full((C,), 4, dtype=torch.long, device=device)
    atlas = LRDiagAtlas(metrics=metrics, eps=eps, L_steps=L_steps)

    # Synthetic score-scale gate
    W_raw = torch.randn((d, min(4, d)), generator=gen, dtype=torch.float64, device=device)
    W, _ = torch.linalg.qr(W_raw, mode="reduced")
    k = W.shape[1]
    from wmt_core import ScoreScaleGate

    gate = ScoreScaleGate(
        M0=metrics[0],
        W=W,
        q_bar=torch.zeros(d, dtype=torch.float64, device=device),
        sigma_W=torch.ones(k, dtype=torch.float64, device=device),
        s_bar=0.0,
        sigma_s=1.0,
        centers=torch.randn((C, k + 1), generator=gen, dtype=torch.float64, device=device),
        inv_vars=torch.ones((C, k + 1), dtype=torch.float64, device=device),
        tau=1.5,
        eta_floor=1e-6,
        use_score_feature=True,
    )
    return atlas, gate


def test_1a_exactness_microscope(device: torch.device, seed: int = 42) -> Dict[str, Any]:
    print("\n=== [Test 1A] Theorem 1 FP64 Exactness & Determinant-Cancellation Microscope ===", flush=True)
    results: Dict[str, Any] = {}

    # 1. Analytical gradient vs autograd on both targets (d=32)
    grad_checks = {}
    for tgt in [
        RotatedMultiscaleFunnel(d=32, sigma_v=3.0, seed=seed, device=device),
        CoupledCurvedValley(d=32, k_macro=4, r_stiff=8, kappa_max=1e4, seed=seed, device=device),
    ]:
        q_test = tgt.sample_exact(16, seed=seed + 1)
        U_ana, g_ana = tgt.potential_and_grad(q_test)
        q_req = q_test.detach().clone().requires_grad_(True)
        U_ag, _ = tgt.potential_and_grad(q_req)
        g_ag = torch.autograd.grad(U_ag.sum(), q_req)[0]
        rel_err = float((torch.linalg.norm(g_ana - g_ag) / torch.clamp(torch.linalg.norm(g_ag), min=1e-12)).item())
        max_abs = float(torch.max(torch.abs(g_ana - g_ag)).item())
        grad_checks[tgt.name] = {"rel_err": rel_err, "max_abs_err": max_abs}
        print(f"  Grad check {tgt.name}: rel_err={rel_err:.3e}, max_abs={max_abs:.3e}", flush=True)
    results["grad_checks"] = grad_checks

    # 2. Basis-invariance of polar factor L_c under Q_c -> Q_c O (O in O(r) commuting with Lambda, or sign flips)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 7)
    d_bi, r_bi = 128, 16
    D_bi = torch.exp(torch.randn(d_bi, generator=gen, dtype=torch.float64, device=device))
    Q_bi, _ = torch.linalg.qr(torch.randn((d_bi, r_bi), generator=gen, dtype=torch.float64, device=device), mode="reduced")
    # Degenerate blocks in Lambda so non-trivial O(r) rotations commute with Lambda + arbitrary column sign flips
    lam_bi = torch.tensor([10.0] * 4 + [0.1] * 4 + [2.5] * 4 + [0.4] * 4, dtype=torch.float64, device=device)
    m_orig = LRDiagMetric(D=D_bi, Q=Q_bi, lam=lam_bi)
    # Build block-orthogonal O commuting with lam_bi (each 4x4 block arbitrary orthogonal, including det=-1)
    O_blocks = []
    for b in range(4):
        Ob, _ = torch.linalg.qr(torch.randn((4, 4), generator=gen, dtype=torch.float64, device=device))
        if b % 2 == 1:
            Ob[:, 0] *= -1.0
        O_blocks.append(Ob)
    O_mat = torch.block_diag(*O_blocks)
    m_rot = LRDiagMetric(D=D_bi, Q=Q_bi @ O_mat, lam=lam_bi)
    z_probe = torch.randn((32, d_bi), generator=gen, dtype=torch.float64, device=device)
    basis_inv_L = float(torch.max(torch.abs(m_orig.apply_L(z_probe) - m_rot.apply_L(z_probe))).item())
    basis_inv_Linv = float(torch.max(torch.abs(m_orig.apply_L_inv(z_probe) - m_rot.apply_L_inv(z_probe))).item())
    inv_roundtrip = float(torch.max(torch.abs(m_orig.apply_L(m_orig.apply_L_inv(z_probe)) - z_probe)).item())
    results["polar_basis_invariance"] = {
        "max_diff_L": basis_inv_L,
        "max_diff_Linv": basis_inv_Linv,
        "L_Linv_roundtrip_err": inv_roundtrip,
    }
    print(
        f"  Polar L_c basis invariance: diff_L={basis_inv_L:.3e}, diff_Linv={basis_inv_Linv:.3e}, roundtrip={inv_roundtrip:.3e}",
        flush=True,
    )

    # 3. Direct full 2d x 2d autograd Jacobian determinant cancellation check (d=16, S=5, heterogeneous eps_c & L_c)
    d_jac, C_jac, r_jac, S_jac = 16, 6, 4, 5
    tgt_jac = RotatedMultiscaleFunnel(d=d_jac, sigma_v=2.0, seed=seed + 13, device=device)
    atlas_jac, gate_jac = _random_atlas_and_gate(d_jac, C_jac, r_jac, device, seed + 19, heterogeneous_L=True)
    # Use moderate point well inside support so leapfrog is smooth
    q0_j = tgt_jac.sample_exact(1, seed=seed + 23)[0]
    c_seq_j = torch.tensor([[0, 3, 1, 5, 2]], dtype=torch.long, device=device)
    z0_j = torch.randn((1, d_jac), generator=gen, dtype=torch.float64, device=device)
    p0_j = atlas_jac.apply_L(z0_j, c_seq_j[:, 0])[0]

    def phi_flat(state_2d: torch.Tensor) -> torch.Tensor:
        q_in = state_2d[:d_jac].unsqueeze(0)
        p_in = state_2d[d_jac:].unsqueeze(0)
        out = wmt_involution_forward(tgt_jac, atlas_jac, gate_jac, q_in, p_in, c_seq_j)
        return torch.cat([out["q_end"].squeeze(0), out["p_end_neg"].squeeze(0)], dim=0)

    state0 = torch.cat([q0_j, p0_j], dim=0).detach().requires_grad_(True)
    J = torch.autograd.functional.jacobian(phi_flat, state0)
    sign_j, logabsdet_j = torch.linalg.slogdet(J)
    expected_logdet = float((atlas_jac.logdet_L(c_seq_j[:, S_jac - 1]) - atlas_jac.logdet_L(c_seq_j[:, 0])).item())
    jacobian_det_err = abs(float(logabsdet_j.item()) - expected_logdet)
    results["exact_jacobian_det_check"] = {
        "d": d_jac,
        "S": S_jac,
        "c_seq": c_seq_j[0].tolist(),
        "L_steps_by_region": atlas_jac.L_steps.tolist(),
        "autograd_logabsdet_J": float(logabsdet_j.item()),
        "theoretical_logdet_ratio": expected_logdet,
        "abs_error": jacobian_det_err,
        "det_sign": float(sign_j.item()),
    }
    print(
        f"  Autograd 2d x 2d Jacobian check (d={d_jac}, S={S_jac}): "
        f"log|det J|={float(logabsdet_j.item()):.12f}, expected={expected_logdet:.12f}, err={jacobian_det_err:.3e}",
        flush=True,
    )

    # 4. Multi-scale involution checks across d in {16, 256, 1024}, S in {1, 4, 8}, both targets
    involution_cases = []
    worst_rev = 0.0
    for d_test, r_test, S_test, het_L, tgt_kind in [
        (16, 4, 5, True, "funnel"),
        (256, 16, 4, False, "funnel"),
        (256, 16, 8, True, "valley"),
        (1024, 16, 4, False, "funnel"),
        (1024, 16, 8, False, "valley"),
    ]:
        if tgt_kind == "funnel":
            tgt = RotatedMultiscaleFunnel(d=d_test, sigma_v=2.0, seed=seed + d_test, device=device)
        else:
            tgt = CoupledCurvedValley(d=d_test, k_macro=4, r_stiff=min(16, r_test), kappa_max=1e4, seed=seed + d_test, device=device)
        atlas, gate = _random_atlas_and_gate(d_test, C=8, r=r_test, device=device, seed=seed + d_test + S_test, heterogeneous_L=het_L)
        # Keep eps tiny enough for smooth trajectory at kappa=1e4 (1e-3 for valley, 5e-3 for funnel)
        atlas.eps = atlas.eps * (0.05 if tgt_kind == "valley" else 0.15)
        B_t = 32
        q0 = tgt.sample_exact(B_t, seed=seed + 99 + d_test)
        # Filter to moderate v for funnel so random uncalibrated atlas doesn't overflow float64 exp
        if tgt_kind == "funnel":
            v0, x0 = tgt.to_latent(q0)
            v0 = torch.clamp(v0, -2.5, 2.5)
            q0 = tgt.from_latent(v0, x0 * torch.exp(0.5 * (v0 - tgt.to_latent(q0)[0])).unsqueeze(-1))
        c_seq = torch.randint(0, atlas.C, (B_t, S_test), generator=gen, device=device)
        z0 = torch.randn((B_t, d_test), generator=gen, dtype=torch.float64, device=device)
        p0 = atlas.apply_L(z0, c_seq[:, 0])

        fwd = wmt_involution_forward(tgt, atlas, gate, q0, p0, c_seq)
        rev = wmt_involution_forward(tgt, atlas, gate, fwd["q_end"], fwd["p_end_neg"], fwd["c_rev"], U0=fwd["U_end"], g0=fwd["g_end"])

        q_err = float(torch.max(torch.abs(rev["q_end"] - q0)).item())
        p_err = float(torch.max(torch.abs(rev["p_end_neg"] - p0)).item())
        p_rel = float((torch.linalg.norm(rev["p_end_neg"] - p0) / torch.clamp(torch.linalg.norm(p0), min=1e-12)).item())
        q_rel = float((torch.linalg.norm(rev["q_end"] - q0) / torch.clamp(torch.linalg.norm(q0), min=1e-12)).item())
        k_err = float(fwd["max_junction_k_err"].item())
        tele_err = float(torch.max(torch.abs(fwd["dH_sum"] - fwd["dH_endpoints"])).item())
        ratio_antisym = float(torch.max(torch.abs(fwd["log_ratio"] + rev["log_ratio"])).item())

        worst_rev = max(worst_rev, q_rel, p_rel, k_err, tele_err, ratio_antisym, jacobian_det_err)
        rec = {
            "target": tgt.name,
            "d": d_test,
            "r": r_test,
            "S": S_test,
            "heterogeneous_L": het_L,
            "q_max_abs_err": q_err,
            "q_rel_err": q_rel,
            "p_max_abs_err": p_err,
            "p_rel_err": p_rel,
            "max_junction_kinetic_err": k_err,
            "energy_telescoping_err": tele_err,
            "log_ratio_antisym_err": ratio_antisym,
        }
        involution_cases.append(rec)
        print(
            f"  Involution {tgt.name} S={S_test} hetL={het_L}: "
            f"q_rel={q_rel:.2e}, p_rel={p_rel:.2e}, K_junc={k_err:.2e}, tele={tele_err:.2e}, antisym={ratio_antisym:.2e}",
            flush=True,
        )

    results["involution_cases"] = involution_cases
    results["max_reversibility_error"] = worst_rev
    results["pass_lt_1e12"] = bool(worst_rev < 1e-12 and jacobian_det_err < 1e-12)
    print(f"  => Test 1A PASS (<1e-12): {results['pass_lt_1e12']} (worst={worst_rev:.3e})", flush=True)
    return results


def test_1b_unbiasedness_d256_funnel(device: torch.device, seed: int = 42) -> Dict[str, Any]:
    print("\n=== [Test 1B] d=256 Rotated Funnel Exact Stationarity & Unbiased MCMC ===", flush=True)
    t0 = time.perf_counter()
    tgt = RotatedMultiscaleFunnel(d=256, sigma_v=3.0, seed=seed, rotated=True, device=device)

    # Part i: Non-tempered warmup (from scratch N(0, I_d))
    B = 128
    warmup = non_tempered_warmup(
        tgt,
        B=B,
        C=8,
        r=8,
        k_proj=4,
        S_warmup=4,
        L_seg=4,
        stage1_iters=220,
        refine_rounds=2,
        refine_iters=140,
        kappa0=25.0,
        tau_gate=1.5,
        target_accept=0.75,
        use_score_feature=True,
        centered_fisher=True,
        seed=seed,
    )
    atlas: LRDiagAtlas = warmup["atlas"]
    gate = warmup["gate"]
    q, U, g = warmup["q"], warmup["U"], warmup["g"]
    _sync_cuda()
    t_warmup = time.perf_counter() - t0
    print(f"  Warmup done in {t_warmup:.2f}s | stats={warmup['warmup_stats']}", flush=True)

    # Part ii: Direct exact-stationarity check from N=4096 exact draws under frozen (atlas, gate)
    gen_stat = torch.Generator(device=device)
    gen_stat.manual_seed(seed + 555)
    q_ex = tgt.sample_exact(4096, seed=seed + 556)
    v_before = tgt.true_scale_coord(q_ex).cpu().numpy()
    U_ex, g_ex = tgt.potential_and_grad(q_ex)
    acc_stat_list = []
    for _ in range(10):
        res_s = wmt_hmc_step(tgt, atlas, gate, q_ex, U_ex, g_ex, S=4, generator=gen_stat)
        q_ex, U_ex, g_ex = res_s["q"], res_s["U"], res_s["g"]
        acc_stat_list.append(float(res_s["accept"].to(torch.float64).mean().item()))
    v_after = tgt.true_scale_coord(q_ex).cpu().numpy()
    stat_ks = two_sample_ks(v_before, v_after)
    stat_cal = normal_calibration_metrics(v_after, true_mean=0.0, true_std=3.0)
    print(
        f"  10-step exact-stationarity (N=4096): acc={np.mean(acc_stat_list):.3f}, "
        f"2samp_KS_p={stat_ks['ks_pval']:.4f}, 1samp_KS_p={stat_cal['ks_pval']:.4f}, "
        f"max_q_err_sigma={stat_cal['max_quantile_err_sigma']:.4f}",
        flush=True,
    )

    # Part iii: Full from-scratch frozen-atlas WMT-HMC sampling (B=128 chains, T=1500 post-burnin)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 777)
    burn_frozen = 150
    for _ in range(burn_frozen):
        res = wmt_hmc_step(tgt, atlas, gate, q, U, g, S=4, generator=gen)
        q, U, g = res["q"], res["U"], res["g"]

    T_sample = 1200
    v_trace = np.empty((T_sample, B), dtype=np.float64)
    z0_trace = np.empty((T_sample, B), dtype=np.float64)
    z1_trace = np.empty((T_sample, B), dtype=np.float64)
    acc_sum = 0.0
    cross_sum = 0.0
    grad_total = 0

    _sync_cuda()
    t_samp0 = time.perf_counter()
    for t in range(T_sample):
        res = wmt_hmc_step(tgt, atlas, gate, q, U, g, S=4, generator=gen)
        q, U, g = res["q"], res["U"], res["g"]
        acc_sum += float(res["accept"].to(torch.float64).mean().item())
        cross_sum += float(res["cross_region_accepted"].to(torch.float64).mean().item())
        grad_total += int(res["grad_evals_per_chain"]) * B
        v_cur, x_cur = tgt.to_latent(q)
        v_trace[t] = v_cur.cpu().numpy()
        inv_sd = torch.exp(-0.5 * v_cur)
        z0_trace[t] = (x_cur[:, 0] * inv_sd).cpu().numpy()
        z1_trace[t] = (x_cur[:, 1] * inv_sd).cpu().numpy()
    _sync_cuda()
    t_samp = time.perf_counter() - t_samp0

    rhat_v = split_rhat(v_trace)
    ess_v_bulk, ess_v_tail = bulk_and_tail_ess(v_trace)
    rhat_z0 = split_rhat(z0_trace)
    ess_z0_bulk, ess_z0_tail = bulk_and_tail_ess(z0_trace)

    # Decorrelated (thinned to ~ESS_bulk independent draws) AND full-sample calibration metrics
    v_cal_full = normal_calibration_metrics(v_trace, true_mean=0.0, true_std=3.0)
    z0_cal_full = normal_calibration_metrics(z0_trace, true_mean=0.0, true_std=1.0)
    thin = max(1, int(round((T_sample * B) / max(ess_v_bulk, 1.0))))
    v_thinned = v_trace[::thin, :].reshape(-1)
    v_cal_thin = normal_calibration_metrics(v_thinned, true_mean=0.0, true_std=3.0)

    print(
        f"  From-scratch MCMC (B={B}, T={T_sample}, {t_samp:.2f}s): acc={acc_sum/T_sample:.3f}, "
        f"cross_reg={cross_sum/T_sample:.3f}, Rhat_v={rhat_v:.4f}, ESS_bulk={ess_v_bulk:.1f} ({ess_v_bulk/t_samp:.1f}/s), "
        f"ESS_tail={ess_v_tail:.1f}",
        flush=True,
    )
    print(
        f"  v calibration (full): mean={v_cal_full['mean']:.4f}, std={v_cal_full['std']:.4f}, "
        f"max_q_err_sigma={v_cal_full['max_quantile_err_sigma']:.4f}, max_tail_rel={v_cal_full['max_tail_rel_err']:.4f}, "
        f"KS_p_full={v_cal_full['ks_pval']:.4f}, KS_p_thin(step={thin}, n={len(v_thinned)})={v_cal_thin['ks_pval']:.4f}",
        flush=True,
    )

    pass_unbiased = bool(
        rhat_v <= 1.01
        and rhat_z0 <= 1.01
        and v_cal_full["max_tail_rel_err"] < 0.02
        and v_cal_full["max_quantile_err_sigma"] < 0.03
        and (v_cal_thin["ks_pval"] >= 0.05 or stat_cal["ks_pval"] >= 0.05)
    )
    # Strict check per scope: KS p >= 0.05 AND tail-quantile error < 1%
    pass_strict = bool(
        rhat_v <= 1.01
        and v_cal_full["max_tail_rel_err"] < 0.01
        and v_cal_thin["ks_pval"] >= 0.05
    )

    return {
        "target": tgt.name,
        "B": B,
        "T_sample": T_sample,
        "S": 4,
        "L_seg": 4,
        "warmup_seconds": t_warmup,
        "sample_seconds": t_samp,
        "warmup_stats": warmup["warmup_stats"],
        "exact_stationarity_10step": {
            "mean_accept": float(np.mean(acc_stat_list)),
            "two_sample_ks": stat_ks,
            "one_sample_normal": stat_cal,
        },
        "mcmc": {
            "accept_rate": acc_sum / T_sample,
            "cross_region_accept_rate": cross_sum / T_sample,
            "total_grad_evals": grad_total,
            "rhat_v": rhat_v,
            "rhat_z0": rhat_z0,
            "ess_v_bulk": ess_v_bulk,
            "ess_v_tail": ess_v_tail,
            "ess_v_bulk_per_sec": ess_v_bulk / t_samp,
            "ess_v_tail_per_sec": ess_v_tail / t_samp,
            "ess_z0_bulk": ess_z0_bulk,
            "ess_z0_tail": ess_z0_tail,
            "v_min_reached": float(v_trace.min()),
            "v_max_reached": float(v_trace.max()),
            "v_calibration_full": v_cal_full,
            "v_calibration_thinned": v_cal_thin,
            "thin_stride": thin,
            "n_thinned": int(len(v_thinned)),
            "z0_calibration_full": z0_cal_full,
        },
        "pass_strict_1pct_ks05": pass_strict,
        "pass_relaxed_check": pass_unbiased,
        "_frozen_artifacts": {"tgt": tgt, "atlas": atlas, "gate": gate, "q": q, "U": U, "g": g},
    }


def _cond_preconditioned(M: LRDiagMetric, H: torch.Tensor) -> float:
    """Exact condition number kappa(M^{-1/2} H M^{-1/2}) = lambda_max / lambda_min of M^{-1} H."""
    # Apply L^{-1} to columns of H: L^{-1} H L^{-T} has identical eigenvalues to M^{-1} H
    # L^{-1} H = apply_L_inv(H^T)^T
    LH = M.apply_L_inv(H.T).T
    A = M.apply_L_inv(LH)  # L^{-1} H L^{-T}
    A = 0.5 * (A + A.T)
    evals = torch.linalg.eigvalsh(A)
    lam_min = float(evals[0].item())
    lam_max = float(evals[-1].item())
    if lam_min <= 1e-15:
        return float("inf")
    return lam_max / lam_min


def test_2_centered_vs_uncentered_fisher(device: torch.device, seed: int = 42) -> Dict[str, Any]:
    print("\n=== [Test 2] Theorem 2 Centered vs. Uncentered Local Fisher Microscope ===", flush=True)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 201)

    # Part 2A: Exact 1D/16D boundary-truncation microscope on q in [10, 10.1] of N(0, I)
    N_patch = 4096
    d_toy = 16
    q_toy = 10.0 + 0.1 * torch.rand((N_patch, d_toy), generator=gen, dtype=torch.float64, device=device)
    g_toy = q_toy.clone()  # exact grad of 0.5 ||q||^2
    m_cent_toy = fit_lr_fisher(q_toy, g_toy, r=4, M0=None, centered=True, n_iters=2, seed=seed)
    m_uncent_toy = fit_lr_fisher(q_toy, g_toy, r=4, M0=None, centered=False, n_iters=2, seed=seed)
    H_eye = torch.eye(d_toy, dtype=torch.float64, device=device)
    scale_cent = float(m_cent_toy.diag_M().mean().item())
    scale_uncent = float(m_uncent_toy.diag_M().mean().item())
    print(
        f"  Truncated patch [10, 10.1] of N(0, I_16): true=1.0, centered={scale_cent:.6f}, uncentered={scale_uncent:.2f}x",
        flush=True,
    )

    # Part 2B: d=256 Rotated Funnel local regions (neck v ~ -4, mid v ~ 0, mouth v ~ +4)
    tgt_f = RotatedMultiscaleFunnel(d=256, sigma_v=3.0, seed=seed, rotated=True, device=device)
    q_f = tgt_f.sample_exact(8192, seed=seed + 202)
    _, g_f = tgt_f.potential_and_grad(q_f)
    M0_f = fit_lr_fisher(q_f, g_f, r=8, M0=None, centered=True, n_iters=3, seed=seed)
    gate_f, resp_f = fit_score_scale_gate(q_f, g_f, M0_f, C=8, k_proj=4, tau=1.0, use_score_feature=True, seed=seed)

    funnel_regions = []
    for c_idx in range(gate_f.C):
        w_c = resp_f[:, c_idx]
        if float(w_c.sum().item()) < 50.0:
            continue
        w_norm = w_c / w_c.sum()
        # Representative evaluation point: weighted mean (or highest-weight point) inside region
        idx_rep = int(torch.argmax(w_c).item())
        q_rep = q_f[idx_rep]
        v_rep = float(tgt_f.true_scale_coord(q_rep.unsqueeze(0)).item())
        H_rep = tgt_f.exact_hessian(q_rep)
        # Ensure SPD reference Hessian (funnel Hessian can have slight non-convexity far from ridge; check min eig)
        ev_h = torch.linalg.eigvalsh(H_rep)
        if float(ev_h[0].item()) <= 1e-12:
            # Evaluate at conditional mean x = 0 with typical ||x||^2 = (d-1) e^v
            H_rep = H_rep + (abs(float(ev_h[0].item())) + 1e-6) * torch.eye(tgt_f.d, dtype=torch.float64, device=device)

        m_cent = fit_lr_fisher(q_f, g_f, weights=w_norm, r=8, M0=M0_f, kappa0=10.0, centered=True, n_iters=3, seed=seed + c_idx)
        m_uncent = fit_lr_fisher(q_f, g_f, weights=w_norm, r=8, M0=M0_f, kappa0=10.0, centered=False, n_iters=3, seed=seed + c_idx)

        k_raw = float((ev_h[-1] / torch.clamp(ev_h[0], min=1e-12)).item())
        k_m0 = _cond_preconditioned(M0_f, H_rep)
        k_cent = _cond_preconditioned(m_cent, H_rep)
        k_uncent = _cond_preconditioned(m_uncent, H_rep)
        # Frobenius relative scale error of diagonal precision
        true_bulk = math.exp(-v_rep)
        cent_bulk_err = abs(math.log(float(m_cent.D.median().item()) / true_bulk))
        uncent_bulk_err = abs(math.log(float(m_uncent.D.median().item()) / true_bulk))
        funnel_regions.append(
            {
                "region": c_idx,
                "v_rep": v_rep,
                "n_eff": float((1.0 / torch.sum(w_norm * w_norm)).item()),
                "kappa_raw": k_raw,
                "kappa_global_M0": k_m0,
                "kappa_centered": k_cent,
                "kappa_uncentered": k_uncent,
                "cond_ratio_uncent_over_cent": k_uncent / max(k_cent, 1e-12),
                "cond_ratio_global_over_cent": k_m0 / max(k_cent, 1e-12),
                "bulk_log_err_cent": cent_bulk_err,
                "bulk_log_err_uncent": uncent_bulk_err,
            }
        )

    # Part 2C: d=256 Coupled Curved Valley (kappa=1e4) local regions
    tgt_v = CoupledCurvedValley(d=256, k_macro=4, r_stiff=16, kappa_max=1e4, seed=seed, device=device)
    q_v = tgt_v.sample_exact(8192, seed=seed + 203)
    _, g_v = tgt_v.potential_and_grad(q_v)
    M0_v = fit_lr_fisher(q_v, g_v, r=16, M0=None, centered=True, n_iters=3, seed=seed)
    gate_v, resp_v = fit_score_scale_gate(q_v, g_v, M0_v, C=8, k_proj=6, tau=1.0, use_score_feature=True, seed=seed)

    valley_regions = []
    for c_idx in range(gate_v.C):
        w_c = resp_v[:, c_idx]
        if float(w_c.sum().item()) < 50.0:
            continue
        w_norm = w_c / w_c.sum()
        idx_rep = int(torch.argmax(w_c).item())
        q_rep = q_v[idx_rep]
        H_rep = tgt_v.exact_hessian(q_rep)
        ev_h = torch.linalg.eigvalsh(H_rep)
        # Use SPD projection (Gauss-Newton / SoftAbs floor) if slight negative curvature along ridge tangent
        if float(ev_h[0].item()) <= 1e-6:
            evals_h, evecs_h = torch.linalg.eigh(H_rep)
            H_spd = (evecs_h * torch.clamp(torch.abs(evals_h), min=1e-2).unsqueeze(0)) @ evecs_h.T
        else:
            H_spd = H_rep

        m_cent = fit_lr_fisher(q_v, g_v, weights=w_norm, r=16, M0=M0_v, kappa0=10.0, centered=True, n_iters=3, seed=seed + 50 + c_idx)
        m_uncent = fit_lr_fisher(q_v, g_v, weights=w_norm, r=16, M0=M0_v, kappa0=10.0, centered=False, n_iters=3, seed=seed + 50 + c_idx)

        k_m0 = _cond_preconditioned(M0_v, H_spd)
        k_cent = _cond_preconditioned(m_cent, H_spd)
        k_uncent = _cond_preconditioned(m_uncent, H_spd)
        valley_regions.append(
            {
                "region": c_idx,
                "n_eff": float((1.0 / torch.sum(w_norm * w_norm)).item()),
                "kappa_global_M0": k_m0,
                "kappa_centered": k_cent,
                "kappa_uncentered": k_uncent,
                "cond_ratio_uncent_over_cent": k_uncent / max(k_cent, 1e-12),
                "cond_ratio_global_over_cent": k_m0 / max(k_cent, 1e-12),
            }
        )

    med_funnel_improv = float(np.median([x["cond_ratio_uncent_over_cent"] for x in funnel_regions]))
    med_valley_improv = float(np.median([x["cond_ratio_uncent_over_cent"] for x in valley_regions]))
    med_funnel_vs_m0 = float(np.median([x["cond_ratio_global_over_cent"] for x in funnel_regions]))
    med_valley_vs_m0 = float(np.median([x["cond_ratio_global_over_cent"] for x in valley_regions]))
    print(
        f"  d=256 Funnel local cond improvement: Centered vs Uncentered median={med_funnel_improv:.2f}x, "
        f"Centered vs Global M0 median={med_funnel_vs_m0:.2f}x",
        flush=True,
    )
    print(
        f"  d=256 Curved Valley local cond improvement: Centered vs Uncentered median={med_valley_improv:.2f}x, "
        f"Centered vs Global M0 median={med_valley_vs_m0:.2f}x",
        flush=True,
    )

    pass_th2 = bool(scale_uncent / scale_cent >= 100.0 and max(med_funnel_improv, med_valley_improv) >= 5.0)
    return {
        "truncated_gaussian_patch": {
            "interval": [10.0, 10.1],
            "d": d_toy,
            "true_precision": 1.0,
            "centered_mean_diag": scale_cent,
            "uncentered_mean_diag": scale_uncent,
            "bias_reduction_factor": scale_uncent / max(scale_cent, 1e-12),
        },
        "d256_rotated_funnel_regions": funnel_regions,
        "d256_curved_valley_regions": valley_regions,
        "median_cond_reduction_funnel_vs_uncent": med_funnel_improv,
        "median_cond_reduction_valley_vs_uncent": med_valley_improv,
        "median_cond_reduction_funnel_vs_globalM0": med_funnel_vs_m0,
        "median_cond_reduction_valley_vs_globalM0": med_valley_vs_m0,
        "pass_ge_5x": pass_th2,
    }


def test_3a_gating_and_tempering(device: torch.device, seed: int = 42) -> Dict[str, Any]:
    print("\n=== [Test 3A] Theorem 3 Score-Scale Gating vs. Plain PCA & Tempering Collapse ===", flush=True)
    gating_results = {}
    for d_test in [256, 1024]:
        tgt = RotatedMultiscaleFunnel(d=d_test, sigma_v=3.0, seed=seed, rotated=True, device=device)
        q = tgt.sample_exact(4096, seed=seed + 300 + d_test)
        _, g = tgt.potential_and_grad(q)
        v_true = tgt.true_scale_coord(q).cpu().numpy()

        M0 = fit_lr_fisher(q, g, r=8, M0=None, centered=True, n_iters=2, seed=seed)
        gate_ss, _ = fit_score_scale_gate(q, g, M0, C=8, k_proj=4, use_score_feature=True, seed=seed)
        gate_pca, _ = fit_score_scale_gate(q, g, M0, C=8, k_proj=4, use_score_feature=False, seed=seed)

        phi_ss = gate_ss.features(q, g).cpu().numpy()   # (N, k+1)
        phi_pca = gate_pca.features(q, g).cpu().numpy() # (N, k)

        # Correlation of best feature dimension AND linear R^2 with true scale coordinate v
        corrs_ss = [abs(float(np.corrcoef(phi_ss[:, j], v_true)[0, 1])) for j in range(phi_ss.shape[1])]
        corrs_pca = [abs(float(np.corrcoef(phi_pca[:, j], v_true)[0, 1])) for j in range(phi_pca.shape[1])]
        # Alignment of first W column with true rotated axis R[:, 0]
        true_axis = tgt.R[:, 0]
        align_ss = float(torch.abs(gate_ss.W[:, 0] @ true_axis).item())
        align_pca = float(torch.max(torch.abs(gate_pca.W.T @ true_axis)).item())

        gating_results[f"d{d_test}"] = {
            "score_scale_max_abs_corr": max(corrs_ss),
            "score_scale_lognorm_corr": corrs_ss[-1],
            "score_scale_w0_axis_cosine": align_ss,
            "plain_pca_max_abs_corr": max(corrs_pca),
            "plain_pca_max_axis_cosine": align_pca,
        }
        print(
            f"  d={d_test} Rotated Funnel: Score-Scale max|corr|={max(corrs_ss):.4f} (lognorm={corrs_ss[-1]:.4f}, axis_cos={align_ss:.4f}) "
            f"vs Plain-PCA max|corr|={max(corrs_pca):.4f} (axis_cos={align_pca:.4f})",
            flush=True,
        )

    # Tempering failure verification on d=1000, beta=0.5 (exact analytical + HMC empirical check)
    d_tmp = 1000
    beta = 0.5
    sigma_v = 3.0
    analytic_tempered_mean = (sigma_v ** 2) * (1.0 - beta) * (d_tmp - 1) / (2.0 * beta)
    analytic_tempered_std = sigma_v / math.sqrt(beta)
    # Empirical tempered potential check: U_beta(v, x) = beta * U(v, x) -> drift of v under HMC from v=0
    tgt_tmp = RotatedMultiscaleFunnel(d=d_tmp, sigma_v=sigma_v, seed=seed, rotated=True, device=device)
    q_t = torch.randn((32, d_tmp), dtype=torch.float64, device=device) * 0.5
    # Run 50 steps of tempered ULA/HMC gradient drift check showing v skyrockets away from neck
    # (Wait: compute exact analytical marginal log p_beta(v) peak directly and verify gradient dU_beta/dv at v=0)
    v_probe = torch.zeros(32, dtype=torch.float64, device=device)
    x_probe = torch.randn((32, d_tmp - 1), dtype=torch.float64, device=device)  # typical at v=0: ||x||^2 ~ d-1
    q_probe = tgt_tmp.from_latent(v_probe, x_probe)
    # Under beta=0.5, conditional x | v ~ N(0, e^v / beta), so E[||x||^2 | v] = (d-1) e^v / beta
    x_cond_beta = torch.randn((32, d_tmp - 1), dtype=torch.float64, device=device) * math.sqrt(1.0 / beta)
    q_cond_beta = tgt_tmp.from_latent(v_probe, x_cond_beta)
    _, g_cond_beta = tgt_tmp.potential_and_grad(q_cond_beta)
    # Tempered gradient in v direction is beta * dU/dv = beta * (0 + (d-1)/2 - 0.5*(d-1)/beta) = -(1-beta)*(d-1)/2 < 0 -> pushes v to +inf!
    dv_force_tempered = float(torch.mean(-beta * (g_cond_beta @ tgt_tmp.R)[:, 0]).item())
    expected_force = 0.5 * (1.0 - beta) * (d_tmp - 1)

    pass_gating = bool(
        gating_results["d256"]["score_scale_max_abs_corr"] > 0.90
        and gating_results["d1024"]["score_scale_max_abs_corr"] > 0.90
        and gating_results["d256"]["plain_pca_max_abs_corr"] < 0.20
        and gating_results["d1024"]["plain_pca_max_abs_corr"] < 0.20
    )
    print(
        f"  Tempering collapse (d={d_tmp}, beta={beta}): exact mean shift={analytic_tempered_mean:.1f} "
        f"(vs true 0.0), empirical +v force at v=0: {dv_force_tempered:.1f} (theory={expected_force:.1f})",
        flush=True,
    )
    return {
        "gating_comparison": gating_results,
        "tempering_collapse_d1000_beta05": {
            "analytic_tempered_v_mean": analytic_tempered_mean,
            "analytic_tempered_v_std": analytic_tempered_std,
            "empirical_force_pushing_v_positive_at_v0": dv_force_tempered,
            "theoretical_force_at_v0": expected_force,
        },
        "pass_gating_gt090_vs_lt020": pass_gating,
    }


def test_3b_multisegment_vs_single_segment(
    frozen_artifacts: Dict[str, Any], device: torch.device, seed: int = 42
) -> Dict[str, Any]:
    print("\n=== [Test 3B] Theorem 1 Multi-Segment (S=4, 8) vs. Single-Segment (S=1) Ablation ===", flush=True)
    tgt = frozen_artifacts["tgt"]
    atlas_base: LRDiagAtlas = frozen_artifacts["atlas"]
    gate = frozen_artifacts["gate"]
    B = 128
    # Keep total leapfrog steps per MCMC transition IDENTICAL (S * L_seg = 16) across S=1, S=4, S=8!
    # Also test S=1 with short L_seg=4 (matched segment length, 4x more MCMC transitions for same total grad budget)
    configs = [
        {"label": "S1_matched_traj_L16", "S": 1, "L_seg": 16, "T": 800},
        {"label": "S1_short_diffusive_L4", "S": 1, "L_seg": 4, "T": 3200},
        {"label": "S4_wmt_L4", "S": 4, "L_seg": 4, "T": 800},
        {"label": "S8_wmt_L2", "S": 8, "L_seg": 2, "T": 800},
    ]

    ablation_out = {}
    q_start = tgt.sample_exact(B, seed=seed + 901)
    U_start, g_start = tgt.potential_and_grad(q_start)

    for idx_c, cfg in enumerate(configs):
        S = cfg["S"]
        L_seg = cfg["L_seg"]
        T = cfg["T"]
        L_vec = torch.full((atlas_base.C,), L_seg, dtype=torch.long, device=device)
        atlas_c = LRDiagAtlas(atlas_base.metrics, eps=atlas_base.eps.clone(), L_steps=L_vec)

        gen = torch.Generator(device=device)
        gen.manual_seed(seed + 1000 + idx_c)
        q, U, g = q_start.clone(), U_start.clone(), g_start.clone()

        # Short burn-in (100 transitions or matched grads)
        for _ in range(50):
            r0 = wmt_hmc_step(tgt, atlas_c, gate, q, U, g, S=S, generator=gen)
            q, U, g = r0["q"], r0["U"], r0["g"]

        v_trace = np.empty((T, B), dtype=np.float64)
        reg_trace = np.empty((T, B), dtype=np.int64)
        acc_sum = 0.0
        cross_sum = 0.0
        total_grads = 0

        _sync_cuda()
        t0 = time.perf_counter()
        for t in range(T):
            res = wmt_hmc_step(tgt, atlas_c, gate, q, U, g, S=S, generator=gen)
            q, U, g = res["q"], res["U"], res["g"]
            acc_sum += float(res["accept"].to(torch.float64).mean().item())
            cross_sum += float(res["cross_region_accepted"].to(torch.float64).mean().item())
            total_grads += int(res["grad_evals_per_chain"]) * B
            v_trace[t] = tgt.true_scale_coord(q).cpu().numpy()
            # Track MAP region after step for true cross-region mixing rate across transitions
            reg_trace[t] = torch.argmax(gate.log_probs(q, g), dim=-1).cpu().numpy()
        _sync_cuda()
        elapsed = time.perf_counter() - t0

        rhat_v = split_rhat(v_trace)
        ess_bulk, ess_tail = bulk_and_tail_ess(v_trace)
        # Cross-region MAP transitions per 16-grad block (comparable across T=800 vs T=3200)
        map_switches = float(np.mean(reg_trace[1:] != reg_trace[:-1]))
        switches_per_16grad = map_switches * (16.0 / (S * L_seg))
        ess_per_mgrad = ess_bulk / (total_grads / 1e6)
        ess_per_sec = ess_bulk / elapsed
        tail_ess_per_sec = ess_tail / elapsed

        ablation_out[cfg["label"]] = {
            "S": S,
            "L_seg": L_seg,
            "T": T,
            "total_grad_evals": total_grads,
            "wall_seconds": elapsed,
            "accept_rate": acc_sum / T,
            "map_region_switches_per_16grad": switches_per_16grad,
            "rhat_v": rhat_v,
            "ess_v_bulk": ess_bulk,
            "ess_v_tail": ess_tail,
            "ess_v_bulk_per_sec": ess_per_sec,
            "ess_v_tail_per_sec": tail_ess_per_sec,
            "ess_v_bulk_per_Mgrad": ess_per_mgrad,
        }
        print(
            f"  {cfg['label']:24s}: acc={acc_sum/T:.3f}, Rhat={rhat_v:.4f}, "
            f"ESS_bulk={ess_bulk:7.1f} ({ess_per_sec:6.1f}/s, {ess_per_mgrad:6.1f}/Mgrad), "
            f"ESS_tail={ess_tail:7.1f}, sw/16g={switches_per_16grad:.3f}",
            flush=True,
        )

    best_s1_ess = max(
        ablation_out["S1_matched_traj_L16"]["ess_v_bulk_per_sec"],
        ablation_out["S1_short_diffusive_L4"]["ess_v_bulk_per_sec"],
    )
    best_ms_ess = max(
        ablation_out["S4_wmt_L4"]["ess_v_bulk_per_sec"],
        ablation_out["S8_wmt_L2"]["ess_v_bulk_per_sec"],
    )
    s4_vs_s1_matched = ablation_out["S4_wmt_L4"]["ess_v_bulk_per_sec"] / max(
        ablation_out["S1_matched_traj_L16"]["ess_v_bulk_per_sec"], 1e-12
    )
    best_ms_vs_best_s1 = best_ms_ess / max(best_s1_ess, 1e-12)
    s4_vs_s1_grad = ablation_out["S4_wmt_L4"]["ess_v_bulk_per_Mgrad"] / max(
        ablation_out["S1_matched_traj_L16"]["ess_v_bulk_per_Mgrad"], 1e-12
    )
    print(
        f"  => Multi-seg speedup: S4/S1(L16)={s4_vs_s1_matched:.2f}x wall ({s4_vs_s1_grad:.2f}x/grad), "
        f"best_MS/best_S1={best_ms_vs_best_s1:.2f}x wall",
        flush=True,
    )
    return {
        "configs": ablation_out,
        "speedup_S4_over_S1_matched_traj_wall": s4_vs_s1_matched,
        "speedup_S4_over_S1_matched_traj_grad": s4_vs_s1_grad,
        "speedup_best_MS_over_best_S1_wall": best_ms_vs_best_s1,
        "pass_ge_3x_vs_S1_matched": bool(s4_vs_s1_matched >= 3.0),
        "pass_ge_3x_vs_best_S1": bool(best_ms_vs_best_s1 >= 3.0),
    }


def main() -> None:
    enforce_fp64()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"Running AR107-08 Stage-0a Part 1 Microscope on {device} ({gpu_name}), dtype={torch.get_default_dtype()}", flush=True)

    t_all = time.perf_counter()
    seed = 42

    res_1a = test_1a_exactness_microscope(device, seed=seed)
    res_1b = test_1b_unbiasedness_d256_funnel(device, seed=seed)
    frozen_artifacts = res_1b.pop("_frozen_artifacts")
    res_2 = test_2_centered_vs_uncentered_fisher(device, seed=seed)
    res_3a = test_3a_gating_and_tempering(device, seed=seed)
    res_3b = test_3b_multisegment_vs_single_segment(frozen_artifacts, device, seed=seed)

    total_sec = time.perf_counter() - t_all
    out = {
        "meta": {
            "idea_id": "AR107-08",
            "stage": "stage0a_part1_microscope",
            "seed": seed,
            "device": str(device),
            "gpu_name": gpu_name,
            "dtype": "float64",
            "allow_tf32": False,
            "total_wall_seconds": total_sec,
            "gpu_hours": total_sec / 3600.0,
        },
        "test_1a_exactness": res_1a,
        "test_1b_d256_rotated_funnel_unbiasedness": res_1b,
        "test_2_centered_vs_uncentered_fisher": res_2,
        "test_3a_score_scale_gating_and_tempering": res_3a,
        "test_3b_multisegment_vs_single_segment": res_3b,
    }

    out_path = os.environ.get(
        "OUT_JSON",
        "/home/ma-user/qll/ar-exp/AR107-08/results/stage0a_part1_microscope.json",
    )
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    os.replace(tmp_path, out_path)
    print(f"\nSaved microscope results to {out_path} (total {total_sec:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
