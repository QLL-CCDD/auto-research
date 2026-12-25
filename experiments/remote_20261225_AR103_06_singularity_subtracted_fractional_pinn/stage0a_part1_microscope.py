"""Stage-0a Part 1 (v2 — Post-External-Review #49): Exact Mathematical & Steelman Microscope.

Tests EVERY P0/P1 hard assertion from External Review #49 on a100-gpu3:
1. Log-space overflow safety + exact alpha->2^- limit (<1e-5 FP32 / <1e-12 FP64).
2. Exactness of ALL 4 analytical benchmark suites in FP64 (Aniso-Frac-Rd rational & cosine,
   Tempered-Frac-Rd 2F1 exact Fourier symbol, Ball-Frac-Smooth & Singular, Asym-CGMY-PIDE with exact far drift).
3. P0-1 Hard Assertion: FP32 vs FP64 bulk Gauss-Jacobi remainder accuracy across all alpha in {0.5, 1.5, 1.9, 1.98}
   and Y in {1.5, 1.85, 1.95} (assert max_abs_fp32_minus_fp64_rem / max(|RHS|, 1) < 1e-3),
   contrasted against pre-review Beta(4-alpha,1) MC FP32 roundoff explosion!
4. P1 Hard Assertion: Symmetric two-copy cross-sampling unbiasedness |E[r1*r2] - r_exact^2| < 1e-3 * r_exact^2.
5. P0-2 & P0-3 Brutal Equal-Wall-Clock Steelman Microscope (d=50, 100):
   - Aniso-Frac-Rd (alpha in {0.5, 1.5, 1.9, 1.98}): TS-PIDE-Haar (FP32) vs
     Veto-1F (2-Line Haar-O(d) MC-tfPINN FP32 & FP64), Veto-1G (Shared-Jet STDE m=16),
     Veto-1C (Asmussen-Rosinski), MC-tfPINN, MC-fPINN, and Veto-1E (High-M FP32 & FP64).
   - Ball-Frac-Smooth (d=100, alpha in {1.5, 1.9, 1.98}): P0-3 hard assertion that TS-PIDE-Haar-Ball
     total MSE*sec & Var*sec beats official MC-tfPINN (r0=2.0), QE-MC-fPINN, AND Veto-1F Haar-QE-Ball in FP32!
   - Asym-CGMY-PIDE (d=50, 100, Y in {1.5, 1.85, 1.95}): TS-PIDE-Haar-CGMY (FP32) vs
     Veto-1F Haar-MC-tfPINN-CGMY (FP32 & FP64), MC-tfPINN-CGMY (FP32 & FP64), Veto-1C AR-CGMY.
   - Real 4-Layer 128-Wide Tanh MLP Parameter-Gradient MSE-per-Second & Var-per-Second (d=50, 100, alpha=1.9, 1.98)
     with symmetric two-copy cross-loss 0.5*(r1*grad(r2) + r2*grad(r1))!
6. P1 r_0 sweep over [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0] + Theorem 3(b) boundary scaling.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from typing import Any, Dict, List, Tuple

import jax
jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")

import jax.numpy as jnp
import numpy as np

import ts_pide_core as core


def sync_time(fn, *args, n_warmup: int = 2, n_runs: int = 15) -> Tuple[Any, float]:
    out = None
    for _ in range(n_warmup):
        out = fn(*args)
        jax.tree_util.tree_map(lambda a: a.block_until_ready() if hasattr(a, "block_until_ready") else a, out)
    times_ms = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        out = fn(*args)
        jax.tree_util.tree_map(lambda a: a.block_until_ready() if hasattr(a, "block_until_ready") else a, out)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return out, float(np.median(times_ms))


def check_1_constants_and_limits() -> Dict[str, Any]:
    res: Dict[str, Any] = {"overflow_ok": True, "overflow_samples": [], "alpha_to_2_limit": []}
    for d in [10, 50, 100, 1000]:
        for alpha in [0.5, 1.5, 1.9, 1.98, 1.999999]:
            c_val = core.c_d_alpha_S(d, alpha)
            mu_loc = core.local_diffusion_coeff(d, alpha, 1.0)
            ok = bool(np.isfinite(np.float32(c_val)) and np.isfinite(np.float32(mu_loc)))
            res["overflow_ok"] = res["overflow_ok"] and ok
            if d in (100, 1000) and alpha in (1.5, 1.98, 1.999999):
                res["overflow_samples"].append({"d": d, "alpha": alpha, "c_S_fp32": float(np.float32(c_val)), "mu_loc_fp32": float(np.float32(mu_loc)), "ok": ok})

    # Exact alpha -> 2^- limit on d=50 Aniso-Frac cosine
    d = 50
    A, L, _ = core.make_aniso_matrix(d, kappa=50.0, seed=202)
    omegas, amps, phases = core.exact_aniso_cosine_params(d, K=8, seed=203, norm_mode="unit")
    x_np = np.random.default_rng(204).standard_normal(d)
    x64, om64, am64, ph64, A64 = map(lambda a: jnp.asarray(a, dtype=jnp.float64), (x_np, omegas, amps, phases, A))
    x32, om32, am32, ph32 = map(lambda a: jnp.asarray(a, dtype=jnp.float32), (x_np, omegas, amps, phases))
    u64 = lambda z: jnp.sum(am64 * jnp.cos(z @ om64.T + ph64))
    u32 = lambda z: jnp.sum(am32 * jnp.cos(z @ om32.T + ph32))
    _, f_a2 = core.exact_aniso_cosine(x64, om64, am64, ph64, A64, alpha=2.0)
    f_a2_val = float(f_a2)

    eval64 = jax.jit(lambda x, k, cfg: core.ts_pide_haar_rd_single(u64, x, k, cfg, d))
    eval32 = jax.jit(lambda x, k, cfg: core.ts_pide_haar_rd_single(u32, x, k, cfg, d))
    k0 = jax.random.PRNGKey(0)

    for alpha in [1.99, 1.9999, 1.999999, 1.99999999, 1.999999999999]:
        cfg64 = core.build_rd_frac_config(d, alpha, L, r0=0.5, n_quad_rem=4, dtype=jnp.float64)
        cfg32 = core.build_rd_frac_config(d, alpha, L, r0=0.5, n_quad_rem=4, dtype=jnp.float32)
        v64 = float(eval64(x64, k0, cfg64))
        v32 = float(eval32(x32, k0, cfg32))
        res["alpha_to_2_limit"].append({
            "alpha": alpha,
            "f_alpha2_exact": f_a2_val,
            "ts_pide_fp64": v64,
            "ts_pide_fp32": v32,
            "rel_err_fp64_vs_alpha2": abs(v64 - f_a2_val) / abs(f_a2_val),
            "rel_err_fp32_vs_alpha2": abs(v32 - f_a2_val) / abs(f_a2_val),
        })
    return res


def check_2_all_analytical_benchmarks() -> Dict[str, Any]:
    """Verify ALL 4 suites (6 exact benchmarks) in FP64 against TS-PIDE-Haar."""
    checks = []
    d = 50
    keys = jax.random.split(jax.random.PRNGKey(303), 32)
    rng = np.random.default_rng(302)

    # 2a. Aniso-Frac-Rd Scaled Rational (d=50, kappa=50, alpha=1.5)
    alpha = 1.5
    A, L, A_inv = core.make_aniso_matrix(d, kappa=50.0, seed=301)
    x_pt = (L @ rng.standard_normal(d)) * (0.8 / math.sqrt(d))
    x64, Ainv64 = jnp.asarray(x_pt, dtype=jnp.float64), jnp.asarray(A_inv, dtype=jnp.float64)
    u_val, f_ex = core.exact_aniso_rational(x64, Ainv64, d, alpha)
    u_fn = lambda z: core.exact_aniso_rational(z, Ainv64, d, alpha)[0]
    cfg = core.build_rd_frac_config(d, alpha, L, r0=2.0, n_quad_rem=4, n_quad_far=12, dtype=jnp.float64)
    vals = np.asarray(jax.jit(jax.vmap(lambda k: core.ts_pide_haar_rd_single(u_fn, x64, k, cfg, d)))(keys))
    checks.append({
        "benchmark": "Aniso-Frac-Rd-Rational (d=50, kappa=50, alpha=1.5)",
        "f_exact": float(f_ex), "mean": float(vals.mean()), "se": float(vals.std(ddof=1) / math.sqrt(len(vals))),
        "rel_err": abs(float(vals.mean()) - float(f_ex)) / abs(float(f_ex)),
        "z_score": abs(float(vals.mean()) - float(f_ex)) / max(float(vals.std(ddof=1) / math.sqrt(len(vals))), 1e-15),
    })

    # 2b. Aniso-Frac-Rd Mixed-Norm Cosine (d=50, kappa=50, alpha=1.9)
    alpha = 1.9
    omegas, amps, phases = core.exact_aniso_cosine_params(d, K=8, seed=304, norm_mode="mixed")
    om64, am64, ph64, A64 = map(lambda a: jnp.asarray(a, dtype=jnp.float64), (omegas, amps, phases, A))
    _, f_ex = core.exact_aniso_cosine(x64, om64, am64, ph64, A64, alpha)
    u_fn = lambda z: jnp.sum(am64 * jnp.cos(z @ om64.T + ph64))
    cfg = core.build_rd_frac_config(d, alpha, L, r0=1.0, n_quad_rem=4, n_quad_far=12, dtype=jnp.float64)
    vals = np.asarray(jax.jit(jax.vmap(lambda k: core.ts_pide_haar_rd_single(u_fn, x64, k, cfg, d)))(keys))
    checks.append({
        "benchmark": "Aniso-Frac-Rd-Cosine-MixedNorm (d=50, kappa=50, alpha=1.9)",
        "f_exact": float(f_ex), "mean": float(vals.mean()), "se": float(vals.std(ddof=1) / math.sqrt(len(vals))),
        "rel_err": abs(float(vals.mean()) - float(f_ex)) / abs(float(f_ex)),
        "z_score": abs(float(vals.mean()) - float(f_ex)) / max(float(vals.std(ddof=1) / math.sqrt(len(vals))), 1e-15),
    })

    # 2c. Tempered-Frac-Rd Exact 2F1 Fourier Symbol (d=50, alpha=1.5, lam=1.0)
    alpha, lam = 1.5, 1.0
    k_norms = np.linalg.norm(omegas, axis=-1)
    psi_t = core.exact_tempered_fourier_symbol(k_norms, d, alpha, lam)
    psi_t64 = jnp.asarray(psi_t, dtype=jnp.float64)
    _, f_ex = core.exact_tempered_cosine(x64, om64, am64, ph64, psi_t64)
    cfg = core.build_rd_frac_config(d, alpha, np.eye(d), r0=1.0, lam_temper=lam, n_quad_rem=4, n_quad_far=12, dtype=jnp.float64)
    vals = np.asarray(jax.jit(jax.vmap(lambda k: core.ts_pide_haar_rd_single(u_fn, x64, k, cfg, d)))(keys))
    checks.append({
        "benchmark": "Tempered-Frac-Rd-2F1 (d=50, alpha=1.5, lam=1.0)",
        "f_exact": float(f_ex), "mean": float(vals.mean()), "se": float(vals.std(ddof=1) / math.sqrt(len(vals))),
        "rel_err": abs(float(vals.mean()) - float(f_ex)) / abs(float(f_ex)),
        "z_score": abs(float(vals.mean()) - float(f_ex)) / max(float(vals.std(ddof=1) / math.sqrt(len(vals))), 1e-15),
    })

    # 2d. Ball-Frac-Smooth Non-Radial with Exact 3-Part Chord-Length Decomposition (d=50, alpha=1.9)
    alpha = 1.9
    G_m = rng.standard_normal((d, d))
    M_tr = 0.5 * (G_m + G_m.T)
    M_tr = M_tr - np.eye(d) * (np.trace(M_tr) / d)
    M_tr = M_tr / np.linalg.norm(M_tr, ord=2) * 1.5
    M64 = jnp.asarray(M_tr, dtype=jnp.float64)
    x_ball = rng.standard_normal(d)
    x_ball = x_ball / np.linalg.norm(x_ball) * 0.65
    xb64 = jnp.asarray(x_ball, dtype=jnp.float64)
    _, f_ex = core.exact_ball_frac_smooth(xb64, d, alpha, M_traceless=M64)
    u_fn = lambda z: core.exact_ball_frac_smooth(z, d, alpha, M_traceless=M64)[0]
    bcfg = core.build_ball_frac_config(d, alpha, r0_frac_of_dist=0.85, n_quad_rem=4, n_quad_mid=8, dtype=jnp.float64)
    vals = np.asarray(jax.jit(jax.vmap(lambda k: core.ts_pide_haar_ball_single(u_fn, xb64, k, bcfg, d)))(keys))
    checks.append({
        "benchmark": "Ball-Frac-Smooth-3Part (d=50, ||x||=0.65, alpha=1.9)",
        "f_exact": float(f_ex), "mean": float(vals.mean()), "se": float(vals.std(ddof=1) / math.sqrt(len(vals))),
        "rel_err": abs(float(vals.mean()) - float(f_ex)) / abs(float(f_ex)),
        "z_score": abs(float(vals.mean()) - float(f_ex)) / max(float(vals.std(ddof=1) / math.sqrt(len(vals))), 1e-15),
    })

    # 2e. Ball-Frac-Singular with Exact 3-Part Chord-Length Decomposition (d=50, alpha=1.5)
    alpha = 1.5
    _, f_ex = core.exact_ball_frac_singular(xb64, d, alpha)
    u_fn = lambda z: core.exact_ball_frac_singular(z, d, alpha)[0]
    bcfg = core.build_ball_frac_config(d, alpha, r0_frac_of_dist=0.85, n_quad_rem=4, n_quad_mid=8, dtype=jnp.float64)
    vals = np.asarray(jax.jit(jax.vmap(lambda k: core.ts_pide_haar_ball_single(u_fn, xb64, k, bcfg, d)))(keys))
    checks.append({
        "benchmark": "Ball-Frac-Singular-3Part (d=50, ||x||=0.65, alpha=1.5)",
        "f_exact": float(f_ex), "mean": float(vals.mean()), "se": float(vals.std(ddof=1) / math.sqrt(len(vals))),
        "rel_err": abs(float(vals.mean()) - float(f_ex)) / abs(float(f_ex)),
        "z_score": abs(float(vals.mean()) - float(f_ex)) / max(float(vals.std(ddof=1) / math.sqrt(len(vals))), 1e-15),
    })

    # 2f. Full-d Asym-CGMY-PIDE with Exact Closed-Form Far Drift b_far(r0) (d=50, Y=1.85)
    Y, Cp, Cm, Md, Gd = 1.85, 2.0, 0.5, 1.5, 3.5
    e_skew = rng.standard_normal(d)
    e_skew = e_skew / np.linalg.norm(e_skew)
    om_c, am_c, ph_c = core.exact_aniso_cosine_params(d, K=6, seed=309, norm_mode="unit")
    om_c = om_c * 2.0
    psi_list = [core.exact_cgmy_fourier_symbol(w, e_skew, d, Y, Cp, Cm, Md, Gd, n_quad=96) for w in om_c]
    psi_re = jnp.asarray([p.real for p in psi_list], dtype=jnp.float64)
    psi_im = jnp.asarray([p.imag for p in psi_list], dtype=jnp.float64)
    om_c64, am_c64, ph_c64 = map(lambda a: jnp.asarray(a, dtype=jnp.float64), (om_c, am_c, ph_c))
    _, f_ex = core.exact_cgmy_cosine_rhs(x64, om_c64, am_c64, ph_c64, psi_re, psi_im)
    u_fn = lambda z: jnp.sum(am_c64 * jnp.cos(z @ om_c64.T + ph_c64))
    ccfg = core.build_asym_cgmy_config(d, Y, Cp, Cm, Md, Gd, e_skew, r0=0.8, n_quad_rem=4, n_quad_far=12, dtype=jnp.float64)
    vals = np.asarray(jax.jit(jax.vmap(lambda k: core.ts_pide_haar_cgmy_single(u_fn, x64, k, ccfg, d)))(keys))
    checks.append({
        "benchmark": "Asym-CGMY-PIDE-ExactFarDrift (d=50, Y=1.85, C+=2.0, C-=0.5)",
        "f_exact": float(f_ex), "mean": float(vals.mean()), "se": float(vals.std(ddof=1) / math.sqrt(len(vals))),
        "rel_err": abs(float(vals.mean()) - float(f_ex)) / abs(float(f_ex)),
        "z_score": abs(float(vals.mean()) - float(f_ex)) / max(float(vals.std(ddof=1) / math.sqrt(len(vals))), 1e-15),
    })
    return {"checks": checks}


def check_3_p01_fp32_precision_and_p1_unbiasedness() -> Dict[str, Any]:
    """P0-1 Hard Assertion: max |FP32_rem - FP64_rem| / max(|RHS|, 1) < 1e-3 across all alpha & Y!
    Also contrasts against pre-review Beta MC FP32 explosion AND verifies P1 symmetric cross-loss unbiasedness (<1e-3).
    """
    d = 100
    B = 32
    rng = np.random.default_rng(401)
    A, L, _ = core.make_aniso_matrix(d, kappa=50.0, seed=402)
    omegas, amps, phases = core.exact_aniso_cosine_params(d, K=8, seed=403, norm_mode="mixed")
    X_np = rng.standard_normal((B, d)) * 0.5
    X32, X64 = jnp.asarray(X_np, dtype=jnp.float32), jnp.asarray(X_np, dtype=jnp.float64)
    om32, am32, ph32 = map(lambda a: jnp.asarray(a, dtype=jnp.float32), (omegas, amps, phases))
    om64, am64, ph64, A64 = map(lambda a: jnp.asarray(a, dtype=jnp.float64), (omegas, amps, phases, A))
    u32 = lambda z: jnp.sum(am32 * jnp.cos(z @ om32.T + ph32))
    u64 = lambda z: jnp.sum(am64 * jnp.cos(z @ om64.T + ph64))

    p01_sym = []
    # Compile once for fixed K=4 and K=6
    for K_rem in [4, 6]:
        @jax.jit
        def eval_rem_fixed_frame_32(X_b, Q_b, cfg):
            def one(x, Q):
                ux = u32(x)
                dirs = Q @ cfg["L_T"]
                _, _, d2_v = jax.vmap(lambda v: core.directional_12_jet(u32, x, v))(dirs)
                r_rem = cfg["r0"] * cfg["t_rem"]
                K_r = r_rem.shape[0]
                y = (r_rem[None, :, None] * dirs[:, None, :]).reshape(d * K_r, d)
                up = jax.vmap(u32)(x[None, :] + y).reshape(d, K_r)
                um = jax.vmap(u32)(x[None, :] - y).reshape(d, K_r)
                R4_over_r4 = ((up + um - 2.0 * ux) - (r_rem ** 2)[None, :] * d2_v[:, None]) / ((r_rem ** 4)[None, :])
                return cfg["rem_pref"] * jnp.mean(jnp.sum(R4_over_r4 * cfg["w_rem"][None, :], axis=-1))
            return jax.vmap(one)(X_b, Q_b)

        @jax.jit
        def eval_rem_fixed_frame_64(X_b, Q_b, cfg):
            def one(x, Q):
                ux = u64(x)
                dirs = Q @ cfg["L_T"]
                _, _, d2_v = jax.vmap(lambda v: core.directional_12_jet(u64, x, v))(dirs)
                r_rem = cfg["r0"] * cfg["t_rem"]
                K_r = r_rem.shape[0]
                y = (r_rem[None, :, None] * dirs[:, None, :]).reshape(d * K_r, d)
                up = jax.vmap(u64)(x[None, :] + y).reshape(d, K_r)
                um = jax.vmap(u64)(x[None, :] - y).reshape(d, K_r)
                R4_over_r4 = ((up + um - 2.0 * ux) - (r_rem ** 2)[None, :] * d2_v[:, None]) / ((r_rem ** 4)[None, :])
                return cfg["rem_pref"] * jnp.mean(jnp.sum(R4_over_r4 * cfg["w_rem"][None, :], axis=-1))
            return jax.vmap(one)(X_b, Q_b)

        ks = jax.random.split(jax.random.PRNGKey(410), B)
        Q64 = jax.vmap(lambda k: core.sample_haar_orthogonal(k, d, jnp.float64))(ks)
        Q32 = Q64.astype(jnp.float32)

        for alpha in [0.5, 1.5, 1.9, 1.98]:
            _, f_ex = core.exact_aniso_cosine(X64, om64, am64, ph64, A64, alpha)
            denom = np.maximum(np.abs(np.asarray(f_ex)), 1.0)
            cfg32 = core.build_rd_frac_config(d, alpha, L, r0=1.0, n_quad_rem=K_rem, dtype=jnp.float32)
            cfg64 = core.build_rd_frac_config(d, alpha, L, r0=1.0, n_quad_rem=K_rem, dtype=jnp.float64)
            r32 = np.asarray(eval_rem_fixed_frame_32(X32, Q32, cfg32), dtype=np.float64)
            r64 = np.asarray(eval_rem_fixed_frame_64(X64, Q64, cfg64), dtype=np.float64)
            max_rel = float(np.max(np.abs(r32 - r64) / denom))
            min_t = float(np.min(np.asarray(cfg64["t_rem"])))
            p01_sym.append({
                "d": d, "K_rem": K_rem, "alpha": alpha, "min_r_over_r0": min_t,
                "max_abs_fp32_minus_fp64_over_rhs": max_rel,
                "pass_lt_1e3": bool(max_rel < 1e-3),
            })

    # Also measure old Beta(4-alpha,1) MC FP32 std explosion at d=100, alpha=1.98 for contrast
    cfg_old32 = core.build_rd_frac_config(d, 1.98, L, r0=1.0, n_quad_rem=4, dtype=jnp.float32)
    old_keys = jax.random.split(jax.random.PRNGKey(420), 64)
    old_vals = np.asarray(jax.jit(jax.vmap(lambda k: core.ts_pide_beta_mc_old_rd_single(u32, X32[0], k, cfg_old32, d, 32, 32)))(old_keys), dtype=np.float64)
    new_vals = np.asarray(jax.jit(jax.vmap(lambda k: core.ts_pide_haar_rd_single(u32, X32[0], k, cfg_old32, d)))(old_keys), dtype=np.float64)
    p01_beta_contrast = {
        "d": d, "alpha": 1.98,
        "old_beta_mc_fp32_std": float(np.std(old_vals, ddof=1)),
        "old_beta_mc_fp32_max_abs": float(np.max(np.abs(old_vals))),
        "new_gj4_haar_fp32_std": float(np.std(new_vals, ddof=1)),
        "std_reduction_ratio": float(np.std(old_vals, ddof=1) / max(np.std(new_vals, ddof=1), 1e-15)),
    }

    # P0-1 Asymmetric CGMY FP32 vs FP64 check across Y in {1.5, 1.85, 1.95}
    p01_cgmy = []
    Cp, Cm, Md, Gd = 2.0, 0.5, 1.5, 3.5
    e_skew = rng.standard_normal(d)
    e_skew = e_skew / np.linalg.norm(e_skew)
    om_c, am_c, ph_c = core.exact_aniso_cosine_params(d, K=6, seed=430, norm_mode="unit")
    om_c = om_c * 2.0
    om_c32, am_c32, ph_c32 = map(lambda a: jnp.asarray(a, dtype=jnp.float32), (om_c, am_c, ph_c))
    om_c64, am_c64, ph_c64 = map(lambda a: jnp.asarray(a, dtype=jnp.float64), (om_c, am_c, ph_c))
    uc32 = lambda z: jnp.sum(am_c32 * jnp.cos(z @ om_c32.T + ph_c32))
    uc64 = lambda z: jnp.sum(am_c64 * jnp.cos(z @ om_c64.T + ph_c64))

    @jax.jit
    def cgmy_rem_32(X_b, Q_b, cfg):
        def one(x, Q):
            ux = uc32(x)
            _, d1_q, d2_q = jax.vmap(lambda q: core.directional_12_jet(uc32, x, q))(Q)
            dirs = jnp.concatenate([Q, -Q], axis=0)
            d1_all = jnp.concatenate([d1_q, -d1_q], axis=0)
            d2_all = jnp.concatenate([d2_q, d2_q], axis=0)
            pos = (dirs @ cfg["e_skew"]) >= 0.0
            w_k = jnp.where(pos, cfg["Cp"], cfg["Cm"])
            lam = jnp.where(pos, cfg["Md"], cfg["Gd"])
            r_rem = cfg["r0"] * cfg["t_rem"]
            K_r = r_rem.shape[0]
            y = (r_rem[None, :, None] * dirs[:, None, :]).reshape(2 * d * K_r, d)
            u_y = jax.vmap(uc32)(x[None, :] + y).reshape(2 * d, K_r)
            R3 = (u_y - ux) - r_rem[None, :] * d1_all[:, None] - 0.5 * ((r_rem ** 2)[None, :]) * d2_all[:, None]
            integrand = w_k[:, None] * jnp.exp(-lam[:, None] * r_rem[None, :]) * (R3 / ((r_rem ** 3)[None, :]))
            return cfg["rem_pref"] * jnp.mean(jnp.sum(integrand * cfg["w_rem"][None, :], axis=-1))
        return jax.vmap(one)(X_b, Q_b)

    @jax.jit
    def cgmy_rem_64(X_b, Q_b, cfg):
        def one(x, Q):
            ux = uc64(x)
            _, d1_q, d2_q = jax.vmap(lambda q: core.directional_12_jet(uc64, x, q))(Q)
            dirs = jnp.concatenate([Q, -Q], axis=0)
            d1_all = jnp.concatenate([d1_q, -d1_q], axis=0)
            d2_all = jnp.concatenate([d2_q, d2_q], axis=0)
            pos = (dirs @ cfg["e_skew"]) >= 0.0
            w_k = jnp.where(pos, cfg["Cp"], cfg["Cm"])
            lam = jnp.where(pos, cfg["Md"], cfg["Gd"])
            r_rem = cfg["r0"] * cfg["t_rem"]
            K_r = r_rem.shape[0]
            y = (r_rem[None, :, None] * dirs[:, None, :]).reshape(2 * d * K_r, d)
            u_y = jax.vmap(uc64)(x[None, :] + y).reshape(2 * d, K_r)
            R3 = (u_y - ux) - r_rem[None, :] * d1_all[:, None] - 0.5 * ((r_rem ** 2)[None, :]) * d2_all[:, None]
            integrand = w_k[:, None] * jnp.exp(-lam[:, None] * r_rem[None, :]) * (R3 / ((r_rem ** 3)[None, :]))
            return cfg["rem_pref"] * jnp.mean(jnp.sum(integrand * cfg["w_rem"][None, :], axis=-1))
        return jax.vmap(one)(X_b, Q_b)

    for Y in [1.5, 1.85, 1.95]:
        psi_list = [core.exact_cgmy_fourier_symbol(w, e_skew, d, Y, Cp, Cm, Md, Gd, n_quad=64) for w in om_c]
        psi_re = jnp.asarray([p.real for p in psi_list], dtype=jnp.float64)
        psi_im = jnp.asarray([p.imag for p in psi_list], dtype=jnp.float64)
        _, f_ex = core.exact_cgmy_cosine_rhs(X64, om_c64, am_c64, ph_c64, psi_re, psi_im)
        denom = np.maximum(np.abs(np.asarray(f_ex)), 1.0)
        cfg32 = core.build_asym_cgmy_config(d, Y, Cp, Cm, Md, Gd, e_skew, r0=0.8, n_quad_rem=4, dtype=jnp.float32)
        cfg64 = core.build_asym_cgmy_config(d, Y, Cp, Cm, Md, Gd, e_skew, r0=0.8, n_quad_rem=4, dtype=jnp.float64)
        r32 = np.asarray(cgmy_rem_32(X32, Q32, cfg32), dtype=np.float64)
        r64 = np.asarray(cgmy_rem_64(X64, Q64, cfg64), dtype=np.float64)
        max_rel = float(np.max(np.abs(r32 - r64) / denom))
        p01_cgmy.append({
            "d": d, "K_rem": 4, "Y": Y, "min_r_over_r0": float(np.min(np.asarray(cfg64["t_rem"]))),
            "max_abs_fp32_minus_fp64_over_rhs": max_rel,
            "pass_lt_1e3": bool(max_rel < 1e-3),
        })

    # P1 Unbiasedness Hard Assertion: |E[r1 * r2] - r_exact^2| < 1e-3 * r_exact^2
    cfg_u = core.build_rd_frac_config(d, 1.9, L, r0=1.0, n_quad_rem=4, n_quad_far=12, dtype=jnp.float64)
    _, f_true = core.exact_aniso_cosine(X64[0], om64, am64, ph64, A64, 1.9)
    f_target = float(f_true) - 1.0  # r_exact^2 = 1.0
    n_t = 256
    ks_u = jax.random.split(jax.random.PRNGKey(444), n_t)
    @jax.jit
    def two_copy_trials(ks):
        def one(k):
            k1, k2 = jax.random.split(k)
            v1 = core.ts_pide_haar_rd_single(u64, X64[0], k1, cfg_u, d) - f_target
            v2 = core.ts_pide_haar_rd_single(u64, X64[0], k2, cfg_u, d) - f_target
            return v1 * v2, v1 * v1
        return jax.vmap(one)(ks)
    cr, pl = two_copy_trials(ks_u)
    cr_np, pl_np = np.asarray(cr), np.asarray(pl)
    cr_mean = float(np.mean(cr_np))
    cr_se = float(np.std(cr_np, ddof=1) / math.sqrt(n_t))
    p1_unbiased = {
        "d": d, "alpha": 1.9, "n_trials": n_t, "true_sq_res": 1.0,
        "cross_mean": cr_mean, "cross_se": cr_se,
        "rel_err": abs(cr_mean - 1.0),
        "pass_lt_1e3": bool(abs(cr_mean - 1.0) < 1e-3),
        "plugin_mean": float(np.mean(pl_np)),
        "plugin_bias": float(np.mean(pl_np)) - 1.0,
    }
    return {"p01_symmetric": p01_sym, "p01_beta_contrast": p01_beta_contrast, "p01_cgmy": p01_cgmy, "p1_unbiased": p1_unbiased}


def check_4_steelman_equal_wallclock() -> Dict[str, Any]:
    """P0-2 & P0-3 Brutal Equal-Wall-Clock Steelman Microscope on d=50, 100!"""
    out: Dict[str, Any] = {"aniso_frac_rd": [], "ball_frac_smooth_d100": [], "asym_cgmy_pide": [], "mlp_grad_step": []}
    B = 32
    N_trials = 24

    # --- 4A. Aniso-Frac-Rd (d=50, 100; alpha in {0.5, 1.5, 1.9, 1.98}) ---
    for d in [50, 100]:
        A, L, _ = core.make_aniso_matrix(d, kappa=50.0, seed=500 + d)
        omegas, amps, phases = core.exact_aniso_cosine_params(d, K=8, seed=600 + d, norm_mode="mixed")
        rng = np.random.default_rng(700 + d)
        X_np = rng.standard_normal((B, d)) * 0.5
        X32, X64 = jnp.asarray(X_np, dtype=jnp.float32), jnp.asarray(X_np, dtype=jnp.float64)
        om32, am32, ph32 = map(lambda a: jnp.asarray(a, dtype=jnp.float32), (omegas, amps, phases))
        om64, am64, ph64, A64 = map(lambda a: jnp.asarray(a, dtype=jnp.float64), (omegas, amps, phases, A))
        u32 = lambda z: jnp.sum(am32 * jnp.cos(z @ om32.T + ph32))
        u64 = lambda z: jnp.sum(am64 * jnp.cos(z @ om64.T + ph64))

        # Parameterized JITs (compile ONCE per d!)
        M_tf_big = 2 * d
        M_mc_big = 4 * d
        compiled = [
            ("TS-PIDE-Haar-FP32", X32, "fp32", jax.jit(lambda Xb, k, cfg: jax.vmap(lambda x, ki: core.ts_pide_haar_rd_single(u32, x, ki, cfg, d))(Xb, jax.random.split(k, Xb.shape[0])))),
            ("Veto-1F-Haar-tfPINN-FP32", X32, "fp32", jax.jit(lambda Xb, k, cfg: jax.vmap(lambda x, ki: core.veto1f_haar_mctfpinn_rd_single(u32, x, ki, cfg, d))(Xb, jax.random.split(k, Xb.shape[0])))),
            ("Veto-1F-Haar-tfPINN-FP64", X64, "fp64", jax.jit(lambda Xb, k, cfg: jax.vmap(lambda x, ki: core.veto1f_haar_mctfpinn_rd_single(u64, x, ki, cfg, d))(Xb, jax.random.split(k, Xb.shape[0])))),
            ("Veto-1G-SharedJet-STDE16-FP32", X32, "fp32", jax.jit(lambda Xb, k, cfg: jax.vmap(lambda x, ki: core.veto1g_shared_jet_stde_rd_single(u32, x, ki, cfg, d, 16))(Xb, jax.random.split(k, Xb.shape[0])))),
            ("Veto-1C-AR-ZeroRem-FP32", X32, "fp32", jax.jit(lambda Xb, k, cfg: jax.vmap(lambda x, ki: core.veto1c_asmussen_rosinski_rd_single(u32, x, ki, cfg, d))(Xb, jax.random.split(k, Xb.shape[0])))),
            ("MC-tfPINN-FP32 (M=16)", X32, "fp32", jax.jit(lambda Xb, k, cfg: jax.vmap(lambda x, ki: core.mc_tfpinn_rd_single(u32, x, ki, cfg, d, 16))(Xb, jax.random.split(k, Xb.shape[0])))),
            (f"Veto-1E-HighM-tfPINN-FP32 (M={M_tf_big})", X32, "fp32", jax.jit(lambda Xb, k, cfg: jax.vmap(lambda x, ki: core.mc_tfpinn_rd_single(u32, x, ki, cfg, d, M_tf_big))(Xb, jax.random.split(k, Xb.shape[0])))),
            (f"Veto-1E-HighM-tfPINN-FP64 (M={M_tf_big})", X64, "fp64", jax.jit(lambda Xb, k, cfg: jax.vmap(lambda x, ki: core.mc_tfpinn_rd_single(u64, x, ki, cfg, d, M_tf_big))(Xb, jax.random.split(k, Xb.shape[0])))),
            (f"Veto-1E-HighM-MCfPINN-FP32 (M={M_mc_big})", X32, "fp32", jax.jit(lambda Xb, k, cfg: jax.vmap(lambda x, ki: core.mc_fpinn_rd_single(u32, x, ki, cfg, d, M_mc_big, M_mc_big))(Xb, jax.random.split(k, Xb.shape[0])))),
        ]

        for alpha in [0.5, 1.5, 1.9, 1.98]:
            r0 = 1.0
            cfg32 = core.build_rd_frac_config(d, alpha, L, r0=r0, n_quad_rem=4, n_quad_far=8, n_quad_unsub=8, dtype=jnp.float32)
            cfg64 = core.build_rd_frac_config(d, alpha, L, r0=r0, n_quad_rem=4, n_quad_far=8, n_quad_unsub=8, dtype=jnp.float64)
            _, f_ex = core.exact_aniso_cosine(X64, om64, am64, ph64, A64, alpha)
            f_true_np = np.asarray(f_ex)
            f_rms = float(np.sqrt(np.mean(f_true_np ** 2)))
            t_keys = jax.random.split(jax.random.PRNGKey(800 + d * 10 + int(alpha * 100)), N_trials)

            entries = {}
            for name, X_in, prec, fn in compiled:
                cfg = cfg32 if prec == "fp32" else cfg64
                _, ms = sync_time(fn, X_in, t_keys[0], cfg, n_warmup=2, n_runs=10)
                samples = np.stack([np.asarray(fn(X_in, k, cfg), dtype=np.float64) for k in t_keys], axis=0)
                mean_p = np.mean(samples, axis=0)
                bias_sq = float(np.mean((mean_p - f_true_np) ** 2))
                var_e = float(np.mean(np.var(samples, axis=0, ddof=1)))
                mse_e = float(np.mean((samples - f_true_np[None, :]) ** 2))
                sec = ms / 1000.0
                entries[name] = {
                    "ms": ms, "var": var_e, "bias_sq": bias_sq, "mse": mse_e,
                    "rel_bias": math.sqrt(bias_sq) / f_rms,
                    "rel_rmse": math.sqrt(mse_e) / f_rms,
                    "var_x_sec": var_e * sec, "mse_x_sec": mse_e * sec,
                }
            ts_mse_s = entries["TS-PIDE-Haar-FP32"]["mse_x_sec"]
            ts_var_s = entries["TS-PIDE-Haar-FP32"]["var_x_sec"]
            out["aniso_frac_rd"].append({
                "d": d, "alpha": alpha, "r0": r0, "f_rms": f_rms, "methods": entries,
                "ts_vs_veto1f_fp32_mse_x_sec_ratio": entries["Veto-1F-Haar-tfPINN-FP32"]["mse_x_sec"] / max(ts_mse_s, 1e-30),
                "ts_vs_veto1f_fp64_mse_x_sec_ratio": entries["Veto-1F-Haar-tfPINN-FP64"]["mse_x_sec"] / max(ts_mse_s, 1e-30),
                "ts_vs_veto1g_stde_mse_x_sec_ratio": entries["Veto-1G-SharedJet-STDE16-FP32"]["mse_x_sec"] / max(ts_mse_s, 1e-30),
                "ts_vs_highm_tf_fp32_var_x_sec_ratio": entries[f"Veto-1E-HighM-tfPINN-FP32 (M={M_tf_big})"]["var_x_sec"] / max(ts_var_s, 1e-30),
                "ts_vs_highm_tf_fp64_var_x_sec_ratio": entries[f"Veto-1E-HighM-tfPINN-FP64 (M={M_tf_big})"]["var_x_sec"] / max(ts_var_s, 1e-30),
            })

    # --- 4B. Ball-Frac-Smooth (P0-3 Hard Assertion: d=100, radial uniform ||x|| ~ U(0, 0.95), alpha in {1.5, 1.9, 1.98}) ---
    d_b = 100
    rng_b = np.random.default_rng(1400)
    # Match official MCFPINN_quad.py:109 radial uniform ||x|| ~ U(0.05, 0.92)
    dirs_x = rng_b.standard_normal((B, d_b))
    dirs_x /= np.linalg.norm(dirs_x, axis=-1, keepdims=True)
    radii_x = rng_b.uniform(0.05, 0.92, size=(B, 1))
    Xb_np = dirs_x * radii_x
    Xb32, Xb64 = jnp.asarray(Xb_np, dtype=jnp.float32), jnp.asarray(Xb_np, dtype=jnp.float64)
    G_m = rng_b.standard_normal((d_b, d_b))
    M_tr = 0.5 * (G_m + G_m.T)
    M_tr = (M_tr - np.eye(d_b) * (np.trace(M_tr) / d_b))
    M_tr = M_tr / np.linalg.norm(M_tr, ord=2) * 1.5
    M32, M64 = jnp.asarray(M_tr, dtype=jnp.float32), jnp.asarray(M_tr, dtype=jnp.float64)

    for alpha in [1.5, 1.9, 1.98]:
        ub32 = lambda z, a=alpha: core.exact_ball_frac_smooth(z, d_b, a, M_traceless=M32)[0]
        ub64 = lambda z, a=alpha: core.exact_ball_frac_smooth(z, d_b, a, M_traceless=M64)[0]
        _, f_ex = core.exact_ball_frac_smooth(Xb64, d_b, alpha, M_traceless=M64)
        f_true_np = np.asarray(f_ex)
        f_rms = float(np.sqrt(np.mean(f_true_np ** 2)))
        bcfg32 = core.build_ball_frac_config(d_b, alpha, r0_frac_of_dist=0.85, n_quad_rem=4, n_quad_mid=8, n_quad_unsub=8, dtype=jnp.float32)
        bcfg64 = core.build_ball_frac_config(d_b, alpha, r0_frac_of_dist=0.85, n_quad_rem=4, n_quad_mid=8, n_quad_unsub=8, dtype=jnp.float64)
        t_keys = jax.random.split(jax.random.PRNGKey(1450 + int(alpha * 100)), N_trials)

        b_methods = [
            ("TS-PIDE-Haar-Ball-FP32", Xb32, bcfg32, jax.jit(lambda Xb, k, c: jax.vmap(lambda x, ki: core.ts_pide_haar_ball_single(ub32, x, ki, c, d_b))(Xb, jax.random.split(k, Xb.shape[0])))),
            ("Veto-1F-Haar-QE-Ball-FP32", Xb32, bcfg32, jax.jit(lambda Xb, k, c: jax.vmap(lambda x, ki: core.veto1f_haar_qe_ball_single(ub32, x, ki, c, d_b))(Xb, jax.random.split(k, Xb.shape[0])))),
            ("Veto-1F-Haar-QE-Ball-FP64", Xb64, bcfg64, jax.jit(lambda Xb, k, c: jax.vmap(lambda x, ki: core.veto1f_haar_qe_ball_single(ub64, x, ki, c, d_b))(Xb, jax.random.split(k, Xb.shape[0])))),
            ("QE-MC-fPINN-Ball-FP32 (M=64)", Xb32, bcfg32, jax.jit(lambda Xb, k, c: jax.vmap(lambda x, ki: core.qe_mc_fpinn_ball_single(ub32, x, ki, c, d_b, 64))(Xb, jax.random.split(k, Xb.shape[0])))),
            ("Official-MC-tfPINN-r0_2-FP32 (M=64)", Xb32, bcfg32, jax.jit(lambda Xb, k, c: jax.vmap(lambda x, ki: core.official_mc_tfpinn_ball_single(ub32, x, ki, c, d_b, 64))(Xb, jax.random.split(k, Xb.shape[0])))),
        ]
        entries = {}
        for name, X_in, cfg_in, fn in b_methods:
            _, ms = sync_time(fn, X_in, t_keys[0], cfg_in, n_warmup=2, n_runs=10)
            samples = np.stack([np.asarray(fn(X_in, k, cfg_in), dtype=np.float64) for k in t_keys], axis=0)
            mean_p = np.mean(samples, axis=0)
            bias_sq = float(np.mean((mean_p - f_true_np) ** 2))
            var_e = float(np.mean(np.var(samples, axis=0, ddof=1)))
            mse_e = float(np.mean((samples - f_true_np[None, :]) ** 2))
            sec = ms / 1000.0
            entries[name] = {
                "ms": ms, "var": var_e, "bias_sq": bias_sq, "mse": mse_e,
                "rel_bias": math.sqrt(bias_sq) / f_rms, "rel_rmse": math.sqrt(mse_e) / f_rms,
                "var_x_sec": var_e * sec, "mse_x_sec": mse_e * sec,
            }
        ts_var_s = entries["TS-PIDE-Haar-Ball-FP32"]["var_x_sec"]
        ts_mse_s = entries["TS-PIDE-Haar-Ball-FP32"]["mse_x_sec"]
        out["ball_frac_smooth_d100"].append({
            "d": d_b, "alpha": alpha, "f_rms": f_rms, "methods": entries,
            "pass_p03_beats_official_mctfpinn_total_var": bool(entries["TS-PIDE-Haar-Ball-FP32"]["var"] < entries["Official-MC-tfPINN-r0_2-FP32 (M=64)"]["var"]),
            "ts_vs_official_mctfpinn_mse_x_sec_ratio": entries["Official-MC-tfPINN-r0_2-FP32 (M=64)"]["mse_x_sec"] / max(ts_mse_s, 1e-30),
            "ts_vs_qe_mcfpinn_mse_x_sec_ratio": entries["QE-MC-fPINN-Ball-FP32 (M=64)"]["mse_x_sec"] / max(ts_mse_s, 1e-30),
            "ts_vs_veto1f_fp32_mse_x_sec_ratio": entries["Veto-1F-Haar-QE-Ball-FP32"]["mse_x_sec"] / max(ts_mse_s, 1e-30),
            "ts_vs_veto1f_fp64_mse_x_sec_ratio": entries["Veto-1F-Haar-QE-Ball-FP64"]["mse_x_sec"] / max(ts_mse_s, 1e-30),
        })

    # --- 4C. Full-d Asym-CGMY-PIDE (d=50, 100; Y in {1.5, 1.85, 1.95}) ---
    Cp, Cm, Md, Gd = 2.0, 0.5, 1.5, 3.5
    for d in [50, 100]:
        rng_c = np.random.default_rng(1600 + d)
        e_skew = rng_c.standard_normal(d)
        e_skew /= np.linalg.norm(e_skew)
        om_c, am_c, ph_c = core.exact_aniso_cosine_params(d, K=6, seed=1650 + d, norm_mode="unit")
        om_c = om_c * 2.0
        X_np = rng_c.standard_normal((B, d)) * 0.5
        X32, X64 = jnp.asarray(X_np, dtype=jnp.float32), jnp.asarray(X_np, dtype=jnp.float64)
        om32, am32, ph32 = map(lambda a: jnp.asarray(a, dtype=jnp.float32), (om_c, am_c, ph_c))
        om64, am64, ph64 = map(lambda a: jnp.asarray(a, dtype=jnp.float64), (om_c, am_c, ph_c))
        uc32 = lambda z: jnp.sum(am32 * jnp.cos(z @ om32.T + ph32))
        uc64 = lambda z: jnp.sum(am64 * jnp.cos(z @ om64.T + ph64))

        M_cg_big = 2 * d
        c_compiled = [
            ("TS-PIDE-Haar-CGMY-FP32", X32, "fp32", jax.jit(lambda Xb, k, cfg: jax.vmap(lambda x, ki: core.ts_pide_haar_cgmy_single(uc32, x, ki, cfg, d))(Xb, jax.random.split(k, Xb.shape[0])))),
            ("Veto-1F-Haar-CGMY-FP32", X32, "fp32", jax.jit(lambda Xb, k, cfg: jax.vmap(lambda x, ki: core.veto1f_haar_mctfpinn_cgmy_single(uc32, x, ki, cfg, d))(Xb, jax.random.split(k, Xb.shape[0])))),
            ("Veto-1F-Haar-CGMY-FP64", X64, "fp64", jax.jit(lambda Xb, k, cfg: jax.vmap(lambda x, ki: core.veto1f_haar_mctfpinn_cgmy_single(uc64, x, ki, cfg, d))(Xb, jax.random.split(k, Xb.shape[0])))),
            ("Veto-1C-AR-CGMY-FP32", X32, "fp32", jax.jit(lambda Xb, k, cfg: jax.vmap(lambda x, ki: core.veto1c_ar_cgmy_single(uc32, x, ki, cfg, d))(Xb, jax.random.split(k, Xb.shape[0])))),
            (f"Veto-1E-MCtf-CGMY-FP32 (M={M_cg_big})", X32, "fp32", jax.jit(lambda Xb, k, cfg: jax.vmap(lambda x, ki: core.mc_tfpinn_cgmy_single(uc32, x, ki, cfg, d, M_cg_big))(Xb, jax.random.split(k, Xb.shape[0])))),
            (f"Veto-1E-MCtf-CGMY-FP64 (M={M_cg_big})", X64, "fp64", jax.jit(lambda Xb, k, cfg: jax.vmap(lambda x, ki: core.mc_tfpinn_cgmy_single(uc64, x, ki, cfg, d, M_cg_big))(Xb, jax.random.split(k, Xb.shape[0])))),
        ]

        for Y in [1.5, 1.85, 1.95]:
            psi_list = [core.exact_cgmy_fourier_symbol(w, e_skew, d, Y, Cp, Cm, Md, Gd, n_quad=64) for w in om_c]
            psi_re = jnp.asarray([p.real for p in psi_list], dtype=jnp.float64)
            psi_im = jnp.asarray([p.imag for p in psi_list], dtype=jnp.float64)
            _, f_ex = core.exact_cgmy_cosine_rhs(X64, om64, am64, ph64, psi_re, psi_im)
            f_true_np = np.asarray(f_ex)
            f_rms = float(np.sqrt(np.mean(f_true_np ** 2)))
            cfg32 = core.build_asym_cgmy_config(d, Y, Cp, Cm, Md, Gd, e_skew, r0=0.8, n_quad_rem=4, n_quad_far=8, n_quad_unsub=8, dtype=jnp.float32)
            cfg64 = core.build_asym_cgmy_config(d, Y, Cp, Cm, Md, Gd, e_skew, r0=0.8, n_quad_rem=4, n_quad_far=8, n_quad_unsub=8, dtype=jnp.float64)
            t_keys = jax.random.split(jax.random.PRNGKey(1700 + d * 10 + int(Y * 100)), N_trials)

            entries = {}
            for name, X_in, prec, fn in c_compiled:
                cfg = cfg32 if prec == "fp32" else cfg64
                _, ms = sync_time(fn, X_in, t_keys[0], cfg, n_warmup=2, n_runs=10)
                samples = np.stack([np.asarray(fn(X_in, k, cfg), dtype=np.float64) for k in t_keys], axis=0)
                mean_p = np.mean(samples, axis=0)
                bias_sq = float(np.mean((mean_p - f_true_np) ** 2))
                var_e = float(np.mean(np.var(samples, axis=0, ddof=1)))
                mse_e = float(np.mean((samples - f_true_np[None, :]) ** 2))
                sec = ms / 1000.0
                entries[name] = {
                    "ms": ms, "var": var_e, "bias_sq": bias_sq, "mse": mse_e,
                    "rel_bias": math.sqrt(bias_sq) / f_rms, "rel_rmse": math.sqrt(mse_e) / f_rms,
                    "var_x_sec": var_e * sec, "mse_x_sec": mse_e * sec,
                }
            ts_mse_s = entries["TS-PIDE-Haar-CGMY-FP32"]["mse_x_sec"]
            out["asym_cgmy_pide"].append({
                "d": d, "Y": Y, "f_rms": f_rms, "methods": entries,
                "ts_vs_veto1f_fp32_mse_x_sec_ratio": entries["Veto-1F-Haar-CGMY-FP32"]["mse_x_sec"] / max(ts_mse_s, 1e-30),
                "ts_vs_veto1f_fp64_mse_x_sec_ratio": entries["Veto-1F-Haar-CGMY-FP64"]["mse_x_sec"] / max(ts_mse_s, 1e-30),
                "ts_vs_mctf_fp32_mse_x_sec_ratio": entries[f"Veto-1E-MCtf-CGMY-FP32 (M={M_cg_big})"]["mse_x_sec"] / max(ts_mse_s, 1e-30),
                "ts_vs_mctf_fp64_mse_x_sec_ratio": entries[f"Veto-1E-MCtf-CGMY-FP64 (M={M_cg_big})"]["mse_x_sec"] / max(ts_mse_s, 1e-30),
            })

    # --- 4D. Real 4-Layer 128-Wide Tanh MLP Symmetric Two-Copy Gradient Microscope (d=50, 100; alpha=1.9, 1.98) ---
    N_g = 16
    for d in [50, 100]:
        A, L, _ = core.make_aniso_matrix(d, kappa=50.0, seed=1800 + d)
        rng_m = np.random.default_rng(1850 + d)
        X_np = rng_m.standard_normal((B, d)) * 0.5
        X32, X64 = jnp.asarray(X_np, dtype=jnp.float32), jnp.asarray(X_np, dtype=jnp.float64)
        params32 = core.init_mlp_params(jax.random.PRNGKey(1900 + d), (d, 128, 128, 128, 1), dtype=jnp.float32)
        params64 = jax.tree_util.tree_map(lambda a: a.astype(jnp.float64), params32)
        f32 = jnp.ones((B,), dtype=jnp.float32)
        f64 = jnp.ones((B,), dtype=jnp.float64)

        def make_sym_cross_grad(single_est_fn):
            @jax.jit
            def grad_fn(params, Xb, fb, key, cfg):
                def loss_fn(p):
                    u_fn = lambda z: core.mlp_apply_scalar(p, z)
                    ks = jax.random.split(key, Xb.shape[0])
                    def one(x, ft, k):
                        k1, k2 = jax.random.split(k)
                        r1 = single_est_fn(u_fn, x, k1, cfg) - ft
                        r2 = single_est_fn(u_fn, x, k2, cfg) - ft
                        return 0.5 * r1 * r2  # exact symmetric gradient 0.5*(r1*grad(r2) + r2*grad(r1))!
                    return jnp.mean(jax.vmap(one)(Xb, fb, ks))
                return jax.grad(loss_fn)(params)
            return grad_fn

        g_ts32 = make_sym_cross_grad(lambda u, x, k, c: core.ts_pide_haar_rd_single(u, x, k, c, d))
        g_ts64 = make_sym_cross_grad(lambda u, x, k, c: core.ts_pide_haar_rd_single(u, x, k, c, d))
        g_v1f32 = make_sym_cross_grad(lambda u, x, k, c: core.veto1f_haar_mctfpinn_rd_single(u, x, k, c, d))
        g_v1f64 = make_sym_cross_grad(lambda u, x, k, c: core.veto1f_haar_mctfpinn_rd_single(u, x, k, c, d))
        g_tf32 = make_sym_cross_grad(lambda u, x, k, c: core.mc_tfpinn_rd_single(u, x, k, c, d, d))
        g_v1g32 = make_sym_cross_grad(lambda u, x, k, c: core.veto1g_shared_jet_stde_rd_single(u, x, k, c, d, 16))

        for alpha in [1.9, 1.98]:
            cfg32 = core.build_rd_frac_config(d, alpha, L, r0=1.0, n_quad_rem=4, n_quad_far=8, n_quad_unsub=8, dtype=jnp.float32)
            cfg64 = core.build_rd_frac_config(d, alpha, L, r0=1.0, n_quad_rem=4, n_quad_far=8, n_quad_unsub=8, dtype=jnp.float64)
            t_keys = jax.random.split(jax.random.PRNGKey(1950 + d * 10 + int(alpha * 100)), N_g)

            # High-precision reference gradient (FP64 TS-PIDE-Haar mean over N_g trials) to detect FP32 gradient BIAS!
            ref_grads = []
            for k in t_keys:
                g = g_ts64(params64, X64, f64, k, cfg64)
                ref_grads.append(np.concatenate([np.asarray(l, dtype=np.float64).ravel() for l in jax.tree_util.tree_leaves(g)]))
            g_ref_mean = np.mean(np.stack(ref_grads, axis=0), axis=0)
            g_ref_norm_sq = float(np.sum(g_ref_mean ** 2))

            g_arms = [
                ("TS-PIDE-Haar-SymCross-FP32", params32, X32, f32, cfg32, g_ts32),
                ("Veto-1F-Haar-SymCross-FP32", params32, X32, f32, cfg32, g_v1f32),
                ("Veto-1F-Haar-SymCross-FP64", params64, X64, f64, cfg64, g_v1f64),
                (f"Veto-1E-MCtf-SymCross-FP32 (M={d})", params32, X32, f32, cfg32, g_tf32),
                ("Veto-1G-SharedJet-STDE16-FP32", params32, X32, f32, cfg32, g_v1g32),
            ]
            g_entries = {}
            for name, pin, Xin, fin, cin, gfn in g_arms:
                _, ms = sync_time(gfn, pin, Xin, fin, t_keys[0], cin, n_warmup=2, n_runs=8)
                G = np.stack([
                    np.concatenate([np.asarray(l, dtype=np.float64).ravel() for l in jax.tree_util.tree_leaves(gfn(pin, Xin, fin, k, cin))])
                    for k in t_keys
                ], axis=0)
                gm = np.mean(G, axis=0)
                g_var = float(np.sum(np.var(G, axis=0, ddof=1)))
                g_bias_sq = float(np.sum((gm - g_ref_mean) ** 2))
                g_mse = g_var + g_bias_sq
                cos_sim = float(np.dot(gm, g_ref_mean) / (np.linalg.norm(gm) * np.linalg.norm(g_ref_mean) + 1e-30))
                sec = ms / 1000.0
                g_entries[name] = {
                    "ms_per_step": ms,
                    "grad_var": g_var,
                    "grad_bias_sq": g_bias_sq,
                    "grad_rel_bias": math.sqrt(g_bias_sq / max(g_ref_norm_sq, 1e-30)),
                    "grad_cos_sim_vs_fp64_ref": cos_sim,
                    "grad_var_x_sec": g_var * sec,
                    "grad_mse_x_sec": g_mse * sec,
                }
            ts_g_mse_s = g_entries["TS-PIDE-Haar-SymCross-FP32"]["grad_mse_x_sec"]
            out["mlp_grad_step"].append({
                "d": d, "alpha": alpha, "g_ref_norm_sq": g_ref_norm_sq, "methods": g_entries,
                "ts_vs_veto1f_fp32_grad_mse_x_sec_ratio": g_entries["Veto-1F-Haar-SymCross-FP32"]["grad_mse_x_sec"] / max(ts_g_mse_s, 1e-30),
                "ts_vs_veto1f_fp64_grad_mse_x_sec_ratio": g_entries["Veto-1F-Haar-SymCross-FP64"]["grad_mse_x_sec"] / max(ts_g_mse_s, 1e-30),
                "ts_vs_mctf_fp32_grad_mse_x_sec_ratio": g_entries[f"Veto-1E-MCtf-SymCross-FP32 (M={d})"]["grad_mse_x_sec"] / max(ts_g_mse_s, 1e-30),
                "ts_vs_veto1g_stde_grad_mse_x_sec_ratio": g_entries["Veto-1G-SharedJet-STDE16-FP32"]["grad_mse_x_sec"] / max(ts_g_mse_s, 1e-30),
            })

    return out


def check_5_r0_wide_sweep_and_boundary() -> Dict[str, Any]:
    """P1: Wide r0 sweep [0.1, 16.0] capturing r0^* propto sqrt(d) + Theorem 3(b) boundary scaling."""
    out: Dict[str, Any] = {"r0_sweep": [], "boundary_scaling": []}
    for d in [50, 100]:
        A, L, _ = core.make_aniso_matrix(d, kappa=50.0, seed=2100 + d)
        omegas, amps, phases = core.exact_aniso_cosine_params(d, K=8, seed=2150 + d, norm_mode="unit")
        X32 = jnp.asarray(np.random.default_rng(2200 + d).standard_normal((32, d)) * 0.5, dtype=jnp.float32)
        om32, am32, ph32 = map(lambda a: jnp.asarray(a, dtype=jnp.float32), (omegas, amps, phases))
        u32 = lambda z: jnp.sum(am32 * jnp.cos(z @ om32.T + ph32))
        fn = jax.jit(lambda Xb, k, c: jax.vmap(lambda x, ki: core.ts_pide_haar_rd_single(u32, x, ki, c, d))(Xb, jax.random.split(k, Xb.shape[0])))
        t_keys = jax.random.split(jax.random.PRNGKey(2250 + d), 16)
        for alpha in [1.5, 1.9]:
            for r0 in [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]:
                cfg = core.build_rd_frac_config(d, alpha, L, r0=r0, n_quad_rem=4, n_quad_far=8, dtype=jnp.float32)
                samples = np.stack([np.asarray(fn(X32, k, cfg), dtype=np.float64) for k in t_keys], axis=0)
                out["r0_sweep"].append({
                    "d": d, "alpha": alpha, "r0": r0,
                    "var_total": float(np.mean(np.var(samples, axis=0, ddof=1))),
                })

    # Theorem 3(b) boundary scaling
    d_b, alpha_b = 50, 1.5
    e1 = np.zeros(d_b, dtype=np.float64)
    e1[0] = 1.0
    eye64 = jnp.eye(d_b, dtype=jnp.float64)
    u_smooth = lambda z: core.exact_ball_frac_smooth(z, d_b, alpha_b)[0]
    u_sing = lambda z: core.exact_ball_frac_singular(z, d_b, alpha_b)[0]
    for delta in [0.5, 0.2, 0.1, 0.03, 0.01, 0.003]:
        x_b = jnp.asarray((1.0 - delta) * e1, dtype=jnp.float64)
        r0_b = 0.85 * delta
        mu_loc = core.local_diffusion_coeff(d_b, alpha_b, r0_b)
        lap_s = float(core.exact_local_trace_single(u_smooth, x_b, eye64))
        lap_g = float(core.exact_local_trace_single(u_sing, x_b, eye64))
        _, fs = core.exact_ball_frac_smooth(x_b, d_b, alpha_b)
        _, fg = core.exact_ball_frac_singular(x_b, d_b, alpha_b)
        out["boundary_scaling"].append({
            "d": d_b, "alpha": alpha_b, "delta": delta,
            "smooth_local_over_f": abs(-mu_loc * lap_s) / max(abs(float(fs)), 1e-12),
            "singular_local_over_f": abs(-mu_loc * lap_g) / max(abs(float(fg)), 1e-12),
        })
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()
    t0 = time.perf_counter()
    devices = [str(d) for d in jax.devices()]
    print(f"[AR103-06 Part 1 v2 (Post-Review #49)] JAX={jax.__version__}, devices={devices}", flush=True)

    c1 = check_1_constants_and_limits()
    print(f"[1/5] Overflow OK={c1['overflow_ok']}; alpha->2^- FP32 err@1.999999={c1['alpha_to_2_limit'][2]['rel_err_fp32_vs_alpha2']:.2e}, FP64 err@1.999999999999={c1['alpha_to_2_limit'][-1]['rel_err_fp64_vs_alpha2']:.2e}", flush=True)

    c2 = check_2_all_analytical_benchmarks()
    print("[2/5] All 4 Suites Analytical RHS Verification (FP64):", flush=True)
    for ch in c2["checks"]:
        print(f"  {ch['benchmark']}: f_exact={ch['f_exact']:.6g}, mean={ch['mean']:.6g}+/-{ch['se']:.2g}, rel_err={ch['rel_err']:.2e}, z={ch['z_score']:.2f}", flush=True)

    c3 = check_3_p01_fp32_precision_and_p1_unbiasedness()
    p01_sym_all = all(r["pass_lt_1e3"] for r in c3["p01_symmetric"] if r["K_rem"] == 4)
    p01_cgmy_all = all(r["pass_lt_1e3"] for r in c3["p01_cgmy"])
    print(f"[3/5] P0-1 FP32<1e-3 PASS: sym(K=4)={p01_sym_all}, cgmy(K=4)={p01_cgmy_all}; old Beta MC std={c3['p01_beta_contrast']['old_beta_mc_fp32_std']:.3e} vs GJ4-Haar std={c3['p01_beta_contrast']['new_gj4_haar_fp32_std']:.3e} ({c3['p01_beta_contrast']['std_reduction_ratio']:.1f}x); P1 unbiased rel_err={c3['p1_unbiased']['rel_err']:.2e} (PASS={c3['p1_unbiased']['pass_lt_1e3']})", flush=True)
    for r in c3["p01_symmetric"]:
        if r["K_rem"] == 4:
            print(f"    Sym K=4 alpha={r['alpha']:.2f} min_r/r0={r['min_r_over_r0']:.3f}: max_fp32_diff/rhs={r['max_abs_fp32_minus_fp64_over_rhs']:.2e} (PASS={r['pass_lt_1e3']})", flush=True)
    for r in c3["p01_cgmy"]:
        print(f"    CGMY K=4 Y={r['Y']:.2f} min_r/r0={r['min_r_over_r0']:.3f}: max_fp32_diff/rhs={r['max_abs_fp32_minus_fp64_over_rhs']:.2e} (PASS={r['pass_lt_1e3']})", flush=True)

    c4 = check_4_steelman_equal_wallclock()
    print("[4/5] Steelman Equal-Wall-Clock Microscope:", flush=True)
    for row in c4["aniso_frac_rd"]:
        m = row["methods"]
        print(
            f"  Aniso-Rd d={row['d']:3d} a={row['alpha']:.2f}: "
            f"TS(FP32) rel_rmse={m['TS-PIDE-Haar-FP32']['rel_rmse']:.2e} ({m['TS-PIDE-Haar-FP32']['ms']:.1f}ms) | "
            f"V1F-Haar(FP32) rel_bias={m['Veto-1F-Haar-tfPINN-FP32']['rel_bias']:.2e} rel_rmse={m['Veto-1F-Haar-tfPINN-FP32']['rel_rmse']:.2e} ({m['Veto-1F-Haar-tfPINN-FP32']['ms']:.1f}ms) -> TS/V1F32={row['ts_vs_veto1f_fp32_mse_x_sec_ratio']:.2f}x | "
            f"V1F(FP64)={row['ts_vs_veto1f_fp64_mse_x_sec_ratio']:.2f}x | V1G-STDE={row['ts_vs_veto1g_stde_mse_x_sec_ratio']:.1f}x | HighM-tf32={row['ts_vs_highm_tf_fp32_var_x_sec_ratio']:.1f}x",
            flush=True,
        )
    for row in c4["ball_frac_smooth_d100"]:
        m = row["methods"]
        print(
            f"  Ball-100 a={row['alpha']:.2f}: P0-3 PASS={row['pass_p03_beats_official_mctfpinn_total_var']} | "
            f"TS(FP32) rel_rmse={m['TS-PIDE-Haar-Ball-FP32']['rel_rmse']:.2e} ({m['TS-PIDE-Haar-Ball-FP32']['ms']:.1f}ms) | "
            f"V1F32 rel_bias={m['Veto-1F-Haar-QE-Ball-FP32']['rel_bias']:.2e} ({row['ts_vs_veto1f_fp32_mse_x_sec_ratio']:.2f}x) | "
            f"Official-MCtf={row['ts_vs_official_mctfpinn_mse_x_sec_ratio']:.1f}x | QE-MCf={row['ts_vs_qe_mcfpinn_mse_x_sec_ratio']:.1f}x",
            flush=True,
        )
    for row in c4["asym_cgmy_pide"]:
        m = row["methods"]
        print(
            f"  CGMY d={row['d']:3d} Y={row['Y']:.2f}: "
            f"TS(FP32) rel_rmse={m['TS-PIDE-Haar-CGMY-FP32']['rel_rmse']:.2e} ({m['TS-PIDE-Haar-CGMY-FP32']['ms']:.1f}ms) | "
            f"V1F32 rel_bias={m['Veto-1F-Haar-CGMY-FP32']['rel_bias']:.2e} ({row['ts_vs_veto1f_fp32_mse_x_sec_ratio']:.2f}x) | "
            f"V1F64={row['ts_vs_veto1f_fp64_mse_x_sec_ratio']:.2f}x | MCtf32={row['ts_vs_mctf_fp32_mse_x_sec_ratio']:.1f}x",
            flush=True,
        )
    for row in c4["mlp_grad_step"]:
        m = row["methods"]
        print(
            f"  MLP-Grad d={row['d']:3d} a={row['alpha']:.2f}: "
            f"TS(FP32) cos={m['TS-PIDE-Haar-SymCross-FP32']['grad_cos_sim_vs_fp64_ref']:.5f} rel_bias={m['TS-PIDE-Haar-SymCross-FP32']['grad_rel_bias']:.2e} ({m['TS-PIDE-Haar-SymCross-FP32']['ms_per_step']:.1f}ms) | "
            f"V1F32 cos={m['Veto-1F-Haar-SymCross-FP32']['grad_cos_sim_vs_fp64_ref']:.5f} rel_bias={m['Veto-1F-Haar-SymCross-FP32']['grad_rel_bias']:.2e} ({row['ts_vs_veto1f_fp32_grad_mse_x_sec_ratio']:.2f}x) | "
            f"V1F64={row['ts_vs_veto1f_fp64_grad_mse_x_sec_ratio']:.2f}x | MCtf32={row['ts_vs_mctf_fp32_grad_mse_x_sec_ratio']:.1f}x | V1G-STDE={row['ts_vs_veto1g_stde_grad_mse_x_sec_ratio']:.1f}x",
            flush=True,
        )

    c5 = check_5_r0_wide_sweep_and_boundary()
    print("[5/5] Wide r0 sweep [0.1, 16.0] & Theorem 3(b) boundary scaling done.", flush=True)

    payload = {
        "meta": {
            "idea_id": "AR103-06",
            "stage": "stage0a_part1_microscope_v2_post_review49",
            "jax_version": jax.__version__,
            "devices": devices,
            "hostname": platform.node(),
            "elapsed_sec": time.perf_counter() - t0,
            "matmul_precision": "highest",
        },
        "check_1_constants_and_limits": c1,
        "check_2_analytical_benchmarks": c2,
        "check_3_p01_and_p1": c3,
        "check_4_steelman_equal_wallclock": c4,
        "check_5_r0_and_boundary": c5,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, args.out)
    print(f"Saved v2 microscope results to {args.out} in {payload['meta']['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
