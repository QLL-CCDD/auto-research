"""Stage-0a Part 1: Complete 5-Minute Mathematical & Mechanism Microscope (AR103-05).

Incorporates ALL External Review #42 P0/P1 surgical patches and verified diagnostic fixes:
  - P0-1: LAPACK dtrsen Real-Schur ordering + multi-shift / safeguarded warm-start
  - P0-2: Full-bias analytical head warm-start (norm+loss guarded) + Grassmann angle
  - P0-3: Exact closed-form 2-layer RealNVP diffeomorphism (O(d) inverse) on all suites
  - P0-4: jax.experimental.jet(order=2) trace + conjugate-pair-closed Hungarian match
  - P1-5: Steelman baselines (No-OrdSchur, RFF-GenEDMD, Veto-1E-Forward, H=4 harmonics)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import jax
jax.config.update("jax_default_matmul_precision", "highest")

import jax.numpy as jnp
import numpy as np
from scipy.optimize import linear_sum_assignment

from pde_benchmarks import (
    make_nr_doublewell_bath,
    make_ou10d,
    make_pe_advdiff,
    make_warped_nrou,
    solve_2d_nr_doublewell_reference,
    solve_2d_pe_advdiff_reference,
)
from schur_res_core import (
    apply_mlp_single,
    init_mlp,
    ordered_real_schur_desc,
    run_no_ordschur,
    run_rff_generator_edmd,
    run_schur_res,
    run_vegis_spin,
    run_veto1a_penalty_schur,
    run_veto1b_end2end_nostopgrad,
    run_veto1e_forward_pinn,
)


def atomic_write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def run_preflight_unit_checks() -> dict:
    print("=== [0/4] Upgraded Unit & Throughput Checks (P0-1..P0-4) ===", flush=True)
    devices = [str(d) for d in jax.devices()]
    matmul_prec = str(jax.config.jax_default_matmul_precision)
    print(f"JAX devices: {devices} | matmul_precision: {matmul_prec}", flush=True)
    assert any("cuda" in d.lower() or "gpu" in d.lower() for d in devices)

    rng = np.random.default_rng(123)
    max_schur_err = 0.0
    max_order_viol = 0.0
    for _ in range(50):
        A = rng.standard_normal((12, 12)) * 2.0
        S, U, eigs = ordered_real_schur_desc(A)
        err = float(np.linalg.norm(U.T @ A @ U - S, ord="fro") / max(np.linalg.norm(A, ord="fro"), 1e-12))
        orth_err = float(np.linalg.norm(U.T @ U - np.eye(12), ord="fro"))
        viol = float(np.max(np.diff(np.real(eigs))))
        max_schur_err = max(max_schur_err, err, orth_err)
        max_order_viol = max(max_order_viol, viol)
    print(f"LAPACK dtrsen 50x check: max_err={max_schur_err:.2e}, max_order_viol={max_order_viol:.2e}", flush=True)
    assert max_schur_err < 1e-11 and max_order_viol < 1e-11

    bench_w = make_warped_nrou(dim=10, target_kappa=1e3, warp_scale=0.45, seed=42)
    phi_single = bench_w.meta["phi_single"]
    phi_inv_batch = bench_w.meta["phi_inv_batch"]
    B_jnp = jnp.array(bench_w.meta["B_np"], dtype=jnp.float32)
    Sig_jnp = jnp.array(bench_w.meta["Sigma_y_np"], dtype=jnp.float32)

    xs = jax.random.normal(jax.random.PRNGKey(99), (64, 10), dtype=jnp.float32) * 0.8
    ys = jax.vmap(phi_single)(xs)
    xs_rec = phi_inv_batch(ys)
    inv_err = float(jnp.linalg.norm(xs_rec - xs) / jnp.linalg.norm(xs))
    print(f"RealNVP closed-form inverse rel_err={inv_err:.2e}", flush=True)
    assert inv_err < 1e-6

    M_test = jnp.array(rng.standard_normal((10, 10)) * 0.3, dtype=jnp.float32)
    M_test = 0.5 * (M_test + M_test.T)
    w_test = jnp.array(rng.standard_normal((10,)) * 0.4, dtype=jnp.float32)

    def f_y(y):
        return jnp.array([y @ M_test @ y, jnp.sin(jnp.dot(w_test, y))])

    def u_x(x):
        return f_y(phi_single(x))

    _, lu_x = bench_w.apply_L_batch(u_x, xs)

    def exact_Lf_y(y):
        lf0 = 2.0 * jnp.dot(B_jnp @ y, M_test @ y) + jnp.trace(Sig_jnp @ M_test)
        wy = jnp.dot(w_test, y)
        lf1 = jnp.cos(wy) * jnp.dot(B_jnp @ y, w_test) - 0.5 * jnp.sin(wy) * (w_test @ Sig_jnp @ w_test)
        return jnp.array([lf0, lf1])

    lf_y = jax.vmap(exact_Lf_y)(ys)
    pullback_rel_err = float(jnp.linalg.norm(lu_x - lf_y) / jnp.maximum(jnp.linalg.norm(lf_y), 1e-8))
    print(f"RealNVP + jet(order=2) pullback identity rel_err={pullback_rel_err:.2e}", flush=True)
    assert pullback_rel_err < 1e-4

    eigs_rev = solve_2d_nr_doublewell_reference(eta=0.0, beta=1.5, nx=80, ny=64, n_eigs=6)
    eigs_nr_c = solve_2d_nr_doublewell_reference(eta=2.5, beta=1.5, nx=80, ny=64, n_eigs=6)
    eigs_nr_f = solve_2d_nr_doublewell_reference(eta=2.5, beta=1.5, nx=104, ny=84, n_eigs=6)
    grid_diff = float(np.max(np.abs(eigs_nr_c[:4] - eigs_nr_f[:4]) / np.abs(eigs_nr_f[:4])))
    print(
        f"2D NR-DW ref: rev lam1={eigs_rev[0]:.4f} -> NR(eta=2.5) lam1={eigs_nr_f[0]:.4f}, grid_diff={grid_diff:.2e}",
        flush=True,
    )

    eigs_pe30 = solve_2d_pe_advdiff_reference(pe=30.0, shear=0.5, n_modes=12, n_eigs=8)
    print(f"2D Pe=30 ref top-6: {[f'{v.real:+.4f}{v.imag:+.4f}j' for v in eigs_pe30[:6]]}", flush=True)

    bench_50 = make_warped_nrou(dim=50, target_kappa=1e3, warp_scale=0.45, seed=42)
    p50 = init_mlp(jax.random.PRNGKey(0), 50, 16, hidden_dims=(256, 256, 256), periodic=False)
    xb50 = bench_50.sample_nu(jax.random.PRNGKey(1), 256)
    qbar50 = jax.random.normal(jax.random.PRNGKey(2), (256, 16), dtype=jnp.float32)

    @jax.jit
    def step50(p, xb, qb):
        def loss_fn(pc):
            fn = lambda x: apply_mlp_single(pc, x, periodic=False)
            z, lz = bench_50.apply_L_batch(fn, xb)
            r = 2.0 * z - lz - qb
            return jnp.mean(jnp.sum(r * r, axis=-1))
        return jax.value_and_grad(loss_fn)(p)

    l0, _ = step50(p50, xb50, qbar50)
    jax.block_until_ready(l0)
    t0 = time.perf_counter()
    for _ in range(10):
        l0, _ = step50(p50, xb50, qbar50)
    jax.block_until_ready(l0)
    ms_d50_m16 = 1000.0 * (time.perf_counter() - t0) / 10.0
    print(f"d=50, m=16, w=256, batch=256 jet(order=2) grad step: {ms_d50_m16:.2f} ms/step", flush=True)

    return {
        "devices": devices,
        "matmul_precision": matmul_prec,
        "dtrsen_max_err": max_schur_err,
        "dtrsen_max_order_viol": max_order_viol,
        "realnvp_inv_rel_err": inv_err,
        "realnvp_jet_pullback_rel_err": pullback_rel_err,
        "nr_dw_2d_rev_top4": [[float(np.real(v)), float(np.imag(v))] for v in eigs_rev[:4]],
        "nr_dw_2d_eta25_top6": [[float(np.real(v)), float(np.imag(v))] for v in eigs_nr_f[:6]],
        "nr_dw_2d_grid_diff": grid_diff,
        "pe30_2d_top6": [[float(np.real(v)), float(np.imag(v))] for v in eigs_pe30[:6]],
        "d50_m16_w256_b256_jet_ms_per_step": ms_d50_m16,
    }


def run_exp1_tail_dominance(seed: int = 0) -> dict:
    """Microscope 1: Theorem 2(b) Lyapunov tail-dominance phase transition on 10D OU."""
    print("\n=== [1/4] Microscope 1: Theorem 2(b) Tail-Dominance Phase Transition (10D OU) ===", flush=True)
    alphas = [0.7, 1.0, 1.5, 2.5]
    results = {}
    for alpha in alphas:
        bench = make_ou10d(dim=10, alpha_nu=alpha, isotropic=False)
        res = run_schur_res(
            bench=bench, k_target=4, p_guard=4, hidden_dims=(128, 128, 128),
            shifts=[(2.0, 0.0)], n_outer=14, n_inner=300, batch_size=512,
            n_orth=16384, lr=1.5e-3, use_head_warm_start=True, seed=seed,
        )
        ev = res["eval_heldout"]
        print(
            f"  alpha={alpha:.1f} (admissible={alpha < 2.0}): "
            f"mean_rel_err={ev['mean_rel_err']:.4e}, grass_max={ev.get('grassmann_max_angle_rad', float('nan')):.4f} rad, "
            f"eta_inv_k={ev['eta_inv_k']:.4e}, max_real_pred={ev['max_real_pred']:+.4f}, "
            f"spurious_pos={ev['spurious_pos_count']}, orth_err={ev['orth_err']:.2e}",
            flush=True,
        )
        results[f"alpha_{alpha:.1f}"] = res

    # Also verify exact spurious +1.0 eigenfunction L(exp(x_0^2/2)) = +1.0 * exp(x_0^2/2) in L^2(nu_alpha)
    # via direct polynomial/exp Galerkin check for alpha=1.5 vs alpha=2.5 (illustrating Theorem 2b directly)
    spurious_probe = {}
    for alpha in [1.5, 2.5]:
        b = make_ou10d(dim=10, alpha_nu=alpha, isotropic=False)
        xs = b.sample_nu(jax.random.PRNGKey(77), 32768)
        def fn_exp(x):
            # Include x_0..x_3 and clipped exp(0.5 * x_0^2) candidate
            e0 = jnp.exp(0.5 * jnp.minimum(x[0] * x[0], 12.0))
            return jnp.array([x[0], x[1], x[2], x[3], e0])
        z, lz = b.apply_L_batch(fn_exp, xs)
        z64, lz64 = np.asarray(z, dtype=np.float64), np.asarray(lz, dtype=np.float64)
        e_norm_sq = float(np.mean(z64[:, 4] ** 2))
        ray_e = float(np.mean(z64[:, 4] * lz64[:, 4]) / max(e_norm_sq, 1e-12))
        res_e = float(np.sqrt(np.mean((lz64[:, 4] - z64[:, 4]) ** 2)) / max(np.sqrt(e_norm_sq), 1e-12))
        spurious_probe[f"alpha_{alpha:.1f}"] = {
            "L2_norm_sq_exp": e_norm_sq,
            "rayleigh_exp": ray_e,
            "rel_residual_for_lam_plus1": res_e,
        }
        print(f"  Direct exp(x_0^2/2) L^2(nu_{alpha:.1f}) check: ||f||^2={e_norm_sq:.2f}, rayleigh={ray_e:+.4f}, res(+1)={res_e:.4e}", flush=True)
    results["spurious_mode_probe"] = spurious_probe
    return results


def run_exp2_warped_nrou_microscope(seed: int = 0) -> dict:
    """Microscope 2: d=10 RealNVP Warped-NROU non-normality sweep + equal-wall-clock comparison."""
    print("\n=== [2/4] Microscope 2: d=10 RealNVP Warped-NROU Non-Normality & Baselines ===", flush=True)
    out = {"kappa_sweep": {}, "equal_wallclock_kappa1e1": {}, "equal_wallclock_kappa1e3": {}}

    for kap, shifts_use, n_out, n_in in [
        (1e1, [(0.8, 0.0), (0.8, 1.3)], 16, 500),
        (1e2, [(1.5, 0.0)], 20, 600),
        (1e3, [(2.0, 0.0)], 24, 800),
    ]:
        bench = make_warped_nrou(dim=10, target_kappa=kap, warp_scale=0.45, sigma_nu_factor=1.15, seed=42)
        print(
            f"\n--- Warped-NROU d=10 kap={kap:.0e} | kap_Euc={bench.meta['kappa_V_euclidean']:.1f}, "
            f"kap_L2pi={bench.meta['kappa_V_L2pi']:.1f}, top6_cond={bench.meta['top6_eig_cond_max']:.1f}, "
            f"cond_Cinf={bench.meta['cond_C_inf']:.1f} ---",
            flush=True,
        )
        x_test = bench.sample_nu(jax.random.PRNGKey(9000 + seed), 32768)
        res_sr = run_schur_res(
            bench=bench, k_target=6, p_guard=4, hidden_dims=(256, 256, 256),
            shifts=shifts_use, n_outer=n_out, n_inner=n_in, batch_size=512,
            n_orth=16384, lr=1.5e-3, use_head_warm_start=True, seed=seed, x_test=x_test,
        )
        ev = res_sr["eval_heldout"]
        print(
            f"  Schur-Res: err={100*ev['mean_rel_err']:.3f}%, grass={ev.get('grassmann_max_angle_rad', float('nan')):.4f}rad, "
            f"eta={ev['eta_inv_k']:.3e}, orth={ev['orth_err']:.2e}, wall={res_sr['timing']['total_wall_s']:.1f}s "
            f"({res_sr['timing']['ms_per_inner_step']:.2f} ms/step)",
            flush=True,
        )
        bmeta = {k: v for k, v in bench.meta.items() if isinstance(v, (int, float, str, list, bool))}
        out["kappa_sweep"][f"kappa_{kap:.0e}"] = {"bench_meta": bmeta, "Schur-Res": res_sr}

        if kap in (1e1, 1e3):
            bkey = f"equal_wallclock_kappa{kap:.0e}"
            bucket = out.setdefault(bkey, {})
            wall_budget = res_sr["timing"]["total_wall_s"]
            bucket["wall_budget_s"] = wall_budget
            bucket["Schur-Res"] = res_sr
            s_ref = shifts_use[0][0]
            print(f"--- Equal-wall-clock ({wall_budget:.1f}s) arms on kap={kap:.0e} ---", flush=True)

            arms_to_run = [
                ("No-OrdSchur", lambda: run_no_ordschur(
                    bench=bench, k_target=6, p_guard=4, hidden_dims=(256, 256, 256),
                    shift_s=s_ref, n_outer=50, n_inner=n_in, batch_size=512, n_orth=16384,
                    lr=1.5e-3, seed=seed, max_wall_s=wall_budget, x_test=x_test,
                )),
                ("RFF-GenEDMD", lambda: run_rff_generator_edmd(
                    bench=bench, k_target=6, n_rff=512, n_train=16384, seed=seed, x_test=x_test
                )),
                ("Veto-1A(0.01)", lambda: run_veto1a_penalty_schur(
                    bench=bench, k_target=6, p_guard=4, hidden_dims=(256, 256, 256),
                    alpha_rayleigh=0.01, n_steps=200000, batch_size=512, lr=1.5e-3,
                    seed=seed, max_wall_s=wall_budget, x_test=x_test,
                )),
                ("Veto-1A(0.1)", lambda: run_veto1a_penalty_schur(
                    bench=bench, k_target=6, p_guard=4, hidden_dims=(256, 256, 256),
                    alpha_rayleigh=0.1, n_steps=200000, batch_size=512, lr=1.5e-3,
                    seed=seed, max_wall_s=wall_budget, x_test=x_test,
                )),
                ("Veto-1A(1.0)", lambda: run_veto1a_penalty_schur(
                    bench=bench, k_target=6, p_guard=4, hidden_dims=(256, 256, 256),
                    alpha_rayleigh=1.0, n_steps=200000, batch_size=512, lr=1.5e-3,
                    seed=seed, max_wall_s=wall_budget, x_test=x_test,
                )),
                ("Veto-1B", lambda: run_veto1b_end2end_nostopgrad(
                    bench=bench, k_target=6, p_guard=4, hidden_dims=(256, 256, 256),
                    shift_s=s_ref, n_steps=200000, batch_size=512, lr=1.5e-3,
                    seed=seed, max_wall_s=wall_budget, x_test=x_test,
                )),
                ("Veto-1E-Fwd", lambda: run_veto1e_forward_pinn(
                    bench=bench, k_target=6, p_guard=4, hidden_dims=(256, 256, 256),
                    n_steps=200000, batch_size=512, lr=1.5e-3,
                    seed=seed, max_wall_s=wall_budget, x_test=x_test,
                )),
                ("VEGIS/SpIN", lambda: run_vegis_spin(
                    bench=bench, k_target=6, p_guard=4, hidden_dims=(256, 256, 256),
                    n_steps=200000, batch_size=512, lr=1.5e-3,
                    seed=seed, max_wall_s=wall_budget, x_test=x_test,
                )),
            ]
            for lbl, fn_arm in arms_to_run:
                r = fn_arm()
                e = r["eval_heldout"]
                print(
                    f"  {lbl:<16}: err={100*e['mean_rel_err']:6.2f}%, grass={e.get('grassmann_max_angle_rad', float('nan')):.4f}rad, "
                    f"eta={e['eta_inv_k']:.3e}, wall={r['timing']['total_wall_s']:.1f}s",
                    flush=True,
                )
                bucket[r["arm"]] = r

    return out


def run_exp3_nr_doublewell_measure_agnostic(seed: int = 0) -> dict:
    """Microscope 3: d=10 RealNVP NR-DoubleWell-Bath measure-agnostic parity (nu=pi vs nu_hot 2xT)."""
    print("\n=== [3/4] Microscope 3: d=10 RealNVP NR-DoubleWell-Bath Measure-Agnostic Parity ===", flush=True)
    ref_2d = solve_2d_nr_doublewell_reference(eta=2.5, beta=1.5, nx=104, ny=84, n_eigs=12)
    bench_pi = make_nr_doublewell_bath(dim=10, eta=2.5, beta=1.5, warp_scale=0.35, nu_mode="pi", seed=42, ref_eigs_2d=ref_2d)
    bench_hot = make_nr_doublewell_bath(dim=10, eta=2.5, beta=1.5, warp_scale=0.35, nu_mode="hot", seed=42, ref_eigs_2d=ref_2d)

    x_test_pi = bench_pi.sample_pi(jax.random.PRNGKey(9500 + seed), 32768)
    x_test_hot = bench_hot.sample_nu(jax.random.PRNGKey(9600 + seed), 32768)

    res_pi = run_schur_res(
        bench=bench_pi, k_target=3, p_guard=5, hidden_dims=(256, 256, 256),
        shifts=[(2.0, 0.0)], n_outer=18, n_inner=500, batch_size=512,
        n_orth=16384, lr=2e-3, use_head_warm_start=True, seed=seed, x_test=x_test_pi,
    )
    res_hot = run_schur_res(
        bench=bench_hot, k_target=3, p_guard=5, hidden_dims=(256, 256, 256),
        shifts=[(2.0, 0.0)], n_outer=18, n_inner=500, batch_size=512,
        n_orth=16384, lr=2e-3, use_head_warm_start=True, seed=seed, x_test=x_test_hot,
    )
    wall_budget = res_hot["timing"]["total_wall_s"]
    res_vegis = run_vegis_spin(
        bench=bench_pi, k_target=3, p_guard=5, hidden_dims=(256, 256, 256),
        n_steps=200000, batch_size=512, lr=2e-3, seed=seed, max_wall_s=wall_budget, x_test=x_test_pi,
    )

    e_pi = np.array([complex(v[0], v[1]) for v in res_pi["eval_heldout"]["pred_top_k"]])
    e_hot = np.array([complex(v[0], v[1]) for v in res_hot["eval_heldout"]["pred_top_k"]])
    cost = np.abs(e_pi[:, None] - e_hot[None, :]) / np.maximum(np.abs(e_pi)[None, :], 1e-8)
    ri, ci = linear_sum_assignment(cost)
    parity_rel = float(np.mean(cost[ri, ci]))

    print(
        f"  Schur-Res (nu=pi):       err={100*res_pi['eval_heldout']['mean_rel_err']:.3f}%, eta={res_pi['eval_heldout']['eta_inv_k']:.3e}",
        flush=True,
    )
    print(
        f"  Schur-Res (nu_hot 2xT):  err={100*res_hot['eval_heldout']['mean_rel_err']:.3f}%, eta={res_hot['eval_heldout']['eta_inv_k']:.3e}",
        flush=True,
    )
    print(f"  Parity |nu=pi vs nu_hot|: {100*parity_rel:.3f}%", flush=True)
    print(
        f"  VEGIS/SpIN (nu=pi):      err={100*res_vegis['eval_heldout']['mean_rel_err']:.2f}%, eta={res_vegis['eval_heldout']['eta_inv_k']:.3e}",
        flush=True,
    )
    return {
        "Schur-Res_nu_pi": res_pi,
        "Schur-Res_nu_hot": res_hot,
        "VEGIS_SpIN_nu_pi": res_vegis,
        "parity_nu_pi_vs_nu_hot_rel": parity_rel,
    }


def run_exp4_pe30_microscope(seed: int = 0) -> dict:
    """Microscope 4: d=10 Pe=30 Periodic RealNVP AdvDiff with safeguarded warm-start."""
    print("\n=== [4/4] Microscope 4: d=10 Pe=30 Periodic RealNVP AdvDiff ===", flush=True)
    ref_2d = solve_2d_pe_advdiff_reference(pe=30.0, shear=0.5, n_modes=12, n_eigs=12)
    bench = make_pe_advdiff(dim=10, pe=30.0, shear=0.5, warp_scale=0.35, seed=42, ref_eigs_2d=ref_2d)
    x_test = bench.sample_nu(jax.random.PRNGKey(9700 + seed), 32768)

    res_sr = run_schur_res(
        bench=bench, k_target=6, p_guard=4, hidden_dims=(256, 256, 256),
        shifts=[(0.5, 0.0)], n_outer=24, n_inner=500, batch_size=512,
        n_orth=16384, lr=1.5e-3, use_head_warm_start=True, n_harmonics=4, seed=seed, x_test=x_test,
    )
    wall_budget = res_sr["timing"]["total_wall_s"]
    res_nos2 = run_no_ordschur(
        bench=bench, k_target=6, p_guard=4, hidden_dims=(256, 256, 256),
        shift_s=2.0, n_outer=60, n_inner=500, batch_size=512, n_orth=16384,
        lr=1.5e-3, n_harmonics=4, seed=seed, max_wall_s=wall_budget, x_test=x_test,
    )
    res_nos05 = run_no_ordschur(
        bench=bench, k_target=6, p_guard=4, hidden_dims=(256, 256, 256),
        shift_s=0.5, n_outer=60, n_inner=500, batch_size=512, n_orth=16384,
        lr=1.5e-3, n_harmonics=4, seed=seed, max_wall_s=wall_budget, x_test=x_test,
    )
    res_rff = run_rff_generator_edmd(
        bench=bench, k_target=6, n_rff=512, n_train=16384, seed=seed, x_test=x_test
    )
    for tag, r in [
        ("Schur-Res(s=0.5)", res_sr),
        ("No-OrdSchur(s=2.0)", res_nos2),
        ("No-OrdSchur(s=0.5)", res_nos05),
        ("RFF-GenEDMD", res_rff),
    ]:
        ev = r["eval_heldout"]
        print(
            f"  {tag:<20}: err={100*ev['mean_rel_err']:6.2f}%, eta={ev['eta_inv_k']:.3e}, wall={r['timing']['total_wall_s']:.1f}s",
            flush=True,
        )
    return {
        "Schur-Res_s05": res_sr,
        "Steelman_No_OrdSchur_s20": res_nos2,
        "Steelman_No_OrdSchur_s05": res_nos05,
        "Steelman_RFF_GenEDMD": res_rff,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t_all = time.perf_counter()
    report = {
        "experiment": "AR103-05_Stage0a_Part1_Microscope_Final",
        "seed": args.seed,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    report["unit_checks"] = run_preflight_unit_checks()
    report["exp1_tail_dominance"] = run_exp1_tail_dominance(seed=args.seed)
    report["exp2_warped_nrou"] = run_exp2_warped_nrou_microscope(seed=args.seed)
    report["exp3_nr_doublewell_measure_agnostic"] = run_exp3_nr_doublewell_measure_agnostic(seed=args.seed)
    report["exp4_pe30_microscope"] = run_exp4_pe30_microscope(seed=args.seed)
    report["total_wall_s"] = float(time.perf_counter() - t_all)

    atomic_write_json(Path(args.out), report)
    print(f"\n=== ALL PART 1 MICROSCOPE CHECKS COMPLETE in {report['total_wall_s']:.1f}s -> {args.out} ===", flush=True)


if __name__ == "__main__":
    main()
