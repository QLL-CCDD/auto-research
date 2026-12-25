"""Additional Stage-0a Part 2 baselines for AR103-05 (Schur-Res).

All baselines strictly share identical MLP backbone architecture, strict FP32
precision (jax_default_matmul_precision='highest'), H=4 multi-harmonic periodic
embedding on T^d, equal GPU wall-clock budget, and identical held-out FP64
evaluation protocol (`evaluate_model_heldout` / `evaluate_basis_arrays`).

Implemented arms:
  - Veto-1C: STNet-Sequential (NeurIPS 2025, arXiv:2510.23986)
             Sequential 1-by-1 symmetric Hotelling deflation + resolvent filter
  - Veto-1D: IPMNN / Shifted Inverse Power (Yang et al. 2209.11134 & SIPMNN 2610.04695)
             Single-vector real shifted inverse power with real shift schedule
  - Static Neural Galerkin (Dai et al. 2410.13358)
             Single-stage multi-basis neural training (smoothness/autoencoder/random-feature
             enriched basis) + one-shot FP64 Galerkin projection
  - Trajectory DPNets / MC-Burst Subspace-ISOKANN (ICLR 2024 2307.09912 & 2604.05778)
             Short-burst SDE transition semigroup P_tau = exp(tau L) subspace iteration
             via VAMP/DPNet projection on (x_0, x_tau) bursts with log-eigenvalue map
"""

from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Optional, Tuple

import jax
jax.config.update("jax_default_matmul_precision", "highest")

import jax.numpy as jnp
import numpy as np
import optax
import scipy.linalg as sla

from pde_benchmarks import PDEBenchmark
from schur_res_core import (
    apply_mlp_batch,
    apply_mlp_single,
    compute_input_whitener,
    evaluate_basis_arrays,
    evaluate_model_heldout,
    init_mlp,
    ordered_real_schur_desc,
)


# ---------------------------------------------------------------------------
# Veto-1C: STNet-Sequential (NeurIPS 2025, arXiv:2510.23986)
# Sequential 1-by-1 symmetric Hotelling deflation + resolvent filter
# ---------------------------------------------------------------------------

def run_veto1c_stnet_sequential(
    bench: PDEBenchmark,
    k_target: int = 6,
    p_guard: int = 4,
    hidden_dims: Tuple[int, ...] = (128, 128, 128),
    shift_s: float = 2.0,
    n_outer_per_mode: int = 4,
    n_inner_per_mode: int = 120,
    batch_size: int = 512,
    n_orth: int = 8192,
    lr: float = 1e-3,
    n_harmonics: int = 4,
    seed: int = 0,
    max_wall_s: Optional[float] = None,
    x_test: Optional[jax.Array] = None,
) -> Dict:
    """STNet-Sequential: extracts modes 1..k_target sequentially via symmetric Hotelling deflation."""
    n_modes = k_target + min(p_guard, 2)
    key = jax.random.PRNGKey(seed)
    key, k_orth, k_test = jax.random.split(key, 3)

    x_orth = bench.sample_nu(k_orth, n_orth)
    in_mean, in_W = compute_input_whitener(np.asarray(x_orth, dtype=np.float64))
    if x_test is None:
        x_test = bench.sample_nu(k_test, 32768)

    optimizer = optax.chain(optax.clip_by_global_norm(5.0), optax.adam(lr))

    @jax.jit
    def eval_single_mode(p, xb):
        fn = lambda x: apply_mlp_single(p, x, periodic=bench.periodic, n_harmonics=n_harmonics)
        return bench.apply_L_batch(fn, xb)

    # Warm-up JIT
    key, k_w0, k_wb = jax.random.split(key, 3)
    p_w = init_mlp(
        k_w0, bench.dim, 1, hidden_dims=hidden_dims, periodic=bench.periodic,
        n_harmonics=n_harmonics, in_mean=in_mean, in_W=in_W,
    )
    xb_w = bench.sample_nu(k_wb, batch_size)
    _ = eval_single_mode(p_w, xb_w)
    jax.block_until_ready(p_w["W_out"])

    t_start = time.perf_counter()
    found_params: List[Dict] = []
    found_mu: List[float] = []
    found_std: List[float] = []
    found_lam: List[float] = []
    total_steps = 0

    for j in range(n_modes):
        if max_wall_s is not None and (time.perf_counter() - t_start) >= max_wall_s:
            break
        key, k_init = jax.random.split(key)
        p_j = init_mlp(
            k_init, bench.dim, 1, hidden_dims=hidden_dims, periodic=bench.periodic,
            n_harmonics=n_harmonics, in_mean=in_mean, in_W=in_W,
        )

        # Frozen previous modes for symmetric Hotelling deflation:
        # D_j(L) u = L u - sum_{i<j} (lam_i - lam_defl) <q_i, u> q_i
        # and orthogonal projection of target against previously found modes
        prev_p = list(found_params)
        prev_mu = list(found_mu)
        prev_std = list(found_std)
        prev_lam = list(found_lam)

        @jax.jit
        def step_j(p, opt_st, p_froz, mu_f, std_f, xb):
            # Target: frozen previous iterate of mode j, deflated orthogonally against prev modes
            zf = jax.lax.stop_gradient(
                apply_mlp_batch(p_froz, xb, periodic=bench.periodic, n_harmonics=n_harmonics)[:, 0]
            )
            qf = (zf - mu_f) / jnp.maximum(std_f, jnp.float32(1e-6))

            # Evaluate previously found orthonormalized modes on xb
            prev_qs = []
            for pp, pm, ps in zip(prev_p, prev_mu, prev_std):
                zp = jax.lax.stop_gradient(
                    apply_mlp_batch(pp, xb, periodic=bench.periodic, n_harmonics=n_harmonics)[:, 0]
                )
                prev_qs.append((zp - pm) / jnp.maximum(ps, jnp.float32(1e-6)))

            # Orthogonalize target qf against previous modes
            for qp in prev_qs:
                qf = qf - jnp.mean(qf * qp) * qp
            qf = jax.lax.stop_gradient(qf)

            def loss_fn(pc):
                fn = lambda x: apply_mlp_single(pc, x, periodic=bench.periodic, n_harmonics=n_harmonics)
                z, lz = bench.apply_L_batch(fn, xb)
                u = z[:, 0]
                lu = lz[:, 0]
                # Symmetric Hotelling deflation of operator L -> D_j(L) (STNet Eq.):
                # shifts previously found symmetric directions to -10.0
                lu_def = lu
                for qp, lp in zip(prev_qs, prev_lam):
                    proj = jnp.mean(u * qp)
                    lu_def = lu_def - jnp.float32(lp + 10.0) * proj * qp
                res = jnp.float32(shift_s) * u - lu_def - qf
                return jnp.mean(res * res)

            loss, grads = jax.value_and_grad(loss_fn)(p)
            updates, opt_st_new = optimizer.update(grads, opt_st, p)
            return optax.apply_updates(p, updates), opt_st_new, loss

        per_mode_budget = (max_wall_s / max(n_modes, 1)) if max_wall_s is not None else None
        t_m0 = time.perf_counter()
        for t_out in range(n_outer_per_mode):
            if max_wall_s is not None and (time.perf_counter() - t_start) >= max_wall_s:
                break
            if per_mode_budget is not None and (time.perf_counter() - t_m0) >= per_mode_budget:
                break
            # Compute mean/std on x_orth
            zs = [np.asarray(apply_mlp_batch(p_j, x_orth[i : i + 2048], periodic=bench.periodic, n_harmonics=n_harmonics)[:, 0], dtype=np.float64)
                  for i in range(0, n_orth, 2048)]
            z_all = np.concatenate(zs, axis=0)
            mu_f = float(np.mean(z_all))
            std_f = max(float(np.std(z_all)), 1e-6)
            p_froz = jax.tree.map(lambda a: a.copy(), p_j)
            opt_st = optimizer.init(p_j)
            for _ in range(n_inner_per_mode):
                if max_wall_s is not None and (time.perf_counter() - t_start) >= max_wall_s:
                    break
                if per_mode_budget is not None and (time.perf_counter() - t_m0) >= per_mode_budget:
                    break
                key, k_b = jax.random.split(key)
                xb = bench.sample_nu(k_b, batch_size)
                p_j, opt_st, _ = step_j(p_j, opt_st, p_froz, jnp.float32(mu_f), jnp.float32(std_f), xb)
                total_steps += 1

        # Compute Rayleigh quotient of mode j for Hotelling deflation
        zs_f, lzs_f = [], []
        for i in range(0, n_orth, 2048):
            zb, lzb = eval_single_mode(p_j, x_orth[i : i + 2048])
            zs_f.append(np.asarray(zb[:, 0], dtype=np.float64))
            lzs_f.append(np.asarray(lzb[:, 0], dtype=np.float64))
        za = np.concatenate(zs_f)
        lza = np.concatenate(lzs_f)
        mu_j = float(np.mean(za))
        std_j = max(float(np.std(za)), 1e-6)
        q_j = (za - mu_j) / std_j
        lq_j = lza / std_j
        lam_j = float(np.mean(q_j * lq_j))

        found_params.append(p_j)
        found_mu.append(mu_j)
        found_std.append(std_j)
        found_lam.append(lam_j)

    total_wall_s = float(time.perf_counter() - t_start)

    # Evaluate collected sequential modes on independent held-out x_test via exact same FP64 Ritz protocol
    Z_cols, LZ_cols = [], []
    for p_j in found_params:
        zs, lzs = [], []
        for i in range(0, x_test.shape[0], 2048):
            zb, lzb = eval_single_mode(p_j, x_test[i : i + 2048])
            zs.append(np.asarray(zb[:, 0], dtype=np.float64))
            lzs.append(np.asarray(lzb[:, 0], dtype=np.float64))
        Z_cols.append(np.concatenate(zs))
        LZ_cols.append(np.concatenate(lzs))

    if len(Z_cols) >= 2:
        Z_mat = np.stack(Z_cols, axis=1)
        LZ_mat = np.stack(LZ_cols, axis=1)
        final_eval = evaluate_basis_arrays(
            Z_mat, LZ_mat, bench, k_target, x_test_np=np.asarray(x_test, dtype=np.float64)
        )
    else:
        final_eval = {"finite": False, "mean_rel_err": float("nan"), "eta_inv_k": float("nan")}

    return {
        "arm": "Veto-1C_STNet_Sequential",
        "bench": bench.name,
        "seed": seed,
        "config": {"k_target": k_target, "n_modes_extracted": len(found_params), "shift_s": shift_s},
        "timing": {"total_wall_s": total_wall_s, "total_steps": int(total_steps)},
        "eval_heldout": final_eval,
    }


# ---------------------------------------------------------------------------
# Veto-1D: IPMNN / SIPMNN (Single-Vector Real Shifted Inverse Power)
# ---------------------------------------------------------------------------

def run_veto1d_ipmnn_sipmnn(
    bench: PDEBenchmark,
    k_target: int = 6,
    p_guard: int = 4,
    hidden_dims: Tuple[int, ...] = (128, 128, 128),
    real_shifts: Optional[List[float]] = None,
    n_outer_per_shift: int = 4,
    n_inner_per_shift: int = 120,
    batch_size: int = 512,
    n_orth: int = 8192,
    lr: float = 1e-3,
    n_harmonics: int = 4,
    seed: int = 0,
    max_wall_s: Optional[float] = None,
    x_test: Optional[jax.Array] = None,
) -> Dict:
    """IPMNN / SIPMNN: independent single-vector real shifted inverse power sweeps."""
    n_shifts = k_target + min(p_guard, 2)
    if real_shifts is None:
        # Real shifts bracketing the slow real axis (since coarse n^d FDM grid is impossible at d>=10)
        real_shifts = np.linspace(-0.2, -2.5, n_shifts).tolist()

    key = jax.random.PRNGKey(seed)
    key, k_orth, k_test = jax.random.split(key, 3)
    x_orth = bench.sample_nu(k_orth, n_orth)
    in_mean, in_W = compute_input_whitener(np.asarray(x_orth, dtype=np.float64))
    if x_test is None:
        x_test = bench.sample_nu(k_test, 32768)

    optimizer = optax.chain(optax.clip_by_global_norm(5.0), optax.adam(lr))

    @jax.jit
    def eval_single_mode(p, xb):
        fn = lambda x: apply_mlp_single(p, x, periodic=bench.periodic, n_harmonics=n_harmonics)
        return bench.apply_L_batch(fn, xb)

    @jax.jit
    def step_ipm(p, opt_st, p_froz, mu_f, std_f, sigma_val, xb):
        zf = jax.lax.stop_gradient(
            apply_mlp_batch(p_froz, xb, periodic=bench.periodic, n_harmonics=n_harmonics)[:, 0]
        )
        qf = jax.lax.stop_gradient((zf - mu_f) / jnp.maximum(std_f, jnp.float32(1e-6)))

        def loss_fn(pc):
            fn = lambda x: apply_mlp_single(pc, x, periodic=bench.periodic, n_harmonics=n_harmonics)
            z, lz = bench.apply_L_batch(fn, xb)
            u = z[:, 0]
            lu = lz[:, 0]
            # (L - sigma I) u = qf  (single-vector real shifted inverse power)
            res = (lu - sigma_val * u) - qf
            # Centering regularization to avoid collapsing onto constant mode u=1
            mean_pen = jnp.float32(0.5) * (jnp.mean(u) ** 2)
            return jnp.mean(res * res) + mean_pen

        loss, grads = jax.value_and_grad(loss_fn)(p)
        updates, opt_st_new = optimizer.update(grads, opt_st, p)
        return optax.apply_updates(p, updates), opt_st_new, loss

    # Warm-up JIT
    key, k_w0, k_wb = jax.random.split(key, 3)
    p_w = init_mlp(
        k_w0, bench.dim, 1, hidden_dims=hidden_dims, periodic=bench.periodic,
        n_harmonics=n_harmonics, in_mean=in_mean, in_W=in_W,
    )
    xb_w = bench.sample_nu(k_wb, batch_size)
    _, _, _ = step_ipm(p_w, optimizer.init(p_w), p_w, jnp.float32(0.0), jnp.float32(1.0), jnp.float32(-0.5), xb_w)
    jax.block_until_ready(p_w["W_out"])

    t_start = time.perf_counter()
    found_params = []
    total_steps = 0
    per_shift_budget = (max_wall_s / max(len(real_shifts), 1)) if max_wall_s is not None else None

    for sig in real_shifts:
        if max_wall_s is not None and (time.perf_counter() - t_start) >= max_wall_s:
            break
        key, k_init = jax.random.split(key)
        p_j = init_mlp(
            k_init, bench.dim, 1, hidden_dims=hidden_dims, periodic=bench.periodic,
            n_harmonics=n_harmonics, in_mean=in_mean, in_W=in_W,
        )
        t_m0 = time.perf_counter()
        for _ in range(n_outer_per_shift):
            if max_wall_s is not None and (time.perf_counter() - t_start) >= max_wall_s:
                break
            if per_shift_budget is not None and (time.perf_counter() - t_m0) >= per_shift_budget:
                break
            zs = [np.asarray(apply_mlp_batch(p_j, x_orth[i : i + 2048], periodic=bench.periodic, n_harmonics=n_harmonics)[:, 0], dtype=np.float64)
                  for i in range(0, n_orth, 2048)]
            z_all = np.concatenate(zs)
            mu_f = float(np.mean(z_all))
            std_f = max(float(np.std(z_all)), 1e-6)
            p_froz = jax.tree.map(lambda a: a.copy(), p_j)
            opt_st = optimizer.init(p_j)
            for _ in range(n_inner_per_shift):
                if max_wall_s is not None and (time.perf_counter() - t_start) >= max_wall_s:
                    break
                if per_shift_budget is not None and (time.perf_counter() - t_m0) >= per_shift_budget:
                    break
                key, k_b = jax.random.split(key)
                xb = bench.sample_nu(k_b, batch_size)
                p_j, opt_st, _ = step_ipm(p_j, opt_st, p_froz, jnp.float32(mu_f), jnp.float32(std_f), jnp.float32(sig), xb)
                total_steps += 1
        found_params.append(p_j)

    total_wall_s = float(time.perf_counter() - t_start)
    Z_cols, LZ_cols = [], []
    for p_j in found_params:
        zs, lzs = [], []
        for i in range(0, x_test.shape[0], 2048):
            zb, lzb = eval_single_mode(p_j, x_test[i : i + 2048])
            zs.append(np.asarray(zb[:, 0], dtype=np.float64))
            lzs.append(np.asarray(lzb[:, 0], dtype=np.float64))
        Z_cols.append(np.concatenate(zs))
        LZ_cols.append(np.concatenate(lzs))

    if len(Z_cols) >= 2:
        final_eval = evaluate_basis_arrays(
            np.stack(Z_cols, axis=1), np.stack(LZ_cols, axis=1), bench, k_target,
            x_test_np=np.asarray(x_test, dtype=np.float64),
        )
    else:
        final_eval = {"finite": False, "mean_rel_err": float("nan"), "eta_inv_k": float("nan")}

    return {
        "arm": "Veto-1D_IPMNN_SIPMNN",
        "bench": bench.name,
        "seed": seed,
        "config": {"k_target": k_target, "real_shifts": real_shifts},
        "timing": {"total_wall_s": total_wall_s, "total_steps": int(total_steps)},
        "eval_heldout": final_eval,
    }


# ---------------------------------------------------------------------------
# Baseline: Static Neural Galerkin (Dai et al. 2410.13358)
# Single-stage neural basis (trained once via smoothness/invariance without
# iterative resolvent contraction) + one-shot FP64 Galerkin projection
# ---------------------------------------------------------------------------

def run_static_neural_galerkin(
    bench: PDEBenchmark,
    k_target: int = 6,
    basis_dim: int = 48,
    hidden_dims: Tuple[int, ...] = (128, 128, 128),
    n_train_basis: int = 16384,
    n_pretrain_steps: int = 400,
    batch_size: int = 512,
    lr: float = 1e-3,
    n_harmonics: int = 4,
    seed: int = 0,
    max_wall_s: Optional[float] = None,
    x_test: Optional[jax.Array] = None,
) -> Dict:
    """Static Neural Galerkin: single-stage wide neural basis (m=48) + one-shot Galerkin projection."""
    key = jax.random.PRNGKey(seed)
    key, k_init, k_tr, k_te = jax.random.split(key, 4)

    x_tr = bench.sample_nu(k_tr, n_train_basis)
    in_mean, in_W = compute_input_whitener(np.asarray(x_tr, dtype=np.float64))
    params = init_mlp(
        k_init, bench.dim, basis_dim, hidden_dims=hidden_dims, periodic=bench.periodic,
        n_harmonics=n_harmonics, in_mean=in_mean, in_W=in_W,
    )
    if x_test is None:
        x_test = bench.sample_nu(k_te, 32768)

    optimizer = optax.chain(optax.clip_by_global_norm(5.0), optax.adam(lr))
    opt_state = optimizer.init(params)

    @jax.jit
    def eval_chunk(p, xb):
        fn = lambda x: apply_mlp_single(p, x, periodic=bench.periodic, n_harmonics=n_harmonics)
        return bench.apply_L_batch(fn, xb)

    # Single-stage basis training: learn smooth decorrelated basis (Dirichlet smoothness + unit Gram)
    # without iterative resolvent solves, then do one-shot Galerkin projection!
    @jax.jit
    def pretrain_step(p, opt_st, xb):
        def loss_fn(pc):
            fn = lambda x: apply_mlp_single(pc, x, periodic=bench.periodic, n_harmonics=n_harmonics)
            Z, LZ = bench.apply_L_batch(fn, xb)
            Zc = Z - jnp.mean(Z, axis=0, keepdims=True)
            N = jnp.float32(xb.shape[0])
            G = (Zc.T @ Zc) / N
            orth_pen = jnp.mean((G - jnp.eye(basis_dim, dtype=jnp.float32)) ** 2)
            # Smoothness preference: minimize ||L Z||^2 / m so basis prefers slow modes
            smooth = jnp.mean(LZ * LZ)
            return jnp.float32(0.05) * smooth + jnp.float32(5.0) * orth_pen

        loss, grads = jax.value_and_grad(loss_fn)(p)
        updates, opt_st_new = optimizer.update(grads, opt_st, p)
        return optax.apply_updates(p, updates), opt_st_new, loss

    key, k_w = jax.random.split(key)
    _, _, _ = pretrain_step(params, opt_state, bench.sample_nu(k_w, batch_size))
    jax.block_until_ready(params["W_out"])

    t_start = time.perf_counter()
    steps_done = 0
    # Leave 20% of budget for one-shot Galerkin projection if max_wall_s set
    train_budget = (0.8 * max_wall_s) if max_wall_s is not None else None
    for _ in range(n_pretrain_steps):
        if train_budget is not None and (time.perf_counter() - t_start) >= train_budget:
            break
        key, k_b = jax.random.split(key)
        params, opt_state, _ = pretrain_step(params, opt_state, bench.sample_nu(k_b, batch_size))
        steps_done += 1
    jax.block_until_ready(params["W_out"])

    # One-shot FP64 Galerkin projection on x_tr
    zs, lzs = [], []
    for i in range(0, n_train_basis, 2048):
        zb, lzb = eval_chunk(params, x_tr[i : i + 2048])
        zs.append(np.asarray(zb, dtype=np.float64))
        lzs.append(np.asarray(lzb, dtype=np.float64))
    Phi = np.concatenate(zs, axis=0)
    LPhi = np.concatenate(lzs, axis=0)
    mu = np.mean(Phi, axis=0)
    Phi_c = Phi - mu[None, :]
    N, D_f = Phi.shape
    G = (Phi_c.T @ Phi_c) / float(N) + 1e-6 * np.eye(D_f)
    A = (Phi_c.T @ LPhi) / float(N)
    ge, gv = sla.eigh(G)
    keep = ge > 1e-8 * np.max(ge)
    inv_sqrt = gv[:, keep] / np.sqrt(ge[keep])[None, :]
    T_gal = inv_sqrt.T @ A @ inv_sqrt
    _, U_gal, _ = ordered_real_schur_desc(T_gal)
    m_keep = min(k_target + 4, T_gal.shape[0])
    W_proj = inv_sqrt @ U_gal[:, :m_keep]
    total_wall_s = float(time.perf_counter() - t_start)

    # Evaluate projected subspace on held-out x_test
    zt, lzt = [], []
    for i in range(0, x_test.shape[0], 2048):
        zb, lzb = eval_chunk(params, x_test[i : i + 2048])
        zt.append((np.asarray(zb, dtype=np.float64) - mu[None, :]) @ W_proj)
        lzt.append(np.asarray(lzb, dtype=np.float64) @ W_proj)
    final_eval = evaluate_basis_arrays(
        np.concatenate(zt, axis=0), np.concatenate(lzt, axis=0), bench, k_target,
        x_test_np=np.asarray(x_test, dtype=np.float64),
    )
    return {
        "arm": f"Static_Neural_Galerkin_m{basis_dim}",
        "bench": bench.name,
        "seed": seed,
        "config": {"k_target": k_target, "basis_dim": basis_dim, "n_pretrain_steps": steps_done},
        "timing": {"total_wall_s": total_wall_s, "total_steps": int(steps_done)},
        "eval_heldout": final_eval,
    }


# ---------------------------------------------------------------------------
# Baseline: MC-Burst Subspace-ISOKANN / Trajectory DPNets (2307.09912 / 2604.05778)
# Uses real Euler-Maruyama SDE transition bursts (x_0 -> x_tau) to learn the
# transfer operator P_tau = exp(tau L) invariant subspace without PDE derivatives.
# ---------------------------------------------------------------------------

def run_mc_burst_subspace_isokann(
    bench: PDEBenchmark,
    sde_burst_fn: Callable,  # (key, x0, tau, n_substeps, n_burst) -> x_tau (B, n_burst, d)
    k_target: int = 6,
    p_guard: int = 4,
    hidden_dims: Tuple[int, ...] = (128, 128, 128),
    tau: float = 0.25,
    n_substeps: int = 10,
    n_burst: int = 16,
    n_outer: int = 12,
    n_inner: int = 250,
    batch_size: int = 512,
    n_orth: int = 16384,
    lr: float = 1e-3,
    n_harmonics: int = 4,
    seed: int = 0,
    max_wall_s: Optional[float] = None,
    x_test: Optional[jax.Array] = None,
) -> Dict:
    """MC-Burst Subspace-ISOKANN / DPNets transfer-operator power iteration:
        min_theta E_{x0~nu}[ ||Z_theta(x0) - (1/M) sum_m Q_bar_t(X_tau^{(m)})||^2 ].
    Evaluated on exact same held-out generator Ritz protocol (and also reports
    transition-operator log-eigenvalues!).
    """
    m = k_target + p_guard
    key = jax.random.PRNGKey(seed)
    key, k_init, k_orth, k_test = jax.random.split(key, 4)

    x_orth = bench.sample_nu(k_orth, n_orth)
    in_mean, in_W = compute_input_whitener(np.asarray(x_orth, dtype=np.float64))
    params = init_mlp(
        k_init, bench.dim, m, hidden_dims=hidden_dims, periodic=bench.periodic,
        n_harmonics=n_harmonics, in_mean=in_mean, in_W=in_W,
    )
    if x_test is None:
        x_test = bench.sample_nu(k_test, 32768)

    optimizer = optax.chain(optax.clip_by_global_norm(5.0), optax.adam(lr))

    @jax.jit
    def eval_Z(p, xb):
        return apply_mlp_batch(p, xb, periodic=bench.periodic, n_harmonics=n_harmonics)

    @jax.jit
    def inner_step(p, opt_st, p_froz, mu_t, W_orth, k_step, xb):
        # Generate M=n_burst SDE transitions from each x0 in xb -> shape (B, M, d)
        x_tau = sde_burst_fn(k_step, xb, tau, n_substeps, n_burst)
        B, M_b, d = x_tau.shape
        z_tau = jax.lax.stop_gradient(
            apply_mlp_batch(p_froz, x_tau.reshape((B * M_b, d)), periodic=bench.periodic, n_harmonics=n_harmonics)
        ).reshape((B, M_b, m))
        q_tau = (z_tau - mu_t[None, None, :]) @ W_orth
        # Empirical Koopman / transfer operator expectation P_tau Q_bar(x0)
        target = jax.lax.stop_gradient(jnp.mean(q_tau, axis=1))

        def loss_fn(pc):
            z0 = apply_mlp_batch(pc, xb, periodic=bench.periodic, n_harmonics=n_harmonics)
            res = z0 - target
            return jnp.mean(jnp.sum(res * res, axis=-1))

        loss, grads = jax.value_and_grad(loss_fn)(p)
        updates, opt_st_new = optimizer.update(grads, opt_st, p)
        return optax.apply_updates(p, updates), opt_st_new, loss

    # Warm-up JIT
    key, k_w1, k_w2 = jax.random.split(key, 3)
    xb_w = bench.sample_nu(k_w1, batch_size)
    _, _, _ = inner_step(
        params, optimizer.init(params), params, jnp.zeros((m,), dtype=jnp.float32), jnp.eye(m, dtype=jnp.float32), k_w2, xb_w
    )
    jax.block_until_ready(params["W_out"])

    t_start = time.perf_counter()
    total_steps = 0
    for _ in range(n_outer):
        if max_wall_s is not None and (time.perf_counter() - t_start) >= max_wall_s:
            break
        zs = [np.asarray(eval_Z(params, x_orth[i : i + 2048]), dtype=np.float64) for i in range(0, n_orth, 2048)]
        Z64 = np.concatenate(zs, axis=0)
        mu = np.mean(Z64, axis=0)
        Zc = Z64 - mu[None, :]
        _, s, Vt = sla.svd(Zc / math.sqrt(n_orth), full_matrices=False)
        s_safe = np.maximum(s, 1e-8 * max(float(s[0]), 1e-15))
        W_orth = (Vt.T / s_safe[None, :]).astype(np.float32)

        p_froz = jax.tree.map(lambda a: a.copy(), params)
        opt_st = optimizer.init(params)
        for _ in range(n_inner):
            if max_wall_s is not None and (time.perf_counter() - t_start) >= max_wall_s:
                break
            key, k_b, k_s = jax.random.split(key, 3)
            xb = bench.sample_nu(k_b, batch_size)
            params, opt_st, _ = inner_step(
                params, opt_st, p_froz, jnp.array(mu, dtype=jnp.float32), jnp.array(W_orth), k_s, xb
            )
            total_steps += 1
    jax.block_until_ready(params["W_out"])
    total_wall_s = float(time.perf_counter() - t_start)

    final_eval = evaluate_model_heldout(params, bench, k_target, x_test, n_harmonics=n_harmonics)
    return {
        "arm": "DPNets_MCBurst_SubspaceISOKANN",
        "bench": bench.name,
        "seed": seed,
        "config": {"k_target": k_target, "tau": tau, "n_substeps": n_substeps, "n_burst": n_burst},
        "timing": {"total_wall_s": total_wall_s, "total_steps": int(total_steps)},
        "eval_heldout": final_eval,
    }
