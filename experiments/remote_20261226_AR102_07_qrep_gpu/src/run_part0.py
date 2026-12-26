"""AR102-07 (QREP-GPU) Stage-0 Part 0 (P0-1 ~ P0-4 Patched): Exactness, Stress Tests & Steelman Duel.

Runs strictly in native FP64 (torch.float64 / torch.complex128, allow_tf32=False) on A100-80GB.
Outputs: results/part0_qrep_checks.json (atomic UTF-8 without BOM).
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from dk_kernels import (
    HAS_TRITON,
    QREBarrierState,
    dk_hvp_eigenbasis_triton,
    enforce_strict_fp64,
    neg_log_dd2_3d_reference,
    stieltjes_hvp_eigenbasis,
    sym_part,
)
from qrep_ipm import (
    LinearConstraintOp,
    mat_ip,
    pcg_matrix,
    solve_kkt_equilibrated,
    solve_kkt_unbalanced_minres,
    solve_qrep_ipm,
)
from ree_mle_solvers import (
    REEBarrierState,
    partial_transpose_b,
    solve_ree_qics_cpu,
    solve_ree_qrep_gpu,
    solve_ree_veto1d_firstorder_gpu,
    solve_right_mle_qrep_gpu,
    solve_right_mle_veto1d_gpu,
)
from steelman_baselines import (
    HAS_QICS,
    apply_pinching,
    solve_coupled_qrep_firstorder_gpu,
    solve_fixed_y_dual_lbfgs_gpu,
    solve_fixed_y_qe_ipm_gpu,
    solve_qkd_qics_cpu,
    solve_qkd_structured_ipm_gpu,
    solve_qkd_winick_fw_gpu,
    solve_qrep_qics_cpu,
)


def random_unitary(d: int, is_complex: bool, device: torch.device, gen: torch.Generator) -> torch.Tensor:
    if is_complex:
        Z = torch.complex(
            torch.randn((d, d), dtype=torch.float64, device=device, generator=gen),
            torch.randn((d, d), dtype=torch.float64, device=device, generator=gen),
        )
    else:
        Z = torch.randn((d, d), dtype=torch.float64, device=device, generator=gen)
    Q, R = torch.linalg.qr(Z)
    dr = torch.diagonal(R)
    return Q * (dr / torch.clamp(torch.abs(dr), min=1e-15)).unsqueeze(0)


def make_spd(lam: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    return sym_part((Q * lam.to(Q.dtype).unsqueeze(0)) @ Q.conj().T)


def random_hermitian(d: int, is_complex: bool, device: torch.device, gen: torch.Generator) -> torch.Tensor:
    if is_complex:
        A = torch.complex(
            torch.randn((d, d), dtype=torch.float64, device=device, generator=gen),
            torch.randn((d, d), dtype=torch.float64, device=device, generator=gen),
        )
    else:
        A = torch.randn((d, d), dtype=torch.float64, device=device, generator=gen)
    return sym_part(A) / math.sqrt(d)


def make_entangled_bipartite_state(dA: int, dB: int, rank: int, is_complex: bool, device: torch.device, seed: int) -> torch.Tensor:
    """Create a genuinely entangled bipartite state rho0 (negative partial transpose, low-rank + small noise)."""
    gen = torch.Generator(device=device).manual_seed(seed)
    d = dA * dB
    r = min(rank, min(dA, dB))
    # Maximally entangled / random Schmidt state mixture with NPT!
    psi = torch.zeros(d, dtype=torch.complex128 if is_complex else torch.float64, device=device)
    for k in range(r):
        psi[k * dB + k] = 1.0 / math.sqrt(float(r))
    # Rotate locally on A and B (preserves entanglement!)
    UA = random_unitary(dA, is_complex, device, gen)
    UB = random_unitary(dB, is_complex, device, gen)
    U_loc = torch.kron(UA, UB)
    psi_rot = U_loc @ psi
    rho_pure = sym_part(torch.outer(psi_rot, psi_rot.conj()))
    # Mix with small isotropic noise (0.15) + low-rank random states so genuinely entangled & non-trivial
    eye = torch.eye(d, dtype=rho_pure.dtype, device=device) / float(d)
    rho0 = sym_part(0.85 * rho_pure + 0.15 * eye)
    return rho0


def make_coupled_qrep_instance(d: int, p: int, is_complex: bool, device: torch.device, seed: int):
    gen = torch.Generator(device=device).manual_seed(seed)
    QX = random_unitary(d, is_complex, device, gen)
    QY = random_unitary(d, is_complex, device, gen)
    lx = torch.linspace(0.2, 2.0, d, dtype=torch.float64, device=device)
    lx = lx / lx.sum()
    ly = torch.linspace(0.3, 1.8, d, dtype=torch.float64, device=device)
    ly = ly / ly.sum()
    X_feas = make_spd(lx, QX)
    Y_feas = make_spd(ly, QY)
    dtype = X_feas.dtype
    eye = torch.eye(d, dtype=dtype, device=device)

    A_t = torch.zeros(p, dtype=torch.float64, device=device)
    A_X = torch.zeros((p, d, d), dtype=dtype, device=device)
    A_Y = torch.zeros((p, d, d), dtype=dtype, device=device)
    A_X[0] = eye
    A_Y[1] = eye
    for k in range(2, p):
        A_X[k] = random_hermitian(d, is_complex, device, gen)
        A_Y[k] = random_hermitian(d, is_complex, device, gen)
    b = LinearConstraintOp(A_t, A_X, A_Y, torch.zeros(p, dtype=torch.float64, device=device)).forward(0.0, X_feas, Y_feas)
    Aop = LinearConstraintOp(A_t, A_X, A_Y, b)
    C_X = 0.2 * random_hermitian(d, is_complex, device, gen)
    C_Y = 0.2 * random_hermitian(d, is_complex, device, gen)
    return 1.0, C_X, C_Y, Aop, X_feas, Y_feas


# ---------------------------------------------------------------------------
# Test 1: Theorem 1 (P0-4 Half-Sum Z+Z^*) Unit Test, Stieltjes SPD-Loss & Scaling
# ---------------------------------------------------------------------------


def run_test1_thm1(device: torch.device) -> dict:
    print("\n=== TEST 1: Theorem 1 Direct Fused FP64 DK Half-Sum (Z+Z^*) Accuracy, Stieltjes SPD-Loss & Speed ===")
    gen = torch.Generator(device=device).manual_seed(101)
    from dk_kernels import log_dd1_matrix

    def grad_y(X_m, Y_m):
        ly, Qy = torch.linalg.eigh(sym_part(Y_m))
        return -sym_part(Qy @ (log_dd1_matrix(ly).to(X_m.dtype) * (Qy.conj().T @ X_m @ Qy)) @ Qy.conj().T)

    confluent_spec = torch.tensor(
        [1.0] * 6
        + [1.0 + 1e-12, 1.0 + 2e-12, 1.0 + 1e-8, 1.0 + 2e-8, 1.0 + 1e-5, 1.0 + 2e-5]
        + [1e-3] * 6
        + [1e-3 * (1 + 1e-11), 1e-3 * (1 + 1e-7), 1e-3 * (1 + 1e-4)]
        + [1e-6] * 6
        + [1e-6 * (1 + 1e-12), 1e-6 * (1 + 1e-8), 1e-6 * (1 + 1e-4)]
        + [1e-8, 1e-8],
        dtype=torch.float64,
        device=device,
    )
    cases = [
        ("real_kappa_1e2", False, 32, torch.logspace(0, -2, 32, dtype=torch.float64, device=device)),
        ("real_kappa_1e6", False, 32, torch.logspace(0, -6, 32, dtype=torch.float64, device=device)),
        ("real_kappa_1e10", False, 32, torch.logspace(0, -10, 32, dtype=torch.float64, device=device)),
        ("complex_kappa_1e2", True, 32, torch.logspace(0, -2, 32, dtype=torch.float64, device=device)),
        ("complex_kappa_1e6", True, 32, torch.logspace(0, -6, 32, dtype=torch.float64, device=device)),
        ("complex_kappa_1e10", True, 32, torch.logspace(0, -10, 32, dtype=torch.float64, device=device)),
        ("real_confluent", False, 32, confluent_spec),
        ("complex_confluent", True, 32, confluent_spec),
    ]
    acc_recs = []
    max_ref, max_fd = 0.0, 0.0
    for name, is_c, d, lam_Y in cases:
        lam_Y, _ = torch.sort(lam_Y)
        QY = random_unitary(d, is_c, device, gen)
        QX = random_unitary(d, is_c, device, gen)
        X = make_spd(torch.logspace(0, -3, d, dtype=torch.float64, device=device), QX)
        Y = make_spd(lam_Y, QY)
        V = random_hermitian(d, is_c, device, gen)
        X_t = sym_part(QY.conj().T @ X @ QY)
        V_t = sym_part(QY.conj().T @ V @ QY)

        hvp_tri = sym_part(QY @ dk_hvp_eigenbasis_triton(X_t, V_t, lam_Y) @ QY.conj().T)
        w3 = neg_log_dd2_3d_reference(lam_Y).to(X_t.dtype)
        Z_ref = torch.einsum("ijk,ik,kj->ij", w3, X_t, V_t)
        hvp_ref = sym_part(QY @ (Z_ref + Z_ref.conj().T) @ QY.conj().T)

        eps = min(1e-6, 1e-5 * float(lam_Y.min()) / max(float(torch.linalg.norm(V)), 1e-15))
        hvp_fd = (grad_y(X, Y + eps * V) - grad_y(X, Y - eps * V)) / (2.0 * eps)
        hvp_st = sym_part(QY @ stieltjes_hvp_eigenbasis(X_t, V_t, lam_Y, Q=64) @ QY.conj().T)

        rn = float(torch.linalg.norm(hvp_ref))
        e_ref = float(torch.linalg.norm(hvp_tri - hvp_ref)) / rn
        e_fd = float(torch.linalg.norm(hvp_tri - hvp_fd)) / rn
        e_st = float(torch.linalg.norm(hvp_st - hvp_ref)) / rn
        max_ref, max_fd = max(max_ref, e_ref), max(max_fd, e_fd)
        acc_recs.append({"case": name, "rel_err_vs_ref": e_ref, "rel_err_vs_fd": e_fd, "rel_err_stieltjes_Q64": e_st})
        print(f"  {name:22s} | vs_ref={e_ref:.2e} | vs_FD={e_fd:.2e} | Stieltjes64={e_st:.2e}")

    # Reproduce Review #74 Stieltjes Q=64 Schur SPD breakdown at u=1e-8, kappa=1e8 (d=16)
    d_spd = 16
    Q_s = random_unitary(d_spd, False, device, gen)
    lam_s = torch.logspace(0, -8, d_spd, dtype=torch.float64, device=device)
    X_s = make_spd(lam_s, Q_s)
    Y_s = X_s.clone()  # X = Y => exact S_Y must be strictly SPD with lam_min >= 1!
    st_spd = QREBarrierState(1e-8, X_s, Y_s)
    # Build explicit matrix of S_Y (136x136) for Direct DK vs Stieltjes Q=64
    tr_r, tr_c = torch.triu_indices(d_spd, d_spd, device=device)
    m_spd = tr_r.shape[0]
    S_dk = torch.zeros((m_spd, m_spd), dtype=torch.float64, device=device)
    S_st = torch.zeros((m_spd, m_spd), dtype=torch.float64, device=device)
    basis = []
    for i in range(m_spd):
        E = torch.zeros((d_spd, d_spd), dtype=torch.float64, device=device)
        r, c = int(tr_r[i]), int(tr_c[i])
        if r == c:
            E[r, r] = 1.0
        else:
            E[r, c] = E[c, r] = 1.0 / math.sqrt(2.0)
        basis.append(E)
    for j in range(m_spd):
        yd = st_spd.apply_S_Y(basis[j], use_stieltjes=False)
        ys = st_spd.apply_S_Y(basis[j], use_stieltjes=True, stieltjes_Q=64)
        for i in range(m_spd):
            S_dk[i, j] = mat_ip(basis[i], yd)
            S_st[i, j] = mat_ip(basis[i], ys)
    lmin_dk = float(torch.linalg.eigvalsh(0.5 * (S_dk + S_dk.T)).min())
    lmin_st = float(torch.linalg.eigvalsh(0.5 * (S_st + S_st.T)).min())
    print(f"  [SPD Breakdown d=16 kappa=1e8 u=1e-8] Direct_DK lam_min(S_Y)={lmin_dk:.3e} | Stieltjes_Q64 lam_min(S_Y)={lmin_st:.3e}")

    # Wall-clock benchmark across d in {64, 128, 256, 512, 1024}
    bench_recs = []
    for d in (64, 128, 256, 512, 1024):
        for is_c in (False, True):
            lam_Y = torch.logspace(0, -6, d, dtype=torch.float64, device=device)
            log_Y = torch.log(lam_Y)
            Xt = random_hermitian(d, is_c, device, gen)
            Vt = random_hermitian(d, is_c, device, gen)
            _ = dk_hvp_eigenbasis_triton(Xt, Vt, lam_Y, log_Y)
            _ = stieltjes_hvp_eigenbasis(Xt, Vt, lam_Y, Q=64)
            torch.cuda.synchronize()
            reps = 20 if d <= 256 else (10 if d == 512 else 5)
            t0 = time.perf_counter()
            for _ in range(reps):
                _ = dk_hvp_eigenbasis_triton(Xt, Vt, lam_Y, log_Y)
            torch.cuda.synchronize()
            dk_ms = (time.perf_counter() - t0) * 1e3 / reps
            t0 = time.perf_counter()
            for _ in range(reps):
                _ = stieltjes_hvp_eigenbasis(Xt, Vt, lam_Y, Q=64)
            torch.cuda.synchronize()
            st_ms = (time.perf_counter() - t0) * 1e3 / reps
            bench_recs.append({"d": d, "dtype": "complex128" if is_c else "float64", "dk_halfsum_ms": dk_ms, "stieltjes_Q64_ms": st_ms, "speedup": st_ms / max(dk_ms, 1e-9)})
            print(f"  [Bench d={d:4d} {'c128' if is_c else 'fp64'}] DK_HalfSum={dk_ms:7.3f}ms | Stieltjes64={st_ms:7.3f}ms | speedup={st_ms/dk_ms:5.2f}x")

    return {
        "has_triton": HAS_TRITON,
        "accuracy_cases": acc_recs,
        "max_rel_err_vs_ref": max_ref,
        "max_rel_err_vs_fd": max_fd,
        "stieltjes_spd_loss_check": {"d": d_spd, "kappa": 1e8, "u": 1e-8, "direct_dk_lmin": lmin_dk, "stieltjes_Q64_lmin": lmin_st},
        "passed_1e10_unit_test": bool(max_ref < 1e-12 and max_fd < 1e-10 and lmin_dk > 0.0),
        "kernel_scaling_bench": bench_recs,
    }


# ---------------------------------------------------------------------------
# Test 2: End-to-End Parity vs Official CPU QICS 1.1.3 (QREP, QKD, & REE!)
# ---------------------------------------------------------------------------


def run_test2_qics_parity(device: torch.device) -> dict:
    print("\n=== TEST 2: End-to-End Parity vs Official CPU QICS 1.1.3 (d=16, 32: QREP, QKD, REE) ===")
    cases = []
    max_err = 0.0

    # 1) General coupled (X, Y) QREP (real & complex) + P0-4 BFGS scaling parity check
    for d, p, is_c, use_bfgs, seed in [
        (16, 8, False, False, 201),
        (16, 8, False, True, 201),
        (16, 8, True, False, 202),
        (32, 12, False, False, 203),
        (32, 12, True, False, 204),
    ]:
        c_t, CX, CY, Aop, _, _ = make_coupled_qrep_instance(d, p, is_c, device, seed)
        sol_g = solve_qrep_ipm(c_t, CX, CY, Aop, tol=1e-9, max_outer=70, precond_mode="schur", use_bfgs_scaling=use_bfgs)
        sol_q = solve_qrep_qics_cpu(c_t, CX.cpu().numpy(), CY.cpu().numpy(), Aop.A_t.cpu().numpy(), Aop.A_X.cpu().numpy(), Aop.A_Y.cpu().numpy(), Aop.b.cpu().numpy(), is_complex=is_c, tol=1e-10)
        err = abs(sol_g.p_obj - sol_q["p_obj"]) / max(1.0, abs(sol_q["p_obj"]))
        max_err = max(max_err, err)
        tag = f"QREP_d{d}_{'c128' if is_c else 'fp64'}{'_BFGS2608' if use_bfgs else ''}"
        cases.append({"problem": tag, "qrep_gpu_obj": sol_g.p_obj, "qics_obj": sol_q["p_obj"], "rel_err": err, "gpu_s": sol_g.wall_s, "qics_s": sol_q["wall_s"], "outer_it": sol_g.outer_iters, "krylov_it": sol_g.total_krylov_iters, "kkt": max(sol_g.p_res, sol_g.d_res, sol_g.rel_gap)})
        print(f"  {tag:28s} | err={err:.2e} | kkt={max(sol_g.p_res, sol_g.d_res, sol_g.rel_gap):.2e} | GPU={sol_g.wall_s:.2f}s ({sol_g.outer_iters}it/{sol_g.total_krylov_iters}k) | QICS={sol_q['wall_s']:.2f}s")

    # 2) Irreducible Suite 2: REE (Relative Entropy of Entanglement over PPT Cone) at d=4x4=16 and 4x8=32!
    for dA, dB, is_c, seed in [(4, 4, False, 211), (4, 4, True, 212), (4, 8, False, 213)]:
        rho0 = make_entangled_bipartite_state(dA, dB, rank=min(dA, dB), is_complex=is_c, device=device, seed=seed)
        sol_g = solve_ree_qrep_gpu(rho0, dA, dB, tol=1e-9, max_outer=60, k_active=min(8, dA * dB))
        sol_q = solve_ree_qics_cpu(rho0.cpu().numpy(), dA, dB, is_complex=is_c, tol=1e-10)
        err = abs(sol_g["p_obj"] - sol_q["p_obj"]) / max(1.0, abs(sol_q["p_obj"]))
        max_err = max(max_err, err)
        tag = f"REE_{dA}x{dB}_{'c128' if is_c else 'fp64'}"
        cases.append({"problem": tag, "qrep_gpu_obj": sol_g["p_obj"], "qics_obj": sol_q["p_obj"], "rel_err": err, "gpu_s": sol_g["wall_s"], "qics_s": sol_q["wall_s"], "outer_it": sol_g["outer_iters"], "krylov_it": sol_g["total_krylov_iters"], "kkt": sol_g["kkt"]})
        print(f"  {tag:28s} | err={err:.2e} | kkt={sol_g['kkt']:.2e} | GPU={sol_g['wall_s']:.2f}s ({sol_g['outer_iters']}it/{sol_g['total_krylov_iters']}k) | QICS={sol_q['wall_s']:.2f}s")

    return {"has_qics": HAS_QICS, "cases": cases, "max_rel_obj_err_vs_qics": max_err, "passed_1e8_qics_parity": bool(max_err < 1e-8)}


# ---------------------------------------------------------------------------
# Test 3 (P0-2 Core Gate): Cross-Term Fix + Strong Non-Commuting Low-Rank + Active-Subspace Hybrid + Ritz
# ---------------------------------------------------------------------------


def run_test3_p02_stress1(device: torch.device) -> dict:
    print("\n=== TEST 3 (P0-2 CORE GO/NO-GO): Cross-Term Fix + Active-Subspace Hybrid + Rank-32 Ritz ===")
    gen = torch.Generator(device=device).manual_seed(301)

    # 3.0 Verify P0-2 cross-term fix against exact column-by-column diagonal of S_Y in Q_Y (d=24 QKD pinching)
    d_ct = 24
    Q_ct = random_unitary(d_ct, False, device, gen)
    lam_ct = torch.logspace(0, -4, d_ct, dtype=torch.float64, device=device)
    X_ct = make_spd(lam_ct, Q_ct)
    Y_ct = sym_part(0.5 * X_ct + 0.5 * apply_pinching(X_ct, [12, 12]))
    lx_ct, Qx_ct = torch.linalg.eigh(X_ct)
    ly_ct, Qy_ct = torch.linalg.eigh(Y_ct)
    qre_ct = float(torch.sum(X_ct * ((Qx_ct * torch.log(lx_ct).unsqueeze(0)) @ Qx_ct.T - (Qy_ct * torch.log(ly_ct).unsqueeze(0)) @ Qy_ct.T)).item())
    st_ct = QREBarrierState(qre_ct + 1e-3, X_ct, Y_ct)
    # Build true exact diagonal of S_Y in Q_Y basis for all symmetric basis E^+_{ij}
    max_diag_rel_err = 0.0
    for i in range(d_ct):
        for j in range(i, d_ct):
            E = torch.zeros((d_ct, d_ct), dtype=torch.float64, device=device)
            if i == j:
                E[i, i] = 1.0
            else:
                E[i, j] = E[j, i] = 1.0 / math.sqrt(2.0)
            V_std = sym_part(st_ct.Q_Y @ E @ st_ct.Q_Y.T)
            exact_d = mat_ip(V_std, st_ct.apply_S_Y(V_std))
            pred_d = float(st_ct.S_Y_exact_diag_re[i, j].item())
            max_diag_rel_err = max(max_diag_rel_err, abs(exact_d - pred_d) / max(abs(exact_d), 1e-15))
    print(f"  [P0-2 Cross-Term Fix Check d=24 QKD] max_rel_err vs exact diag(S_Y) = {max_diag_rel_err:.2e}")

    # 3.1 Systematic S_Y / H_sig stress tests across u in {1e-2, 1e-5, 1e-8}
    records = []

    def bench_sy_regime(label: str, d: int, u: float, X: torch.Tensor, Y: torch.Tensor, max_it: int = 400):
        lx, Qx = torch.linalg.eigh(sym_part(X))
        ly, Qy = torch.linalg.eigh(sym_part(Y))
        qre = float(torch.sum(X * ((Qx * torch.log(lx).unsqueeze(0)) @ Qx.T - (Qy * torch.log(ly).unsqueeze(0)) @ Qy.T)).item())
        t = qre + u
        rhs1 = random_hermitian(d, False, device, gen)
        rhs2 = random_hermitian(d, False, device, gen)

        # (1) M_SY (cross-term fixed) + Rank-32 Ritz
        st0 = QREBarrierState(t, X, Y, k_active=0)
        r_msy = pcg_matrix(st0.apply_S_Y, lambda v: st0.apply_M_SY_inv(v, False), rhs1, tol=1e-8, max_iter=max_it, collect_ritz=32)
        r_msy_ritz = pcg_matrix(st0.apply_S_Y, lambda v: st0.apply_M_SY_inv(v, False), rhs2, tol=1e-8, max_iter=max_it, deflate_basis=r_msy.ritz_vecs)

        # (2) P0-2 Hybrid k=16 (exact I x I + per-j I x J blocks + diag complement) + Rank-32 Ritz
        st16 = QREBarrierState(t, X, Y, k_active=16, include_ij_blocks=True)
        r_h16 = pcg_matrix(st16.apply_S_Y, lambda v: st16.apply_M_SY_inv(v, True), rhs1, tol=1e-8, max_iter=max_it, collect_ritz=32)
        r_h16_ritz = pcg_matrix(st16.apply_S_Y, lambda v: st16.apply_M_SY_inv(v, True), rhs2, tol=1e-8, max_iter=max_it, deflate_basis=r_h16.ritz_vecs)

        # (3) P0-2 Hybrid k=24 + Rank-32 Ritz
        st24 = QREBarrierState(t, X, Y, k_active=min(24, d // 2), include_ij_blocks=True)
        r_h24 = pcg_matrix(st24.apply_S_Y, lambda v: st24.apply_M_SY_inv(v, True), rhs1, tol=1e-8, max_iter=max_it, collect_ritz=32)
        r_h24_ritz = pcg_matrix(st24.apply_S_Y, lambda v: st24.apply_M_SY_inv(v, True), rhs2, tol=1e-8, max_iter=max_it, deflate_basis=r_h24.ritz_vecs)

        # (4) Veto-1c Unpreconditioned
        r_unp = pcg_matrix(st0.apply_S_Y, None, rhs1, tol=1e-8, max_iter=max_it)

        comm = float(torch.linalg.norm(X @ Y - Y @ X)) / max(1e-15, float(torch.linalg.norm(X) * torch.linalg.norm(Y)))
        rec = {
            "regime": label,
            "d": d,
            "u": u,
            "comm_rel": comm,
            "M_SY_it": r_msy.iters, "M_SY_ok": r_msy.converged, "M_SY_res": r_msy.rel_res,
            "M_SY_ritz32_it": r_msy_ritz.iters, "M_SY_ritz32_ok": r_msy_ritz.converged,
            "Hybrid_k16_it": r_h16.iters, "Hybrid_k16_ok": r_h16.converged, "Hybrid_k16_res": r_h16.rel_res,
            "Hybrid_k16_ritz32_it": r_h16_ritz.iters, "Hybrid_k16_ritz32_ok": r_h16_ritz.converged,
            "Hybrid_k24_it": r_h24.iters, "Hybrid_k24_ok": r_h24.converged, "Hybrid_k24_res": r_h24.rel_res,
            "Hybrid_k24_ritz32_it": r_h24_ritz.iters, "Hybrid_k24_ritz32_ok": r_h24_ritz.converged,
            "Veto1c_unprec_it": r_unp.iters, "Veto1c_unprec_ok": r_unp.converged,
        }
        records.append(rec)
        print(
            f"  [{label:30s} d={d:3d} u={u:.0e}] comm={comm:.2f} | "
            f"M_SY={r_msy.iters:3d}({'Y' if r_msy.converged else 'N'})/R32={r_msy_ritz.iters:3d}({'Y' if r_msy_ritz.converged else 'N'}) | "
            f"Hyb16={r_h16.iters:3d}({'Y' if r_h16.converged else 'N'})/R32={r_h16_ritz.iters:3d}({'Y' if r_h16_ritz.converged else 'N'}) | "
            f"Hyb24={r_h24.iters:3d}({'Y' if r_h24.converged else 'N'})/R32={r_h24_ritz.iters:3d}({'Y' if r_h24_ritz.converged else 'N'}) | "
            f"V1c={r_unp.iters:3d}({'Y' if r_unp.converged else 'N'})"
        )

    for d in (64, 128):
        QX = random_unitary(d, False, device, gen)
        QY_haar = random_unitary(d, False, device, gen)
        r_low = 8  # true low-rank active support (rank 8 in d=64, 128!)

        for u in (1e-2, 1e-5, 1e-8):
            # Regime A: Low-rank QKD pinching
            lam_a = torch.cat([torch.linspace(1.0, 0.2, r_low, dtype=torch.float64, device=device), torch.full((d - r_low,), u, dtype=torch.float64, device=device)])
            lam_a = lam_a / lam_a.sum()
            X_a = make_spd(lam_a, QX)
            Y_a = sym_part(0.95 * X_a + 0.05 * apply_pinching(X_a, [d // 2, d // 2]))
            bench_sy_regime("A_lowrank_QKD_pinch", d, u, X_a, Y_a)

            # Regime C: Physically Valid Non-Commuting Low-Rank (supp(X^*) == supp(Y^*) of rank 8, Haar non-commuting INSIDE support!)
            U_supp = random_unitary(r_low, False, device, gen)
            Q_Y_valid = QX.clone()
            Q_Y_valid[:, :r_low] = QX[:, :r_low] @ U_supp  # strongly non-commuting on rank-8 support, aligned nullspace!
            X_c = make_spd(lam_a, QX)
            Y_c = make_spd(lam_a, Q_Y_valid)
            bench_sy_regime("C_valid_noncomm_lowrank_r8", d, u, X_c, Y_c)

            # Regime D (d=64 only): Adversarial Haar Non-Commuting Low-Rank (unaligned supports, D(X||Y) -> inf!)
            if d == 64:
                Y_d = make_spd(lam_a, QY_haar)
                bench_sy_regime("D_adversarial_unaligned_Haar", d, u, X_c, Y_d)

    # Regime B: Real REE (Relative Entropy of Entanglement, d=64 = 8x8 and d=128 = 8x16) Hessian H_sig at u in {1e-2, 1e-5, 1e-8}!
    ree_records = []
    for dA, dB in ((8, 8), (8, 16)):
        d = dA * dB
        rho0 = make_entangled_bipartite_state(dA, dB, rank=4, is_complex=False, device=device, seed=350 + d)
        l0 = torch.clamp(torch.linalg.eigvalsh(rho0), min=1e-16)
        s0 = float(torch.sum(l0 * torch.log(l0)).item())
        # Construct realistic near-boundary PPT state sigma (mixture of separable + partial-transpose-active boundary)
        eye = torch.eye(d, dtype=torch.float64, device=device) / float(d)
        # Take a non-commuting separable-like state with rank-8 dominant part + u*I
        for u in (1e-2, 1e-5, 1e-8):
            sig = sym_part(0.7 * make_spd(torch.cat([torch.linspace(1.0, 0.2, 8, dtype=torch.float64, device=device), torch.full((d - 8,), max(u, 1e-7), dtype=torch.float64, device=device)]), random_unitary(d, False, device, gen)) + 0.3 * eye)
            sig = sig / float(torch.trace(sig))
            # Project onto strict PPT interior
            lpt = float(torch.linalg.eigvalsh(partial_transpose_b(sig, dA, dB)).min())
            if lpt <= max(u, 1e-6):
                target_lpt = max(u, 1e-6)
                w_mix = min(0.98, max(0.05, (target_lpt - lpt) / max(1.0 / float(d) - lpt, 1e-12) * 1.15))
                sig = sym_part((1.0 - w_mix) * sig + w_mix * eye)
                sig = sig / float(torch.trace(sig))
            ls, Qs = torch.linalg.eigh(sig)
            qre = s0 - float(torch.sum(rho0 * ((Qs * torch.log(ls).unsqueeze(0)) @ Qs.T)).item())
            t_v = qre + u
            rhs1 = random_hermitian(d, False, device, gen)
            rhs2 = random_hermitian(d, False, device, gen)

            st_d = REEBarrierState(t_v, sig, rho0, s0, dA, dB, k_active=0)
            st_h = REEBarrierState(t_v, sig, rho0, s0, dA, dB, k_active=16)
            r_diag = pcg_matrix(st_d.apply_H_sig, lambda v: st_d.apply_M_sig_inv(v, False), rhs1, tol=1e-8, max_iter=400, collect_ritz=32)
            r_h16 = pcg_matrix(st_h.apply_H_sig, lambda v: st_h.apply_M_sig_inv(v, True), rhs1, tol=1e-8, max_iter=400, collect_ritz=32)
            r_h16_r = pcg_matrix(st_h.apply_H_sig, lambda v: st_h.apply_M_sig_inv(v, True), rhs2, tol=1e-8, max_iter=400, deflate_basis=r_h16.ritz_vecs)
            r_unp = pcg_matrix(st_d.apply_H_sig, None, rhs1, tol=1e-8, max_iter=400)
            rec_r = {
                "regime": f"B_REE_{dA}x{dB}_PPT", "d": d, "u": u,
                "Diag_it": r_diag.iters, "Diag_ok": r_diag.converged,
                "Hybrid_k16_it": r_h16.iters, "Hybrid_k16_ok": r_h16.converged, "Hybrid_k16_res": r_h16.rel_res,
                "Hybrid_k16_ritz32_it": r_h16_r.iters, "Hybrid_k16_ritz32_ok": r_h16_r.converged,
                "Veto1c_unprec_it": r_unp.iters, "Veto1c_unprec_ok": r_unp.converged,
            }
            ree_records.append(rec_r)
            print(
                f"  [B_REE_{dA}x{dB}_PPT            d={d:3d} u={u:.0e}] | "
                f"Diag={r_diag.iters:3d}({'Y' if r_diag.converged else 'N'}) | "
                f"Hyb16={r_h16.iters:3d}({'Y' if r_h16.converged else 'N'})/R32={r_h16_r.iters:3d}({'Y' if r_h16_r.converged else 'N'}) | "
                f"V1c={r_unp.iters:3d}({'Y' if r_unp.converged else 'N'})"
            )

    # Regime E: Real IPM trajectory snapshots at mu in {1e-2, 1e-5, 1e-8} on d=64 coupled QREP & d=64 REE!
    print("  -- Capturing real IPM trajectory snapshots at mu=1e-2, 1e-5, 1e-8 --")
    c_t, CX, CY, Aop, _, _ = make_coupled_qrep_instance(64, 20, False, device, seed=399)
    sol_qrep64 = solve_qrep_ipm(c_t, CX, CY, Aop, tol=1e-8, max_outer=60, precond_mode="hybrid", k_active=16, capture_mu_targets=(1e-2, 1e-5, 1e-8))
    for k_sn, sn in sol_qrep64.snapshots.items():
        bench_sy_regime(f"E_real_QREP_ipm_{k_sn}", 64, sn["u"], sn["X"], sn["Y"])

    return {
        "p02_cross_term_max_rel_err": max_diag_rel_err,
        "sy_stress_records": records,
        "ree_stress_records": ree_records,
        "real_qrep64_ipm_summary": {
            "converged": sol_qrep64.converged,
            "outer_iters": sol_qrep64.outer_iters,
            "total_krylov": sol_qrep64.total_krylov_iters,
            "wall_s": sol_qrep64.wall_s,
            "kkt": max(sol_qrep64.p_res, sol_qrep64.d_res, sol_qrep64.rel_gap),
        },
    }


# ---------------------------------------------------------------------------
# Test 4 (P0-3): Symmetric Equilibrated MINRES vs Unbalanced KKT + S_hat_dual Scope
# ---------------------------------------------------------------------------


def run_test4_p03_kkt_and_assembly(device: torch.device) -> dict:
    print("\n=== TEST 4 (P0-3): Symmetric Equilibrated MINRES vs Unbalanced KKT & S_hat_dual Wall-Clock ===")
    gen = torch.Generator(device=device).manual_seed(401)

    # 4.1 Direct P0-3 comparison at u = 1e-2, 1e-5, 1e-8 on d=64, p=24 coupled QREP!
    c_t, CX, CY, Aop, X_f, Y_f = make_coupled_qrep_instance(64, 24, False, device, seed=410)
    kkt_recs = []
    for u in (1e-2, 1e-5, 1e-8):
        lx, Qx = torch.linalg.eigh(X_f)
        ly, Qy = torch.linalg.eigh(Y_f)
        qre = float(torch.sum(X_f * ((Qx * torch.log(lx).unsqueeze(0)) @ Qx.T - (Qy * torch.log(ly).unsqueeze(0)) @ Qy.T)).item())
        st = QREBarrierState(qre + u, X_f, Y_f, k_active=16)
        rhs_t = 1.0
        rhs_X = random_hermitian(64, False, device, gen)
        rhs_Y = random_hermitian(64, False, device, gen)
        rhs_y = torch.randn(24, dtype=torch.float64, device=device, generator=gen)

        # Unbalanced MINRES with fixed delta=1e-12
        it_unb, est_unb, true_unb = solve_kkt_unbalanced_minres(st, Aop, rhs_t, rhs_X, rhs_Y, rhs_y, delta_fixed=1e-12, tol=1e-8, max_iter=250)

        # P0-3 Equilibrated MINRES with M_SY (schur) and Hybrid k=16 + relative floor delta_rel
        S_s, drel_s = Aop.assemble_dual_schur(st, precond_mode="schur", rel_floor=1e-12)
        L_s = torch.linalg.cholesky(S_s)
        _, _, _, _, it_eq_s, req_s, rorig_s = solve_kkt_equilibrated(st, Aop, rhs_t, rhs_X, rhs_Y, rhs_y, L_s, drel_s, precond_mode="schur", tol=1e-8, max_iter=250)

        S_h, drel_h = Aop.assemble_dual_schur(st, precond_mode="hybrid", rel_floor=1e-12)
        L_h = torch.linalg.cholesky(S_h)
        _, _, _, _, it_eq_h, req_h, rorig_h = solve_kkt_equilibrated(st, Aop, rhs_t, rhs_X, rhs_Y, rhs_y, L_h, drel_h, precond_mode="hybrid", tol=1e-8, max_iter=250)

        rec = {
            "d": 64, "p": 24, "u": u,
            "unbalanced_iters": it_unb, "unbalanced_rel_est": est_unb, "unbalanced_rel_true": true_unb,
            "eq_schur_iters": it_eq_s, "eq_schur_rel_eq": req_s, "eq_schur_rel_orig": rorig_s, "delta_rel_schur": drel_s,
            "eq_hybrid16_iters": it_eq_h, "eq_hybrid16_rel_eq": req_h, "eq_hybrid16_rel_orig": rorig_h,
        }
        kkt_recs.append(rec)
        print(
            f"  [P0-3 KKT d=64 p=24 u={u:.0e}] Unbal: {it_unb:3d}it true={true_unb:.2e} | "
            f"Eq-Schur: {it_eq_s:3d}it eq={req_s:.2e} orig={rorig_s:.2e} | "
            f"Eq-Hyb16: {it_eq_h:3d}it eq={req_h:.2e} orig={rorig_h:.2e}"
        )

    # 4.2 S_hat_dual assembly wall-clock across d in {128, 256, 512, 1024} and p in {64, 256, 1024, 2048}
    asm_recs = []
    for d in (128, 256, 512, 1024):
        QX = random_unitary(d, False, device, gen)
        QY = random_unitary(d, False, device, gen)
        lam = torch.logspace(0, -4, d, dtype=torch.float64, device=device)
        X_m = make_spd(lam, QX)
        Y_m = make_spd(lam, QY)
        qre_m = float(torch.sum(X_m * ((QX * torch.log(lam).unsqueeze(0)) @ QX.T - (QY * torch.log(lam).unsqueeze(0)) @ QY.T)).item())
        st = QREBarrierState(qre_m + 1.0, X_m, Y_m)
        for p in (64, 256, 1024, 2048):
            bytes_dense = 2 * p * d * d * 8
            # Measure actual dense chunked assembly for p <= 256 or <= 4 GB; extrapolated chunk-64 for >4GB
            if bytes_dense <= 4 * 1024**3:
                chunk = min(p, max(32, int((256 * 1024 * 1024) // max(1, d * d * 8 * 4))))
                AX = torch.randn((p, d, d), dtype=torch.float64, device=device, generator=gen)
                AY = torch.randn((p, d, d), dtype=torch.float64, device=device, generator=gen)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                DX_l, DY_l = [], []
                for s0 in range(0, p, chunk):
                    s1 = min(p, s0 + chunk)
                    rX, rY = AX[s0:s1], AY[s0:s1]
                    wXt = torch.matmul(st.Q_X.T.unsqueeze(0), torch.matmul(rX, st.Q_X.unsqueeze(0))) * st.H_XX_inv_diag.unsqueeze(0)
                    wX = torch.matmul(st.Q_X.unsqueeze(0), torch.matmul(wXt, st.Q_X.T.unsqueeze(0)))
                    hxy_wX = (-1.0 / st.u) * st.F1_Y.unsqueeze(0) * torch.matmul(st.Q_Y.T.unsqueeze(0), torch.matmul(wX, st.Q_Y.unsqueeze(0)))
                    dYt = (torch.matmul(st.Q_Y.T.unsqueeze(0), torch.matmul(rY, st.Q_Y.unsqueeze(0))) - hxy_wX) * st.M_SY_re_inv_diag.unsqueeze(0)
                    dY = torch.matmul(st.Q_Y.unsqueeze(0), torch.matmul(dYt, st.Q_Y.T.unsqueeze(0)))
                    hxy_dY = torch.matmul(st.Q_Y.unsqueeze(0), torch.matmul((-1.0 / st.u) * st.F1_Y.unsqueeze(0) * dYt, st.Q_Y.T.unsqueeze(0)))
                    cX = torch.matmul(st.Q_X.T.unsqueeze(0), torch.matmul(hxy_dY, st.Q_X.unsqueeze(0))) * st.H_XX_inv_diag.unsqueeze(0)
                    dX = wX - torch.matmul(st.Q_X.unsqueeze(0), torch.matmul(cX, st.Q_X.T.unsqueeze(0)))
                    DX_l.append(dX.reshape(s1 - s0, -1))
                    DY_l.append(dY.reshape(s1 - s0, -1))
                S = AX.reshape(p, -1) @ torch.cat(DX_l).T + AY.reshape(p, -1) @ torch.cat(DY_l).T
                S = 0.5 * (S + S.T) + 1e-8 * torch.eye(p, dtype=torch.float64, device=device)
                torch.cuda.synchronize()
                asm_ms = (time.perf_counter() - t0) * 1e3
                t0 = time.perf_counter()
                _ = torch.linalg.cholesky(S)
                torch.cuda.synchronize()
                chol_ms = (time.perf_counter() - t0) * 1e3
                del AX, AY, DX_l, DY_l, S
                torch.cuda.empty_cache()
                mode_str = "in_core"
            else:
                c_sz = 64
                rX = torch.randn((c_sz, d, d), dtype=torch.float64, device=device, generator=gen)
                rY = torch.randn((c_sz, d, d), dtype=torch.float64, device=device, generator=gen)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                wXt = torch.matmul(st.Q_X.T.unsqueeze(0), torch.matmul(rX, st.Q_X.unsqueeze(0))) * st.H_XX_inv_diag.unsqueeze(0)
                wX = torch.matmul(st.Q_X.unsqueeze(0), torch.matmul(wXt, st.Q_X.T.unsqueeze(0)))
                hxy_wX = (-1.0 / st.u) * st.F1_Y.unsqueeze(0) * torch.matmul(st.Q_Y.T.unsqueeze(0), torch.matmul(wX, st.Q_Y.unsqueeze(0)))
                dYt = (torch.matmul(st.Q_Y.T.unsqueeze(0), torch.matmul(rY, st.Q_Y.unsqueeze(0))) - hxy_wX) * st.M_SY_re_inv_diag.unsqueeze(0)
                dY = torch.matmul(st.Q_Y.unsqueeze(0), torch.matmul(dYt, st.Q_Y.T.unsqueeze(0)))
                hxy_dY = torch.matmul(st.Q_Y.unsqueeze(0), torch.matmul((-1.0 / st.u) * st.F1_Y.unsqueeze(0) * dYt, st.Q_Y.T.unsqueeze(0)))
                cX = torch.matmul(st.Q_X.T.unsqueeze(0), torch.matmul(hxy_dY, st.Q_X.unsqueeze(0))) * st.H_XX_inv_diag.unsqueeze(0)
                _ = wX - torch.matmul(st.Q_X.unsqueeze(0), torch.matmul(cX, st.Q_X.T.unsqueeze(0)))
                torch.cuda.synchronize()
                asm_ms = (time.perf_counter() - t0) * 1e3 * (p / c_sz)
                S_d = torch.eye(p, dtype=torch.float64, device=device) * 2.0
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = torch.linalg.cholesky(S_d)
                torch.cuda.synchronize()
                chol_ms = (time.perf_counter() - t0) * 1e3
                del rX, rY, wXt, wX, hxy_wX, dYt, dY, hxy_dY, cX, S_d
                torch.cuda.empty_cache()
                mode_str = "chunk64_extrap_gt4GB"

            # Structured rank-1 constraint assembly (O(p d^2))
            u_sp = torch.randn((p, d), dtype=torch.float64, device=device, generator=gen)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            ux = u_sp @ st.Q_X
            S_sp = torch.zeros((p, p), dtype=torch.float64, device=device)
            c_sp = min(p, 128)
            for s0 in range(0, p, c_sp):
                s1 = min(p, s0 + c_sp)
                Ub = ux[s0:s1]
                Wb = (Ub.unsqueeze(2) * Ub.unsqueeze(1)) * st.H_XX_inv_diag.unsqueeze(0)
                S_sp[s0:s1, :] = (torch.matmul(Wb, ux.T.unsqueeze(0)) * ux.T.unsqueeze(0)).sum(dim=1)
            torch.cuda.synchronize()
            r1_ms = (time.perf_counter() - t0) * 1e3
            del u_sp, ux, S_sp

            asm_recs.append({"d": d, "p": p, "dense_GB": bytes_dense / (1024**3), "mode": mode_str, "dense_asm_ms": asm_ms, "potrf_ms": chol_ms, "rank1_asm_ms": r1_ms})
            print(f"  [Asm d={d:4d} p={p:4d}] dense={bytes_dense/1e9:5.2f}GB | dense_asm={asm_ms:8.2f}ms | potrf={chol_ms:5.2f}ms | rank1_asm={r1_ms:6.2f}ms")

    return {"p03_kkt_equilibration": kkt_recs, "dual_schur_wallclock": asm_recs}


# ---------------------------------------------------------------------------
# Test 5 (P0-1): Irreducible Moat Duels (REE, Multi-Constraint QKD, Coupled QREP, Right-MLE)
#                + Explicit Fixed-Y Honest Scope Concession Confirmation
# ---------------------------------------------------------------------------


def run_test5_p01_moat_duels(device: torch.device) -> dict:
    print("\n=== TEST 5 (P0-1): Irreducible Moat Duels vs Veto-1d & Honest Fixed-Y Concession ===")
    concession_recs = []
    suite1_recs = []
    suite2_ree_recs = []
    suite3_mle_recs = []

    # 5A: Honest Scope Concession Confirmation (Fixed-Y Von Neumann -> 20-line Dual L-BFGS wins!)
    print("  -- 5A (Concession Confirmation): Fixed-Y Von Neumann Projection --")
    for d, p, seed in [(128, 64, 503), (256, 128, 505)]:
        gen = torch.Generator(device=device).manual_seed(seed)
        QY = random_unitary(d, False, device, gen)
        QX = random_unitary(d, False, device, gen)
        lY = torch.logspace(0, -3, d, dtype=torch.float64, device=device); lY = lY / lY.sum()
        log_Y = sym_part((QY * torch.log(lY).unsqueeze(0)) @ QY.T)
        lX = torch.logspace(0, -2, d, dtype=torch.float64, device=device); lX = lX / lX.sum()
        X_t = make_spd(lX, QX)
        A = torch.zeros((p, d, d), dtype=torch.float64, device=device)
        A[0] = torch.eye(d, dtype=torch.float64, device=device)
        for k in range(1, p):
            A[k] = random_hermitian(d, False, device, gen)
        b = A.reshape(p, -1) @ X_t.reshape(-1)
        r_lb = solve_fixed_y_dual_lbfgs_gpu(log_Y, A, b, tol=1e-8, max_iter=500, max_time_s=15.0)
        r_ipm = solve_fixed_y_qe_ipm_gpu(log_Y, A, b, tol=1e-8, max_outer=50)
        concession_recs.append({"case": f"fixedY_d{d}_p{p}", "Veto1d_Dual_LBFGS": r_lb, "QREP_Exact_IPM": r_ipm})
        print(f"  [Conceded Fixed-Y d={d} p={p}] Dual-LBFGS: conv={r_lb['converged']} {r_lb['wall_s']:.3f}s kkt={r_lb['kkt']:.2e} | IPM: conv={r_ipm['converged']} {r_ipm['wall_s']:.3f}s")

    # 5B: Suite 1 — Multi-Constraint QKD (p=16, 32) & General Coupled (X, Y) QREP (d=64, 128)
    print("  -- 5B (Suite 1): Multi-Constraint QKD (p=16, 32) & Coupled (X, Y) QREP --")
    for d, p, seed in [(64, 16, 512), (128, 32, 514)]:
        gen = torch.Generator(device=device).manual_seed(seed)
        bsz = [d // 2, d // 2]
        Q0 = random_unitary(d, False, device, gen)
        l0 = torch.cat([torch.linspace(1.0, 0.2, d // 4, dtype=torch.float64, device=device), torch.full((d - d // 4,), 1e-7, dtype=torch.float64, device=device)])
        l0 = l0 / l0.sum()
        rho_f = make_spd(l0, Q0)
        A = torch.zeros((p, d, d), dtype=torch.float64, device=device)
        A[0] = torch.eye(d, dtype=torch.float64, device=device)
        for k in range(1, p):
            A[k] = random_hermitian(d, False, device, gen)
        b = A.reshape(p, -1) @ rho_f.reshape(-1)
        r_ipm = solve_qkd_structured_ipm_gpu(A, b, bsz, tol=1e-8, max_outer=60, use_precond=True)
        r_v1d = solve_qkd_winick_fw_gpu(A, b, bsz, rho_f, tol=1e-8, max_iter=600, max_time_s=15.0)
        r_qics = solve_qkd_qics_cpu(A.cpu().numpy(), b.cpu().numpy(), bsz, is_complex=False, tol=1e-8) if d <= 64 else {"available": False, "note": "skipped_d128_part0"}
        r_ipm_c = {k: v for k, v in r_ipm.items() if k != "rho_opt"}
        r_qics_c = {k: v for k, v in r_qics.items() if k != "rho_opt"}
        suite1_recs.append({"case": f"QKD_d{d}_p{p}_lowrank", "QREP_GPU": r_ipm_c, "Veto1d_Winick": r_v1d, "CPU_QICS": r_qics_c})
        print(f"  [Suite1 QKD d={d} p={p}] IPM: conv={r_ipm_c['converged']} {r_ipm_c['wall_s']:.2f}s kkt={r_ipm_c['kkt']:.2e} | WinickV1d: conv={r_v1d['converged']} {r_v1d['wall_s']:.2f}s kkt={r_v1d['kkt']:.2e}")

    for d, p, seed in [(64, 20, 522)]:
        c_t, CX, CY, Aop, _, _ = make_coupled_qrep_instance(d, p, False, device, seed)
        sol_i = solve_qrep_ipm(c_t, CX, CY, Aop, tol=1e-8, max_outer=60, precond_mode="schur", k_active=0)
        sol_v = solve_coupled_qrep_firstorder_gpu(CX, CY, Aop.A_X, Aop.A_Y, Aop.b, tol=1e-8, max_iter=600, max_time_s=15.0)
        suite1_recs.append({
            "case": f"Coupled_QREP_d{d}_p{p}",
            "QREP_GPU": {"converged": sol_i.converged, "wall_s": sol_i.wall_s, "outer_iters": sol_i.outer_iters, "total_krylov": sol_i.total_krylov_iters, "p_obj": sol_i.p_obj, "kkt": max(sol_i.p_res, sol_i.d_res, sol_i.rel_gap)},
            "Veto1d_LogParam_ALM_LBFGS": sol_v,
        })
        print(f"  [Suite1 CoupledQREP d={d} p={p}] IPM: conv={sol_i.converged} {sol_i.wall_s:.2f}s kkt={max(sol_i.p_res, sol_i.d_res, sol_i.rel_gap):.2e} ({sol_i.total_krylov_iters}k) | V1d: conv={sol_v['converged']} {sol_v['wall_s']:.2f}s kkt={sol_v['kkt']:.2e}")

    # 5C: Suite 2 — Irreducible REE over PPT Cone (d=32, 64, 128)!
    print("  -- 5C (Suite 2): Irreducible Relative Entropy of Entanglement (REE, Right-Arg + PPT Cone) --")
    for dA, dB, seed in [(4, 8, 531), (8, 8, 532), (8, 16, 533)]:
        d = dA * dB
        rho0 = make_entangled_bipartite_state(dA, dB, rank=4, is_complex=False, device=device, seed=seed)
        r_ipm = solve_ree_qrep_gpu(rho0, dA, dB, tol=1e-8, max_outer=60, k_active=16, use_precond=True)
        r_v1c = solve_ree_qrep_gpu(rho0, dA, dB, tol=1e-8, max_outer=25, k_active=0, use_precond=False) if d <= 64 else {"skipped": "d128_unprec_too_slow"}
        r_v1d = solve_ree_veto1d_firstorder_gpu(rho0, dA, dB, tol=1e-8, max_iter=600, max_time_s=15.0)
        r_qics = solve_ree_qics_cpu(rho0.cpu().numpy(), dA, dB, is_complex=False, tol=1e-8) if d <= 32 else {"available": False, "note": "d>=64_qics_part0_skipped_O_d6"}
        r_ipm_c = {k: v for k, v in r_ipm.items() if k not in ("sigma_opt", "snapshots")}
        r_v1c_c = {k: v for k, v in r_v1c.items() if k not in ("sigma_opt", "snapshots")}
        r_qics_c = {k: v for k, v in r_qics.items() if k != "sigma_opt"}
        suite2_ree_recs.append({"case": f"REE_{dA}x{dB}_d{d}", "QREP_GPU_REE": r_ipm_c, "Veto1c_Unprec": r_v1c_c, "Veto1d_FISTA_DykstraPPT": r_v1d, "CPU_QICS": r_qics_c})
        print(
            f"  [Suite2 REE {dA}x{dB} d={d:3d}] QREP-GPU: conv={r_ipm_c['converged']} {r_ipm_c['wall_s']:5.2f}s "
            f"kkt={r_ipm_c['kkt']:.2e} ({r_ipm_c['outer_iters']}it/{r_ipm_c['total_krylov_iters']}k, obj={r_ipm_c['p_obj']:.6f}) | "
            f"V1d_FISTA: conv={r_v1d['converged']} {r_v1d['wall_s']:5.2f}s kkt={r_v1d['kkt']:.2e} (obj={r_v1d['p_obj']:.6f}, lb={r_v1d['d_obj_lb']:.6f})"
        )

    # 5D: Suite 3 — Irreducible Right-Argument Spectral-Box Constrained Quantum MLE (d=64, 128)!
    print("  -- 5D (Suite 3): Irreducible Right-Argument Spectral-Box Constrained Quantum MLE --")
    for d, p, seed in [(64, 24, 541), (128, 32, 542)]:
        gen = torch.Generator(device=device).manual_seed(seed)
        QS = random_unitary(d, False, device, gen)
        ls = torch.cat([torch.logspace(0, -1, d // 4, dtype=torch.float64, device=device), torch.full((d - d // 4,), 1e-4, dtype=torch.float64, device=device)])
        ls = ls / ls.sum()
        Sigma_hat = make_spd(ls, QS)
        # Non-commuting spectral box L <= Y <= U + linear constraints A(Y) = b
        QL = random_unitary(d, False, device, gen)
        L_box = make_spd(torch.linspace(0.05, 0.2, d, dtype=torch.float64, device=device) / d, QL)
        U_box = L_box + make_spd(torch.linspace(1.5, 3.0, d, dtype=torch.float64, device=device) / d, random_unitary(d, False, device, gen))
        Y_feas = sym_part(0.5 * (L_box + U_box))
        A = torch.zeros((p, d, d), dtype=torch.float64, device=device)
        A[0] = torch.eye(d, dtype=torch.float64, device=device)
        for k in range(1, p):
            A[k] = random_hermitian(d, False, device, gen)
        b = A.reshape(p, -1) @ Y_feas.reshape(-1)
        C_lin = 0.2 * random_hermitian(d, False, device, gen)

        r_ipm = solve_right_mle_qrep_gpu(Sigma_hat, C_lin, A, b, L_box, U_box, tol=1e-8, max_outer=60)
        r_v1d = solve_right_mle_veto1d_gpu(Sigma_hat, C_lin, A, b, L_box, U_box, tol=1e-8, max_iter=600, max_time_s=15.0)
        suite3_mle_recs.append({"case": f"RightMLE_Box_d{d}_p{p}", "QREP_GPU": r_ipm, "Veto1d_FISTA_ALM_Box": r_v1d})
        print(
            f"  [Suite3 RightMLE d={d:3d} p={p:2d}] QREP-GPU: conv={r_ipm['converged']} {r_ipm['wall_s']:5.2f}s "
            f"kkt={r_ipm['kkt']:.2e} ({r_ipm['outer_iters']}it/{r_ipm['total_krylov_iters']}k, obj={r_ipm['p_obj']:.6f}) | "
            f"V1d_FISTA: conv={r_v1d['converged']} {r_v1d['wall_s']:5.2f}s kkt={r_v1d['kkt']:.2e} (obj={r_v1d['p_obj']:.6f})"
        )

    return {
        "honest_concession_fixed_y": concession_recs,
        "suite1_qkd_and_coupled_qrep": suite1_recs,
        "suite2_irreducible_ree_ppt": suite2_ree_recs,
        "suite3_irreducible_right_mle_box": suite3_mle_recs,
    }


def main():
    enforce_strict_fp64()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for AR102-07 Part 0!")
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    t_all = time.perf_counter()

    print(f"=== AR102-07 (QREP-GPU) Stage-0 Part 0 (P0-1 ~ P0-4 Patched) ===")
    print(f"GPU: {gpu_name} | PyTorch: {torch.__version__} | Triton: {HAS_TRITON} | QICS: {HAS_QICS}")

    out_dir = Path(os.environ.get("AR102_OUT_DIR", "results"))
    out_dir.mkdir(parents=True, exist_ok=True)

    res1 = run_test1_thm1(device)
    res2 = run_test2_qics_parity(device)
    res3 = run_test3_p02_stress1(device)
    res4 = run_test4_p03_kkt_and_assembly(device)
    res5 = run_test5_p01_moat_duels(device)

    total_wall_s = time.perf_counter() - t_all
    report = {
        "meta": {
            "idea_id": "AR102-07",
            "stage": "part0_p0_1_to_4_patched",
            "review74_patches_applied": ["P0-1_irreducible_REE_QKD_RightMLE", "P0-2_cross_term_and_active_subspace_hybrid_ritz32", "P0-3_symmetric_equilibrated_minres_delta_rel", "P0-4_halfsum_dk_and_bfgs2608_check"],
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "has_triton": HAS_TRITON,
            "has_qics": HAS_QICS,
            "strict_fp64": True,
            "allow_tf32": False,
            "total_wall_s": total_wall_s,
            "total_gpuh": total_wall_s / 3600.0,
        },
        "test1_thm1_dk_halfsum": res1,
        "test2_qics_parity": res2,
        "test3_p02_noncomm_lowrank_hybrid": res3,
        "test4_p03_equilibrated_kkt_and_asm": res4,
        "test5_p01_irreducible_moat_duels": res5,
    }

    out_path = out_dir / "part0_qrep_checks.json"
    tmp_path = out_dir / ".part0_qrep_checks.json.tmp"
    tmp_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(out_path)
    print(f"\n=== PART 0 (P0-1~P0-4) COMPLETE in {total_wall_s:.1f}s ({total_wall_s/3600.0:.4f} GPUh) -> {out_path} ===")


if __name__ == "__main__":
    main()
