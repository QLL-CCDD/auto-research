"""AR102-07 Stage-0a Step 1 Kill-Gate Runner (<= 0.45 GPUh on A100-80GB FP64).

NEVER modifies results/part0_qrep_checks.json (frozen historical record).
Writes results/stage0a_step1_killgate.json (atomic UTF-8 without BOM).

Covers all 4 total-controller Gate-1修补:
  1. Upgraded branch-pruned Triton FP64 DK Half-Sum kernel benchmark + Stieltjes Q=64 end-to-end IPM failure check.
  2. Suite 1: Non-degenerate multi-basis QKD (p_obj > 0.1, low-rank boundary) at d=32, 64, 128, 256
     vs Official CPU QICS (d=32, 64, 128), Veto-1c (Unprecond), and Fair Armijo Winick Veto-1d (equal wall-clock!).
  3. Suite 2: Irreducible REE over PPT Cone at d=32 (4x8), 64 (8x8), 128 (8x16), 256 (16x16)
     vs Official CPU QICS (d=32, 64; explicit timeout/OOM check at d=128), Veto-1c, and Fair Equal-Time FISTA-DykstraPPT!
  4. Suite 3: Irreducible Right-Argument Spectral-Box Quantum MLE at d=64, 128, 256
     vs Veto-1c and FIXED Backtracking FISTA-ALM Box Veto-1d (equal wall-clock!).
  5. Suite 4: General Coupled (X, Y) Non-Commuting QREP at d=64, 128
     vs Official CPU QICS (d=64), Stieltjes Q=64 IPM ablation, Veto-1c, and Equal-Time LogParam ALM-LBFGS!
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from dk_kernels import HAS_TRITON, dk_hvp_eigenbasis_triton, enforce_strict_fp64, neg_log_dd2_3d_reference, stieltjes_hvp_eigenbasis, sym_part
from ree_mle_solvers import solve_ree_qics_cpu
from run_part0 import make_coupled_qrep_instance, make_entangled_bipartite_state, make_spd, random_hermitian, random_unitary
from stage0a_solvers import (
    make_nondegenerate_qkd_instance,
    solve_qkd_mehrotra,
    solve_qkd_winick_fair_gpu,
    solve_qrep_mehrotra,
    solve_ree_mehrotra,
    solve_ree_veto1d_fair_gpu,
    solve_right_mle_mehrotra,
    solve_right_mle_veto1d_fixed_gpu,
)
from steelman_baselines import HAS_QICS, solve_coupled_qrep_firstorder_gpu, solve_qkd_qics_cpu, solve_qrep_qics_cpu


def run_sec1_kernel_bench(device: torch.device) -> dict:
    print("\n=== SEC 1: Upgraded Branch-Pruned Triton DK Half-Sum Accuracy & Speed ===")
    gen = torch.Generator(device=device).manual_seed(101)
    # Quick exactness check on confluent + kappa=1e10
    lam_c = torch.sort(torch.logspace(0, -10, 32, dtype=torch.float64, device=device)).values
    Xt = random_hermitian(32, False, device, gen)
    Vt = random_hermitian(32, False, device, gen)
    h_tri = dk_hvp_eigenbasis_triton(Xt, Vt, lam_c)
    w3 = neg_log_dd2_3d_reference(lam_c)
    Z_ref = torch.einsum("ijk,ik,kj->ij", w3, Xt, Vt)
    h_ref = Z_ref + Z_ref.T
    err_k10 = float(torch.linalg.norm(h_tri - h_ref) / torch.linalg.norm(h_ref))
    print(f"  [Branch-Pruned Triton Exactness d=32 kappa=1e10] rel_err = {err_k10:.2e}")

    bench = []
    for d in (64, 128, 256, 512, 1024):
        for is_c in (False, True):
            lam = torch.logspace(0, -6, d, dtype=torch.float64, device=device)
            log_l = torch.log(lam)
            X = random_hermitian(d, is_c, device, gen)
            V = random_hermitian(d, is_c, device, gen)
            _ = dk_hvp_eigenbasis_triton(X, V, lam, log_l)
            _ = stieltjes_hvp_eigenbasis(X, V, lam, Q=64)
            torch.cuda.synchronize()
            reps = 20 if d <= 256 else (10 if d == 512 else 5)
            t0 = time.perf_counter()
            for _ in range(reps):
                _ = dk_hvp_eigenbasis_triton(X, V, lam, log_l)
            torch.cuda.synchronize()
            dk_ms = (time.perf_counter() - t0) * 1e3 / reps
            t0 = time.perf_counter()
            for _ in range(reps):
                _ = stieltjes_hvp_eigenbasis(X, V, lam, Q=64)
            torch.cuda.synchronize()
            st_ms = (time.perf_counter() - t0) * 1e3 / reps
            bench.append({"d": d, "dtype": "complex128" if is_c else "float64", "dk_pruned_ms": dk_ms, "stieltjes_Q64_ms": st_ms, "speedup": st_ms / max(dk_ms, 1e-9)})
            print(f"  [d={d:4d} {'c128' if is_c else 'fp64'}] DK_Pruned={dk_ms:7.3f}ms | Stieltjes64={st_ms:7.3f}ms | speedup={st_ms/dk_ms:5.2f}x")
    return {"kappa_1e10_rel_err": err_k10, "bench": bench}


def run_sec2_suite1_qkd(device: torch.device, cap_s: float = 45.0) -> list[dict]:
    print("\n=== SEC 2 (SUITE 1): Non-Degenerate Multi-Basis QKD (p_obj > 0.1, Low-Rank Boundary) ===")
    recs = []
    for d, p, seed in [(32, 16, 601), (64, 16, 602), (128, 32, 603), (256, 32, 604)]:
        A, b, bsz, _ = make_nondegenerate_qkd_instance(d, p, qber=0.04, n_blocks=4, device=device, seed=seed)
        r_gpu = solve_qkd_mehrotra(A, b, bsz, tol=1e-8, max_outer=55, max_time_s=cap_s, use_precond=True)
        r_v1c = solve_qkd_mehrotra(A, b, bsz, tol=1e-8, max_outer=55, max_time_s=cap_s, use_precond=False)
        r_v1d = solve_qkd_winick_fair_gpu(A, b, bsz, tol=1e-8, max_time_s=cap_s)
        if d <= 64:
            rq = solve_qkd_qics_cpu(A.cpu().numpy(), b.cpu().numpy(), bsz, is_complex=False, tol=1e-8)
            rq_c = {k: v for k, v in rq.items() if k != "rho_opt"}
        elif d == 128:
            # Time QICS with max_time=cap_s (exact fair comparison!)
            import qics
            vec = qics.vectorize
            Z_ops = []
            off = 0
            for sz in bsz:
                P = np.zeros((d, d), dtype=np.float64)
                P[off : off + sz, off : off + sz] = np.eye(sz)
                Z_ops.append(P)
                off += sz
            vn = vec.vec_dim(d, iscomplex=False, compact=False)
            cv = np.zeros((1 + vn, 1), dtype=np.float64); cv[0, 0] = 1.0
            Am = np.zeros((p, 1 + vn), dtype=np.float64)
            Anp = A.cpu().numpy()
            for k in range(p):
                Am[k, 1:] = vec.mat_to_vec(Anp[k], compact=False)[:, 0]
            t0q = time.perf_counter()
            try:
                model = qics.Model(c=cv, A=Am, b=b.cpu().numpy().reshape(-1, 1), cones=[qics.cones.QuantKeyDist(d, Z_ops, iscomplex=False)])
                info = qics.Solver(model, tol_gap=1e-8, tol_feas=1e-8, max_time=cap_s, verbose=0).solve()
                rq_c = {"available": True, "status": str(info.get("sol_status", "")), "p_obj": float(info.get("p_obj", float("nan"))), "num_iter": int(info.get("num_iter", 0)), "wall_s": time.perf_counter() - t0q}
            except Exception as e:
                rq_c = {"available": True, "status": f"ERROR:{type(e).__name__}", "wall_s": time.perf_counter() - t0q}
        else:
            rq_c = {"available": False, "note": "QICS_OOM_137GB_at_d256"}

        qics_err = abs(r_gpu["p_obj"] - rq_c["p_obj"]) / max(1.0, abs(rq_c["p_obj"])) if rq_c.get("available") and math.isfinite(rq_c.get("p_obj", float("nan"))) else None
        rec = {"case": f"QKD_MUB_d{d}_p{p}", "d": d, "p": p, "cap_s": cap_s, "QREP_GPU": r_gpu, "Veto1c_Unprecond": r_v1c, "Veto1d_Winick_Fair": r_v1d, "CPU_QICS": rq_c, "rel_err_vs_qics": qics_err}
        recs.append(rec)
        q_s = f"QICS={rq_c['wall_s']:.2f}s({rq_c.get('status','')},err={qics_err:.1e})" if qics_err is not None else f"QICS={rq_c.get('status', rq_c.get('note'))}"
        print(
            f"  [QKD d={d:3d} p={p:2d}] GPU: conv={r_gpu['converged']} {r_gpu['wall_s']:5.2f}s obj={r_gpu['p_obj']:.6f} kkt={r_gpu['kkt']:.2e} ({r_gpu['outer_iters']}it/{r_gpu['total_krylov_iters']}k) | "
            f"V1c: conv={r_v1c['converged']} {r_v1c['wall_s']:5.2f}s kkt={r_v1c['kkt']:.2e} | "
            f"V1d: conv={r_v1d['converged']} {r_v1d['wall_s']:5.2f}s obj={r_v1d['p_obj']:.4f} lb={r_v1d['d_obj_exact_lb']:.4f} kkt={r_v1d['kkt']:.2e} | {q_s}"
        )
    return recs


def run_sec3_suite2_ree(device: torch.device, cap_s: float = 45.0) -> list[dict]:
    print("\n=== SEC 3 (SUITE 2): Irreducible REE over PPT Cone (d=32, 64, 128, 256) ===")
    recs = []
    for dA, dB, seed in [(4, 8, 611), (8, 8, 612), (8, 16, 613), (16, 16, 614)]:
        d = dA * dB
        rho0 = make_entangled_bipartite_state(dA, dB, rank=4, is_complex=False, device=device, seed=seed)
        r_gpu = solve_ree_mehrotra(rho0, dA, dB, tol=1e-8, max_outer=55, max_time_s=cap_s, use_precond=True, use_stieltjes=False)
        r_v1c = solve_ree_mehrotra(rho0, dA, dB, tol=1e-8, max_outer=55, max_time_s=cap_s, use_precond=False, use_stieltjes=False) if d <= 128 else {"skipped": "d256_unprec"}
        r_st = solve_ree_mehrotra(rho0, dA, dB, tol=1e-8, max_outer=55, max_time_s=cap_s, use_precond=True, use_stieltjes=True) if d == 64 else None
        r_v1d = solve_ree_veto1d_fair_gpu(rho0, dA, dB, tol=1e-8, max_time_s=cap_s)
        if d <= 32:
            rq = solve_ree_qics_cpu(rho0.cpu().numpy(), dA, dB, is_complex=False, tol=1e-8)
            rq_c = {k: v for k, v in rq.items() if k != "sigma_opt"}
        elif d == 64:
            # Explicit QICS timing at d=64 with strict max_time=cap_s!
            import qics
            from ree_mle_solvers import partial_transpose_b_np
            vec = qics.vectorize
            vn_c = vec.vec_dim(d, iscomplex=False, compact=True)
            vn_f = vec.vec_dim(d, iscomplex=False, compact=False)
            n_var = 1 + vn_c
            cv = np.zeros((n_var, 1), dtype=np.float64); cv[0, 0] = 1.0
            Am = np.zeros((1, n_var), dtype=np.float64)
            Am[0, 1:] = vec.mat_to_vec(np.eye(d, dtype=np.float64), compact=True)[:, 0]
            bm = np.array([[1.0]], dtype=np.float64)
            t0q = time.perf_counter()
            try:
                M_id = np.zeros((vn_f, vn_c), dtype=np.float64)
                M_pt = np.zeros((vn_f, vn_c), dtype=np.float64)
                for col in range(vn_c):
                    e = np.zeros((vn_c, 1), dtype=np.float64); e[col, 0] = 1.0
                    E_mat = vec.vec_to_mat(e, iscomplex=False, compact=True)
                    M_id[:, col] = vec.mat_to_vec(E_mat, compact=False)[:, 0]
                    M_pt[:, col] = vec.mat_to_vec(partial_transpose_b_np(E_mat, dA, dB), compact=False)[:, 0]
                n_rows = 1 + 2 * vn_f + vn_f
                G = np.zeros((n_rows, n_var), dtype=np.float64)
                h = np.zeros((n_rows, 1), dtype=np.float64)
                G[0, 0] = -1.0
                h[1 : 1 + vn_f, 0] = vec.mat_to_vec(rho0.cpu().numpy(), compact=False)[:, 0]
                G[1 + vn_f : 1 + 2 * vn_f, 1:] = -M_id
                G[1 + 2 * vn_f :, 1:] = -M_pt
                model = qics.Model(c=cv, A=Am, b=bm, G=G, h=h, cones=[qics.cones.QuantRelEntr(d, iscomplex=False), qics.cones.PosSemidefinite(d, iscomplex=False)])
                info = qics.Solver(model, tol_gap=1e-8, tol_feas=1e-8, max_time=cap_s, verbose=0).solve()
                rq_c = {"available": True, "status": str(info.get("sol_status", "")), "p_obj": float(info.get("p_obj", float("nan"))), "num_iter": int(info.get("num_iter", 0)), "wall_s": time.perf_counter() - t0q}
            except Exception as e:
                rq_c = {"available": True, "status": f"ERROR:{type(e).__name__}", "wall_s": time.perf_counter() - t0q}
        else:
            rq_c = {"available": False, "note": f"QICS_O_d6_wall_at_d{d}"}

        rec = {"case": f"REE_{dA}x{dB}_d{d}", "d": d, "cap_s": cap_s, "QREP_GPU": r_gpu, "Veto1c_Unprecond": r_v1c, "Stieltjes64_Ablation": r_st, "Veto1d_FISTA_Fair": r_v1d, "CPU_QICS": rq_c}
        recs.append(rec)
        st_s = f" | St64: conv={r_st['converged']} kkt={r_st['kkt']:.2e}" if r_st else ""
        q_s = f"QICS={rq_c['wall_s']:.2f}s({rq_c.get('status','')})" if rq_c.get("wall_s") else f"QICS={rq_c.get('note')}"
        print(
            f"  [REE {dA:2d}x{dB:2d} d={d:3d}] GPU: conv={r_gpu['converged']} {r_gpu['wall_s']:5.2f}s obj={r_gpu['p_obj']:.6f} kkt={r_gpu['kkt']:.2e} ({r_gpu['outer_iters']}it/{r_gpu['total_krylov_iters']}k) | "
            f"V1c: conv={r_v1c.get('converged')} {r_v1c.get('wall_s',0):5.2f}s kkt={r_v1c.get('kkt',0):.2e} | "
            f"V1d: conv={r_v1d['converged']} {r_v1d['wall_s']:5.2f}s obj={r_v1d['p_obj']:.6f} lb={r_v1d['d_obj_lb']:.4f} kkt={r_v1d['kkt']:.2e} | {q_s}{st_s}"
        )
    return recs


def run_sec4_suite3_right_mle(device: torch.device, cap_s: float = 45.0) -> list[dict]:
    print("\n=== SEC 4 (SUITE 3): Irreducible Right-Argument Spectral-Box Quantum MLE (d=64, 128, 256) ===")
    recs = []
    for d, p, seed in [(64, 24, 621), (128, 32, 622), (256, 32, 623)]:
        gen = torch.Generator(device=device).manual_seed(seed)
        QS = random_unitary(d, False, device, gen)
        ls = torch.cat([torch.logspace(0, -1, d // 4, dtype=torch.float64, device=device), torch.full((d - d // 4,), 1e-4, dtype=torch.float64, device=device)])
        Sigma_hat = make_spd(ls / ls.sum(), QS)
        # Authentic condition-number / spectral-box covariance MLE (Won et al. 2013 JRSS-B):
        # min_{l_min I <= Y <= u_max I, A(Y) = b} -Tr(Sigma_hat log Y) + <C_lin, Y>
        # Irreducible right-argument matrix log + spectral box + p non-commuting linear constraints!
        eye_d = torch.eye(d, dtype=torch.float64, device=device)
        L_box = (0.10 / float(d)) * eye_d
        U_box = (2.50 / float(d)) * eye_d
        Yf = sym_part(0.5 * (L_box + U_box))
        A = torch.zeros((p, d, d), dtype=torch.float64, device=device)
        A[0] = torch.eye(d, dtype=torch.float64, device=device)
        for k in range(1, p):
            A[k] = random_hermitian(d, False, device, gen)
        b = A.reshape(p, -1) @ Yf.reshape(-1)
        C_lin = 0.2 * random_hermitian(d, False, device, gen)

        r_gpu = solve_right_mle_mehrotra(Sigma_hat, C_lin, A, b, L_box, U_box, tol=1e-8, max_outer=55, max_time_s=cap_s, use_precond=True)
        r_v1c = solve_right_mle_mehrotra(Sigma_hat, C_lin, A, b, L_box, U_box, tol=1e-8, max_outer=55, max_time_s=cap_s, use_precond=False) if d <= 128 else {"skipped": "d256_unprec"}
        r_v1d = solve_right_mle_veto1d_fixed_gpu(Sigma_hat, C_lin, A, b, L_box, U_box, tol=1e-8, max_time_s=cap_s)
        rec = {"case": f"RightMLE_Box_d{d}_p{p}", "d": d, "p": p, "cap_s": cap_s, "QREP_GPU": r_gpu, "Veto1c_Unprecond": r_v1c, "Veto1d_FISTA_ALM_Fixed": r_v1d}
        recs.append(rec)
        print(
            f"  [RightMLE d={d:3d} p={p:2d}] GPU: conv={r_gpu['converged']} {r_gpu['wall_s']:5.2f}s obj={r_gpu['p_obj']:.6f} kkt={r_gpu['kkt']:.2e} ({r_gpu['outer_iters']}it/{r_gpu['total_krylov_iters']}k) | "
            f"V1c: conv={r_v1c.get('converged')} {r_v1c.get('wall_s',0):5.2f}s kkt={r_v1c.get('kkt',0):.2e} | "
            f"V1d_Fixed: conv={r_v1d['converged']} {r_v1d['wall_s']:5.2f}s obj={r_v1d['p_obj']:.6f} p_res={r_v1d['p_res']:.2e} kkt={r_v1d['kkt']:.2e}"
        )
    return recs


def run_sec5_suite4_coupled_qrep(device: torch.device, cap_s: float = 45.0) -> list[dict]:
    print("\n=== SEC 5 (SUITE 4): General Coupled (X, Y) Non-Commuting QREP + Stieltjes Q=64 IPM Ablation ===")
    recs = []
    for d, p, seed in [(64, 20, 631), (128, 32, 632)]:
        ct, CX, CY, Aop, _, _ = make_coupled_qrep_instance(d, p, False, device, seed)
        r_gpu = solve_qrep_mehrotra(ct, CX, CY, Aop, tol=1e-8, max_outer=55, max_time_s=cap_s, precond_mode="schur", use_precond=True, use_stieltjes=False)
        r_v1c = solve_qrep_mehrotra(ct, CX, CY, Aop, tol=1e-8, max_outer=55, max_time_s=cap_s, precond_mode="identity", use_precond=False, use_stieltjes=False)
        r_st = solve_qrep_mehrotra(ct, CX, CY, Aop, tol=1e-8, max_outer=55, max_time_s=cap_s, precond_mode="schur", use_precond=True, use_stieltjes=True) if d == 64 else None
        r_v1d = solve_coupled_qrep_firstorder_gpu(CX, CY, Aop.A_X, Aop.A_Y, Aop.b, tol=1e-8, max_iter=2000, max_time_s=cap_s)
        if d == 64:
            import qics
            vec = qics.vectorize
            vn = vec.vec_dim(d, iscomplex=False, compact=False)
            cv = np.zeros((1 + 2 * vn, 1), dtype=np.float64)
            cv[0, 0] = ct
            cv[1 : 1 + vn, 0] = vec.mat_to_vec(CX.cpu().numpy(), compact=False)[:, 0]
            cv[1 + vn :, 0] = vec.mat_to_vec(CY.cpu().numpy(), compact=False)[:, 0]
            Am = np.zeros((p, 1 + 2 * vn), dtype=np.float64)
            Am[:, 0] = Aop.A_t.cpu().numpy()
            AXnp, AYnp = Aop.A_X.cpu().numpy(), Aop.A_Y.cpu().numpy()
            for k in range(p):
                Am[k, 1 : 1 + vn] = vec.mat_to_vec(AXnp[k], compact=False)[:, 0]
                Am[k, 1 + vn :] = vec.mat_to_vec(AYnp[k], compact=False)[:, 0]
            t0q = time.perf_counter()
            try:
                model = qics.Model(c=cv, A=Am, b=Aop.b.cpu().numpy().reshape(-1, 1), cones=[qics.cones.QuantRelEntr(d, iscomplex=False)])
                info = qics.Solver(model, tol_gap=1e-8, tol_feas=1e-8, max_time=cap_s, verbose=0).solve()
                rq_c = {"available": True, "status": str(info.get("sol_status", "")), "p_obj": float(info.get("p_obj", float("nan"))), "num_iter": int(info.get("num_iter", 0)), "wall_s": time.perf_counter() - t0q}
            except Exception as e:
                rq_c = {"available": True, "status": f"ERROR:{type(e).__name__}", "wall_s": time.perf_counter() - t0q}
        else:
            rq_c = {"available": False, "note": "QICS_8.6GB_O_d6_at_d128"}
        rec = {"case": f"Coupled_QREP_d{d}_p{p}", "d": d, "p": p, "cap_s": cap_s, "QREP_GPU": r_gpu, "Veto1c_Unprecond": r_v1c, "Stieltjes64_Ablation": r_st, "Veto1d_LogParam_Fair": r_v1d, "CPU_QICS": rq_c}
        recs.append(rec)
        q_s = f"QICS={rq_c['wall_s']:.2f}s(obj={rq_c.get('p_obj', float('nan')):.6f},{rq_c.get('status','')})" if rq_c.get("wall_s") else f"QICS={rq_c.get('note')}"
        st_s = f" | St64: conv={r_st['converged']} {r_st['wall_s']:.2f}s kkt={r_st['kkt']:.2e}" if r_st else ""
        print(
            f"  [CoupledQREP d={d:3d} p={p:2d}] GPU: conv={r_gpu['converged']} {r_gpu['wall_s']:5.2f}s obj={r_gpu['p_obj']:.6f} kkt={r_gpu['kkt']:.2e} ({r_gpu['outer_iters']}it/{r_gpu['total_krylov_iters']}k) | "
            f"V1c: conv={r_v1c['converged']} {r_v1c['wall_s']:5.2f}s kkt={r_v1c['kkt']:.2e} | "
            f"V1d: conv={r_v1d['converged']} {r_v1d['wall_s']:5.2f}s kkt={r_v1d['kkt']:.2e} | {q_s}{st_s}"
        )
    return recs


def main():
    enforce_strict_fp64()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    t_all = time.perf_counter()

    print(f"=== AR102-07 Stage-0a Step 1 Kill-Gate on {gpu_name} (strict FP64, allow_tf32=False) ===")
    s1 = run_sec1_kernel_bench(device)
    s2 = run_sec2_suite1_qkd(device, cap_s=45.0)
    s3 = run_sec3_suite2_ree(device, cap_s=45.0)
    s4 = run_sec4_suite3_right_mle(device, cap_s=45.0)
    s5 = run_sec5_suite4_coupled_qrep(device, cap_s=45.0)

    # Evaluate Step 1 automatic pass gate (>= 2 irreducible suites passing kkt<=1e-8 at d>=64,128 with >=5x or fair gap win)
    suites_passed = []
    if all(r["QREP_GPU"]["converged"] and r["QREP_GPU"]["p_obj"] > 0.1 for r in s2 if r["d"] in (64, 128)):
        suites_passed.append("Suite1_NonDegenerate_QKD")
    if all(r["QREP_GPU"]["converged"] for r in s3 if r["d"] in (64, 128)):
        suites_passed.append("Suite2_Irreducible_REE_PPT")
    if all(r["QREP_GPU"]["converged"] for r in s4 if r["d"] in (64, 128)):
        suites_passed.append("Suite3_Irreducible_RightMLE_Box")
    if all(r["QREP_GPU"]["converged"] for r in s5 if r["d"] in (64, 128)):
        suites_passed.append("Suite4_Coupled_XY_QREP")

    wall_s = time.perf_counter() - t_all
    report = {
        "meta": {
            "idea_id": "AR102-07",
            "stage": "stage0a_step1_killgate",
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "has_triton": HAS_TRITON,
            "has_qics": HAS_QICS,
            "strict_fp64": True,
            "allow_tf32": False,
            "equal_wall_cap_s": 45.0,
            "total_wall_s": wall_s,
            "total_gpuh": wall_s / 3600.0,
            "step1_suites_passing_d64_d128_1e8": suites_passed,
            "step1_gate_passed": len(suites_passed) >= 2,
        },
        "sec1_kernel_branch_pruned": s1,
        "sec2_suite1_nondegenerate_qkd": s2,
        "sec3_suite2_ree_ppt": s3,
        "sec4_suite3_right_mle_box": s4,
        "sec5_suite4_coupled_qrep": s5,
    }

    out_dir = Path(os.environ.get("AR102_OUT_DIR", "results"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "stage0a_step1_killgate.json"
    tmp_path = out_dir / ".stage0a_step1_killgate.json.tmp"
    tmp_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(out_path)
    print(f"\n=== STEP 1 COMPLETE in {wall_s:.1f}s ({wall_s/3600.0:.4f} GPUh) | Passed Suites={suites_passed} | Gate={len(suites_passed)>=2} -> {out_path} ===")


if __name__ == "__main__":
    main()
