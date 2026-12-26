"""AR102-07 Stage-0a Step 2 Full 3-Seed & Ablation Runner (<= 1.80 GPUh on A100-80GB FP64).

STRICT HISTORICAL FREEZE:
  - NEVER touches results/part0_qrep_checks.json, results/stage0a_step1_killgate.json,
    or results/stage0a_step1b_bugfix_final_gate.json.
  - Writes ONLY results/stage0a_step2_full.json (atomic UTF-8 without BOM).
  - Probe seeds = [1001, 1002, 1003], strictly disjoint from holdout_seeds = [101, 202, 303] (G5).
"""

from __future__ import annotations

import json
import math
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from dk_kernels import (
    HAS_TRITON,
    dk_hvp_eigenbasis_triton,
    enforce_strict_fp64,
    stieltjes_hvp_eigenbasis,
    sym_part,
)
from run_part0 import (
    make_coupled_qrep_instance,
    make_entangled_bipartite_state,
    make_spd,
    random_hermitian,
    random_unitary,
)
from stage0a_solvers import (
    make_nondegenerate_qkd_instance,
    solve_qkd_winick_fair_gpu,
    solve_ree_veto1d_fair_gpu,
    solve_right_mle_veto1d_fixed_gpu,
)
from stage0a_step1b_solvers import (
    solve_qkd_mehrotra_fixed,
    solve_qrep_mehrotra_fixed,
    solve_ree_mehrotra_fixed,
    solve_right_mle_mehrotra_fixed,
)
from ree_mle_solvers import solve_ree_qics_cpu
from steelman_baselines import (
    HAS_QICS,
    solve_coupled_qrep_firstorder_gpu,
    solve_qkd_qics_cpu,
    solve_qrep_qics_cpu,
)

PROBE_SEEDS = [1001, 1002, 1003]
HOLDOUT_SEEDS_RESERVED = [101, 202, 303]


def _qics_qkd_capped(A: torch.Tensor, b: torch.Tensor, bsz: list[int], cap_s: float) -> dict:
    import qics

    vec = qics.vectorize
    d, p = A.shape[1], b.shape[0]
    Z_ops, off = [], 0
    for sz in bsz:
        P = np.zeros((d, d), dtype=np.float64)
        P[off : off + sz, off : off + sz] = np.eye(sz)
        Z_ops.append(P)
        off += sz
    vn = vec.vec_dim(d, iscomplex=False, compact=False)
    cv = np.zeros((1 + vn, 1), dtype=np.float64)
    cv[0, 0] = 1.0
    Am = np.zeros((p, 1 + vn), dtype=np.float64)
    Anp = A.cpu().numpy()
    for k in range(p):
        Am[k, 1:] = vec.mat_to_vec(Anp[k], compact=False)[:, 0]
    t0q = time.perf_counter()
    try:
        model = qics.Model(c=cv, A=Am, b=b.cpu().numpy().reshape(-1, 1), cones=[qics.cones.QuantKeyDist(d, Z_ops, iscomplex=False)])
        info = qics.Solver(model, tol_gap=1e-8, tol_feas=1e-8, max_time=cap_s, verbose=0).solve()
        return {
            "available": True,
            "status": str(info.get("sol_status", "")),
            "p_obj": float(info.get("p_obj", float("nan"))),
            "d_obj": float(info.get("d_obj", float("nan"))),
            "num_iter": int(info.get("num_iter", 0)),
            "wall_s": time.perf_counter() - t0q,
        }
    except Exception as e:
        return {"available": True, "status": f"ERROR:{type(e).__name__}", "wall_s": time.perf_counter() - t0q}


def _make_right_mle_instance(d: int, p: int, seed: int, device: torch.device):
    gen = torch.Generator(device=device).manual_seed(seed)
    QS = random_unitary(d, False, device, gen)
    ls = torch.cat([torch.logspace(0, -1, d // 4, dtype=torch.float64, device=device), torch.full((d - d // 4,), 1e-4, dtype=torch.float64, device=device)])
    Sigma_hat = make_spd(ls / ls.sum(), QS)
    eye_d = torch.eye(d, dtype=torch.float64, device=device)
    L_box = (0.10 / float(d)) * eye_d
    U_box = (2.50 / float(d)) * eye_d
    Yf = sym_part(0.5 * (L_box + U_box))
    A = torch.zeros((p, d, d), dtype=torch.float64, device=device)
    A[0] = eye_d
    for k in range(1, p):
        A[k] = random_hermitian(d, False, device, gen)
    b = A.reshape(p, -1) @ Yf.reshape(-1)
    C_lin = 0.2 * random_hermitian(d, False, device, gen)
    return Sigma_hat, C_lin, A, b, L_box, U_box


def run_suite1_qkd_3seed(device: torch.device, cap_s: float = 45.0) -> list[dict]:
    print("\n=== SUITE 1 (3-SEED): Non-Degenerate Multi-Basis QKD (d=64, 128) + Ablations ===")
    recs = []
    for d, p, offset in [(64, 16, 0), (128, 32, 100)]:
        for s in PROBE_SEEDS:
            inst_seed = s + offset
            A, b, bsz, _ = make_nondegenerate_qkd_instance(d, p, qber=0.04, n_blocks=4, device=device, seed=inst_seed)
            r_gpu = solve_qkd_mehrotra_fixed(A, b, bsz, tol=1e-8, max_outer=70, max_time_s=cap_s, use_precond=True, use_dual_cone_guard=True)
            r_v1c = solve_qkd_mehrotra_fixed(A, b, bsz, tol=1e-8, max_outer=70, max_time_s=cap_s, use_precond=False, use_dual_cone_guard=True)
            r_ndg = solve_qkd_mehrotra_fixed(A, b, bsz, tol=1e-8, max_outer=70, max_time_s=cap_s, use_precond=True, use_dual_cone_guard=False)
            r_v1d = solve_qkd_winick_fair_gpu(A, b, bsz, tol=1e-8, max_time_s=cap_s)
            if d == 64:
                rq = solve_qkd_qics_cpu(A.cpu().numpy(), b.cpu().numpy(), bsz, is_complex=False, tol=1e-8)
                rq_c = {k: v for k, v in rq.items() if k != "rho_opt"}
            else:
                rq_c = _qics_qkd_capped(A, b, bsz, cap_s=cap_s)
            q_obj = rq_c.get("p_obj", float("nan"))
            qics_err = abs(r_gpu["p_obj"] - q_obj) / max(1.0, abs(q_obj)) if rq_c.get("available") and math.isfinite(q_obj) else None
            ndg_err = abs(r_ndg["p_obj"] - q_obj) / max(1.0, abs(q_obj)) if rq_c.get("available") and math.isfinite(q_obj) else None
            rec = {
                "case": f"QKD_MUB_d{d}_p{p}",
                "d": d,
                "p": p,
                "seed": s,
                "inst_seed": inst_seed,
                "cap_s": cap_s,
                "QREP_GPU": r_gpu,
                "Veto1c_NoPrecond": r_v1c,
                "Ablation_NoDualConeGuard": r_ndg,
                "Veto1d_Winick_Fair": r_v1d,
                "CPU_QICS": rq_c,
                "rel_err_vs_qics": qics_err,
                "ndg_rel_err_vs_qics": ndg_err,
            }
            recs.append(rec)
            print(
                f"  [QKD d={d:3d} s={s}] GPU:{r_gpu['converged']} {r_gpu['wall_s']:5.2f}s kkt={r_gpu['kkt']:.2e} | "
                f"NoPre:{r_v1c['converged']} kkt={r_v1c['kkt']:.2e} | NoGuard:{r_ndg['converged']} dc={r_ndg['dual_cone_feasible']} kkt={r_ndg['kkt']:.2e} | "
                f"V1d:{r_v1d['kkt']:.2e} | QICS:{rq_c.get('status')} {rq_c.get('wall_s',0):.2f}s err={qics_err}"
            )
    return recs


def run_suite2_ree_3seed(device: torch.device) -> list[dict]:
    print("\n=== SUITE 2 (3-SEED): Irreducible REE over PPT Cone (d=64, 128, 256 max_outer=100) + Stieltjes64 ===")
    recs = []
    for dA, dB, offset, cap_s in [(8, 8, 200, 45.0), (8, 16, 300, 45.0), (16, 16, 400, 60.0)]:
        d = dA * dB
        for s in PROBE_SEEDS:
            inst_seed = s + offset
            rho0 = make_entangled_bipartite_state(dA, dB, rank=4, is_complex=False, device=device, seed=inst_seed)
            r_gpu = solve_ree_mehrotra_fixed(rho0, dA, dB, tol=1e-8, max_outer=100, max_time_s=cap_s, use_precond=True, use_stieltjes=False)
            r_v1c = solve_ree_mehrotra_fixed(rho0, dA, dB, tol=1e-8, max_outer=100, max_time_s=cap_s, use_precond=False, use_stieltjes=False) if d <= 128 else {"skipped": "d256_unprec"}
            r_st = solve_ree_mehrotra_fixed(rho0, dA, dB, tol=1e-8, max_outer=100, max_time_s=cap_s, use_precond=True, use_stieltjes=True) if d <= 128 else None
            r_v1d = solve_ree_veto1d_fair_gpu(rho0, dA, dB, tol=1e-8, max_time_s=cap_s)
            if d == 64 and s == PROBE_SEEDS[0]:
                rq = solve_ree_qics_cpu(rho0.cpu().numpy(), dA, dB, is_complex=False, tol=1e-8)
                rq_c = {k: v for k, v in rq.items() if k != "sigma_opt"}
            elif d == 64:
                rq_c = {"available": False, "note": "QICS_tested_on_seed1001_see_first_record"}
            else:
                rq_c = {"available": False, "note": f"QICS_O_d6_wall_at_d{d}"}
            rec = {
                "case": f"REE_{dA}x{dB}_d{d}",
                "d": d,
                "seed": s,
                "inst_seed": inst_seed,
                "cap_s": cap_s,
                "QREP_GPU": r_gpu,
                "Veto1c_NoPrecond": r_v1c,
                "Ablation_Stieltjes64": r_st,
                "Veto1d_FISTA_Fair": r_v1d,
                "CPU_QICS": rq_c,
            }
            recs.append(rec)
            st_str = f"St64:{r_st['converged']} {r_st['wall_s']:5.2f}s kkt={r_st['kkt']:.2e}" if r_st else "St64:skip"
            print(
                f"  [REE {dA:2d}x{dB:2d} d={d:3d} s={s}] GPU:{r_gpu['converged']} {r_gpu['wall_s']:5.2f}s ({r_gpu['outer_iters']}it/{r_gpu['total_krylov_iters']}k) "
                f"kkt={r_gpu['kkt']:.2e} | NoPre:{r_v1c.get('kkt','skip')} | {st_str} | V1d:{r_v1d['kkt']:.2e}"
            )
    return recs


def run_suite3_right_mle_3seed(device: torch.device, cap_s: float = 45.0) -> list[dict]:
    print("\n=== SUITE 3 (3-SEED): Irreducible Right-MLE Spectral-Box (d=64, 128) + Stieltjes64 ===")
    recs = []
    for d, p, offset in [(64, 24, 500), (128, 32, 600)]:
        for s in PROBE_SEEDS:
            inst_seed = s + offset
            Sigma_hat, C_lin, A, b, L_box, U_box = _make_right_mle_instance(d, p, inst_seed, device)
            r_gpu = solve_right_mle_mehrotra_fixed(Sigma_hat, C_lin, A, b, L_box, U_box, tol=1e-8, max_outer=70, max_time_s=cap_s, use_precond=True, use_stieltjes=False)
            r_v1c = solve_right_mle_mehrotra_fixed(Sigma_hat, C_lin, A, b, L_box, U_box, tol=1e-8, max_outer=70, max_time_s=cap_s, use_precond=False, use_stieltjes=False)
            r_st = solve_right_mle_mehrotra_fixed(Sigma_hat, C_lin, A, b, L_box, U_box, tol=1e-8, max_outer=70, max_time_s=cap_s, use_precond=True, use_stieltjes=True)
            r_v1d = solve_right_mle_veto1d_fixed_gpu(Sigma_hat, C_lin, A, b, L_box, U_box, tol=1e-8, max_time_s=cap_s)
            rec = {
                "case": f"RightMLE_Box_d{d}_p{p}",
                "d": d,
                "p": p,
                "seed": s,
                "inst_seed": inst_seed,
                "cap_s": cap_s,
                "QREP_GPU": r_gpu,
                "Veto1c_NoPrecond": r_v1c,
                "Ablation_Stieltjes64": r_st,
                "Veto1d_FISTA_ALM_Fixed": r_v1d,
            }
            recs.append(rec)
            print(
                f"  [RightMLE d={d:3d} s={s}] GPU:{r_gpu['converged']} {r_gpu['wall_s']:5.2f}s kkt={r_gpu['kkt']:.2e} | "
                f"NoPre:{r_v1c['kkt']:.2e} | St64:{r_st['converged']} {r_st['wall_s']:5.2f}s kkt={r_st['kkt']:.2e} | V1d:{r_v1d['kkt']:.2e}"
            )
    return recs


def run_suite4_coupled_qrep_boundary(device: torch.device, cap_s: float = 45.0) -> list[dict]:
    print("\n=== SUITE 4 (3-SEED HONEST BOUNDARY): General Coupled (X, Y) Non-Commuting QREP (d=64, 128) ===")
    recs = []
    for d, p, offset in [(64, 20, 700), (128, 32, 800)]:
        for s in PROBE_SEEDS:
            inst_seed = s + offset
            ct, CX, CY, Aop, _, _ = make_coupled_qrep_instance(d, p, False, device, inst_seed)
            r_gpu = solve_qrep_mehrotra_fixed(ct, CX, CY, Aop, tol=1e-8, max_outer=60, max_time_s=cap_s, precond_mode="schur", use_precond=True, use_stieltjes=False)
            r_v1c = solve_qrep_mehrotra_fixed(ct, CX, CY, Aop, tol=1e-8, max_outer=60, max_time_s=cap_s, precond_mode="schur", use_precond=False, use_stieltjes=False) if (d == 64 and s == PROBE_SEEDS[0]) else None
            r_v1d = solve_coupled_qrep_firstorder_gpu(CX, CY, Aop.A_X, Aop.A_Y, Aop.b, tol=1e-8, max_iter=2000, max_time_s=cap_s)
            if d == 64 and s == PROBE_SEEDS[0]:
                rq = solve_qrep_qics_cpu(ct, CX.cpu().numpy(), CY.cpu().numpy(), Aop.A_t.cpu().numpy(), Aop.A_X.cpu().numpy(), Aop.A_Y.cpu().numpy(), Aop.b.cpu().numpy(), is_complex=False, tol=1e-8)
                rq_c = {k: v for k, v in rq.items() if k not in ("X_opt", "Y_opt")}
            elif d == 64:
                rq_c = {"available": False, "note": "QICS_tested_on_seed1001"}
            else:
                rq_c = {"available": False, "note": "QICS_8.6GB_O_d6_wall_at_d128"}
            rec = {
                "case": f"Coupled_QREP_d{d}_p{p}",
                "d": d,
                "p": p,
                "seed": s,
                "inst_seed": inst_seed,
                "cap_s": cap_s,
                "QREP_GPU": r_gpu,
                "Veto1c_NoPrecond": r_v1c,
                "Veto1d_LogParam_Fair": r_v1d,
                "CPU_QICS": rq_c,
            }
            recs.append(rec)
            print(
                f"  [CoupledQREP d={d:3d} s={s}] GPU:{r_gpu['converged']} {r_gpu['wall_s']:5.2f}s ({r_gpu['outer_iters']}it/{r_gpu['total_krylov_iters']}k) "
                f"kkt={r_gpu['kkt']:.2e} | V1d:{r_v1d['kkt']:.2e}"
            )
    return recs


def run_stieltjes_spd_ablation_3seed(device: torch.device) -> list[dict]:
    print("\n=== ABLATION (3-SEED): Direct DK vs Stieltjes Q=64 Schur SPD Stability at u=1e-8, kappa=1e8 ===")
    d = 16
    u = 1e-8
    recs = []
    for s in PROBE_SEEDS:
        gen = torch.Generator(device=device).manual_seed(900 + s)
        Q = random_unitary(d, False, device, gen)
        lam = torch.logspace(0, -8, d, dtype=torch.float64, device=device)
        log_lam = torch.log(lam)
        X_in_Y = make_spd(torch.logspace(0, -3, d, dtype=torch.float64, device=device), random_unitary(d, False, device, gen))
        dim_sym = d * (d + 1) // 2
        basis = []
        for i in range(d):
            for j in range(i, d):
                E = torch.zeros((d, d), dtype=torch.float64, device=device)
                if i == j:
                    E[i, i] = 1.0
                else:
                    E[i, j] = E[j, i] = 1.0 / math.sqrt(2.0)
                basis.append(E)
        B_flat = torch.stack(basis).reshape(dim_sym, -1)
        H_dk = torch.zeros((dim_sym, dim_sym), dtype=torch.float64, device=device)
        H_st = torch.zeros((dim_sym, dim_sym), dtype=torch.float64, device=device)
        inv_lam_diag = torch.diag(1.0 / lam)
        for c_idx, E in enumerate(basis):
            p_term = inv_lam_diag @ E @ inv_lam_diag
            out_dk = (1.0 / u) * dk_hvp_eigenbasis_triton(X_in_Y, E, lam, log_lam) + p_term
            out_st = (1.0 / u) * stieltjes_hvp_eigenbasis(X_in_Y, E, lam, Q=64) + p_term
            H_dk[:, c_idx] = B_flat @ out_dk.reshape(-1)
            H_st[:, c_idx] = B_flat @ out_st.reshape(-1)
        lmin_dk = float(torch.linalg.eigvalsh(sym_part(H_dk))[0].item())
        lmin_st = float(torch.linalg.eigvalsh(sym_part(H_st))[0].item())
        rec = {
            "seed": s,
            "d": d,
            "kappa": 1e8,
            "u": u,
            "direct_dk_lambda_min": lmin_dk,
            "stieltjes64_lambda_min": lmin_st,
            "direct_dk_spd": bool(lmin_dk > 0.0),
            "stieltjes64_loses_spd": bool(lmin_st < 0.0),
        }
        recs.append(rec)
        print(f"  [SPD s={s}] Direct_DK lambda_min={lmin_dk:+.3e} (SPD={rec['direct_dk_spd']}) | Stieltjes64 lambda_min={lmin_st:+.3e} (loses_SPD={rec['stieltjes64_loses_spd']})")
    return recs


def _agg_group(items: list[dict], v1d_key: str) -> dict:
    n = len(items)
    gpu_conv = sum(1 for r in items if r["QREP_GPU"]["converged"])
    gpu_wd = sum(1 for r in items if r["QREP_GPU"]["weak_duality_ok"])
    v1c_items = [r["Veto1c_NoPrecond"] for r in items if isinstance(r.get("Veto1c_NoPrecond"), dict) and "converged" in r["Veto1c_NoPrecond"]]
    v1c_conv = sum(1 for x in v1c_items if x["converged"])
    v1d_conv = sum(1 for r in items if r[v1d_key]["converged"])
    gpu_walls = [r["QREP_GPU"]["wall_s"] for r in items]
    gpu_kkts = [r["QREP_GPU"]["kkt"] for r in items]
    v1d_kkts = [r[v1d_key]["kkt"] for r in items]
    out = {
        "n_seeds": n,
        "qrep_conv_count": gpu_conv,
        "qrep_conv_pct": 100.0 * gpu_conv / n,
        "qrep_wd_pct": 100.0 * gpu_wd / n,
        "qrep_wall_mean_s": statistics.mean(gpu_walls),
        "qrep_wall_std_s": statistics.stdev(gpu_walls) if n > 1 else 0.0,
        "qrep_kkt_median": statistics.median(gpu_kkts),
        "qrep_kkt_max": max(gpu_kkts),
        "v1c_conv_pct": (100.0 * v1c_conv / len(v1c_items)) if v1c_items else None,
        "v1d_conv_pct": 100.0 * v1d_conv / n,
        "v1d_kkt_median": statistics.median(v1d_kkts),
        "kkt_tightness_ratio_vs_v1d_median": statistics.median([vk / max(gk, 1e-16) for vk, gk in zip(v1d_kkts, gpu_kkts)]),
    }
    qics_walls = [r["CPU_QICS"]["wall_s"] for r in items if isinstance(r.get("CPU_QICS"), dict) and r["CPU_QICS"].get("available")]
    if qics_walls:
        out["qics_wall_mean_s"] = statistics.mean(qics_walls)
        out["speedup_vs_qics_mean"] = statistics.mean([qw / gw for qw, gw in zip(qics_walls, gpu_walls[: len(qics_walls)])])
    st_items = [r["Ablation_Stieltjes64"] for r in items if isinstance(r.get("Ablation_Stieltjes64"), dict)]
    if st_items:
        out["stieltjes64_conv_pct"] = 100.0 * sum(1 for x in st_items if x["converged"]) / len(st_items)
        out["stieltjes64_wall_mean_s"] = statistics.mean([x["wall_s"] for x in st_items])
        out["dk_vs_stieltjes64_speedup_mean"] = statistics.mean([x["wall_s"] / r["QREP_GPU"]["wall_s"] for x, r in zip(st_items, items)])
    ndg_items = [r["Ablation_NoDualConeGuard"] for r in items if isinstance(r.get("Ablation_NoDualConeGuard"), dict)]
    if ndg_items:
        out["no_dual_cone_guard_conv_pct"] = 100.0 * sum(1 for x in ndg_items if x["converged"]) / len(ndg_items)
        out["no_dual_cone_guard_feasible_pct"] = 100.0 * sum(1 for x in ndg_items if x["dual_cone_feasible"]) / len(ndg_items)
        out["no_dual_cone_guard_kkt_median"] = statistics.median([x["kkt"] for x in ndg_items])
    return out


def main():
    enforce_strict_fp64()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    t_all = time.perf_counter()

    print(f"=== AR102-07 Stage-0a Step 2 Full 3-Seed & Ablation Run on {gpu_name} (strict FP64, allow_tf32=False) ===")
    s1 = run_suite1_qkd_3seed(device, cap_s=45.0)
    s2 = run_suite2_ree_3seed(device)
    s3 = run_suite3_right_mle_3seed(device, cap_s=45.0)
    s4 = run_suite4_coupled_qrep_boundary(device, cap_s=45.0)
    spd_abl = run_stieltjes_spd_ablation_3seed(device)

    summary = {
        "QKD_d64": _agg_group([r for r in s1 if r["d"] == 64], "Veto1d_Winick_Fair"),
        "QKD_d128": _agg_group([r for r in s1 if r["d"] == 128], "Veto1d_Winick_Fair"),
        "REE_d64": _agg_group([r for r in s2 if r["d"] == 64], "Veto1d_FISTA_Fair"),
        "REE_d128": _agg_group([r for r in s2 if r["d"] == 128], "Veto1d_FISTA_Fair"),
        "REE_d256": _agg_group([r for r in s2 if r["d"] == 256], "Veto1d_FISTA_Fair"),
        "RightMLE_d64": _agg_group([r for r in s3 if r["d"] == 64], "Veto1d_FISTA_ALM_Fixed"),
        "RightMLE_d128": _agg_group([r for r in s3 if r["d"] == 128], "Veto1d_FISTA_ALM_Fixed"),
        "CoupledQREP_d64_boundary": _agg_group([r for r in s4 if r["d"] == 64], "Veto1d_LogParam_Fair"),
        "CoupledQREP_d128_boundary": _agg_group([r for r in s4 if r["d"] == 128], "Veto1d_LogParam_Fair"),
    }
    primary_items = s1 + [r for r in s2 if r["d"] in (64, 128)] + s3
    summary["primary_3suite_d64_d128_overall"] = {
        "n_runs": len(primary_items),
        "qrep_conv_pct": 100.0 * sum(1 for r in primary_items if r["QREP_GPU"]["converged"]) / len(primary_items),
        "qrep_wd_pct": 100.0 * sum(1 for r in primary_items if r["QREP_GPU"]["weak_duality_ok"]) / len(primary_items),
        "v1c_no_precond_conv_pct": 100.0 * sum(1 for r in primary_items if r["Veto1c_NoPrecond"]["converged"]) / len(primary_items),
        "v1d_fair_conv_pct": 100.0
        * sum(1 for r in primary_items if (r.get("Veto1d_Winick_Fair") or r.get("Veto1d_FISTA_Fair") or r.get("Veto1d_FISTA_ALM_Fixed"))["converged"])
        / len(primary_items),
    }
    summary["stieltjes_u1e8_spd_ablation"] = {
        "n_seeds": len(spd_abl),
        "direct_dk_spd_pct": 100.0 * sum(1 for r in spd_abl if r["direct_dk_spd"]) / len(spd_abl),
        "stieltjes64_loses_spd_pct": 100.0 * sum(1 for r in spd_abl if r["stieltjes64_loses_spd"]) / len(spd_abl),
        "direct_dk_lambda_min_median": statistics.median([r["direct_dk_lambda_min"] for r in spd_abl]),
        "stieltjes64_lambda_min_median": statistics.median([r["stieltjes64_lambda_min"] for r in spd_abl]),
    }

    wall_s = time.perf_counter() - t_all
    report = {
        "meta": {
            "idea_id": "AR102-07",
            "stage": "stage0a_step2_full_3seed",
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "has_triton": HAS_TRITON,
            "has_qics": HAS_QICS,
            "strict_fp64": True,
            "allow_tf32": False,
            "probe_seeds": PROBE_SEEDS,
            "holdout_seeds_reserved": HOLDOUT_SEEDS_RESERVED,
            "equal_wall_cap_d64_d128_s": 45.0,
            "equal_wall_cap_ree_d256_s": 60.0,
            "total_wall_s": wall_s,
            "total_gpuh": wall_s / 3600.0,
        },
        "summary": summary,
        "suite1_qkd_3seed": s1,
        "suite2_ree_3seed": s2,
        "suite3_right_mle_3seed": s3,
        "suite4_coupled_qrep_boundary_3seed": s4,
        "ablation_stieltjes_u1e8_spd_3seed": spd_abl,
    }

    out_dir = Path(os.environ.get("AR102_OUT_DIR", "results"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "stage0a_step2_full.json"
    tmp_path = out_dir / ".stage0a_step2_full.json.tmp"
    tmp_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(out_path)
    print(f"\n=== STAGE-0A STEP 2 COMPLETE in {wall_s:.1f}s ({wall_s/3600.0:.4f} GPUh) -> {out_path} ===")


if __name__ == "__main__":
    main()
