"""AR102-07 Gate-1 Round 1 -> Round 2 Targeted Rework Runner (<= 1.20 GPUh on A100-80GB FP64).

STRICT HISTORICAL FREEZE:
  - NEVER touches part0_qrep_checks.json, stage0a_step1_killgate.json,
    stage0a_step1b_bugfix_final_gate.json, or stage0a_step2_full.json.
  - Writes ONLY results/stage0a_gate1_rework.json via tier1_harness.atomic_write_json_no_bom.
  - Probe seeds = [1001, 1002, 1003], strictly disjoint from holdout_seeds = [101, 202, 303] (G5).
"""

from __future__ import annotations

import math
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
try:
    from experiments.common.tier1_harness import atomic_write_json_no_bom
except ImportError:
    from tier1_harness import atomic_write_json_no_bom

from dk_kernels import HAS_TRITON, enforce_strict_fp64
from gate1_rework_solvers import (
    make_authentic_bb84_qkd_instance,
    make_diverse_qkd_instance,
    make_nonisotropic_ree_state,
    make_real_mnist_right_mle_instance,
    probe_ree_qics_d128_subprocess,
    solve_qkd_rework,
    solve_qkd_winick_upgraded_gpu,
    solve_ree_rework,
    solve_ree_veto1d_upgraded_gpu,
    solve_right_mle_qics_cpu,
    solve_right_mle_rework,
    solve_right_mle_veto1d_upgraded_gpu,
)
from ree_mle_solvers import solve_ree_qics_cpu
from steelman_baselines import HAS_QICS, solve_qkd_qics_cpu

PROBE_SEEDS = [1001, 1002, 1003]
HOLDOUT_SEEDS_RESERVED = [101, 202, 303]


def _add_dual_metrics(rec_arm: dict | None, p_star: float) -> None:
    """Attach transparent primal_rel_err alongside certified KKT/rel_gap (A2 dual-metric rule)."""
    if not isinstance(rec_arm, dict) or "p_obj" not in rec_arm:
        return
    p_val = rec_arm.get("p_obj")
    if isinstance(p_val, (int, float)) and math.isfinite(p_val) and math.isfinite(p_star):
        rec_arm["primal_rel_err"] = abs(p_val - p_star) / max(1.0, abs(p_star))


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


def run_sec1_external_oracles(device: torch.device, data_root: Path) -> dict:
    print("\n=== SEC 1 (A1.4 + A1.2): External QICS 1.1.3 Oracle Parity (Right-MLE Box d=16,32 & Authentic BB84 QKD) ===")
    mle_oracles = []
    for d, p, seed in [(16, 8, 1001), (32, 12, 1002)]:
        S, C, A, b, L, U, prov = make_real_mnist_right_mle_instance(d, p, seed, data_root, device)
        r_gpu = solve_right_mle_rework(S, C, A, b, L, U, tol=1e-9, max_outer=80, max_time_s=45.0, precond_mode="full")
        r_qics = solve_right_mle_qics_cpu(S.cpu().numpy(), C.cpu().numpy(), A.cpu().numpy(), b.cpu().numpy(), L.cpu().numpy(), U.cpu().numpy(), tol=1e-9, max_time_s=60.0)
        rel_err = abs(r_gpu["p_obj"] - r_qics["p_obj_aligned"]) / max(1.0, abs(r_qics["p_obj_aligned"]))
        rec = {"case": f"MNIST_RightMLE_Oracle_d{d}_p{p}", "d": d, "p": p, "seed": seed, "provenance": prov, "QREP_GPU": r_gpu, "CPU_QICS": r_qics, "rel_err_vs_qics": rel_err}
        mle_oracles.append(rec)
        print(f"  [RightMLE Oracle d={d:2d}] GPU:{r_gpu['converged']} {r_gpu['wall_s']:5.2f}s obj={r_gpu['p_obj']:.9f} | QICS:{r_qics['status']} {r_qics['wall_s']:5.2f}s obj={r_qics['p_obj_aligned']:.9f} | err={rel_err:.2e}")

    bb84_oracles = []
    for n_modes, qz, qx in [(4, 0.04, 0.04), (8, 0.045, 0.035), (16, 0.04, 0.04)]:
        A, b, bsz, meta = make_authentic_bb84_qkd_instance(n_modes, qz, qx, device)
        d = meta["d"]
        r_gpu = solve_qkd_rework(A, b, bsz, tol=1e-8, max_outer=80, max_time_s=45.0, precond_mode="full")
        rq = solve_qkd_qics_cpu(A.cpu().numpy(), b.cpu().numpy(), bsz, is_complex=False, tol=1e-8)
        rq_c = {k: v for k, v in rq.items() if k != "rho_opt"}
        rel_err = abs(r_gpu["p_obj"] - rq_c["p_obj"]) / max(1.0, abs(rq_c["p_obj"])) if math.isfinite(rq_c.get("p_obj", float("nan"))) else None
        rec = {"case": f"Authentic_BB84_d{d}_m{n_modes}", "meta": meta, "QREP_GPU": r_gpu, "CPU_QICS": rq_c, "rel_err_vs_qics": rel_err}
        bb84_oracles.append(rec)
        print(f"  [BB84 d={d:2d} p={meta['p']:2d}] GPU:{r_gpu['converged']} {r_gpu['wall_s']:5.2f}s obj={r_gpu['p_obj']:.8f} kkt={r_gpu['kkt']:.2e} | QICS:{rq_c.get('status')} {rq_c.get('wall_s',0):5.2f}s obj={rq_c.get('p_obj',float('nan')):.8f} err={rel_err}")

    return {"right_mle_qics_parity": mle_oracles, "authentic_bb84_qics_parity": bb84_oracles}


def run_sec2_nonisotropic_ree(device: torch.device) -> dict:
    print("\n=== SEC 2 (A1.1 + A2 + A3): Non-Isotropic Diverse REE (fp64 d=64,128,256,512 & complex128 d=64,128) ===")
    fp64_recs = []
    # d=64, 128 (3 seeds, 45s cap), d=256 (3 seeds, 60s cap), d=512 (1 seed, 120s cap)
    specs = [
        (8, 8, PROBE_SEEDS, 45.0, 100),
        (8, 16, PROBE_SEEDS, 45.0, 100),
        (16, 16, PROBE_SEEDS, 60.0, 120),
        (16, 32, [PROBE_SEEDS[0]], 120.0, 120),
    ]
    qics_d128_probe = None
    for dA, dB, seeds, cap_s, max_out in specs:
        d = dA * dB
        for s in seeds:
            inst_seed = s + 10 * d
            rho0, smeta = make_nonisotropic_ree_state(dA, dB, inst_seed, is_complex=False, device=device)
            r_gpu = solve_ree_rework(rho0, dA, dB, tol=1e-8, max_outer=max_out, max_time_s=cap_s, precond_mode="full")
            r_ls = solve_ree_rework(rho0, dA, dB, tol=1e-8, max_outer=max_out, max_time_s=cap_s, precond_mode="dual_schur_only") if (d == 64 or (d == 128 and s == PROBE_SEEDS[0])) else None
            r_nop = solve_ree_rework(rho0, dA, dB, tol=1e-8, max_outer=max_out, max_time_s=cap_s, precond_mode="none") if (d <= 128 and s == PROBE_SEEDS[0]) else None
            r_v1d = solve_ree_veto1d_upgraded_gpu(rho0, dA, dB, tol=1e-8, max_time_s=cap_s)
            if d == 64 and s == PROBE_SEEDS[0]:
                rq = solve_ree_qics_cpu(rho0.cpu().numpy(), dA, dB, is_complex=False, tol=1e-8)
                rq_c = {k: v for k, v in rq.items() if k != "sigma_opt"}
            elif d == 128 and s == PROBE_SEEDS[0]:
                rq_c = probe_ree_qics_d128_subprocess(rho0.cpu().numpy(), dA, dB, cap_s=120.0)
                qics_d128_probe = rq_c
            else:
                rq_c = {"available": False, "note": f"QICS_tested_on_seed1001_or_OOM_at_d{d}"}

            p_star = r_gpu["p_obj"]
            for arm in (r_gpu, r_ls, r_nop, r_v1d):
                _add_dual_metrics(arm, p_star)
            rec = {
                "case": f"NonIso_REE_{dA}x{dB}_d{d}_fp64",
                "d": d,
                "seed": s,
                "inst_seed": inst_seed,
                "cap_s": cap_s,
                "state_meta": smeta,
                "QREP_GPU_Full": r_gpu,
                "Ablation_LS_Only": r_ls,
                "Ablation_NoPrecond": r_nop,
                "Veto1d_UpgradedSmoothDual": r_v1d,
                "CPU_QICS": rq_c,
            }
            fp64_recs.append(rec)
            ls_s = f"LS_only:{r_ls['converged']}({r_ls['kkt']:.2e})" if r_ls else "LS_only:skip"
            print(
                f"  [NonIso-REE fp64 d={d:3d} s={s}] obj={r_gpu['p_obj']:.6f} GPU:{r_gpu['converged']} {r_gpu['wall_s']:5.2f}s ({r_gpu['outer_iters']}it/{r_gpu['total_krylov_iters']}k, {r_gpu['peak_hbm_gb']:.3f}GB) "
                f"kkt={r_gpu['kkt']:.2e} | {ls_s} | V1d:{r_v1d['wall_s']:5.2f}s p_err={r_v1d.get('primal_rel_err',float('nan')):.2e} kkt={r_v1d['kkt']:.2e} | QICS:{rq_c.get('status','-')}"
            )

    c128_recs = []
    for dA, dB, seeds, cap_s in [(8, 8, [1001, 1002], 45.0), (8, 16, [1001], 60.0)]:
        d = dA * dB
        for s in seeds:
            inst_seed = s + 9000 + d
            rho0, smeta = make_nonisotropic_ree_state(dA, dB, inst_seed, is_complex=True, device=device)
            r_gpu = solve_ree_rework(rho0, dA, dB, tol=1e-8, max_outer=100, max_time_s=cap_s, precond_mode="full")
            r_ls = solve_ree_rework(rho0, dA, dB, tol=1e-8, max_outer=100, max_time_s=cap_s, precond_mode="dual_schur_only") if (d == 64 and s == 1001) else None
            r_v1d = solve_ree_veto1d_upgraded_gpu(rho0, dA, dB, tol=1e-8, max_time_s=cap_s)
            p_star = r_gpu["p_obj"]
            for arm in (r_gpu, r_ls, r_v1d):
                _add_dual_metrics(arm, p_star)
            rec = {
                "case": f"NonIso_REE_{dA}x{dB}_d{d}_complex128",
                "d": d,
                "seed": s,
                "inst_seed": inst_seed,
                "cap_s": cap_s,
                "state_meta": smeta,
                "QREP_GPU_Full": r_gpu,
                "Ablation_LS_Only": r_ls,
                "Veto1d_UpgradedSmoothDual": r_v1d,
            }
            c128_recs.append(rec)
            print(
                f"  [NonIso-REE c128 d={d:3d} s={s}] obj={r_gpu['p_obj']:.6f} GPU:{r_gpu['converged']} {r_gpu['wall_s']:5.2f}s ({r_gpu['outer_iters']}it/{r_gpu['total_krylov_iters']}k, {r_gpu['peak_hbm_gb']:.3f}GB) "
                f"kkt={r_gpu['kkt']:.2e} | V1d:{r_v1d['wall_s']:5.2f}s p_err={r_v1d.get('primal_rel_err',float('nan')):.2e} kkt={r_v1d['kkt']:.2e}"
            )

    return {"fp64_records": fp64_recs, "complex128_records": c128_recs, "qics_ree_d128_probe": qics_d128_probe}


def run_sec3_diverse_qkd(device: torch.device) -> list[dict]:
    print("\n=== SEC 3 (A1.2 + A2 + A3): Diverse Multi-Basis QKD (d=64, 128 3-seed + d=256 scaling + L_S-only) ===")
    recs = []
    specs = [(64, 16, PROBE_SEEDS, 45.0), (128, 32, PROBE_SEEDS, 45.0), (256, 32, [PROBE_SEEDS[0]], 90.0)]
    for d, p, seeds, cap_s in specs:
        for s in seeds:
            inst_seed = s + 50 * d
            A, b, bsz, meta = make_diverse_qkd_instance(d, p, inst_seed, device)
            r_gpu = solve_qkd_rework(A, b, bsz, tol=1e-8, max_outer=80, max_time_s=cap_s, precond_mode="full")
            r_ls = solve_qkd_rework(A, b, bsz, tol=1e-8, max_outer=80, max_time_s=cap_s, precond_mode="dual_schur_only") if d <= 128 else None
            r_nop = solve_qkd_rework(A, b, bsz, tol=1e-8, max_outer=80, max_time_s=cap_s, precond_mode="none") if (d <= 128 and s == PROBE_SEEDS[0]) else None
            r_v1d = solve_qkd_winick_upgraded_gpu(A, b, bsz, tol=1e-8, max_time_s=cap_s)
            if d == 64:
                rq = solve_qkd_qics_cpu(A.cpu().numpy(), b.cpu().numpy(), bsz, is_complex=False, tol=1e-8)
                rq_c = {k: v for k, v in rq.items() if k != "rho_opt"}
            elif d == 128 and s == PROBE_SEEDS[0]:
                rq_c = _qics_qkd_capped(A, b, bsz, cap_s=cap_s)
            else:
                rq_c = {"available": False, "note": f"QICS_tested_on_seed1001_or_OOM_at_d{d}"}

            p_star = r_gpu["p_obj"]
            for arm in (r_gpu, r_ls, r_nop, r_v1d):
                _add_dual_metrics(arm, p_star)
            q_obj = rq_c.get("p_obj", float("nan"))
            qics_err = abs(r_gpu["p_obj"] - q_obj) / max(1.0, abs(q_obj)) if rq_c.get("available") and math.isfinite(q_obj) else None
            rec = {
                "case": f"Diverse_QKD_d{d}_p{p}",
                "d": d,
                "p": p,
                "seed": s,
                "inst_seed": inst_seed,
                "cap_s": cap_s,
                "meta": meta,
                "QREP_GPU_Full": r_gpu,
                "Ablation_LS_Only": r_ls,
                "Ablation_NoPrecond": r_nop,
                "Veto1d_Winick_Upgraded": r_v1d,
                "CPU_QICS": rq_c,
                "rel_err_vs_qics": qics_err,
            }
            recs.append(rec)
            ls_s = f"LS_only:{r_ls['converged']}({r_ls['kkt']:.2e})" if r_ls else "LS_only:skip"
            print(
                f"  [Diverse-QKD d={d:3d} s={s} ez={meta['qber_z']}] obj={r_gpu['p_obj']:.6f} GPU:{r_gpu['converged']} {r_gpu['wall_s']:5.2f}s ({r_gpu['peak_hbm_gb']:.3f}GB) "
                f"kkt={r_gpu['kkt']:.2e} | {ls_s} | V1d:{r_v1d['wall_s']:5.2f}s p_err={r_v1d.get('primal_rel_err',float('nan')):.2e} kkt={r_v1d['kkt']:.2e} | QICS:{rq_c.get('status','-')} err={qics_err}"
            )
    return recs


def run_sec4_real_mnist_right_mle(device: torch.device, data_root: Path) -> list[dict]:
    print("\n=== SEC 4 (A1.3 + A2 + A3): REAL Public MNIST Empirical Covariance Right-MLE Box (d=128, 256 3-seed + d=512) ===")
    recs = []
    specs = [(128, 32, PROBE_SEEDS, 45.0, 80), (256, 32, PROBE_SEEDS, 60.0, 90), (512, 32, [PROBE_SEEDS[0]], 120.0, 90)]
    for d, p, seeds, cap_s, max_out in specs:
        for s in seeds:
            S, C, A, b, L, U, prov = make_real_mnist_right_mle_instance(d, p, s, data_root, device)
            r_gpu = solve_right_mle_rework(S, C, A, b, L, U, tol=1e-8, max_outer=max_out, max_time_s=cap_s, precond_mode="full")
            r_ls = solve_right_mle_rework(S, C, A, b, L, U, tol=1e-8, max_outer=max_out, max_time_s=cap_s, precond_mode="dual_schur_only") if (d == 128 or (d == 256 and s == PROBE_SEEDS[0])) else None
            r_nop = solve_right_mle_rework(S, C, A, b, L, U, tol=1e-8, max_outer=max_out, max_time_s=cap_s, precond_mode="none") if (d == 128 and s == PROBE_SEEDS[0]) else None
            r_v1d = solve_right_mle_veto1d_upgraded_gpu(S, C, A, b, L, U, tol=1e-8, max_time_s=cap_s)
            p_star = r_gpu["p_obj"]
            for arm in (r_gpu, r_ls, r_nop, r_v1d):
                _add_dual_metrics(arm, p_star)
            rec = {
                "case": f"Real_MNIST_RightMLE_d{d}_p{p}",
                "d": d,
                "p": p,
                "seed": s,
                "cap_s": cap_s,
                "provenance": prov,
                "QREP_GPU_Full": r_gpu,
                "Ablation_LS_Only": r_ls,
                "Ablation_NoPrecond": r_nop,
                "Veto1d_Box_Upgraded": r_v1d,
            }
            recs.append(rec)
            ls_s = f"LS_only:{r_ls['converged']}({r_ls['kkt']:.2e})" if r_ls else "LS_only:skip"
            print(
                f"  [MNIST-RightMLE d={d:3d} s={s} cls={prov['digit_classes']}] obj={r_gpu['p_obj']:.6f} GPU:{r_gpu['converged']} {r_gpu['wall_s']:5.2f}s ({r_gpu['peak_hbm_gb']:.3f}GB) "
                f"kkt={r_gpu['kkt']:.2e} | {ls_s} | V1d:{r_v1d['wall_s']:5.2f}s p_err={r_v1d.get('primal_rel_err',float('nan')):.2e} kkt={r_v1d['kkt']:.2e}"
            )
    return recs


def _agg_rework(items: list[dict], v1d_key: str) -> dict:
    n = len(items)
    gpu = [r["QREP_GPU_Full"] for r in items]
    v1d = [r[v1d_key] for r in items]
    ls_list = [r["Ablation_LS_Only"] for r in items if isinstance(r.get("Ablation_LS_Only"), dict)]
    out = {
        "n_seeds": n,
        "qrep_conv_count": sum(1 for x in gpu if x["converged"]),
        "qrep_conv_pct": 100.0 * sum(1 for x in gpu if x["converged"]) / n,
        "qrep_wd_pct": 100.0 * sum(1 for x in gpu if x["weak_duality_ok"]) / n,
        "qrep_wall_mean_s": statistics.mean([x["wall_s"] for x in gpu]),
        "qrep_kkt_median": statistics.median([x["kkt"] for x in gpu]),
        "qrep_peak_hbm_gb_max": max([x["peak_hbm_gb"] for x in gpu]),
        "p_obj_min": min([x["p_obj"] for x in gpu]),
        "p_obj_max": max([x["p_obj"] for x in gpu]),
        "p_obj_spread": max([x["p_obj"] for x in gpu]) - min([x["p_obj"] for x in gpu]),
        "v1d_conv_pct": 100.0 * sum(1 for x in v1d if x["converged"]) / n,
        "v1d_wall_mean_s": statistics.mean([x["wall_s"] for x in v1d]),
        "v1d_primal_rel_err_median": statistics.median([x["primal_rel_err"] for x in v1d]),
        "v1d_kkt_median": statistics.median([x["kkt"] for x in v1d]),
        "v1d_peak_hbm_gb_max": max([x["peak_hbm_gb"] for x in v1d]),
    }
    if ls_list:
        out["ls_only_n"] = len(ls_list)
        out["ls_only_conv_pct"] = 100.0 * sum(1 for x in ls_list if x["converged"]) / len(ls_list)
        out["ls_only_kkt_median"] = statistics.median([x["kkt"] for x in ls_list])
        out["ls_only_wall_mean_s"] = statistics.mean([x["wall_s"] for x in ls_list])
    return out


def main():
    enforce_strict_fp64()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    data_root = Path(os.environ.get("AR102_DATA_DIR", "/home/ma-user/work/qll/ar-exp/AR102-07/data"))
    t_all = time.perf_counter()

    print(f"=== AR102-07 Gate-1 Rework on {gpu_name} (strict FP64/c128, allow_tf32=False) ===")
    sec1 = run_sec1_external_oracles(device, data_root)
    sec2 = run_sec2_nonisotropic_ree(device)
    sec3 = run_sec3_diverse_qkd(device)
    sec4 = run_sec4_real_mnist_right_mle(device, data_root)

    ree_fp64 = sec2["fp64_records"]
    ree_c128 = sec2["complex128_records"]
    summary = {
        "oracle_right_mle_max_rel_err": max(r["rel_err_vs_qics"] for r in sec1["right_mle_qics_parity"]),
        "oracle_bb84_max_rel_err": max(r["rel_err_vs_qics"] for r in sec1["authentic_bb84_qics_parity"] if r["rel_err_vs_qics"] is not None),
        "NonIso_REE_fp64_d64": _agg_rework([r for r in ree_fp64 if r["d"] == 64], "Veto1d_UpgradedSmoothDual"),
        "NonIso_REE_fp64_d128": _agg_rework([r for r in ree_fp64 if r["d"] == 128], "Veto1d_UpgradedSmoothDual"),
        "NonIso_REE_fp64_d256": _agg_rework([r for r in ree_fp64 if r["d"] == 256], "Veto1d_UpgradedSmoothDual"),
        "NonIso_REE_fp64_d512": _agg_rework([r for r in ree_fp64 if r["d"] == 512], "Veto1d_UpgradedSmoothDual"),
        "NonIso_REE_c128_d64": _agg_rework([r for r in ree_c128 if r["d"] == 64], "Veto1d_UpgradedSmoothDual"),
        "NonIso_REE_c128_d128": _agg_rework([r for r in ree_c128 if r["d"] == 128], "Veto1d_UpgradedSmoothDual"),
        "Diverse_QKD_d64": _agg_rework([r for r in sec3 if r["d"] == 64], "Veto1d_Winick_Upgraded"),
        "Diverse_QKD_d128": _agg_rework([r for r in sec3 if r["d"] == 128], "Veto1d_Winick_Upgraded"),
        "Diverse_QKD_d256": _agg_rework([r for r in sec3 if r["d"] == 256], "Veto1d_Winick_Upgraded"),
        "Real_MNIST_RightMLE_d128": _agg_rework([r for r in sec4 if r["d"] == 128], "Veto1d_Box_Upgraded"),
        "Real_MNIST_RightMLE_d256": _agg_rework([r for r in sec4 if r["d"] == 256], "Veto1d_Box_Upgraded"),
        "Real_MNIST_RightMLE_d512": _agg_rework([r for r in sec4 if r["d"] == 512], "Veto1d_Box_Upgraded"),
    }

    # Overall causal isolation summary (all runs where both Full and L_S-only ran)
    causal_pairs = []
    for coll in (ree_fp64, ree_c128, sec3, sec4):
        for r in coll:
            if isinstance(r.get("Ablation_LS_Only"), dict):
                causal_pairs.append((r["QREP_GPU_Full"], r["Ablation_LS_Only"]))
    summary["causal_isolation_M_inv_over_LS_only"] = {
        "n_paired_runs": len(causal_pairs),
        "full_M_inv_plus_LS_conv_pct": 100.0 * sum(1 for f, _ in causal_pairs if f["converged"]) / max(len(causal_pairs), 1),
        "LS_only_no_M_inv_conv_pct": 100.0 * sum(1 for _, l in causal_pairs if l["converged"]) / max(len(causal_pairs), 1),
        "full_kkt_median": statistics.median([f["kkt"] for f, _ in causal_pairs]) if causal_pairs else None,
        "LS_only_kkt_median": statistics.median([l["kkt"] for _, l in causal_pairs]) if causal_pairs else None,
    }

    wall_s = time.perf_counter() - t_all
    report = {
        "meta": {
            "idea_id": "AR102-07",
            "stage": "stage0a_gate1_rework",
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "has_triton": HAS_TRITON,
            "has_qics": HAS_QICS,
            "strict_fp64_complex128": True,
            "allow_tf32": False,
            "probe_seeds": PROBE_SEEDS,
            "holdout_seeds_reserved": HOLDOUT_SEEDS_RESERVED,
            "total_wall_s": wall_s,
            "total_gpuh": wall_s / 3600.0,
        },
        "summary": summary,
        "sec1_external_oracles": sec1,
        "sec2_nonisotropic_ree": sec2,
        "sec3_diverse_qkd": sec3,
        "sec4_real_mnist_right_mle": sec4,
    }

    out_dir = Path(os.environ.get("AR102_OUT_DIR", "results"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "stage0a_gate1_rework.json"
    atomic_write_json_no_bom(out_path, report)
    print(f"\n=== GATE-1 REWORK COMPLETE in {wall_s:.1f}s ({wall_s/3600.0:.4f} GPUh) -> {out_path} ===")


if __name__ == "__main__":
    main()
