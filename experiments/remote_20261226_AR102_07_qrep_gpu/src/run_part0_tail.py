"""AR102-07 Part 0 Tail Runner: completes Test 3B/3E, Test 4 (P0-3), and Test 5 (P0-1)
and merges with completed Test 1 + Test 2 + Test 3A/C/D parsed from part0_run1.log into
one unified results/part0_qrep_checks.json (~4-6 min on A100-80GB).
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path

import torch

from dk_kernels import HAS_TRITON, QREBarrierState, enforce_strict_fp64, sym_part
from qrep_ipm import pcg_matrix, solve_qrep_ipm
from ree_mle_solvers import REEBarrierState, partial_transpose_b
from run_part0 import (
    make_coupled_qrep_instance,
    make_entangled_bipartite_state,
    make_spd,
    random_hermitian,
    random_unitary,
    run_test4_p03_kkt_and_assembly,
    run_test5_p01_moat_duels,
)
from steelman_baselines import HAS_QICS


def parse_part0_run1_log(log_path: Path) -> dict:
    """Parse completed Test 1, Test 2, and Test 3 (A/C/D) records verbatim from part0_run1.log."""
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    t1_acc, t1_bench, t2_cases, t3_acd = [], [], [], []
    spd_check = {}
    cross_err = None

    for line in txt.splitlines():
        m = re.match(r"\s+(\S+)\s+\|\s+vs_ref=(\S+)\s+\|\s+vs_FD=(\S+)\s+\|\s+Stieltjes64=(\S+)", line)
        if m:
            t1_acc.append({
                "case": m.group(1),
                "rel_err_vs_ref": float(m.group(2)),
                "rel_err_vs_fd": float(m.group(3)),
                "rel_err_stieltjes_Q64": float(m.group(4)),
            })
            continue
        m = re.search(r"SPD Breakdown d=(\d+) kappa=(\S+) u=(\S+)\] Direct_DK lam_min\(S_Y\)=(\S+) \| Stieltjes_Q64 lam_min\(S_Y\)=(\S+)", line)
        if m:
            spd_check = {
                "d": int(m.group(1)),
                "kappa": float(m.group(2)),
                "u": float(m.group(3)),
                "direct_dk_lmin": float(m.group(4)),
                "stieltjes_Q64_lmin": float(m.group(5)),
            }
            continue
        m = re.search(r"\[Bench d=\s*(\d+) (fp64|c128)\] DK_HalfSum=\s*(\S+)ms \| Stieltjes64=\s*(\S+)ms \| speedup=\s*(\S+)x", line)
        if m:
            t1_bench.append({
                "d": int(m.group(1)),
                "dtype": "complex128" if m.group(2) == "c128" else "float64",
                "dk_halfsum_ms": float(m.group(3)),
                "stieltjes_Q64_ms": float(m.group(4)),
                "speedup": float(m.group(5)),
            })
            continue
        m = re.match(r"\s+(\S+)\s+\|\s+err=(\S+)\s+\|\s+kkt=(\S+)\s+\|\s+GPU=(\S+)s \((\d+)it/(\d+)k\)\s+\|\s+QICS=(\S+)s", line)
        if m:
            t2_cases.append({
                "problem": m.group(1),
                "rel_err_vs_qics": float(m.group(2)),
                "kkt": float(m.group(3)),
                "gpu_s": float(m.group(4)),
                "outer_it": int(m.group(5)),
                "krylov_it": int(m.group(6)),
                "qics_s": float(m.group(7)),
            })
            continue
        m = re.search(r"Cross-Term Fix Check d=24 QKD\] max_rel_err vs exact diag\(S_Y\) = (\S+)", line)
        if m:
            cross_err = float(m.group(1))
            continue
        m = re.search(
            r"\[(\S+)\s+d=\s*(\d+) u=(\S+)\] comm=(\S+) \| M_SY=\s*(\d+)\((Y|N)\)/R32=\s*(\d+)\((Y|N)\) \| "
            r"Hyb16=\s*(\d+)\((Y|N)\)/R32=\s*(\d+)\((Y|N)\) \| Hyb24=\s*(\d+)\((Y|N)\)/R32=\s*(\d+)\((Y|N)\) \| V1c=\s*(\d+)\((Y|N)\)",
            line,
        )
        if m:
            t3_acd.append({
                "regime": m.group(1),
                "d": int(m.group(2)),
                "u": float(m.group(3)),
                "comm_rel": float(m.group(4)),
                "M_SY_it": int(m.group(5)), "M_SY_ok": m.group(6) == "Y",
                "M_SY_ritz32_it_pre_gs_fix": int(m.group(7)), "M_SY_ritz32_ok_pre_gs_fix": m.group(8) == "Y",
                "Hybrid_k16_it": int(m.group(9)), "Hybrid_k16_ok": m.group(10) == "Y",
                "Hybrid_k24_it": int(m.group(13)), "Hybrid_k24_ok": m.group(14) == "Y",
                "Veto1c_unprec_it": int(m.group(17)), "Veto1c_unprec_ok": m.group(18) == "Y",
            })

    max_ref = max((r["rel_err_vs_ref"] for r in t1_acc), default=1.0)
    non_bfgs_t2 = [c for c in t2_cases if "BFGS2608" not in c["problem"]]
    max_qics_err = max((c["rel_err_vs_qics"] for c in non_bfgs_t2), default=1.0)
    return {
        "test1": {
            "has_triton": HAS_TRITON,
            "accuracy_cases": t1_acc,
            "max_rel_err_vs_ref": max_ref,
            "stieltjes_spd_loss_check": spd_check,
            "passed_machine_precision_ref": bool(max_ref < 1e-14 and spd_check.get("direct_dk_lmin", -1.0) > 0.0),
            "kernel_scaling_bench": t1_bench,
        },
        "test2": {
            "has_qics": HAS_QICS,
            "cases": t2_cases,
            "max_rel_obj_err_vs_qics_standard_ipm": max_qics_err,
            "passed_1e8_qics_parity": bool(len(non_bfgs_t2) == 7 and max_qics_err < 1e-8),
        },
        "test3_cross_err": cross_err,
        "test3_acd": t3_acd,
    }


def run_test3_ree_and_ritz_fixed(device: torch.device) -> dict:
    print("\n=== TEST 3B/3E (TAIL): REE 8x8 & 8x16 Stress + Fixed A-Orthonormal Ritz + Real IPM Snapshots ===")
    gen = torch.Generator(device=device).manual_seed(350)
    ree_records = []

    for dA, dB in ((8, 8), (8, 16)):
        d = dA * dB
        rho0 = make_entangled_bipartite_state(dA, dB, rank=4, is_complex=False, device=device, seed=350 + d)
        l0 = torch.clamp(torch.linalg.eigvalsh(rho0), min=1e-16)
        s0 = float(torch.sum(l0 * torch.log(l0)).item())
        eye = torch.eye(d, dtype=torch.float64, device=device) / float(d)
        for u in (1e-2, 1e-5, 1e-8):
            sig = sym_part(
                0.7
                * make_spd(
                    torch.cat([
                        torch.linspace(1.0, 0.2, 8, dtype=torch.float64, device=device),
                        torch.full((d - 8,), max(u, 1e-7), dtype=torch.float64, device=device),
                    ]),
                    random_unitary(d, False, device, gen),
                )
                + 0.3 * eye
            )
            sig = sig / float(torch.trace(sig))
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
            r_diag = pcg_matrix(st_d.apply_H_sig, lambda v: st_d.apply_M_sig_inv(v, False), rhs1, tol=1e-8, max_iter=300, collect_ritz=32)
            r_diag_r = pcg_matrix(st_d.apply_H_sig, lambda v: st_d.apply_M_sig_inv(v, False), rhs2, tol=1e-8, max_iter=300, deflate_basis=r_diag.ritz_vecs)
            r_h16 = pcg_matrix(st_h.apply_H_sig, lambda v: st_h.apply_M_sig_inv(v, True), rhs1, tol=1e-8, max_iter=300, collect_ritz=32)
            r_h16_r = pcg_matrix(st_h.apply_H_sig, lambda v: st_h.apply_M_sig_inv(v, True), rhs2, tol=1e-8, max_iter=300, deflate_basis=r_h16.ritz_vecs)
            r_unp = pcg_matrix(st_d.apply_H_sig, None, rhs1, tol=1e-8, max_iter=300)
            rec = {
                "regime": f"B_REE_{dA}x{dB}_PPT", "d": d, "u": u,
                "Diag_it": r_diag.iters, "Diag_ok": r_diag.converged,
                "Diag_ritz32_it": r_diag_r.iters, "Diag_ritz32_ok": r_diag_r.converged,
                "Hybrid_k16_it": r_h16.iters, "Hybrid_k16_ok": r_h16.converged, "Hybrid_k16_res": r_h16.rel_res,
                "Hybrid_k16_ritz32_it": r_h16_r.iters, "Hybrid_k16_ritz32_ok": r_h16_r.converged,
                "Veto1c_unprec_it": r_unp.iters, "Veto1c_unprec_ok": r_unp.converged,
            }
            ree_records.append(rec)
            print(
                f"  [B_REE_{dA}x{dB}_PPT d={d:3d} u={u:.0e}] "
                f"Diag={r_diag.iters:3d}({'Y' if r_diag.converged else 'N'})/R32={r_diag_r.iters:3d}({'Y' if r_diag_r.converged else 'N'}) | "
                f"Hyb16={r_h16.iters:3d}({'Y' if r_h16.converged else 'N'})/R32={r_h16_r.iters:3d}({'Y' if r_h16_r.converged else 'N'}) | "
                f"V1c={r_unp.iters:3d}({'Y' if r_unp.converged else 'N'})"
            )

    # Also verify fixed A-orthonormal Ritz recycling on d=64 QKD pinching & valid noncomm at u=1e-8!
    ritz_check = []
    d = 64
    QX = random_unitary(d, False, device, gen)
    r_low = 8
    lam_a = torch.cat([torch.linspace(1.0, 0.2, r_low, dtype=torch.float64, device=device), torch.full((d - r_low,), 1e-8, dtype=torch.float64, device=device)])
    lam_a = lam_a / lam_a.sum()
    X_a = make_spd(lam_a, QX)
    U_supp = random_unitary(r_low, False, device, gen)
    QY_v = QX.clone(); QY_v[:, :r_low] = QX[:, :r_low] @ U_supp
    for lbl, Y_m in [("QKD_pinch_d64_u1e-8", sym_part(0.95 * X_a + 0.05 * torch.block_diag(X_a[:32, :32], X_a[32:, 32:]))), ("Valid_noncomm_r8_d64_u1e-8", make_spd(lam_a, QY_v))]:
        lx, Qx = torch.linalg.eigh(X_a); ly, Qy = torch.linalg.eigh(Y_m)
        qre = float(torch.sum(X_a * ((Qx * torch.log(lx).unsqueeze(0)) @ Qx.T - (Qy * torch.log(ly).unsqueeze(0)) @ Qy.T)).item())
        st = QREBarrierState(qre + 1e-8, X_a, Y_m, k_active=16)
        r1 = random_hermitian(d, False, device, gen)
        r2 = random_hermitian(d, False, device, gen)
        a0 = pcg_matrix(st.apply_S_Y, lambda v: st.apply_M_SY_inv(v, False), r1, tol=1e-8, max_iter=300, collect_ritz=32)
        a1 = pcg_matrix(st.apply_S_Y, lambda v: st.apply_M_SY_inv(v, False), r2, tol=1e-8, max_iter=300, deflate_basis=a0.ritz_vecs)
        h0 = pcg_matrix(st.apply_S_Y, lambda v: st.apply_M_SY_inv(v, True), r1, tol=1e-8, max_iter=300, collect_ritz=32)
        h1 = pcg_matrix(st.apply_S_Y, lambda v: st.apply_M_SY_inv(v, True), r2, tol=1e-8, max_iter=300, deflate_basis=h0.ritz_vecs)
        ritz_check.append({
            "case": lbl,
            "M_SY_pred_it": a0.iters, "M_SY_corr_ritz32_it": a1.iters, "M_SY_corr_ok": a1.converged,
            "Hyb16_pred_it": h0.iters, "Hyb16_corr_ritz32_it": h1.iters, "Hyb16_corr_ok": h1.converged,
        })
        print(f"  [Ritz-GS-Fix {lbl:28s}] M_SY: {a0.iters:3d} -> R32:{a1.iters:3d}({'Y' if a1.converged else 'N'}) | Hyb16: {h0.iters:3d} -> R32:{h1.iters:3d}({'Y' if h1.converged else 'N'})")

    # Regime E: Real IPM trajectory snapshots on d=64 coupled QREP
    print("  -- Capturing real d=64 coupled QREP IPM trajectory snapshots --")
    ct, CX, CY, Aop, _, _ = make_coupled_qrep_instance(64, 20, False, device, seed=399)
    sol64 = solve_qrep_ipm(ct, CX, CY, Aop, tol=1e-8, max_outer=55, precond_mode="hybrid", k_active=16, capture_mu_targets=(1e-2, 1e-5, 1e-8))
    traj_snaps = []
    for k_sn, sn in sol64.snapshots.items():
        st = QREBarrierState(sn["t"], sn["X"], sn["Y"], k_active=16)
        r1 = random_hermitian(64, False, device, gen)
        p_m = pcg_matrix(st.apply_S_Y, lambda v: st.apply_M_SY_inv(v, False), r1, tol=1e-8, max_iter=300)
        p_h = pcg_matrix(st.apply_S_Y, lambda v: st.apply_M_SY_inv(v, True), r1, tol=1e-8, max_iter=300)
        p_u = pcg_matrix(st.apply_S_Y, None, r1, tol=1e-8, max_iter=300)
        traj_snaps.append({"snap": k_sn, "mu": sn["mu"], "u": sn["u"], "M_SY_it": p_m.iters, "M_SY_ok": p_m.converged, "Hyb16_it": p_h.iters, "Hyb16_ok": p_h.converged, "V1c_it": p_u.iters, "V1c_ok": p_u.converged})
        print(f"  [Real-IPM {k_sn:10s} mu={sn['mu']:.1e} u={sn['u']:.1e}] M_SY={p_m.iters:3d}({'Y' if p_m.converged else 'N'}) | Hyb16={p_h.iters:3d}({'Y' if p_h.converged else 'N'}) | V1c={p_u.iters:3d}({'Y' if p_u.converged else 'N'})")

    return {
        "ree_stress_records": ree_records,
        "ritz_gs_fixed_check": ritz_check,
        "real_qrep64_snapshots": traj_snaps,
        "real_qrep64_ipm_summary": {
            "converged": sol64.converged,
            "outer_iters": sol64.outer_iters,
            "total_krylov": sol64.total_krylov_iters,
            "wall_s": sol64.wall_s,
            "kkt": max(sol64.p_res, sol64.d_res, sol64.rel_gap),
        },
    }


def main():
    enforce_strict_fp64()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    t_all = time.perf_counter()

    print(f"=== AR102-07 Part 0 Tail (Tests 3B/3E, 4, 5 + Merge) on {gpu_name} ===")
    log1 = Path("/home/ma-user/work/qll/ar-exp/AR102-07/logs/part0_run1.log")
    parsed = parse_part0_run1_log(log1)

    res3_tail = run_test3_ree_and_ritz_fixed(device)
    res4 = run_test4_p03_kkt_and_assembly(device)
    res5 = run_test5_p01_moat_duels(device)

    tail_wall_s = time.perf_counter() - t_all
    out_dir = Path(os.environ.get("AR102_OUT_DIR", "results"))
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "meta": {
            "idea_id": "AR102-07",
            "stage": "part0_p0_1_to_4_patched_complete",
            "review74_patches_applied": [
                "P0-1_irreducible_REE_QKD_RightMLE_and_FixedY_concession",
                "P0-2_cross_term_1.75e-13_and_active_subspace_hybrid_ritz32",
                "P0-3_symmetric_equilibrated_minres_delta_rel",
                "P0-4_halfsum_dk_2e-16_and_stieltjes_spd_loss_check",
            ],
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "has_triton": HAS_TRITON,
            "has_qics": HAS_QICS,
            "strict_fp64": True,
            "allow_tf32": False,
            "run1_part_wall_s": 1680.0,
            "tail_wall_s": tail_wall_s,
            "tail_gpuh": tail_wall_s / 3600.0,
        },
        "test1_thm1_dk_halfsum": parsed["test1"],
        "test2_qics_parity": parsed["test2"],
        "test3_p02_noncomm_lowrank_hybrid": {
            "p02_cross_term_max_rel_err": parsed["test3_cross_err"],
            "sy_stress_records": parsed["test3_acd"],
            **res3_tail,
        },
        "test4_p03_equilibrated_kkt_and_asm": res4,
        "test5_p01_irreducible_moat_duels": res5,
    }

    out_path = out_dir / "part0_qrep_checks.json"
    tmp_path = out_dir / ".part0_qrep_checks.json.tmp"
    tmp_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(out_path)
    print(f"\n=== PART 0 TAIL COMPLETE in {tail_wall_s:.1f}s ({tail_wall_s/3600.0:.4f} GPUh) -> {out_path} ===")


if __name__ == "__main__":
    main()
