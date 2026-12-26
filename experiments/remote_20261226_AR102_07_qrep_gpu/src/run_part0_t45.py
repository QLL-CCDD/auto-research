"""AR102-07 Part 0 Final Segment: Test 4.2 (S_hat_dual assembly wall-clock) + Test 5 (P0-1 Moat Duels)
and atomic merge with completed Test 1 + Test 2 + Test 3 + Test 4.1 into results/part0_qrep_checks.json.
Runs in ~2-3 min on A100-80GB.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import torch

from dk_kernels import HAS_TRITON, QREBarrierState, enforce_strict_fp64
from run_part0 import make_spd, random_unitary, run_test5_p01_moat_duels
from run_part0_tail import parse_part0_run1_log
from steelman_baselines import HAS_QICS


def parse_part0_tail_log(log_path: Path) -> dict:
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    ree_recs, ritz_recs, real_ipm, kkt_recs = [], [], [], []
    for line in txt.splitlines():
        m = re.search(
            r"\[B_REE_(\d+x\d+)_PPT d=\s*(\d+) u=(\S+)\] Diag=\s*(\d+)\((Y|N)\)/R32=\s*(\d+)\((Y|N)\) \| "
            r"Hyb16=\s*(\d+)\((Y|N)\)/R32=\s*(\d+)\((Y|N)\) \| V1c=\s*(\d+)\((Y|N)\)",
            line,
        )
        if m:
            ree_recs.append({
                "regime": f"B_REE_{m.group(1)}_PPT", "d": int(m.group(2)), "u": float(m.group(3)),
                "Diag_it": int(m.group(4)), "Diag_ok": m.group(5) == "Y",
                "Diag_ritz32_it": int(m.group(6)), "Diag_ritz32_ok": m.group(7) == "Y",
                "Hybrid_k16_it": int(m.group(8)), "Hybrid_k16_ok": m.group(9) == "Y",
                "Hybrid_k16_ritz32_it": int(m.group(10)), "Hybrid_k16_ritz32_ok": m.group(11) == "Y",
                "Veto1c_unprec_it": int(m.group(12)), "Veto1c_unprec_ok": m.group(13) == "Y",
            })
            continue
        m = re.search(r"\[Ritz-GS-Fix (\S+)\s*\] M_SY:\s*(\d+) -> R32:\s*(\d+)\((Y|N)\) \| Hyb16:\s*(\d+) -> R32:\s*(\d+)\((Y|N)\)", line)
        if m:
            ritz_recs.append({
                "case": m.group(1),
                "M_SY_pred_it": int(m.group(2)), "M_SY_corr_ritz32_it": int(m.group(3)), "M_SY_corr_ok": m.group(4) == "Y",
                "Hyb16_pred_it": int(m.group(5)), "Hyb16_corr_ritz32_it": int(m.group(6)), "Hyb16_corr_ok": m.group(7) == "Y",
            })
            continue
        m = re.search(r"\[Real-IPM (\S+)\s+mu=(\S+) u=(\S+)\] M_SY=\s*(\d+)\((Y|N)\) \| Hyb16=\s*(\d+)\((Y|N)\) \| V1c=\s*(\d+)\((Y|N)\)", line)
        if m:
            real_ipm.append({
                "snap": m.group(1), "mu": float(m.group(2)), "u": float(m.group(3)),
                "M_SY_it": int(m.group(4)), "M_SY_ok": m.group(5) == "Y",
                "Hyb16_it": int(m.group(6)), "Hyb16_ok": m.group(7) == "Y",
                "V1c_it": int(m.group(8)), "V1c_ok": m.group(9) == "Y",
            })
            continue
        m = re.search(
            r"\[P0-3 KKT d=(\d+) p=(\d+) u=(\S+)\] Unbal:\s*(\d+)it true=(\S+) \| "
            r"Eq-Schur:\s*(\d+)it eq=(\S+) orig=(\S+) \| Eq-Hyb16:\s*(\d+)it eq=(\S+) orig=(\S+)",
            line,
        )
        if m:
            kkt_recs.append({
                "d": int(m.group(1)), "p": int(m.group(2)), "u": float(m.group(3)),
                "unbalanced_iters": int(m.group(4)), "unbalanced_rel_true": float(m.group(5)),
                "eq_schur_iters": int(m.group(6)), "eq_schur_rel_eq": float(m.group(7)), "eq_schur_rel_orig": float(m.group(8)),
                "eq_hybrid16_iters": int(m.group(9)), "eq_hybrid16_rel_eq": float(m.group(10)), "eq_hybrid16_rel_orig": float(m.group(11)),
            })
    return {"ree_stress": ree_recs, "ritz_fixed": ritz_recs, "real_ipm_snaps": real_ipm, "p03_kkt": kkt_recs}


def run_test4_assembly_only(device: torch.device) -> list[dict]:
    print("\n=== TEST 4.2: S_hat_dual Assembly Wall-Clock (d=128..1024, p=64..2048) ===")
    gen = torch.Generator(device=device).manual_seed(401)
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
    return asm_recs


def main():
    enforce_strict_fp64()
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    t0 = time.perf_counter()

    p1 = parse_part0_run1_log(Path("/home/ma-user/work/qll/ar-exp/AR102-07/logs/part0_run1.log"))
    p2 = parse_part0_tail_log(Path("/home/ma-user/work/qll/ar-exp/AR102-07/logs/part0_tail.log"))

    asm_recs = run_test4_assembly_only(device)
    res5 = run_test5_p01_moat_duels(device)

    t45_s = time.perf_counter() - t0
    out_dir = Path(os.environ.get("AR102_OUT_DIR", "results"))
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "meta": {
            "idea_id": "AR102-07",
            "stage": "part0_p0_1_to_4_complete",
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
            "t45_wall_s": t45_s,
        },
        "test1_thm1_dk_halfsum": p1["test1"],
        "test2_qics_parity": p1["test2"],
        "test3_p02_noncomm_lowrank_hybrid": {
            "p02_cross_term_max_rel_err": p1["test3_cross_err"],
            "sy_stress_records": p1["test3_acd"],
            "ree_stress_records": p2["ree_stress"],
            "ritz_gs_fixed_check": p2["ritz_fixed"],
            "real_qrep64_snapshots": p2["real_ipm_snaps"],
        },
        "test4_p03_equilibrated_kkt_and_asm": {
            "p03_kkt_equilibration": p2["p03_kkt"],
            "dual_schur_wallclock": asm_recs,
        },
        "test5_p01_irreducible_moat_duels": res5,
    }

    out_path = out_dir / "part0_qrep_checks.json"
    tmp_path = out_dir / ".part0_qrep_checks.json.tmp"
    tmp_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(out_path)
    print(f"\n=== PART 0 FINAL COMPLETE in {t45_s:.1f}s -> {out_path} ===")


if __name__ == "__main__":
    main()
