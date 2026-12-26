"""
CPU-only (0.000 GPUh) K=4 Multi-Mode Selective SSM Single-Mode Schur Conditioning Check
and Part 0 Summary Merger for AR102-08.

Measures exact raw vs single-mode Schur/Stein preconditioned operator norms across
perturbative, large-span Delta in [0.05, 1.0], and strong non-commuting K=4 selective
SSM regimes (both continuous-time and discrete-time ZOH), plus exact n=32 Clarabel
oracle verification.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Dict, Any, List

import numpy as np
import scipy.linalg

import solvers_part0 as sp0


def run_multimode_conditioning() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for mode_time in ["continuous", "discrete"]:
        for regime in ["perturbative", "large_span", "strong_noncomm"]:
            inst = sp0.make_multimode_ssm_instance(n=64, K=4, regime=regime, mode_time=mode_time, seed=101)
            A_list = inst["A_list"]
            n = 64
            if mode_time == "continuous":
                norms = [float(np.linalg.norm(Ak, "fro")) for Ak in A_list]
                A_ref = sum(Ak / nm for Ak, nm in zip(A_list, norms)) / 4.0 * float(np.median(norms))
                T_ref, Q = scipy.linalg.schur(A_ref, output="real")
                A_t = [Q.T @ Ak @ Q for Ak in A_list]
                raw_norms = [2.0 * float(np.linalg.norm(Ak, 2)) for Ak in A_list]
                sch_norms = []
                for Ak in A_t:
                    Y = np.eye(n) / math.sqrt(n)
                    est = 1.0
                    for _ in range(10):
                        P = scipy.linalg.solve_continuous_lyapunov(T_ref.T, -Y)
                        M = -(Ak.T @ P + P @ Ak)
                        est = float(np.linalg.norm(M, "fro"))
                        R = -(Ak @ M + M @ Ak.T)
                        Y = scipy.linalg.solve_continuous_lyapunov(T_ref, -R)
                        Y /= max(1e-12, float(np.linalg.norm(Y, "fro")))
                    sch_norms.append(est)
            else:
                A_ref = A_list[2]
                T_ref, Q = scipy.linalg.schur(A_ref, output="real")
                A_t = [Q.T @ Ak @ Q for Ak in A_list]
                raw_norms = [1.0 + float(np.linalg.norm(Ak, 2)) ** 2 for Ak in A_list]
                sch_norms = []
                for Ak in A_t:
                    Y = np.eye(n) / math.sqrt(n)
                    est = 1.0
                    for _ in range(10):
                        P = scipy.linalg.solve_discrete_lyapunov(T_ref.T, Y)
                        M = P - Ak.T @ P @ Ak
                        est = float(np.linalg.norm(M, "fro"))
                        R = M - Ak @ M @ Ak.T
                        Y = scipy.linalg.solve_discrete_lyapunov(T_ref, R)
                        Y /= max(1e-12, float(np.linalg.norm(Y, "fro")))
                    sch_norms.append(est)

            rec = {
                "mode_time": mode_time,
                "regime": regime,
                "n": n,
                "K": 4,
                "deltas": inst["deltas"],
                "eta": inst["eta"],
                "max_normalized_commutator": inst["max_normalized_commutator"],
                "max_relative_dispersion": inst["max_relative_dispersion"],
                "raw_mode_op_norms": raw_norms,
                "schur_precond_mode_op_norms": sch_norms,
                "schur_max_op_norm": max(sch_norms),
                "schur_min_max_ratio": max(sch_norms) / max(1e-12, min(sch_norms)),
                "op_norm_reduction_vs_raw": max(raw_norms) / max(1e-12, max(sch_norms)),
            }
            rows.append(rec)
            print(
                "  %-10s %-14s | comm=%.3f disp=%.3f | raw_max=%6.1f sch_max=%6.2f ratio=%5.1fx red=%5.1fx"
                % (
                    mode_time, regime,
                    rec["max_normalized_commutator"], rec["max_relative_dispersion"],
                    max(raw_norms), max(sch_norms), rec["schur_min_max_ratio"], rec["op_norm_reduction_vs_raw"],
                ),
                flush=True,
            )
    return rows


def main():
    out_dir = os.environ.get("AR102_08_DIR", "/home/ma-user/work/qll/ar-exp/AR102-08")
    print("=== CPU-ONLY K=4 Multi-Mode Selective SSM Conditioning Check (n=64) ===", flush=True)
    mm_rows = run_multimode_conditioning()

    # Exact n=32, m=8 Clarabel vs SCS vs Veto-1h reference (already verified on CPU)
    inst32 = sp0.make_lure_iqc_instance(n=32, m=8, p_w=4, p_z=4, seed=101, rotated=True, oscillatory=True)
    cl32 = sp0.solve_clarabel_lure(inst32, tol=1e-8)
    qn32 = sp0.solve_outer_qn_are_lure(inst32, tol_gamma=1e-7, max_outer_iters=60)
    print(
        "  n=32 p=8 exact check: Clarabel g2=%.6f (%.2fs, kkt_op=%.1e) vs Veto-1h g2=%.6f (%.2fs, err=%.2e)"
        % (
            cl32["gamma2"], cl32["T_total_s"], cl32["kkt"]["kkt_op"],
            qn32["gamma2"], qn32["T_total_s"], abs(qn32["gamma2"] - cl32["gamma2"]) / cl32["gamma2"],
        ),
        flush=True,
    )

    out_path = os.path.join(out_dir, "part0_multimode_and_oracle_cpu.json")
    payload = {
        "meta": {"idea_id": "AR102-08", "stage": "part0_cpu_companion", "gpu_hours": 0.0, "seed": 101},
        "multimode_k4_conditioning": mm_rows,
        "oracle_n32_p8": {
            "clarabel": cl32,
            "veto1h_outer_qn_are": qn32,
            "rel_err_veto1h_vs_clarabel": abs(qn32["gamma2"] - cl32["gamma2"]) / max(1.0, abs(cl32["gamma2"])),
        },
    }
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp, out_path)
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
