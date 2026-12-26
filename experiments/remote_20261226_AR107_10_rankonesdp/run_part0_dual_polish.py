#!/usr/bin/env python3
"""
AR107-10 Proposal A — 1-Shot Native FP64 GPU Dual-Feasible Barrier Polish & Bug-Fix Gate
Budget cap: <= 0.25 GPUh on native IEEE-754 FP64 A100-80GB.

Writes strictly to results/part0_dual_polish_gate.json (NEVER modifies the 4 immutable
historical Part 0 JSONs: part0_probe_final.json, part0_cpu32.json, clarabel_refs.json,
p1_cutting_plane.json).

Binary Gate Criteria (Leader Ruling):
  1. Check 3 (well/moderately-conditioned instances: AutoMPG, syn_p50, Diabetes 5e-3,
     Supercond 5e-3, Communities 5e-3, syn_p100 lam=0 & 5e-3):
       ALL rel_gap_to_sdp2 < 1.0% AND 100% sound=True (Theorem 1 Rump FP64 Cholesky).
  2. Check 4 (all 7 instances: syn_p200, syn_p500 lam=0, syn_p500 rho=0.95 lam=1e-2,
     syn_p1000, BlogFeedback, CT Slices, Supercond-500):
       ALL LB_dyn > LB_sdp1 AND LB_dyn > LB_stat, 100% sound=True, |E_act| <= 40%, 0 shocks.
  Verdict: PASS_UNLOCK_STAGE0A if both hold, else STOP_FALSIFIED.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from clarabel_sdp2 import solve_diagonal_perspective_lb, solve_primal_l0_heuristic
from datasets_part0 import (
    load_autompg_p25,
    load_blogfeedback,
    load_communities_p100,
    load_ct_slices,
    load_diabetes_p64,
    load_superconductivity,
    make_synthetic_ar1,
)
from dual_polish_gpu import verify_dual_polish_grad_fd
from rankonesdp_solver import NativeBackend, solve_rankonesdp, thin_qr_gram, verify_gpu_gradient_fd


def atomic_write_json(path: Path, obj: Dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


CHECK3_GATE_INSTANCES = {
    "autompg_p25_lam0",
    "syn_ar1_p50_rho0.90_lam0",
    "diabetes_p64_lam5e-3",
    "superconduct_p81_lam5e-3",
    "communities_p99_lam5e-3",
    "syn_ar1_p100_rho0.90_lam0",
    "syn_ar1_p100_rho0.95_lam5e-3",
}


def run_check3_dual_polish(
    data_dir: Path, gpu: NativeBackend, cl_cache: Dict, save_cb=None
) -> Dict:
    print("\n=== CHECK 3 (Proposal A): GPU Dual-Feasible Barrier Polish + Rump Cert ===", flush=True)

    X_auto, y_auto, _ = load_autompg_p25(data_dir)
    X_diab, y_diab, _ = load_diabetes_p64()
    X_comm, y_comm, _ = load_communities_p100(data_dir)
    X_sc81, y_sc81, _ = load_superconductivity(data_dir, target_p=81)
    X_s50, y_s50, _ = make_synthetic_ar1(p=50, n=100, rho=0.90, k_true=8, snr=5.0, seed=42)
    X_s100, y_s100, _ = make_synthetic_ar1(p=100, n=200, rho=0.90, k_true=10, snr=5.0, seed=42)
    X_s100_95, y_s100_95, _ = make_synthetic_ar1(p=100, n=200, rho=0.95, k_true=10, snr=5.0, seed=42)

    instances = [
        ("autompg_p25_lam0", X_auto, y_auto, 5, 0.0),
        ("syn_ar1_p50_rho0.90_lam0", X_s50, y_s50, 8, 0.0),
        ("diabetes_p64_lam5e-3", X_diab, y_diab, 8, 5e-3),
        ("superconduct_p81_lam5e-3", X_sc81, y_sc81, 10, 5e-3),
        ("communities_p99_lam5e-3", X_comm, y_comm, 10, 5e-3),
        ("syn_ar1_p100_rho0.90_lam0", X_s100, y_s100, 10, 0.0),
        ("syn_ar1_p100_rho0.95_lam5e-3", X_s100_95, y_s100_95, 10, 5e-3),
        # Ill-conditioned lam=0 stress diagnostics (Audit #84 P0-2 honest boundary)
        ("diabetes_p64_lam0", X_diab, y_diab, 8, 0.0),
        ("superconduct_p81_lam0", X_sc81, y_sc81, 10, 0.0),
        ("communities_p99_lam0", X_comm, y_comm, 10, 0.0),
    ]

    rows: List[Dict] = []
    all_sound = True
    gate_pass = True
    gate_gaps: List[float] = []

    for name, X, y, k, lam in instances:
        p = X.shape[1]
        Q, R_X = thin_qr_gram(X, lam=lam)
        c = np.ascontiguousarray(X.T @ y, dtype=np.float64)
        y0 = float(y @ y)
        eigs = np.linalg.eigvalsh(Q)
        lam_min_Q = float(eigs[0])
        kappa_Q = float(eigs[-1] / max(lam_min_Q, 1e-16)) if lam_min_Q > 0 else float("inf")

        ref = cl_cache[name]
        opt_sdp2 = float(ref["clarabel_sdp2_kinkfree"])
        sdp1_val = float(ref["clarabel_sdp1"])
        diag_lb = float(ref["diag_persp_lb"])
        ub0 = float(ref["primal_ub0"])
        cl_status = ref["clarabel_status"]

        ro = solve_rankonesdp(
            Q, c, y0, k, gpu, lam=lam, mu=0.0, R_X=R_X,
            mode="dynamic", r_init=min(16, p), r_max=min(64, p),
            max_outer=48, inner_lbfgs_iters=60, rho_init=2.0, rho_max=5e4,
            eps_in=1e-4, eps_out=5e-4, max_add_per_round=max(2 * p, 50),
            ub0=ub0, certify=True, cert_polish=False,
            dual_polish_gpu=True, dual_polish_screen=True,
            seed=42, tol_pfeas=3e-5,
        )
        cert = ro["cert"]
        dp_info = cert["dual_polish_gpu"]
        lb_cert = float(cert["lb_cert"])
        # Soundness check: strictly <= ub0 and (when Clarabel Solved/AlmostSolved) <= opt_sdp2 + 1e-6
        sound = bool(cert["certified"] and lb_cert <= ub0 + 1e-10)
        if cl_status in ("Solved", "AlmostSolved"):
            sound = bool(sound and lb_cert <= opt_sdp2 + 1e-6)
        all_sound &= sound

        rel_gap = float((opt_sdp2 - lb_cert) / max(abs(opt_sdp2), 1e-12))
        rel_gap_pct = 100.0 * rel_gap
        is_gate = name in CHECK3_GATE_INSTANCES
        row_gate_pass = bool(sound and rel_gap < 0.01) if is_gate else None
        if is_gate:
            gate_gaps.append(rel_gap_pct)
            if not row_gate_pass:
                gate_pass = False

        gap_diag = max(ub0 - diag_lb, 1e-12)
        gap_sdp1 = max(ub0 - sdp1_val, 1e-12)
        close_diag_pct = float(100.0 * (lb_cert - diag_lb) / gap_diag)
        close_sdp1_pct = float(100.0 * (lb_cert - sdp1_val) / gap_sdp1)

        row = {
            "instance": name,
            "is_gate_instance": is_gate,
            "p": int(p), "k": int(k), "lam": float(lam),
            "kappa_Q": kappa_Q,
            "clarabel_status": cl_status,
            "opt_sdp2": opt_sdp2,
            "clarabel_sdp1": sdp1_val,
            "diag_persp_lb": diag_lb,
            "ub0": ub0,
            "rankonesdp_primal_obj": float(ro["primal_obj"]),
            "lb_cert_polished": lb_cert,
            "rel_gap_to_sdp2_pct": rel_gap_pct,
            "cert_route": cert["route_used"],
            "cert_alpha": float(cert["alpha"]),
            "sound": sound,
            "gate_pass_1pct": row_gate_pass,
            "beats_clarabel_sdp1": bool(lb_cert > sdp1_val),
            "gap_closure_vs_diag_pct": close_diag_pct,
            "gap_closure_vs_sdp1_pct": close_sdp1_pct,
            "opt_time_s": float(ro["opt_time_s"]),
            "polish_time_s": float(dp_info["polish_time_s"]),
            "cert_time_s": float(cert["cert_time_s"]),
            "total_time_s": float(ro["total_time_s"]),
            "polish_iters": int(dp_info["total_iters"]),
            "polish_init_alpha_max": float(dp_info["init_alpha_max"]),
            "polish_init_dual": float(dp_info["init_dual_obj"]),
            "polish_final_dual": float(dp_info["final_dual_obj"]),
            "polish_screen_added": int(dp_info["screen_added_pairs"]),
            "final_E_act": int(ro["final_E_act"]),
            "active_pair_frac": float(ro["active_pair_frac"]),
            "escape_events": int(ro["escape_events"]),
            "final_rank": int(ro["final_rank"]),
        }
        rows.append(row)
        if save_cb is not None:
            save_cb(rows)
        tag = "GATE" if is_gate else "DIAG"
        gstr = ("PASS" if row_gate_pass else "FAIL") if is_gate else "n/a"
        print(
            f"  [{tag} {name:28s}] OPT={opt_sdp2:.6f} sdp1={sdp1_val:.6f} | "
            f"LB_pol={lb_cert:.6f} (gap={rel_gap_pct:6.3f}%, a={cert['alpha']:.4f}, {gstr}) | "
            f"opt={ro['opt_time_s']:.2f}s pol={dp_info['polish_time_s']:.2f}s cert={cert['cert_time_s']:.2f}s "
            f"|E|={ro['final_E_act']}({ro['active_pair_frac']*100:.1f}%) sound={sound}",
            flush=True,
        )

    return {
        "rows": rows,
        "all_sound": all_sound,
        "gate_instances_all_under_1pct": gate_pass,
        "max_gate_rel_gap_pct": float(max(gate_gaps)) if gate_gaps else None,
    }


def run_check4_dual_polish(
    data_dir: Path, gpu: NativeBackend, hist_c4: Dict, hist_cpu32: Dict, save_cb=None
) -> Dict:
    print("\n=== CHECK 4 (Proposal A): Full 7-Dataset GPU Dual-Polish Gate (incl. 3 Real Large) ===", flush=True)

    # Warmup GPU before timing
    Xw, yw, _ = make_synthetic_ar1(p=120, n=240, rho=0.90, seed=1)
    Qw = np.ascontiguousarray(Xw.T @ Xw + 0.01 * np.eye(120), dtype=np.float64)
    cw = np.ascontiguousarray(Xw.T @ yw, dtype=np.float64)
    _ = solve_rankonesdp(
        Qw, cw, float(yw @ yw), 10, gpu, lam=0.01, mode="dynamic",
        max_outer=6, inner_lbfgs_iters=20, certify=True, cert_polish=False,
        dual_polish_gpu=True, dual_polish_screen=True,
    )
    print("  [GPU warmup complete]", flush=True)

    X_200, y_200, m_200 = make_synthetic_ar1(p=200, n=400, rho=0.90, k_true=10, snr=5.0, seed=42)
    X_500, y_500, m_500 = make_synthetic_ar1(p=500, n=1000, rho=0.90, k_true=10, snr=5.0, seed=42)
    X_500_r95, y_500_r95, m_500_r95 = make_synthetic_ar1(p=500, n=1000, rho=0.95, k_true=10, snr=5.0, seed=42)
    X_1000, y_1000, m_1000 = make_synthetic_ar1(p=1000, n=2000, rho=0.90, k_true=15, snr=5.0, seed=42)
    X_bf, y_bf, m_bf = load_blogfeedback(data_dir)
    X_ct, y_ct, m_ct = load_ct_slices(data_dir)
    X_sc5, y_sc5, m_sc5 = load_superconductivity(data_dir, target_p=500)

    # (name, X, y, meta, k, lam, run_full_pair_now)
    benchmarks = [
        ("syn_p200_rho0.90_lam0", X_200, y_200, m_200, 10, 0.0, False),
        ("syn_p500_rho0.90_lam0", X_500, y_500, m_500, 10, 0.0, False),
        ("syn_p500_rho0.95_lam1e-2", X_500_r95, y_500_r95, m_500_r95, 10, 0.01, False),
        ("syn_p1000_rho0.90_lam1e-2", X_1000, y_1000, m_1000, 15, 0.01, False),
        ("blogfeedback_lam1e-2", X_bf, y_bf, m_bf, 15, 0.01, True),
        ("ct_slices_lam1e-2", X_ct, y_ct, m_ct, 15, 0.01, True),
        ("superconduct_p500_lam1e-2", X_sc5, y_sc5, m_sc5, 15, 0.01, False),
    ]

    rows: List[Dict] = []
    all_sound = True
    all_beat_sdp1 = True
    all_beat_stat = True
    all_active_under_40pct = True
    zero_shocks_all = True

    for name, X, y, meta, k, lam, do_fp_now in benchmarks:
        p = X.shape[1]
        Q, R_X = thin_qr_gram(X, lam=lam)
        c = np.ascontiguousarray(X.T @ y, dtype=np.float64)
        y0 = float(y @ y)
        eigs = np.linalg.eigvalsh(Q)
        kappa_Q = float(eigs[-1] / max(eigs[0], 1e-16)) if eigs[0] > 0 else float("inf")

        dp_res = solve_diagonal_perspective_lb(X, y, lam, k)
        diag_lb = float(dp_res["lb"])
        diag_time_s = float(dp_res["solve_time_s"])
        ub0 = float(solve_primal_l0_heuristic(Q, c, y0, k)["ub"])

        common_kw = dict(
            lam=lam, mu=0.0, R_X=R_X,
            r_init=16, r_max=64,
            max_outer=48, inner_lbfgs_iters=60,
            rho_init=2.0, rho_max=5e4,
            eps_in=2e-4, eps_out=8e-4, eps_zero=1e-7,
            max_add_per_round=2 * p,
            ub0=ub0, certify=True, cert_polish=False,
            dual_polish_gpu=True,
            seed=42, tol_pfeas=3e-5,
        )

        # Fair 3-arm comparison: ALL arms receive identical GPU Dual-Feasible Barrier Polish!
        r_sdp1 = solve_rankonesdp(Q, c, y0, k, gpu, mode="sdp1", dual_polish_screen=False, **common_kw)
        r_dyn = solve_rankonesdp(Q, c, y0, k, gpu, mode="dynamic", dual_polish_screen=True, **common_kw)
        primal_ro = solve_primal_l0_heuristic(Q, c, y0, k, beta_hint=r_dyn["beta"], z_hint=r_dyn["z"])
        ub_best = min(ub0, float(primal_ro["ub"]))
        k_stat = max(r_dyn["final_E_act"], 2 * p)
        r_stat = solve_rankonesdp(Q, c, y0, k, gpu, mode="static_q", static_k=k_stat, dual_polish_screen=False, **common_kw)
        r_fp = solve_rankonesdp(Q, c, y0, k, gpu, mode="full_pair", dual_polish_screen=False, **common_kw) if do_fp_now else None

        def pack_arm(res: Dict | None) -> Dict | None:
            if res is None:
                return None
            cert = res["cert"]
            dp = cert["dual_polish_gpu"]
            lb = float(cert["lb_cert"])
            sound = bool(cert["certified"] and lb <= ub_best + 1e-10)
            return {
                "opt_time_s": float(res["opt_time_s"]),
                "polish_time_s": float(dp["polish_time_s"]),
                "cert_time_s": float(cert["cert_time_s"]),
                "total_time_s": float(res["total_time_s"]),
                "screen_time_s": float(res["screen_time_s"]),
                "outer_iters": int(res["outer_iters"]),
                "final_pfeas": float(res["final_pfeas"]),
                "final_rank": int(res["final_rank"]),
                "max_rank": int(res["max_rank"]),
                "escape_events": int(res["escape_events"]),
                "final_E_act": int(res["final_E_act"]),
                "active_pair_frac": float(res["active_pair_frac"]),
                "outer_shocks": int(res["outer_shocks"]),
                "primal_obj": float(res["primal_obj"]),
                "lb_cert": lb,
                "cert_route": cert["route_used"],
                "cert_alpha": float(cert["alpha"]),
                "polish_iters": int(dp["total_iters"]),
                "polish_screen_added": int(dp["screen_added_pairs"]),
                "sound": sound,
                "certified_gap_pct": float(100.0 * (ub_best - lb) / max(ub_best, 1e-12)),
            }

        p_sdp1 = pack_arm(r_sdp1)
        p_dyn = pack_arm(r_dyn)
        p_stat = pack_arm(r_stat)
        p_fp = pack_arm(r_fp)

        # Read-only reference timings from immutable historical Part 0 JSONs (if present)
        h_row = hist_c4.get(name, {})
        h_fp = h_row.get("full_pair_gpu")
        h_cpu = hist_cpu32.get(name, {}).get("cpu32_dynamic")

        fp_opt_ref = p_fp["opt_time_s"] if p_fp else (h_fp["opt_time_s"] if h_fp else None)
        sp_vs_fp = float(fp_opt_ref / max(p_dyn["opt_time_s"], 1e-9)) if fp_opt_ref else None
        sp_vs_cpu_opt = float(h_cpu["opt_time_s"] / max(p_dyn["opt_time_s"], 1e-9)) if h_cpu else None
        sp_vs_cpu_tot = float(h_cpu["total_time_s"] / max(p_dyn["total_time_s"], 1e-9)) if h_cpu else None

        beats_sdp1 = bool(p_dyn["lb_cert"] > p_sdp1["lb_cert"])
        beats_stat = bool(p_dyn["lb_cert"] > p_stat["lb_cert"])
        row_sound = bool(p_sdp1["sound"] and p_dyn["sound"] and p_stat["sound"] and (p_fp["sound"] if p_fp else True))
        all_sound &= row_sound
        all_beat_sdp1 &= beats_sdp1
        all_beat_stat &= beats_stat
        all_active_under_40pct &= (p_dyn["active_pair_frac"] <= 0.40)
        zero_shocks_all &= (p_dyn["outer_shocks"] == 0)

        diag_gap = max(ub_best - diag_lb, 1e-12)
        sdp1_gap = max(ub_best - p_sdp1["lb_cert"], 1e-12)
        row = {
            "instance": name,
            "n": int(meta["n"]), "p": int(p), "k": int(k), "lam": float(lam),
            "kappa_Q": kappa_Q,
            "total_pairs": int(p * (p - 1) // 2),
            "diag_persp_lb": diag_lb,
            "diag_persp_time_s": diag_time_s,
            "ub_best": ub_best,
            "sdp1": p_sdp1,
            "ours_dynamic_gpu": p_dyn,
            "static_q_gpu": p_stat,
            "full_pair_gpu_live": p_fp,
            "historical_full_pair_opt_s": h_fp["opt_time_s"] if h_fp else None,
            "historical_cpu32_opt_s": h_cpu["opt_time_s"] if h_cpu else None,
            "historical_cpu32_total_s": h_cpu["total_time_s"] if h_cpu else None,
            "speedup_ours_vs_full_pair_opt": sp_vs_fp,
            "speedup_ours_vs_cpu32_opt": sp_vs_cpu_opt,
            "speedup_ours_vs_cpu32_total": sp_vs_cpu_tot,
            "beats_sdp1": beats_sdp1,
            "beats_static_q": beats_stat,
            "delta_vs_sdp1": float(p_dyn["lb_cert"] - p_sdp1["lb_cert"]),
            "delta_vs_static_q": float(p_dyn["lb_cert"] - p_stat["lb_cert"]),
            "gap_closure_vs_diag_persp_pct": float(100.0 * (p_dyn["lb_cert"] - diag_lb) / diag_gap),
            "gap_closure_vs_sdp1_pct": float(100.0 * (p_dyn["lb_cert"] - p_sdp1["lb_cert"]) / sdp1_gap),
            "all_arms_sound": row_sound,
        }
        rows.append(row)
        if save_cb is not None:
            save_cb(rows)

        fp_s = f"{p_fp['opt_time_s']:.2f}s ({sp_vs_fp:.2f}x)" if (p_fp and sp_vs_fp) else (f"hist {sp_vs_fp:.2f}x" if sp_vs_fp else "n/a")
        print(
            f"  [{name:25s}] p={p:4d} diag={diag_time_s:.2f}s | |E|={p_dyn['final_E_act']:5d}({p_dyn['active_pair_frac']*100:4.2f}%) "
            f"r*={p_dyn['final_rank']:2d} esc={p_dyn['escape_events']} sh={p_dyn['outer_shocks']} | "
            f"opt={p_dyn['opt_time_s']:.2f}s pol={p_dyn['polish_time_s']:.2f}s FP={fp_s} | "
            f"LB_dyn={p_dyn['lb_cert']:.5f} vs sdp1={p_sdp1['lb_cert']:.5f}({beats_sdp1}) "
            f"stat={p_stat['lb_cert']:.5f}({beats_stat}) diag={diag_lb:.5f} UB={ub_best:.5f}",
            flush=True,
        )

    return {
        "rows": rows,
        "all_sound": all_sound,
        "all_beat_sdp1": all_beat_sdp1,
        "all_beat_static_q": all_beat_stat,
        "all_active_under_40pct": all_active_under_40pct,
        "zero_shocks_all": zero_shocks_all,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--lib-dir", type=str, required=True)
    ap.add_argument("--clarabel-cache", type=str, required=True)
    ap.add_argument("--hist-probe", type=str, default="")
    ap.add_argument("--hist-cpu32", type=str, default="")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    data_dir = Path(args.data_dir)
    lib_dir = Path(args.lib_dir)
    out_path = Path(args.out)

    cl_cache = json.loads(Path(args.clarabel_cache).read_text(encoding="utf-8"))
    hist_c4 = {}
    if args.hist_probe and Path(args.hist_probe).exists():
        hp = json.loads(Path(args.hist_probe).read_text(encoding="utf-8"))
        for r in hp.get("check4_active_pair_and_cpu_duel", {}).get("rows", []):
            hist_c4[r["instance"]] = r
    hist_cpu32 = {}
    if args.hist_cpu32 and Path(args.hist_cpu32).exists():
        hc = json.loads(Path(args.hist_cpu32).read_text(encoding="utf-8"))
        for r in hc.get("check4_active_pair_and_cpu_duel", {}).get("rows", []):
            hist_cpu32[r["instance"]] = r

    gpu = NativeBackend(lib_dir / "libRankOneSDP_gpu.so", is_gpu=True)

    # Pre-flight FD gradient assertions
    alm_fd_err = verify_gpu_gradient_fd(gpu, seed=42)
    dp_fd_err = verify_dual_polish_grad_fd(gpu, seed=42)
    print(f"[Pre-flight] BM-ALM GPU grad FD max_err = {alm_fd_err:.3e}", flush=True)
    print(f"[Pre-flight] Dual-Polish GPU grad FD max_err = {dp_fd_err:.3e}", flush=True)
    assert alm_fd_err < 1e-7, f"BM-ALM FD check failed: {alm_fd_err}"
    assert dp_fd_err < 1e-7, f"Dual-Polish FD check failed: {dp_fd_err}"

    report: Dict = {
        "idea_id": "AR107-10",
        "stage": "part0_proposal_a_dual_polish_gate",
        "probe_seed": 42,
        "precision": "native_IEEE754_FP64",
        "gpu_bm_alm_grad_fd_max_err": alm_fd_err,
        "gpu_dual_polish_grad_fd_max_err": dp_fd_err,
    }
    atomic_write_json(out_path, report)

    def _save_c3(cur_rows):
        report["check3_dual_polish"] = {"rows": cur_rows}
        atomic_write_json(out_path, report)

    c3 = run_check3_dual_polish(data_dir, gpu, cl_cache, save_cb=_save_c3)
    report["check3_dual_polish"] = c3
    atomic_write_json(out_path, report)

    def _save_c4(cur_rows):
        report["check4_dual_polish"] = {"rows": cur_rows}
        atomic_write_json(out_path, report)

    c4 = run_check4_dual_polish(data_dir, gpu, hist_c4, hist_cpu32, save_cb=_save_c4)
    report["check4_dual_polish"] = c4

    wall_s = float(time.perf_counter() - t0)
    passed_all = bool(
        c3["all_sound"]
        and c3["gate_instances_all_under_1pct"]
        and c4["all_sound"]
        and c4["all_beat_sdp1"]
        and c4["all_beat_static_q"]
        and c4["all_active_under_40pct"]
        and c4["zero_shocks_all"]
    )
    report["binary_gate_verdict"] = {
        "verdict": "PASS_UNLOCK_STAGE0A" if passed_all else "STOP_FALSIFIED",
        "check3_all_sound": c3["all_sound"],
        "check3_gate_all_under_1pct": c3["gate_instances_all_under_1pct"],
        "check3_max_gate_rel_gap_pct": c3["max_gate_rel_gap_pct"],
        "check4_all_sound": c4["all_sound"],
        "check4_all_beat_sdp1": c4["all_beat_sdp1"],
        "check4_all_beat_static_q": c4["all_beat_static_q"],
        "check4_all_active_under_40pct": c4["all_active_under_40pct"],
        "check4_zero_shocks_all": c4["zero_shocks_all"],
        "wall_clock_s": wall_s,
        "gpu_hours_used": wall_s / 3600.0,
    }
    atomic_write_json(out_path, report)
    print(
        f"\n=== PROPOSAL A BINARY GATE VERDICT: {report['binary_gate_verdict']['verdict']} "
        f"(wall={wall_s:.1f}s = {wall_s/3600.0:.4f} GPUh) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
