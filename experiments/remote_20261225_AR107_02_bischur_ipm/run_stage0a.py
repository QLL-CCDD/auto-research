"""AR107-02 BiSchur-IPM Stage-0a Microscope Probe (Surgical Patches 1-4)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import scipy.linalg as sla
import torch

from benchmarks_qp import (
    QPInstance,
    build_portfolio_qp,
    extract_dcopf_from_json_grid,
    extract_dcopf_from_pyg_data,
    select_stiffness_snapshots,
    snapshot_to_saddle_system,
    solve_proximal_ipm_fp64,
)
from bischur_core import (
    BalancedTwoLevelPrecond,
    BiSchurGNN,
    GershgorinBipartiteSmoother,
    SaddleSystem,
    enforce_strict_precision,
)
from direct_baselines import (
    benchmark_portfolio_analytic_woodbury_riccati,
    scout_high_treewidth_direct_fillin,
    test_dxpp_semidefinite_cliff,
    test_explicit_ichol0_and_direct,
)
from krylov_solvers import (
    build_veto1a_diag,
    build_veto1b_cheb_lanczos,
    build_veto1b_cheb_nystrom,
    build_veto1e_recycled,
    build_veto1f_static_laplacian,
    preconditioned_minres,
)
from stage0a_checks import run_part1_algebraic_assertions, run_part2_precision_ceiling


def atomic_write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def compute_static_laplacian_basis(qp: QPInstance, k_defl: int = 24) -> torch.Tensor:
    """Veto-1f: Offline smallest k_defl eigenvectors of the fixed 500-bus weighted Laplacian L_bus."""
    L_bus = qp.meta["L_bus"].toarray()
    _, evecs = sla.eigh(L_bus)
    V_bus = evecs[:, 1 : 1 + k_defl]
    M = qp.A.shape[0] + qp.G.shape[0]
    V_full = np.zeros((M, V_bus.shape[1]), dtype=np.float64)
    V_full[: L_bus.shape[0], :] = V_bus
    return torch.tensor(V_full, dtype=torch.float64)


def timed_arm_solve(sys: SaddleSystem, rhs: torch.Tensor, build_fn, tol: float, max_iters: int, recycle_k: int = 0):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    pre = build_fn()
    torch.cuda.synchronize()
    t_setup_ms = (time.perf_counter() - t0) * 1e3

    t1 = time.perf_counter()
    res = preconditioned_minres(
        sys.apply_K, pre.apply_K_precond, rhs, tol=tol, max_iters=max_iters,
        recycle_sys=sys if recycle_k > 0 else None, recycle_k=recycle_k,
    )
    torch.cuda.synchronize()
    t_solve_ms = (time.perf_counter() - t1) * 1e3
    return {
        "iters": res.iters,
        "converged": bool(res.converged),
        "true_res": res.true_rel_res_fp64,
        "breakdown": bool(res.breakdown),
        "setup_ms": t_setup_ms,
        "solve_ms": t_solve_ms,
        "total_ms": t_setup_ms + t_solve_ms,
        "recycled_ritz": res.recycled_ritz,
    }


def aggregate_records(recs: List[dict]) -> dict:
    iters = [r["iters"] for r in recs]
    conv = [1.0 if r["converged"] else 0.0 for r in recs]
    setup = [r["setup_ms"] for r in recs]
    solve = [r["solve_ms"] for r in recs]
    tot = [r["total_ms"] for r in recs]
    res = [r["true_res"] for r in recs]
    return {
        "n": len(recs),
        "mean_iters": float(np.mean(iters)),
        "p95_iters": float(np.percentile(iters, 95)),
        "conv_rate": float(np.mean(conv)),
        "mean_setup_ms": float(np.mean(setup)),
        "mean_solve_ms": float(np.mean(solve)),
        "mean_total_ms": float(np.mean(tot)),
        "median_true_res": float(np.median(res)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="./opf_data")
    parser.add_argument("--opf-json", type=str, default="")
    parser.add_argument("--out-json", type=str, default="./results/stage0a_microscope.json")
    parser.add_argument("--n-opf-full", type=int, default=15)
    parser.add_argument("--n-opf-n1", type=int, default=15)
    parser.add_argument("--n-portfolio", type=int, default=10)
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--max-iters", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    enforce_strict_precision()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[Stage-0a] Device={device} ({gpu_name}), allow_tf32={torch.backends.cuda.matmul.allow_tf32}", flush=True)

    t_start = time.perf_counter()
    if args.opf_json:
        raw_bundle = json.loads(Path(args.opf_json).read_text(encoding="utf-8"))
        full_items = raw_bundle["FullTop"]
        n1_items = raw_bundle["N-1"]
        print(f"[OPFData] Loaded JSON bundle FullTop={len(full_items)}, N-1={len(n1_items)}", flush=True)
        get_full = lambda i: extract_dcopf_from_json_grid(full_items[i]["grid"], name=f"case500_full_{i}")
        get_n1 = lambda i: extract_dcopf_from_json_grid(n1_items[i]["grid"], name=f"case500_n1_{i}")
    else:
        from torch_geometric.datasets import OPFDataset

        ds_full = OPFDataset(root=args.data_dir, case_name="pglib_opf_case500_goc", split="test", num_groups=1, topological_perturbations=False)
        ds_n1 = OPFDataset(root=args.data_dir, case_name="pglib_opf_case500_goc", split="test", num_groups=1, topological_perturbations=True)
        print(f"[OPFData] Loaded PyG case500_goc FullTop={len(ds_full)}, N-1={len(ds_n1)}", flush=True)
        get_full = lambda i: extract_dcopf_from_pyg_data(ds_full[i], name=f"case500_full_{i}")
        get_n1 = lambda i: extract_dcopf_from_pyg_data(ds_n1[i], name=f"case500_n1_{i}")

    opf_full_runs = []
    for i in range(args.n_opf_full):
        qp = get_full(i)
        snaps, info = solve_proximal_ipm_fp64(qp)
        if info["final_mu"] < 1e-6 and len(snaps) >= 5:
            opf_full_runs.append((qp, snaps, info))
    opf_n1_runs = []
    for i in range(args.n_opf_n1):
        qp = get_n1(i)
        snaps, info = solve_proximal_ipm_fp64(qp)
        if info["final_mu"] < 1e-6 and len(snaps) >= 5:
            opf_n1_runs.append((qp, snaps, info))
    print(f"[IPM] Converged DC-OPF: FullTop={len(opf_full_runs)}/{args.n_opf_full}, N-1={len(opf_n1_runs)}/{args.n_opf_n1}", flush=True)

    qp0, snaps0, _ = opf_full_runs[0]
    snaps0_by_mu = select_stiffness_snapshots(snaps0)
    stiff_snap0 = snaps0_by_mu["1e-06"][1]

    print("[Part 1] Running 5 zero-tolerance algebraic assertions...", flush=True)
    part1 = run_part1_algebraic_assertions(qp0, stiff_snap0, device, seed=args.seed)
    print(f"[Part 1] all_passed={part1['all_passed']} | min_quad32={part1['min_quad_fp32_1000probes']:.2e} | defl64={part1['deflation_1step_err_fp64']:.2e} | equiv32={part1['sign_perm_equivariance_err_fp32']:.2e}", flush=True)

    print("[Part 2] Running Pure-FP32 vs FP64-MINRES precision ceiling audit...", flush=True)
    part2 = run_part2_precision_ceiling(qp0, snaps0_by_mu, device, tol=args.tol, max_iters=args.max_iters)
    for mk, mv in part2.items():
        print(
            f"  mu={mk} (actual={mv['actual_mu']:.1e}, kappa={mv['kappa_S_tilde']:.1e}): "
            f"Oracle64={mv['exact_oracle_fp64']['iters']}it | "
            f"FP32-Diag={mv['pure_fp32_diag']['iters']}it(res64={mv['pure_fp32_diag']['true_res_fp64']:.1e}) | "
            f"FP64-Diag={mv['fp64_diag']['iters']}it(res64={mv['fp64_diag']['true_res_fp64']:.1e}) | "
            f"FP64-Lan={mv['fp64_lanczos']['iters']}it(res64={mv['fp64_lanczos']['true_res_fp64']:.1e})",
            flush=True,
        )

    print("[Part 3] Running OPFData case500_goc FullTop & N-1 headroom & wall-clock mapping...", flush=True)
    V_static_lap = compute_static_laplacian_basis(qp0, k_defl=24)

    gnn_bench = BiSchurGNN(hidden_dim=32, n_layers=2, coarse_k=24).to(device).eval()
    sys0_32, _, is_eq0 = snapshot_to_saddle_system(qp0, stiff_snap0, device, torch.float32)
    sys0_64, _, _ = snapshot_to_saddle_system(qp0, stiff_snap0, device, torch.float64)
    with torch.no_grad():
        for _ in range(3):
            em, om, et, vc = gnn_bench(sys0_32, is_eq0)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            em, om, et, vc = gnn_bench(sys0_32, is_eq0)
            sm = GershgorinBipartiteSmoother(sys0_64, em, om, et)
            _ = BalancedTwoLevelPrecond(sys0_64, sm.apply, V_coarse=vc)
        torch.cuda.synchronize()
        gnn_setup_ms = ((time.perf_counter() - t0) / 10.0) * 1e3

    arms_keys = [
        "veto1a_diag",
        "veto1b_cheb1_nystrom",
        "veto1b_cheb1_lanczos",
        "veto1b_cheb2_lanczos",
        "veto1e_rminres_recycled",
        "veto1f_static_laplacian",
    ]
    opf_results: Dict[str, object] = {"FullTop": {}, "N-1": {}, "gnn_plus_qr_gram_setup_ms": gnn_setup_ms}
    for split_name, runs in [("FullTop", opf_full_runs), ("N-1", opf_n1_runs)]:
        per_mu = {mk: {ak: [] for ak in arms_keys} for mk in ("1e-01", "1e-03", "1e-05", "1e-06", "1e-07")}
        direct_recs = []
        for idx_r, (qp, snaps, _) in enumerate(runs):
            sel = select_stiffness_snapshots(snaps)
            M_cur = qp.A.shape[0] + qp.G.shape[0]
            V_lap_cur = torch.zeros((M_cur, V_static_lap.shape[1]), dtype=torch.float64)
            n_bus = int(qp.meta["N_bus"])
            V_lap_cur[:n_bus, :] = V_static_lap[:n_bus, :]

            for mk, (s_idx, snap) in sel.items():
                sys64, rhs64, _ = snapshot_to_saddle_system(qp, snap, device, torch.float64)
                per_mu[mk]["veto1a_diag"].append(
                    timed_arm_solve(sys64, rhs64, lambda: build_veto1a_diag(sys64), args.tol, args.max_iters)
                )
                per_mu[mk]["veto1b_cheb1_nystrom"].append(
                    timed_arm_solve(sys64, rhs64, lambda: build_veto1b_cheb_nystrom(sys64, k_defl=24, cheb_deg=1), args.tol, args.max_iters)
                )
                per_mu[mk]["veto1b_cheb1_lanczos"].append(
                    timed_arm_solve(sys64, rhs64, lambda: build_veto1b_cheb_lanczos(sys64, k_defl=24, cheb_deg=1), args.tol, args.max_iters)
                )
                per_mu[mk]["veto1b_cheb2_lanczos"].append(
                    timed_arm_solve(sys64, rhs64, lambda: build_veto1b_cheb_lanczos(sys64, k_defl=24, cheb_deg=2), args.tol, args.max_iters)
                )
                per_mu[mk]["veto1f_static_laplacian"].append(
                    timed_arm_solve(sys64, rhs64, lambda: build_veto1f_static_laplacian(sys64, V_lap_cur, cheb_deg=1), args.tol, args.max_iters)
                )
                prev_idx = max(0, s_idx - 1)
                if prev_idx < s_idx:
                    sys_prev, rhs_prev, _ = snapshot_to_saddle_system(qp, snaps[prev_idx], device, torch.float64)
                    r_prev = timed_arm_solve(sys_prev, rhs_prev, lambda: build_veto1a_diag(sys_prev), args.tol, args.max_iters, recycle_k=24)
                    V_rec = r_prev["recycled_ritz"]
                else:
                    V_rec = None
                per_mu[mk]["veto1e_rminres_recycled"].append(
                    timed_arm_solve(sys64, rhs64, lambda: build_veto1e_recycled(sys64, V_rec, cheb_deg=1), args.tol, args.max_iters)
                )

                if idx_r < 5 and mk == "1e-06":
                    direct_recs.append(test_explicit_ichol0_and_direct(qp, snap, device))

        opf_results[split_name] = {
            "by_mu": {mk: {ak: aggregate_records(per_mu[mk][ak]) for ak in arms_keys} for mk in per_mu},
            "direct_and_ichol0_at_1e-6": {
                k: float(np.mean([d[k] for d in direct_recs])) for k in direct_recs[0].keys()
            } if direct_recs else {},
        }
        print(f"  [{split_name} @ mu=1e-6]", flush=True)
        for ak in arms_keys:
            s = opf_results[split_name]["by_mu"]["1e-06"][ak]
            print(f"    {ak:26s}: {s['mean_iters']:6.1f} iters (p95={s['p95_iters']:5.1f}, conv={s['conv_rate']*100:5.1f}%) | setup={s['mean_setup_ms']:6.2f}ms solve={s['mean_solve_ms']:6.2f}ms total={s['mean_total_ms']:6.2f}ms", flush=True)
        d0 = opf_results[split_name]["direct_and_ichol0_at_1e-6"]
        if d0:
            print(f"    DIRECT/ICHOL0: splu={d0['splu_ms']:.2f}ms (fill={d0['splu_fill_ratio']:.1f}x) | qdldl={d0['qdldl_ms']:.2f}ms | gpu_chol_b1={d0['gpu_dense_chol_b1_ms']:.2f}ms | gpu_chol_b32/inst={d0['gpu_dense_chol_b32_per_inst_ms']:.3f}ms | ichol0_breakdown={d0['ichol0_breakdown']*100:.0f}%", flush=True)

    dxpp_cliff = test_dxpp_semidefinite_cliff(qp0, snaps0[-1])
    print("[Part 3b] dXPP semidefinite P>=0 cliff:", {k: (v["raw_singular_on_semidef_P"], round(v["rel_grad_err"], 4)) for k, v in dxpp_cliff.items()}, flush=True)

    print("[Part 4] Running Dense-Factor Portfolio QP (H=50, N=50, r_F=20) + Woodbury/Riccati audit...", flush=True)
    port_arms = {ak: [] for ak in ("veto1a_diag", "veto1b_cheb1_nystrom", "veto1b_cheb1_lanczos", "veto1e_rminres_recycled")}
    port_direct = []
    port_woodbury = []
    for i in range(args.n_portfolio):
        qp_p = build_portfolio_qp(H=50, N_asset=50, r_F=20, seed=args.seed + i)
        snaps_p, _ = solve_proximal_ipm_fp64(qp_p)
        if len(snaps_p) < 4:
            continue
        sel_p = select_stiffness_snapshots(snaps_p)
        s_idx, snap_p = sel_p["1e-06"]
        sys_p, rhs_p, _ = snapshot_to_saddle_system(qp_p, snap_p, device, torch.float64)
        port_arms["veto1a_diag"].append(timed_arm_solve(sys_p, rhs_p, lambda: build_veto1a_diag(sys_p), args.tol, args.max_iters))
        port_arms["veto1b_cheb1_nystrom"].append(timed_arm_solve(sys_p, rhs_p, lambda: build_veto1b_cheb_nystrom(sys_p, k_defl=24, cheb_deg=1), args.tol, args.max_iters))
        port_arms["veto1b_cheb1_lanczos"].append(timed_arm_solve(sys_p, rhs_p, lambda: build_veto1b_cheb_lanczos(sys_p, k_defl=24, cheb_deg=1), args.tol, args.max_iters))
        prev_idx = max(0, s_idx - 1)
        sys_pp, rhs_pp, _ = snapshot_to_saddle_system(qp_p, snaps_p[prev_idx], device, torch.float64)
        r_pp = timed_arm_solve(sys_pp, rhs_pp, lambda: build_veto1a_diag(sys_pp), args.tol, args.max_iters, recycle_k=24)
        port_arms["veto1e_rminres_recycled"].append(timed_arm_solve(sys_p, rhs_p, lambda: build_veto1e_recycled(sys_p, r_pp["recycled_ritz"], cheb_deg=1), args.tol, args.max_iters))
        if i < 3:
            port_direct.append(test_explicit_ichol0_and_direct(qp_p, snap_p, device))
            port_woodbury.append(benchmark_portfolio_analytic_woodbury_riccati(qp_p, snap_p, device))

    portfolio_results = {
        "stiff_1e-6": {ak: aggregate_records(port_arms[ak]) for ak in port_arms},
        "direct_and_ichol0": {k: float(np.mean([d[k] for d in port_direct])) for k in port_direct[0].keys()} if port_direct else {},
        "analytic_woodbury_riccati_gpu": {k: float(np.mean([d[k] for d in port_woodbury])) for k in port_woodbury[0].keys()} if port_woodbury else {},
    }
    print("  [Portfolio @ mu=1e-6]", flush=True)
    for ak, st in portfolio_results["stiff_1e-6"].items():
        print(f"    {ak:26s}: {st['mean_iters']:6.1f} iters (conv={st['conv_rate']*100:5.1f}%) | total={st['mean_total_ms']:6.2f}ms", flush=True)
    print("    Woodbury/Riccati GPU:", portfolio_results["analytic_woodbury_riccati_gpu"], flush=True)
    print("    Direct/ICHOL0:", portfolio_results["direct_and_ichol0"], flush=True)

    print("[Part 5] Running High-Treewidth direct fill-in scout (3D TV-QP & SCOPF S=15)...", flush=True)
    scout_results = scout_high_treewidth_direct_fillin(qp0)
    for k, v in scout_results.items():
        print(f"    {k:24s}: N={v['N']}, M={v['M']}, fill={v['splu_nnz']:,} ({v['fill_ratio']:.1f}x), splu={v['splu_ms']:.1f}ms", flush=True)

    payload = {
        "meta": {
            "idea_id": "AR107-02",
            "stage": "stage0a_microscope",
            "gpu": gpu_name,
            "allow_tf32": False,
            "seed": args.seed,
            "tol": args.tol,
            "max_iters": args.max_iters,
            "elapsed_sec": time.perf_counter() - t_start,
        },
        "part1_algebraic_assertions": part1,
        "part2_precision_ceiling": part2,
        "part3_opf_case500_goc": opf_results,
        "part3b_dxpp_semidefinite_cliff": dxpp_cliff,
        "part4_portfolio_qp": portfolio_results,
        "part5_high_treewidth_scout": scout_results,
    }
    atomic_write_json(Path(args.out_json), payload)
    print(f"[Stage-0a] Done in {payload['meta']['elapsed_sec']:.1f}s -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
