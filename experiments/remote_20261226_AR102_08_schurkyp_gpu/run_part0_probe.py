"""
AR102-08 (SchurKYP-GPU) Part 0 Kill-Check Probe on A100-80GB (Native FP64)
Incorporating External Review #77 P0-1..P0-4 Mandatory Patches.

Tests (strictly <= 0.30 GPUh, native torch.float64, allow_tf32=False):
  1. Kernel + Partial-Eigh Roofline (n in {128, 256, 512, 1024}):
     T_setup (CPU dgees vs GPU Sign inv vs GPU Smith) + single-solve ms of
     GPU 2-level wavefront Bartels-Stewart vs Veto-1d (CPU scipy dtrsyl)
     vs Veto-1g-Sign (4-line DGEMM, zero dgees) vs Veto-1g-Smith (Cayley+Smith)
     vs full eigh(2n+4) vs WarmStartBlockLanczosPosProj(2n+4, r=8).
  2. Battlefield A — Full-width p=n Lur'e IQC (Dense rotated HiPPO-LegS & Stiff AdvDiff,
     n in {32, 64, 128, 256, 512}) + p=8 reducible control check (n=64) vs Veto-1h (OuterQN+ARE):
     Clarabel (oracle n<=64), Veto-1h, SchurKYP-GPU (WF+Partial & WF+Full),
     Veto-1g-Sign (Partial & Full), Veto-1g-Smith (Partial), Veto-1d (Partial), Veto-1a/1c.
     Explicitly checks P0-1 hard gate: eigh_frac < 50% and end-to-end speedup vs Veto-1g-Sign!
  3. Battlefield B — Family 3 Explicitly Condition-Bounded P KYP SDP (beta I - P >= 0,
     where Veto-1h algebraically fails) at n in {32, 64, 256, 512}.
  4. P0-3 Boundary — Multi-mode K=4 selective SSM common Lyapunov (n in {64, 128},
     perturbative vs Delta in [0.05, 1.0] vs strong non-commuting, continuous & discrete ZOH).
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Dict, Any

import numpy as np
import scipy.linalg
import torch

from schurkyp_cuda import (
    TwoLevelWavefrontLyapunov,
    TwoLevelWavefrontStein,
    GPUSmithDoublingLyapunov,
    GPUSignFunctionLyapunov,
    WarmStartBlockLanczosPosProj,
)
from solvers_part0 import (
    make_hippo_legs,
    make_advdiff_matrix,
    make_lure_iqc_instance,
    make_multimode_ssm_instance,
    solve_clarabel_lure,
    solve_scs_lure,
    solve_clarabel_multimode,
    solve_outer_qn_are_lure,
    solve_schurkyp_lure,
    solve_pcoord_pdhg_lure,
    solve_multimode_pdhg,
)


def atomic_write_json(path: str, data: Dict[str, Any]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def run_test1_roofline(device: torch.device) -> Dict[str, Any]:
    print("\n=== TEST 1 (P0-1): A100 FP64 Kernel & Partial-Eigh Roofline ===", flush=True)
    results = []
    rng = np.random.default_rng(101)
    for sys_kind in ["hippo", "advdiff"]:
        ns = [128, 256, 512, 1024] if sys_kind == "hippo" else [256, 512, 1024]
        for n in ns:
            if sys_kind == "hippo":
                A = make_hippo_legs(n, oscillatory=True, rotated=True, seed=101 + n)
            else:
                A = make_advdiff_matrix(n, peclet=40.0, rotated=True, seed=201 + n)

            t0 = time.perf_counter()
            T, _ = scipy.linalg.schur(A, output="real")
            t_dgees_ms = (time.perf_counter() - t0) * 1e3
            n_2x2 = int(np.sum(np.abs(np.diag(T, -1)) > 0.0))

            C_raw = rng.standard_normal((n, n))
            Y_np = C_raw @ C_raw.T / n + np.eye(n)
            Y_t = torch.as_tensor(Y_np, dtype=torch.float64, device=device)

            reps_cpu = 4 if n <= 512 else 2
            t0 = time.perf_counter()
            for _ in range(reps_cpu):
                P_ref = scipy.linalg.solve_continuous_lyapunov(T.T, -Y_np)
            t_scipy_ms = (time.perf_counter() - t0) * 1e3 / reps_cpu
            W_ref = scipy.linalg.solve_continuous_lyapunov(T, -Y_np)
            P_ref_A = scipy.linalg.solve_continuous_lyapunov(A.T, -Y_np)

            # GPU 2-level wavefront
            B = 64 if n <= 256 else 128
            wf = TwoLevelWavefrontLyapunov(T, device=device, outer_block=B, inner_tile=32, use_cuda_graph=True)
            P_g = wf.solve_forward(Y_t)
            W_g = wf.solve_adjoint(Y_t)
            torch.cuda.synchronize(device)
            err_fwd = float(np.linalg.norm(P_g.cpu().numpy() - P_ref) / np.linalg.norm(P_ref))
            err_adj = float(np.linalg.norm(W_g.cpu().numpy() - W_ref) / np.linalg.norm(W_ref))
            for _ in range(5):
                wf.solve_forward(Y_t)
            torch.cuda.synchronize(device)
            reps = 30 if n <= 512 else 12
            t0 = time.perf_counter()
            for _ in range(reps):
                wf.solve_forward(Y_t)
            torch.cuda.synchronize(device)
            t_wf_ms = (time.perf_counter() - t0) * 1e3 / reps
            del wf

            # Veto-1g-Sign (on original A, ZERO CPU dgees!)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            sign_s = GPUSignFunctionLyapunov(A, device=device)
            torch.cuda.synchronize(device)
            t_sign_setup_ms = (time.perf_counter() - t0) * 1e3
            P_sg = sign_s.solve_forward(Y_t)
            torch.cuda.synchronize(device)
            err_sign = float(np.linalg.norm(P_sg.cpu().numpy() - P_ref_A) / np.linalg.norm(P_ref_A))
            for _ in range(3):
                sign_s.solve_forward(Y_t)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(reps):
                sign_s.solve_forward(Y_t)
            torch.cuda.synchronize(device)
            t_sign_ms = (time.perf_counter() - t0) * 1e3 / reps
            sign_steps = sign_s.num_steps
            del sign_s

            # Veto-1g-Smith
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            smith_s = GPUSmithDoublingLyapunov(A, device=device)
            torch.cuda.synchronize(device)
            t_smith_setup_ms = (time.perf_counter() - t0) * 1e3
            P_sm = smith_s.solve_forward(Y_t)
            torch.cuda.synchronize(device)
            err_smith = float(np.linalg.norm(P_sm.cpu().numpy() - P_ref_A) / np.linalg.norm(P_ref_A))
            for _ in range(3):
                smith_s.solve_forward(Y_t)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(reps):
                smith_s.solve_forward(Y_t)
            torch.cuda.synchronize(device)
            t_smith_ms = (time.perf_counter() - t0) * 1e3 / reps
            smith_steps = smith_s.num_steps
            del smith_s

            # Full eigh vs WarmStartBlockLanczosPosProj on full-width N = 2*n + 4 with rank-6 positive spectrum
            N_eigh = 2 * n + 4
            U_rand, _ = torch.linalg.qr(torch.randn((N_eigh, 12), dtype=torch.float64, device=device))
            # Construct realistic PDHG dual matrix M: negative bulk (-10..-0.1) + 6 positive eigenvalues (+0.05..+2.0)
            ev_neg = -torch.linspace(0.1, 10.0, N_eigh, dtype=torch.float64, device=device)
            M_test = torch.diag(ev_neg) + (U_rand[:, :6] * torch.tensor([12.0, 11.5, 11.0, 10.5, 10.3, 10.2], dtype=torch.float64, device=device)) @ U_rand[:, :6].T
            M_test = 0.5 * (M_test + M_test.T)
            reps_e = 15 if N_eigh <= 1028 else 5
            for _ in range(2):
                torch.linalg.eigh(M_test)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(reps_e):
                torch.linalg.eigh(M_test)
            torch.cuda.synchronize(device)
            t_full_eigh_ms = (time.perf_counter() - t0) * 1e3 / reps_e

            # Warm-started partial projection timing on slightly perturbed M_test2
            proj = WarmStartBlockLanczosPosProj(N=N_eigh, device=device, k_init=12, n_probe=4, q_steps=2, warmup_full_iters=1, audit_every=0)
            Z_exact = proj.project(M_test)  # warmup call 1 (full eigh seeds V_prev)
            dM = 1e-3 * torch.randn((N_eigh, N_eigh), dtype=torch.float64, device=device)
            M_test2 = M_test + 0.5 * (dM + dM.T)
            Z_part = proj.project(M_test2)
            ev2, vc2 = torch.linalg.eigh(M_test2)
            Z_ref2 = (vc2 * torch.clamp(ev2, min=0.0).unsqueeze(0)) @ vc2.T
            part_err = float(torch.linalg.norm(Z_part - Z_ref2).item()) / max(1.0, float(torch.linalg.norm(Z_ref2).item()))
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(reps_e):
                proj.project(M_test2)
            torch.cuda.synchronize(device)
            t_part_eigh_ms = (time.perf_counter() - t0) * 1e3 / reps_e

            it_wf_full = 2.0 * t_wf_ms + t_full_eigh_ms
            it_wf_part = 2.0 * t_wf_ms + t_part_eigh_ms
            it_sg_part = 2.0 * t_sign_ms + t_part_eigh_ms
            it_sg_full = 2.0 * t_sign_ms + t_full_eigh_ms

            rec = {
                "system": sys_kind, "n": n, "N_fullwidth": N_eigh, "n_2x2": n_2x2,
                "T_setup_dgees_ms": t_dgees_ms, "T_setup_sign_ms": t_sign_setup_ms, "T_setup_smith_ms": t_smith_setup_ms,
                "lyap_cpu_ms": t_scipy_ms, "lyap_wf_ms": t_wf_ms, "lyap_sign_ms": t_sign_ms, "sign_steps": sign_steps,
                "lyap_smith_ms": t_smith_ms, "smith_steps": smith_steps,
                "full_eigh_ms": t_full_eigh_ms, "part_eigh_ms": t_part_eigh_ms, "part_eigh_err": part_err,
                "eigh_speedup_part_vs_full": t_full_eigh_ms / t_part_eigh_ms,
                "lyap_wf_vs_cpu": t_scipy_ms / t_wf_ms, "lyap_wf_vs_sign": t_sign_ms / t_wf_ms, "lyap_wf_vs_smith": t_smith_ms / t_wf_ms,
                "iter_wf_full_ms": it_wf_full, "iter_wf_part_ms": it_wf_part,
                "iter_sign_full_ms": it_sg_full, "iter_sign_part_ms": it_sg_part,
                "iter_eigh_frac_full": t_full_eigh_ms / it_wf_full,
                "iter_eigh_frac_part": t_part_eigh_ms / it_wf_part,
                "iter_speedup_wfpart_vs_signfull": it_sg_full / it_wf_part,
                "iter_speedup_wfpart_vs_signpart": it_sg_part / it_wf_part,
                "err_wf_fwd": err_fwd, "err_wf_adj": err_adj, "err_sign": err_sign, "err_smith": err_smith,
            }
            results.append(rec)
            print(
                f"  {sys_kind:7s} n={n:4d} (N={N_eigh:4d}) | dgees={t_dgees_ms:6.1f}ms sign_set={t_sign_setup_ms:5.1f}ms | "
                f"WF={t_wf_ms:5.2f}ms (err={err_fwd:.1e}) Sign({sign_steps:2d})={t_sign_ms:5.2f}ms ({t_sign_ms/t_wf_ms:4.1f}x) CPU={t_scipy_ms:6.1f}ms | "
                f"full_eigh={t_full_eigh_ms:5.2f}ms part_eigh={t_part_eigh_ms:5.2f}ms ({t_full_eigh_ms/t_part_eigh_ms:4.1f}x, err={part_err:.1e}) | "
                f"iter_WF+Part={it_wf_part:5.2f}ms vs Sign+Part={it_sg_part:5.2f}ms ({it_sg_part/it_wf_part:4.2f}x) eigh%={t_part_eigh_ms/it_wf_part:.0%}",
                flush=True,
            )
    return {"roofline": results}


def _print_arm(tag: str, r: Dict[str, Any], ref_g2: float | None = None):
    err_s = f" err={abs(r['gamma2']-ref_g2)/max(1.0,abs(ref_g2)):.2e}" if ref_g2 is not None else ""
    h5 = r.get("hit_1e5")
    h6 = r.get("hit_1e6")
    k = r.get("kkt_orig") or r.get("kkt") or {}
    rk = f" rZ@1e-3={k.get('rank_Z_1e3','?')}" if "rank_Z_1e3" in k else ""
    ef = f" lyap={r['lyap_frac']:.0%} eigh={r['eigh_frac']:.0%}" if "eigh_frac" in r else ""
    print(
        f"  [{tag:18s}] g2={r['gamma2']:.6f}{err_s} | set={r['T_setup_s']:.2f}s (dgees={r.get('T_dgees_s',0.0):.2f}s) "
        f"sol={r['T_solve_s']:.2f}s tot={r['T_total_s']:.2f}s | it={r.get('iters',r.get('outer_iters',0))} "
        f"(1e-5@{h5['iter'] if h5 else '-'},1e-6@{h6['iter'] if h6 else '-'}){ef} | "
        f"kkt_op={k.get('kkt_op',float('nan')):.1e} kkt_str={k.get('kkt_strict',float('nan')):.1e} "
        f"lminP={k.get('lam_min_P',r.get('lam_min_P',float('nan'))):.1e}{rk}",
        flush=True,
    )


def run_test2_and_3(device: torch.device) -> Dict[str, Any]:
    print("\n=== TEST 2 & 3 (P0-1/2/4): Full-Width p=n Lur'e IQC + AdvDiff + Family 3 ===", flush=True)
    # Includes:
    # - Control p=8 (n=64): confirms Veto-1h wins when p<<n
    # - Battlefield A (full-width p=n): Dense rotated HiPPO-LegS n in {32, 64, 128, 256, 512}
    #   and Stiff AdvDiff n in {128, 256, 512}
    # - Battlefield B (Family 3, beta I - P >= 0): Dense rotated HiPPO-LegS p=n at n in {32, 64, 256, 512}
    configs = [
        # (system_kind, n, m, beta_cap, run_cl, run_qn, run_full_eigh, run_cpu_d, max_it)
        ("hippo",   64,  8,   None, True,  True,  False, False, 3000),  # p<<n control check
        ("hippo",   32,  32,  None, True,  True,  True,  False, 3000),  # p=n exact oracle
        ("hippo",   64,  64,  None, True,  True,  True,  False, 3000),  # p=n exact oracle + Veto-1h breakdown
        ("hippo",   128, 128, None, False, True,  True,  True,  3000),  # p=n Veto-1h scaling wall
        ("hippo",   256, 256, None, False, False, True,  True,  2500),  # p=n main A100 battle
        ("hippo",   512, 512, None, False, False, True,  False, 2000),  # p=n N=1028 Amdahl-wall battle!
        ("advdiff", 128, 128, None, False, False, False, False, 3000),  # AdvDiff P0-4 block-equilibration check
        ("advdiff", 256, 256, None, False, False, True,  False, 2500),  # AdvDiff N=516
        ("advdiff", 512, 512, None, False, False, True,  False, 2000),  # AdvDiff N=1028
        ("hippo",   32,  32,  -1.0, True,  False, False, False, 3000),  # Family 3 exact oracle
        ("hippo",   256, 256, -1.0, False, False, True,  False, 2500),  # Family 3 N=516
        ("hippo",   512, 512, -1.0, False, False, True,  False, 2000),  # Family 3 N=1028
    ]

    rows = []
    for sys_k, n, m, bcap, run_cl, run_qn, run_fe, run_cd, max_it in configs:
        inst = make_lure_iqc_instance(n=n, m=m, p_w=4, p_z=4, seed=101, rotated=True, oscillatory=True, system_kind=sys_k, beta_cap=bcap)
        fam_tag = "Fam3(P<=beta)" if bcap is not None else "Lur'e-IQC"
        print(f"\n--- {fam_tag}: {sys_k} n={n} p={m} (N={n+m+4}) beta={inst['beta_cap']} ---", flush=True)
        entry: Dict[str, Any] = {
            "system_kind": sys_k, "n": n, "m": m, "N": n + m + 4,
            "beta_cap": inst["beta_cap"], "norm_A_2": inst["norm_A_2"], "arms": {},
        }
        ref_g2 = None
        if run_cl:
            r_cl = solve_clarabel_lure(inst, tol=1e-8)
            entry["arms"]["clarabel"] = r_cl
            ref_g2 = r_cl["gamma2"]
            _print_arm("Clarabel", r_cl)

        if run_qn:
            max_o = 50 if n <= 64 else 15
            r_qn = solve_outer_qn_are_lure(inst, tol_gamma=1e-6, max_outer_iters=max_o)
            if ref_g2 is not None:
                r_qn["rel_err_vs_clarabel"] = abs(r_qn["gamma2"] - ref_g2) / max(1.0, abs(ref_g2))
            entry["arms"]["veto1h_outer_qn_are"] = r_qn
            _print_arm("Veto-1h QN+ARE", r_qn, ref_g2)

        # Primary: SchurKYP-GPU (Wavefront + WarmStart Partial Eigh)
        r_wfp = solve_schurkyp_lure(inst, device=device, backend="gpu_wavefront", proj_mode="partial", max_iters=max_it, tol_stop=1e-6, check_every=25)
        if ref_g2 is not None:
            r_wfp["rel_err_vs_clarabel"] = abs(r_wfp["gamma2"] - ref_g2) / max(1.0, abs(ref_g2))
        entry["arms"]["schurkyp_wf_partial"] = r_wfp
        _print_arm("SchurKYP WF+Part", r_wfp, ref_g2)

        # Ablation: SchurKYP-GPU (Wavefront + Full Eigh)
        if run_fe:
            r_wff = solve_schurkyp_lure(inst, device=device, backend="gpu_wavefront", proj_mode="full", max_iters=min(max_it, 1500 if n == 512 else max_it), tol_stop=1e-6, check_every=25)
            entry["arms"]["schurkyp_wf_full"] = r_wff
            _print_arm("SchurKYP WF+Full", r_wff, ref_g2)

        # Ultimate Steelman: Veto-1g-Sign WITH SAME Partial Eigh!
        r_sgp = solve_schurkyp_lure(inst, device=device, backend="gpu_sign", proj_mode="partial", max_iters=max_it, tol_stop=1e-6, check_every=25)
        entry["arms"]["veto1g_sign_partial"] = r_sgp
        _print_arm("Veto1g-Sign+Part", r_sgp, ref_g2)

        # Veto-1g-Sign with Full Eigh (for n>=256)
        if run_fe and n >= 256:
            r_sgf = solve_schurkyp_lure(inst, device=device, backend="gpu_sign", proj_mode="full", max_iters=min(max_it, 1000 if n == 512 else max_it), tol_stop=1e-6, check_every=25)
            entry["arms"]["veto1g_sign_full"] = r_sgf
            _print_arm("Veto1g-Sign+Full", r_sgf, ref_g2)

        # Veto-1g-Smith with Partial Eigh (for n in {128, 256, 512} hippo)
        if sys_k == "hippo" and bcap is None and n in (128, 256, 512):
            r_smp = solve_schurkyp_lure(inst, device=device, backend="gpu_smith", proj_mode="partial", max_iters=max_it, tol_stop=1e-6, check_every=25)
            entry["arms"]["veto1g_smith_partial"] = r_smp
            _print_arm("Veto1g-Smith+Part", r_smp, ref_g2)

        # Veto-1d CPU scipy with Partial Eigh
        if run_cd:
            r_cpu = solve_schurkyp_lure(inst, device=device, backend="cpu_scipy", proj_mode="partial", max_iters=min(max_it, 500), tol_stop=1e-6, check_every=25)
            entry["arms"]["veto1d_cpu_partial"] = r_cpu
            _print_arm("Veto1d-CPU+Part", r_cpu, ref_g2)

        # Veto-1c Ruiz P-coord PDHG (when bcap is None)
        if bcap is None and n <= 256:
            r_1c = solve_pcoord_pdhg_lure(inst, device=device, precond="ruiz", max_iters=min(max_it, 1500), tol_stop=1e-6, check_every=50)
            entry["arms"]["veto1c_ruiz_pdhg"] = r_1c
            _print_arm("Veto1c-Ruiz-P", r_1c, ref_g2)

        rows.append(entry)
    return {"lure_and_fam3": rows}


def run_test4_multimode(device: torch.device) -> Dict[str, Any]:
    print("\n=== TEST 4 (P0-3 Boundary): K=4 Multi-Mode Selective SSM Stress Test ===", flush=True)
    rows = []
    specs = [
        ("continuous", "perturbative",   64),
        ("continuous", "large_span",     64),
        ("continuous", "strong_noncomm", 64),
        ("continuous", "strong_noncomm", 128),
        ("discrete",   "perturbative",   64),
        ("discrete",   "large_span",     64),
        ("discrete",   "strong_noncomm", 64),
        ("discrete",   "strong_noncomm", 128),
    ]
    for mode_time, regime, n in specs:
        inst = make_multimode_ssm_instance(n=n, K=4, regime=regime, mode_time=mode_time, seed=101)
        print(f"\n--- Multi-Mode K=4 ({mode_time}, {regime}, n={n}) comm={inst['max_normalized_commutator']:.3f} disp={inst['max_relative_dispersion']:.3f} ---", flush=True)
        entry: Dict[str, Any] = {
            "mode_time": mode_time, "regime": regime, "n": n, "K": 4,
            "deltas": inst["deltas"], "eta": inst["eta"],
            "max_normalized_commutator": inst["max_normalized_commutator"],
            "max_relative_dispersion": inst["max_relative_dispersion"],
            "arms": {},
        }
        for method in ["schurkyp", "ruiz_p"]:
            res = solve_multimode_pdhg(inst, device=device, method=method, max_iters=2000, tol_stop=1e-5, check_every=25)
            entry["arms"][method] = res
            h5 = res["hit_1e5"]
            print(
                f"  [{method:8s}] t_opt={res['t_opt']:.4f} | set={res['T_setup_s']:.2f}s sol={res['T_solve_s']:.2f}s "
                f"it={res['iters']} (1e-5@{h5['iter'] if h5 else '-'}) L_op={res['L_op']:.1f} kkt_rel={res['kkt_orig']['kkt_rel']:.1e}",
                flush=True,
            )
        rows.append(entry)
    return {"multimode_ssm": rows}


def main():
    t_all_0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    print(f"=== AR102-08 Part 0 Probe (with Review #77 P0-1..P0-4) on {gpu_name} ===", flush=True)

    out_path = os.environ.get("PART0_OUT_JSON", "/home/ma-user/work/qll/ar-exp/AR102-08/part0_probe_results.json")
    payload: Dict[str, Any] = {
        "meta": {
            "idea_id": "AR102-08",
            "stage": "part0_kill_check_p0_patched",
            "review_ref": "external_review_77_P0_1_to_4",
            "gpu_name": gpu_name,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "dtype": "torch.float64",
            "allow_tf32": False,
            "seed": 101,
        }
    }

    payload.update(run_test1_roofline(device))
    atomic_write_json(out_path, payload)

    payload.update(run_test2_and_3(device))
    atomic_write_json(out_path, payload)

    payload.update(run_test4_multimode(device))
    total_s = time.perf_counter() - t_all_0
    payload["meta"]["total_wall_seconds"] = total_s
    payload["meta"]["total_gpu_hours"] = total_s / 3600.0
    payload["meta"]["peak_vram_gb"] = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
    atomic_write_json(out_path, payload)
    print(f"\n=== DONE Part 0 Probe in {total_s:.1f}s ({total_s/3600.0:.4f} GPUh), peak_vram={payload['meta']['peak_vram_gb']:.2f} GB ===", flush=True)


if __name__ == "__main__":
    main()
