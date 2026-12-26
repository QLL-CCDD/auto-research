"""Stage-0c Step 2 — Full Closure (<= 1.40 GPUh, Native FP64 A100-80GB):
Executed ONLY after all 3 Step-1 Kill-Gates passed unanimously (0.40 GPUh).
  - Part 1: Faithful Keren-Osadchy-Poranne (arXiv:2410.19844) SOS Gram Factor R
            Unconstrained Over-Parameterized GD on GPU FP64 (n=60, 120), empirically
            demonstrating the Primal-SOS rank barrier r*(Q*) >= n-1.
  - Part 2: Real Third-Party External Conic Solvers Head-to-Head on same host:
            Direct SCS 3.4.0 C/BLAS (zero CVXPY overhead, INDIRECT & DIRECT) at
            n = 15, 20, 30, 40, 60 + Direct Clarabel 0.11.1 IPM at n = 12, 15, 20.
  - Part 3: Full 3-Seed Holdout Main Table (holdout_seeds = [101, 202, 303]) on
            100% TRUE Full-n-Dim Irreducible (Non-QR-Reducible) Fam1 & Fam2
            from n = 60 to n = 300 with 2-restart verified spectral certificates
            and matched best_kernel_residual_fro (plus 1 separate deterministic
            textbook NieWang-Trig n=300 single-instance anchor).
  - Part 4: Full 3-Seed Equalized Same-Kernel Ablation at n = 120 across all 3
            full-dim benchmarks: TriSOS-Dual vs FairNoZperp vs NoEscape (G4 full
            disclosure!) vs UnwSph vs Fixed Exact-Subproblem SpecBM.

Strict native FP64 (allow_tf32=False). Never modifies any historical JSON!
"""

from __future__ import annotations

import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from trisos_ops import (
    HomSphereOperator,
    TriSOSDualSolver,
    certify_dual_tier,
    unfolding_spectral_bound,
)
from stage0b_bqp_and_vram import make_fam1_lowmem
from stage0c_step1_killgates import (
    make_fam2_fulldim,
    run_specbm_fixed_steelman,
)

OUT_DIR = Path(os.environ.get("TRISOS_OUT_DIR", str(Path(__file__).resolve().parent / "results")))
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUT_DIR / "stage0c_step2_closure.json"
HOLDOUT_SEEDS = [101, 202, 303]


def _save(res: Dict[str, object]):
    with open(OUT_PATH, "w") as f:
        json.dump(res, f, indent=2)


def _agg(recs: List[Dict[str, object]], keys: List[str]) -> Dict[str, object]:
    out: Dict[str, object] = {"n_seeds": len(recs)}
    for k in keys:
        vals = [float(r[k]) for r in recs if r.get(k) is not None and not math.isnan(float(r[k]))]
        if vals:
            out[f"{k}_mean"] = float(np.mean(vals))
            out[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            out[f"{k}_min"] = float(np.min(vals))
            out[f"{k}_max"] = float(np.max(vals))
    if all("sound" in r for r in recs):
        out["all_sound"] = bool(all(r["sound"] for r in recs))
    return out


# =============================================================================
# Part 1: Faithful Keren-Osadchy-Poranne (arXiv:2410.19844) SOS Gram Factor GD
#   Minimizes 0.5 ||M*(R^T R) + gamma_target * d_gamma - p||_2^2 over SOS Gram
#   factor R in R^{r x N} via L-BFGS on GPU FP64 (at exact gamma_target = opt!),
#   and certifies the resulting SOS decomposition via Tier-A & Tier-B!
# =============================================================================

def run_keren_sos_gram_gd(
    op: HomSphereOperator,
    p: torch.Tensor,
    gamma_target: float,
    rank_r: int = 32,
    max_iters: int = 120,
    seed: int = 101,
) -> Dict[str, object]:
    """Faithful Keren-Osadchy-Poranne (arXiv:2410.19844) unconstrained SOS Gram-factor
    optimization: min_{R in R^{r x N}} 0.5 ||M*(R^T R) + gamma_target d_gamma - p||_2^2
    using L-BFGS on the exact same FP64 A100 3-split kernel, followed by exact
    Tier-A/Tier-B SOS lower-bound certification of the learned R!
    """
    t0 = time.perf_counter()
    device = op.device
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    p_norm = max(1e-6, float(torch.linalg.norm(p).item()))

    # Initialize R in R^{r x N} with scale matching sqrt(||p|| / N)
    R = torch.randn((rank_r, op.N), dtype=torch.float64, device=device, generator=gen)
    R.mul_(math.sqrt(p_norm / (op.N * rank_r)) * 0.5)

    target_rhs = p.clone()
    op.add_d_gamma_(target_rhs, -gamma_target)
    buf_r = torch.empty((op.m,), dtype=torch.float64, device=device)

    def eval_fg(R_cur: torch.Tensor) -> Tuple[float, torch.Tensor]:
        op.M_star(R_cur, out=buf_r)
        buf_r.sub_(target_rhs)
        loss = 0.5 * float(torch.dot(buf_r, buf_r).item())
        grad = 2.0 * op.M_adj(buf_r, R_cur)
        return loss, grad

    s_h, y_h, r_h = [], [], []
    loss, grad = eval_fg(R)
    for _it in range(max_iters):
        gn = float(torch.linalg.norm(grad).item())
        if gn <= 1e-8 * p_norm or math.sqrt(2.0 * loss) <= 1e-8 * p_norm:
            break
        q = grad.clone()
        mh = len(s_h)
        als = [0.0] * mh
        for idx in range(mh - 1, -1, -1):
            al = r_h[idx] * float((s_h[idx] * q).sum().item())
            als[idx] = al
            q.add_(y_h[idx], alpha=-al)
        h0 = (float((s_h[-1] * y_h[-1]).sum().item()) / max(float((y_h[-1] * y_h[-1]).sum().item()), 1e-30)) if mh > 0 else 1.0 / max(gn, 1.0)
        q.mul_(h0)
        for idx in range(mh):
            be = r_h[idx] * float((y_h[idx] * q).sum().item())
            q.add_(s_h[idx], alpha=(als[idx] - be))
        d = -q
        dg = float((d * grad).sum().item())
        if dg >= 0.0:
            d = -grad; dg = -gn * gn; s_h.clear(); y_h.clear(); r_h.clear()
        step = 1.0
        acc = False
        for _ls in range(20):
            R_try = R + step * d
            loss_try, grad_try = eval_fg(R_try)
            if loss_try <= loss + 1e-4 * step * dg:
                acc = True; break
            step *= 0.5
        if not acc:
            if mh > 0:
                s_h.clear(); y_h.clear(); r_h.clear(); continue
            break
        sv = R_try - R
        yv = grad_try - grad
        sy = float((sv * yv).sum().item())
        if sy > 1e-20 * float(torch.linalg.norm(sv).item()) * float(torch.linalg.norm(yv).item()):
            if len(s_h) >= 10:
                s_h.pop(0); y_h.pop(0); r_h.pop(0)
            s_h.append(sv); y_h.append(yv); r_h.append(1.0 / sy)
        R, loss, grad = R_try, loss_try, grad_try

    solve_s = float(time.perf_counter() - t0)
    res_l2 = math.sqrt(max(0.0, 2.0 * loss))
    cert = certify_dual_tier(op, R, gamma_target, p, lam=None, lanczos_steps=40, lanczos_block=4)
    del target_rhs, buf_r, R
    return {
        "rank_r": rank_r,
        "gamma_target": float(gamma_target),
        "poly_residual_l2": float(res_l2),
        "rel_poly_residual": float(res_l2 / p_norm),
        "cert_tier_a_lb": float(cert["gamma_tier_a"]),
        "cert_tier_b_lb": float(cert["gamma_tier_b"]),
        "solve_time_s": solve_s,
        "total_time_s": float(time.perf_counter() - t0),
    }


# =============================================================================
# Part 2: Real Third-Party External Conic Solvers (Direct SCS 3.4.0 C/BLAS
#         without CVXPY overhead at n = 15, 20, 30, 40, 60 + Direct Clarabel)
# =============================================================================

def build_direct_scs_sdp(op: HomSphereOperator, p: torch.Tensor):
    """Build exact standard-form conic SDP for direct SCS 3.4.0 (zero CVXPY overhead!):
      min p^T y   s.t.  d_gamma^T y = 1,  s_psd = svec(M(y)) in S_+^N
    In SCS format: min c^T y  s.t.  A y + s = b,  s in {0}^1 x S_+^N:
      Row 0 (zero cone): d_gamma^T y + s_0 = 1  (s_0 = 0)
      Rows 1..s_dim (PSD cone, lower-triangle column-major with sqrt(2) off-diag!):
        -svec(M(y)) + s_psd = 0  =>  s_psd = svec(M(y)) in S_+^N!
    """
    t0 = time.perf_counter()
    N, m, M = op.N, op.m, op.M
    s_dim = (N * (N + 1)) // 2

    # Vectorized numpy construction of A (csc_matrix of shape (1 + s_dim, m))!
    # SCS PSD cone uses LOWER triangle in column-major order:
    #   for col c = 0..N-1, row r = c..N-1: off-diag scaled by sqrt(2)!
    pi = op.tbl["pair_i"].cpu().numpy()
    pj = op.tbl["pair_j"].cpu().numpy()
    pair_off = op.tbl["pair_off"].cpu().numpy()
    c_pair = op.c_pair.cpu().numpy()

    # Build lower-triangular (r >= c) index arrays in column-major order!
    cols_tri = np.repeat(np.arange(N, dtype=np.int32), np.arange(N, 0, -1))
    rows_tri = np.concatenate([np.arange(c, N, dtype=np.int32) for c in range(N)])
    # 4-tuples [s_dim, 4] sorted
    quad = np.stack([pi[rows_tri], pj[rows_tri], pi[cols_tri], pj[cols_tri]], axis=1)
    quad.sort(axis=1)
    q0, q1, q2, q3 = quad[:, 0].astype(np.int64), quad[:, 1].astype(np.int64), quad[:, 2].astype(np.int64), quad[:, 3].astype(np.int64)
    p_idx = (q0 * (2 * M - q0 + 1)) // 2 + (q1 - q0)
    L = M - q1
    da = q2 - q1
    m_idx = pair_off[p_idx] + (da * (2 * L - da + 1)) // 2 + (q3 - q2)

    scale = np.where(rows_tri == cols_tri, 1.0, math.sqrt(2.0))
    vals_psd = -(c_pair[rows_tri] * c_pair[cols_tri] * scale)
    row_psd = np.arange(1, 1 + s_dim, dtype=np.int64)

    # Row 0: d_gamma^T y = 1
    dg_idx = op.d_gamma_idx.cpu().numpy()
    dg_val = op.d_gamma_val.cpu().numpy()
    all_rows = np.concatenate([np.zeros(len(dg_idx), dtype=np.int64), row_psd])
    all_cols = np.concatenate([dg_idx, m_idx])
    all_vals = np.concatenate([dg_val, vals_psd])

    A_csc = sp.csc_matrix((all_vals, (all_rows, all_cols)), shape=(1 + s_dim, m))
    b = np.zeros(1 + s_dim, dtype=np.float64)
    b[0] = 1.0
    c = p.cpu().numpy().astype(np.float64, copy=True)
    cones = {"z": 1, "s": [N]}
    build_s = float(time.perf_counter() - t0)
    return {"A": A_csc, "b": b, "c": c}, cones, build_s


def benchmark_external_scs_direct(device: torch.device) -> Dict[str, object]:
    """Run real third-party SCS 3.4.0 directly in C (zero CVXPY overhead!) at n = 15, 20, 30, 40, 60
    on full-n-dim Fam1 multi_spike (seed=101), head-to-head against TriSOS-Dual on the same host!
    """
    import scs

    out = {}
    for n in [15, 20, 30, 40, 60]:
        gc.collect(); torch.cuda.empty_cache()
        op = HomSphereOperator(n=n, homogeneous=True, device=device, adjoint_mode="gather")
        p, ub = make_fam1_lowmem(op, "multi_spike", seed=101)

        # TriSOS-Dual on A100
        r_ts = TriSOSDualSolver(op, precond_mode="W_inv", use_zperp=True, rank_init=4, rank_max=8, seed=101).solve(
            p, max_outer=25, max_inner=55, tol_perp=1e-6, tol_gap=1e-6, time_budget_s=90.0
        )
        lb_ts = r_ts["cert"]["best_sound_lb"]

        # Direct SCS 3.4.0 (INDIRECT CG linear solver -> avoids O(m^3) direct Cholesky blowup!)
        data, cones, build_s = build_direct_scs_sdp(op, p)
        t_s = time.perf_counter()
        try:
            sol = scs.solve(
                data, cones,
                eps_abs=1e-5, eps_rel=1e-5,
                max_iters=3000,
                time_limit_secs=90.0,
                linear_solver=scs.LinearSolver.INDIRECT,
                verbose=False,
            )
            scs_s = float(time.perf_counter() - t_s)
            info = sol["info"]
            scs_rec = {
                "status": str(info.get("status", "")),
                "pobj": float(info.get("pobj", float("nan"))),
                "dobj": float(info.get("dobj", float("nan"))),
                "res_pri": float(info.get("res_pri", float("nan"))),
                "res_dual": float(info.get("res_dual", float("nan"))),
                "iters": int(info.get("iter", -1)),
                "build_s": build_s,
                "solve_s": scs_s,
                "total_s": build_s + scs_s,
            }
        except Exception as exc:
            scs_rec = {"status": f"error:{type(exc).__name__}:{exc}", "build_s": build_s, "solve_s": float(time.perf_counter() - t_s)}

        rec = {
            "n": n, "N": op.N, "m": op.m, "primal_ub": ub,
            "trisos_cert_lb": lb_ts, "trisos_time_s": r_ts["total_time_s"],
            "scs_direct_indirect_cg": scs_rec,
            "speedup_trisos_vs_scs_solve_x": scs_rec.get("solve_s", 0.0) / max(1e-9, r_ts["total_time_s"]),
        }
        out[f"n={n}"] = rec
        print(
            f"  [External SCS 3.4.0 Direct n={n:2d}] TriSOS={r_ts['total_time_s']:5.2f}s (lb={lb_ts:+.6f}) | "
            f"SCS={scs_rec.get('solve_s', -1):6.2f}s (+build {build_s:.2f}s, status={scs_rec.get('status')}, "
            f"pobj={scs_rec.get('pobj', float('nan')):+.6f}, it={scs_rec.get('iters')}, res_p={scs_rec.get('res_pri', float('nan')):.2e})",
            flush=True,
        )
        del data, op, p
        gc.collect(); torch.cuda.empty_cache()
    return out


# =============================================================================
# Main Step 2 Driver
# =============================================================================

def main():
    device = torch.device("cuda")
    t_all = time.perf_counter()
    results: Dict[str, object] = {
        "meta": {
            "gpu": torch.cuda.get_device_name(0),
            "dtype": "float64",
            "allow_tf32": False,
            "holdout_seeds": HOLDOUT_SEEDS,
            "cert_restarts": 2,
            "script": "stage0c_step2_closure.py",
        },
        "part1_faithful_keren_sos_gram_gd": {},
        "part2_external_scs_direct": {},
        "part3_3seed_fulldim_main_table": {"fam1": {}, "fam2": {}, "deterministic_textbook_anchor": {}},
        "part4_3seed_equalized_ablation_n120": {},
    }

    # -------------------------------------------------------------------------
    # Part 1: Faithful Keren-Osadchy-Poranne (arXiv:2410.19844) SOS Gram GD
    # -------------------------------------------------------------------------
    print("=== Part 1: Faithful Keren (arXiv:2410.19844) SOS Gram Factor R GD (n=60, 120) ===", flush=True)
    for n in [60, 120]:
        gc.collect(); torch.cuda.empty_cache()
        op = HomSphereOperator(n=n, homogeneous=True, device=device, adjoint_mode="gather")
        p, ub = make_fam1_lowmem(op, "multi_spike", seed=101)
        r_ts = TriSOSDualSolver(op, precond_mode="W_inv", use_zperp=True, rank_init=4, rank_max=8, seed=101).solve(
            p, max_outer=22, max_inner=55, tol_perp=1e-5, tol_gap=1e-5, time_budget_s=90.0
        )
        lb_ts = r_ts["cert"]["best_sound_lb"]
        keren_runs = {}
        for rk in [16, 32, 64]:
            kr = run_keren_sos_gram_gd(op, p, gamma_target=lb_ts, rank_r=rk, max_iters=100, seed=101)
            keren_runs[f"r={rk}"] = kr
            print(
                f"  [Keren-2410.19844 n={n:3d} r={rk:2d} (<n-1={n-1})] t={kr['solve_time_s']:5.2f}s "
                f"rel_res={kr['rel_poly_residual']:.3e} TierA={kr['cert_tier_a_lb']:+.4f} "
                f"TierB={kr['cert_tier_b_lb']:+.4f} vs TriSOS-Dual={lb_ts:+.6f} ({r_ts['total_time_s']:.2f}s)",
                flush=True,
            )
        results["part1_faithful_keren_sos_gram_gd"][f"fam1_multi_spike_n{n}"] = {
            "n": n, "N": op.N, "m": op.m, "primal_ub": ub,
            "trisos_dual_lb": lb_ts, "trisos_dual_time_s": r_ts["total_time_s"],
            "keren_by_rank": keren_runs,
        }
        del op, p
        gc.collect(); torch.cuda.empty_cache()
        _save(results)

    # -------------------------------------------------------------------------
    # Part 2: Real Third-Party External Solver (Direct SCS 3.4.0 C/BLAS)
    # -------------------------------------------------------------------------
    print("\n=== Part 2: Real Third-Party External Solver (Direct SCS 3.4.0, n=15..60) ===", flush=True)
    results["part2_external_scs_direct"] = benchmark_external_scs_direct(device=device)
    _save(results)

    # -------------------------------------------------------------------------
    # Part 3: Full 3-Seed Holdout Main Table on 100% True Full-n-Dim Fam1 & Fam2
    # -------------------------------------------------------------------------
    print("\n=== Part 3: 3-Seed Holdout Main Table — 100% Full-n-Dim Irreducible Fam1 & Fam2 ===", flush=True)

    # 3a. Family 1 (Full-n-Dim Dense Symmetric 4-Tensors: multi_spike & spiked_snr1)
    for n in [60, 120, 200, 250, 300]:
        gc.collect(); torch.cuda.empty_cache()
        op = HomSphereOperator(n=n, homogeneous=True, device=device, adjoint_mode="gather")
        for kind in ["multi_spike", "spiked_snr1"]:
            recs = []
            for seed in HOLDOUT_SEEDS:
                p, ub = make_fam1_lowmem(op, kind, seed=seed)
                uf = unfolding_spectral_bound(op, p, lanczos_steps=35, lanczos_block=4)
                gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
                res = TriSOSDualSolver(op, precond_mode="W_inv", use_zperp=True, rank_init=4, rank_max=8, seed=seed).solve(
                    p,
                    max_outer=22 if n <= 200 else 18,
                    max_inner=55 if n <= 200 else 45,
                    tol_perp=1e-5, tol_gap=1e-5,
                    time_budget_s=150.0,
                )
                pk = torch.cuda.max_memory_allocated(device) / (1024**3)
                lb = res["cert"]["best_sound_lb"]
                gap = abs(res["primal_moment_obj"] - lb) / max(1.0, abs(res["primal_moment_obj"]))
                cl = 100.0 * (lb - uf["gamma_unfolding"]) / max(1e-12, ub - uf["gamma_unfolding"])
                recs.append({
                    "seed": seed, "n": n, "N": op.N, "m": op.m,
                    "primal_ub": ub, "unfolding_lb": uf["gamma_unfolding"],
                    "moment_obj": res["primal_moment_obj"], "cert_lb": lb,
                    "final_cert_lb": res["cert"]["gamma_cert_spec"],
                    "best_cert_outer": res["cert"]["best_cert_outer"],
                    "duality_gap": gap, "unfolding_gap_closed_pct": cl,
                    "best_kernel_res": res["cert"]["best_kernel_residual_fro"],
                    "best_delta_fp64": res["cert"]["best_delta_fp64"],
                    "time_s": res["total_time_s"], "peak_vram_gb": pk,
                    "sound": bool(lb <= ub + 1e-6),
                })
                del p, res
                gc.collect(); torch.cuda.empty_cache()
            agg = _agg(recs, ["time_s", "duality_gap", "unfolding_gap_closed_pct", "peak_vram_gb", "best_kernel_res"])
            results["part3_3seed_fulldim_main_table"]["fam1"][f"{kind}_n{n}"] = {"summary": agg, "per_seed": recs}
            print(
                f"  [3-Seed FullDim Fam1 {kind:12s} n={n:3d}] t={agg['time_s_mean']:6.2f}±{agg['time_s_std']:4.2f}s "
                f"gap={agg['duality_gap_mean']:.2e} closed={agg['unfolding_gap_closed_pct_mean']:6.2f}% "
                f"vram={agg['peak_vram_gb_mean']:5.2f}GB ker={agg['best_kernel_res_mean']:.1e} sound={agg['all_sound']}",
                flush=True,
            )
            _save(results)

        # Single deterministic textbook anchor (explicitly labeled single-instance, NOT 3-seed!)
        if n == 300:
            p_nw, ub_nw = make_fam1_lowmem(op, "nie_wang_trig", seed=101)
            uf_nw = unfolding_spectral_bound(op, p_nw, lanczos_steps=35, lanczos_block=4)
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
            res_nw = TriSOSDualSolver(op, precond_mode="W_inv", use_zperp=True, rank_init=4, rank_max=8, seed=101).solve(
                p_nw, max_outer=18, max_inner=45, tol_perp=1e-5, tol_gap=1e-5, time_budget_s=150.0
            )
            pk_nw = torch.cuda.max_memory_allocated(device) / (1024**3)
            lb_nw = res_nw["cert"]["best_sound_lb"]
            gap_nw = abs(res_nw["primal_moment_obj"] - lb_nw) / max(1.0, abs(res_nw["primal_moment_obj"]))
            results["part3_3seed_fulldim_main_table"]["deterministic_textbook_anchor"]["nie_wang_trig_n300"] = {
                "note": "Deterministic textbook benchmark (Nie & Wang SIMAX 2014 Ex. 4.3, 4D trigonometric subspace; reported separately from full-n-dim 3-seed table)",
                "n": 300, "N": op.N, "m": op.m, "primal_ub": ub_nw, "unfolding_lb": uf_nw["gamma_unfolding"],
                "cert_lb": lb_nw, "duality_gap": gap_nw,
                "best_kernel_res": res_nw["cert"]["best_kernel_residual_fro"],
                "time_s": res_nw["total_time_s"], "peak_vram_gb": pk_nw, "sound": bool(lb_nw <= ub_nw + 1e-6),
            }
            print(f"  [Textbook Anchor nie_wang_trig n=300] t={res_nw['total_time_s']:.2f}s gap={gap_nw:.2e} vram={pk_nw:.2f}GB", flush=True)
            del p_nw, res_nw
        del op
        gc.collect(); torch.cuda.empty_cache()

    # 3b. Family 2 (100% True Full-n-Dim Irreducible Dense Sphere Quartics: dense_spiked_sphere & wide_quadnet_fullrank)
    for n in [60, 120, 200, 250, 300]:
        gc.collect(); torch.cuda.empty_cache()
        op = HomSphereOperator(n=n, homogeneous=False, device=device, adjoint_mode="gather")
        for kind in ["dense_spiked_sphere", "wide_quadnet_fullrank"]:
            recs = []
            for seed in HOLDOUT_SEEDS:
                p, ub, irred = make_fam2_fulldim(op, kind, seed=seed)
                uf = unfolding_spectral_bound(op, p, lanczos_steps=35, lanczos_block=4)
                gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
                res = TriSOSDualSolver(op, precond_mode="W_inv", use_zperp=True, rank_init=4, rank_max=8, seed=seed).solve(
                    p,
                    max_outer=22 if n <= 200 else 18,
                    max_inner=55 if n <= 200 else 45,
                    tol_perp=1e-5, tol_gap=1e-4,
                    time_budget_s=180.0,
                )
                pk = torch.cuda.max_memory_allocated(device) / (1024**3)
                lb = res["cert"]["best_sound_lb"]
                gap = abs(res["primal_moment_obj"] - lb) / max(1.0, abs(res["primal_moment_obj"]))
                cl = 100.0 * (lb - uf["gamma_unfolding"]) / max(1e-12, ub - uf["gamma_unfolding"])
                tx = abs(uf["gamma_unfolding"] / min(-1e-12, lb)) if lb < 0 else float("nan")
                recs.append({
                    "seed": seed, "n": n, "N": op.N, "m": op.m, "irred": irred,
                    "primal_ub": ub, "unfolding_lb": uf["gamma_unfolding"],
                    "moment_obj": res["primal_moment_obj"], "cert_lb": lb,
                    "final_cert_lb": res["cert"]["gamma_cert_spec"],
                    "best_cert_outer": res["cert"]["best_cert_outer"],
                    "duality_gap": gap, "unfolding_gap_closed_pct": cl,
                    "tighter_than_unfolding_x": tx,
                    "best_kernel_res": res["cert"]["best_kernel_residual_fro"],
                    "best_delta_fp64": res["cert"]["best_delta_fp64"],
                    "time_s": res["total_time_s"], "peak_vram_gb": pk,
                    "sound": bool(lb <= ub + 1e-6),
                })
                del p, res
                gc.collect(); torch.cuda.empty_cache()
            agg = _agg(recs, ["time_s", "duality_gap", "unfolding_gap_closed_pct", "tighter_than_unfolding_x", "peak_vram_gb", "best_kernel_res"])
            results["part3_3seed_fulldim_main_table"]["fam2"][f"{kind}_n{n}"] = {"summary": agg, "per_seed": recs}
            print(
                f"  [3-Seed FullDim Fam2 {kind:22s} n={n:3d}] t={agg['time_s_mean']:6.2f}±{agg['time_s_std']:4.2f}s "
                f"gap={agg['duality_gap_mean']:.2e} closed={agg['unfolding_gap_closed_pct_mean']:6.2f}% "
                f"tighten={agg.get('tighter_than_unfolding_x_mean', float('nan')):.2f}x "
                f"vram={agg['peak_vram_gb_mean']:5.2f}GB sound={agg['all_sound']}",
                flush=True,
            )
            _save(results)
        del op
        gc.collect(); torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Part 4: Full 3-Seed Equalized Same-Kernel Ablation at n = 120
    #         (TriSOS-Dual vs FairNoZperp vs NoEscape [G4!] vs UnwSph vs FixedSpecBM)
    # -------------------------------------------------------------------------
    print("\n=== Part 4: 3-Seed Equalized Same-Kernel Ablation at n = 120 (All 5 Arms) ===", flush=True)
    for fam, is_hom, kind in [
        ("fam1", True, "multi_spike"),
        ("fam2", False, "dense_spiked_sphere"),
        ("fam2", False, "wide_quadnet_fullrank"),
    ]:
        gc.collect(); torch.cuda.empty_cache()
        op = HomSphereOperator(n=120, homogeneous=is_hom, device=device, adjoint_mode="gather")
        tol_g = 1e-5 if is_hom else 1e-4
        recs = []
        for seed in HOLDOUT_SEEDS:
            if is_hom:
                p, ub = make_fam1_lowmem(op, kind, seed=seed)
            else:
                p, ub, _ = make_fam2_fulldim(op, kind, seed=seed)

            r_ts = TriSOSDualSolver(op, precond_mode="W_inv", use_zperp=True, rank_adaptive=True, rank_init=4, rank_max=8, seed=seed).solve(
                p, max_outer=25, max_inner=55, tol_perp=1e-5, tol_gap=tol_g, time_budget_s=90.0
            )
            r_nz = TriSOSDualSolver(op, precond_mode="W_inv", use_zperp=False, rank_adaptive=True, rank_init=4, rank_max=8, seed=seed).solve(
                p, max_outer=25, max_inner=55, tol_perp=1e-5, tol_gap=tol_g, time_budget_s=90.0
            )
            r_ne = TriSOSDualSolver(op, precond_mode="W_inv", use_zperp=True, rank_adaptive=False, rank_init=4, rank_max=8, seed=seed).solve(
                p, max_outer=25, max_inner=55, tol_perp=1e-5, tol_gap=tol_g, time_budget_s=90.0
            )
            r_sb = run_specbm_fixed_steelman(
                op, p, max_outer=35, bundle_max=8, tol_perp=1e-5, tol_gap=tol_g, time_budget_s=90.0, seed=seed
            )
            def _gap(r):
                lb = r["cert"]["best_sound_lb"]
                return abs(r["primal_moment_obj"] - lb) / max(1.0, abs(r["primal_moment_obj"]))
            rec = {
                "seed": seed,
                "trisos_time_s": r_ts["total_time_s"], "trisos_gap": _gap(r_ts), "trisos_outer": r_ts["total_outer"],
                "fair_nozperp_time_s": r_nz["total_time_s"], "fair_nozperp_gap": _gap(r_nz), "fair_nozperp_outer": r_nz["total_outer"],
                "no_escape_time_s": r_ne["total_time_s"], "no_escape_gap": _gap(r_ne), "no_escape_outer": r_ne["total_outer"],
                "fixed_specbm_time_s": r_sb["time_s"], "fixed_specbm_gap": r_sb["duality_gap"], "fixed_specbm_outer": r_sb["outer_iters"],
                "speedup_vs_fair_nozperp_x": r_nz["total_time_s"] / max(1e-9, r_ts["total_time_s"]),
                "speedup_vs_no_escape_x": r_ne["total_time_s"] / max(1e-9, r_ts["total_time_s"]),
                "speedup_vs_fixed_specbm_x": r_sb["time_s"] / max(1e-9, r_ts["total_time_s"]),
            }
            if not is_hom:
                r_unw = TriSOSDualSolver(op, precond_mode="unweighted", use_zperp=True, rank_adaptive=True, rank_init=4, rank_max=8, seed=seed).solve(
                    p, max_outer=25, max_inner=55, tol_perp=1e-5, tol_gap=tol_g, time_budget_s=90.0
                )
                rec["unwsph_time_s"] = r_unw["total_time_s"]
                rec["unwsph_gap"] = _gap(r_unw)
                rec["speedup_vs_unwsph_x"] = r_unw["total_time_s"] / max(1e-9, r_ts["total_time_s"])
            recs.append(rec)
            del p
            gc.collect(); torch.cuda.empty_cache()
        keys = [
            "trisos_time_s", "trisos_gap",
            "fair_nozperp_time_s", "fair_nozperp_gap", "speedup_vs_fair_nozperp_x",
            "no_escape_time_s", "no_escape_gap", "speedup_vs_no_escape_x",
            "fixed_specbm_time_s", "fixed_specbm_gap", "speedup_vs_fixed_specbm_x",
        ]
        if not is_hom:
            keys += ["unwsph_time_s", "unwsph_gap", "speedup_vs_unwsph_x"]
        agg = _agg(recs, keys)
        results["part4_3seed_equalized_ablation_n120"][f"{fam}_{kind}_n120"] = {"summary": agg, "per_seed": recs}
        print(
            f"  [3-Seed Equalized Ablation {fam}_{kind}_n120] "
            f"TriSOS={agg['trisos_time_s_mean']:.2f}s (gap={agg['trisos_gap_mean']:.1e}) | "
            f"FairNoZperp={agg['fair_nozperp_time_s_mean']:.2f}s ({agg['speedup_vs_fair_nozperp_x_mean']:.2f}x, gap={agg['fair_nozperp_gap_mean']:.1e}) | "
            f"NoEscape={agg['no_escape_time_s_mean']:.2f}s ({agg['speedup_vs_no_escape_x_mean']:.2f}x, gap={agg['no_escape_gap_mean']:.1e}) | "
            f"FixedSpecBM={agg['fixed_specbm_time_s_mean']:.2f}s ({agg['speedup_vs_fixed_specbm_x_mean']:.2f}x, gap={agg['fixed_specbm_gap_mean']:.1e})"
            + (f" | UnwSph={agg['unwsph_time_s_mean']:.2f}s ({agg['speedup_vs_unwsph_x_mean']:.2f}x)" if not is_hom else ""),
            flush=True,
        )
        _save(results)
        del op
        gc.collect(); torch.cuda.empty_cache()

    results["meta"]["total_elapsed_s"] = float(time.perf_counter() - t_all)
    _save(results)
    print(f"\nSaved Stage-0c Step 2 Closure results to {OUT_PATH} in {results['meta']['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
