"""Decisive Stage-0a Oracle Ceiling & Minimax-Envelope Falsification Test (AR107-08, A100 FP64).

Eliminates ALL implementation/learning confounds to measure the TRUE theoretical ceiling of
piecewise-constant WMT-HMC against the 3 lethal lockstep GPU steelmen:
  - Global LR-Fisher ChEES-HMC (2603.18845 + Hoffman ChEES-HMC)
  - 5-line Scalar-Step-GIST + Global LR-Fisher M0 (2404.15253)
  - Diagonal-Local-WMT (r=0)

Tests FOUR decisive regimes on same physical A100-80GB in native FP64:
  1. B2-1D: 1D Rotating Curved Valley (d=256, k=1, r=16, kappa=1e4) — BEST POSSIBLE rotating regime!
            Tests Oracle 1D u-gating + Exact Minimax Region-Averaged Envelope Hessian E_c[H(u)]
            (vs Point Hessian at centroid, isolating the exact (kappa*sin^2(dtheta))^2 wall!).
  2. B2-2D: 2D Rotating Curved Valley (d=256, k=2, r=16, kappa=1e4) — Oracle 2D u-gating + Envelope.
  3. B3-Hard: High-Contrast Nonlinear 2D Darcy PDE (16x16, d=256, contrast=2.5, sigma=0.005) —
            Learned Centered-Fisher Envelope WMT-HMC (independent smooth junction vs sym_min)
            vs Global ChEES-HMC, Scalar-Step-GIST, Diag-Local (r=0).
  4. B1-Oracle: d=256 Rotated Multiscale Funnel with EXACT Oracle 1D v-gating & Oracle exact
            local metrics M_c = exp(-v_c) (I - u u^T) + m_vv u u^T (C=16, S=4, L=6).
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from baselines_hmc import run_global_lrfisher_chees_hmc, run_scalar_step_gist
from diagnostics import bulk_and_tail_ess, normal_calibration_metrics, split_rhat
from targets import CoupledCurvedValley, NonlinearDarcy2D, RotatedMultiscaleFunnel
from wmt_core import (
    LRDiagAtlas,
    LRDiagMetric,
    ScoreScaleGate,
    enforce_fp64,
    fit_lr_fisher,
    fit_score_scale_gate,
    wmt_hmc_step,
)


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _metric_from_dense_spd(H_avg: torch.Tensor, r: int) -> LRDiagMetric:
    """Exact rank-r-plus-bulk-diagonal projection of a dense SPD matrix H_avg (oracle microscope only)."""
    d = H_avg.shape[0]
    ev, evec = torch.linalg.eigh(0.5 * (H_avg + H_avg.T))
    ev = torch.clamp(ev, min=1e-6)
    # Bulk diagonal = median eigenvalue
    bulk = float(torch.median(ev).item())
    D = torch.full((d,), bulk, dtype=torch.float64, device=H_avg.device)
    if r == 0:
        return LRDiagMetric(
            D=torch.clamp(torch.diag(H_avg), min=1e-6),
            Q=torch.zeros((d, 0), dtype=torch.float64, device=H_avg.device),
            lam=torch.ones((0,), dtype=torch.float64, device=H_avg.device),
        )
    rel = ev / bulk
    scores = torch.abs(torch.log(rel))
    k_sel = min(r, d)
    top_idx = torch.topk(scores, k=k_sel, largest=True).indices
    order = torch.argsort(rel[top_idx], descending=True)
    top_idx = top_idx[order]
    Q = evec[:, top_idx].contiguous()
    lam = rel[top_idx].contiguous()
    return LRDiagMetric(D=D, Q=Q, lam=lam)


def _adapt_and_run_wmt(
    target,
    atlas: LRDiagAtlas,
    gate: ScoreScaleGate,
    q_init: torch.Tensor,
    S: int,
    L_seg: int,
    junction_mode: str,
    n_adapt: int = 150,
    n_sample: int = 600,
    target_acc: float = 0.72,
    seed: int = 42,
) -> Dict[str, Any]:
    device = target.device
    B, d = q_init.shape
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    atlas = LRDiagAtlas(
        atlas.metrics,
        eps=atlas.eps.clone(),
        L_steps=torch.full((atlas.C,), int(L_seg), dtype=torch.long, device=device),
    )
    q = q_init.clone()
    U, g = target.potential_and_grad(q)

    # Adapt per-region eps_c
    log_eps = torch.log(atlas.eps.clone())
    for it in range(n_adapt):
        res = wmt_hmc_step(target, atlas, gate, q, U, g, S=S, junction_mode=junction_mode, generator=gen)
        q, U, g = res["q"], res["U"], res["g"]
        ap = res["accept_prob"]
        c_hist = res["c_hist"]
        lr = 0.25 / math.sqrt(it + 4.0)
        for cid in range(atlas.C):
            mc = torch.any(c_hist == cid, dim=1)
            if torch.any(mc):
                log_eps[cid] = torch.clamp(
                    log_eps[cid] + lr * (float(ap[mc].mean().item()) - target_acc),
                    min=math.log(1e-5),
                    max=math.log(2.5),
                )
        atlas.eps = torch.exp(log_eps)

    # Frozen sampling
    samples = torch.empty((n_sample, B, d), dtype=torch.float64, device=device)
    acc_s, cp_s, ca_s, lg_x_s, grads = 0.0, 0.0, 0.0, 0.0, 0
    _sync()
    t0 = time.perf_counter()
    for t in range(n_sample):
        res = wmt_hmc_step(target, atlas, gate, q, U, g, S=S, junction_mode=junction_mode, generator=gen)
        q, U, g = res["q"], res["U"], res["g"]
        samples[t] = q
        acc_s += float(res["accept"].to(torch.float64).mean().item())
        cp = res["cross_region_proposed"]
        ca = res["cross_region_accepted"]
        n_cp = float(cp.sum().item())
        cp_s += n_cp
        ca_s += float(ca.sum().item())
        if n_cp > 0:
            lg_x_s += float(res["log_gate_ratio"][cp].sum().item())
        grads += int(res["grad_evals_per_chain"]) * B
    _sync()
    el = time.perf_counter() - t0
    return {
        "samples": samples,
        "sample_seconds": el,
        "accept_rate": acc_s / n_sample,
        "acc_cross": ca_s / max(cp_s, 1.0),
        "mean_lg_cross": lg_x_s / max(cp_s, 1.0),
        "total_grad_evals": grads,
        "eps_med": float(atlas.eps.median().item()),
        "eps_min": float(atlas.eps.min().item()),
        "eps_max": float(atlas.eps.max().item()),
    }


def _eval_valley(samples: torch.Tensor, tgt: CoupledCurvedValley, sec: float, grads: int) -> Dict[str, Any]:
    u_all = torch.einsum("tbd,dk->tbk", samples, tgt.R[:, : tgt.k_macro]).cpu().numpy()
    rhats, ebs, ets, terrs = [], [], [], []
    for k in range(tgt.k_macro):
        tr = u_all[:, :, k]
        rhats.append(split_rhat(tr))
        eb, et = bulk_and_tail_ess(tr)
        ebs.append(eb)
        ets.append(et)
        terrs.append(normal_calibration_metrics(tr, 0.0, 1.0)["max_tail_rel_err"])
    min_eb = float(min(ebs))
    return {
        "max_rhat": float(max(rhats)),
        "min_ess_bulk": min_eb,
        "min_ess_tail": float(min(ets)),
        "min_ess_per_sec": min_eb / max(sec, 1e-9),
        "min_ess_per_1kG": min_eb / max(grads / 1000.0, 1e-9),
        "max_tail_rel_err": float(max(terrs)),
    }


def test_valley_oracle_ceiling(
    k_macro: int,
    C: int,
    r_env: int,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    print(f"\n=== [Oracle Ceiling] Valley d=256 k_macro={k_macro} r_stiff=16 kappa=1e4 (C={C}, r_env={r_env}) ===", flush=True)
    tgt = CoupledCurvedValley(
        d=256, k_macro=k_macro, r_stiff=16, kappa_max=1e4, rot_freq=1.0, curv_strength=0.6, seed=seed, device=device
    )
    B = 128
    q_ref = tgt.sample_exact(4096, seed=seed + 1)
    _, g_ref = tgt.potential_and_grad(q_ref)
    M0 = fit_lr_fisher(q_ref, g_ref, r=32, centered=True, n_iters=3, seed=seed)

    # Exact Oracle Gate on true latent macro coordinates u = (q @ R)[:, :k_macro]
    W_oracle = tgt.R[:, :k_macro].contiguous()
    if k_macro == 1:
        centers = torch.linspace(-2.8, 2.8, C, dtype=torch.float64, device=device).unsqueeze(1)
        spacing = 5.6 / max(C - 1, 1)
        inv_vars = torch.full((C, 1), 1.0 / (spacing * spacing), dtype=torch.float64, device=device)
    else:
        side = int(round(math.sqrt(C)))
        grid = torch.linspace(-2.2, 2.2, side, dtype=torch.float64, device=device)
        gx, gy = torch.meshgrid(grid, grid, indexing="ij")
        centers = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
        C = centers.shape[0]
        spacing = 4.4 / max(side - 1, 1)
        inv_vars = torch.full((C, 2), 1.0 / (spacing * spacing), dtype=torch.float64, device=device)

    gate_oracle = ScoreScaleGate(
        M0=M0,
        W=W_oracle,
        q_bar=torch.zeros(256, dtype=torch.float64, device=device),
        sigma_W=torch.ones(k_macro, dtype=torch.float64, device=device),
        s_bar=0.0,
        sigma_s=1.0,
        centers=centers,
        inv_vars=inv_vars,
        tau=1.5,
        eta_floor=1e-6,
        use_score_feature=False,
    )

    # Build EXACT Minimax Region-Averaged Envelope Metrics: H_bar_c = E_{u in region c}[H_ridge(u)]!
    # Also compute exact Global Envelope Metric H_bar_global = E_u[H_ridge(u)]!
    u_ref = tgt.macro_coords(q_ref)
    resp_ref = torch.exp(gate_oracle.log_probs(q_ref, g_ref))
    H_global_sum = torch.zeros((256, 256), dtype=torch.float64, device=device)
    n_glob = 64
    for i in range(n_glob):
        ui = u_ref[i : i + 1]
        mi = (ui * ui - 1.0) @ tgt.A_curv.T
        yi = torch.cat([mi, torch.zeros((1, tgt.d_y - 2 * tgt.r_stiff), dtype=torch.float64, device=device)], dim=-1)
        Hi = tgt.exact_hessian(tgt.from_latent(ui, yi)[0])
        H_global_sum += Hi
    M0_oracle_env = _metric_from_dense_spd(H_global_sum / n_glob, r=32)

    # Exact region-averaged ridge Hessian per region c (averages over 12 points sampled from region c -> exact minimax envelope!)
    metrics_env: List[LRDiagMetric] = []
    metrics_pt: List[LRDiagMetric] = []
    for cid in range(C):
        top12 = torch.topk(resp_ref[:, cid], k=12, largest=True).indices
        H_sum = torch.zeros((256, 256), dtype=torch.float64, device=device)
        for idx_p in top12:
            ui = u_ref[idx_p : idx_p + 1]
            mi = (ui * ui - 1.0) @ tgt.A_curv.T
            yi = torch.cat([mi, torch.zeros((1, tgt.d_y - 2 * tgt.r_stiff), dtype=torch.float64, device=device)], dim=-1)
            H_sum += tgt.exact_hessian(tgt.from_latent(ui, yi)[0])
        metrics_env.append(_metric_from_dense_spd(H_sum / 12.0, r=r_env))
        # Point Hessian at center alone (to compare envelope vs point!)
        uc = centers[cid : cid + 1]
        mc_p = (uc * uc - 1.0) @ tgt.A_curv.T
        yc_p = torch.cat([mc_p, torch.zeros((1, tgt.d_y - 2 * tgt.r_stiff), dtype=torch.float64, device=device)], dim=-1)
        metrics_pt.append(_metric_from_dense_spd(tgt.exact_hessian(tgt.from_latent(uc, yc_p)[0]), r=16))

    # Measure median within-region condition number: Global Oracle Env vs Local Point vs Local Minimax Env!
    cond_glob, cond_pt, cond_env = [], [], []
    assign = torch.argmax(resp_ref, dim=-1)
    for i in range(60):
        cid = int(assign[i].item())
        ui = u_ref[i : i + 1]
        mi = (ui * ui - 1.0) @ tgt.A_curv.T
        yi = torch.cat([mi, torch.zeros((1, tgt.d_y - 2 * tgt.r_stiff), dtype=torch.float64, device=device)], dim=-1)
        Hi = tgt.exact_hessian(tgt.from_latent(ui, yi)[0])
        for m_obj, lst in [(M0_oracle_env, cond_glob), (metrics_pt[cid], cond_pt), (metrics_env[cid], cond_env)]:
            LH = m_obj.apply_L_inv(Hi.T).T
            A = 0.5 * (m_obj.apply_L_inv(LH) + m_obj.apply_L_inv(LH).T)
            ev = torch.linalg.eigvalsh(A)
            lst.append(float((ev[-1] / torch.clamp(ev[0], min=1e-12)).item()))
    print(
        f"  Median within-region cond: Global_Oracle_Env={np.median(cond_glob):.1f}, "
        f"Local_Point(r=16)={np.median(cond_pt):.1f}, Local_Minimax_Env(r={r_env})={np.median(cond_env):.1f}",
        flush=True,
    )

    q_init = tgt.sample_exact(B, seed=seed + 50)
    arms: Dict[str, Any] = {}

    # Arm A: Oracle Minimax-Envelope WMT-HMC (independent smooth junction, S=4, L=6)
    atlas_env = LRDiagAtlas(metrics_env, eps=torch.full((C,), 0.15, dtype=torch.float64, device=device), L_steps=torch.full((C,), 6, dtype=torch.long, device=device))
    for jmode in ["independent", "symmetric"]:
        res_w = _adapt_and_run_wmt(tgt, atlas_env, gate_oracle, q_init, S=4, L_seg=6, junction_mode=jmode, n_adapt=150, n_sample=600, seed=seed + 10)
        ev_w = _eval_valley(res_w["samples"], tgt, res_w["sample_seconds"], res_w["total_grad_evals"])
        ev_w.update({k: res_w[k] for k in ["sample_seconds", "accept_rate", "acc_cross", "mean_lg_cross", "eps_med"]})
        arms[f"Oracle_Env_WMT_{jmode}"] = ev_w
        print(
            f"  Oracle Env WMT ({jmode:11s}): t={ev_w['sample_seconds']:5.2f}s eps={ev_w['eps_med']:.4f} acc={ev_w['accept_rate']:.3f} "
            f"acc_x={ev_w['acc_cross']:.3f} Rhat={ev_w['max_rhat']:.4f} minESS/s={ev_w['min_ess_per_sec']:7.2f} minESS/1kG={ev_w['min_ess_per_1kG']:.4f}",
            flush=True,
        )

    # Arm B: Global Oracle Envelope ChEES-HMC
    res_ch = run_global_lrfisher_chees_hmc(tgt, M0_oracle_env, q_init, n_warmup=200, n_sample=600, target_accept=0.72, L_max=48, seed=seed + 20)
    ev_ch = _eval_valley(res_ch["samples"], tgt, res_ch["sample_seconds"], res_ch["total_grad_evals"])
    ev_ch.update({"sample_seconds": res_ch["sample_seconds"], "accept_rate": res_ch["accept_rate"], "eps_frozen": res_ch["eps_frozen"], "mean_L": res_ch["mean_L"]})
    arms["Global_Oracle_Env_ChEES_HMC"] = ev_ch
    print(
        f"  Global Oracle ChEES-HMC     : t={ev_ch['sample_seconds']:5.2f}s eps={ev_ch['eps_frozen']:.4f} acc={ev_ch['accept_rate']:.3f} "
        f"Rhat={ev_ch['max_rhat']:.4f} minESS/s={ev_ch['min_ess_per_sec']:7.2f} minESS/1kG={ev_ch['min_ess_per_1kG']:.4f} (L={ev_ch['mean_L']:.1f})",
        flush=True,
    )

    # Arm C: Global Learned LR-Fisher ChEES-HMC
    res_ch_l = run_global_lrfisher_chees_hmc(tgt, M0, q_init, n_warmup=200, n_sample=600, target_accept=0.72, L_max=48, seed=seed + 21)
    ev_ch_l = _eval_valley(res_ch_l["samples"], tgt, res_ch_l["sample_seconds"], res_ch_l["total_grad_evals"])
    ev_ch_l.update({"sample_seconds": res_ch_l["sample_seconds"], "accept_rate": res_ch_l["accept_rate"], "eps_frozen": res_ch_l["eps_frozen"], "mean_L": res_ch_l["mean_L"]})
    arms["Global_LRFisher_ChEES_HMC"] = ev_ch_l
    print(
        f"  Global LRFish ChEES-HMC     : t={ev_ch_l['sample_seconds']:5.2f}s eps={ev_ch_l['eps_frozen']:.4f} acc={ev_ch_l['accept_rate']:.3f} "
        f"Rhat={ev_ch_l['max_rhat']:.4f} minESS/s={ev_ch_l['min_ess_per_sec']:7.2f} minESS/1kG={ev_ch_l['min_ess_per_1kG']:.4f} (L={ev_ch_l['mean_L']:.1f})",
        flush=True,
    )

    # Arm D: Scalar-Step-GIST + Global M0_oracle_env
    res_sg = run_scalar_step_gist(tgt, M0_oracle_env, q_init, K_levels=10, L_steps=24, n_warmup=150, n_sample=600, seed=seed + 30)
    ev_sg = _eval_valley(res_sg["samples"], tgt, res_sg["sample_seconds"], res_sg["total_grad_evals"])
    ev_sg.update({"sample_seconds": res_sg["sample_seconds"], "accept_rate": res_sg["accept_rate"]})
    arms["Scalar_Step_GIST"] = ev_sg
    print(
        f"  Scalar-Step-GIST (GlobalM0) : t={ev_sg['sample_seconds']:5.2f}s acc={ev_sg['accept_rate']:.3f} "
        f"Rhat={ev_sg['max_rhat']:.4f} minESS/s={ev_sg['min_ess_per_sec']:7.2f} minESS/1kG={ev_sg['min_ess_per_1kG']:.4f}",
        flush=True,
    )

    best_wmt = max(arms["Oracle_Env_WMT_independent"]["min_ess_per_sec"], arms["Oracle_Env_WMT_symmetric"]["min_ess_per_sec"])
    best_base = max(ev_ch["min_ess_per_sec"], ev_ch_l["min_ess_per_sec"], ev_sg["min_ess_per_sec"])
    print(f"  => ORACLE CEILING RATIO (Valley k={k_macro}): {best_wmt / max(best_base, 1e-12):.2f}x wall-clock min-ESS/sec!", flush=True)
    return {
        "k_macro": k_macro,
        "C": C,
        "r_env": r_env,
        "median_cond_global_oracle": float(np.median(cond_glob)),
        "median_cond_local_point": float(np.median(cond_pt)),
        "median_cond_local_env": float(np.median(cond_env)),
        "arms": arms,
        "oracle_ceiling_ratio_wall": best_wmt / max(best_base, 1e-12),
    }


def test_funnel_oracle_ceiling(device: torch.device, seed: int = 42) -> Dict[str, Any]:
    print("\n=== [Oracle Ceiling] Rotated Funnel d=256 (Exact Oracle 1D v-gating + Exact Local M_c, C=16) ===", flush=True)
    tgt = RotatedMultiscaleFunnel(d=256, sigma_v=3.0, seed=seed, rotated=True, device=device)
    B = 128
    C = 16
    q_ref = tgt.sample_exact(4096, seed=seed + 1)
    _, g_ref = tgt.potential_and_grad(q_ref)
    M0 = fit_lr_fisher(q_ref, g_ref, r=8, centered=True, n_iters=3, seed=seed)

    # Exact 1D Oracle v-gating
    W_v = tgt.R[:, :1].contiguous()
    centers = torch.linspace(-7.5, 7.5, C, dtype=torch.float64, device=device).unsqueeze(1)
    spacing = 15.0 / (C - 1)
    inv_vars = torch.full((C, 1), 1.0 / (spacing * spacing), dtype=torch.float64, device=device)
    gate_oracle = ScoreScaleGate(
        M0=M0, W=W_v, q_bar=torch.zeros(256, dtype=torch.float64, device=device),
        sigma_W=torch.ones(1, dtype=torch.float64, device=device), s_bar=0.0, sigma_s=1.0,
        centers=centers, inv_vars=inv_vars, tau=1.5, eta_floor=1e-6, use_score_feature=False,
    )

    # Exact local metric M_c = exp(-v_c) (I - e_v e_v^T) + m_vv e_v e_v^T with optimal m_vv = 3.0 (non-inflated!)
    metrics_wmt: List[LRDiagMetric] = []
    metrics_diag: List[LRDiagMetric] = []
    for cid in range(C):
        vc = float(centers[cid, 0].item())
        bulk = math.exp(-vc)
        D_c = torch.full((256,), bulk, dtype=torch.float64, device=device)
        # Rank-1 rotated v-direction with optimal precision m_vv = 3.0 => lam = 3.0 / bulk
        lam_v = torch.tensor([max(1e-5, min(1e5, 3.0 / bulk))], dtype=torch.float64, device=device)
        metrics_wmt.append(LRDiagMetric(D=D_c, Q=W_v.clone(), lam=lam_v))
        metrics_diag.append(LRDiagMetric(D=D_c, Q=torch.zeros((256, 0), dtype=torch.float64, device=device), lam=torch.ones((0,), dtype=torch.float64, device=device)))

    q_init = tgt.sample_exact(B, seed=seed + 60)
    arms: Dict[str, Any] = {}

    def _ev_f(samples, sec, grads):
        v_tr = torch.einsum("tbd,d->tb", samples, tgt.R[:, 0]).cpu().numpy()
        rh = split_rhat(v_tr)
        eb, et = bulk_and_tail_ess(v_tr)
        cal = normal_calibration_metrics(v_tr, 0.0, 3.0)
        return {
            "max_rhat": rh, "min_ess_bulk": eb, "min_ess_tail": et,
            "min_ess_per_sec": eb / max(sec, 1e-9), "min_ess_per_1kG": eb / max(grads / 1000.0, 1e-9),
            "v_mean": cal["mean"], "v_std": cal["std"], "max_tail_rel_err": cal["max_tail_rel_err"],
        }

    # Oracle WMT-HMC (rank-1 exact rotated v) vs Oracle Diag-Local (r=0 exact bulk exp(-v_c))
    for label, mlist, jmode in [
        ("Oracle_WMT_r1_indep", metrics_wmt, "independent"),
        ("Oracle_WMT_r1_sym", metrics_wmt, "symmetric"),
        ("Oracle_Diag_Local_r0_indep", metrics_diag, "independent"),
    ]:
        atlas = LRDiagAtlas(mlist, eps=torch.full((C,), 0.25, dtype=torch.float64, device=device), L_steps=torch.full((C,), 6, dtype=torch.long, device=device))
        res_w = _adapt_and_run_wmt(tgt, atlas, gate_oracle, q_init, S=4, L_seg=6, junction_mode=jmode, n_adapt=150, n_sample=800, seed=seed + 10)
        ev = _ev_f(res_w["samples"], res_w["sample_seconds"], res_w["total_grad_evals"])
        ev.update({k: res_w[k] for k in ["sample_seconds", "accept_rate", "acc_cross", "eps_med"]})
        arms[label] = ev
        print(
            f"  {label:28s}: t={ev['sample_seconds']:5.2f}s eps={ev['eps_med']:.4f} acc={ev['accept_rate']:.3f} acc_x={ev['acc_cross']:.3f} "
            f"Rhat={ev['max_rhat']:.4f} ESS/s={ev['min_ess_per_sec']:7.2f} ESS/1kG={ev['min_ess_per_1kG']:.4f} tail={ev['max_tail_rel_err']:.3f}",
            flush=True,
        )

    # Scalar-Step-GIST + Global M0
    res_sg = run_scalar_step_gist(tgt, M0, q_init, K_levels=12, L_steps=24, n_warmup=200, n_sample=800, seed=seed + 30)
    ev_sg = _ev_f(res_sg["samples"], res_sg["sample_seconds"], res_sg["total_grad_evals"])
    ev_sg.update({"sample_seconds": res_sg["sample_seconds"], "accept_rate": res_sg["accept_rate"]})
    arms["Scalar_Step_GIST_GlobalM0"] = ev_sg
    print(
        f"  {'Scalar_Step_GIST_GlobalM0':28s}: t={ev_sg['sample_seconds']:5.2f}s acc={ev_sg['accept_rate']:.3f} "
        f"Rhat={ev_sg['max_rhat']:.4f} ESS/s={ev_sg['min_ess_per_sec']:7.2f} ESS/1kG={ev_sg['min_ess_per_1kG']:.4f} tail={ev_sg['max_tail_rel_err']:.3f}",
        flush=True,
    )

    # Global LR-Fisher ChEES-HMC
    res_ch = run_global_lrfisher_chees_hmc(tgt, M0, q_init, n_warmup=200, n_sample=800, target_accept=0.72, L_max=48, seed=seed + 20)
    ev_ch = _ev_f(res_ch["samples"], res_ch["sample_seconds"], res_ch["total_grad_evals"])
    ev_ch.update({"sample_seconds": res_ch["sample_seconds"], "accept_rate": res_ch["accept_rate"]})
    arms["Global_LRFisher_ChEES_HMC"] = ev_ch
    print(
        f"  {'Global_LRFisher_ChEES_HMC':28s}: t={ev_ch['sample_seconds']:5.2f}s acc={ev_ch['accept_rate']:.3f} "
        f"Rhat={ev_ch['max_rhat']:.4f} ESS/s={ev_ch['min_ess_per_sec']:7.2f} ESS/1kG={ev_ch['min_ess_per_1kG']:.4f} tail={ev_ch['max_tail_rel_err']:.3f}",
        flush=True,
    )

    return {"arms": arms}


def test_darcy_hard_envelope(device: torch.device, seed: int = 42) -> Dict[str, Any]:
    print("\n=== [Hard Darcy PDE] 16x16 High-Contrast Nonlinear Darcy (contrast=2.5, sigma=0.005) ===", flush=True)
    tgt = NonlinearDarcy2D(n_grid=16, n_obs=25, contrast=2.5, sigma_obs=0.005, seed=seed, device=device)
    B = 128
    # Warm up chains via Global ChEES-HMC first so ALL arms start from equilibrium posterior draws!
    q0 = tgt.sample_prior(B, seed=seed + 70) * 0.3 + tgt.q_true.unsqueeze(0) * 0.7
    M_id = LRDiagMetric(
        torch.ones(256, dtype=torch.float64, device=device),
        torch.zeros((256, 8), dtype=torch.float64, device=device),
        torch.ones(8, dtype=torch.float64, device=device),
    )
    warm1 = run_global_lrfisher_chees_hmc(tgt, M_id, q0, n_warmup=150, n_sample=100, target_accept=0.72, L_max=32, seed=seed + 71)
    Q_w = warm1["samples"].reshape(-1, 256)
    idx_sub = torch.randperm(Q_w.shape[0], device=device)[:2048]
    Qs = Q_w[idx_sub]
    _, Gs = tgt.potential_and_grad(Qs)
    M0 = fit_lr_fisher(Qs, Gs, r=24, centered=True, n_iters=3, seed=seed + 72)

    # Fit region-averaged Centered-Fisher Envelope (C=8, r=24) with independent smooth junction!
    gate, resp = fit_score_scale_gate(Qs, Gs, M0, C=8, k_proj=4, tau=2.0, use_score_feature=True, score_in_phi=False, seed=seed + 73)
    metrics_cf = [fit_lr_fisher(Qs, Gs, weights=resp[:, c], r=24, M0=M0, kappa0=25.0, centered=True, n_iters=3, seed=seed + c) for c in range(gate.C)]
    atlas_cf = LRDiagAtlas(metrics_cf, eps=torch.full((gate.C,), 0.15, dtype=torch.float64, device=device), L_steps=torch.full((gate.C,), 6, dtype=torch.long, device=device))

    q_eq = warm1["samples"][-1].detach().clone()
    _, evecs_p = torch.linalg.eigh(tgt.P_prior)
    V_slow = evecs_p[:, :8]

    def _ev_d(samples, sec, grads):
        proj = torch.einsum("tbd,dk->tbk", samples, V_slow).cpu().numpy()
        rhats, ebs = [], []
        for k in range(8):
            rhats.append(split_rhat(proj[:, :, k]))
            eb, _ = bulk_and_tail_ess(proj[:, :, k])
            ebs.append(eb)
        min_eb = float(min(ebs))
        return {
            "max_rhat": float(max(rhats)), "min_ess_bulk": min_eb,
            "min_ess_per_sec": min_eb / max(sec, 1e-9), "min_ess_per_1kG": min_eb / max(grads / 1000.0, 1e-9),
        }

    arms: Dict[str, Any] = {}
    res_w = _adapt_and_run_wmt(tgt, atlas_cf, gate, q_eq, S=4, L_seg=6, junction_mode="independent", n_adapt=120, n_sample=300, seed=seed + 80)
    ev_w = _ev_d(res_w["samples"], res_w["sample_seconds"], res_w["total_grad_evals"])
    ev_w.update({k: res_w[k] for k in ["sample_seconds", "accept_rate", "acc_cross", "eps_med"]})
    arms["WMT_CentFisher_Env_indep"] = ev_w
    print(
        f"  WMT CentFisher-Env (indep)  : t={ev_w['sample_seconds']:5.2f}s eps={ev_w['eps_med']:.4f} acc={ev_w['accept_rate']:.3f} acc_x={ev_w['acc_cross']:.3f} "
        f"Rhat={ev_w['max_rhat']:.4f} minESS/s={ev_w['min_ess_per_sec']:7.2f} minESS/1kG={ev_w['min_ess_per_1kG']:.4f}",
        flush=True,
    )

    res_ch = run_global_lrfisher_chees_hmc(tgt, M0, q_eq, n_warmup=120, n_sample=300, target_accept=0.72, L_max=48, seed=seed + 81)
    ev_ch = _ev_d(res_ch["samples"], res_ch["sample_seconds"], res_ch["total_grad_evals"])
    ev_ch.update({"sample_seconds": res_ch["sample_seconds"], "accept_rate": res_ch["accept_rate"], "eps_frozen": res_ch["eps_frozen"], "mean_L": res_ch["mean_L"]})
    arms["Global_LRFisher_ChEES_HMC"] = ev_ch
    print(
        f"  Global LRFish ChEES-HMC     : t={ev_ch['sample_seconds']:5.2f}s eps={ev_ch['eps_frozen']:.4f} acc={ev_ch['accept_rate']:.3f} "
        f"Rhat={ev_ch['max_rhat']:.4f} minESS/s={ev_ch['min_ess_per_sec']:7.2f} minESS/1kG={ev_ch['min_ess_per_1kG']:.4f} (L={ev_ch['mean_L']:.1f})",
        flush=True,
    )

    res_sg = run_scalar_step_gist(tgt, M0, q_eq, K_levels=10, L_steps=24, n_warmup=120, n_sample=300, seed=seed + 82)
    ev_sg = _ev_d(res_sg["samples"], res_sg["sample_seconds"], res_sg["total_grad_evals"])
    ev_sg.update({"sample_seconds": res_sg["sample_seconds"], "accept_rate": res_sg["accept_rate"]})
    arms["Scalar_Step_GIST_GlobalM0"] = ev_sg
    print(
        f"  Scalar-Step-GIST (GlobalM0) : t={ev_sg['sample_seconds']:5.2f}s acc={ev_sg['accept_rate']:.3f} "
        f"Rhat={ev_sg['max_rhat']:.4f} minESS/s={ev_sg['min_ess_per_sec']:7.2f} minESS/1kG={ev_sg['min_ess_per_1kG']:.4f}",
        flush=True,
    )

    best_base = max(ev_ch["min_ess_per_sec"], ev_sg["min_ess_per_sec"])
    print(f"  => HARD DARCY RATIO: {ev_w['min_ess_per_sec'] / max(best_base, 1e-12):.2f}x wall-clock min-ESS/sec!", flush=True)
    return {"arms": arms, "ratio_wall": ev_w["min_ess_per_sec"] / max(best_base, 1e-12)}


def main() -> None:
    enforce_fp64()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"AR107-08 Decisive Oracle Ceiling & Minimax-Envelope Test on {device} ({torch.cuda.get_device_name(0)}), FP64", flush=True)
    t0 = time.perf_counter()

    res_v1d = test_valley_oracle_ceiling(k_macro=1, C=16, r_env=32, device=device, seed=42)
    res_v2d = test_valley_oracle_ceiling(k_macro=2, C=16, r_env=32, device=device, seed=42)
    res_darcy = test_darcy_hard_envelope(device=device, seed=42)
    res_funnel = test_funnel_oracle_ceiling(device=device, seed=42)

    tot = time.perf_counter() - t0
    out = {
        "meta": {
            "idea_id": "AR107-08",
            "stage": "stage0a_oracle_ceiling_falsification",
            "seed": 42,
            "gpu_name": torch.cuda.get_device_name(0),
            "dtype": "float64",
            "total_wall_seconds": tot,
            "gpu_hours": tot / 3600.0,
        },
        "valley_1d_oracle_ceiling": res_v1d,
        "valley_2d_oracle_ceiling": res_v2d,
        "darcy_hard_envelope": res_darcy,
        "funnel_d256_oracle_ceiling": res_funnel,
    }
    out_path = os.environ.get("OUT_JSON", "/home/ma-user/qll/ar-exp/AR107-08/results/stage0a_oracle_ceiling.json")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    os.replace(out_path + ".tmp", out_path)
    print(f"\nSaved Oracle Ceiling JSON to {out_path} ({tot:.1f}s = {tot/3600:.4f} GPUh)", flush=True)


if __name__ == "__main__":
    main()
