"""
AR105-07 (HS-Repair) Stage-0a Full Equal-Gradient-Budget Benchmark Runner
Strict FP32 (allow_tf32=False), same-GPU RTX 5090, 5 independent replicates (probe_seeds=[0..4]).

Evaluates:
  - 12 Official stan-dev/posteriordb models (12/12 with official 10,000-draw Stan MCMC references)
    x 4 Frozen Proposal Families (ADVI-MF, ADVI-FR, Pathfinder, RealNVP) = 48 real posteriordb cases
  - 4 Real UCI/ADBench BLR posteriors (29_Pima, 4_breastw, 18_Ionosphere, 12_fault)
    x 4 Frozen Proposal Families = 16 real UCI BLR cases
  - 15 Canonical & P0 Microscope Stress Cases (G27 Clean, Gauss_d100_rho95, Student-t3/t5/t10,
    Corr-Student-t5, NealFunnel Raw+ADVI, HeavyFunnel, Banana, Bimodal_delta5.5, RotatedFunnel,
    and High-D d=500 SpikedGauss / Bulk5Spikes / Iso1.3)

Arms (strict equal-gradient-budget parity B_grad per case, P0-4):
  - Raw-IS (0 extra grads)
  - IWMM (Paananen 2021, 0 extra grads)
  - Def-t5 (Owen & Zhou 2000, 0 extra grads)
  - NGVI-1StepG (1500 grads)
  - LRVB (Giordano 2018, on ADVI-MF)
  - 2-Line Stein+FixT5 (1500 grads, Review #50 lethal simplicity steelman)
  - 20-Step BaM+GaussIS (exact B_grad, Cai et al. ICML 2024)
  - 20-Step BaM+FixT5IS (exact B_grad)
  - Tuned Short-HMC (exact B_grad, evaluated on posterior moment & Sliced-W2 error)
  - HS-Repair (Locked single 'Ours', G30)
  - Ablations: HS-SpecOnly, HS-NoFunnel, HS-FunnelGauss, HS-NoG27Guard

Also runs full Diagnostic Failure-Detection Audit (AUROC + false-pass rate at PSIS-k < 0.70)
comparing PSIS k-hat, 1-Kish ESS, IMQ-KSD, and Hermite-Stein + PSIS-k union.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import stats as sp_stats
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.hs_repair import (
    enforce_fp32_strict,
    compute_hermite_stein_diagnostics,
    eval_latent_logp_and_grad,
    fit_hs_repair,
    imq_ksd_u_stat,
    kish_ess_and_logz,
    log_std_normal,
    psis_khat,
)
from src.targets import (
    TargetPosterior,
    build_canonical_target,
    build_posteriordb_target,
    build_uci_blr_target,
    STAGE0A_POSTERIORDB_MODELS,
    STAGE0A_UCI_BLR_MODELS,
)
from src.proposals import (
    FrozenProposal,
    fit_advi_mf,
    fit_advi_fr,
    fit_pathfinder,
    fit_realnvp,
)
from src.baselines import (
    fit_iwmm,
    fit_def_t,
    fit_ngvi_1step_gaussian,
    fit_2line_stein_fixt5,
    fit_bam_eq_grad,
    fit_lrvb_gaussian,
    run_short_hmc_eq_grad,
)


PROBE_SEEDS = [0, 1, 2, 3, 4]


# ---------------------------------------------------------------------------
# Held-Out FP64 Reference Generator (AIS logZ_ref + UCI BLR HMC Moments, G29)
# ---------------------------------------------------------------------------

def compute_fp64_reference(
    target: TargetPosterior,
    device: torch.device,
    n_chains: int = 192,
    n_temps: int = 70,
    n_leapfrog: int = 4,
    seed: int = 9999,
) -> dict:
    """Compute strictly held-out FP64 AIS logZ_ref warmstarted from Pathfinder (full-rank mode)."""
    t0 = time.perf_counter()
    d = target.d
    # Warmstart AIS from Pathfinder (or ADVI-MF fallback) so even uncentered/collinear models start at exact mode!
    try:
        base_prop = fit_pathfinder(target.log_prob_fn, d, device, dtype=torch.float64, max_iters=100, seed=seed)
        lp_z_try = base_prop.make_pullback(target.log_prob_fn)
        z_chk = torch.randn((64, d), device=device, dtype=torch.float64)
        if not torch.isfinite(lp_z_try(z_chk)).all():
            raise RuntimeError("Pathfinder base non-finite")
        mf = base_prop
    except Exception:
        mf = fit_advi_mf(target.log_prob_fn, d, device, dtype=torch.float64, steps=1000, batch_size=32, lr=0.05, seed=seed)
    lp_z = mf.make_pullback(target.log_prob_fn)
    g = torch.Generator(device=device).manual_seed(seed + 1)

    betas = (np.linspace(0.0, 1.0, n_temps + 1)) ** 1.5
    z = torch.randn((n_chains, d), device=device, dtype=torch.float64, generator=g)
    log_w = torch.zeros(n_chains, device=device, dtype=torch.float64)
    eps = 0.25 / (d ** 0.25)

    def bridge_lp_and_grad(z_in: torch.Tensor, beta: float):
        lp_t, gr_t = eval_latent_logp_and_grad(lp_z, z_in)
        return (1.0 - beta) * log_std_normal(z_in) + beta * lp_t, (1.0 - beta) * (-z_in) + beta * gr_t

    lp0_cur = log_std_normal(z)
    lpt_cur, _ = eval_latent_logp_and_grad(lp_z, z)
    acc_hist = []

    for k in range(1, n_temps + 1):
        b_prev, b_cur = float(betas[k - 1]), float(betas[k])
        log_w = log_w + (b_cur - b_prev) * (lpt_cur - lp0_cur)
        lp_cur, gr_cur = bridge_lp_and_grad(z, b_cur)
        for _ in range(2):
            p0 = torch.randn((n_chains, d), device=device, dtype=torch.float64, generator=g)
            z_p = z.clone()
            p_p = p0 + 0.5 * eps * gr_cur
            gr_p = gr_cur
            for lf in range(n_leapfrog):
                z_p = z_p + eps * p_p
                lp_p, gr_p = bridge_lp_and_grad(z_p, b_cur)
                if lf < n_leapfrog - 1:
                    p_p = p_p + eps * gr_p
            p_p = p_p + 0.5 * eps * gr_p
            H0 = -lp_cur + 0.5 * (p0 * p0).sum(dim=-1)
            H1 = -lp_p + 0.5 * (p_p * p_p).sum(dim=-1)
            log_a = H0 - H1
            valid = torch.isfinite(log_a) & torch.isfinite(lp_p) & torch.isfinite(gr_p).all(dim=-1)
            u = torch.rand((n_chains,), device=device, dtype=torch.float64, generator=g)
            acc = valid & (torch.log(u.clamp_min(1e-12)) < log_a)
            z = torch.where(acc.unsqueeze(-1), z_p, z)
            lp_cur = torch.where(acc, lp_p, lp_cur)
            gr_cur = torch.where(acc.unsqueeze(-1), gr_p, gr_cur)
            ar = float(acc.to(torch.float64).mean().item())
            acc_hist.append(ar)
            eps = float(np.clip(eps * math.exp(0.1 * (ar - 0.65)), 1e-4, 1.5))
        lp0_cur = log_std_normal(z)
        lpt_cur, _ = eval_latent_logp_and_grad(lp_z, z)

    ais_ess, logz_ref, _ = kish_ess_and_logz(log_w)
    _, lz1, _ = kish_ess_and_logz(log_w[: n_chains // 2])
    _, lz2, _ = kish_ess_and_logz(log_w[n_chains // 2 :])

    # Post-annealing HMC draws for UCI BLR reference moments
    ref_mean_u, ref_sd_u = None, None
    if not target.has_official_ref:
        lp_cur, gr_cur = eval_latent_logp_and_grad(lp_z, z)
        xs = []
        for st in range(60):
            p0 = torch.randn((n_chains, d), device=device, dtype=torch.float64, generator=g)
            z_p = z.clone()
            p_p = p0 + 0.5 * eps * gr_cur
            gr_p = gr_cur
            for lf in range(n_leapfrog):
                z_p = z_p + eps * p_p
                lp_p, gr_p = eval_latent_logp_and_grad(lp_z, z_p)
                if lf < n_leapfrog - 1:
                    p_p = p_p + eps * gr_p
            p_p = p_p + 0.5 * eps * gr_p
            log_a = (-lp_cur + 0.5 * (p0 * p0).sum(dim=-1)) - (-lp_p + 0.5 * (p_p * p_p).sum(dim=-1))
            valid = torch.isfinite(log_a) & torch.isfinite(lp_p) & torch.isfinite(gr_p).all(dim=-1)
            u = torch.rand((n_chains,), device=device, dtype=torch.float64, generator=g)
            acc = valid & (torch.log(u.clamp_min(1e-12)) < log_a)
            z = torch.where(acc.unsqueeze(-1), z_p, z)
            lp_cur = torch.where(acc, lp_p, lp_cur)
            gr_cur = torch.where(acc.unsqueeze(-1), gr_p, gr_cur)
            if st >= 20 and st % 4 == 0:
                x_now, _ = mf.transform(z)
                xs.append(x_now.detach().cpu().numpy())
        X_ref = np.concatenate(xs, axis=0)
        ref_mean_u = X_ref.mean(axis=0).tolist()
        ref_sd_u = X_ref.std(axis=0).tolist()

    return {
        "d": d,
        "logz_ref": float(logz_ref),
        "ais_ess": float(ais_ess),
        "logz_split_diff": float(abs(lz1 - lz2)),
        "mean_hmc_acc": float(np.mean(acc_hist)),
        "ref_mean_u": ref_mean_u,
        "ref_sd_u": ref_sd_u,
        "elapsed_s": float(time.perf_counter() - t0),
    }


def load_or_build_references(pdb_dir: str, adb_dir: str, ref_path: str, device: torch.device) -> Dict[str, dict]:
    if os.path.exists(ref_path):
        refs = json.load(open(ref_path))
    else:
        refs = {}
    changed = False
    for pname in STAGE0A_POSTERIORDB_MODELS:
        need = (pname not in refs)
        if need:
            tgt = build_posteriordb_target(pname, pdb_dir, device=device, dtype=torch.float64)
            nc = 128 if pname in ("diamonds-diamonds", "mcycle_gp-accel_gp") else 192
            nt = 70 if pname in ("garch-garch11", "mcycle_gp-accel_gp") else 80
            refs[pname] = compute_fp64_reference(tgt, device, n_chains=nc, n_temps=nt)
            print(f"  [REF-PDB] {pname:40s} logZ={refs[pname]['logz_ref']:10.3f} (diff={refs[pname]['logz_split_diff']:.3f}, ess={refs[pname]['ais_ess']:.3f}, {refs[pname]['elapsed_s']:.1f}s)")
            changed = True
    for uname in STAGE0A_UCI_BLR_MODELS:
        key = f"BLR_{uname}"
        need = (key not in refs)
        if need:
            tgt = build_uci_blr_target(uname, adb_dir, prior_sd=5.0, device=device, dtype=torch.float64)
            refs[key] = compute_fp64_reference(tgt, device, n_chains=192, n_temps=80)
            print(f"  [REF-UCI] {key:40s} logZ={refs[key]['logz_ref']:10.3f} (diff={refs[key]['logz_split_diff']:.3f}, ess={refs[key]['ais_ess']:.3f}, {refs[key]['elapsed_s']:.1f}s)")
            changed = True
    if changed:
        os.makedirs(os.path.dirname(ref_path), exist_ok=True)
        with open(ref_path, "w", encoding="utf-8") as f:
            json.dump(refs, f, indent=2)
    return refs


# ---------------------------------------------------------------------------
# Moment & Sliced-W2 Evaluation Against Strictly Held-Out Ground Truth
# ---------------------------------------------------------------------------

def _weighted_quantile_1d(values: np.ndarray, weights: np.ndarray, qs: np.ndarray) -> np.ndarray:
    idx = np.argsort(values)
    v_s = values[idx]
    w_s = weights[idx]
    cdf = np.cumsum(w_s)
    cdf /= max(cdf[-1], 1e-12)
    return np.interp(qs, cdf, v_s)


def compute_moment_and_sw2_errors(
    x_samples: torch.Tensor,
    weights: np.ndarray,
    target: TargetPosterior,
    ref_entry: Optional[dict],
) -> Tuple[float, float, float]:
    """
    Compute (mean_err_sd, sd_err_rel, sliced_w2_std) vs held-out official Stan reference draws
    (for posteriordb) or held-out FP64 HMC reference moments (for UCI BLR).
    Returns NaNs if no reference draws exist (e.g. canonical logZ-only targets).
    """
    w = np.asarray(weights, dtype=np.float64)
    w = w / max(w.sum(), 1e-30)

    if target.has_official_ref and target.to_constrained_fn is not None and target.ref_draws_constrained is not None:
        with torch.no_grad():
            con = target.to_constrained_fn(x_samples)
        keys = [k for k in con.keys() if k in target.ref_draws_constrained]
        ref_mat = np.stack([target.ref_draws_constrained[k][:2000] for k in keys], axis=1)  # (M_ref, D_k)
        est_mat = np.stack([con[k].detach().cpu().numpy().astype(np.float64) for k in keys], axis=1)
        ref_m = ref_mat.mean(axis=0)
        ref_sd = np.maximum(ref_mat.std(axis=0), 1e-6)
        est_m = (w[:, None] * est_mat).sum(axis=0)
        est_var = (w[:, None] * ((est_mat - est_m[None, :]) ** 2)).sum(axis=0)
        est_sd = np.sqrt(np.maximum(est_var, 1e-12))
        mean_err = float(np.mean(np.abs(est_m - ref_m) / ref_sd))
        sd_err = float(np.mean(np.abs(est_sd - ref_sd) / ref_sd))
        # Standardized Sliced-W2 (32 deterministic random projections in standardized reference coords)
        ref_std = (ref_mat - ref_m[None, :]) / ref_sd[None, :]
        est_std = (est_mat - ref_m[None, :]) / ref_sd[None, :]
        rng = np.random.default_rng(777)
        D_k = ref_std.shape[1]
        dirs = rng.standard_normal((D_k, 32))
        dirs /= np.linalg.norm(dirs, axis=0, keepdims=True)
        qs = np.linspace(0.01, 0.99, 99)
        w2_sq = []
        for j in range(32):
            p_ref = np.quantile(ref_std @ dirs[:, j], qs)
            p_est = _weighted_quantile_1d(est_std @ dirs[:, j], w, qs)
            w2_sq.append(float(np.mean((p_est - p_ref) ** 2)))
        sw2 = float(math.sqrt(max(np.mean(w2_sq), 0.0)))
        return mean_err, sd_err, sw2

    elif ref_entry is not None and ref_entry.get("ref_mean_u") is not None:
        est_mat = x_samples.detach().cpu().numpy().astype(np.float64)
        ref_m = np.asarray(ref_entry["ref_mean_u"], dtype=np.float64)
        ref_sd = np.maximum(np.asarray(ref_entry["ref_sd_u"], dtype=np.float64), 1e-6)
        est_m = (w[:, None] * est_mat).sum(axis=0)
        est_var = (w[:, None] * ((est_mat - est_m[None, :]) ** 2)).sum(axis=0)
        est_sd = np.sqrt(np.maximum(est_var, 1e-12))
        mean_err = float(np.mean(np.abs(est_m - ref_m) / ref_sd))
        sd_err = float(np.mean(np.abs(est_sd - ref_sd) / ref_sd))
        return mean_err, sd_err, float("nan")

    return float("nan"), float("nan"), float("nan")


# ---------------------------------------------------------------------------
# Evaluate One (Target, FrozenProposal) Pair Across All Equal-Budget Arms
# ---------------------------------------------------------------------------

def evaluate_case(
    case_id: str,
    target: TargetPosterior,
    frozen_prop: Optional[FrozenProposal],
    logz_ref: float,
    ref_entry: Optional[dict],
    device: torch.device,
    n_diag: int = 1500,
    n_eval: int = 3000,
) -> dict:
    d = target.d
    if frozen_prop is not None:
        lp_z = frozen_prop.make_pullback(target.log_prob_fn)
        prop_name = frozen_prop.name
    else:
        lp_z = target.log_prob_fn
        prop_name = "RawBase"

    # Helper to transform z -> x
    def z_to_x(z: torch.Tensor) -> torch.Tensor:
        if frozen_prop is None:
            return z
        x, _ = frozen_prop.transform(z)
        return x

    # 1. Diagnostic Audit on Frozen Proposal (single diagnostic draw N_diag)
    g_diag = torch.Generator(device=device).manual_seed(11)
    z_d = torch.randn((n_diag, d), device=device, dtype=torch.float32, generator=g_diag)
    lp_d, gr_d = eval_latent_logp_and_grad(lp_z, z_d)
    lw_d = lp_d - log_std_normal(z_d)
    diag_raw, _ = compute_hermite_stein_diagnostics(z_d, gr_d + z_d, log_w=lw_d, generator=g_diag)
    ksd_val = imq_ksd_u_stat(z_d, gr_d, max_n=512) if d <= 128 else float("nan")

    # 2. Fit HS-Repair (Locked Single "Ours") + Track Exact Gradient Budget B_grad & Wall-Clock ms
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    prop_hs, diag_hs, b_grad = fit_hs_repair(
        lp_z, d, n_diag=n_diag, device=device, dtype=torch.float32,
        ablation="HS-Repair", generator=torch.Generator(device=device).manual_seed(11),
    )
    torch.cuda.synchronize()
    hs_fit_ms = (time.perf_counter() - t0) * 1000.0

    # 3. Fit All Competing Steelman Arms at Exact Same B_grad (P0-4)
    arms_prop: Dict[str, Tuple[Any, int, float]] = {"Raw-IS": (None, 0, 0.0), "HS-Repair": (prop_hs, b_grad, hs_fit_ms)}

    def _fit_timed(name, fn):
        torch.cuda.synchronize()
        ts = time.perf_counter()
        pr, gr_used = fn()
        torch.cuda.synchronize()
        arms_prop[name] = (pr, gr_used, (time.perf_counter() - ts) * 1000.0)

    _fit_timed("Def-t5", lambda: fit_def_t(df=5.0))
    if d <= 128:
        _fit_timed("IWMM", lambda: fit_iwmm(lp_z, d, n_diag=n_diag, device=device, dtype=torch.float32, generator=torch.Generator(device=device).manual_seed(11)))
        _fit_timed("NGVI-1StepG", lambda: fit_ngvi_1step_gaussian(lp_z, d, n_diag=n_diag, device=device, dtype=torch.float32, generator=torch.Generator(device=device).manual_seed(11)))
        _fit_timed("2Line-Stein+T5", lambda: fit_2line_stein_fixt5(lp_z, d, n_diag=n_diag, device=device, dtype=torch.float32, generator=torch.Generator(device=device).manual_seed(11)))
        _fit_timed("BaM20-Gauss", lambda: fit_bam_eq_grad(lp_z, d, total_grad_budget=b_grad, n_steps=20, base_type="gaussian", device=device, dtype=torch.float32, generator=torch.Generator(device=device).manual_seed(11)))
        _fit_timed("BaM20-FixT5", lambda: fit_bam_eq_grad(lp_z, d, total_grad_budget=b_grad, n_steps=20, base_type="student_t", df=5.0, device=device, dtype=torch.float32, generator=torch.Generator(device=device).manual_seed(11)))
        if prop_name == "ADVI-MF" and d <= 40:
            _fit_timed("LRVB", lambda: fit_lrvb_gaussian(lp_z, d, device=device, dtype=torch.float32))
        # Explicit Ablations (G30)
        for abl in ["HS-SpecOnly", "HS-NoFunnel", "HS-FunnelGauss", "HS-NoG27Guard"]:
            _fit_timed(abl, lambda a=abl: (lambda r: (r[0], r[2]))(fit_hs_repair(lp_z, d, n_diag=n_diag, device=device, dtype=torch.float32, ablation=a, generator=torch.Generator(device=device).manual_seed(11))))

    # 4. Evaluate All Proposal Arms Across 5 Independent Seeds (probe_seeds = [0..4])
    arm_metrics: Dict[str, dict] = {}
    for aname, (prop_obj, gr_used, fit_ms) in arms_prop.items():
        ess_l, logz_l, err_l, k_l, m_err_l, sd_err_l, sw2_l = [], [], [], [], [], [], []
        for seed in PROBE_SEEDS:
            ge = torch.Generator(device=device).manual_seed(1000 + seed)
            if prop_obj is None:
                z_ev = torch.randn((n_eval, d), device=device, dtype=torch.float32, generator=ge)
                lq_ev = log_std_normal(z_ev)
            else:
                z_ev, lq_ev = prop_obj.sample_and_logq(n_eval, d, device, torch.float32, generator=ge)
            with torch.no_grad():
                lw_ev = lp_z(z_ev) - lq_ev
            ess_f, lz_est, w_norm = kish_ess_and_logz(lw_ev)
            ess_l.append(ess_f)
            logz_l.append(lz_est)
            err_l.append(abs(lz_est - logz_ref) if math.isfinite(lz_est) else 1e3)
            k_l.append(psis_khat(lw_ev))
            if seed == 0:
                x_ev = z_to_x(z_ev)
                me, se, sw2 = compute_moment_and_sw2_errors(x_ev, w_norm.cpu().numpy(), target, ref_entry)
                m_err_l.append(me); sd_err_l.append(se); sw2_l.append(sw2)
        arm_metrics[aname] = {
            "grads": int(gr_used),
            "fit_ms": round(float(fit_ms), 2),
            "ess_mean": float(np.mean(ess_l)),
            "ess_sd": float(np.std(ess_l)),
            "logz_mean": float(np.mean(logz_l)),
            "logz_sd": float(np.std(logz_l)),
            "logz_abs_err": float(np.mean(err_l)),
            "psis_k": float(np.nanmean(k_l)),
            "mean_err_sd": float(m_err_l[0]) if m_err_l and math.isfinite(m_err_l[0]) else None,
            "sd_err_rel": float(sd_err_l[0]) if sd_err_l and math.isfinite(sd_err_l[0]) else None,
            "sliced_w2": float(sw2_l[0]) if sw2_l and math.isfinite(sw2_l[0]) else None,
        }

    # 5. Equal-Gradient-Budget Tuned Short-HMC Steelman (for posterior moment & Sliced-W2 comparison!)
    if d <= 128 and (target.has_official_ref or (ref_entry is not None and ref_entry.get("ref_mean_u") is not None)):
        torch.cuda.synchronize()
        ts = time.perf_counter()
        z_hmc, acc_hmc, gr_hmc = run_short_hmc_eq_grad(
            lp_z, d, n_chains=200, total_grad_budget=b_grad, n_leapfrog=3,
            device=device, dtype=torch.float32, generator=torch.Generator(device=device).manual_seed(11),
        )
        torch.cuda.synchronize()
        hmc_ms = (time.perf_counter() - ts) * 1000.0
        with torch.no_grad():
            x_hmc = z_to_x(z_hmc)
        w_unif = np.full(z_hmc.shape[0], 1.0 / z_hmc.shape[0], dtype=np.float64)
        me_h, se_h, sw2_h = compute_moment_and_sw2_errors(x_hmc, w_unif, target, ref_entry)
        arm_metrics["Short-HMC"] = {
            "grads": int(gr_hmc),
            "fit_ms": round(float(hmc_ms), 2),
            "hmc_acc": round(float(acc_hmc), 3),
            "mean_err_sd": float(me_h) if math.isfinite(me_h) else None,
            "sd_err_rel": float(se_h) if math.isfinite(se_h) else None,
            "sliced_w2": float(sw2_h) if math.isfinite(sw2_h) else None,
        }

    # Diagnostic summary for AUROC / False-Pass audit
    hs_triage_score = (
        max(diag_raw.k_glob, diag_raw.k_H1)
        + max(diag_raw.tau_tail, 0.0)
        + 0.5 * math.sqrt(max(diag_raw.E0_per_d + diag_raw.E_ng_per_d, 0.0))
    )
    hs_union_score = max(hs_triage_score, diag_raw.psis_k_raw)

    return {
        "case_id": case_id,
        "target": target.name,
        "family": target.family,
        "proposal": prop_name,
        "d": d,
        "is_non_gaussian": bool(target.is_non_gaussian),
        "is_clean_g27": bool(target.is_clean_g27),
        "logz_ref": float(logz_ref),
        "diagnostics": {
            "k_glob": round(diag_raw.k_glob, 4),
            "k_H1": round(diag_raw.k_H1, 4),
            "E0_per_d": round(diag_raw.E0_per_d, 4),
            "E1_per_d": round(diag_raw.E1_per_d, 4),
            "E_ng_per_d": round(diag_raw.E_ng_per_d, 4),
            "tau_tail": round(diag_raw.tau_tail, 4),
            "fun_str": round(diag_raw.fun_str, 3),
            "parent_idx": int(diag_raw.parent_idx),
            "psis_k_raw": round(diag_raw.psis_k_raw, 4),
            "imq_ksd": round(float(ksd_val), 4) if math.isfinite(ksd_val) else None,
            "hs_triage_score": round(float(hs_triage_score), 4),
            "hs_union_score": round(float(hs_union_score), 4),
            "is_clean_gate": bool(diag_raw.is_clean_g27),
            "route": diag_hs.route,
            "hs_base": getattr(prop_hs, "base_type", "?"),
            "hs_df": round(float(getattr(prop_hs, "df", 0.0)), 2),
            "hs_scale": round(float(getattr(prop_hs, "scale", 1.0)), 3),
            "lanczos_ms": round(diag_hs.lanczos_ms, 2),
        },
        "arms": arm_metrics,
    }


def _compute_auroc(labels: List[int], scores: List[float]) -> float:
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    valid = np.isfinite(s)
    y, s = y[valid], s[valid]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = sp_stats.rankdata(s)
    auc = (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def _geomean(vals: List[float], floor: float = 1e-5) -> float:
    arr = np.maximum(np.asarray(vals, dtype=np.float64), floor)
    return float(np.exp(np.mean(np.log(arr))))


def summarize_results(cases: List[dict]) -> dict:
    """Compute full Stage-0a aggregate metrics, paired Wilcoxon tests, bootstrap CIs, and stop-gate audit."""
    subsets = {
        "all_d_le_128": [c for c in cases if c["d"] <= 128],
        "posteriordb_48": [c for c in cases if c["family"] == "posteriordb"],
        "uci_blr_16": [c for c in cases if c["family"] == "uci_blr"],
        "canonical_non_g27": [c for c in cases if c["family"] == "canonical" and c["d"] <= 128 and not c["is_clean_g27"]],
        "non_gaussian_subset": [c for c in cases if c["d"] <= 128 and c["is_non_gaussian"]],
        "low_ess_collinear": [c for c in cases if c["d"] <= 128 and c["arms"]["Raw-IS"]["ess_mean"] < 0.02],
        "high_d_500": [c for c in cases if c["d"] > 128],
    }

    arm_names = ["Raw-IS", "IWMM", "Def-t5", "NGVI-1StepG", "2Line-Stein+T5", "BaM20-Gauss", "BaM20-FixT5", "HS-Repair", "HS-SpecOnly", "HS-NoFunnel", "HS-FunnelGauss", "HS-NoG27Guard"]
    summary_by_subset = {}

    for sname, scases in subsets.items():
        if not scases:
            continue
        s_arms = {}
        for aname in arm_names:
            sub = [c for c in scases if aname in c["arms"]]
            if not sub:
                continue
            ess_v = [c["arms"][aname]["ess_mean"] for c in sub]
            err_v = [c["arms"][aname]["logz_abs_err"] for c in sub]
            k_v = [c["arms"][aname]["psis_k"] for c in sub if math.isfinite(c["arms"][aname]["psis_k"])]
            me_v = [c["arms"][aname]["mean_err_sd"] for c in sub if c["arms"][aname].get("mean_err_sd") is not None]
            sw2_v = [c["arms"][aname]["sliced_w2"] for c in sub if c["arms"][aname].get("sliced_w2") is not None]
            s_arms[aname] = {
                "n": len(sub),
                "geomean_ess": round(_geomean(ess_v), 4),
                "median_ess": round(float(np.median(ess_v)), 4),
                "median_logz_err": round(float(np.median(err_v)), 4),
                "mean_logz_err": round(float(np.mean(err_v)), 4),
                "median_psis_k": round(float(np.median(k_v)), 3) if k_v else None,
                "median_mean_err_sd": round(float(np.median(me_v)), 4) if me_v else None,
                "median_sliced_w2": round(float(np.median(sw2_v)), 4) if sw2_v else None,
            }
        # Short-HMC moment/W2 summary if present
        hmc_sub = [c for c in scases if "Short-HMC" in c["arms"]]
        if hmc_sub:
            me_h = [c["arms"]["Short-HMC"]["mean_err_sd"] for c in hmc_sub if c["arms"]["Short-HMC"].get("mean_err_sd") is not None]
            sw2_h = [c["arms"]["Short-HMC"]["sliced_w2"] for c in hmc_sub if c["arms"]["Short-HMC"].get("sliced_w2") is not None]
            s_arms["Short-HMC"] = {
                "n": len(hmc_sub),
                "median_mean_err_sd": round(float(np.median(me_h)), 4) if me_h else None,
                "median_sliced_w2": round(float(np.median(sw2_h)), 4) if sw2_h else None,
            }

        # Paired Wilcoxon + 95% Bootstrap CI of log(ESS_HS / ESS_base) for key steelmen
        wilcoxon_vs = {}
        for base in ["Raw-IS", "IWMM", "Def-t5", "NGVI-1StepG", "2Line-Stein+T5", "BaM20-Gauss", "BaM20-FixT5"]:
            paired = [c for c in scases if base in c["arms"] and "HS-Repair" in c["arms"]]
            if len(paired) >= 5:
                e_hs = np.maximum([c["arms"]["HS-Repair"]["ess_mean"] for c in paired], 1e-5)
                e_b = np.maximum([c["arms"][base]["ess_mean"] for c in paired], 1e-5)
                log_ratios = np.log(e_hs / e_b)
                gm_ratio = float(np.exp(np.mean(log_ratios)))
                try:
                    _, p_val = sp_stats.wilcoxon(log_ratios, zero_method="zsplit")
                except Exception:
                    p_val = float("nan")
                rng = np.random.default_rng(42)
                boot = [float(np.exp(np.mean(rng.choice(log_ratios, size=len(log_ratios), replace=True)))) for _ in range(1000)]
                ci_lo, ci_hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
                win_rate = float(np.mean(e_hs >= e_b))
                wilcoxon_vs[base] = {
                    "n": len(paired),
                    "geomean_ess_ratio": round(gm_ratio, 3),
                    "ci95": [round(ci_lo, 3), round(ci_hi, 3)],
                    "win_rate": round(win_rate, 3),
                    "wilcoxon_p": float(f"{p_val:.3e}") if math.isfinite(p_val) else None,
                }

        summary_by_subset[sname] = {"arms": s_arms, "hs_vs_baselines": wilcoxon_vs}

    # Diagnostic Audit (Falsifier (b)) across all cases with d <= 128 (where IMQ-KSD is computed) and all cases
    diag_cases = [c for c in cases if c["d"] <= 128]
    labels_01 = [1 if c["arms"]["Raw-IS"]["logz_abs_err"] > 0.10 else 0 for c in diag_cases]
    labels_025 = [1 if c["arms"]["Raw-IS"]["logz_abs_err"] > 0.25 else 0 for c in diag_cases]
    s_psis = [c["diagnostics"]["psis_k_raw"] for c in diag_cases]
    s_ess = [1.0 - c["arms"]["Raw-IS"]["ess_mean"] for c in diag_cases]
    s_ksd = [c["diagnostics"]["imq_ksd"] if c["diagnostics"]["imq_ksd"] is not None else float("nan") for c in diag_cases]
    s_hs = [c["diagnostics"]["hs_triage_score"] for c in diag_cases]
    s_hsu = [c["diagnostics"]["hs_union_score"] for c in diag_cases]

    n_fail_01 = sum(labels_01)
    psis_false_pass = sum(1 for c, y in zip(diag_cases, labels_01) if y == 1 and c["diagnostics"]["psis_k_raw"] < 0.70)
    hs_false_pass = sum(1 for c, y in zip(diag_cases, labels_01) if y == 1 and c["diagnostics"]["is_clean_gate"])
    fp_reduction = (1.0 - hs_false_pass / max(psis_false_pass, 1)) if psis_false_pass > 0 else 1.0

    diag_audit = {
        "n_cases": len(diag_cases),
        "n_fail_gt_0.10_nats": n_fail_01,
        "n_pass_le_0.10_nats": len(diag_cases) - n_fail_01,
        "auroc_0.10": {
            "PSIS_khat": round(_compute_auroc(labels_01, s_psis), 4),
            "1_minus_ESS": round(_compute_auroc(labels_01, s_ess), 4),
            "IMQ_KSD": round(_compute_auroc(labels_01, s_ksd), 4),
            "HS_Diag": round(_compute_auroc(labels_01, s_hs), 4),
            "HS_Union_PSIS": round(_compute_auroc(labels_01, s_hsu), 4),
        },
        "auroc_0.25": {
            "PSIS_khat": round(_compute_auroc(labels_025, s_psis), 4),
            "1_minus_ESS": round(_compute_auroc(labels_025, s_ess), 4),
            "IMQ_KSD": round(_compute_auroc(labels_025, s_ksd), 4),
            "HS_Diag": round(_compute_auroc(labels_025, s_hs), 4),
            "HS_Union_PSIS": round(_compute_auroc(labels_025, s_hsu), 4),
        },
        "psis_false_pass_at_0.70": psis_false_pass,
        "psis_false_pass_rate": round(psis_false_pass / max(n_fail_01, 1), 4),
        "hs_false_pass_count": hs_false_pass,
        "hs_false_pass_rate": round(hs_false_pass / max(n_fail_01, 1), 4),
        "false_pass_reduction_pct": round(100.0 * fp_reduction, 2),
    }

    return {"subsets": summary_by_subset, "diagnostic_audit": diag_audit}


def main() -> None:
    t_start = time.perf_counter()
    enforce_fp32_strict()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== AR105-07 Stage-0a Full Equal-Gradient-Budget Matrix on {gpu_name} (FP32 strict, allow_tf32={torch.backends.cuda.matmul.allow_tf32}) ===")

    pdb_dir = "/root/qll/ar-exp/AR105-07/data/posteriordb"
    adb_dir = "/root/qll/ar-exp/AR105-07/data/adbench"
    ref_path = "/root/qll/ar-exp/AR105-07/data/stage0a_refs_v2.json"

    print("\n--- Step 1: Loading/Building Held-Out FP64 AIS/HMC References (G29) ---")
    refs = load_or_build_references(pdb_dir, adb_dir, ref_path, device)

    all_cases: List[dict] = []

    # Step 2: 12 Official posteriordb Models x 4 Frozen Proposals
    print("\n--- Step 2: 12 Official posteriordb Models x 4 Frozen Proposals (48 cases) ---")
    prop_builders = [
        ("ADVI-MF", lambda lp, d: fit_advi_mf(lp, d, device, torch.float32, steps=1000, seed=0)),
        ("ADVI-FR", lambda lp, d: fit_advi_fr(lp, d, device, torch.float32, steps=800 if d <= 30 else 500, seed=0)),
        ("Pathfinder", lambda lp, d: fit_pathfinder(lp, d, device, torch.float32, max_iters=70, seed=0)),
        ("RealNVP", lambda lp, d: fit_realnvp(lp, d, device, torch.float32, steps=350, seed=0)),
    ]

    for pname in STAGE0A_POSTERIORDB_MODELS:
        tgt = build_posteriordb_target(pname, pdb_dir, device=device, dtype=torch.float32)
        ref_e = refs[pname]
        lz_ref = ref_e["logz_ref"]
        for p_label, p_fn in prop_builders:
            fp = p_fn(tgt.log_prob_fn, tgt.d)
            cid = f"pdb::{pname}::{p_label}"
            res = evaluate_case(cid, tgt, fp, lz_ref, ref_e, device)
            all_cases.append(res)
            a = res["arms"]
            print(
                f"  [{pname[:24]:24s} | {p_label:10s}] B={a['HS-Repair']['grads']:4d} {res['diagnostics']['route']:18s} "
                f"ESS: Raw={a['Raw-IS']['ess_mean']:.3f} IW={a['IWMM']['ess_mean']:.3f} NG={a['NGVI-1StepG']['ess_mean']:.3f} "
                f"2LT5={a['2Line-Stein+T5']['ess_mean']:.3f} BmG={a['BaM20-Gauss']['ess_mean']:.3f} BmT={a['BaM20-FixT5']['ess_mean']:.3f} "
                f"HS={a['HS-Repair']['ess_mean']:.3f} | |dZ| Raw={a['Raw-IS']['logz_abs_err']:.3f} HS={a['HS-Repair']['logz_abs_err']:.3f}"
            )

    # Step 3: 4 Real UCI BLR Models x 4 Frozen Proposals
    print("\n--- Step 3: 4 Real UCI/ADBench BLR Models x 4 Frozen Proposals (16 cases) ---")
    for uname in STAGE0A_UCI_BLR_MODELS:
        tgt = build_uci_blr_target(uname, adb_dir, prior_sd=5.0, device=device, dtype=torch.float32)
        ref_e = refs[tgt.name]
        lz_ref = ref_e["logz_ref"]
        for p_label, p_fn in prop_builders:
            fp = p_fn(tgt.log_prob_fn, tgt.d)
            cid = f"uci::{tgt.name}::{p_label}"
            res = evaluate_case(cid, tgt, fp, lz_ref, ref_e, device)
            all_cases.append(res)
            a = res["arms"]
            print(
                f"  [{tgt.name:24s} | {p_label:10s}] B={a['HS-Repair']['grads']:4d} {res['diagnostics']['route']:18s} "
                f"ESS: Raw={a['Raw-IS']['ess_mean']:.3f} IW={a['IWMM']['ess_mean']:.3f} NG={a['NGVI-1StepG']['ess_mean']:.3f} "
                f"2LT5={a['2Line-Stein+T5']['ess_mean']:.3f} BmG={a['BaM20-Gauss']['ess_mean']:.3f} BmT={a['BaM20-FixT5']['ess_mean']:.3f} "
                f"HS={a['HS-Repair']['ess_mean']:.3f} | |dZ| Raw={a['Raw-IS']['logz_abs_err']:.3f} HS={a['HS-Repair']['logz_abs_err']:.3f}"
            )

    # Step 4: 15 Canonical & P0 Stress Targets (Exact logZ = 0)
    print("\n--- Step 4: 15 Canonical & P0 Stress Cases (Exact logZ = 0) ---")
    canonical_specs = [
        ("G27_Clean_N0I20", False),
        ("Gauss_d100_rho95", False),
        ("StudentT_df3_d20", True),
        ("StudentT_df5_d20", True),
        ("StudentT_df10_d20", True),
        ("Corr_StudentT_df5_d20", True),
        ("NealFunnel_d10", False),
        ("NealFunnel_d10", True),
        ("HeavyFunnel_t5_d10", True),
        ("Banana_d10", True),
        ("RotatedFunnel_d10", True),
        ("Bimodal_delta55_d10", False),
        ("Iso13_d500", False),
        ("Bulk5Spikes_d500", False),
        ("SpikedGauss_d500", False),
    ]
    for cname, use_advi in canonical_specs:
        tgt = build_canonical_target(cname, device=device, dtype=torch.float32)
        fp = fit_advi_mf(tgt.log_prob_fn, tgt.d, device, torch.float32, steps=1000, seed=0) if use_advi else None
        cid = f"canon::{cname}::{'ADVI-MF' if use_advi else 'RawBase'}"
        res = evaluate_case(cid, tgt, fp, 0.0, None, device)
        all_cases.append(res)
        a = res["arms"]
        if tgt.d <= 128:
            print(
                f"  [{cname:24s} | {'ADVI-MF' if use_advi else 'RawBase':10s}] B={a['HS-Repair']['grads']:4d} {res['diagnostics']['route']:18s} "
                f"ESS: Raw={a['Raw-IS']['ess_mean']:.3f} 2LT5={a['2Line-Stein+T5']['ess_mean']:.3f} BmG={a['BaM20-Gauss']['ess_mean']:.3f} "
                f"BmT={a['BaM20-FixT5']['ess_mean']:.3f} HS={a['HS-Repair']['ess_mean']:.3f} | |dZ| Raw={a['Raw-IS']['logz_abs_err']:.3f} HS={a['HS-Repair']['logz_abs_err']:.3f}"
            )
        else:
            print(
                f"  [{cname:24s} | {'RawBase':10s}] B={a['HS-Repair']['grads']:4d} {res['diagnostics']['route']:18s} "
                f"ESS: Raw={a['Raw-IS']['ess_mean']:.4f} DefT5={a['Def-t5']['ess_mean']:.4f} HS={a['HS-Repair']['ess_mean']:.4f} "
                f"| |dZ| Raw={a['Raw-IS']['logz_abs_err']:.3f} HS={a['HS-Repair']['logz_abs_err']:.4f} ms={res['diagnostics']['lanczos_ms']:.1f}"
            )

    summary = summarize_results(all_cases)
    total_s = time.perf_counter() - t_start

    payload = {
        "meta": {
            "idea_id": "AR105-07",
            "stage": "Stage-0a",
            "gpu_name": gpu_name,
            "dtype": "torch.float32",
            "allow_tf32": False,
            "probe_seeds": PROBE_SEEDS,
            "n_diag": 1500,
            "n_eval": 3000,
            "n_cases": len(all_cases),
            "elapsed_s": round(total_s, 1),
            "gpu_hours": round(total_s / 3600.0, 4),
        },
        "summary": summary,
        "cases": all_cases,
    }
    out_path = "/root/qll/ar-exp/AR105-07/stage0a_full_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\n=== Stage-0a Complete in {total_s:.1f}s ({total_s/3600.0:.4f} GPUh) -> {out_path} ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
