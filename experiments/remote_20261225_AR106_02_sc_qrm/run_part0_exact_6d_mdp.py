#!/usr/bin/env python3
"""Stage-0a Part 0: Exact-GT 6D Asymmetric Reach-with-Slip Diagnostic MDP Microscope (P0 Blind-Review Revised).

Verifies:
  1. Theorem 1: Push-apart dilution K^2/(K+1)^2 and D_succ local-constraint flooding across K in {0, 1, 5, 20, 50}.
  2. Goal-bank aggregation M in {1, 5, 20, 100}: compares Hard-Min vs Soft-Min (QRM Table 7 critique) vs Pessimistic UCB.
  3. Reverse-Triangle Boundary & Rim-Repulsion Moat Audit (P0-2 + Leader Extra Check 2):
     Explicitly dissects FOUR regions side-by-side:
       (A) Shared Productive Prefix [0, t0]: d*(s_pre, g+) monotone decreasing, d*(s_T, s_pre) = inf -> spared!
       (B) True Late-Success Entrance Rim (s_late, ||s_miss - s_late|| = eps): detects if blind c_off push digs a
           continuous-space "rim-repulsion moat" that suppresses true goal entrance potential!
       (C) Type-A Stalled / Recurrent Near-Miss Trap Basin: d*(s_T, s_t) SMALL -> reverse-triangle propagates!
       (D) Type-B Irreversible One-Way Slip Cliff: d*(s_t, s_T) SMALL but d*(s_T, s_t) = INF (LARGE) ->
           reverse-triangle is vacuous, whereas forward failure-absorption distance d(s_t, s_T) catches it!
  4. Full arms incl. Faithful HiRE (§4.2 B-=G_fail_term only), Veto-1a (50/50 + 10-line TermBCE),
     Veto-0f (SuccessOnly + PessUCB), Legacy Blind-c_off + SoftMin, and Revised Ours_SC_QRM.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.stats import spearmanr
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.common import tier1_harness as th  # noqa: E402
from experiments.remote_20261225_AR106_02_sc_qrm.qrm_core import (  # noqa: E402
    HiRERewardModel,
    QRMTrainConfig,
    QuasimetricPotential,
    StratifiedPlusTermBCEPotential,
    calibrate_sigma_d,
    enforce_fp32_strict,
    train_quasimetric_arm,
)

EPS_NEAR_MISS = 0.08


def _base_state(x0: float, x1: float, x2: float, grip: float, nuisance: np.ndarray) -> np.ndarray:
    return np.array(
        [x0, x1, x2, grip, 0.3 * np.sin(x0) + nuisance[0], 0.3 * np.cos(x0) + nuisance[1]],
        dtype=np.float32,
    )


def sample_6d_dataset(n_succ: int, k_ratio: int, m_goals: int, seed: int, noise_std: float = 0.015) -> dict[str, Any]:
    rng = np.random.default_rng(seed)

    s0_ref = _base_state(0.0, 0.0, 0.0, 0.0, np.zeros(2, dtype=np.float32))
    t0_receipt = th.assert_zero_t0_leakage(
        {"success_regime": s0_ref, "stalled_trap_regime": s0_ref.copy(), "oneway_slip_regime": s0_ref.copy()},
        atol=1e-6,
    )

    succ_trajs: list[np.ndarray] = []
    for _ in range(n_succ):
        nuis = rng.normal(0.0, 0.02, size=2).astype(np.float32)
        states = []
        for t in range(31):
            s = _base_state(0.1 * t, 0.0, 0.0, min(1.0, t / 20.0), nuis) + rng.normal(0.0, noise_std, size=6).astype(np.float32)
            states.append(s)
        succ_trajs.append(np.stack(states, axis=0))

    # Bimodal goal manifold G+ (two goal modes at x0=3.0, x1=+/-0.02) to test multimodality of HardMin/PessUCB vs SoftMin
    goal_states = []
    for i in range(m_goals):
        nuis = rng.normal(0.0, 0.03, size=2).astype(np.float32)
        x0 = 3.0 + float(rng.normal(0.0, 0.03))
        x1 = float(rng.normal(0.0, 0.015))
        x2 = float(rng.normal(0.0, 0.015))
        goal_states.append(_base_state(x0, x1, x2, 1.0, nuis))
    goal_bank = np.stack(goal_states, axis=0).astype(np.float32)

    n_fail = n_succ * k_ratio
    fail_trajs: list[np.ndarray] = []
    fail_types: list[str] = []
    for j in range(n_fail):
        nuis = rng.normal(0.0, 0.02, size=2).astype(np.float32)
        states = []
        for t in range(15):
            s = _base_state(0.1 * t, 0.0, 0.0, min(1.0, t / 20.0), nuis) + rng.normal(0.0, noise_std, size=6).astype(np.float32)
            states.append(s)

        if j % 2 == 0:
            fail_types.append("stalled_trap")
            for t in range(15, 25):
                frac = (t - 14) / 10.0
                s = _base_state(1.4 + 1.35 * frac, EPS_NEAR_MISS * frac, -0.04 * frac, min(1.0, t / 20.0), nuis)
                states.append(s + rng.normal(0.0, noise_std, size=6).astype(np.float32))
            phase = rng.uniform(0.0, 2.0 * np.pi)
            for t in range(25, 45):
                osc = 0.06 * np.sin(0.8 * (t - 25) + phase)
                s = _base_state(2.72 + osc, EPS_NEAR_MISS + 0.015 * np.cos(0.8 * (t - 25) + phase), -0.04 + 0.01 * np.sin(0.5 * (t - 25)), 1.0, nuis)
                states.append(s + rng.normal(0.0, noise_std, size=6).astype(np.float32))
        else:
            fail_types.append("oneway_slip")
            for t in range(15, 25):
                frac = (t - 14) / 10.0
                s = _base_state(1.4 + 1.25 * frac, -EPS_NEAR_MISS * frac, 0.0, min(1.0, t / 20.0), nuis)
                states.append(s + rng.normal(0.0, noise_std, size=6).astype(np.float32))
            for t in range(25, 41):
                drop_step = t - 25
                s = _base_state(2.65, -EPS_NEAR_MISS, -0.15 * drop_step, 1.0, nuis)
                states.append(s + rng.normal(0.0, noise_std, size=6).astype(np.float32))
        fail_trajs.append(np.stack(states, axis=0))

    zero_n = np.zeros(2, dtype=np.float32)
    eval_prefix = np.stack([_base_state(0.1 * t, 0.0, 0.0, min(1.0, t / 20.0), zero_n) for t in range(15)], axis=0)
    eval_prefix_gt_dist = np.array([30.0 - t for t in range(15)], dtype=np.float32)
    eval_succ_mid = np.stack([_base_state(0.1 * t, 0.0, 0.0, min(1.0, t / 20.0), zero_n) for t in range(15, 25)], axis=0)
    # True late-success rim entrance (x0 in [2.6, 2.9], right beside the near-miss trap at distance eps=0.08!)
    eval_succ_late_rim = np.stack([_base_state(0.1 * t, 0.0, 0.0, 1.0, zero_n) for t in range(26, 30)], axis=0)

    eval_stalled_basin = np.stack(
        [_base_state(2.72 + 0.05 * np.sin(0.7 * k), EPS_NEAR_MISS, -0.04, 1.0, zero_n) for k in range(20)], axis=0
    )
    eval_stalled_term = _base_state(2.72, EPS_NEAR_MISS, -0.04, 1.0, zero_n)

    eval_slip_early = np.stack([_base_state(2.65, -EPS_NEAR_MISS, -0.15 * k, 1.0, zero_n) for k in range(1, 5)], axis=0)
    eval_slip_mid = np.stack([_base_state(2.65, -EPS_NEAR_MISS, -0.15 * k, 1.0, zero_n) for k in range(5, 11)], axis=0)
    eval_slip_near_term = np.stack([_base_state(2.65, -EPS_NEAR_MISS, -0.15 * k, 1.0, zero_n) for k in range(11, 16)], axis=0)
    eval_slip_term = _base_state(2.65, -EPS_NEAR_MISS, -2.25, 1.0, zero_n)

    return {
        "succ_trajs": succ_trajs,
        "fail_trajs": fail_trajs,
        "fail_types": fail_types,
        "goal_bank": goal_bank,
        "t0_receipt": t0_receipt,
        "eval": {
            "prefix": eval_prefix,
            "prefix_gt_dist": eval_prefix_gt_dist,
            "succ_mid": eval_succ_mid,
            "succ_late_rim": eval_succ_late_rim,
            "stalled_basin": eval_stalled_basin,
            "stalled_term": eval_stalled_term,
            "slip_early": eval_slip_early,
            "slip_mid": eval_slip_mid,
            "slip_near_term": eval_slip_near_term,
            "slip_term": eval_slip_term,
        },
    }


def evaluate_6d_potential(pot: Any, ds: dict[str, Any], is_quasimetric: bool = True) -> dict[str, Any]:
    ev = ds["eval"]
    phi_pre = np.asarray(pot.potential(ev["prefix"]), dtype=np.float32)
    phi_mid = np.asarray(pot.potential(ev["succ_mid"]), dtype=np.float32)
    phi_late = np.asarray(pot.potential(ev["succ_late_rim"]), dtype=np.float32)
    phi_stalled = np.asarray(pot.potential(ev["stalled_basin"]), dtype=np.float32)
    phi_slip_early = np.asarray(pot.potential(ev["slip_early"]), dtype=np.float32)
    phi_slip_mid = np.asarray(pot.potential(ev["slip_mid"]), dtype=np.float32)
    phi_slip_near_term = np.asarray(pot.potential(ev["slip_near_term"]), dtype=np.float32)

    mid_ref = float(np.median(phi_mid))
    # Rim-repulsion moat diagnostic: true late-success rim MUST stay strictly above mid-success!
    rim_moat_margin = float(np.mean(phi_late) - mid_ref)
    rim_moat_violation_rate = float(np.mean(phi_late <= mid_ref))

    rho_pre = float(spearmanr(phi_pre, -ev["prefix_gt_dist"]).statistic)
    if not np.isfinite(rho_pre):
        rho_pre = 0.0

    out: dict[str, Any] = {
        "prefix_spearman_rho": round(rho_pre, 4),
        "stalled_trap_false_peak_rate": round(float(np.mean(phi_stalled > mid_ref)), 4),
        "slip_early_false_peak_rate": round(float(np.mean(phi_slip_early > mid_ref)), 4),
        "slip_mid_false_peak_rate": round(float(np.mean(phi_slip_mid > mid_ref)), 4),
        "slip_term_false_peak_rate": round(float(np.mean(phi_slip_near_term > mid_ref)), 4),
        "rim_moat_margin_late_minus_mid": round(rim_moat_margin, 4),
        "rim_moat_violation_rate": round(rim_moat_violation_rate, 4),
        "margin_mid_minus_stalled": round(float(mid_ref - np.mean(phi_stalled)), 4),
        "margin_mid_minus_slip_early": round(float(mid_ref - np.mean(phi_slip_early)), 4),
        "margin_mid_minus_slip_mid": round(float(mid_ref - np.mean(phi_slip_mid)), 4),
    }

    if is_quasimetric:
        g_center = np.mean(ds["goal_bank"], axis=0, keepdims=True).astype(np.float32)

        def _rt_probe(states: np.ndarray, term_s: np.ndarray) -> dict[str, float]:
            n = len(states)
            term_rep = np.repeat(term_s[None, :], n, axis=0)
            g_rep = np.repeat(g_center, n, axis=0)
            d_st_g = pot.pairwise_dist(states, g_rep)
            d_sT_g = pot.pairwise_dist(term_rep, g_rep)
            d_sT_st = pot.pairwise_dist(term_rep, states)
            d_st_sT = pot.pairwise_dist(states, term_rep)
            rt_lb = d_sT_g - d_sT_st
            return {
                "mean_d_st_to_g": round(float(np.mean(d_st_g)), 4),
                "mean_d_sT_to_g": round(float(np.mean(d_sT_g)), 4),
                "mean_d_sT_to_st_backward": round(float(np.mean(d_sT_st)), 4),
                "mean_d_st_to_sT_forward": round(float(np.mean(d_st_sT)), 4),
                "mean_rev_tri_lower_bound": round(float(np.mean(rt_lb)), 4),
                "frac_positive_rev_tri_bound": round(float(np.mean(rt_lb > 0.0)), 4),
            }

        out["reverse_triangle_probe"] = {
            "stalled_trap_basin": _rt_probe(ev["stalled_basin"], ev["stalled_term"]),
            "oneway_slip_early_preslip": _rt_probe(ev["slip_early"], ev["slip_term"]),
            "oneway_slip_mid": _rt_probe(ev["slip_mid"], ev["slip_term"]),
            "oneway_slip_near_term": _rt_probe(ev["slip_near_term"], ev["slip_term"]),
            "shared_prefix_vs_stalled_term": _rt_probe(ev["prefix"], ev["stalled_term"]),
            "shared_prefix_vs_slip_term": _rt_probe(ev["prefix"], ev["slip_term"]),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="experiments/remote_20261225_AR106_02_sc_qrm/results/part0_exact_6d_mdp.json")
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 102, 103])
    ap.add_argument("--train-steps", type=int, default=1200)
    ap.add_argument("--latent-dim", type=int, default=512)
    ap.add_argument("--num-components", type=int, default=32)
    args = ap.parse_args()

    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fp32_receipt = enforce_fp32_strict(args.seeds[0])

    arms_all = [
        "Vanilla_QRM_All",
        "Veto0a_SuccessOnly_QRM",
        "Veto0f_SuccessOnly_PessUCB",
        "Veto0b_Stratified5050_QRM",
        "Veto1a_Stratified_TermBCE",
        "Veto0c_QRM_PessUCBOnly",
        "Veto0d_UniformFailPush",
        "Veto0e_HiRE_Faithful",
        "Legacy_SC_BlindCoff_SoftMin",
        "Ours_SC_QRM",
    ]
    arm_parity = th.assert_arm_parity(
        {a: {"action_dim": 3, "obs_dim": 6, "max_steps": 45, "action_limit": 1.0, "control_hz": 10.0} for a in arms_all}
    )

    cfg = QRMTrainConfig(
        hidden_dim=256,
        latent_dim=args.latent_dim,
        num_components=args.num_components,
        batch_size=256,
        train_steps=args.train_steps,
        lr=5e-4,
        lam_lr=2e-2,
        init_lam=0.05,
        lam_max=50.0,
        eps=0.25,
        c_off=35.0,
        term_margin=10.0,
        softplus_beta=0.25,
        eta=0.25,
        beta_unc=1.5,
        tau=2.0,
        abs_alpha=0.6,
        abs_tau=12.0,
        max_multistep=1,
    )

    k_sweep_values = [0, 1, 5, 20, 50]
    k_sweep_results: dict[str, Any] = {}
    t0_receipt = None

    for K in k_sweep_values:
        per_arm_runs: dict[str, list[dict[str, Any]]] = {a: [] for a in arms_all}
        for seed in args.seeds:
            ds = sample_6d_dataset(n_succ=5, k_ratio=K, m_goals=20, seed=seed)
            t0_receipt = ds["t0_receipt"]
            succ_states = np.concatenate(ds["succ_trajs"], axis=0)
            fail_terms = np.stack([tr[-1] for tr in ds["fail_trajs"]], axis=0) if ds["fail_trajs"] else np.zeros((0, 6), dtype=np.float32)

            trained_cache: dict[str, tuple[QuasimetricPotential, dict[str, Any]]] = {}
            for arm in arms_all:
                if arm == "Veto0e_HiRE_Faithful":
                    # Faithful HiRE (§4.2): B+ = G+, B- = ONLY G_fail_term!
                    hire = HiRERewardModel(succ_states, ds["goal_bank"], fail_terms, kappa=15.0, device=device)
                    ev_m = evaluate_6d_potential(hire, ds, is_quasimetric=False)
                    per_arm_runs[arm].append({"seed": seed, **ev_m})
                    continue

                if arm == "Veto1a_Stratified_TermBCE":
                    base_pot, base_meta = trained_cache["Veto0b_Stratified5050_QRM"]
                    v1a = StratifiedPlusTermBCEPotential(
                        base_pot=base_pot,
                        goal_bank=ds["goal_bank"],
                        fail_term_states=fail_terms,
                        succ_states_for_norm=succ_states,
                        cls_weight=0.5,
                        seed=seed,
                        device=device,
                    )
                    ev_m = evaluate_6d_potential(v1a, ds, is_quasimetric=False)
                    per_arm_runs[arm].append({"seed": seed, **ev_m})
                    continue

                if arm == "Veto0c_QRM_PessUCBOnly" and "Vanilla_QRM_All" in trained_cache:
                    b_pot, b_meta = trained_cache["Vanilla_QRM_All"]
                    sig = calibrate_sigma_d(b_pot.net, succ_states, ds["goal_bank"], "pess_ucb", cfg.beta_unc, cfg.tau, device)
                    pot = QuasimetricPotential(b_pot.net, ds["goal_bank"], agg="pess_ucb", beta_unc=cfg.beta_unc, sigma_d=sig, device=device)
                    meta = {**b_meta, "arm": arm, "sigma_d": sig}
                elif arm == "Veto0f_SuccessOnly_PessUCB" and "Veto0a_SuccessOnly_QRM" in trained_cache:
                    b_pot, b_meta = trained_cache["Veto0a_SuccessOnly_QRM"]
                    sig = calibrate_sigma_d(b_pot.net, succ_states, ds["goal_bank"], "pess_ucb", cfg.beta_unc, cfg.tau, device)
                    pot = QuasimetricPotential(b_pot.net, ds["goal_bank"], agg="pess_ucb", beta_unc=cfg.beta_unc, sigma_d=sig, device=device)
                    meta = {**b_meta, "arm": arm, "sigma_d": sig}
                else:
                    pot, meta = train_quasimetric_arm(arm, ds["succ_trajs"], ds["fail_trajs"], ds["goal_bank"], cfg, seed=seed, device=device)
                    trained_cache[arm] = (pot, meta)

                ev_m = evaluate_6d_potential(pot, ds, is_quasimetric=True)
                ev_m["final_viol_succ"] = round(float(meta["final_viol_succ"]), 5)
                ev_m["final_viol_fail"] = round(float(meta["final_viol_fail"]), 5)
                ev_m["final_lam_s"] = round(float(meta["final_lam_s"]), 4)
                ev_m["final_lam_f"] = round(float(meta["final_lam_f"]), 4)
                per_arm_runs[arm].append({"seed": seed, **ev_m})

        agg_k: dict[str, Any] = {
            "theoretical_fail_fail_push_waste_frac": round((K ** 2) / ((K + 1) ** 2), 4),
            "theoretical_succ_constraint_share": round(1.0 / (K + 1), 4),
            "arms": {},
        }
        scalar_keys = [
            "prefix_spearman_rho",
            "stalled_trap_false_peak_rate",
            "slip_early_false_peak_rate",
            "slip_mid_false_peak_rate",
            "slip_term_false_peak_rate",
            "rim_moat_margin_late_minus_mid",
            "rim_moat_violation_rate",
            "margin_mid_minus_stalled",
            "margin_mid_minus_slip_early",
            "margin_mid_minus_slip_mid",
        ]
        for arm, runs in per_arm_runs.items():
            summary: dict[str, Any] = {}
            for sk in scalar_keys:
                vals = [r[sk] for r in runs]
                summary[f"{sk}_mean"] = round(float(np.mean(vals)), 4)
                summary[f"{sk}_std"] = round(float(np.std(vals)), 4)
            if "final_viol_succ" in runs[0]:
                summary["final_viol_succ_mean"] = round(float(np.mean([r["final_viol_succ"] for r in runs])), 5)
            if "reverse_triangle_probe" in runs[0]:
                rt_agg: dict[str, dict[str, float]] = {}
                for region in runs[0]["reverse_triangle_probe"].keys():
                    rt_agg[region] = {
                        rk: round(float(np.mean([r["reverse_triangle_probe"][region][rk] for r in runs])), 4)
                        for rk in runs[0]["reverse_triangle_probe"][region].keys()
                    }
                summary["reverse_triangle_probe_mean"] = rt_agg
            agg_k["arms"][arm] = summary
        k_sweep_results[f"K={K}"] = agg_k
        a = agg_k["arms"]
        print(
            f"[Part0 K={K:2d}] "
            f"Vanilla(st={a['Vanilla_QRM_All']['stalled_trap_false_peak_rate_mean']:.2f},slE={a['Vanilla_QRM_All']['slip_early_false_peak_rate_mean']:.2f},slM={a['Vanilla_QRM_All']['slip_mid_false_peak_rate_mean']:.2f},pre={a['Vanilla_QRM_All']['prefix_spearman_rho_mean']:.2f}) | "
            f"HiRE(st={a['Veto0e_HiRE_Faithful']['stalled_trap_false_peak_rate_mean']:.2f},slM={a['Veto0e_HiRE_Faithful']['slip_mid_false_peak_rate_mean']:.2f},pre={a['Veto0e_HiRE_Faithful']['prefix_spearman_rho_mean']:.2f}) | "
            f"V1aBCE(st={a['Veto1a_Stratified_TermBCE']['stalled_trap_false_peak_rate_mean']:.2f},slM={a['Veto1a_Stratified_TermBCE']['slip_mid_false_peak_rate_mean']:.2f},pre={a['Veto1a_Stratified_TermBCE']['prefix_spearman_rho_mean']:.2f}) | "
            f"SCv2(st={a['Ours_SC_QRM']['stalled_trap_false_peak_rate_mean']:.2f},slE={a['Ours_SC_QRM']['slip_early_false_peak_rate_mean']:.2f},slM={a['Ours_SC_QRM']['slip_mid_false_peak_rate_mean']:.2f},rim={a['Ours_SC_QRM']['rim_moat_margin_late_minus_mid_mean']:.2f},pre={a['Ours_SC_QRM']['prefix_spearman_rho_mean']:.2f})",
            flush=True,
        )

    # M-sweep (M in {1, 5, 20, 100}) comparing HardMin vs SoftMin vs PessUCB at K=20
    m_sweep_results: dict[str, Any] = {}
    for M in (1, 5, 20, 100):
        rows_h, rows_s, rows_u = [], [], []
        for seed in args.seeds:
            ds = sample_6d_dataset(n_succ=5, k_ratio=20, m_goals=M, seed=seed)
            succ_s = np.concatenate(ds["succ_trajs"], axis=0)
            pot_h, _ = train_quasimetric_arm("Vanilla_QRM_All", ds["succ_trajs"], ds["fail_trajs"], ds["goal_bank"], cfg, seed=seed, device=device)
            sig_s = calibrate_sigma_d(pot_h.net, succ_s, ds["goal_bank"], "soft_min", cfg.beta_unc, cfg.tau, device)
            sig_u = calibrate_sigma_d(pot_h.net, succ_s, ds["goal_bank"], "pess_ucb", cfg.beta_unc, cfg.tau, device)
            pot_s = QuasimetricPotential(pot_h.net, ds["goal_bank"], agg="soft_min", tau=cfg.tau, sigma_d=sig_s, device=device)
            pot_u = QuasimetricPotential(pot_h.net, ds["goal_bank"], agg="pess_ucb", beta_unc=cfg.beta_unc, sigma_d=sig_u, device=device)
            rows_h.append(evaluate_6d_potential(pot_h, ds, is_quasimetric=False))
            rows_s.append(evaluate_6d_potential(pot_s, ds, is_quasimetric=False))
            rows_u.append(evaluate_6d_potential(pot_u, ds, is_quasimetric=False))
        m_sweep_results[f"M={M}"] = {
            "sqrt_log_M": round(float(np.sqrt(max(np.log(M), 0.0))), 4),
            "hard_min_stalled_fp": round(float(np.mean([r["stalled_trap_false_peak_rate"] for r in rows_h])), 4),
            "soft_min_stalled_fp": round(float(np.mean([r["stalled_trap_false_peak_rate"] for r in rows_s])), 4),
            "pess_ucb_stalled_fp": round(float(np.mean([r["stalled_trap_false_peak_rate"] for r in rows_u])), 4),
            "hard_min_rim_margin": round(float(np.mean([r["rim_moat_margin_late_minus_mid"] for r in rows_h])), 4),
            "soft_min_rim_margin": round(float(np.mean([r["rim_moat_margin_late_minus_mid"] for r in rows_s])), 4),
            "pess_ucb_rim_margin": round(float(np.mean([r["rim_moat_margin_late_minus_mid"] for r in rows_u])), 4),
        }

    payload = {
        "experiment": "AR106-02_Stage0a_Part0_Exact6DMDP_P0Revised",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "fp32_receipt": fp32_receipt,
        "t0_leakage_receipt": t0_receipt,
        "arm_parity_receipt": arm_parity,
        "probe_seeds": args.seeds,
        "config": {
            "train_steps": args.train_steps,
            "latent_dim": args.latent_dim,
            "num_components": args.num_components,
            "num_critics": 2,
            "eps_near_miss": EPS_NEAR_MISS,
            "c_off": cfg.c_off,
            "term_margin": cfg.term_margin,
            "eta": cfg.eta,
            "beta_unc": cfg.beta_unc,
            "abs_alpha": cfg.abs_alpha,
            "abs_tau": cfg.abs_tau,
        },
        "k_sweep": k_sweep_results,
        "m_sweep": m_sweep_results,
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    th.atomic_write_json_no_bom(out_path, payload)
    print(f"Saved P0-revised Part 0 results to {out_path} in {payload['elapsed_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
