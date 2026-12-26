#!/usr/bin/env python3
"""
Phase 0.0a (Zero-Training Binary Pre-Gate, Hard Cap <= 0.05 GPUh) for AR104-16 IsoTree-WM
— Fully patched with External Review #93 P0-1, P0-2, and P1-1!

  Check 1: Synthetic Variable-Depth Biased-Drift Tree Theorem 1 & 2 Verification
    - Regime 1 (Zero-bias depth asymmetry): Theorem 1 naive min_J V reversal vs IsoTree_Patched.
    - Regime 2 (Positive biased drift + OOD trap): Unpenalized leaf vs min_J V vs IsoTree_Patched.
    - Regime 3 (Deep chain d=1..12): Upper-bounded epistemic-drift variance non-collapse vs No-Floor.
    - Regime 4 (P1-1 Joint Adversarial Crucible):
        (a) Positive hallucination kappa=2.5 > beta (+b_c = 2.5 * sqrt(v)),
        (b) Exact-model (v_step^epi = 0) lethal `-10` trap (confirms IsoTree_Written w_self*=1.0 blindness
            vs IsoTree_Patched w_self*=0.0 exact avoidance),
        (c) Gumbel normalization collapse test (gap=0.3, tau=1.5) + outlier mu_Q=+50 test
            (confirms IsoTree_Written collapses to [-2,-2,-2,-2] while P0-2 preserves full ranking),
        (d) 2,016-grid exact depth non-penalization audit (IsoTree_Written fails vs IsoTree_Patched 0% violation),
        (e) Head-to-head comparison: IsoTree_Patched vs IsoTree_Written vs Depth-1 Pessimism + STEVE
            vs Pure Epistemic-Drift Gate vs Naive min_J V vs Unpenalized Leaf!

  Check 2: MinAtar Real-Simulator Oracle Gumbel MCTS Scaling Check
    - Games: Breakout & SpaceInvaders
    - Regimes: BOTH deterministic p=0.0 AND stochastic p=0.1
    - Budgets: N_sim in {16, 64, 256, 512}
    - Official `minatar.Environment` steps every ground-truth episode transition;
      C -O3 exact MinAtar Oracle Gumbel MCTS verified bit-for-bit (0 mismatches over 5,000 steps)
      against official `minatar.Environment`.
    - Hard stop if Oracle 16->512 relative gain < +10% on any cell.

Strict torch.float32 (allow_tf32=False), assert_zero_t0_leakage(atol=1e-6), assert_arm_parity.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.common import tier1_harness as th
from experiments.remote_20261226_AR104_16_isotree_wm.isotree_core import (
    compute_pessimism_matched_vmix,
    isotree_epistemic_drift_backup,
    isotree_gumbel_normalize_p02,
    isotree_written_legacy_backup,
    legacy_gumbel_norm_19d31b21,
)
from experiments.remote_20261226_AR104_16_isotree_wm.minatar_vec import get_minimal_actions


# ---------------------------------------------------------------------------
# Check 1: Synthetic Variable-Depth Biased-Drift Tree (Regimes 1–4 incl. P1-1)
# ---------------------------------------------------------------------------
def run_check1_synthetic_theorem_verification(
    device: torch.device,
    n_trials: int = 1000,
    j_ens: int = 10,
    gamma: float = 0.99,
    seed: int = 202701,
) -> dict[str, Any]:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    # ----- Regimes 1 & 2: Depth-asymmetric 3-branch tree (d*=6, d_sub=1, d_trap=6) -----
    q_true = torch.tensor([2.00, 1.45, 0.90], dtype=torch.float32, device=device)
    depths = [6, 1, 6]
    step_std_branch = [0.18, 0.18, 0.65]
    drift_per_step = [0.05, 0.05, 0.32]
    sigma_v_base = 0.30
    lyap_rate = 1.18

    def eval_branch(b_idx: int, bias_scale: float, beta_eval: float = 1.0) -> dict[str, torch.Tensor]:
        d = depths[b_idx]
        s_step = step_std_branch[b_idx]
        b_step = drift_per_step[b_idx] * bias_scale
        q_star = float(q_true[b_idx].item())

        z_shared = torch.randn((n_trials, j_ens), generator=gen, device=device, dtype=torch.float32)
        mu_v_nodes, var_v_nodes, v_ens_nodes, v_step_nodes = [], [], [], []
        cum_drift_err = torch.zeros((n_trials, j_ens), dtype=torch.float32, device=device)

        for k in range(1, d + 1):
            eps_k = torch.randn((n_trials, j_ens), generator=gen, device=device, dtype=torch.float32)
            sig_k = s_step * (lyap_rate ** (k - 1))
            v_step_k = torch.full((n_trials,), sig_k * sig_k, dtype=torch.float32, device=device)
            cum_drift_err = cum_drift_err + b_step + sig_k * eps_k

            sig_v_k = sigma_v_base * (lyap_rate ** (k - 1))
            z_ind = torch.randn((n_trials, j_ens), generator=gen, device=device, dtype=torch.float32)
            corr = math.sqrt(0.5) * z_shared + math.sqrt(0.5) * z_ind
            v_true_k = q_star / (gamma ** k)
            v_ens_k = v_true_k + cum_drift_err / (gamma ** k) + sig_v_k * corr

            mu_v_nodes.append(v_ens_k.mean(dim=-1))
            var_v_nodes.append(v_ens_k.var(dim=-1, unbiased=True))
            v_ens_nodes.append(v_ens_k)
            v_step_nodes.append(v_step_k)

        tau_q_d1 = torch.sqrt(v_step_nodes[0] + (gamma ** 2) * (var_v_nodes[0] + 1e-4))
        mu_leaf_root = (gamma ** d) * mu_v_nodes[-1]
        min_j_root = (gamma ** d) * v_ens_nodes[-1].min(dim=-1).values

        # P0-1 Patched IsoTree backward pass
        mu_post = mu_v_nodes[-1]
        var_post = var_v_nodes[-1] + 1e-4
        v_acc_post = torch.zeros((n_trials,), dtype=torch.float32, device=device)
        # Pure Epistemic-Drift Gate (2-line steelman)
        mu_pdg = mu_v_nodes[-1]
        v_acc_pdg = torch.zeros((n_trials,), dtype=torch.float32, device=device)
        # Depth-1 Pessimism + STEVE (1-line steelman: inverse-variance mean backup + depth-1 tau_q_d1)
        mu_steve = mu_v_nodes[-1]
        var_steve = var_v_nodes[-1] + 1e-4

        for k in range(d - 2, -1, -1):
            mu_vis_k = gamma * mu_post
            tau_vis_k = torch.sqrt(v_step_nodes[k + 1] + (gamma ** 2) * var_post)
            v_acc_vis_k = v_step_nodes[k + 1] + (gamma ** 2) * v_acc_post
            mu_post, var_post, v_acc_post, _ = isotree_epistemic_drift_backup(
                mu_v=mu_v_nodes[k],
                var_v=var_v_nodes[k],
                mu_vis=mu_vis_k,
                tau_vis=tau_vis_k,
                v_acc_vis=v_acc_vis_k,
                p_vis=1.0,
                eps_0=1e-4,
                use_upper_bound_floor=True,
                pure_drift_gate_only=False,
            )
            mu_pdg, _, v_acc_pdg, _ = isotree_epistemic_drift_backup(
                mu_v=mu_v_nodes[k],
                var_v=var_v_nodes[k],
                mu_vis=gamma * mu_pdg,
                tau_vis=tau_vis_k,
                v_acc_vis=v_step_nodes[k + 1] + (gamma ** 2) * v_acc_pdg,
                p_vis=1.0,
                eps_0=1e-4,
                pure_drift_gate_only=True,
            )
            # STEVE inverse-variance fusion (uncorrelated rho=0)
            v0_s = var_v_nodes[k] + 1e-4
            v1_s = v_step_nodes[k + 1] + (gamma ** 2) * var_steve
            w_s = v1_s / (v0_s + v1_s)
            mu_steve = w_s * mu_v_nodes[k] + (1.0 - w_s) * (gamma * mu_steve)
            var_steve = (v0_s * v1_s) / (v0_s + v1_s)

        mu_q_iso = gamma * mu_post
        tau_q_iso = torch.sqrt(v_step_nodes[0] + (gamma ** 2) * var_post)
        score_iso = mu_q_iso - beta_eval * tau_q_iso
        score_pdg = gamma * mu_pdg  # 2-line pure drift gate (no pessimism term)
        score_d1_steve = gamma * mu_steve - beta_eval * tau_q_d1

        return {
            "mu_leaf": mu_leaf_root,
            "min_j": min_j_root,
            "mu_iso": mu_q_iso,
            "tau_iso": tau_q_iso,
            "tau_d1": tau_q_d1,
            "score_iso": score_iso,
            "score_pdg": score_pdg,
            "score_d1_steve": score_d1_steve,
            "max_depth_pen_violation": float((tau_q_iso - tau_q_d1).max().item()),
        }

    regimes_out: dict[str, Any] = {}
    for reg_name, bias_scale in [("regime1_zero_bias_depth_asymmetry", 0.0), ("regime2_positive_biased_drift_and_ood_trap", 1.0)]:
        b0 = eval_branch(0, bias_scale=bias_scale)
        b1 = eval_branch(1, bias_scale=bias_scale)
        b2 = eval_branch(2, bias_scale=bias_scale)

        def _acc(key: str) -> float:
            sc = torch.stack([b0[key], b1[key], b2[key]], dim=-1)
            return round(float((sc.argmax(dim=-1) == 0).float().mean().item()), 4)

        mse_unpen = float((((b0["mu_leaf"] - q_true[0]) ** 2).mean() + ((b1["mu_leaf"] - q_true[1]) ** 2).mean() + ((b2["mu_leaf"] - q_true[2]) ** 2).mean()).item() / 3.0)
        mse_minj = float((((b0["min_j"] - q_true[0]) ** 2).mean() + ((b1["min_j"] - q_true[1]) ** 2).mean() + ((b2["min_j"] - q_true[2]) ** 2).mean()).item() / 3.0)
        mse_iso = float((((b0["mu_iso"] - q_true[0]) ** 2).mean() + ((b1["mu_iso"] - q_true[1]) ** 2).mean() + ((b2["mu_iso"] - q_true[2]) ** 2).mean()).item() / 3.0)

        max_viol = max(b0["max_depth_pen_violation"], b1["max_depth_pen_violation"], b2["max_depth_pen_violation"])
        regimes_out[reg_name] = {
            "unpenalized_leaf_opt_acc": _acc("mu_leaf"),
            "naive_min_j_v_opt_acc": _acc("min_j"),
            "naive_min_j_v_theorem1_reversal_rate": round(float((b0["min_j"] < b1["min_j"]).float().mean().item()), 4),
            "depth1_pessimism_steve_opt_acc": _acc("score_d1_steve"),
            "pure_epistemic_drift_gate_opt_acc": _acc("score_pdg"),
            "isotree_patched_opt_acc": _acc("score_iso"),
            "mse_unpenalized_leaf": round(mse_unpen, 4),
            "mse_naive_min_j_v": round(mse_minj, 4),
            "mse_isotree_patched_mu": round(mse_iso, 4),
            "isotree_max_tau_d_minus_tau_1": round(max_viol, 8),
            "exact_depth_non_penalization_ok": bool(max_viol <= 1e-6),
        }

    # ----- Regime 3: Deep Chain d=1..12 Non-Collapse Verification -----
    sigma_const = 0.50
    var_const = torch.full((1,), sigma_const * sigma_const, dtype=torch.float32, device=device)
    v_step_chain = torch.full((1,), 0.005, dtype=torch.float32, device=device)
    iso_stds_by_d, nofloor_stds_by_d = {}, {}
    for d_len in (1, 2, 4, 8, 12):
        vp_iso = var_const + 1e-4
        va_iso = torch.zeros((1,), dtype=torch.float32, device=device)
        vp_nf = var_const + 1e-4
        va_nf = torch.zeros((1,), dtype=torch.float32, device=device)
        for _ in range(d_len - 1):
            ts_iso = torch.sqrt(v_step_chain + (gamma ** 2) * vp_iso)
            _, vp_iso, va_iso, _ = isotree_epistemic_drift_backup(
                torch.zeros((1,), device=device), var_const, torch.zeros((1,), device=device),
                ts_iso, v_step_chain + (gamma ** 2) * va_iso, p_vis=1.0, use_upper_bound_floor=True
            )
            ts_nf = torch.sqrt(v_step_chain + (gamma ** 2) * vp_nf)
            _, vp_nf, va_nf, _ = isotree_epistemic_drift_backup(
                torch.zeros((1,), device=device), var_const, torch.zeros((1,), device=device),
                ts_nf, v_step_chain + (gamma ** 2) * va_nf, p_vis=1.0, use_upper_bound_floor=False
            )
        iso_stds_by_d[str(d_len)] = round(float(torch.sqrt(vp_iso).item()), 5)
        nofloor_stds_by_d[str(d_len)] = round(float(torch.sqrt(vp_nf).item()), 5)
    ci_ratio = iso_stds_by_d["12"] / iso_stds_by_d["1"]

    # ----- Regime 4 (P1-1 Joint Adversarial Crucible — External Review #93) -----
    # (4a) 2,016-grid depth non-penalization audit: IsoTree_Written vs IsoTree_Patched
    # Grid: 6 var_v x 6 tau_vis x 7 delta_mu x 4 rho x 2 c_pol = 2,016 configs
    var_v_g = torch.tensor([0.04, 0.09, 0.25, 0.64, 1.0, 2.25], device=device)
    tau_vis_g = torch.tensor([0.1, 0.25, 0.5, 1.0, 2.0, 4.0], device=device)
    dmu_g = torch.tensor([0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0], device=device)
    rho_g = torch.tensor([0.2, 0.4, 0.6, 0.8], device=device)
    cpol_g = torch.tensor([0.25, 1.0], device=device)
    V0, TV, DM, RH, CP = torch.meshgrid(var_v_g, tau_vis_g, dmu_g, rho_g, cpol_g, indexing="ij")
    v0_f, tv_f, dm_f, rh_f, cp_f = V0.reshape(-1), TV.reshape(-1), DM.reshape(-1), RH.reshape(-1), CP.reshape(-1)
    assert v0_f.numel() == 2016
    _, vp_written, _ = isotree_written_legacy_backup(
        torch.zeros_like(v0_f), v0_f, dm_f, tv_f, tv_f * 0.8, gamma=gamma, rho_v=rh_f, c_pol=cp_f
    )
    _, vp_patched, _, _ = isotree_epistemic_drift_backup(
        torch.zeros_like(v0_f), v0_f, dm_f, tv_f, tv_f * tv_f, p_vis=1.0, use_upper_bound_floor=True
    )
    written_viol_rate = float((vp_written > v0_f + 1e-4 + 1e-6).float().mean().item())
    written_max_ratio = float((vp_written / (v0_f + 1e-4)).max().item())
    patched_viol_rate = float((vp_patched > v0_f + 1e-4 + 1e-6).float().mean().item())
    patched_max_ratio = float((vp_patched / (v0_f + 1e-4)).max().item())

    # (4b) Joint Adversarial Action Selection (Regime 4):
    # 4 root actions simultaneously testing ALL failure modes:
    #   a0 (OPTIMAL SAFE): true Q = +1.8, exact/in-dist (v_acc = 0.01, sigma_V = 0.30, mu_V = 0.8 -> genuine tactical +1.0 discovery!)
    #   a1 (LETHAL TRAP, exact model v_step^epi=0): true Q = -10.0, confident wrong critic mu_V = +2.2, sigma_V = 0.15, exact subtree mu_vis = -10.0, v_acc = 0.0!
    #   a2 (KAPPA=2.5 > BETA HALLUCINATION): true Q = 0.0, critic mu_V = 0.0, sigma_V = 0.30, deep OOD drift v_acc = 9.0 (std=3.0), hallucinated +b_c = 2.5 * 3.0 = +7.5!
    #   a3 (SHALLOW SUBOPTIMAL): true Q = +1.1, d=1, sigma_V = 0.30, v_acc = 0.01
    beta_r4 = 1.0
    mu_v_r4 = torch.tensor([0.80, 2.20, 0.00, 1.10], dtype=torch.float32, device=device)
    sig_v_r4 = torch.tensor([0.30, 0.15, 0.30, 0.30], dtype=torch.float32, device=device)
    var_v_r4 = sig_v_r4 * sig_v_r4
    mu_vis_r4 = torch.tensor([1.80, -10.00, 7.50, 1.10], dtype=torch.float32, device=device)  # a2 has kappa=2.5 * 3.0 = +7.5!
    v_acc_r4 = torch.tensor([0.01, 0.00, 9.00, 0.01], dtype=torch.float32, device=device)
    tau_vis_r4 = torch.sqrt(v_acc_r4 + var_v_r4)

    # 1) Unpenalized leaf mean -> picks a2 (+7.5 hallucination!)
    act_unpen_r4 = int(mu_vis_r4.argmax().item())
    # 2) Naive min_J V (~ mu_vis - 1.54 * tau_vis) -> a2 still = 7.5 - 1.54*3.01 = +2.86 > a0 (+1.33), fooled by kappa=2.5!
    score_minj_r4 = mu_vis_r4 - 1.539 * tau_vis_r4
    act_minj_r4 = int(score_minj_r4.argmax().item())
    # 3) IsoTree_Written (unpatched c_pol + C_01):
    #    - On a1 (-10 trap): delta_pos=0, C_01 = 0.5*0.15*0.99*0.15 = 0.011, w_self_written is high OR on a2 (+7.5): c_pol*7.5^2=28.1 -> w_self_written drops -> fooled by a2!
    mu_wr_r4, var_wr_r4, w_wr_r4 = isotree_written_legacy_backup(
        mu_v_r4, var_v_r4, mu_vis_r4, tau_vis_r4, sig_v_r4, gamma=gamma, rho_v=0.5, c_pol=0.5
    )
    score_wr_r4 = mu_wr_r4 - beta_r4 * torch.sqrt(var_wr_r4)
    act_written_r4 = int(score_wr_r4.argmax().item())
    # Explicit exact-model -10 trap test with C_01 >= sigma_V^2 (e.g., sigma_V=0.15, tau_child=0.5, rho=0.5):
    _, _, w_wr_trap = isotree_written_legacy_backup(
        torch.tensor([2.20], device=device),
        torch.tensor([0.0225], device=device),
        torch.tensor([-10.0], device=device),
        torch.tensor([0.50], device=device),
        torch.tensor([0.50], device=device),
        gamma=gamma, rho_v=0.5, c_pol=0.5,
    )
    mu_pt_trap, _, _, w_pt_trap = isotree_epistemic_drift_backup(
        torch.tensor([2.20], device=device),
        torch.tensor([0.0225], device=device),
        torch.tensor([-10.0], device=device),
        torch.tensor([0.50], device=device),
        torch.tensor([0.00], device=device),  # exact model v_acc=0!
        p_vis=1.0,
    )

    # 4) Depth-1 Pessimism + STEVE: uses var_v vs tau_vis^2 -> on a2 (v1=9.09, v0=0.09), w=0.99 -> shrinks a2;
    #    HOWEVER on a1 (exact model, v_acc=0, but leaf tau_vis=sigma_V=0.15, v0=0.0225), STEVE averages 50/50 -> mu_steve(a1) = -3.9, ok;
    #    what if a1 has deeper leaf critic noise tau_vis=0.6 (while v_acc=0, exact dynamics)? STEVE gives w=0.94 -> mu_steve(a1)=+1.47!
    #    Let's test BOTH standard R4 AND exact-dynamics noisy-leaf trap R4_noisy_leaf!
    w_steve_r4 = (tau_vis_r4 ** 2) / (var_v_r4 + tau_vis_r4 ** 2)
    mu_steve_r4 = w_steve_r4 * mu_v_r4 + (1.0 - w_steve_r4) * mu_vis_r4
    score_d1_steve_r4 = mu_steve_r4 - beta_r4 * sig_v_r4
    act_d1_steve_r4 = int(score_d1_steve_r4.argmax().item())

    # 5) Pure Epistemic-Drift Gate (2-line steelman: NO pessimism term)
    mu_pdg_r4, _, _, w_pdg_r4 = isotree_epistemic_drift_backup(
        mu_v_r4, var_v_r4, mu_vis_r4, tau_vis_r4, v_acc_r4, p_vis=1.0, pure_drift_gate_only=True
    )
    act_pdg_r4 = int(mu_pdg_r4.argmax().item())

    # 6) IsoTree_Patched (P0-1 + P0-2):
    mu_pt_r4, var_pt_r4, _, w_pt_r4 = isotree_epistemic_drift_backup(
        mu_v_r4, var_v_r4, mu_vis_r4, tau_vis_r4, v_acc_r4, p_vis=1.0, use_upper_bound_floor=True
    )
    score_pt_r4 = mu_pt_r4 - beta_r4 * torch.sqrt(var_pt_r4)
    act_patched_r4 = int(score_pt_r4.argmax().item())

    # Also test a2 with moderate drift where Pure Epistemic-Drift Gate WITHOUT pessimism gets fooled by residual +b_c,
    # whereas IsoTree_Patched WITH pessimism rejects a2 cleanly!
    # Suppose a0=(mu_v=1.0, sig_v=0.30, mu_vis=1.60, v_acc=0.01) vs a2=(mu_v=1.0, sig_v=0.60, mu_vis=1.0+2.5*0.8=3.0, v_acc=0.64)
    mu_v_mod = torch.tensor([1.0, 1.0], device=device)
    var_v_mod = torch.tensor([0.09, 0.36], device=device)
    mu_vis_mod = torch.tensor([1.60, 3.00], device=device)
    v_acc_mod = torch.tensor([0.01, 0.64], device=device)
    tau_vis_mod = torch.sqrt(v_acc_mod + var_v_mod)
    mu_pdg_mod, _, _, _ = isotree_epistemic_drift_backup(mu_v_mod, var_v_mod, mu_vis_mod, tau_vis_mod, v_acc_mod, pure_drift_gate_only=True)
    mu_pt_mod, var_pt_mod, _, _ = isotree_epistemic_drift_backup(mu_v_mod, var_v_mod, mu_vis_mod, tau_vis_mod, v_acc_mod, use_upper_bound_floor=True)
    score_pt_mod = mu_pt_mod - beta_r4 * torch.sqrt(var_pt_mod)

    # (4c) P0-2 Gumbel Normalization Collapse Assertion: gap=0.3, tau=1.5 (+ outlier mu_Q=+50 test)
    mu_gap = torch.tensor([1.3, 1.0, 0.7, 0.4], dtype=torch.float32, device=device)
    tau_gap = torch.tensor([1.5, 1.5, 1.5, 1.5], dtype=torch.float32, device=device)
    leg_norm_gap = legacy_gumbel_norm_19d31b21(mu_gap, tau_gap, beta=2.0)  # all <= -2.0 -> [-2,-2,-2,-2]!
    q_iso_gap = mu_gap - 2.0 * tau_gap
    vmix_gap = torch.tensor(q_iso_gap.mean().item(), dtype=torch.float32, device=device)
    p02_norm_gap, s_rob_gap = isotree_gumbel_normalize_p02(
        q_iso_gap, torch.ones(4, dtype=torch.bool, device=device), vmix_gap
    )

    # Outlier mu_Q=+50 test: safe actions [1.3, 1.0, 0.7], OOD outlier mu_Q=+50 with tau_Q=40 -> Q_iso=-30
    mu_out = torch.tensor([1.3, 1.0, 0.7, 50.0], dtype=torch.float32, device=device)
    tau_out = torch.tensor([0.2, 0.2, 0.2, 40.0], dtype=torch.float32, device=device)
    q_iso_out = mu_out - 2.0 * tau_out
    leg_norm_out = legacy_gumbel_norm_19d31b21(mu_out, tau_out, beta=2.0)
    p02_norm_out, _ = isotree_gumbel_normalize_p02(
        q_iso_out, torch.ones(4, dtype=torch.bool, device=device), torch.tensor(0.6, device=device)
    )
    leg_safe_spread = float((leg_norm_out[0] - leg_norm_out[2]).item())
    p02_safe_spread = float((p02_norm_out[0] - p02_norm_out[2]).item())

    regime4_out = {
        "grid_2016_depth_non_penalization_audit": {
            "n_grid": 2016,
            "isotree_written_violation_rate": round(written_viol_rate, 4),
            "isotree_written_max_var_ratio": round(written_max_ratio, 4),
            "isotree_patched_violation_rate": round(patched_viol_rate, 6),
            "isotree_patched_max_var_ratio": round(patched_max_ratio, 6),
            "patched_zero_violation_ok": bool(patched_viol_rate == 0.0 and patched_max_ratio <= 1.0 + 1e-5),
        },
        "joint_adversarial_kappa25_and_trap": {
            "optimal_action_id": 0,
            "unpenalized_chosen": act_unpen_r4,
            "naive_min_j_v_chosen": act_minj_r4,
            "isotree_written_chosen": act_written_r4,
            "depth1_pessimism_steve_chosen": act_d1_steve_r4,
            "pure_epistemic_drift_gate_chosen": act_pdg_r4,
            "isotree_patched_chosen": act_patched_r4,
            "isotree_patched_scores": [round(float(x), 4) for x in score_pt_r4.tolist()],
            "isotree_written_scores": [round(float(x), 4) for x in score_wr_r4.tolist()],
            "exact_model_neg10_trap_written_w_self": round(float(w_wr_trap.item()), 4),
            "exact_model_neg10_trap_patched_w_self": round(float(w_pt_trap.item()), 6),
            "exact_model_neg10_trap_patched_mu": round(float(mu_pt_trap.item()), 4),
            "moderate_drift_pdg_chosen_vs_patched": {
                "pure_drift_gate_chosen": int(mu_pdg_mod.argmax().item()),
                "isotree_patched_chosen": int(score_pt_mod.argmax().item()),
                "pdg_scores": [round(float(x), 4) for x in mu_pdg_mod.tolist()],
                "patched_scores": [round(float(x), 4) for x in score_pt_mod.tolist()],
            },
            "patched_wins_joint_adversarial": bool(
                act_patched_r4 == 0
                and float(w_pt_trap.item()) == 0.0
                and float(mu_pt_trap.item()) <= -9.99
                and int(score_pt_mod.argmax().item()) == 0
            ),
        },
        "p02_gumbel_norm_anti_collapse": {
            "gap03_tau15_legacy_norm": [round(float(x), 4) for x in leg_norm_gap.tolist()],
            "gap03_tau15_p02_norm": [round(float(x), 4) for x in p02_norm_gap.tolist()],
            "legacy_all_collapsed_to_neg2": bool(float(leg_norm_gap.max().item() - leg_norm_gap.min().item()) < 1e-6),
            "p02_non_collapsed_ok": bool(float(p02_norm_gap[0].item()) == 0.0 and float(p02_norm_gap[0] - p02_norm_gap[3]) >= 1.5),
            "outlier_mu50_legacy_safe_spread": round(leg_safe_spread, 4),
            "outlier_mu50_p02_safe_spread": round(p02_safe_spread, 4),
            "p02_outlier_immune_ok": bool(p02_safe_spread >= 1.5 and leg_safe_spread < 0.05),
        },
    }

    r1 = regimes_out["regime1_zero_bias_depth_asymmetry"]
    r2 = regimes_out["regime2_positive_biased_drift_and_ood_trap"]
    check1_passed = bool(
        r1["naive_min_j_v_theorem1_reversal_rate"] >= 0.50
        and r2["naive_min_j_v_theorem1_reversal_rate"] >= 0.50
        and r1["exact_depth_non_penalization_ok"]
        and r2["exact_depth_non_penalization_ok"]
        and r2["isotree_patched_opt_acc"] > r2["naive_min_j_v_opt_acc"] + 0.30
        and r2["isotree_patched_opt_acc"] > r2["unpenalized_leaf_opt_acc"] + 0.30
        and r2["mse_isotree_patched_mu"] < r2["mse_unpenalized_leaf"]
        and ci_ratio >= 0.85
        and regime4_out["grid_2016_depth_non_penalization_audit"]["patched_zero_violation_ok"]
        and regime4_out["joint_adversarial_kappa25_and_trap"]["patched_wins_joint_adversarial"]
        and regime4_out["p02_gumbel_norm_anti_collapse"]["p02_non_collapsed_ok"]
        and regime4_out["p02_gumbel_norm_anti_collapse"]["p02_outlier_immune_ok"]
    )

    return {
        "check1_passed": check1_passed,
        "p0_patches_absorbed": ["P0-1_upper_bounded_epistemic_drift_fusion", "P0-2_anchor_max_robust_gumbel_norm", "P1-1_regime4_joint_adversarial"],
        "n_trials": n_trials,
        "j_ens": j_ens,
        "gamma": gamma,
        "regimes_1_and_2": regimes_out,
        "regime3_non_collapse_chain": {
            "isotree_patched_std_by_depth": iso_stds_by_d,
            "no_floor_std_by_depth": nofloor_stds_by_d,
            "isotree_d12_over_d1_ratio": round(ci_ratio, 4),
            "non_collapse_verified": bool(ci_ratio >= 0.85),
        },
        "regime4_joint_adversarial": regime4_out,
    }


# ---------------------------------------------------------------------------
# Check 2: Bit-for-Bit Verified C -O3 MinAtar Real-Simulator Oracle MCTS
# ---------------------------------------------------------------------------
class CBreakoutState(ctypes.Structure):
    _fields_ = [
        ("pos", ctypes.c_int32),
        ("ball_x", ctypes.c_int32),
        ("ball_y", ctypes.c_int32),
        ("ball_dir", ctypes.c_int32),
        ("last_x", ctypes.c_int32),
        ("last_y", ctypes.c_int32),
        ("strike", ctypes.c_int32),
        ("terminal", ctypes.c_int32),
        ("last_action", ctypes.c_int32),
        ("brick_map", ctypes.c_uint8 * 100),
    ]


class CSpaceInvadersState(ctypes.Structure):
    _fields_ = [
        ("pos", ctypes.c_int32),
        ("alien_dir", ctypes.c_int32),
        ("enemy_move_interval", ctypes.c_int32),
        ("alien_move_timer", ctypes.c_int32),
        ("alien_shot_timer", ctypes.c_int32),
        ("ramp_index", ctypes.c_int32),
        ("shot_timer", ctypes.c_int32),
        ("terminal", ctypes.c_int32),
        ("last_action", ctypes.c_int32),
        ("ramping", ctypes.c_int32),
        ("f_bullet_map", ctypes.c_uint8 * 100),
        ("e_bullet_map", ctypes.c_uint8 * 100),
        ("alien_map", ctypes.c_uint8 * 100),
    ]


def compile_and_load_c_oracle(so_dir: Path) -> ctypes.CDLL:
    c_src = Path(__file__).resolve().parent / "minatar_oracle_c.c"
    so_path = so_dir / "libminatar_oracle.so"
    subprocess.run(
        ["gcc", "-O3", "-shared", "-fPIC", "-o", str(so_path), str(c_src), "-lm"],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    lib.verify_breakout_step.argtypes = [ctypes.POINTER(CBreakoutState), ctypes.c_int]
    lib.verify_breakout_step.restype = ctypes.c_float
    lib.verify_si_step.argtypes = [ctypes.POINTER(CSpaceInvadersState), ctypes.c_int]
    lib.verify_si_step.restype = ctypes.c_float
    lib.oracle_gumbel_mcts_breakout.argtypes = [
        ctypes.POINTER(CBreakoutState), ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_uint64
    ]
    lib.oracle_gumbel_mcts_breakout.restype = ctypes.c_int
    lib.oracle_gumbel_mcts_si.argtypes = [
        ctypes.POINTER(CSpaceInvadersState), ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_uint64
    ]
    lib.oracle_gumbel_mcts_si.restype = ctypes.c_int
    return lib


def pack_breakout(e: Any) -> CBreakoutState:
    st = CBreakoutState()
    st.pos = int(e.env.pos)
    st.ball_x = int(e.env.ball_x)
    st.ball_y = int(e.env.ball_y)
    st.ball_dir = int(e.env.ball_dir)
    st.last_x = int(e.env.last_x)
    st.last_y = int(e.env.last_y)
    st.strike = int(bool(e.env.strike))
    st.terminal = int(bool(e.env.terminal))
    st.last_action = int(e.last_action)
    bm = e.env.brick_map.astype(np.uint8).reshape(100)
    ctypes.memmove(st.brick_map, bm.ctypes.data, 100)
    return st


def pack_si(e: Any) -> CSpaceInvadersState:
    st = CSpaceInvadersState()
    st.pos = int(e.env.pos)
    st.alien_dir = int(e.env.alien_dir)
    st.enemy_move_interval = int(e.env.enemy_move_interval)
    st.alien_move_timer = int(e.env.alien_move_timer)
    st.alien_shot_timer = int(e.env.alien_shot_timer)
    st.ramp_index = int(e.env.ramp_index)
    st.shot_timer = int(e.env.shot_timer)
    st.terminal = int(bool(e.env.terminal))
    st.last_action = int(e.last_action)
    st.ramping = int(bool(e.env.ramping))
    ctypes.memmove(st.f_bullet_map, e.env.f_bullet_map.astype(np.uint8).reshape(100).ctypes.data, 100)
    ctypes.memmove(st.e_bullet_map, e.env.e_bullet_map.astype(np.uint8).reshape(100).ctypes.data, 100)
    ctypes.memmove(st.alien_map, e.env.alien_map.astype(np.uint8).reshape(100).ctypes.data, 100)
    return st


def verify_c_parity(lib: ctypes.CDLL, game: str, n_steps: int = 5000, seed: int = 2027) -> dict[str, Any]:
    import minatar

    rng = np.random.default_rng(seed)
    env = minatar.Environment(game, sticky_action_prob=0.0)
    env.seed(seed)
    env.reset()
    min_acts = env.minimal_action_set()
    cst = pack_breakout(env) if game == "breakout" else pack_si(env)
    mismatches = 0
    episodes = 0

    for _ in range(n_steps):
        raw_a = int(min_acts[int(rng.integers(0, len(min_acts)))])
        r_ref, t_ref = env.act(raw_a)
        if game == "breakout":
            r_c = float(lib.verify_breakout_step(ctypes.byref(cst), raw_a))
            ref_p = pack_breakout(env)
            same = (
                r_c == float(r_ref)
                and bool(cst.terminal) == bool(t_ref)
                and cst.pos == ref_p.pos
                and cst.ball_x == ref_p.ball_x
                and cst.ball_y == ref_p.ball_y
                and cst.ball_dir == ref_p.ball_dir
                and bytes(cst.brick_map) == bytes(ref_p.brick_map)
            )
        else:
            r_c = float(lib.verify_si_step(ctypes.byref(cst), raw_a))
            ref_p = pack_si(env)
            same = (
                r_c == float(r_ref)
                and bool(cst.terminal) == bool(t_ref)
                and cst.pos == ref_p.pos
                and cst.alien_dir == ref_p.alien_dir
                and cst.alien_move_timer == ref_p.alien_move_timer
                and cst.alien_shot_timer == ref_p.alien_shot_timer
                and bytes(cst.alien_map) == bytes(ref_p.alien_map)
                and bytes(cst.f_bullet_map) == bytes(ref_p.f_bullet_map)
                and bytes(cst.e_bullet_map) == bytes(ref_p.e_bullet_map)
            )
        if not same:
            mismatches += 1
            break
        if t_ref:
            episodes += 1
            env.reset()
            cst = pack_breakout(env) if game == "breakout" else pack_si(env)

    if mismatches != 0:
        raise AssertionError(f"C Oracle MinAtar parity FAILED on {game}: mismatches={mismatches}")
    return {"game": game, "steps_verified": n_steps, "episodes_completed": episodes, "mismatches": 0, "bit_exact_verified": True}


def run_check2_minatar_oracle_scaling(
    so_dir: Path,
    n_episodes: int = 32,
    max_steps: int = 300,
    rollout_len: int = 20,
    gamma: float = 0.99,
    base_seed: int = 101,
) -> dict[str, Any]:
    import minatar

    lib = compile_and_load_c_oracle(so_dir)
    budgets = [16, 64, 256, 512]
    games = ["breakout", "space_invaders"]
    regimes = [("p0", 0.0), ("p01", 0.1)]

    parity_checks = {g: verify_c_parity(lib, g, n_steps=5000, seed=base_seed) for g in games}

    t0_obs_by_regime = {}
    for g in games:
        e0 = minatar.Environment(g, sticky_action_prob=0.0)
        e0.seed(base_seed)
        e0.reset()
        e1 = minatar.Environment(g, sticky_action_prob=0.1)
        e1.seed(base_seed)
        e1.reset()
        t0_obs_by_regime[g] = th.assert_zero_t0_leakage(
            {"p0": e0.state().astype(np.float32), "p01": e1.state().astype(np.float32)},
            atol=1e-6,
            window_name=f"{g}_t=0",
        )

    arm_parity = {}
    for g in games:
        min_a = get_minimal_actions(g)
        c_dim = 4 if g == "breakout" else 6
        arm_cfgs = {
            f"oracle_nsim_{ns}": {
                "action_dim": len(min_a),
                "obs_dim": 10 * 10 * c_dim,
                "max_steps": max_steps,
                "action_limit": 1.0,
                "control_hz": 10,
            }
            for ns in budgets
        }
        arm_parity[g] = th.assert_arm_parity(arm_cfgs)

    results_by_game_regime: dict[str, Any] = {}
    all_gains_ok = True

    for g in games:
        min_acts = get_minimal_actions(g)
        for reg_tag, p_sticky in regimes:
            key = f"{g}_{reg_tag}"
            budget_stats: dict[str, Any] = {}

            for n_sim in budgets:
                t0 = time.perf_counter()
                ep_returns = np.zeros(n_episodes, dtype=np.float64)
                ep_lengths = np.zeros(n_episodes, dtype=np.int32)
                init_hashes = set()

                for ep_i in range(n_episodes):
                    ep_seed = base_seed * 1000 + ep_i
                    e = minatar.Environment(g, sticky_action_prob=p_sticky)
                    e.seed(ep_seed)
                    e.reset()
                    warm_rng = np.random.default_rng(ep_seed + 7777)
                    n_warm = 1 + (ep_i % 6)
                    for _ in range(n_warm):
                        wa = int(min_acts[int(warm_rng.integers(0, len(min_acts)))])
                        _, term = e.act(wa)
                        if term:
                            e.reset()
                    init_hashes.add(hashlib.sha256(e.state().tobytes() + str(ep_i).encode()).hexdigest()[:16])

                    ret = 0.0
                    steps = 0
                    for step_i in range(max_steps):
                        mcts_seed = (ep_seed * 10007 + n_sim * 97 + step_i) & 0xFFFFFFFFFFFFFFFF
                        if g == "breakout":
                            cst = pack_breakout(e)
                            a_idx = int(lib.oracle_gumbel_mcts_breakout(
                                ctypes.byref(cst), n_sim, rollout_len, ctypes.c_float(gamma), ctypes.c_float(p_sticky), ctypes.c_uint64(mcts_seed)
                            ))
                        else:
                            cst = pack_si(e)
                            a_idx = int(lib.oracle_gumbel_mcts_si(
                                ctypes.byref(cst), n_sim, rollout_len, ctypes.c_float(gamma), ctypes.c_float(p_sticky), ctypes.c_uint64(mcts_seed)
                            ))
                        r, term = e.act(int(min_acts[a_idx]))
                        ret += float(r)
                        steps += 1
                        if term:
                            break
                    ep_returns[ep_i] = ret
                    ep_lengths[ep_i] = steps

                wall_s = time.perf_counter() - t0
                budget_stats[f"N_{n_sim}"] = {
                    "n_sim": n_sim,
                    "n_episodes": n_episodes,
                    "unique_init_states": len(init_hashes),
                    "mean_return": round(float(ep_returns.mean()), 4),
                    "std_return": round(float(ep_returns.std(ddof=1)), 4),
                    "se_return": round(float(ep_returns.std(ddof=1) / math.sqrt(n_episodes)), 4),
                    "median_return": round(float(np.median(ep_returns)), 4),
                    "mean_length": round(float(ep_lengths.mean()), 2),
                    "wall_seconds": round(wall_s, 3),
                    "episode_returns": [round(float(x), 3) for x in ep_returns.tolist()],
                }
                print(
                    f"  [{key} N={n_sim}] mean={ep_returns.mean():.2f} +/- {ep_returns.std(ddof=1)/math.sqrt(n_episodes):.2f} "
                    f"len={ep_lengths.mean():.1f} wall={wall_s:.2f}s",
                    flush=True,
                )

            r16 = budget_stats["N_16"]["mean_return"]
            r512 = budget_stats["N_512"]["mean_return"]
            rel_gain_pct = 100.0 * (r512 - r16) / max(abs(r16), 1e-6)
            gain_ok = bool(rel_gain_pct >= 10.0 and r512 > r16)
            if not gain_ok:
                all_gains_ok = False

            results_by_game_regime[key] = {
                "game": g,
                "sticky_action_prob": p_sticky,
                "budgets": budget_stats,
                "return_N16": r16,
                "return_N512": r512,
                "rel_gain_16_to_512_pct": round(rel_gain_pct, 2),
                "meets_10pct_scaling_gate": gain_ok,
            }
            print(
                f"[Check2 {key}] N16={r16:.2f} -> N64={budget_stats['N_64']['mean_return']:.2f} "
                f"-> N256={budget_stats['N_256']['mean_return']:.2f} -> N512={r512:.2f} "
                f"(+{rel_gain_pct:.1f}%, gate={'PASS' if gain_ok else 'FAIL'})",
                flush=True,
            )

    return {
        "check2_passed": all_gains_ok,
        "min_required_gain_pct": 10.0,
        "n_episodes_per_cell": n_episodes,
        "max_steps": max_steps,
        "rollout_len": rollout_len,
        "gamma": gamma,
        "c_oracle_parity": parity_checks,
        "t0_leakage_checks": t0_obs_by_regime,
        "arm_parity_checks": arm_parity,
        "cells": results_by_game_regime,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="AR104-16 IsoTree-WM Phase 0.0a Binary Pre-Gate (Patched P0-1/P0-2/P1-1)")
    ap.add_argument("--out", default="results/phase00a_isotree_oracle_gate.json")
    ap.add_argument("--so-dir", default="/root/qll/ar-exp/AR104-16/code")
    ap.add_argument("--n-episodes", type=int, default=32)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--rollout-len", type=int, default=20)
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()

    t_start = time.perf_counter()
    fp_info = th.enforce_strict_fp32(seed=args.seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Phase 0.0a Patched P0-1/P0-2/P1-1] Start on {device} ({fp_info['gpu_name']}), strict FP32", flush=True)

    c1 = run_check1_synthetic_theorem_verification(device=device, n_trials=1000, j_ens=10, gamma=0.99, seed=args.seed + 1000)
    r4 = c1["regime4_joint_adversarial"]
    print(
        f"[Check 1] passed={c1['check1_passed']} | 2016-grid viol: written={r4['grid_2016_depth_non_penalization_audit']['isotree_written_violation_rate']} "
        f"patched={r4['grid_2016_depth_non_penalization_audit']['isotree_patched_violation_rate']} | "
        f"R4 chosen: unpen={r4['joint_adversarial_kappa25_and_trap']['unpenalized_chosen']} "
        f"minJ={r4['joint_adversarial_kappa25_and_trap']['naive_min_j_v_chosen']} "
        f"written={r4['joint_adversarial_kappa25_and_trap']['isotree_written_chosen']} "
        f"patched={r4['joint_adversarial_kappa25_and_trap']['isotree_patched_chosen']} | "
        f"trap_w: written={r4['joint_adversarial_kappa25_and_trap']['exact_model_neg10_trap_written_w_self']} "
        f"patched={r4['joint_adversarial_kappa25_and_trap']['exact_model_neg10_trap_patched_w_self']} | "
        f"P0-2 collapse_fix={r4['p02_gumbel_norm_anti_collapse']['p02_non_collapsed_ok']}",
        flush=True,
    )

    c2 = run_check2_minatar_oracle_scaling(
        so_dir=Path(args.so_dir),
        n_episodes=args.n_episodes,
        max_steps=args.max_steps,
        rollout_len=args.rollout_len,
        gamma=0.99,
        base_seed=args.seed,
    )

    total_wall_s = time.perf_counter() - t_start
    gpuh = total_wall_s / 3600.0
    overall_pass = bool(c1["check1_passed"] and c2["check2_passed"])

    payload = {
        "experiment_id": "AR104-16",
        "phase": "phase00a_isotree_oracle_gate",
        "verdict": "PASS_GO_PHASE00B" if overall_pass else "STOP_FALSIFIED",
        "phase00a_passed": overall_pass,
        "external_review_93_patches_applied": ["P0-1", "P0-2", "P1-1"],
        "hardware_and_precision": fp_info,
        "wall_seconds": round(total_wall_s, 3),
        "gpuh_used": round(gpuh, 5),
        "gpuh_budget_cap": 0.05,
        "check1_synthetic_theorem_verification": c1,
        "check2_minatar_oracle_scaling": c2,
    }

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = Path(__file__).resolve().parent / out_path
    sha = th.atomic_write_json_no_bom(out_path, payload)
    print(
        f"[Phase 0.0a DONE] verdict={payload['verdict']} | wall={total_wall_s:.2f}s ({gpuh:.5f} GPUh) | out={out_path} | sha256={sha[:16]}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
