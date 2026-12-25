#!/usr/bin/env python3
"""AR101-06 Stage-0a Addendum: Unconfounded Converged-MDN Ring-Basin Crucible (d_a=5, L_Q=50).

Fixes the under-trained MDN confound observed in v3 Part 1a (where 1200 steps @ lr=3e-4 left
pure-supervised GMM_BC_ArgmaxQ at ood_d=0.253, trap=43.8%). Uses lr_mdn=1e-3 and 2500 steps
so pure-MLE MDN converges cleanly (ood_d < 0.08, trap ~ 0%) across ALL MDN-based comparators,
isolating the true scientific separation between Basin-AC, Unweighted Basin-AC, GEM, IQL+MDN,
MDN+2Step ProxGrad, CFPI, ReBRAC-H2048, and FQL.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
for _cand in [_HERE.parent / "common", _HERE]:
    if (_cand / "tier1_harness.py").exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
import tier1_harness as th  # noqa: E402

if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
from basin_ac_core import (  # noqa: E402
    BasinACAgent,
    CFPIGMMAgent,
    FQLAgent,
    GEMAgent,
    GMMBCArgmaxQAgent,
    IQLMDNBestOfKAgent,
    MDN2StepProxGradAgent,
    NaiveMoGReBRACAgent,
    ReBRACAgent,
    UnweightedWTAReBRACAgent,
)
from run_stage0a_microscope import MultimodalRingBasinEnv, eval_arm_action  # noqa: E402


def build_arm(arm: str, obs_dim: int, act_dim: int, device: torch.device, beta: float = 3.0):
    if arm == "ReBRAC_EqualWC_H2048":
        return ReBRACAgent(obs_dim, act_dim, hidden=2048, beta=beta).to(device)
    if arm == "GMM_BC_ArgmaxQ":
        a = GMMBCArgmaxQAgent(obs_dim, act_dim, num_modes=8, hidden=512).to(device)
        a.opt_mdn = torch.optim.Adam(a.mdn.parameters(), lr=1e-3)
        return a
    if arm == "IQL_MDN_BestOfK":
        a = IQLMDNBestOfKAgent(obs_dim, act_dim, num_modes=8, hidden=512, expectile=0.7).to(device)
        a.opt_mdn = torch.optim.Adam(a.mdn.parameters(), lr=1e-3)
        return a
    if arm == "MDN_2Step_ProxGrad":
        a = MDN2StepProxGradAgent(obs_dim, act_dim, num_modes=8, hidden=512, beta=beta, prox_steps=2).to(device)
        a.opt_mdn = torch.optim.Adam(a.mdn.parameters(), lr=1e-3)
        return a
    if arm == "CFPI_GMM":
        a = CFPIGMMAgent(obs_dim, act_dim, num_modes=8, hidden=512, cfpi_beta=0.06).to(device)
        a.opt_mdn = torch.optim.Adam(a.mdn.parameters(), lr=1e-3)
        return a
    if arm == "Naive_MoG_ReBRAC":
        return NaiveMoGReBRACAgent(obs_dim, act_dim, num_modes=8, hidden=512, beta=beta, lr=1e-3).to(device)
    if arm == "GEM":
        a = GEMAgent(obs_dim, act_dim, num_modes=8, hidden=512, temp=0.8).to(device)
        a.opt_mdn = torch.optim.Adam(a.mdn.parameters(), lr=1e-3)
        return a
    if arm == "Unweighted_WTA_ReBRAC":
        return UnweightedWTAReBRACAgent(obs_dim, act_dim, num_modes=8, hidden=512, beta=beta).to(device)
    if arm == "Unweighted_BasinAC":
        a = BasinACAgent(obs_dim, act_dim, num_modes=8, hidden=512, beta=beta, backup_mode="lse", dead_p_mask=1e-3, head_weight_mode="uniform").to(device)
        a.opt_mdn = torch.optim.Adam(a.mdn.parameters(), lr=1e-3)
        return a
    if arm == "BasinAC_SoftP":
        a = BasinACAgent(obs_dim, act_dim, num_modes=8, hidden=512, beta=beta, backup_mode="lse", dead_p_mask=1e-3, head_weight_mode="soft_p").to(device)
        a.opt_mdn = torch.optim.Adam(a.mdn.parameters(), lr=1e-3)
        return a
    if arm == "BasinAC_HardMask":
        a = BasinACAgent(obs_dim, act_dim, num_modes=8, hidden=512, beta=beta, backup_mode="lse", dead_p_mask=1e-3, head_weight_mode="hard_mask").to(device)
        a.opt_mdn = torch.optim.Adam(a.mdn.parameters(), lr=1e-3)
        return a
    if arm == "BasinAC_Mahalanobis":
        a = BasinACAgent(obs_dim, act_dim, num_modes=8, hidden=512, beta=0.4, backup_mode="lse", dead_p_mask=1e-3, head_weight_mode="hard_mask", mahalanobis_prox=True).to(device)
        a.opt_mdn = torch.optim.Adam(a.mdn.parameters(), lr=1e-3)
        return a
    if arm == "FQL_Ref":
        return FQLAgent(obs_dim, act_dim, hidden=512, alpha=15.0, flow_steps=10).to(device)
    raise ValueError(arm)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202])
    parser.add_argument("--steps", type=int, default=2500)
    args = parser.parse_args()

    t0 = time.perf_counter()
    fp32_info = th.enforce_strict_fp32(seed=101, deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    arms = [
        "ReBRAC_EqualWC_H2048",
        "GMM_BC_ArgmaxQ",
        "IQL_MDN_BestOfK",
        "MDN_2Step_ProxGrad",
        "CFPI_GMM",
        "Naive_MoG_ReBRAC",
        "GEM",
        "Unweighted_WTA_ReBRAC",
        "Unweighted_BasinAC",
        "BasinAC_SoftP",
        "BasinAC_HardMask",
        "BasinAC_Mahalanobis",
        "FQL_Ref",
    ]
    arm_cfgs = {a: {"action_dim": 5, "obs_dim": 8, "max_steps": 1, "action_limit": 1.0, "control_hz": 1.0} for a in arms}
    parity = th.assert_arm_parity(arm_cfgs)

    env = MultimodalRingBasinEnv(obs_dim=8, act_dim=5, curvature_lq=50.0, device=device)
    per_arm: dict[str, list[dict[str, float]]] = {a: [] for a in arms}
    oracle_rets, static_rets = [], []

    for seed in args.seeds:
        ds = env.sample_offline_dataset(n_samples=16384, seed=seed)
        g_eval = torch.Generator(device=device).manual_seed(seed + 50_000)
        s_eval = torch.randn(512, 8, generator=g_eval, device=device)
        s_eval = s_eval / s_eval.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        nu_eval, a_star = env.get_centers_and_peak(s_eval)
        oracle_rets.append(float(env.true_reward_and_metrics(s_eval, a_star)["reward"].mean().item()))
        static_rets.append(float(env.true_reward_and_metrics(s_eval, nu_eval[:, 0, :])["reward"].mean().item()))

        for arm in arms:
            th.enforce_strict_fp32(seed=seed, deterministic=False)
            agent = build_arm(arm, obs_dim=8, act_dim=5, device=device, beta=3.0)
            N = ds["obs"].shape[0]
            last_info: dict[str, float] = {}
            for step in range(args.steps):
                idx = torch.randint(0, N, (256,), device=device)
                last_info = agent.update_step(
                    ds["obs"][idx], ds["act"][idx], ds["rew"][idx], ds["nxt_obs"][idx], ds["done"][idx],
                    update_actor=(step % 2 == 0), has_next=False,
                )
            act_pred = eval_arm_action(agent, s_eval)
            m = env.true_reward_and_metrics(s_eval, act_pred)
            per_arm[arm].append({
                "seed": seed,
                "return_pct": float(m["reward"].mean().item() * 100.0),
                "opt_mode_rate_pct": float(m["in_opt_basin"].mean().item() * 100.0),
                "ood_dist": float(m["ood_dist"].mean().item()),
                "ood_trap_rate_pct": float(m["ood_trap"].mean().item() * 100.0),
                "eff_modes": float(last_info.get("eff_modes", 1.0)),
            })

    summary: dict[str, Any] = {}
    print(f"=== CONVERGED-MDN RING CRUCIBLE (d_a=5, L_Q=50, lr_mdn=1e-3, steps={args.steps}, beta=3.0) ===", flush=True)
    print(f"Oracle peak: {np.mean(oracle_rets)*100:.2f}% | Static mode0: {np.mean(static_rets)*100:.2f}%", flush=True)
    for arm, recs in per_arm.items():
        summary[arm] = {
            "return_pct_mean": float(np.mean([r["return_pct"] for r in recs])),
            "return_pct_std": float(np.std([r["return_pct"] for r in recs])),
            "opt_mode_rate_pct": float(np.mean([r["opt_mode_rate_pct"] for r in recs])),
            "ood_dist": float(np.mean([r["ood_dist"] for r in recs])),
            "ood_trap_rate_pct": float(np.mean([r["ood_trap_rate_pct"] for r in recs])),
            "eff_modes": float(np.mean([r["eff_modes"] for r in recs])),
            "per_seed": recs,
        }
        v = summary[arm]
        print(f"  {arm:24s} ret={v['return_pct_mean']:8.2f}%  opt={v['opt_mode_rate_pct']:6.1f}%  ood_d={v['ood_dist']:.3f}  trap={v['ood_trap_rate_pct']:5.1f}%  effM={v['eff_modes']:.2f}", flush=True)

    payload = {
        "experiment_id": "AR101-06",
        "stage": "stage0a_ring_converged_mdn",
        "hardware_and_precision": fp32_info,
        "probe_seeds": args.seeds,
        "steps": args.steps,
        "beta": 3.0,
        "lr_mdn": 1e-3,
        "arm_parity": parity,
        "oracle_peak_return_pct": float(np.mean(oracle_rets) * 100.0),
        "static_mode0_center_return_pct": float(np.mean(static_rets) * 100.0),
        "arms": summary,
        "elapsed_s": float(time.perf_counter() - t0),
    }
    sha = th.atomic_write_json_no_bom(args.out, payload)
    print(f"[DONE] Saved {args.out} (sha256={sha[:16]}..., elapsed={payload['elapsed_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
