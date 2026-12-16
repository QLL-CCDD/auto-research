"""
Auto-Research v4.2 Tier-1 Strictly Disjoint 3-Holdout-Seed Multi-Robot Verification (NV5-12 UBB-Tow):
  - Holdout seeds: [101, 201, 301] (100% disjoint from probe_seed=777, G5 verified)
  - 64 episodes/seed x 3 seeds = N=192 episodes per regime per robot!
  - 4 Regimes:
      1. ubbtow_clean_beyond_reach
      2. ubbtow_stribeck_slingshot (mu_s = 1.85 * mu_d)
      3. ubbtow_2d_cross_axis (random pull angle +-20 deg)
      4. ubbtow_ood_visco_noise (unknown random damping ratio zeta in [0.04, 0.28], 2x noise 0.20 N, random angle)
  - 2 Public 7-DoF Industrial Manipulators (zero hyper-parameter retuning):
      * Franka Emika Panda (robosuite 1.4.1 verbatim MJCF)
      * KUKA LBR iiwa 14 (robosuite 1.4.1 verbatim MJCF)
  - 10 Strictly-Matched Arms (single-variable parity G8) -> 15,360 real 3D multi-body episodes!
"""
import argparse
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import stage0_panda3d_ubbtow as base
import tier1_harness as th


def make_tier1_specs(n_eval: int, seed: int, regime: str):
    if regime != "ubbtow_ood_visco_noise":
        return base.make_specs(n_eval, seed, regime)
    rng = np.random.default_rng(seed)
    specs = []
    for i in range(n_eval):
        m = float(rng.uniform(1.5, 5.5))
        mu_d = float(rng.uniform(0.05, 0.22))
        mu_s = mu_d * float(rng.uniform(1.25, 1.85))
        kc = float(rng.uniform(180.0, 2200.0))
        zeta = float(rng.uniform(0.04, 0.28))
        L0 = float(rng.uniform(0.16, 0.34))
        slack_margin = float(rng.uniform(0.04, 0.10))
        D_goal = float(rng.uniform(0.82, 1.15))
        pull_angle = float(rng.uniform(math.pi / 2.0 - 0.35, math.pi / 2.0 + 0.35))
        specs.append({
            "env_seed": int(seed + i * 31), "m": m, "mu_d": mu_d, "mu_s": mu_s,
            "kc": kc, "zeta": zeta, "ft_noise": 0.20, "ft_delay_steps": 1,
            "L0": L0, "slack_margin": slack_margin, "D_goal": D_goal, "pull_angle": pull_angle,
        })
    assert len(set(s["env_seed"] for s in specs)) == n_eval
    return specs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-seed", type=int, default=64)
    ap.add_argument("--workers", type=int, default=min(16, max(1, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--out", type=str, default="results/tier1_holdout_3seeds_n192.json")
    args = ap.parse_args()

    t0 = time.time()
    holdout_seeds = [101, 201, 301]
    assert 777 not in holdout_seeds
    robots = ["panda", "iiwa"]
    regimes = [
        "ubbtow_clean_beyond_reach",
        "ubbtow_stribeck_slingshot",
        "ubbtow_2d_cross_axis",
        "ubbtow_ood_visco_noise",
    ]
    arms = [
        "Oracle_UBB_Tow",
        "Ours_UBB_Tow",
        "Ablation_NoViscoDamp_DoubleInt",
        "Ablation_NoElasticComp",
        "Ablation_SingleInt_Deriv",
        "Steelman_DirectAccel_RLS",
        "Steelman_StaticFric_Heur",
        "Veto1_NominalMu_Release",
        "Veto1_Conservative_MinMu",
        "Veto1_Creep_To_Reach",
    ]

    # Verify strict zero t=0 leakage on both public robots before running holdout suite
    t0_checks = {}
    for rb in robots:
        env = base.PandaTetherTowEnv(robot_name=rb)
        f1 = env.configure_episode({"m": 1.5, "mu_d": 0.05, "mu_s": 0.06, "kc": 200.0, "L0": 0.16, "slack_margin": 0.05})
        f2 = env.configure_episode({"m": 5.5, "mu_d": 0.22, "mu_s": 0.40, "kc": 2200.0, "L0": 0.34, "slack_margin": 0.08})
        t0_checks[rb] = th.assert_zero_t0_leakage({"light_slippery_soft": f1, "heavy_rough_stiff": f2}, atol=1e-6)
    print(f"[TIER-1 PRE-CHECK OK] panda={t0_checks['panda']['zero_t0_leakage_verified']} | iiwa={t0_checks['iiwa']['zero_t0_leakage_verified']}", flush=True)

    results = {}
    where_it_fails = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for rb in robots:
            print(f"\n================ ROBOT: {rb.upper()} (N={args.n_per_seed*len(holdout_seeds)}/regime) ================", flush=True)
            rb_res = {}
            rb_raw = {arm: {rg: [] for rg in regimes} for arm in arms}
            rb_seed_srs = {arm: {rg: [] for rg in regimes} for arm in arms}
            rb_specs_all = {rg: [] for rg in regimes}
            rb_rows_ours = {rg: [] for rg in regimes}

            # Build strictly disjoint episode specs across all 3 holdout seeds
            for sd in holdout_seeds:
                for idx, rg in enumerate(regimes):
                    rb_specs_all[rg].extend(make_tier1_specs(args.n_per_seed, sd * 100 + 8000 + idx * 1000, rg))

            for arm in arms:
                ta = time.time()
                rb_res[arm] = {}
                parts = []
                for rg in regimes:
                    specs_rg = rb_specs_all[rg]
                    rows = list(ex.map(base._worker_run, [(rb, arm, sp) for sp in specs_rg]))
                    succ = [r["success"] for r in rows]
                    rb_raw[arm][rg] = succ
                    if arm == "Ours_UBB_Tow":
                        rb_rows_ours[rg] = rows
                    # Per-seed breakdown
                    per_seed = []
                    for s_i in range(len(holdout_seeds)):
                        chunk = succ[s_i * args.n_per_seed : (s_i + 1) * args.n_per_seed]
                        per_seed.append(round(100.0 * float(np.mean(chunk)), 2))
                    rb_seed_srs[arm][rg] = per_seed
                    sr = float(np.mean(succ))
                    d = {
                        "n": len(succ),
                        "sr": round(sr, 4),
                        "sr_pct": round(100.0 * sr, 2),
                        "seed_mean_pct": round(float(np.mean(per_seed)), 2),
                        "seed_std_pct": round(float(np.std(per_seed, ddof=1)), 2),
                        "per_seed_sr_pct": per_seed,
                        "ci95_pct": base._boot_ci95(succ, seed=101),
                        "err_cm": round(float(np.mean([r["err_cm"] for r in rows])), 2),
                        "snap_ok_pct": round(100.0 * float(np.mean([r["ok_snap"] for r in rows])), 2),
                        "max_F": round(float(np.mean([r["max_tension"] for r in rows])), 1),
                        "mu_mape": round(float(np.mean([r["mu_mape_pct"] for r in rows])), 2),
                        "m_mape": round(float(np.mean([r["m_mape_pct"] for r in rows])), 2),
                    }
                    rb_res[arm][rg] = d
                    parts.append(f"{rg[7:15]}={d['sr_pct']:5.1f}±{d['seed_std_pct']:3.1f}%(e={d['err_cm']:4.1f},muE={d['mu_mape']:4.1f}%)")
                print(f"  {arm:30s} | {' | '.join(parts)} | {time.time()-ta:.1f}s", flush=True)

            # Paired exact McNemar & summary vs strongest baseline / strongest ablation
            bnames = ["Steelman_DirectAccel_RLS", "Steelman_StaticFric_Heur", "Veto1_NominalMu_Release", "Veto1_Conservative_MinMu", "Veto1_Creep_To_Reach"]
            abnames = ["Ablation_NoViscoDamp_DoubleInt", "Ablation_NoElasticComp", "Ablation_SingleInt_Deriv"]
            comp = {}
            for rg in regimes:
                best_b = max(bnames, key=lambda k: rb_res[k][rg]["sr"])
                best_ab = max(abnames, key=lambda k: rb_res[k][rg]["sr"])
                mc_b = base._mcnemar_exact(rb_raw["Ours_UBB_Tow"][rg], rb_raw[best_b][rg])
                mc_ab = base._mcnemar_exact(rb_raw["Ours_UBB_Tow"][rg], rb_raw[best_ab][rg])
                comp[rg] = {
                    "ours_sr_pct": rb_res["Ours_UBB_Tow"][rg]["sr_pct"],
                    "oracle_sr_pct": rb_res["Oracle_UBB_Tow"][rg]["sr_pct"],
                    "best_baseline": best_b,
                    "best_baseline_sr_pct": rb_res[best_b][rg]["sr_pct"],
                    "net_vs_best_baseline_pp": round(rb_res["Ours_UBB_Tow"][rg]["sr_pct"] - rb_res[best_b][rg]["sr_pct"], 2),
                    "mcnemar_vs_best_baseline": mc_b,
                    "best_ablation": best_ab,
                    "best_ablation_sr_pct": rb_res[best_ab][rg]["sr_pct"],
                    "net_vs_best_ablation_pp": round(rb_res["Ours_UBB_Tow"][rg]["sr_pct"] - rb_res[best_ab][rg]["sr_pct"], 2),
                    "mcnemar_vs_best_ablation": mc_ab,
                }
                print(f"  [SUMMARY {rb.upper()} {rg:26s}] Ours={comp[rg]['ours_sr_pct']:.1f}% | vs {best_b}={comp[rg]['best_baseline_sr_pct']:.1f}% ({comp[rg]['net_vs_best_baseline_pp']:+.1f}pp, W-L={mc_b['w']}-{mc_b['l']}, p={mc_b['p']:.2e}) | vs {best_ab}={comp[rg]['best_ablation_sr_pct']:.1f}% ({comp[rg]['net_vs_best_ablation_pp']:+.1f}pp, p={mc_ab['p']:.2e})", flush=True)

            # Where It Fails bucket disclosure on clean + ood_visco_noise for Ours_UBB_Tow
            wif = {}
            for rg in ("ubbtow_clean_beyond_reach", "ubbtow_ood_visco_noise"):
                sps = rb_specs_all[rg]; rws = rb_rows_ours[rg]
                buckets = {}
                for bname, fn in [
                    ("kc_lt_400", lambda s: s["kc"] < 400.0),
                    ("kc_400_1200", lambda s: 400.0 <= s["kc"] < 1200.0),
                    ("kc_ge_1200", lambda s: s["kc"] >= 1200.0),
                    ("mu_lt_0.08", lambda s: s["mu_d"] < 0.08),
                    ("mu_ge_0.08", lambda s: s["mu_d"] >= 0.08),
                    ("heavy_m_ge_4.0", lambda s: s["m"] >= 4.0),
                    ("light_m_lt_4.0", lambda s: s["m"] < 4.0),
                ]:
                    idx_b = [i for i, s in enumerate(sps) if fn(s)]
                    if idx_b:
                        buckets[bname] = {
                            "n": len(idx_b),
                            "sr_pct": round(100.0 * float(np.mean([rws[i]["success"] for i in idx_b])), 2),
                            "err_cm": round(float(np.mean([rws[i]["err_cm"] for i in idx_b])), 2),
                            "mu_mape": round(float(np.mean([rws[i]["mu_mape_pct"] for i in idx_b])), 2),
                        }
                wif[rg] = buckets
            results[rb] = {"arms": rb_res, "comparisons": comp}
            where_it_fails[rb] = wif

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": "NV5-12 UBB-Tow Tier-1 Strictly Disjoint 3-Holdout-Seed Dual-Robot Verification",
        "probe_seed_excluded": 777,
        "holdout_seeds": holdout_seeds,
        "n_per_seed": args.n_per_seed,
        "n_total_per_regime_per_robot": args.n_per_seed * len(holdout_seeds),
        "total_episodes": args.n_per_seed * len(holdout_seeds) * len(regimes) * len(arms) * len(robots),
        "pre_checks": t0_checks,
        "robots": results,
        "where_it_fails": where_it_fails,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    th.atomic_write_json_no_bom(out_path, payload)
    print(f"\n[SAVED] {out_path} (total_episodes={payload['total_episodes']}, elapsed={payload['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
