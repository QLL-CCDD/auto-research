"""
Auto-Research v4.2 Formal Tier-1 Multi-Seed Holdout Evaluation for NV5-08 (RH-GASP)
Zero algorithm changes — imports locked `stage0_panda3d_rhgasp` & `stage0_cross_robot_rhgasp` verbatim!

Evaluates across:
  - 3 strictly disjoint Tier-1 holdout seeds: [101, 201, 301] (N=64 each -> 192 eps/regime/robot!)
  - 2 public 7-DoF industrial manipulators from robosuite 1.4.1: Franka Emika Panda & KUKA LBR iiwa 14
  - 5 regimes per robot:
      1. panda3d_clean_3d          (T=1.95s, fixed 3D cross-axis goal, 5x unknown L1)
      2. panda3d_mid_gust          (T=1.95s, +60ms mid-flight 3D lateral gust)
      3. panda3d_multimode_slosh   (T=1.95s, 2.1x secondary coupled 3D slosh + gust)
      4. panda3d_relaxed_T24       (T=2.40s, clean relaxed deadline anti-cliff audit)
      5. arbitrary_goal_deadline   (RANDOMIZED 3D goal D_x in [-0.20,+0.20], D_y in [0.46,0.70],
                                    D_z in [-0.06,+0.08], RANDOMIZED T_max in [1.75,2.30]s + 50% gust!)
  - All 10 arms (Oracle, Ours, 3 Ablations, 5 Baselines/Steelmen) -> 19,200 real 3D MuJoCo episodes!
"""
import argparse
import importlib.util
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import stage0_cross_robot_rhgasp as cross
import stage0_panda3d_rhgasp as base
import tier1_harness as th

ROBOSUITE_ROOT = Path(importlib.util.find_spec("robosuite").origin).parent
base.PANDA_XML_PATH = str(ROBOSUITE_ROOT / "models" / "assets" / "robots" / "panda" / "robot.xml")


def make_regime_specs(n_eval: int, seed: int, regime: str):
    if regime != "arbitrary_goal_deadline":
        return base.make_eval_specs(n_eval, seed, regime)
    rng = np.random.default_rng(seed)
    specs = []
    for i in range(n_eval):
        L1 = float(rng.uniform(0.14, 0.70))
        m1 = float(rng.uniform(0.45, 1.80))
        zeta1 = float(rng.uniform(0.01, 0.06))
        T_max = float(rng.uniform(1.75, 2.30))
        dx = float(rng.uniform(-0.18, 0.20))
        dy = float(rng.uniform(0.48, 0.70))
        dz = float(rng.uniform(-0.06, 0.08))
        gust = [0.0, 0.0]
        if float(rng.random()) < 0.50:
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            fmag = float(rng.uniform(2.0, 3.6)) * m1
            gust = [fmag * math.cos(ang), fmag * math.sin(ang)]
        specs.append({
            "env_seed": int(seed + i * 31),
            "L1": L1, "m1": m1, "zeta1": zeta1,
            "m2": 1e-4, "L2": 0.08,
            "gust_force_xy": gust,
            "T_max": T_max,
            "delta_goal": [dx, dy, dz],
        })
    assert len(set(s["env_seed"] for s in specs)) == n_eval
    return specs


_ENV_CACHE = {}


def _worker_eval(args_tuple):
    robot_name, arm, seed, regime, specs = args_tuple
    if robot_name not in _ENV_CACHE:
        _ENV_CACHE[robot_name] = base.Panda3DSuspendedEnv() if robot_name == "panda" else cross.GenericRobosuiteSuspendedEnv(robot_name)
    env = _ENV_CACHE[robot_name]
    default_dg = env.delta_goal.copy()
    rows = []
    for sp in specs:
        if "delta_goal" in sp:
            env.delta_goal = np.asarray(sp["delta_goal"], dtype=np.float64)
            env.p_goal = env.p_start + env.delta_goal
        else:
            env.delta_goal = default_dg.copy()
            env.p_goal = env.p_start + env.delta_goal
        rows.append(base.run_arm_episode(env, arm, sp))
    env.delta_goal = default_dg.copy()
    env.p_goal = env.p_start + env.delta_goal
    return robot_name, arm, seed, regime, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-eval", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=str, default="/root/gpufree-data/nv_pipeline/nv5_08_rhgasp/tier1_holdout_3seeds_n192.json")
    args = ap.parse_args()

    t0 = time.time()
    holdout_seeds = [101, 201, 301]
    robots = ["panda", "iiwa"]
    regimes = ["panda3d_clean_3d", "panda3d_mid_gust", "panda3d_multimode_slosh", "panda3d_relaxed_T24", "arbitrary_goal_deadline"]
    arms = [
        "Oracle_3D_RHGASP",
        "Ours_3D_RHGASP",
        "Ablation_EKF_ID",
        "Ablation_1Shot_OpenLoop",
        "Ablation_NoID_FixedWn",
        "Steelman_Taki2026_AugEKF",
        "Steelman_Fixed_ZVD",
        "Steelman_Wideband_EI",
        "Veto1_WristAdmittance",
        "Baseline_Unshaped_MinJerk",
    ]

    # Pre-verify zero t=0 leakage on both robots at atol=1e-6
    for rn in robots:
        env = base.Panda3DSuspendedEnv() if rn == "panda" else cross.GenericRobosuiteSuspendedEnv(rn)
        f_s = env.configure_episode({"L1": 0.15, "m1": 1.0, "zeta1": 0.02, "m2": 1e-4, "L2": 0.08})
        f_l = env.configure_episode({"L1": 0.68, "m1": 1.0, "zeta1": 0.05, "m2": 1e-4, "L2": 0.08})
        f_m = env.configure_episode({"L1": 0.40, "m1": 0.78135, "zeta1": 0.03, "m2": 0.21875, "L2": 0.09})
        chk = th.assert_zero_t0_leakage({"short_L15": f_s, "long_L68": f_l, "multimode": f_m}, atol=1e-6)
        print(f"[PRE-CHECK {rn.upper()}] zero_t0_leakage={chk['zero_t0_leakage_verified']}", flush=True)

    # Build jobs
    jobs = []
    for rn in robots:
        for sd in holdout_seeds:
            for idx, rg in enumerate(regimes):
                specs = make_regime_specs(args.n_eval, sd * 10000 + idx * 1000, rg)
                for arm in arms:
                    jobs.append((rn, arm, sd, rg, specs))

    print(f"[LAUNCH] {len(jobs)} jobs ({len(jobs)*args.n_eval:,} real 3D MuJoCo episodes) on {args.workers} CPU workers...", flush=True)
    raw = {rn: {arm: {rg: {} for rg in regimes} for arm in arms} for rn in robots}
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for rn, arm, sd, rg, rows in ex.map(_worker_eval, jobs):
            raw[rn][arm][rg][sd] = rows
            done += 1
            if done % 50 == 0 or done == len(jobs):
                print(f"  progress {done}/{len(jobs)} ({time.time()-t0:.1f}s)", flush=True)

    summary = {}
    for rn in robots:
        summary[rn] = {"arms": {}, "paired_pooled_n192": {}}
        print(f"\n=== {rn.upper()} TIER-1 HOLDOUT (3 seeds x {args.n_eval} = {3*args.n_eval} eps/regime) ===", flush=True)
        for arm in arms:
            summary[rn]["arms"][arm] = {}
            parts = []
            for rg in regimes:
                seed_srs = [100.0 * float(np.mean([r["success"] for r in raw[rn][arm][rg][sd]])) for sd in holdout_seeds]
                all_rows = [r for sd in holdout_seeds for r in raw[rn][arm][rg][sd]]
                d = {
                    "sr_mean_pct": round(float(np.mean(seed_srs)), 2),
                    "sr_std_pct": round(float(np.std(seed_srs, ddof=1)), 2),
                    "per_seed_sr_pct": [round(x, 2) for x in seed_srs],
                    "peak_deg": round(float(np.mean([r["peak_deg"] for r in all_rows])), 2),
                    "res_deg": round(float(np.mean([r["res_deg"] for r in all_rows])), 2),
                    "pos_err_cm": round(float(np.mean([r["pos_err_cm"] for r in all_rows])), 2),
                    "pos_ok_pct": round(100.0 * float(np.mean([r["ok_pos"] for r in all_rows])), 2),
                }
                summary[rn]["arms"][arm][rg] = d
                parts.append(f"{rg[:10]}={d['sr_mean_pct']:5.1f}±{d['sr_std_pct']:3.1f}%")
            print(f"  {arm:25s} | {' | '.join(parts)}", flush=True)

        for rg in regimes:
            ours_vec = [r["success"] for sd in holdout_seeds for r in raw[rn]["Ours_3D_RHGASP"][rg][sd]]
            summary[rn]["paired_pooled_n192"][rg] = {}
            for other in arms:
                if other in ("Oracle_3D_RHGASP", "Ours_3D_RHGASP"):
                    continue
                other_vec = [r["success"] for sd in holdout_seeds for r in raw[rn][other][rg][sd]]
                summary[rn]["paired_pooled_n192"][rg][other] = base.paired_stats(ours_vec, other_vec)
            best_non_gram = max(
                ["Steelman_Taki2026_AugEKF", "Steelman_Fixed_ZVD", "Steelman_Wideband_EI", "Veto1_WristAdmittance", "Baseline_Unshaped_MinJerk"],
                key=lambda k: summary[rn]["arms"][k][rg]["sr_mean_pct"],
            )
            st_b = summary[rn]["paired_pooled_n192"][rg][best_non_gram]
            st_e = summary[rn]["paired_pooled_n192"][rg]["Ablation_EKF_ID"]
            print(
                f"  [PAIRED {rn}/{rg:23s}] Ours={summary[rn]['arms']['Ours_3D_RHGASP'][rg]['sr_mean_pct']:5.1f}% | "
                f"vs {best_non_gram}({summary[rn]['arms'][best_non_gram][rg]['sr_mean_pct']:4.1f}%): "
                f"{st_b['delta_pp']:+5.1f}pp (W-L={st_b['W']}-{st_b['L']}, p={st_b['mcnemar_p']:.3g}, CI={st_b['ci95_pp']}) | "
                f"vs EKF_ID: {st_e['delta_pp']:+5.1f}pp (p={st_e['mcnemar_p']:.3g})",
                flush=True,
            )

    out = {
        "experiment": "NV5-08 Formal Tier-1 Multi-Seed Holdout Benchmark (Franka Panda + KUKA iiwa, 3 Holdout Seeds x 64 = 192 eps/regime, 5 Regimes incl. Arbitrary 3D Goal/Deadline)",
        "protocol": {
            "holdout_seeds": holdout_seeds,
            "n_eval_per_seed": args.n_eval,
            "n_pooled_per_regime": len(holdout_seeds) * args.n_eval,
            "robots": robots,
            "regimes": regimes,
            "zero_t0_leakage_atol": 1e-6,
            "total_episodes": len(jobs) * args.n_eval,
        },
        "robots": summary,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }
    p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True)
    th.atomic_write_json_no_bom(p, out)
    print(f"\n[SAVED] {p} | elapsed={out['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
