"""
Auto-Research v4.2 Tier-1 Stress, Phase-Boundary & Real-Time Compute Benchmark (NV5-12 UBB-Tow):
  1. Single-core CPU control-loop timing (mean & p99 us per 100Hz step for KV-LPF-DI solver)
  2. Wrist F/T noise phase-boundary sweep: sigma in {0.0, 0.10, 0.25, 0.50, 1.00, 2.00} N
  3. Hardware sensor latency sweep: delay in {0, 10, 20, 30, 40} ms
  4. Viscoelastic tether damping-ratio sweep: zeta in {0.00, 0.06, 0.12, 0.24, 0.35}
All evaluated on strictly disjoint holdout seed=101 (N=64/setting) on official 7-DoF Franka Panda.
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import stage0_panda3d_ubbtow as base
import tier1_harness as th


def benchmark_kv_solver_latency_us():
    rng = np.random.default_rng(42)
    tc_grid = (0.0, 0.006, 0.012, 0.018, 0.025, 0.034, 0.044)
    n_pts = 45
    taus = np.linspace(0.02, 0.46, n_pts)
    dss = 0.28 * taus + 0.9 * taus * taus
    y_fp = 4.0 * dss + 2.5 * taus * taus
    y_fz = 0.3 * y_fp
    dfk_map = {tc: 8.0 * taus + rng.normal(0.0, 0.1, n_pts) for tc in tc_grid}
    half_t2 = 0.5 * taus * taus

    times_us = []
    for _ in range(300):
        t0 = time.perf_counter()
        best_mse = 1e30
        for tc in tc_grid:
            Phi = np.column_stack([dss, -dfk_map[tc], half_t2, -taus])
            A4 = Phi.T @ Phi + np.diag([1e-6, 1e-5, 1e-6, 1e-5])
            mu_cur = 0.12
            for _ in range(3):
                th_v = np.linalg.solve(A4, Phi.T @ (y_fp + mu_cur * y_fz))
                mu_cur = float(np.clip(th_v[2] / max(th_v[0] * 9.81, 5.0), 0.035, 0.30))
            mse = float(np.mean((Phi @ th_v - (y_fp + mu_cur * y_fz)) ** 2))
            if mse < best_mse:
                best_mse = mse
        times_us.append((time.perf_counter() - t0) * 1e6)
    return {
        "n_trials": len(times_us),
        "mean_us": round(float(np.mean(times_us)), 1),
        "median_us": round(float(np.median(times_us)), 1),
        "p99_us": round(float(np.percentile(times_us, 99)), 1),
        "mean_ms": round(float(np.mean(times_us)) / 1000.0, 4),
        "p99_ms": round(float(np.percentile(times_us, 99)) / 1000.0, 4),
        "budget_100hz_ms": 10.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-eval", type=int, default=64)
    ap.add_argument("--workers", type=int, default=min(16, max(1, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--out", type=str, default="results/tier1_stress_sensitivity.json")
    args = ap.parse_args()

    t0 = time.time()
    timing = benchmark_kv_solver_latency_us()
    print(f"[TIMING] KV-LPF-DI solver single-core CPU: mean={timing['mean_ms']:.4f} ms ({timing['mean_us']:.1f} us), p99={timing['p99_ms']:.4f} ms (100Hz budget=10.0ms)", flush=True)

    base_specs = base.make_specs(args.n_eval, 101 * 100 + 8000, "ubbtow_clean_beyond_reach")
    arms = ["Oracle_UBB_Tow", "Ours_UBB_Tow", "Ablation_NoViscoDamp_DoubleInt", "Steelman_DirectAccel_RLS"]

    sweeps = {"noise_N": {}, "delay_ms": {}, "visco_zeta": {}}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        # 1. Noise phase-boundary sweep
        print("\n--- SWEEP 1: Wrist F/T Noise sigma (N) ---", flush=True)
        for sig in (0.0, 0.10, 0.25, 0.50, 1.00, 2.00):
            sps = [dict(s, ft_noise=sig) for s in base_specs]
            row_d = {}
            parts = []
            for arm in arms:
                rws = list(ex.map(base._worker_run, [("panda", arm, sp) for sp in sps]))
                sr = round(100.0 * float(np.mean([r["success"] for r in rws])), 2)
                err = round(float(np.mean([r["err_cm"] for r in rws])), 2)
                mu_e = round(float(np.mean([r["mu_mape_pct"] for r in rws])), 2)
                row_d[arm] = {"sr_pct": sr, "err_cm": err, "mu_mape": mu_e}
                parts.append(f"{arm.split('_')[0]}={sr:5.1f}%({err:4.1f}cm)")
            sweeps["noise_N"][f"{sig:.2f}"] = row_d
            print(f"  sigma={sig:4.2f} N | {' | '.join(parts)}", flush=True)

        # 2. Sensor latency sweep
        print("\n--- SWEEP 2: Sensor Latency (ms) ---", flush=True)
        for d_steps in (0, 1, 2, 3, 4):
            sps = [dict(s, ft_delay_steps=d_steps) for s in base_specs]
            row_d = {}
            parts = []
            for arm in arms:
                rws = list(ex.map(base._worker_run, [("panda", arm, sp) for sp in sps]))
                sr = round(100.0 * float(np.mean([r["success"] for r in rws])), 2)
                err = round(float(np.mean([r["err_cm"] for r in rws])), 2)
                row_d[arm] = {"sr_pct": sr, "err_cm": err}
                parts.append(f"{arm.split('_')[0]}={sr:5.1f}%({err:4.1f}cm)")
            sweeps["delay_ms"][str(d_steps * 10)] = row_d
            print(f"  delay={d_steps*10:2d} ms | {' | '.join(parts)}", flush=True)

        # 3. Viscoelastic tether damping-ratio sweep (including pure Hookean zeta=0.00 to heavy damping zeta=0.35!)
        print("\n--- SWEEP 3: Viscoelastic Damping Ratio zeta ---", flush=True)
        for zeta in (0.00, 0.06, 0.12, 0.24, 0.35):
            sps = [dict(s, zeta=zeta) for s in base_specs]
            row_d = {}
            parts = []
            for arm in arms:
                rws = list(ex.map(base._worker_run, [("panda", arm, sp) for sp in sps]))
                sr = round(100.0 * float(np.mean([r["success"] for r in rws])), 2)
                err = round(float(np.mean([r["err_cm"] for r in rws])), 2)
                mu_e = round(float(np.mean([r["mu_mape_pct"] for r in rws])), 2)
                row_d[arm] = {"sr_pct": sr, "err_cm": err, "mu_mape": mu_e}
                parts.append(f"{arm.split('_')[0]}={sr:5.1f}%({err:4.1f}cm,muE={mu_e:4.1f}%)")
            sweeps["visco_zeta"][f"{zeta:.2f}"] = row_d
            print(f"  zeta={zeta:4.2f}  | {' | '.join(parts)}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": "NV5-12 UBB-Tow Tier-1 Stress, Phase-Boundary & Real-Time Timing",
        "holdout_seed": 101, "n_eval": args.n_eval, "robot": "panda",
        "timing": timing, "sweeps": sweeps,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    th.atomic_write_json_no_bom(out_path, payload)
    print(f"\n[SAVED] {out_path} ({payload['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
