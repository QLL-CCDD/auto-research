"""
Auto-Research v4.2 Tier-1 Stress-Boundary & Real-Time Compute Benchmark for NV5-08 (RH-GASP)
Zero algorithm edits — evaluates locked `Ours_3D_RHGASP` vs `Ablation_EKF_ID` vs `Steelman_Fixed_ZVD`
vs `Veto1_WristAdmittance` on official 7-DoF Franka Panda MuJoCo across:
  1. Wrist F/T Sensor Noise Sweep  : sigma_F in [0.0, 0.25, 0.50, 1.00, 1.50] N (N=64 holdout seed=101)
  2. Sensor Delay Sweep            : delay_ms in [0, 10, 20, 30, 40] ms (N=64 holdout seed=101)
  3. Wall-Clock Hard-Real-Time CPU Latency Benchmark (mean / p95 / p99 ms per control step at 100 Hz)
"""
import argparse
import importlib.util
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import stage0_panda3d_rhgasp as base
import tier1_harness as th

ROBOSUITE_ROOT = Path(importlib.util.find_spec("robosuite").origin).parent
base.PANDA_XML_PATH = str(ROBOSUITE_ROOT / "models" / "assets" / "robots" / "panda" / "robot.xml")
G_ACC = base.G_ACC
M_FLANGE = base.M_FLANGE

_ENV = None


def _get_panda():
    global _ENV
    if _ENV is None:
        _ENV = base.Panda3DSuspendedEnv()
    return _ENV


def run_stress_episode(env, arm: str, spec: dict, noise_std: float, delay_steps: int, measure_time: bool = False):
    dt = env.dt
    T_max = float(spec.get("T_max", env.T_max))
    eval_k = int(round(T_max / dt))
    n_k = int(round((T_max + 0.80) / dt))
    D_vec = env.delta_goal.copy()
    p0 = env.p_start.copy()

    f0 = env.configure_episode(spec)
    erng = np.random.default_rng(spec["env_seed"] + 5555)
    f_m0 = f0 + erng.normal(0.0, noise_std, size=3)
    # Exact variable delay ring buffer of length max(1, delay_steps)
    ft_buf = [(f_m0.copy(), np.zeros(3)) for _ in range(max(1, delay_steps))]

    p_ref = np.zeros(3); v_ref = np.zeros(3); a_prev = np.zeros(3)
    t_id = 0.30
    int1_xy = np.zeros(2); int2_xy = np.zeros(2); int_th_xy = np.zeros(2)
    A_mat = np.zeros((2, 2)); b_vec = np.zeros(2)
    wn_h, zeta_h = 5.6, 0.035
    kf_x = np.zeros((2, 2), dtype=np.float64)
    kf_P = np.array([np.diag([0.05, 0.25]), np.diag([0.05, 0.25])], dtype=np.float64)
    a_plan_x = None; a_plan_y = None; plan_k = 0
    adm_f = np.zeros(2); adm_fp = np.zeros(2)
    ekf_x = np.array([0.0, 0.0, 0.0, 0.0, 5.6], dtype=np.float64)
    ekf_P = np.diag([0.05, 0.2, 0.05, 0.2, 6.0])

    wd0 = 5.6; K0 = math.exp(-0.035 * math.pi); d0 = (1 + K0) ** 2
    imps_zvd = [(1/d0, 0.0), (2*K0/d0, math.pi/wd0), (K0*K0/d0, 2*math.pi/wd0)]

    max_th = 0.0; post_th = 0.0; p_at_T = p0.copy(); v_at_T = np.zeros(3)
    step_ms = []

    for k in range(n_k):
        t = k * dt
        if delay_steps == 0:
            f_m, a_del = ft_buf[-1]
        else:
            f_m, a_del = ft_buf.pop(0)

        t_ctrl0 = time.perf_counter() if measure_time else 0.0
        fpxy = -(f_m[:2] - M_FLANGE * a_del[:2])
        fpz = max(float(f_m[2] - M_FLANGE * (G_ACC + a_del[2])), 1.0)
        th_pr = np.arctan2(fpxy, fpz)

        rhs_di = np.sin(th_pr) + (a_del[:2] / G_ACC) * np.cos(th_pr)
        int1_xy += rhs_di * dt; int2_xy += int1_xy * dt; int_th_xy += th_pr * dt
        if 0.05 <= t <= 0.85:
            for ax in range(2):
                row = np.array([-int2_xy[ax], -int_th_xy[ax]])
                A_mat += np.outer(row, row); b_vec += row * th_pr[ax]

        if arm == "Ablation_EKF_ID":
            txe, dtxe, tye, dtye, wne = ekf_x
            f_st = np.array([
                txe + dt*dtxe,
                dtxe + dt*(-(wne**2)*math.sin(txe) - (wne**2/G_ACC)*a_del[0]*math.cos(txe) - 0.07*wne*dtxe),
                tye + dt*dtye,
                dtye + dt*(-(wne**2)*math.sin(tye) - (wne**2/G_ACC)*a_del[1]*math.cos(tye) - 0.07*wne*dtye),
                wne,
            ])
            F = np.eye(5)
            F[0,1]=dt; F[1,0]=dt*(-(wne**2)*math.cos(txe)+(wne**2/G_ACC)*a_del[0]*math.sin(txe)); F[1,1]=1-0.07*wne*dt
            F[1,4]=dt*(-2*wne*math.sin(txe)-(2*wne/G_ACC)*a_del[0]*math.cos(txe))
            F[2,3]=dt; F[3,2]=dt*(-(wne**2)*math.cos(tye)+(wne**2/G_ACC)*a_del[1]*math.sin(tye)); F[3,3]=1-0.07*wne*dt
            F[3,4]=dt*(-2*wne*math.sin(tye)-(2*wne/G_ACC)*a_del[1]*math.cos(tye))
            ekf_x = f_st; ekf_x[4] = np.clip(ekf_x[4], 3.0, 9.5)
            ekf_P = F @ ekf_P @ F.T + np.diag([1e-5, 5e-4, 1e-5, 5e-4, 4e-3])
            H = np.zeros((2,5)); H[0,0]=1.0; H[1,2]=1.0
            K = ekf_P @ H.T @ np.linalg.inv(H @ ekf_P @ H.T + 0.003*np.eye(2))
            ekf_x = ekf_x + K @ (th_pr - np.array([ekf_x[0], ekf_x[2]]))
            ekf_x[4] = np.clip(ekf_x[4], 3.0, 9.5)
            ekf_P = (np.eye(5) - K @ H) @ ekf_P

        for ax in range(2):
            th_c, dth_c = kf_x[ax]
            F2 = np.array([[1.0, dt], [-(wn_h**2)*dt, 1.0 - 2*zeta_h*wn_h*dt]])
            th_p = th_c + dt * dth_c
            dth_p = dth_c + dt * (-(wn_h**2)*math.sin(th_c) - (wn_h**2/G_ACC)*a_del[ax]*math.cos(th_c) - 2*zeta_h*wn_h*dth_c)
            P_p = F2 @ kf_P[ax] @ F2.T + np.diag([1e-5, 2e-3])
            K2 = P_p[:, 0] / (P_p[0, 0] + 0.0025)
            kf_x[ax] = np.array([th_p, dth_p]) + K2 * (th_pr[ax] - th_p)
            kf_P[ax] = (np.eye(2) - np.outer(K2, np.array([1.0, 0.0]))) @ P_p

        pz_r, vz_r, az_r = base.min_jerk_pva(min(t, T_max), T_max, np.array([D_vec[2]]))
        if arm in ("Ours_3D_RHGASP", "Ablation_EKF_ID"):
            if t < t_id:
                dir_xy = D_vec[:2] / max(float(np.linalg.norm(D_vec[:2])), 1e-6)
                a_xy = dir_xy * (2.2 * math.sin(math.pi * t / (2.0 * t_id)))
            elif k < eval_k:
                need = (a_plan_x is None) or ((k - plan_k >= 15) and (eval_k - k >= 45))
                if need:
                    if arm == "Ablation_EKF_ID":
                        wn_h = float(np.clip(ekf_x[4], 3.2, 9.5)); wn_u, z_u = wn_h, 0.035
                        th_u = np.array([ekf_x[0], ekf_x[2]]); dth_u = np.array([ekf_x[1], ekf_x[3]])
                    else:
                        sol = np.linalg.solve(A_mat + np.diag([1e-8, 5e-3]), b_vec)
                        wn_h = math.sqrt(float(np.clip(sol[0], 3.2**2, 9.5**2)))
                        zeta_h = float(np.clip(sol[1] / (2.0 * wn_h), 0.005, 0.08))
                        wn_u, z_u = wn_h, zeta_h
                        th_u = np.zeros(2); dth_u = np.zeros(2)
                        for ax in range(2):
                            tc, dtc = kf_x[ax]
                            dd = -(wn_u**2)*math.sin(tc) - (wn_u**2/G_ACC)*a_prev[ax]*math.cos(tc) - 2*z_u*wn_u*dtc
                            th_u[ax] = tc + dt*dtc + 0.5*dd*dt*dt; dth_u[ax] = dtc + dd*dt
                    rem = eval_k - k
                    a_plan_x = base.solve_exact_discrete_gram(rem, p_ref[0], v_ref[0], th_u[0], dth_u[0], wn_u, z_u, D_vec[0], dt)
                    a_plan_y = base.solve_exact_discrete_gram(rem, p_ref[1], v_ref[1], th_u[1], dth_u[1], wn_u, z_u, D_vec[1], dt)
                    plan_k = k
                a_xy = np.array([a_plan_x[k - plan_k], a_plan_y[k - plan_k]])
            else:
                a_xy = np.zeros(2)
            a_cmd = np.clip(np.array([a_xy[0], a_xy[1], az_r[0]]), -10.0, 10.0)
            if k < eval_k:
                p_ref = p_ref + v_ref*dt + 0.5*a_cmd*dt*dt; v_ref = v_ref + a_cmd*dt
            else:
                v_ref[:] = 0.0; a_cmd[:] = 0.0
        elif arm == "Steelman_Fixed_ZVD":
            T_m = max(0.35, T_max - imps_zvd[-1][1])
            p_ref, v_ref, a_cmd = base.shaped_pva(min(t, T_max), T_m, D_vec, imps_zvd)
            if k >= eval_k: v_ref[:] = 0.0; a_cmd[:] = 0.0
        elif arm == "Veto1_WristAdmittance":
            p_nom, v_nom, a_nom = base.min_jerk_pva(min(t, T_max), T_max, D_vec)
            adm_f = 0.80 * adm_f + 0.20 * th_pr
            dadm = (adm_f - adm_fp) / dt; adm_fp = adm_f.copy()
            if k < eval_k:
                a_xy = a_nom[:2] + 22.0*(p_nom[:2]-p_ref[:2]) + 9.0*(v_nom[:2]-v_ref[:2]) - 0.5*dadm
                a_cmd = np.clip(np.array([a_xy[0], a_xy[1], a_nom[2]]), -10.0, 10.0)
                p_ref = p_ref + v_ref*dt + 0.5*a_cmd*dt*dt; v_ref = v_ref + a_cmd*dt
            else:
                v_ref[:] = 0.0; a_cmd = np.zeros(3)

        if measure_time and k < eval_k:
            step_ms.append((time.perf_counter() - t_ctrl0) * 1000.0)

        a_prev = a_cmd.copy()
        p_cur, v_cur, fc = env.step_osc_cartesian_accel(p0 + p_ref, v_ref, a_cmd)
        if delay_steps == 0:
            ft_buf[-1] = (fc + erng.normal(0.0, noise_std, size=3), a_cmd.copy())
        else:
            ft_buf.append((fc + erng.normal(0.0, noise_std, size=3), a_cmd.copy()))
        _, _, _, _, t3d = env.get_true_swing_3d()
        max_th = max(max_th, t3d)
        if k == eval_k - 1: p_at_T = p_cur.copy(); v_at_T = v_cur.copy()
        if k >= eval_k - 1: post_th = max(post_th, t3d)

    pe = float(np.linalg.norm(p_at_T - env.p_goal)); ve = float(np.linalg.norm(v_at_T))
    ok = (pe <= 0.045) and (ve <= 0.14) and (math.degrees(max_th) <= env.max_deg) and (math.degrees(post_th) <= env.res_deg)
    return int(ok), math.degrees(post_th), step_ms


def _worker(job):
    tag, arm, noise_std, delay_steps, specs = job
    env = _get_panda()
    outs = [run_stress_episode(env, arm, sp, noise_std, delay_steps, False) for sp in specs]
    sr = round(100.0 * float(np.mean([x[0] for x in outs])), 2)
    rs = round(float(np.mean([x[1] for x in outs])), 2)
    return tag, arm, sr, rs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=str, default="/root/gpufree-data/nv_pipeline/nv5_08_rhgasp/tier1_stress_sensitivity.json")
    args = ap.parse_args()

    t0 = time.time()
    specs = base.make_eval_specs(64, 101 * 10000, "panda3d_clean_3d")
    arms = ["Ours_3D_RHGASP", "Ablation_EKF_ID", "Steelman_Fixed_ZVD", "Veto1_WristAdmittance"]

    jobs = []
    for nstd in (0.0, 0.25, 0.50, 1.00, 1.50):
        for arm in arms:
            jobs.append((f"noise_{nstd:.2f}N", arm, nstd, 1, specs))
    for dstep in (0, 1, 2, 3, 4):
        for arm in arms:
            jobs.append((f"delay_{dstep*10:02d}ms", arm, 0.25, dstep, specs))

    res = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for tag, arm, sr, rs in ex.map(_worker, jobs):
            res.setdefault(tag, {})[arm] = {"sr_pct": sr, "res_deg": rs}

    # Single-thread hard real-time latency measurement for Ours_3D_RHGASP (10 episodes = 1,950 steps)
    env = _get_panda()
    all_ms = []
    for sp in specs[:10]:
        _, _, ms = run_stress_episode(env, "Ours_3D_RHGASP", sp, 0.25, 1, measure_time=True)
        all_ms.extend(ms)
    rt_stats = {
        "n_steps_timed": len(all_ms),
        "mean_ms": round(float(np.mean(all_ms)), 4),
        "median_ms": round(float(np.median(all_ms)), 4),
        "p95_ms": round(float(np.percentile(all_ms, 95)), 4),
        "p99_ms": round(float(np.percentile(all_ms, 99)), 4),
        "max_ms": round(float(np.max(all_ms)), 4),
        "budget_100hz_ms": 10.0,
    }

    print("=== NOISE SWEEP (delay=10ms, N=64 holdout seed=101) ===")
    for nstd in (0.0, 0.25, 0.50, 1.00, 1.50):
        k = f"noise_{nstd:.2f}N"
        print(f"  {k:12s} | " + " | ".join(f"{a[:14]}={res[k][a]['sr_pct']:5.1f}%(rs={res[k][a]['res_deg']:4.1f})" for a in arms))
    print("=== DELAY SWEEP (noise=0.25N, N=64 holdout seed=101) ===")
    for dstep in (0, 1, 2, 3, 4):
        k = f"delay_{dstep*10:02d}ms"
        print(f"  {k:12s} | " + " | ".join(f"{a[:14]}={res[k][a]['sr_pct']:5.1f}%(rs={res[k][a]['res_deg']:4.1f})" for a in arms))
    print("=== HARD REAL-TIME CPU LATENCY (Ours_3D_RHGASP) ===", rt_stats)

    out = {"experiment": "NV5-08 Noise/Delay Phase-Boundary Stress Audit & Hard Real-Time CPU Latency", "sweeps": res, "realtime_cpu_latency": rt_stats, "elapsed_sec": round(time.time() - t0, 1)}
    th.atomic_write_json_no_bom(Path(args.out), out)
    print(f"[SAVED] {args.out} ({out['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
