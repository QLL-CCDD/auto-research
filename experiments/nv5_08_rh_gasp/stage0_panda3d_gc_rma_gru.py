"""
Auto-Research v4.2 Tier-1 Strongest Neural Generalization Steelman:
Goal+Deadline-Conditioned Teacher-Student RMA-GRU + 2-Round DAgger (NV5-08 RH-GASP)

Addresses the toughest possible reviewer critique:
  - Instead of fixed goal/deadline, conditions the 2-layer GRU-128 explicitly on the 3D goal vector
    delta_goal (3D) and deadline T_max (1D) (obs_dim=20), and trains on 3,200 randomized 3D goals
    (dx in [-0.18,0.20], dy in [0.48,0.70], dz in [-0.06,0.08]), randomized deadlines T_max in [1.75,2.30]s,
    5x unknown L1 in [0.14,0.70]m, and 50% mid-flight gusts labeled by Oracle_3D_RHGASP + 2 rounds DAgger.
  - Evaluates on the EXACT same 3 holdout seeds [101,201,301] x 64 = 192 eps/regime as `run_tier1_holdout_3seeds.py`:
      (1) Panda `arbitrary_goal_deadline` (In-Distribution randomized 3D goal + deadline!)
      (2) Panda `panda3d_multimode_slosh` (Zero-shot unmodeled 2.1x secondary slosh!)
      (3) Panda `panda3d_relaxed_T24`     (Zero-shot OOD deadline T=2.40s > 2.30s!)
      (4) KUKA IIWA `arbitrary_goal_deadline` (Zero-shot cross-embodiment transfer to different 7-DoF robot!)
  - Strict torch.float32 + allow_tf32=False (G12).
"""
import argparse
import importlib.util
import math
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import stage0_cross_robot_rhgasp as cross
import stage0_panda3d_rhgasp as base_env
import run_tier1_holdout_3seeds as t1
import tier1_harness as th

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_default_dtype(torch.float32)

ROBOSUITE_ROOT = Path(importlib.util.find_spec("robosuite").origin).parent
base_env.PANDA_XML_PATH = str(ROBOSUITE_ROOT / "models" / "assets" / "robots" / "panda" / "robot.xml")
G_ACC = base_env.G_ACC
M_FLANGE = base_env.M_FLANGE


class GoalCondGRU(nn.Module):
    def __init__(self, obs_dim: int = 20, hid: int = 128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(obs_dim, hid), nn.LayerNorm(hid), nn.Tanh())
        self.gru = nn.GRU(hid, hid, num_layers=2, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, 2))

    def forward(self, x):
        z = self.enc(x)
        out, _ = self.gru(z)
        return self.head(out)

    def step(self, x_t, h):
        z = self.enc(x_t)
        out, h_n = self.gru(z, h)
        return self.head(out[:, 0, :]), h_n


def build_gc_obs(t, T_max, D_vec, p_ref, v_ref, p_nom, v_nom, f_m, a_del, th_pr):
    return np.array([
        t / T_max,
        (T_max - 2.0) / 0.5,
        D_vec[0], D_vec[1], D_vec[2],
        p_nom[0] - p_ref[0], p_nom[1] - p_ref[1],
        v_nom[0] - v_ref[0], v_nom[1] - v_ref[1],
        p_ref[0], p_ref[1],
        v_ref[0], v_ref[1],
        f_m[0] / 10.0, f_m[1] / 10.0, (f_m[2] - 10.0) / 10.0,
        th_pr[0] * 4.0, th_pr[1] * 4.0,
        a_del[0] / 10.0, a_del[1] / 10.0,
    ], dtype=np.float32)


_ENV_CACHE = {}


def _get_env(robot_name: str):
    if robot_name not in _ENV_CACHE:
        torch.set_num_threads(1)
        _ENV_CACHE[robot_name] = base_env.Panda3DSuspendedEnv() if robot_name == "panda" else cross.GenericRobosuiteSuspendedEnv(robot_name)
    return _ENV_CACHE[robot_name]


MAX_T_STEPS = 240  # pad sequences cleanly up to 2.40s for variable-T_max batching


def _collect_gc_batch(args_tuple):
    specs, sd_cpu, beta_teacher = args_tuple
    env = _get_env("panda")
    dt = env.dt; p0 = env.p_start.copy()
    pol = None
    if sd_cpu is not None:
        pol = GoalCondGRU(20, 128); pol.load_state_dict(sd_cpu); pol.eval()

    obs_l, act_l, mask_l = [], [], []
    for sp in specs:
        T_max = float(sp["T_max"])
        D_vec = np.asarray(sp["delta_goal"], dtype=np.float64)
        env.delta_goal = D_vec.copy(); env.p_goal = p0 + D_vec
        eval_k = int(round(T_max / dt))
        f0 = env.configure_episode(sp)
        erng = np.random.default_rng(sp["env_seed"] + 5555)
        ft_buf = [(f0 + erng.normal(0.0, 0.25, size=3), np.zeros(3))]
        p_ref = np.zeros(3); v_ref = np.zeros(3)
        gust_k = int(round(0.95 / dt))
        gust_f = np.asarray(sp.get("gust_force_xy", [0.0, 0.0]), dtype=np.float64)
        wn_true = math.sqrt(G_ACC / sp["L1"]); zeta_true = float(sp["zeta1"])
        a_plan_x = None; a_plan_y = None; plan_k = 0
        h = torch.zeros((2, 1, 128), dtype=torch.float32) if pol is not None else None

        ep_o = np.zeros((MAX_T_STEPS, 20), dtype=np.float32)
        ep_a = np.zeros((MAX_T_STEPS, 2), dtype=np.float32)
        ep_m = np.zeros((MAX_T_STEPS,), dtype=np.float32)

        for k in range(eval_k):
            t = k * dt
            f_m, a_del = ft_buf.pop(0)
            fpxy = -(f_m[:2] - M_FLANGE * a_del[:2])
            fpz = max(float(f_m[2] - M_FLANGE * (G_ACC + a_del[2])), 1.0)
            th_pr = np.arctan2(fpxy, fpz)
            p_nom, v_nom, a_nom = base_env.min_jerk_pva(min(t, T_max), T_max, D_vec)
            obs = build_gc_obs(t, T_max, D_vec, p_ref, v_ref, p_nom, v_nom, f_m, a_del, th_pr)

            tx_t, ty_t, dtx_t, dty_t, _ = env.get_true_swing_3d()
            rem = eval_k - k
            if (a_plan_x is None) or (k - plan_k >= 10 and rem >= 25) or (beta_teacher < 1.0 and rem >= 25 and k % 5 == 0):
                a_plan_x = base_env.solve_exact_discrete_gram(rem, p_ref[0], v_ref[0], tx_t, dtx_t, wn_true, zeta_true, D_vec[0], dt)
                a_plan_y = base_env.solve_exact_discrete_gram(rem, p_ref[1], v_ref[1], ty_t, dty_t, wn_true, zeta_true, D_vec[1], dt)
                plan_k = k
            a_teach = np.clip(np.array([a_plan_x[k - plan_k], a_plan_y[k - plan_k]], dtype=np.float64), -10.0, 10.0)
            ep_o[k] = obs; ep_a[k] = a_teach.astype(np.float32) / 10.0; ep_m[k] = 1.0

            if pol is not None:
                with torch.no_grad():
                    a_st, h = pol.step(torch.from_numpy(obs).view(1, 1, -1), h)
                    a_st_np = np.clip(a_st[0].numpy() * 10.0, -10.0, 10.0)
                a_exec = beta_teacher * a_teach + (1.0 - beta_teacher) * a_st_np
            else:
                a_exec = a_teach

            a_cmd = np.clip(np.array([a_exec[0], a_exec[1], a_nom[2]], dtype=np.float64), -10.0, 10.0)
            p_ref = p_ref + v_ref * dt + 0.5 * a_cmd * dt * dt
            v_ref = v_ref + a_cmd * dt
            ext_g = gust_f if (gust_k <= k < gust_k + 6) else None
            _, _, f_clean = env.step_osc_cartesian_accel(p0 + p_ref, v_ref, a_cmd, ext_gust_xy=ext_g)
            ft_buf.append((f_clean + erng.normal(0.0, 0.25, size=3), a_cmd.copy()))
        obs_l.append(ep_o); act_l.append(ep_a); mask_l.append(ep_m)
    return obs_l, act_l, mask_l


def _eval_gc_batch(args_tuple):
    robot_name, specs, sd_cpu = args_tuple
    env = _get_env(robot_name)
    dt = env.dt; p0 = env.p_start.copy()
    default_dg = np.array([0.16, 0.68, 0.05], dtype=np.float64)
    pol = GoalCondGRU(20, 128); pol.load_state_dict(sd_cpu); pol.eval()

    rows = []
    for sp in specs:
        T_max = float(sp.get("T_max", 1.95))
        D_vec = np.asarray(sp.get("delta_goal", default_dg), dtype=np.float64)
        env.delta_goal = D_vec.copy(); env.p_goal = p0 + D_vec
        eval_k = int(round(T_max / dt)); n_k = int(round((T_max + 0.80) / dt))
        f0 = env.configure_episode(sp)
        erng = np.random.default_rng(sp["env_seed"] + 5555)
        ft_buf = [(f0 + erng.normal(0.0, 0.25, size=3), np.zeros(3))]
        p_ref = np.zeros(3); v_ref = np.zeros(3)
        gust_k = int(round(0.95 / dt))
        gust_f = np.asarray(sp.get("gust_force_xy", [0.0, 0.0]), dtype=np.float64)
        h = torch.zeros((2, 1, 128), dtype=torch.float32)
        max_th = 0.0; post_th = 0.0; p_at_T = p0.copy(); v_at_T = np.zeros(3)

        for k in range(n_k):
            t = k * dt
            f_m, a_del = ft_buf.pop(0)
            fpxy = -(f_m[:2] - M_FLANGE * a_del[:2])
            fpz = max(float(f_m[2] - M_FLANGE * (G_ACC + a_del[2])), 1.0)
            th_pr = np.arctan2(fpxy, fpz)
            p_nom, v_nom, a_nom = base_env.min_jerk_pva(min(t, T_max), T_max, D_vec)
            if k < eval_k:
                obs = build_gc_obs(t, T_max, D_vec, p_ref, v_ref, p_nom, v_nom, f_m, a_del, th_pr)
                with torch.no_grad():
                    a_st, h = pol.step(torch.from_numpy(obs).view(1, 1, -1), h)
                    a_xy = np.clip(a_st[0].numpy() * 10.0, -10.0, 10.0)
                a_cmd = np.array([a_xy[0], a_xy[1], a_nom[2]], dtype=np.float64)
                p_ref = p_ref + v_ref * dt + 0.5 * a_cmd * dt * dt
                v_ref = v_ref + a_cmd * dt
            else:
                v_ref[:] = 0.0; a_cmd = np.zeros(3, dtype=np.float64)
            ext_g = gust_f if (gust_k <= k < gust_k + 6) else None
            p_cur, v_cur, f_clean = env.step_osc_cartesian_accel(p0 + p_ref, v_ref, a_cmd, ext_gust_xy=ext_g)
            ft_buf.append((f_clean + erng.normal(0.0, 0.25, size=3), a_cmd.copy()))
            _, _, _, _, t3d = env.get_true_swing_3d()
            max_th = max(max_th, t3d)
            if k == eval_k - 1:
                p_at_T = p_cur.copy(); v_at_T = v_cur.copy()
            if k >= eval_k - 1:
                post_th = max(post_th, t3d)
        pe = float(np.linalg.norm(p_at_T - env.p_goal)); ve = float(np.linalg.norm(v_at_T))
        ok_pos = (pe <= 0.045) and (ve <= 0.14)
        ok_pk = math.degrees(max_th) <= env.max_deg
        ok_rs = math.degrees(post_th) <= env.res_deg
        rows.append({"success": int(ok_pos and ok_pk and ok_rs), "ok_pos": int(ok_pos),
                     "peak_deg": math.degrees(max_th), "res_deg": math.degrees(post_th), "pos_err_cm": 100.0 * pe})
    return rows


def fit_masked(model, X_np, Y_np, M_np, epochs: int, device: torch.device, lr: float):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    X_t = torch.from_numpy(X_np).to(device)
    Y_t = torch.from_numpy(Y_np).to(device)
    M_t = torch.from_numpy(M_np).to(device).unsqueeze(-1)
    N = X_t.shape[0]; bs = 64
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(N, device=device)
        tot = 0.0; nb = 0
        for s0 in range(0, N, bs):
            idx = perm[s0:s0 + bs]
            pred = model(X_t[idx])
            m = M_t[idx]
            loss = (((pred - Y_t[idx]) ** 2) * m).sum() / (m.sum() * 2.0 + 1e-8)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += float(loss.item()); nb += 1
        sched.step()
    return tot / max(nb, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-init", type=int, default=1600)
    ap.add_argument("--n-dagger", type=int, default=800)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=str, default="/root/gpufree-data/nv_pipeline/nv5_08_rhgasp/tier1_gc_rma_gru_n192.json")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INIT] Goal+Deadline-Conditioned RMA-GRU+DAgger | device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})", flush=True)

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers) as pool:
        tc = time.time()
        init_specs = t1.make_regime_specs(args.n_init, 888000, "arbitrary_goal_deadline")
        chunks = [init_specs[i::args.workers] for i in range(args.workers)]
        res_b = pool.map(_collect_gc_batch, [(ch, None, 1.0) for ch in chunks if ch])
        X_cur = np.stack([o for sub in res_b for o in sub[0]], axis=0)
        Y_cur = np.stack([a for sub in res_b for a in sub[1]], axis=0)
        M_cur = np.stack([m for sub in res_b for m in sub[2]], axis=0)
        print(f"  [DATA] Collected {len(X_cur)} Goal+Deadline Oracle trajectories in {time.time()-tc:.1f}s", flush=True)

        torch.manual_seed(777)
        model = GoalCondGRU(20, 128).to(device)
        l0 = fit_masked(model, X_cur, Y_cur, M_cur, epochs=75, device=device, lr=1.5e-3)
        print(f"  [BC] 75ep mse={l0:.6f} ({time.time()-t0:.1f}s)", flush=True)

        for dr in (1, 2):
            sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            d_specs = t1.make_regime_specs(args.n_dagger, 900000 + dr * 10000, "arbitrary_goal_deadline")
            d_chunks = [d_specs[i::args.workers] for i in range(args.workers)]
            d_b = pool.map(_collect_gc_batch, [(ch, sd_cpu, 0.0) for ch in d_chunks if ch])
            X_cur = np.concatenate([X_cur, np.stack([o for sub in d_b for o in sub[0]], axis=0)], axis=0)
            Y_cur = np.concatenate([Y_cur, np.stack([a for sub in d_b for a in sub[1]], axis=0)], axis=0)
            M_cur = np.concatenate([M_cur, np.stack([m for sub in d_b for m in sub[2]], axis=0)], axis=0)
            ld = fit_masked(model, X_cur, Y_cur, M_cur, epochs=65, device=device, lr=1e-3)
            print(f"  [DAgger-R{dr}] total={len(X_cur)} mse={ld:.6f} ({time.time()-t0:.1f}s)", flush=True)

        sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        holdout_seeds = [101, 201, 301]
        regimes = ["panda3d_clean_3d", "panda3d_mid_gust", "panda3d_multimode_slosh", "panda3d_relaxed_T24", "arbitrary_goal_deadline"]
        eval_out = {}
        for rn in ("panda", "iiwa"):
            eval_out[rn] = {}
            parts = []
            for idx, rg in enumerate(regimes):
                seed_srs = []
                all_rows = []
                for sd in holdout_seeds:
                    sp_list = t1.make_regime_specs(64, sd * 10000 + idx * 1000, rg)
                    ech = [sp_list[i::args.workers] for i in range(args.workers)]
                    rows = [r for sub in pool.map(_eval_gc_batch, [(rn, ch, sd_cpu) for ch in ech if ch]) for r in sub]
                    seed_srs.append(100.0 * float(np.mean([r["success"] for r in rows])))
                    all_rows.extend(rows)
                d = {
                    "sr_mean_pct": round(float(np.mean(seed_srs)), 2),
                    "sr_std_pct": round(float(np.std(seed_srs, ddof=1)), 2),
                    "per_seed_sr_pct": [round(x, 2) for x in seed_srs],
                    "peak_deg": round(float(np.mean([r["peak_deg"] for r in all_rows])), 2),
                    "res_deg": round(float(np.mean([r["res_deg"] for r in all_rows])), 2),
                    "pos_err_cm": round(float(np.mean([r["pos_err_cm"] for r in all_rows])), 2),
                }
                eval_out[rn][rg] = d
                parts.append(f"{rg[:10]}={d['sr_mean_pct']:5.1f}±{d['sr_std_pct']:3.1f}%")
            print(f"[EVAL GC-RMA-GRU {rn.upper()}] {' | '.join(parts)}", flush=True)

    out = {
        "experiment": "NV5-08 Goal+Deadline-Conditioned RMA-GRU + 2-Round DAgger (3200 Panda Oracle demos, evaluated across 3 holdout seeds x 64 = 192 eps/regime on Panda + Zero-Shot KUKA iiwa)",
        "protocol": {"holdout_seeds": [101, 201, 301], "n_eval_per_seed": 64, "n_pooled": 192, "total_labeled_eps": len(X_cur), "dtype": "torch.float32", "allow_tf32": False},
        "arms": {"Steelman_GoalCond_RMA_GRU_DAgger": eval_out},
        "total_elapsed_sec": round(time.time() - t0, 1),
    }
    p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True)
    th.atomic_write_json_no_bom(p, out)
    print(f"[SAVED] {p} | elapsed={out['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
