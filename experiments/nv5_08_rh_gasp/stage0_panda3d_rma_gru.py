"""
Auto-Research v4.2 Stage-0b Strongest Neural Proprioceptive Steelmen: Teacher-Student RMA-GRU + DAgger (NV5-08)
Trains recurrent GRU-128 & memoryless MLP-128x2 policies via exact Teacher-Student distillation + 2-round DAgger
directly from the 100%-SR `Oracle_3D_RHGASP` teacher on official robosuite 1.4.1 7-DoF Franka Panda MuJoCo.

Why Teacher-Student RMA-GRU + DAgger?
  - Eliminates RL exploration/reward-shaping/credit-assignment failure excuses completely: the neural student
    receives exact supervised optimal actions a*_xy(t) from Oracle_3D_RHGASP on 3,200 diverse 3D Panda episodes
    (covering Clean, Mid-Flight Gust, and Multi-Mode Slosh) while observing ONLY the exact same noisy (0.25N),
    10ms-delayed proprioceptive 3D wrist F/T & EE stream as `Ours_3D_RHGASP`.
  - Evaluated on the EXACT same 4 regimes x N=64 episodes (probe_seed=777) as `stage0_panda3d_rhgasp.py`
    (zero-shot transfer to Relaxed T=2.40s also tests deadline generalization!).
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

import stage0_panda3d_rhgasp as base_env
import tier1_harness as th

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_default_dtype(torch.float32)

ROBOSUITE_ROOT = Path(importlib.util.find_spec("robosuite").origin).parent
base_env.PANDA_XML_PATH = str(ROBOSUITE_ROOT / "models" / "assets" / "robots" / "panda" / "robot.xml")
G_ACC = base_env.G_ACC
M_FLANGE = base_env.M_FLANGE


class StudentGRU(nn.Module):
    def __init__(self, obs_dim: int = 16, hid: int = 128):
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


class StudentMLP(nn.Module):
    def __init__(self, obs_dim: int = 16, hid: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hid), nn.LayerNorm(hid), nn.Tanh(),
            nn.Linear(hid, hid), nn.LayerNorm(hid), nn.Tanh(),
            nn.Linear(hid, 2),
        )

    def forward(self, x):
        return self.net(x)


def build_obs(t, T_max, p_ref, v_ref, p_nom, v_nom, f_m, a_del, th_pr):
    return np.array([
        t / T_max,
        p_nom[0] - p_ref[0], p_nom[1] - p_ref[1],
        v_nom[0] - v_ref[0], v_nom[1] - v_ref[1],
        p_ref[0], p_ref[1],
        v_ref[0], v_ref[1],
        f_m[0] / 10.0, f_m[1] / 10.0, (f_m[2] - 10.0) / 10.0,
        th_pr[0] * 4.0, th_pr[1] * 4.0,
        a_del[0] / 10.0, a_del[1] / 10.0,
    ], dtype=np.float32)


_W_ENV = None


def _init_w():
    global _W_ENV
    torch.set_num_threads(1)
    base_env.PANDA_XML_PATH = str(ROBOSUITE_ROOT / "models" / "assets" / "robots" / "panda" / "robot.xml")
    _W_ENV = base_env.Panda3DSuspendedEnv()


def _collect_teacher_or_dagger_batch(args_tuple):
    specs, model_kind, sd_cpu, beta_teacher = args_tuple
    env = _W_ENV
    dt = env.dt; D_vec = env.delta_goal.copy(); p0 = env.p_start.copy()
    pol = None
    if sd_cpu is not None:
        pol = StudentGRU(16, 128) if model_kind == "gru" else StudentMLP(16, 128)
        pol.load_state_dict(sd_cpu)
        pol.eval()

    obs_all, act_all = [], []
    for sp in specs:
        T_max = float(sp.get("T_max", env.T_max))
        eval_k = int(round(T_max / dt))
        f_clean0 = env.configure_episode(sp)
        erng = np.random.default_rng(sp["env_seed"] + 5555)
        ft_buf = [(f_clean0 + erng.normal(0.0, 0.25, size=3), np.zeros(3))]
        p_ref = np.zeros(3); v_ref = np.zeros(3)
        gust_k = int(round(0.95 / dt))
        gust_f = np.asarray(sp.get("gust_force_xy", [0.0, 0.0]), dtype=np.float64)
        wn_true = math.sqrt(G_ACC / sp["L1"]); zeta_true = float(sp["zeta1"])
        a_plan_x = None; a_plan_y = None; plan_k = 0
        h = torch.zeros((2, 1, 128), dtype=torch.float32) if (pol is not None and model_kind == "gru") else None

        ep_obs = np.zeros((eval_k, 16), dtype=np.float32)
        ep_act = np.zeros((eval_k, 2), dtype=np.float32)

        for k in range(eval_k):
            t = k * dt
            f_m, a_del = ft_buf.pop(0)
            fpxy = -(f_m[:2] - M_FLANGE * a_del[:2])
            fpz = max(float(f_m[2] - M_FLANGE * (G_ACC + a_del[2])), 1.0)
            th_pr = np.arctan2(fpxy, fpz)
            p_nom, v_nom, a_nom = base_env.min_jerk_pva(min(t, T_max), T_max, D_vec)
            obs = build_obs(t, T_max, p_ref, v_ref, p_nom, v_nom, f_m, a_del, th_pr)

            # Query exact Oracle_3D_RHGASP teacher label at current state!
            tx_t, ty_t, dtx_t, dty_t, _ = env.get_true_swing_3d()
            rem = eval_k - k
            if (a_plan_x is None) or (k - plan_k >= 10 and rem >= 25) or (beta_teacher < 1.0 and rem >= 25 and k % 5 == 0):
                a_plan_x = base_env.solve_exact_discrete_gram(rem, p_ref[0], v_ref[0], tx_t, dtx_t, wn_true, zeta_true, D_vec[0], dt)
                a_plan_y = base_env.solve_exact_discrete_gram(rem, p_ref[1], v_ref[1], ty_t, dty_t, wn_true, zeta_true, D_vec[1], dt)
                plan_k = k
            a_teach = np.clip(np.array([a_plan_x[k - plan_k], a_plan_y[k - plan_k]], dtype=np.float64), -10.0, 10.0)
            ep_obs[k] = obs
            ep_act[k] = a_teach.astype(np.float32) / 10.0

            if pol is not None:
                with torch.no_grad():
                    ot = torch.from_numpy(obs).view(1, 1, -1)
                    if model_kind == "gru":
                        a_st, h = pol.step(ot, h)
                        a_st_np = np.clip(a_st[0].numpy() * 10.0, -10.0, 10.0)
                    else:
                        a_st_np = np.clip(pol(ot)[0, 0].numpy() * 10.0, -10.0, 10.0)
                a_exec = beta_teacher * a_teach + (1.0 - beta_teacher) * a_st_np
            else:
                a_exec = a_teach

            a_cmd = np.clip(np.array([a_exec[0], a_exec[1], a_nom[2]], dtype=np.float64), -10.0, 10.0)
            p_ref = p_ref + v_ref * dt + 0.5 * a_cmd * dt * dt
            v_ref = v_ref + a_cmd * dt
            ext_g = gust_f if (gust_k <= k < gust_k + 6) else None
            _, _, f_clean = env.step_osc_cartesian_accel(p0 + p_ref, v_ref, a_cmd, ext_gust_xy=ext_g)
            ft_buf.append((f_clean + erng.normal(0.0, 0.25, size=3), a_cmd.copy()))

        obs_all.append(ep_obs)
        act_all.append(ep_act)
    return obs_all, act_all


def _eval_student_batch(args_tuple):
    specs, model_kind, sd_cpu = args_tuple
    env = _W_ENV
    dt = env.dt; D_vec = env.delta_goal.copy(); p0 = env.p_start.copy()
    pol = StudentGRU(16, 128) if model_kind == "gru" else StudentMLP(16, 128)
    pol.load_state_dict(sd_cpu)
    pol.eval()

    rows = []
    for sp in specs:
        T_max = float(sp.get("T_max", env.T_max))
        eval_k = int(round(T_max / dt)); n_k = int(round((T_max + 0.80) / dt))
        f_clean0 = env.configure_episode(sp)
        erng = np.random.default_rng(sp["env_seed"] + 5555)
        ft_buf = [(f_clean0 + erng.normal(0.0, 0.25, size=3), np.zeros(3))]
        p_ref = np.zeros(3); v_ref = np.zeros(3)
        gust_k = int(round(0.95 / dt))
        gust_f = np.asarray(sp.get("gust_force_xy", [0.0, 0.0]), dtype=np.float64)
        h = torch.zeros((2, 1, 128), dtype=torch.float32) if model_kind == "gru" else None

        max_th = 0.0; post_th = 0.0; p_at_T = p0.copy(); v_at_T = np.zeros(3)
        for k in range(n_k):
            t = k * dt
            f_m, a_del = ft_buf.pop(0)
            fpxy = -(f_m[:2] - M_FLANGE * a_del[:2])
            fpz = max(float(f_m[2] - M_FLANGE * (G_ACC + a_del[2])), 1.0)
            th_pr = np.arctan2(fpxy, fpz)
            p_nom, v_nom, a_nom = base_env.min_jerk_pva(min(t, T_max), T_max, D_vec)
            if k < eval_k:
                obs = build_obs(t, T_max, p_ref, v_ref, p_nom, v_nom, f_m, a_del, th_pr)
                with torch.no_grad():
                    ot = torch.from_numpy(obs).view(1, 1, -1)
                    if model_kind == "gru":
                        a_st, h = pol.step(ot, h)
                        a_xy = np.clip(a_st[0].numpy() * 10.0, -10.0, 10.0)
                    else:
                        a_xy = np.clip(pol(ot)[0, 0].numpy() * 10.0, -10.0, 10.0)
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
        rows.append({
            "success": int(ok_pos and ok_pk and ok_rs), "ok_pos": int(ok_pos),
            "ok_pk": int(ok_pk), "ok_rs": int(ok_rs),
            "peak_deg": math.degrees(max_th), "res_deg": math.degrees(post_th), "pos_err_cm": 100.0 * pe,
        })
    return rows


def make_train_specs(n_eps: int, seed: int):
    rng = np.random.default_rng(seed)
    specs = []
    for i in range(n_eps):
        L1 = float(rng.uniform(0.14, 0.70)); m1 = float(rng.uniform(0.45, 1.80)); zeta1 = float(rng.uniform(0.01, 0.06))
        sp = {"env_seed": int(seed * 100 + i), "L1": L1, "m1": m1, "zeta1": zeta1,
              "m2": 1e-4, "L2": 0.08, "gust_force_xy": [0.0, 0.0], "T_max": 1.95}
        u = float(rng.random())
        if u < 0.33:
            ang = float(rng.uniform(0.0, 2.0 * math.pi)); fmag = float(rng.uniform(2.5, 4.2)) * m1
            sp["gust_force_xy"] = [fmag * math.cos(ang), fmag * math.sin(ang)]
        elif u < 0.66:
            sp["m2"] = 0.28 * m1; sp["L2"] = 0.22 * L1
            ang = float(rng.uniform(0.0, 2.0 * math.pi)); fmag = float(rng.uniform(1.8, 3.0)) * m1
            sp["gust_force_xy"] = [fmag * math.cos(ang), fmag * math.sin(ang)]
        specs.append(sp)
    return specs


def fit_student(model, X_np, Y_np, epochs: int, device: torch.device, lr: float = 1e-3):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    X_t = torch.from_numpy(X_np).to(device)
    Y_t = torch.from_numpy(Y_np).to(device)
    N = X_t.shape[0]; bs = 64
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(N, device=device)
        tot_loss = 0.0; nb = 0
        for s0 in range(0, N, bs):
            idx = perm[s0:s0 + bs]
            pred = model(X_t[idx])
            loss = ((pred - Y_t[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot_loss += float(loss.item()); nb += 1
        sched.step()
    return tot_loss / max(nb, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-init", type=int, default=1600)
    ap.add_argument("--n-dagger", type=int, default=800)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--n-eval", type=int, default=64)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--out", type=str, default="/root/autodl-tmp/nv5_08_rhgasp/stage0_panda3d_rma_n64.json")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INIT] RMA-GRU+DAgger Teacher-Student Steelmen | device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}) | workers={args.workers}", flush=True)

    regimes = ["panda3d_clean_3d", "panda3d_mid_gust", "panda3d_multimode_slosh", "panda3d_relaxed_T24"]
    eval_sets = {rg: base_env.make_eval_specs(args.n_eval, args.seed + 6000 + idx * 1000, rg) for idx, rg in enumerate(regimes)}

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers, initializer=_init_w) as pool:
        # Step 1: Collect exact Oracle_3D_RHGASP teacher demonstrations (Clean + Mid-Gust + Multimode)
        t_c = time.time()
        init_specs = make_train_specs(args.n_init, seed=args.seed + 50000)
        chunks = [init_specs[i::args.workers] for i in range(args.workers)]
        res_b = pool.map(_collect_teacher_or_dagger_batch, [(ch, "gru", None, 1.0) for ch in chunks if ch])
        X_base = np.stack([o for sub in res_b for o in sub[0]], axis=0)
        Y_base = np.stack([a for sub in res_b for a in sub[1]], axis=0)
        print(f"  [DATA] Collected {len(X_base)} Oracle teacher 3D Panda trajectories in {time.time()-t_c:.1f}s (X={X_base.shape})", flush=True)

        results = {}
        for arm_name, kind in [("Steelman_RMA_GRU_DAgger", "gru"), ("Steelman_RMA_MLP_DAgger", "mlp")]:
            ta = time.time()
            torch.manual_seed(args.seed + (11 if kind == "gru" else 22))
            model = StudentGRU(16, 128).to(device) if kind == "gru" else StudentMLP(16, 128).to(device)
            X_cur, Y_cur = X_base.copy(), Y_base.copy()
            l0 = fit_student(model, X_cur, Y_cur, epochs=70, device=device, lr=1.5e-3)
            print(f"  [{arm_name}] BC-init 70ep mse={l0:.6f} ({time.time()-ta:.1f}s)", flush=True)

            # 2 rounds of DAgger (beta=0.0 -> pure on-policy student rollout labeled by Oracle teacher!)
            for dr in (1, 2):
                sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                d_specs = make_train_specs(args.n_dagger, seed=args.seed + 60000 + dr * 5000 + (0 if kind == "gru" else 1000))
                d_chunks = [d_specs[i::args.workers] for i in range(args.workers)]
                d_b = pool.map(_collect_teacher_or_dagger_batch, [(ch, kind, sd_cpu, 0.0) for ch in d_chunks if ch])
                X_new = np.stack([o for sub in d_b for o in sub[0]], axis=0)
                Y_new = np.stack([a for sub in d_b for a in sub[1]], axis=0)
                X_cur = np.concatenate([X_cur, X_new], axis=0)
                Y_cur = np.concatenate([Y_cur, Y_new], axis=0)
                ld = fit_student(model, X_cur, Y_cur, epochs=60, device=device, lr=1e-3)
                print(f"  [{arm_name}] DAgger-R{dr} total_eps={len(X_cur)} mse={ld:.6f} ({time.time()-ta:.1f}s)", flush=True)

            sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            out_arm = {"train_elapsed_sec": round(time.time() - ta, 1), "train_episodes": int(len(X_cur)), "final_mse": round(ld, 6)}
            parts = []
            for rg in regimes:
                ech = [eval_sets[rg][i::args.workers] for i in range(args.workers)]
                rows = [r for sub in pool.map(_eval_student_batch, [(ch, kind, sd_cpu) for ch in ech if ch]) for r in sub]
                sr = float(np.mean([r["success"] for r in rows]))
                d = {
                    "sr": sr, "sr_pct": round(100.0 * sr, 2),
                    "pos_pct": round(100.0 * float(np.mean([r["ok_pos"] for r in rows])), 2),
                    "pk_ok_pct": round(100.0 * float(np.mean([r["ok_pk"] for r in rows])), 2),
                    "rs_ok_pct": round(100.0 * float(np.mean([r["ok_rs"] for r in rows])), 2),
                    "peak_deg": round(float(np.mean([r["peak_deg"] for r in rows])), 2),
                    "res_deg": round(float(np.mean([r["res_deg"] for r in rows])), 2),
                    "pos_err_cm": round(float(np.mean([r["pos_err_cm"] for r in rows])), 2),
                }
                out_arm[rg] = d
                parts.append(f"{rg[8:17]}={d['sr_pct']:5.1f}%(rs={d['res_deg']:4.1f},pe={d['pos_err_cm']:.1f}cm)")
            print(f"[EVAL] {arm_name:25s} | {' | '.join(parts)}", flush=True)
            results[arm_name] = out_arm

    out = {
        "experiment": "NV5-08 Teacher-Student RMA-GRU + DAgger Neural Proprioceptive Steelmen on Official 7-DoF Franka Panda MuJoCo",
        "protocol": {
            "probe_seed": args.seed, "n_eval": args.n_eval, "n_init_teacher": args.n_init,
            "n_dagger_per_round": args.n_dagger, "dagger_rounds": 2, "total_labeled_eps": args.n_init + 2 * args.n_dagger,
            "dtype": "torch.float32", "allow_tf32": False, "device": str(device),
        },
        "arms": results,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }
    p = Path(args.out); p.parent.mkdir(parents=True, exist_ok=True)
    th.atomic_write_json_no_bom(p, out)
    print(f"[SAVED] {p} | total_elapsed={out['total_elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
