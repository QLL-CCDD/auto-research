"""
Auto-Research v4.2 Neural Sequence Steelman Benchmark (NV5-12 UBB-Tow):
Tests two strong Teacher-Student neural sequence baselines distilled from Oracle_UBB_Tow (zero vision,
identical 10ms-delayed noisy 0.10N wrist F/T + proprioceptive encoder history, strict FP32 / allow_tf32=False):
  1. Neural_RMA_GRU_Direct : 2-layer GRU mapping proprioceptive history + D_goal directly to (a_cmd, p_release)
  2. Neural_RMA_GRU_SysID  : 2-layer GRU predicting hidden (m, mu_d, 1/kc, x_obj, v_obj) fed into the EXACT
                             same Unilateral Braking Barrier (UBB) release law as Ours_UBB_Tow!

Evaluated on strictly disjoint holdout seeds [101, 201, 301] (N=192/regime) on:
  - In-distribution 7-DoF Franka Panda (clean, stribeck, 2d_cross)
  - OOD unknown viscoelastic damping + 2x noise (ubbtow_ood_visco_noise)
  - Zero-shot cross-embodiment transfer to 7-DoF KUKA LBR iiwa 14 (ZERO retraining!)
"""
import argparse
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import stage0_panda3d_ubbtow as base
import run_tier1_holdout_3seeds as t1
import tier1_harness as th

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def collect_oracle_trajs(args_tuple):
    seed_start, n_eps = args_tuple
    env = base.PandaTetherTowEnv("panda")
    rng = np.random.default_rng(seed_start)
    trajs = []
    for i in range(n_eps):
        # Train on broad nominal Panda distribution (zeta=0.12, noise=0.10N, clean + stribeck + 2d)
        m = float(rng.uniform(1.5, 5.5))
        mu_d = float(rng.uniform(0.05, 0.22))
        mu_s = mu_d * (1.85 if (i % 3 == 1) else 1.25)
        kc = float(rng.uniform(180.0, 2200.0))
        L0 = float(rng.uniform(0.16, 0.34))
        sm = float(rng.uniform(0.04, 0.10))
        D_goal = float(rng.uniform(0.82, 1.15))
        ang = float(rng.uniform(math.pi / 2.0 - 0.35, math.pi / 2.0 + 0.35)) if (i % 3 == 2) else (math.pi / 2.0)
        sp = {
            "env_seed": int(seed_start + i * 17), "m": m, "mu_d": mu_d, "mu_s": mu_s,
            "kc": kc, "zeta": 0.12, "ft_noise": 0.10, "ft_delay_steps": 1,
            "L0": L0, "slack_margin": sm, "D_goal": D_goal, "pull_angle": ang,
        }
        dt = env.dt
        f0 = env.configure_episode(sp)
        erng = np.random.default_rng(sp["env_seed"] + 4444)
        ft_buf = [(f0 + erng.normal(0.0, 0.10, size=3), np.zeros(3), 0.0, 0.0) for _ in range(2)]
        dir_xy = env.ep_dir.copy(); p0 = env.p_start.copy()
        s_ee = v_ee = s_real = v_real = 0.0
        taut = False; rel = False; rel_k = -1; Fp_f = Fz_f = Fp_prev = 0.0
        obs_seq, act_seq, sys_seq = [], [], []
        for k in range(260):
            f_m, a_d, s_d, v_d = ft_buf.pop(0)
            ft = f_m - base.M_FLANGE * (a_d + np.array([0.0, 0.0, base.G_ACC]))
            Fp = max(0.0, float(np.dot(ft[:2], dir_xy)))
            Fz = max(0.0, float(ft[2]))
            Fp_f = 0.4 * Fp_f + 0.6 * Fp; Fz_f = 0.4 * Fz_f + 0.6 * Fz
            dFp = (Fp - Fp_prev) / dt; Fp_prev = Fp
            xt, vt, _, _ = env.get_block_state_along_dir()
            if (not taut) and Fp_f > 1.1:
                taut = True
            # 6-dim strictly proprioceptive observation (identical sensor access to Ours!)
            obs_seq.append([s_d / 0.6, v_d / 2.0, Fp / 30.0, Fz / 15.0, D_goal / 1.2, float(taut)])
            sys_seq.append([m / 5.5, mu_d / 0.25, (1000.0 / kc) / 6.0, xt / 0.6, vt / 2.0])
            if rel:
                if rel_k < 0:
                    rel_k = k
                a_s = -8.0 * v_ee
                act_seq.append([a_s / 6.0, 1.0])
                v_ee *= 0.78
                if (k - rel_k) >= 3:
                    break
            else:
                if not taut:
                    a_s = float(np.clip(16.0 * (0.11 - v_ee), -6.0, 4.0))
                else:
                    a_now = (Fp_f - mu_d * max(m * base.G_ACC - Fz_f, 0.0)) / m
                    vo = max(0.0, vt + a_now * 0.020)
                    xo = xt + vt * 0.020 + 0.5 * a_now * (0.020 ** 2)
                    xp = xo + vo * vo / (2.0 * mu_d * base.G_ACC)
                    if xp >= D_goal - 0.002 or s_real >= env.x_reach - 0.010:
                        rel = True; a_s = -12.0
                    else:
                        margin = max(0.0, D_goal - xp)
                        vb = math.sqrt(max(0.0, 2.0 * mu_d * base.G_ACC * max(0.0, D_goal - xt)))
                        vc = min(vb + (0.03 if margin < 0.06 else 0.14), 2.4)
                        a_safe_m = max(1.8, (31.0 - mu_d * m * base.G_ACC) / m)
                        a_cap = min(5.4, a_safe_m) if vt > 0.08 else min(2.6, a_safe_m)
                        a_s = float(np.clip((11.0 if margin > 0.08 else 6.8) * (vc - v_ee), -6.0, a_cap))
                        if Fp_f > 31.0:
                            a_s = min(a_s, -0.65 * (Fp_f - 31.0) - 0.012 * max(0.0, dFp))
                act_seq.append([np.clip(a_s / 6.0, -2.0, 1.0), 1.0 if rel else 0.0])
                v_ee = float(max(0.0, v_ee + a_s * dt))
            s_ee = float(np.clip(s_ee + v_ee * dt, 0.0, env.x_reach))
            if rel and rel_k < 0:
                rel_k = k
            att = (not rel) or ((k - rel_k) < 2)
            pn, vn, fc, _ = env.step_osc(
                p0 + np.array([dir_xy[0] * s_ee, dir_xy[1] * s_ee, 0.0]),
                np.array([dir_xy[0] * v_ee, dir_xy[1] * v_ee, 0.0]),
                np.array([dir_xy[0] * a_s, dir_xy[1] * a_s, 0.0]),
                tether_attached=att,
            )
            s_real = float(np.dot(pn[:2] - p0[:2], dir_xy))
            v_real = float(np.dot(vn[:2], dir_xy))
            ft_buf.append((fc + erng.normal(0.0, 0.10, size=3), np.array([dir_xy[0] * a_s, dir_xy[1] * a_s, 0.0]), s_real, v_real))
        trajs.append((np.asarray(obs_seq, np.float32), np.asarray(act_seq, np.float32), np.asarray(sys_seq, np.float32)))
    return trajs


class RmaGruModel(nn.Module):
    def __init__(self, in_dim=6, hidden=96, out_dim=2):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, num_layers=2, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))

    def forward(self, x, h=None):
        y, h_new = self.gru(x, h)
        return self.head(y), h_new


def train_gru(trajs, mode: str, device: str, epochs: int = 30):
    torch.manual_seed(42)
    out_dim = 2 if mode == "direct" else 5
    model = RmaGruModel(6, 96, out_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    max_T = max(len(t[0]) for t in trajs)
    N = len(trajs)
    X = np.zeros((N, max_T, 6), np.float32)
    Y = np.zeros((N, max_T, out_dim), np.float32)
    M = np.zeros((N, max_T), np.float32)
    for i, (ob, ac, sy) in enumerate(trajs):
        L = len(ob)
        X[i, :L] = ob
        Y[i, :L] = ac if mode == "direct" else sy
        M[i, :L] = 1.0
    Xt = torch.from_numpy(X).to(device)
    Yt = torch.from_numpy(Y).to(device)
    Mt = torch.from_numpy(M).to(device)
    bce = nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor([8.0], device=device))
    bs = 64
    for ep in range(epochs):
        perm = torch.randperm(N, device=device)
        for s in range(0, N, bs):
            idx = perm[s : s + bs]
            pred, _ = model(Xt[idx])
            m_b = Mt[idx]
            if mode == "direct":
                l_a = ((pred[..., 0] - Yt[idx, :, 0]) ** 2 * m_b).sum() / m_b.sum()
                l_r = (bce(pred[..., 1], Yt[idx, :, 1]) * m_b).sum() / m_b.sum()
                loss = l_a + 1.5 * l_r
            else:
                loss = (((pred - Yt[idx]) ** 2).mean(dim=-1) * m_b).sum() / m_b.sum()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
        sched.step()
    model.eval()
    return model.cpu()


def eval_neural_episode(env, model, mode: str, sp: dict):
    dt = env.dt
    D_goal = float(sp["D_goal"])
    ft_noise = float(sp.get("ft_noise", 0.10))
    ft_delay = int(sp.get("ft_delay_steps", 1))
    f0 = env.configure_episode(sp)
    erng = np.random.default_rng(sp["env_seed"] + 4444)
    ft_buf = [(f0 + erng.normal(0.0, ft_noise, size=3), np.zeros(3), 0.0, 0.0) for _ in range(ft_delay + 1)]
    dir_xy = env.ep_dir.copy(); p0 = env.p_start.copy()
    s_ee = v_ee = s_real = v_real = 0.0
    taut = False; rel = False; rel_k = -1; max_F = 0.0
    Fp_f = Fz_f = Fp_prev = 0.0; mu_hat = 0.12; m_hat = 3.0
    h = None
    with torch.no_grad():
        for k in range(420 + 380):
            f_m, a_d, s_d, v_d = ft_buf.pop(0)
            ft = f_m - base.M_FLANGE * (a_d + np.array([0.0, 0.0, base.G_ACC]))
            Fp = max(0.0, float(np.dot(ft[:2], dir_xy)))
            Fz = max(0.0, float(ft[2]))
            Fp_f = 0.4 * Fp_f + 0.6 * Fp; Fz_f = 0.4 * Fz_f + 0.6 * Fz
            dFp = (Fp - Fp_prev) / dt; Fp_prev = Fp
            if (not taut) and Fp_f > 1.1:
                taut = True
            if rel or k >= 420:
                if rel and rel_k < 0:
                    rel_k = k
                v_ee *= 0.78; a_s = -8.0 * v_ee
            else:
                x_in = torch.tensor([[[s_d / 0.6, v_d / 2.0, Fp / 30.0, Fz / 15.0, D_goal / 1.2, float(taut)]]], dtype=torch.float32)
                out, h = model(x_in, h)
                o = out[0, 0].numpy()
                if mode == "direct":
                    a_s = float(np.clip(o[0] * 6.0, -6.0, 5.4))
                    if taut and (1.0 / (1.0 + math.exp(-float(o[1])))) > 0.50 or s_real >= env.x_reach - 0.010:
                        rel = True; a_s = -12.0
                    if Fp_f > 31.0:
                        a_s = min(a_s, -0.65 * (Fp_f - 31.0) - 0.012 * max(0.0, dFp))
                else:
                    # Neural SysID fed into EXACT SAME UBB release law as Ours!
                    m_hat = float(np.clip(o[0] * 5.5, 1.2, 7.0))
                    mu_hat = float(np.clip(o[1] * 0.25, 0.035, 0.30))
                    x_hat = float(np.clip(o[3] * 0.6, 0.0, 0.7))
                    v_hat = float(np.clip(o[4] * 2.0, 0.0, 3.0))
                    if not taut:
                        a_s = float(np.clip(16.0 * (0.11 - v_ee), -6.0, 4.0))
                    else:
                        a_now = (Fp_f - mu_hat * max(m_hat * base.G_ACC - Fz_f, 0.0)) / m_hat
                        vo = max(0.0, v_hat + a_now * 0.020)
                        xo = x_hat + v_hat * 0.020 + 0.5 * a_now * (0.020 ** 2)
                        xp = xo + vo * vo / (2.0 * mu_hat * base.G_ACC)
                        if xp >= D_goal - 0.002 or s_real >= env.x_reach - 0.010:
                            rel = True; a_s = -12.0
                        else:
                            margin = max(0.0, D_goal - xp)
                            vb = math.sqrt(max(0.0, 2.0 * mu_hat * base.G_ACC * max(0.0, D_goal - x_hat)))
                            vc = min(vb + (0.03 if margin < 0.06 else 0.14), 2.4)
                            a_s = float(np.clip((11.0 if margin > 0.08 else 6.8) * (vc - v_ee), -6.0, 5.4))
                            if Fp_f > 31.0:
                                a_s = min(a_s, -0.65 * (Fp_f - 31.0) - 0.012 * max(0.0, dFp))
                v_ee = float(max(0.0, v_ee + a_s * dt))
            s_ee = float(np.clip(s_ee + v_ee * dt, 0.0, env.x_reach))
            if rel and rel_k < 0:
                rel_k = k
            att = (not rel) or ((k - rel_k) < 2)
            pn, vn, fc, fs = env.step_osc(
                p0 + np.array([dir_xy[0] * s_ee, dir_xy[1] * s_ee, 0.0]),
                np.array([dir_xy[0] * v_ee, dir_xy[1] * v_ee, 0.0]),
                np.array([dir_xy[0] * a_s, dir_xy[1] * a_s, 0.0]),
                tether_attached=att,
            )
            s_real = float(np.dot(pn[:2] - p0[:2], dir_xy))
            v_real = float(np.dot(vn[:2], dir_xy))
            max_F = max(max_F, fs)
            ft_buf.append((fc + erng.normal(0.0, ft_noise, size=3), np.array([dir_xy[0] * a_s, dir_xy[1] * a_s, 0.0]), s_real, v_real))
            if rel and not att:
                _, vn_b, _, _ = env.get_block_state_along_dir()
                if abs(vn_b) < 1e-3 and fs < 0.05:
                    break
    xf, vf, _, _ = env.get_block_state_along_dir()
    ok_pos = (abs(xf - D_goal) <= env.pos_tol) and (abs(vf) <= 0.02)
    ok_snap = (max_F <= env.F_max)
    return {"success": int(ok_pos and ok_snap), "err_cm": 100.0 * abs(xf - D_goal), "mu_mape_pct": 100.0 * abs(mu_hat - env.ep_mu_d) / env.ep_mu_d}


_EVAL_MODEL = {}
def _eval_worker(job):
    rb, mode, state_dict, sp = job
    if rb not in base._ENV_CACHE:
        base._ENV_CACHE[rb] = base.PandaTetherTowEnv(rb)
    if mode not in _EVAL_MODEL:
        m = RmaGruModel(6, 96, 2 if mode == "direct" else 5)
        m.load_state_dict(state_dict); m.eval()
        _EVAL_MODEL[mode] = m
    return eval_neural_episode(base._ENV_CACHE[rb], _EVAL_MODEL[mode], mode, sp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-demos", type=int, default=2400)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--workers", type=int, default=min(16, max(1, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--out", type=str, default="results/tier1_neural_rma_gru_n192.json")
    args = ap.parse_args()

    t0 = time.time()
    print(f"[NEURAL RMA-GRU] Collecting {args.n_demos} Oracle demos across {args.workers} CPU workers...", flush=True)
    chunk = args.n_demos // args.workers
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        parts = list(ex.map(collect_oracle_trajs, [(50000 + w * 2000, chunk) for w in range(args.workers)]))
    trajs = [t for p in parts for t in p]
    print(f"  Collected {len(trajs)} demos in {time.time()-t0:.1f}s. Training on {args.device} (FP32)...", flush=True)

    models = {}
    for mode in ("direct", "sysid"):
        tm = time.time()
        models[mode] = train_gru(trajs, mode, args.device, epochs=args.epochs)
        print(f"  Trained Neural_RMA_GRU_{mode} ({args.epochs} epochs) in {time.time()-tm:.1f}s", flush=True)

    holdout_seeds = [101, 201, 301]
    regimes = ["ubbtow_clean_beyond_reach", "ubbtow_stribeck_slingshot", "ubbtow_2d_cross_axis", "ubbtow_ood_visco_noise"]
    res = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for rb in ("panda", "iiwa"):
            res[rb] = {}
            for mode in ("direct", "sysid"):
                sd_cpu = {k: v.cpu() for k, v in models[mode].state_dict().items()}
                res[rb][f"Neural_RMA_GRU_{mode}"] = {}
                ps = []
                for idx, rg in enumerate(regimes):
                    sps = []
                    for sd in holdout_seeds:
                        sps.extend(t1.make_tier1_specs(64, sd * 100 + 8000 + idx * 1000, rg))
                    rws = list(ex.map(_eval_worker, [(rb, mode, sd_cpu, sp) for sp in sps]))
                    sr = round(100.0 * float(np.mean([r["success"] for r in rws])), 2)
                    err = round(float(np.mean([r["err_cm"] for r in rws])), 2)
                    mu_e = round(float(np.mean([r["mu_mape_pct"] for r in rws])), 2)
                    res[rb][f"Neural_RMA_GRU_{mode}"][rg] = {"n": len(rws), "sr_pct": sr, "err_cm": err, "mu_mape": mu_e}
                    ps.append(f"{rg[7:15]}={sr:5.1f}%(e={err:4.1f})")
                print(f"  {rb.upper():5s} Neural_RMA_GRU_{mode:6s} | {' | '.join(ps)}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    th.atomic_write_json_no_bom(out_path, {"experiment": "NV5-12 Neural RMA-GRU Steelman (N=192 holdout, Panda+IIWA)", "n_demos": len(trajs), "epochs": args.epochs, "device": args.device, "robots": res, "elapsed_sec": round(time.time() - t0, 1)})
    print(f"[SAVED] {out_path} ({round(time.time()-t0,1)}s)")


if __name__ == "__main__":
    main()
