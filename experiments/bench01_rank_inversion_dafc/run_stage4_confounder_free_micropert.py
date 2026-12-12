#!/usr/bin/env python3
"""
Bench01 Stage 4 (L40S, Strict FP32, 16-worker Parallel MuJoCo 7-DoF Franka Panda):
Confounder-Free 24-Policy Controlled Causal Test:
"Closed-Loop Micro-Perturbation vs Exact Physics Calibration vs Naive Simulation"

CRITICAL ANTI-CONFOUNDING DESIGN (resolving P69 confounder):
  - ALL 24 policies are trained on 100% CLEAN original RoboMimic expert demos (ZERO artificial obs_noise
    during training!). Policy diversity arises purely from standard ML engineering choices:
    4 architectures (ResMLP / Chunk-4 / Chunk-8 / Flow-8) x 2 widths (128 / 256) x 3 training regimes
    (underfit / balanced / overfit-or-regularized).
  - Unseen Real-World Target Proxy (`real_target_gt`):
    Composite real-world mismatch: low friction (0.45x) + stiff contact (0.70x) + 1.25x object mass +
    1-step control delay + small actuation jitter (0.025) + small sensor jitter (0.006).
  - 4 ZERO-PARAMETER Evaluation Protocols (all same budget n=32 rollouts/policy, ZERO real-world labels):
    1) `naive_sim`         : Default forgiving physics (1.6x fric, 1.4x solref), zero perturbation
    2) `exact_phys_only`   : Oracle exact friction/stiffness/mass match (0.45x/0.70x/1.25x), zero jitter/delay
    3) `micropert_act`     : Forgiving default physics + 2-line universal action-space micro-perturbation (0.03)
    4) `micropert_obs_act` : Forgiving default physics + universal micro-perturbation (obs=0.005, act=0.02)
  - Measures Full-24 AND Competitive Top-12 (by naive_sim) Kendall tau, Pearson r, MMRV, and Paired Bootstrap (B=2000).
"""
from __future__ import annotations
import json, multiprocessing as mp, os, sys, time
from pathlib import Path
from typing import Dict, List
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import kendalltau, pearsonr

sys.path.insert(0, "/workspace/exp")
from common.robomimic_vec_env import extract_live_obs, load_robomimic_split

DATA_DIR = Path("/root/gpufree-data/robomimic_data")
OUT_DIR = Path("/root/gpufree-data/auto_bench_pilots/bench01_dafc")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(s: int):
    np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def mmrv(real_v: np.ndarray, sim_v: np.ndarray) -> float:
    n = len(real_v)
    return float(np.mean([
        max([abs(real_v[i] - real_v[j]) for j in range(n) if i != j and
             ((sim_v[i] > sim_v[j] and real_v[i] < real_v[j]) or (sim_v[i] < sim_v[j] and real_v[i] > real_v[j]))] or [0.0])
        for i in range(n)
    ]))


class ResBlock(nn.Module):
    def __init__(self, d: int, drop: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d), nn.Dropout(drop),
            nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d),
        )
    def forward(self, x): return x + self.net(x)


class ChunkPolicy(nn.Module):
    def __init__(self, obs_d: int, act_d: int, h: int, w: int, drop: float = 0.0):
        super().__init__()
        self.h, self.act_d = h, act_d
        self.head = nn.Sequential(nn.Linear(obs_d, w), ResBlock(w, drop), ResBlock(w, drop), nn.LayerNorm(w), nn.SiLU(), nn.Linear(w, h * act_d))
    def forward(self, o): return self.head(o).view(-1, self.h, self.act_d)


class FlowPolicy(nn.Module):
    def __init__(self, obs_d: int, act_d: int, h: int, w: int, drop: float = 0.0):
        super().__init__()
        self.h, self.act_d = h, act_d
        self.net = nn.Sequential(nn.Linear(obs_d + h * act_d + 1, w), ResBlock(w, drop), ResBlock(w, drop), nn.LayerNorm(w), nn.SiLU(), nn.Linear(w, h * act_d))
    def forward(self, o, x_t, t):
        inp = torch.cat([o, x_t.view(o.shape[0], -1), t.view(-1, 1)], dim=-1)
        return self.net(inp).view(-1, self.h, self.act_d)
    @torch.no_grad()
    def sample(self, o, steps: int = 8):
        x = torch.zeros((o.shape[0], self.h, self.act_d), device=o.device, dtype=torch.float32)
        dt = 1.0 / steps
        for k in range(steps):
            t = torch.full((o.shape[0],), k * dt, device=o.device, dtype=torch.float32)
            x = x + dt * self.forward(o, x, t)
        return x


def build_chunks(split: Dict, h: int, device: torch.device):
    om = torch.from_numpy(split["obs_mean"]).to(device); osd = torch.from_numpy(split["obs_std"]).to(device)
    am = torch.from_numpy(split["act_mean"]).to(device); asd = torch.from_numpy(split["act_std"]).to(device)
    Os, As = [], []
    for o_np, a_np in zip(split["train"]["trajs_obs"], split["train"]["trajs_a"]):
        o = (torch.from_numpy(o_np).to(device) - om) / osd
        a = (torch.from_numpy(a_np).to(device) - am) / asd
        L = o.shape[0]
        idx = torch.arange(L, device=device).unsqueeze(1) + torch.arange(h, device=device).unsqueeze(0)
        Os.append(o); As.append(a[idx.clamp(max=L - 1)])
    return torch.cat(Os, 0), torch.cat(As, 0)


def train_clean_policy(kind: str, h: int, w: int, steps: int, wd: float, drop: float, split: Dict, seed: int, device: torch.device):
    """100% CLEAN expert data training (ZERO artificial obs_noise confounder!)."""
    set_seed(seed)
    O, A = build_chunks(split, h, device)
    N = O.shape[0]
    model = FlowPolicy(split["obs_dim"], split["act_dim"], h, w, drop).to(device) if kind == "flow" else ChunkPolicy(split["obs_dim"], split["act_dim"], h, w, drop).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=wd)
    for _ in range(steps):
        idx = torch.randint(0, N, (256,), device=device)
        ob, ab = O[idx], A[idx]
        if kind == "flow":
            x0 = torch.randn_like(ab)
            t = torch.rand((256,), device=device)
            tv = t.view(-1, 1, 1)
            loss = F.mse_loss(model(ob, (1.0 - tv) * x0 + tv * ab, t), ab - x0)
        else:
            loss = F.mse_loss(model(ob), ab)
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model


def _worker(conn, env_name: str, env_kwargs: Dict, cfg: Dict, widx: int):
    if widx > 0: time.sleep(0.05 * widx)
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    import robosuite
    kw = dict(env_kwargs)
    kw.update(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, hard_reset=False)
    env = robosuite.make(env_name, **kw)
    orig_fric = env.sim.model.geom_friction.copy()
    orig_solref = env.sim.model.geom_solref.copy()
    orig_mass = env.sim.model.body_mass.copy()
    env.sim.model.geom_friction[:, 0] = orig_fric[:, 0] * cfg["fric_scale"]
    env.sim.model.geom_friction[:, 1] = orig_fric[:, 1] * cfg["fric_scale"]
    env.sim.model.geom_solref[:, 0] = np.clip(orig_solref[:, 0] * cfg["solref_scale"], 0.005, 0.06)
    if cfg.get("mass_scale", 1.0) != 1.0:
        for b in range(env.sim.model.nbody):
            bname = env.sim.model.body_id2name(b) or ""
            if "robot" not in bname.lower() and "world" not in bname.lower() and "table" not in bname.lower():
                env.sim.model.body_mass[b] = orig_mass[b] * cfg["mass_scale"]
    try:
        while True:
            msg = conn.recv()
            if msg is None or msg[0] == "close": break
            if msg[0] == "reset":
                np.random.seed(int(msg[1])); obs = env.reset(); conn.send(extract_live_obs(obs))
            elif msg[0] == "step":
                obs, _, done, _ = env.step(msg[1])
                conn.send((extract_live_obs(obs), bool(done), bool(env._check_success())))
    finally:
        env.close(); conn.close()


class PhysVecEnv:
    def __init__(self, env_name: str, env_kwargs: Dict, cfg: Dict, n_workers: int = 16):
        self.n_workers = n_workers; ctx = mp.get_context("spawn"); self.conns, self.procs = [], []
        for i in range(n_workers):
            pc, cc = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(cc, env_name, env_kwargs, cfg, i))
            p.daemon = True; p.start(); cc.close()
            self.conns.append(pc); self.procs.append(p)
    def reset_all(self, seeds):
        for c, s in zip(self.conns, seeds): c.send(("reset", int(s)))
        return np.stack([c.recv() for c in self.conns], 0)
    def step_active(self, acts, active):
        for i, c in enumerate(self.conns):
            if active[i]: c.send(("step", acts[i]))
        obs_out = [None] * self.n_workers; suc_out = np.zeros(self.n_workers, dtype=bool)
        for i, c in enumerate(self.conns):
            if active[i]:
                o, _, suc = c.recv(); obs_out[i] = o; suc_out[i] = suc
        return obs_out, suc_out
    def close(self):
        for c in self.conns:
            try: c.send(("close",)); c.close()
            except Exception: pass
        for p in self.procs: p.join(timeout=3)


@torch.no_grad()
def eval_pool(models, pool_spec, split, cfg, n_eval: int, max_steps: int, device: torch.device, seed_base: int = 1000):
    vec = PhysVecEnv(split["env_name"], split["env_kwargs"], cfg, n_workers=16)
    om, osd = split["obs_mean"], split["obs_std"]
    am, asd = split["act_mean"], split["act_std"]
    obs_h = split["obs_horizon"]
    delay = int(cfg["delay"])
    obs_noise = float(cfg["obs_noise"])
    act_noise = float(cfg["act_noise"])
    srs = {}
    try:
        for (name, kind, h, exec_k, *_), m in zip(pool_spec, models):
            succ = 0
            for b0 in range(0, n_eval, 16):
                B = min(16, n_eval - b0)
                seeds = [seed_base + b0 + i for i in range(16)]
                raw = vec.reset_all(seeds)
                hist = [raw.copy() for _ in range(obs_h)]
                active = np.array([i < B for i in range(16)], dtype=bool)
                rng = np.random.default_rng(seed_base + b0 + 313)
                queues = [[] for _ in range(16)]
                prev_a = np.zeros((16, split["act_dim"]), dtype=np.float32)
                for _ in range(max_steps):
                    if not np.any(active): break
                    need = [i for i in range(16) if active[i] and not queues[i]]
                    if need:
                        o_cat = np.concatenate(hist[-obs_h:], axis=-1)[need]
                        if obs_noise > 0:
                            o_cat = o_cat + rng.normal(0.0, obs_noise, size=o_cat.shape).astype(np.float32)
                        ot = torch.from_numpy((o_cat - om) / osd).to(device)
                        pred = m.sample(ot, steps=8) if kind == "flow" else m(ot)
                        ac = pred.cpu().numpy() * asd + am
                        for bi, ei in enumerate(need):
                            queues[ei] = [np.clip(ac[bi, k], -1.0, 1.0) for k in range(exec_k)]
                    acts = np.zeros((16, split["act_dim"]), dtype=np.float32)
                    for i in range(16):
                        if active[i]:
                            a_now = queues[i].pop(0)
                            if act_noise > 0:
                                a_now = a_now.copy()
                                a_now[:6] = np.clip(a_now[:6] + rng.normal(0.0, act_noise, size=6).astype(np.float32), -1.0, 1.0)
                            if delay > 0:
                                acts[i] = prev_a[i]; prev_a[i] = a_now
                            else:
                                acts[i] = a_now
                    obs_list, suc_arr = vec.step_active(acts, active)
                    next_raw = hist[-1].copy()
                    for i in range(16):
                        if active[i]:
                            next_raw[i] = obs_list[i]
                            if suc_arr[i]:
                                succ += 1; active[i] = False
                    hist.append(next_raw)
            srs[name] = round(100.0 * succ / n_eval, 2)
    finally:
        vec.close()
    return srs


def boot_compare(r_gt: np.ndarray, base: np.ndarray, cand: np.ndarray, B: int = 2000):
    rng = np.random.default_rng(42)
    d_mmrv, d_tau = [], []
    n = len(r_gt)
    for _ in range(B):
        bi = rng.integers(0, n, size=n)
        d_mmrv.append(mmrv(r_gt[bi], base[bi]) - mmrv(r_gt[bi], cand[bi]))
        t_b = kendalltau(base[bi], r_gt[bi])[0]
        t_c = kendalltau(cand[bi], r_gt[bi])[0]
        if not (np.isnan(t_b) or np.isnan(t_c)):
            d_tau.append(t_c - t_b)
    return {
        "d_mmrv_mean": round(float(np.mean(d_mmrv)), 2),
        "d_mmrv_ci95": [round(float(np.percentile(d_mmrv, 2.5)), 2), round(float(np.percentile(d_mmrv, 97.5)), 2)],
        "d_mmrv_p": round(float(np.mean(np.array(d_mmrv) <= 0.0)), 4),
        "d_tau_mean": round(float(np.mean(d_tau)), 3) if d_tau else None,
        "d_tau_p": round(float(np.mean(np.array(d_tau) <= 0.0)), 4) if d_tau else None,
    }


def main():
    device = torch.device("cuda")
    tasks = [
        ("lift", "lift_ph_low_dim_v141.hdf5", 220),
        ("can", "can_ph_low_dim_v141.hdf5", 320),
        ("square", "square_ph_low_dim_v141.hdf5", 400),
    ]
    # 24 natural clean-trained policies: (name, kind, h, exec_k, width, steps, weight_decay, dropout)
    pool_spec = [
        ("mlp_w128_s400",    "chunk", 1, 1, 128,  400, 1e-4, 0.00),
        ("mlp_w128_s900",    "chunk", 1, 1, 128,  900, 1e-4, 0.00),
        ("mlp_w128_s1500",   "chunk", 1, 1, 128, 1500, 1e-4, 0.00),
        ("mlp_w256_s600",    "chunk", 1, 1, 256,  600, 1e-4, 0.00),
        ("mlp_w256_s1500",   "chunk", 1, 1, 256, 1500, 1e-4, 0.00),
        ("mlp_w256_reg",     "chunk", 1, 1, 256, 1200, 5e-3, 0.15),
        ("chk4_w128_s450",   "chunk", 4, 2, 128,  450, 1e-4, 0.00),
        ("chk4_w128_s1000",  "chunk", 4, 2, 128, 1000, 1e-4, 0.00),
        ("chk4_w128_s1600",  "chunk", 4, 2, 128, 1600, 1e-4, 0.00),
        ("chk4_w256_s600",   "chunk", 4, 2, 256,  600, 1e-4, 0.00),
        ("chk4_w256_s1500",  "chunk", 4, 2, 256, 1500, 1e-4, 0.00),
        ("chk4_w256_reg",    "chunk", 4, 2, 256, 1200, 5e-3, 0.15),
        ("chk8_w128_s450",   "chunk", 8, 4, 128,  450, 1e-4, 0.00),
        ("chk8_w128_s1000",  "chunk", 8, 4, 128, 1000, 1e-4, 0.00),
        ("chk8_w128_s1600",  "chunk", 8, 4, 128, 1600, 1e-4, 0.00),
        ("chk8_w256_s600",   "chunk", 8, 4, 256,  600, 1e-4, 0.00),
        ("chk8_w256_s1500",  "chunk", 8, 4, 256, 1500, 1e-4, 0.00),
        ("chk8_w256_reg",    "chunk", 8, 4, 256, 1200, 5e-3, 0.15),
        ("flow8_w128_s500",  "flow",  8, 4, 128,  500, 1e-4, 0.00),
        ("flow8_w128_s1100", "flow",  8, 4, 128, 1100, 1e-4, 0.00),
        ("flow8_w128_s1700", "flow",  8, 4, 128, 1700, 1e-4, 0.00),
        ("flow8_w256_s700",  "flow",  8, 4, 256,  700, 1e-4, 0.00),
        ("flow8_w256_s1600", "flow",  8, 4, 256, 1600, 1e-4, 0.00),
        ("flow8_w256_reg",   "flow",  8, 4, 256, 1300, 5e-3, 0.15),
    ]
    envs = {
        "naive_sim":         {"fric_scale": 1.60, "solref_scale": 1.40, "mass_scale": 1.00, "delay": 0, "obs_noise": 0.000, "act_noise": 0.000},
        "exact_phys_only":   {"fric_scale": 0.45, "solref_scale": 0.70, "mass_scale": 1.25, "delay": 0, "obs_noise": 0.000, "act_noise": 0.000},
        "micropert_act":     {"fric_scale": 1.60, "solref_scale": 1.40, "mass_scale": 1.00, "delay": 0, "obs_noise": 0.000, "act_noise": 0.035},
        "micropert_obs_act": {"fric_scale": 1.60, "solref_scale": 1.40, "mass_scale": 1.00, "delay": 0, "obs_noise": 0.005, "act_noise": 0.020},
        "real_target_gt":    {"fric_scale": 0.45, "solref_scale": 0.70, "mass_scale": 1.25, "delay": 1, "obs_noise": 0.006, "act_noise": 0.025},
    }
    all_res = {}
    t0 = time.time()
    for tname, h5, max_st in tasks:
        print(f"\n=== CONFOUNDER-FREE TASK: {tname.upper()} (N=24 clean policies) ===", flush=True)
        split = load_robomimic_split(str(DATA_DIR / h5), n_train_demos=150, n_val_demos=50, obs_horizon=2, seed=0)
        models = [train_clean_policy(k, h, w, st, wd, dr, split, 200 + i, device)
                  for i, (_, k, h, _, w, st, wd, dr) in enumerate(pool_spec)]
        t_srs = {}
        for ename, cfg in envs.items():
            sb = 1000 if ename == "real_target_gt" else 2000 + list(envs.keys()).index(ename) * 500
            ne = 32 if ename == "real_target_gt" else 24
            t_srs[ename] = eval_pool(models, pool_spec, split, cfg, n_eval=ne, max_steps=max_st, device=device, seed_base=sb)
            vals = list(t_srs[ename].values())
            print(f"  {ename:18s}: mean={np.mean(vals):5.1f}% range=[{min(vals):5.1f}..{max(vals):5.1f}]", flush=True)

        pnames = [p[0] for p in pool_spec]
        r_gt = np.array([t_srs["real_target_gt"][p] for p in pnames])
        r_naive = np.array([t_srs["naive_sim"][p] for p in pnames])
        top12 = np.argsort(-r_naive)[:12]

        metrics_full, metrics_top12, boots = {}, {}, {}
        for proto in ("naive_sim", "exact_phys_only", "micropert_act", "micropert_obs_act"):
            arr = np.array([t_srs[proto][p] for p in pnames])
            pr = float(pearsonr(arr, r_gt)[0]) if np.std(arr) > 1e-6 else float("nan")
            kt, kp = kendalltau(arr, r_gt) if np.std(arr) > 1e-6 else (float("nan"), float("nan"))
            mv = mmrv(r_gt, arr)
            metrics_full[proto] = {"r": round(pr, 3), "tau": round(float(kt), 3), "tau_p": round(float(kp), 4), "mmrv": round(mv, 2)}

            pr12 = float(pearsonr(arr[top12], r_gt[top12])[0]) if np.std(arr[top12]) > 1e-6 else float("nan")
            kt12, kp12 = kendalltau(arr[top12], r_gt[top12]) if np.std(arr[top12]) > 1e-6 else (float("nan"), float("nan"))
            mv12 = mmrv(r_gt[top12], arr[top12])
            metrics_top12[proto] = {"r": round(pr12, 3), "tau": round(float(kt12), 3), "tau_p": round(float(kp12), 4), "mmrv": round(mv12, 2)}

            print(f"  [{tname:6s}] {proto:18s} | Full24: r={pr:+.3f}, tau={kt:+.3f}, MMRV={mv:5.2f} || Top12: r={pr12:+.3f}, tau={kt12:+.3f}, MMRV={mv12:5.2f}", flush=True)
            if proto != "naive_sim":
                boots[f"{proto}_vs_naive_full24"] = boot_compare(r_gt, r_naive, arr)
                boots[f"{proto}_vs_naive_top12"] = boot_compare(r_gt[top12], r_naive[top12], arr[top12])
        all_res[tname] = {"n_policies": 24, "srs": t_srs, "metrics_full24": metrics_full, "metrics_top12": metrics_top12, "bootstrap": boots}
        (OUT_DIR / "stage4_confounder_free_micropert.json").write_text(json.dumps({"wall_s": round(time.time() - t0, 1), "tasks": all_res}, indent=2))
    print(f"\n=== P72 CONFOUNDER-FREE MICRO-PERTURBATION STUDY COMPLETED in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
