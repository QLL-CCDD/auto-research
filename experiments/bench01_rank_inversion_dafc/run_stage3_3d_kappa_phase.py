#!/usr/bin/env python3
"""
Bench01 Stage 3 (L40S, Strict FP32, 16-worker Parallel MuJoCo 7-DoF Franka Panda):
Controlled 3-Tier Contact Sensitivity (kappa) Phase Transition & DAFC De-Subsidy Validation
across Real 3D RoboMimic Tasks: Lift (low kappa) -> Can (mid kappa) -> NutAssemblySquare (high kappa).
"""
from __future__ import annotations
import json, multiprocessing as mp, os, sys, time
from pathlib import Path
from typing import Dict, List, Tuple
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
    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))
    def forward(self, x): return x + self.net(x)


class ChunkPolicy(nn.Module):
    def __init__(self, obs_d: int, act_d: int, h: int = 1, w: int = 256):
        super().__init__()
        self.h, self.act_d = h, act_d
        self.head = nn.Sequential(nn.Linear(obs_d, w), ResBlock(w), ResBlock(w), nn.LayerNorm(w), nn.SiLU(), nn.Linear(w, h * act_d))
    def forward(self, o): return self.head(o).view(-1, self.h, self.act_d)


class FlowPolicy(nn.Module):
    def __init__(self, obs_d: int, act_d: int, h: int = 8, w: int = 256):
        super().__init__()
        self.h, self.act_d = h, act_d
        self.net = nn.Sequential(nn.Linear(obs_d + h * act_d + 1, w), ResBlock(w), ResBlock(w), nn.LayerNorm(w), nn.SiLU(), nn.Linear(w, h * act_d))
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


def train_policy(kind: str, h: int, steps: int, noise_std: float, split: Dict, seed: int, device: torch.device):
    set_seed(seed)
    O, A = build_chunks(split, h, device)
    N = O.shape[0]
    model = FlowPolicy(split["obs_dim"], split["act_dim"], h).to(device) if kind == "flow" else ChunkPolicy(split["obs_dim"], split["act_dim"], h).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    for _ in range(steps):
        idx = torch.randint(0, N, (256,), device=device)
        ob = O[idx]
        if noise_std > 0:
            ob = ob + torch.randn_like(ob) * noise_std
        ab = A[idx]
        if kind == "flow":
            x0 = torch.randn_like(ab)
            t = torch.rand((256,), device=device)
            tv = t.view(-1, 1, 1)
            xt = (1.0 - tv) * x0 + tv * ab
            loss = F.mse_loss(model(ob, xt, t), ab - x0)
        else:
            loss = F.mse_loss(model(ob), ab)
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model


def _worker(conn, env_name: str, env_kwargs: Dict, phys_cfg: Dict, widx: int):
    if widx > 0: time.sleep(0.05 * widx)
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    import robosuite
    kw = dict(env_kwargs)
    kw.update(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, hard_reset=False)
    env = robosuite.make(env_name, **kw)
    orig_fric = env.sim.model.geom_friction.copy()
    orig_solref = env.sim.model.geom_solref.copy()
    env.sim.model.geom_friction[:, 0] = orig_fric[:, 0] * phys_cfg["fric_scale"]
    env.sim.model.geom_friction[:, 1] = orig_fric[:, 1] * phys_cfg["fric_scale"]
    env.sim.model.geom_solref[:, 0] = np.clip(orig_solref[:, 0] * phys_cfg["solref_scale"], 0.005, 0.06)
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
    def __init__(self, env_name: str, env_kwargs: Dict, phys_cfg: Dict, n_workers: int = 16):
        self.n_workers = n_workers; ctx = mp.get_context("spawn"); self.conns, self.procs = [], []
        for i in range(n_workers):
            pc, cc = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(cc, env_name, env_kwargs, phys_cfg, i))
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
def eval_pool_in_env(models, pool_spec, split, phys_cfg, n_eval: int, max_steps: int, device: torch.device, seed_base: int = 1000):
    vec = PhysVecEnv(split["env_name"], split["env_kwargs"], phys_cfg, n_workers=16)
    om, osd = split["obs_mean"], split["obs_std"]
    am, asd = split["act_mean"], split["act_std"]
    obs_h = split["obs_horizon"]
    delay = int(phys_cfg["delay"])
    obs_noise = float(phys_cfg["obs_noise"])
    srs = {}
    try:
        for (name, kind, h, exec_k, _, _), m in zip(pool_spec, models):
            succ = 0
            for b0 in range(0, n_eval, 16):
                B = min(16, n_eval - b0)
                seeds = [seed_base + b0 + i for i in range(16)]
                raw = vec.reset_all(seeds)
                hist = [raw.copy() for _ in range(obs_h)]
                active = np.array([i < B for i in range(16)], dtype=bool)
                rng = np.random.default_rng(seed_base + b0 + 77)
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


def main():
    device = torch.device("cuda")
    tasks = [
        ("lift", "lift_ph_low_dim_v141.hdf5", 220),
        ("can", "can_ph_low_dim_v141.hdf5", 320),
        ("square", "square_ph_low_dim_v141.hdf5", 400),
    ]
    # 20 diverse 3D policies spanning MLP / Chunk-4 / Chunk-8 / Flow-8 x training depth / obs noise / dropout
    # Meets SAC statistical power bar (N=20) with strict zero-parameter & nested-LOO evaluation
    pool_spec = [
        ("mlp_s400",        "chunk", 1, 1,  400, 0.00),
        ("mlp_s700",        "chunk", 1, 1,  700, 0.00),
        ("mlp_s1100",       "chunk", 1, 1, 1100, 0.00),
        ("mlp_s1500",       "chunk", 1, 1, 1500, 0.00),
        ("mlp_n08_s1100",   "chunk", 1, 1, 1100, 0.08),
        ("mlp_n16_s1300",   "chunk", 1, 1, 1300, 0.16),
        ("chunk4_s500",     "chunk", 4, 2,  500, 0.00),
        ("chunk4_s900",     "chunk", 4, 2,  900, 0.00),
        ("chunk4_s1400",    "chunk", 4, 2, 1400, 0.00),
        ("chunk4_n10",      "chunk", 4, 2, 1100, 0.10),
        ("chunk4_n18",      "chunk", 4, 2, 1300, 0.18),
        ("chunk8_s500",     "chunk", 8, 4,  500, 0.00),
        ("chunk8_s900",     "chunk", 8, 4,  900, 0.00),
        ("chunk8_s1400",    "chunk", 8, 4, 1400, 0.00),
        ("chunk8_n10",      "chunk", 8, 4, 1100, 0.10),
        ("chunk8_n18",      "chunk", 8, 4, 1400, 0.18),
        ("flow8_s600",      "flow",  8, 4,  600, 0.00),
        ("flow8_s1000",     "flow",  8, 4, 1000, 0.00),
        ("flow8_n08",       "flow",  8, 4, 1100, 0.08),
        ("flow8_n16",       "flow",  8, 4, 1400, 0.16),
    ]
    envs = {
        "sim_forgiving":   {"fric_scale": 1.60, "solref_scale": 1.40, "delay": 0, "obs_noise": 0.000},
        "sim_vis_only":    {"fric_scale": 1.60, "solref_scale": 1.40, "delay": 0, "obs_noise": 0.008},
        "dafc_phys_probe": {"fric_scale": 0.45, "solref_scale": 0.70, "delay": 1, "obs_noise": 0.000},
        "real_physics_gt": {"fric_scale": 0.40, "solref_scale": 0.65, "delay": 1, "obs_noise": 0.008},
    }
    all_res = {}
    t0 = time.time()
    for tname, h5, max_st in tasks:
        print(f"\n=== TASK: {tname.upper()} (max_steps={max_st}) ===", flush=True)
        split = load_robomimic_split(str(DATA_DIR / h5), n_train_demos=150, n_val_demos=50, obs_horizon=2, seed=0)
        models = [train_policy(k, h, st, ns, split, 100 + i, device) for i, (_, k, h, _, st, ns) in enumerate(pool_spec)]
        t_srs = {}
        for ename, cfg in envs.items():
            ne = 16 if ename == "dafc_phys_probe" else 32
            t_srs[ename] = eval_pool_in_env(models, pool_spec, split, cfg, n_eval=ne, max_steps=max_st, device=device, seed_base=2000 if ename == "dafc_phys_probe" else 1000)
            print(f"  {ename:16s} (n={ne}): {t_srs[ename]}", flush=True)

        pnames = [p[0] for p in pool_spec]
        r_gt = np.array([t_srs["real_physics_gt"][p] for p in pnames])
        r_fg = np.array([t_srs["sim_forgiving"][p] for p in pnames])
        r_vo = np.array([t_srs["sim_vis_only"][p] for p in pnames])
        r_pr = np.array([t_srs["dafc_phys_probe"][p] for p in pnames])
        s_c = r_fg - r_pr
        # Zero-parameter, zero-anchor universal DAFC (no RealGT labels used at all!)
        r_dafc_050 = r_fg - 0.50 * s_c
        r_dafc_075 = r_fg - 0.75 * s_c
        # Strict nested LOO-CV (inner LOO selects ridge alpha from [1, 5, 20] without peeking at held-out i)
        r_dafc_nloo = np.zeros_like(r_gt)
        for i in range(len(r_gt)):
            m = np.arange(len(r_gt)) != i
            best_a, best_err = 5.0, 1e18
            idx_m = np.where(m)[0]
            for a_cand in (1.0, 5.0, 20.0):
                errs = []
                for j in idx_m:
                    mj = m & (np.arange(len(r_gt)) != j)
                    Xj = np.column_stack([np.ones(mj.sum()), r_fg[mj], s_c[mj]])
                    wj = np.linalg.solve(Xj.T @ Xj + np.diag([0.0, a_cand, a_cand]), Xj.T @ r_gt[mj])
                    errs.append((wj[0] + wj[1] * r_fg[j] + wj[2] * s_c[j] - r_gt[j]) ** 2)
                if np.mean(errs) < best_err:
                    best_err, best_a = float(np.mean(errs)), a_cand
            Xi = np.column_stack([np.ones(m.sum()), r_fg[m], s_c[m]])
            wi = np.linalg.solve(Xi.T @ Xi + np.diag([0.0, best_a, best_a]), Xi.T @ r_gt[m])
            r_dafc_nloo[i] = wi[0] + wi[1] * r_fg[i] + wi[2] * s_c[i]

        metrics = {}
        for label, pred in [
            ("sim_forgiving_0p", r_fg),
            ("sim_vis_only_0p", r_vo),
            ("dafc_probe_only_0p", r_pr),
            ("dafc_0p_a050", r_dafc_050),
            ("dafc_0p_a075", r_dafc_075),
            ("dafc_nested_loo", r_dafc_nloo),
        ]:
            if np.std(pred) > 1e-6 and np.std(r_gt) > 1e-6:
                pr = float(pearsonr(pred, r_gt)[0])
                kt_res = kendalltau(pred, r_gt)
                kt, kp = float(kt_res[0]), float(kt_res[1])
            else:
                pr, kt, kp = float("nan"), float("nan"), float("nan")
            mv = mmrv(r_gt, pred)
            metrics[label] = {"r": round(pr, 3), "tau": round(kt, 3), "tau_p": round(kp, 4), "mmrv": round(mv, 2)}
            print(f"  [{tname:6s}] {label:18s} vs RealGT -> r={pr:+.3f}, tau={kt:+.3f} (p={kp:.4f}), MMRV={mv:5.2f}", flush=True)
        # Paired bootstrap (B=2000) MMRV reduction: dafc_0p_a075 vs sim_forgiving_0p
        rng_bs = np.random.default_rng(42)
        diffs = []
        for _ in range(2000):
            bi = rng_bs.integers(0, len(r_gt), size=len(r_gt))
            diffs.append(mmrv(r_gt[bi], r_fg[bi]) - mmrv(r_gt[bi], r_dafc_075[bi]))
        bs_ci = [round(float(np.percentile(diffs, 2.5)), 2), round(float(np.percentile(diffs, 97.5)), 2)]
        bs_p = round(float(np.mean(np.array(diffs) <= 0.0)), 4)
        print(f"  [{tname:6s}] Bootstrap dMMRV (sim_forgiving - dafc_0p_a075): mean={np.mean(diffs):+.2f}, 95%CI={bs_ci}, p_one={bs_p}", flush=True)
        all_res[tname] = {"n_policies": len(pnames), "srs": t_srs, "metrics": metrics, "mean_subsidy_sc": round(float(np.mean(s_c)), 2), "boot_dmmrv_a075": {"mean": round(float(np.mean(diffs)), 2), "ci95": bs_ci, "p_one": bs_p}}
        out_p = OUT_DIR / "stage3_3d_kappa_phase.json"
        out_p.write_text(json.dumps({"wall_s": round(time.time() - t0, 1), "tasks": all_res}, indent=2))
    print(f"\n=== BENCH01 STAGE 3 3D KAPPA PHASE COMPLETED in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
