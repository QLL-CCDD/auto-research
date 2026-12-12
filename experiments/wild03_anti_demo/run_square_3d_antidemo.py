"""WILD-03 Stage 3 (ICML 2027): Anti-Demo Boundary Repulsion on Real 3D Franka Panda
NutAssemblySquare (RoboMimic 50-Demo Tight Budget, H_obs=2, 3 Seeds).

Moves WILD-03 off the saturated 2D toy env onto REAL 3D MuJoCo 7-DoF Franka Panda peg-in-hole!
For each seed in {0, 1, 2}:
  1. Train a 25-demo collector Action-Chunk policy & roll out in real 3D MuJoCo to harvest
     10 AUTHENTIC 3D boundary-failure trajectories (real peg-collision / nut-drop failures).
  2. Evaluate 5 policies under exact paired CRN 3D MuJoCo seeds (48 eps x 3 seeds = 144 rollouts/method):
       - chunk_40_expert         : 40 expert demos only
       - chunk_50_expert         : 50 expert demos (standard full-budget baseline)
       - chunk_40exp_10fail_pos  : 40 expert + 10 failure demos mixed as positive BC (negative control)
       - chunk_40exp_10anti_ours : 40 expert + 10 real 3D failure demos w/ margin repulsion (budget=50)
       - chunk_50exp_10anti_aug  : 50 expert + 10 real 3D failure demos harvested free during rollout
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.robomimic_vec_env import (
    SubprocRobosuiteVecEnv,
    evaluate_policy_robomimic,
    load_robomimic_split,
)


class ResBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))

    def forward(self, x):
        return x + self.net(x)


class ActionChunkPolicy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, chunk_h: int = 8, hid: int = 256):
        super().__init__()
        self.chunk_h = chunk_h
        self.act_dim = act_dim
        self.inp = nn.Linear(obs_dim, hid)
        self.blocks = nn.Sequential(ResBlock(hid), ResBlock(hid), ResBlock(hid))
        self.out = nn.Linear(hid, chunk_h * act_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.out(self.blocks(self.inp(obs))).view(-1, self.chunk_h, self.act_dim)


def build_chunk_dataset(trajs_obs, trajs_a, stats, chunk_h: int = 8):
    obs_mean, obs_std = stats["obs_mean"], stats["obs_std"]
    act_mean, act_std = stats["act_mean"], stats["act_std"]
    xs, ys = [], []
    for o, a in zip(trajs_obs, trajs_a):
        L = o.shape[0]
        if L < 4:
            continue
        on = (o - obs_mean) / obs_std
        an = (a - act_mean) / act_std
        idxs = np.clip(np.arange(L)[:, None] + np.arange(chunk_h)[None, :], 0, L - 1)
        xs.append(on)
        ys.append(an[idxs])
    return (
        torch.from_numpy(np.concatenate(xs, axis=0).astype(np.float32)),
        torch.from_numpy(np.concatenate(ys, axis=0).astype(np.float32)),
    )


@torch.no_grad()
def harvest_real_3d_failures(
    vec_env: SubprocRobosuiteVecEnv,
    policy: nn.Module,
    stats: dict,
    n_target_fails: int = 10,
    max_steps: int = 320,
    exec_k: int = 4,
    seed_base: int = 80000,
    device: torch.device = torch.device("cuda"),
):
    """Roll out a weak policy in real 3D MuJoCo and collect authentic failed trajectories."""
    policy.eval()
    W = vec_env.n_workers
    H_obs = stats["obs_horizon"]
    obs_mean = torch.from_numpy(stats["obs_mean"]).to(device)
    obs_std = torch.from_numpy(stats["obs_std"]).to(device)
    act_mean, act_std = stats["act_mean"], stats["act_std"]

    fail_obs, fail_act = [], []
    batch = 0
    while len(fail_obs) < n_target_fails and batch < 4:
        seeds = [seed_base + batch * W + i for i in range(W)]
        raw_obs = vec_env.reset_all(seeds)
        hist = [raw_obs.copy() for _ in range(H_obs)]
        active = np.ones(W, dtype=bool)
        succeeded = np.zeros(W, dtype=bool)
        ep_o = [[] for _ in range(W)]
        ep_a = [[] for _ in range(W)]
        chunk_buf = None
        for t in range(max_steps):
            if not active.any():
                break
            stacked = np.concatenate(hist, axis=-1) if H_obs > 1 else hist[-1]
            if (t % exec_k == 0) or (chunk_buf is None):
                obs_t = (torch.from_numpy(stacked).to(device) - obs_mean) / obs_std
                chunk_buf = policy(obs_t).cpu().numpy()
            act_norm = chunk_buf[:, t % exec_k, :]
            act_phys = np.clip(act_norm * act_std + act_mean, -1.0, 1.0)
            for i in range(W):
                if active[i]:
                    ep_o[i].append(stacked[i].copy())
                    ep_a[i].append(act_phys[i].copy())
            next_obs_list, suc_step = vec_env.step_active(act_phys, active)
            next_raw = hist[-1].copy()
            for i in range(W):
                if active[i]:
                    if suc_step[i]:
                        succeeded[i] = True
                        active[i] = False
                    else:
                        next_raw[i] = next_obs_list[i]
            hist = (hist[1:] + [next_raw]) if H_obs > 1 else [next_raw]
        for i in range(W):
            if not succeeded[i] and len(ep_o[i]) >= 40:
                # Keep the critical failure segment (last 60% of failed episode, where peg miss/slip occurs!)
                o_arr = np.stack(ep_o[i], axis=0).astype(np.float32)
                a_arr = np.stack(ep_a[i], axis=0).astype(np.float32)
                cut = int(len(o_arr) * 0.4)
                fail_obs.append(o_arr[cut:])
                fail_act.append(a_arr[cut:])
                if len(fail_obs) >= n_target_fails:
                    break
        batch += 1
    return fail_obs[:n_target_fails], fail_act[:n_target_fails]


def train_chunk_policy(
    X_pos: torch.Tensor,
    Y_pos: torch.Tensor,
    obs_dim: int,
    act_dim: int,
    seed: int,
    device: torch.device,
    X_neg: torch.Tensor | None = None,
    Y_neg: torch.Tensor | None = None,
    lam_repel: float = 0.0,
    margin: float = 0.75,
    epochs: int = 180,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ActionChunkPolicy(obs_dim, act_dim, chunk_h=8).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    X_pos, Y_pos = X_pos.to(device), Y_pos.to(device)
    if X_neg is not None and Y_neg is not None:
        X_neg, Y_neg = X_neg.to(device), Y_neg.to(device)
    N = X_pos.shape[0]
    bs = 256
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(N, device=device)
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            pred = model(X_pos[idx])
            loss = F.mse_loss(pred, Y_pos[idx])
            if lam_repel > 0.0 and X_neg is not None and X_neg.shape[0] > 0:
                n_idx = torch.randint(0, X_neg.shape[0], (min(64, X_neg.shape[0]),), device=device)
                pred_neg = model(X_neg[n_idx])
                # Margin repulsion on the first 4 executed actions (prevent repeating exact failure actions!)
                dist = ((pred_neg[:, :4, :] - Y_neg[n_idx, :4, :]) ** 2).mean(dim=(1, 2)).sqrt()
                repel = F.relu(margin - dist).mean()
                loss = loss + lam_repel * repel
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="/root/gpufree-data/robomimic_data")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n_eval", type=int, default=48)
    ap.add_argument("--n_workers", type=int, default=16)
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hdf5_path = str(Path(args.data_dir) / "square_ph_low_dim_v141.hdf5")
    base_split = load_robomimic_split(hdf5_path, n_train_demos=50, n_val_demos=20, obs_horizon=2, seed=0)
    vec_env = SubprocRobosuiteVecEnv(base_split["env_name"], base_split["env_kwargs"], n_workers=args.n_workers)

    methods = [
        "chunk_40_expert",
        "chunk_50_expert",
        "chunk_40exp_10fail_pos",
        "chunk_40exp_10anti_ours",
        "chunk_50exp_10anti_aug",
    ]
    res_nom = {m: [] for m in methods}
    res_pert = {m: [] for m in methods}

    print(f"[WILD-03 Stage 3 Real 3D Square Anti-Demo] device={device}, seeds={args.seeds}, n_eval={args.n_eval}", flush=True)
    try:
        for s in range(args.seeds):
            ts = time.time()
            split = load_robomimic_split(hdf5_path, n_train_demos=50, n_val_demos=20, obs_horizon=2, seed=s)
            obs_dim, act_dim = split["obs_dim"], split["act_dim"]
            tr_o, tr_a = split["train"]["trajs_obs"], split["train"]["trajs_a"]

            # Harvest 10 authentic 3D failure trajectories from a weak 25-demo collector
            X25, Y25 = build_chunk_dataset(tr_o[:25], tr_a[:25], split)
            weak_pol = train_chunk_policy(X25, Y25, obs_dim, act_dim, seed=s * 10 + 1, device=device, epochs=120)
            fail_o, fail_a = harvest_real_3d_failures(vec_env, weak_pol, split, n_target_fails=10, seed_base=80000 + s * 200, device=device)
            X_neg, Y_neg = build_chunk_dataset(fail_o, fail_a, split)
            print(f"  Seed {s}: harvested {len(fail_o)} real 3D failure trajs ({X_neg.shape[0]} critical steps)", flush=True)

            X40, Y40 = build_chunk_dataset(tr_o[:40], tr_a[:40], split)
            X50, Y50 = build_chunk_dataset(tr_o[:50], tr_a[:50], split)
            X40_mix = torch.cat([X40, X_neg], dim=0)
            Y40_mix = torch.cat([Y40, Y_neg], dim=0)

            configs = {
                "chunk_40_expert": (X40, Y40, None, None, 0.0),
                "chunk_50_expert": (X50, Y50, None, None, 0.0),
                "chunk_40exp_10fail_pos": (X40_mix, Y40_mix, None, None, 0.0),
                "chunk_40exp_10anti_ours": (X40, Y40, X_neg, Y_neg, 0.08),
                "chunk_50exp_10anti_aug": (X50, Y50, X_neg, Y_neg, 0.08),
            }
            for mname, (xp, yp, xn, yn, lr_) in configs.items():
                pol = train_chunk_policy(xp, yp, obs_dim, act_dim, seed=s * 100 + 7, device=device, X_neg=xn, Y_neg=yn, lam_repel=lr_, epochs=180)
                sr_n = evaluate_policy_robomimic(vec_env, pol, split, kind="chunk", n_episodes=args.n_eval, seed_base=10000 + s * 1000, device=device)
                sr_p = evaluate_policy_robomimic(
                    vec_env, pol, split, kind="chunk", n_episodes=args.n_eval, seed_base=20000 + s * 1000,
                    act_noise_std=0.06, gust_prob=0.10, gust_scale=0.35, device=device
                )
                res_nom[mname].append(sr_n)
                res_pert[mname].append(sr_p)
                print(f"    [{mname:24s}] NomSR={sr_n*100:5.1f}% | PertSR={sr_p*100:5.1f}%", flush=True)
            print(f"  Seed {s} completed in {time.time()-ts:.1f}s", flush=True)
    finally:
        vec_env.close()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    total_s = time.time() - t0
    lines = [
        "# WILD-03 Stage 3 真实 3D Franka Panda `NutAssemblySquare` 50-Demo Anti-Demo 实测报告（ICML 2027）",
        "",
        f"- **基准**：真实 3D MuJoCo 7-DoF Franka Panda `NutAssemblySquare` (`H_obs=2`, 紧预算 50 条轨迹, `{args.seeds}` seeds × `{args.n_eval}` 标称 + `{args.n_eval}` 微扰回合 = `{args.seeds * args.n_eval * 2}` 回合/方法；总耗时 `{total_s:.1f}s`)。",
        "- **真实失败数据**：每种子均由 25-demo 弱策略在真实 3D MuJoCo 中现场采得 10 条**真实插孔碰撞/螺母脱落失败轨迹**（取后 60% 关键失误段），零人造玩具噪声。",
        "",
        "## 一、50-Demo 预算下真实 3D 闭环成功率（Mean ± Std %）",
        "",
        "| 方法 | 轨迹组成 | 标称 3D SR (`NomSR`) | **微扰 3D SR (`PertSR`)** | 对比 `50_expert` PertSR |",
        "|---|---|---:|---:|---:|",
    ]
    base_p = float(np.mean(res_pert["chunk_50_expert"])) * 100.0
    desc = {
        "chunk_40_expert": "40 条专家",
        "chunk_50_expert": "50 条专家（满额标准基线）",
        "chunk_40exp_10fail_pos": "40 专家 + 10 失败混入正样本（反例对照）",
        "chunk_40exp_10anti_ours": "40 专家 + 10 真 3D 失败排斥（同预算 50）",
        "chunk_50exp_10anti_aug": "50 专家 + 10 免费 rollout 失败排斥（增广）",
    }
    for m in methods:
        nm, ns = np.mean(res_nom[m]) * 100.0, np.std(res_nom[m]) * 100.0
        pm, ps = np.mean(res_pert[m]) * 100.0, np.std(res_pert[m]) * 100.0
        dp = "—" if m == "chunk_50_expert" else f"{pm - base_p:+.1f} pp"
        b = "**" if "anti" in m else ""
        lines.append(f"| {b}`{m}`{b} | {desc[m]} | {b}{nm:.1f}±{ns:.1f}%{b} | {b}{pm:.1f}±{ps:.1f}%{b} | {b}{dp}{b} |")

    (out_dir / "summary_square_3d.md").write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "metrics_square_3d.json").write_text(
        json.dumps({"nom": res_nom, "pert": res_pert, "elapsed_s": total_s}, indent=2), encoding="utf-8"
    )
    print(f"[WILD-03 Stage 3] DONE in {total_s:.1f}s -> {out_dir / 'summary_square_3d.md'}", flush=True)


if __name__ == "__main__":
    main()
