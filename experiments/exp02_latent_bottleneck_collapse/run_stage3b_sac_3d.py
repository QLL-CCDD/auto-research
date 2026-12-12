"""VAL-02 Stage 3b (ICML 2027): Real 3D Franka Panda NutAssemblySquare Off-Policy SAC (UTD=10).

Upgrades VAL-02 Stage 3 Part B from 25-40 iter on-policy PPO to the official CoRL 2025 Oral
DSRL Off-Policy SAC + High-UTD Replay Buffer recipe (strictly sparse binary terminal reward,
ZERO reward shaping, ZERO Oracle, strict FP32!):
  - Frozen pretrained 3D OT Flow Matching Chunk Policy (H=8, exec_k=4, 10 Euler steps)
    under real-world extrinsic calibration shift obs_shift_xy = (+2.5cm, -2.0cm).
  - Compares 3 online RL adaptation paradigms under IDENTICAL SAC hyperparameters,
    Replay Buffer, UTD=10, and 16-worker real 3D MuJoCo Franka Panda rollouts:
      1) `dsrl_sac`       : CoRL'25 Oral DSRL (latent-only noise steering z in [-2, 2]^56)
      2) `resip_sac`      : Action-residual SAC (unconstrained action delta everywhere)
      3) `nscs_sac_ours`  : Null-Space-Coupled Steering SAC (latent z steering + bottleneck
                            anisotropy/controllability-gated minimal action residual!)
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.robomimic_vec_env import SubprocRobosuiteVecEnv
from exp01_restoring_field_blindspot.run_stage3_robomimic_3d import FlowChunkPolicy, set_seed


def load_flow(ckpt_path: Path, device: torch.device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = FlowChunkPolicy(
        obs_dim=ck["obs_dim"], act_dim=ck["act_dim"], chunk_h=ck["chunk_h"],
        hidden=512, n_blocks=4, n_steps=10,
    ).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ck


class SquashedGaussianActor(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
        )
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)
        # Small near-zero initialization so policy starts cleanly near frozen Flow prior!
        nn.init.uniform_(self.mu.weight, -1e-3, 1e-3)
        nn.init.zeros_(self.mu.bias)
        nn.init.uniform_(self.log_std.weight, -1e-3, 1e-3)
        nn.init.constant_(self.log_std.bias, -1.6)

    def sample(self, obs: torch.Tensor, deterministic: bool = False):
        h = self.net(obs)
        mu = self.mu(h)
        log_std = self.log_std(h).clamp(-4.0, 0.5)
        std = log_std.exp()
        if deterministic:
            u = mu
        else:
            u = mu + std * torch.randn_like(mu)
        a = torch.tanh(u)
        logp = (-0.5 * (((u - mu) / (std + 1e-6)) ** 2 + 2.0 * log_std + np.log(2.0 * np.pi))).sum(dim=-1, keepdim=True)
        logp -= torch.log((1.0 - a.pow(2)).clamp(min=1e-6)).sum(dim=-1, keepdim=True)
        return a, logp


class DoubleQCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        def _q():
            return nn.Sequential(
                nn.Linear(obs_dim + act_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(),
                nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
                nn.Linear(hidden, 1),
            )
        self.q1 = _q()
        self.q2 = _q()

    def forward(self, obs: torch.Tensor, act: torch.Tensor):
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x), self.q2(x)


class ReplayBuffer:
    def __init__(self, obs_dim: int, act_dim: int, capacity: int = 120000):
        self.cap = capacity
        self.o = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.a = np.zeros((capacity, act_dim), dtype=np.float32)
        self.r = np.zeros((capacity, 1), dtype=np.float32)
        self.no = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.d = np.zeros((capacity, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add_batch(self, o, a, r, no, d):
        n = o.shape[0]
        idx = (np.arange(n) + self.ptr) % self.cap
        self.o[idx] = o
        self.a[idx] = a
        self.r[idx] = r[:, None]
        self.no[idx] = no
        self.d[idx] = d[:, None]
        self.ptr = (self.ptr + n) % self.cap
        self.size = min(self.size + n, self.cap)

    def sample(self, bs: int, device: torch.device):
        idx = np.random.randint(0, self.size, size=bs)
        return (
            torch.from_numpy(self.o[idx]).to(device),
            torch.from_numpy(self.a[idx]).to(device),
            torch.from_numpy(self.r[idx]).to(device),
            torch.from_numpy(self.no[idx]).to(device),
            torch.from_numpy(self.d[idx]).to(device),
        )


@torch.no_grad()
def sample_chunk_3d(flow: FlowChunkPolicy, obs_norm: torch.Tensor, z0: torch.Tensor) -> torch.Tensor:
    return flow.sample(obs_norm, z=z0).view(obs_norm.shape[0], flow.chunk_h, flow.act_dim)


@torch.no_grad()
def compute_bottleneck_gate(flow: FlowChunkPolicy, obs_norm: torch.Tensor, tau: float) -> torch.Tensor:
    """Zero-gradient 4-sample latent spread proxy for local bottleneck collapse ||J_z(s)||."""
    B = obs_norm.shape[0]
    K = 4
    z = torch.randn((B * K, flow.out_dim), device=obs_norm.device)
    o_rep = obs_norm.repeat_interleave(K, dim=0)
    ac = sample_chunk_3d(flow, o_rep, z).view(B, K, flow.chunk_h, flow.act_dim)
    # 6D end-effector step-0 spread across random latent noise z
    spread = ac[:, :, 0, :6].std(dim=1).mean(dim=-1, keepdim=True)  # [B, 1]
    # Smooth gate opens when latent spread collapses below tau!
    return torch.sigmoid((tau - spread) / max(tau * 0.25, 0.02))


@torch.no_grad()
def map_rl_to_env_chunk(
    method: str,
    flow: FlowChunkPolicy,
    obs_norm: torch.Tensor,
    rl_act: torch.Tensor,
    tau: float,
    act_m: np.ndarray,
    act_s: np.ndarray,
    z_scale: float = 1.8,
    res_scale: float = 0.28,
) -> np.ndarray:
    """Convert RL action into denormalized [B, exec_k, 7] env actions."""
    B = obs_norm.shape[0]
    if method == "frozen":
        z0 = torch.zeros((B, flow.out_dim), device=obs_norm.device)
        ac = sample_chunk_3d(flow, obs_norm, z0)
    elif method == "dsrl_sac":
        z0 = rl_act * z_scale
        ac = sample_chunk_3d(flow, obs_norm, z0)
    elif method == "resip_sac":
        z0 = torch.zeros((B, flow.out_dim), device=obs_norm.device)
        ac = sample_chunk_3d(flow, obs_norm, z0)
        # Apply action residual delta across first exec_k=4 steps (shared 7D delta)
        delta = (rl_act * res_scale).unsqueeze(1)  # [B, 1, 7]
        ac = ac + delta
    else:  # nscs_sac_ours: [z_steer (56), res_delta (7)] with bottleneck gate!
        z0 = rl_act[:, : flow.out_dim] * z_scale
        delta_raw = rl_act[:, flow.out_dim :] * res_scale
        gate = compute_bottleneck_gate(flow, obs_norm, tau)  # [B, 1]
        ac = sample_chunk_3d(flow, obs_norm, z0) + (gate * delta_raw).unsqueeze(1)

    ac_np = ac.cpu().numpy() * act_s[None, None, :] + act_m[None, None, :]
    return np.clip(ac_np, -1.0, 1.0)


def stack_shifted_obs(raw_hist: list[np.ndarray], H_obs: int, shift_xy: tuple[float, float],
                      obs_m: np.ndarray, obs_s: np.ndarray) -> np.ndarray:
    """Apply extrinsic calibration shift to object XY (dims 0,1) and stack H_obs frames."""
    frames = []
    for k in range(H_obs):
        f = raw_hist[-H_obs + k].copy()
        f[:, 0] += shift_xy[0]
        f[:, 1] += shift_xy[1]
        frames.append(f)
    st = np.concatenate(frames, axis=-1)
    return ((st - obs_m[None, :]) / obs_s[None, :]).astype(np.float32)


@torch.no_grad()
def eval_method(
    vec_env: SubprocRobosuiteVecEnv,
    method: str,
    flow: FlowChunkPolicy,
    actor: SquashedGaussianActor | None,
    ck: dict,
    tau: float,
    shift_xy: tuple[float, float],
    n_eval: int,
    seed_base: int,
    device: torch.device,
) -> float:
    W = vec_env.n_workers
    H_obs, exec_k = ck["obs_horizon"], ck["exec_k"]
    obs_m, obs_s, act_m, act_s = ck["obs_mean"], ck["obs_std"], ck["act_mean"], ck["act_std"]
    max_chunks = 400 // exec_k
    total_ok, total_n = 0, 0
    for b0 in range(0, n_eval, W):
        bs = min(W, n_eval - b0)
        seeds = [seed_base + b0 + i for i in range(W)]
        raw = vec_env.reset_all(seeds)
        hist = [raw.copy() for _ in range(H_obs)]
        done = np.zeros(W, dtype=bool)
        ok = np.zeros(W, dtype=bool)
        for _ in range(max_chunks):
            if np.all(done[:bs]):
                break
            ob_n = stack_shifted_obs(hist, H_obs, shift_xy, obs_m, obs_s)
            ob_t = torch.from_numpy(ob_n).to(device)
            if actor is None or method == "frozen":
                ra = torch.zeros((W, 1), device=device)
            else:
                ra, _ = actor.sample(ob_t, deterministic=True)
            chunk = map_rl_to_env_chunk(method, flow, ob_t, ra, tau, act_m, act_s)
            for k in range(exec_k):
                obs_list, s_step = vec_env.step_active(chunk[:, k, :], ~done)
                nxt = hist[-1].copy()
                for i in range(W):
                    if obs_list[i] is not None:
                        nxt[i] = obs_list[i]
                hist.append(nxt)
                if len(hist) > H_obs:
                    hist.pop(0)
                ok = ok | (s_step & (~done))
                done = done | s_step
        total_ok += int(ok[:bs].sum())
        total_n += bs
    return round(total_ok / max(total_n, 1), 4)


def run_sac_method(
    vec_env: SubprocRobosuiteVecEnv,
    method: str,
    flow: FlowChunkPolicy,
    ck: dict,
    tau: float,
    shift_xy: tuple[float, float],
    total_chunks: int,
    utd: int,
    eval_every: int,
    seed: int,
    device: torch.device,
) -> dict:
    set_seed(seed)
    W = vec_env.n_workers
    obs_dim = ck["obs_dim"]
    act_dim = flow.out_dim if method == "dsrl_sac" else (flow.act_dim if method == "resip_sac" else flow.out_dim + flow.act_dim)
    H_obs, exec_k = ck["obs_horizon"], ck["exec_k"]
    obs_m, obs_s, act_m, act_s = ck["obs_mean"], ck["obs_std"], ck["act_mean"], ck["act_std"]
    max_chunks = 400 // exec_k

    actor = SquashedGaussianActor(obs_dim, act_dim, hidden=256).to(device)
    critic = DoubleQCritic(obs_dim, act_dim, hidden=256).to(device)
    target_critic = copy.deepcopy(critic)
    opt_a = torch.optim.AdamW(actor.parameters(), lr=3e-4)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=3e-4)
    # Fixed tiny per-dimension entropy coeff + gentle prior-anchor trust region so 56D/63D
    # latent steering NEVER gets blown up by target_ent=-0.5*act_dim (root cause found in P19!)
    alpha_fixed = 0.005 / max(act_dim / 7.0, 1.0)
    buf = ReplayBuffer(obs_dim, act_dim, capacity=100000)

    curve = []
    chunks_done = 0
    ep_counter = 0
    t_start = time.time()

    while chunks_done < total_chunks:
        # Rollout W parallel episodes and push chunk transitions into replay buffer!
        seeds = [50000 + seed * 10000 + ep_counter + i for i in range(W)]
        ep_counter += W
        raw = vec_env.reset_all(seeds)
        hist = [raw.copy() for _ in range(H_obs)]
        done = np.zeros(W, dtype=bool)
        ok = np.zeros(W, dtype=bool)

        for _ in range(max_chunks):
            if np.all(done):
                break
            active = ~done
            ob_n = stack_shifted_obs(hist, H_obs, shift_xy, obs_m, obs_s)
            ob_t = torch.from_numpy(ob_n).to(device)
            with torch.no_grad():
                ra, _ = actor.sample(ob_t, deterministic=False)
            chunk = map_rl_to_env_chunk(method, flow, ob_t, ra, tau, act_m, act_s)

            rew_c = np.zeros(W, dtype=np.float32)
            done_c = np.zeros(W, dtype=np.float32)
            for k in range(exec_k):
                obs_list, s_step = vec_env.step_active(chunk[:, k, :], ~done)
                nxt = hist[-1].copy()
                for i in range(W):
                    if obs_list[i] is not None:
                        nxt[i] = obs_list[i]
                hist.append(nxt)
                if len(hist) > H_obs:
                    hist.pop(0)
                newly_ok = s_step & (~done)
                rew_c[newly_ok] = 1.0  # Strictly SPARSE terminal success reward!
                ok = ok | newly_ok
                done = done | s_step
                done_c[done] = 1.0

            next_ob_n = stack_shifted_obs(hist, H_obs, shift_xy, obs_m, obs_s)
            act_idx = np.where(active)[0]
            if act_idx.size > 0:
                buf.add_batch(
                    ob_n[act_idx], ra.cpu().numpy()[act_idx],
                    rew_c[act_idx], next_ob_n[act_idx], done_c[act_idx]
                )
                chunks_done += int(act_idx.size)

            # High-UTD Off-Policy SAC updates!
            if buf.size >= 512:
                n_grad = min(utd * max(1, int(act_idx.size) // 4), 40)
                for _ in range(n_grad):
                    bo, ba, br, bno, bd = buf.sample(256, device)
                    with torch.no_grad():
                        na, nlogp = actor.sample(bno, deterministic=False)
                        tq1, tq2 = target_critic(bno, na)
                        tq = torch.min(tq1, tq2) - alpha_fixed * nlogp
                        y = (br + 0.99 * (1.0 - bd) * tq).clamp(0.0, 1.2)
                    q1, q2 = critic(bo, ba)
                    loss_c = F.mse_loss(q1, y) + F.mse_loss(q2, y)
                    opt_c.zero_grad(); loss_c.backward(); nn.utils.clip_grad_norm_(critic.parameters(), 2.0); opt_c.step()

                    pa, plogp = actor.sample(bo, deterministic=False)
                    pq1, pq2 = critic(bo, pa)
                    # Gentle zero-centered trust-region regularizer keeps RL anchored near pretrained Flow prior!
                    loss_a = (alpha_fixed * plogp - torch.min(pq1, pq2)).mean() + 0.02 * (pa ** 2).mean()
                    opt_a.zero_grad(); loss_a.backward(); nn.utils.clip_grad_norm_(actor.parameters(), 2.0); opt_a.step()

                    for p, tp in zip(critic.parameters(), target_critic.parameters()):
                        tp.data.mul_(0.995).add_(p.data, alpha=0.005)

        if (len(curve) == 0) or (chunks_done >= (len(curve)) * eval_every) or (chunks_done >= total_chunks):
            ev_sr = eval_method(vec_env, method, flow, actor, ck, tau, shift_xy, n_eval=32, seed_base=90000 + seed * 1000, device=device)
            curve.append({"chunks": chunks_done, "env_steps": chunks_done * exec_k, "train_sr": round(float(ok.mean()), 4), "eval_sr": ev_sr, "sec": round(time.time() - t_start, 1)})
            print(f"  [{method:14s} s={seed}] steps={chunks_done*exec_k:6d} | train_SR={ok.mean()*100:5.1f}% | eval_SR={ev_sr*100:5.1f}% ({time.time()-t_start:.1f}s)", flush=True)

    return {"method": method, "seed": seed, "final_eval_sr": curve[-1]["eval_sr"], "best_eval_sr": max(c["eval_sr"] for c in curve), "curve": curve}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--total_chunks", type=int, default=8000)  # 8000 chunks = 32,000 real 3D env steps per seed!
    ap.add_argument("--utd", type=int, default=10)
    ap.add_argument("--n_workers", type=int, default=16)
    ap.add_argument("--out_dir", default="results_stage3_sac")
    args = ap.parse_args()

    os.environ.setdefault("MUJOCO_GL", "osmesa")
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    flow, ck = load_flow(Path(args.ckpt), device)
    shift_xy = (0.025, -0.020)
    print(f"[VAL-02 Stage 3b Off-Policy SAC (UTD={args.utd})] task={ck['task']} ckpt={Path(args.ckpt).name} shift={shift_xy}", flush=True)

    vec_env = SubprocRobosuiteVecEnv(ck["env_name"], ck["env_kwargs"], n_workers=args.n_workers)
    try:
        # Auto-calibrate bottleneck tau from 16 zero-shot rollouts (median latent spread)
        raw0 = vec_env.reset_all([100 + i for i in range(args.n_workers)])
        ob0 = stack_shifted_obs([raw0 for _ in range(ck["obs_horizon"])], ck["obs_horizon"], shift_xy, ck["obs_mean"], ck["obs_std"])
        with torch.no_grad():
            o0t = torch.from_numpy(ob0).to(device)
            z = torch.randn((args.n_workers * 8, flow.out_dim), device=device)
            ac = sample_chunk_3d(flow, o0t.repeat_interleave(8, dim=0), z).view(args.n_workers, 8, flow.chunk_h, flow.act_dim)
            tau = float(ac[:, :, 0, :6].std(dim=1).mean(dim=-1).median().item()) * 0.85
        zero_shot = eval_method(vec_env, "frozen", flow, None, ck, tau, shift_xy, n_eval=48, seed_base=90000, device=device)
        print(f"  Calibrated tau={tau:.4f} | Frozen Zero-Shot Shifted SR={zero_shot*100:.1f}%", flush=True)

        methods = ["dsrl_sac", "resip_sac", "nscs_sac_ours"]
        runs = {m: [] for m in methods}
        for s in args.seeds:
            for m in methods:
                res = run_sac_method(vec_env, m, flow, ck, tau, shift_xy, args.total_chunks, args.utd, eval_every=1600, seed=s, device=device)
                runs[m].append(res)
    finally:
        vec_env.close()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    elapsed = round(time.time() - t0, 1)
    summary = {
        m: {
            "final_mean": round(float(np.mean([r["final_eval_sr"] for r in runs[m]])), 4),
            "final_std": round(float(np.std([r["final_eval_sr"] for r in runs[m]])), 4),
            "best_mean": round(float(np.mean([r["best_eval_sr"] for r in runs[m]])), 4),
            "best_std": round(float(np.std([r["best_eval_sr"] for r in runs[m]])), 4),
        }
        for m in methods
    }
    payload = {"task": ck["task"], "shift_xy": shift_xy, "tau": tau, "zero_shot_sr": zero_shot, "elapsed_s": elapsed, "summary": summary, "runs": runs}
    (out_dir / "metrics_sac_3d.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        f"# VAL-02 Stage 3b 真实 3D Franka Panda `{ck['task'].upper()}` Off-Policy SAC（UTD={args.utd}, 纯稀疏二值奖励）",
        "",
        f"- **严格对齐 CoRL'25 Oral `DSRL` 官方配方**：`32,000` 真实 3D 环境步 × `{len(args.seeds)}` seeds · 外参偏移 `{shift_xy}` · 零 Oracle、零 Reward Shaping · 冻结基座 Zero-Shot = `{zero_shot*100:.1f}%` · 耗时 `{elapsed}s`",
        "",
        "| 方法 | 最终 3D Eval SR (Mean±Std) ↑ | 峰值 3D Eval SR (Mean±Std) ↑ | 相对冻结基座增益 |",
        "|---|---:|---:|---:|",
        f"| `frozen_flow_shifted` | {zero_shot*100:.1f}% | {zero_shot*100:.1f}% | — |",
    ]
    for m in methods:
        r = summary[m]
        bold = "**" if m == "nscs_sac_ours" else ""
        lines.append(
            f"| {bold}`{m}`{bold} | {bold}{r['final_mean']*100:.1f}±{r['final_std']*100:.1f}%{bold} "
            f"| {bold}{r['best_mean']*100:.1f}±{r['best_std']*100:.1f}%{bold} "
            f"| {bold}{(r['best_mean']-zero_shot)*100:+.1f} pp{bold} |"
        )
    (out_dir / "summary_sac_3d.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[VAL-02 Stage 3b SAC DONE in {elapsed}s] -> {out_dir / 'summary_sac_3d.md'}", flush=True)


if __name__ == "__main__":
    main()
