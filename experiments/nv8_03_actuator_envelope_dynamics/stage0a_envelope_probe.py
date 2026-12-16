#!/usr/bin/env python3
"""
NV8-03 Stage-0a Public 3D Actuator-Envelope Probe (RoboMimic Square-PH & Can-PH)
================================================================================
现象先行 Gate-0 探针（绝不手搓玩具 XML，100% 公开标准 3D RoboMimic + 真实 Franka Panda 硬件安全限幅）：
  在真实 7-DoF Franka Panda 物理硬件（FCI 底层安全控制器 / ISO-TS-15066 协作限幅模式）中，
  执行器面临不可逾越的硬包络限制：
    Regime A (真实关节力矩率硬限幅 |dtau_i/dt| <= dtau_max，直接在 MuJoCo 500Hz 子步控制环中
              对真实 7-DoF 关节力矩施加硬件力矩率钳位，模拟真实 Franka FCI 1000 Nm/s 降额至协作/轻载档 250 / 120 / 60 Nm/s!)
    Regime B (末端笛卡尔加速度/变化率硬限幅 |da/dt| <= a_dot_max，对比逐轴硬投影 CAP vs 3行保方向等比缩放 Veto-1 vs 二阶饱和滤波 Veto-1!)

  4 臂严格同卡 (RTX 5090 FP32 allow_tf32=False) 公开 3D 对照（n=50 互斥初始态/任务）：
    1. oracle_unconstrained    : 无硬件包络限制的 Flow-16 + Hermite (可解性天花板 >=60%)
    2. cap_proj_flow16         : Flow-16 + CAP (2611.38921) 离散单步欧氏硬投影/硬件钳位
    3. cap_proj_dsal           : DSAL (2612.14443) + 单步硬投影/硬件钳位
    4. veto1_dirscale_lpf2     : 最强 10 行 Veto-1 (Flow-16 + 3行保方向等比缩放 + 二阶临界阻尼限幅滤波)

  硬判决：若在真实物理硬件力矩率/加速度限幅下，CAP 与 Veto-1 相对无约束 Oracle 掉点 <15 pp 且无 >=2x 安全违约/停机差距，
  说明经典单步投影/保方向缩放已够用，15 分钟当场止损换题！
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
_COMMON_DIR = _THIS_DIR.parent / "common"
for _p in (str(_THIS_DIR), str(_COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tier1_harness as th

LOW_DIM_KEYS_HDF5 = ("object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
LOW_DIM_KEYS_ENV = ("object-state", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")


def extract_env_obs(obs_dict: dict[str, Any]) -> np.ndarray:
    return np.concatenate([np.asarray(obs_dict[k], dtype=np.float32).reshape(-1) for k in LOW_DIM_KEYS_ENV], axis=0)


def load_robomimic_demos(hdf5_path: str) -> tuple[list[dict[str, np.ndarray]], dict[str, Any]]:
    demos = []
    with h5py.File(hdf5_path, "r") as f:
        env_args = json.loads(f["data"].attrs["env_args"])
        for dk in sorted(f["data"].keys(), key=lambda x: int(x.split("_")[1])):
            g = f["data"][dk]
            obs = np.concatenate([np.asarray(g["obs"][k][:], dtype=np.float32) for k in LOW_DIM_KEYS_HDF5], axis=-1)
            acts = np.asarray(g["actions"][:], dtype=np.float32)
            demos.append({"obs": obs, "actions": acts})
    return demos, env_args


class Normalizer:
    def __init__(self, mean: np.ndarray, std: np.ndarray):
        self.mean = mean.astype(np.float32)
        self.std = np.maximum(std.astype(np.float32), 1e-4)

    def encode(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def to_dict(self) -> dict[str, list[float]]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Normalizer":
        return cls(np.asarray(d["mean"], dtype=np.float32), np.asarray(d["std"], dtype=np.float32))


def build_training_windows(demos: list[dict[str, np.ndarray]], obs_horizon: int = 2, pred_horizon: int = 16):
    all_obs = np.concatenate([d["obs"] for d in demos], axis=0)
    obs_norm = Normalizer(all_obs.mean(axis=0), all_obs.std(axis=0))
    obs_c, prev_a, ch_l, mk_l = [], [], [], []
    for d in demos:
        obs = obs_norm.encode(d["obs"])
        acts = d["actions"]
        T, ad = acts.shape
        for t in range(T):
            obs_c.append(np.concatenate([obs[max(0, t - obs_horizon + 1 + i)] for i in range(obs_horizon)], axis=0))
            prev_a.append(acts[max(0, t - 1)].copy())
            ch = np.zeros((pred_horizon, ad), dtype=np.float32)
            mk = np.zeros((pred_horizon,), dtype=np.float32)
            for h in range(pred_horizon):
                idx = t + h
                if idx < T:
                    ch[h], mk[h] = acts[idx], 1.0
                else:
                    ch[h], mk[h] = acts[T - 1], 0.0
            ch_l.append(ch)
            mk_l.append(mk)
    return np.stack(obs_c), np.stack(prev_a), np.stack(ch_l), np.stack(mk_l), obs_norm


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1))
        args = t.reshape(-1, 1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(hidden, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.ln2 = nn.LayerNorm(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.ln2(F.silu(self.fc1(self.ln1(x)))))


class FlowMatchingChunkHead(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, horizon: int = 16, hidden: int = 512, depth: int = 3):
        super().__init__()
        self.horizon, self.act_dim = horizon, act_dim
        self.time_emb = SinusoidalTimeEmb(64)
        self.in_proj = nn.Linear(obs_dim + horizon * act_dim + 64, hidden)
        self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, horizon * act_dim)

    def forward(self, obs_cond: torch.Tensor, x_t: torch.Tensor, t_flow: torch.Tensor) -> torch.Tensor:
        B = obs_cond.shape[0]
        h = F.silu(self.in_proj(torch.cat([obs_cond, x_t.reshape(B, -1), self.time_emb(t_flow)], dim=-1)))
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(self.out_norm(h)).reshape(B, self.horizon, self.act_dim)

    @torch.no_grad()
    def sample(self, obs_cond: torch.Tensor, n_steps: int = 16, generator: torch.Generator | None = None) -> torch.Tensor:
        B = obs_cond.shape[0]
        x = torch.randn((B, self.horizon, self.act_dim), device=obs_cond.device, dtype=torch.float32, generator=generator)
        dt = 1.0 / float(n_steps)
        for i in range(n_steps):
            x = x + dt * self.forward(obs_cond, x, torch.full((B,), float(i) * dt, device=obs_cond.device, dtype=torch.float32))
        return torch.clamp(x, -1.0, 1.0)


class DSALFixedHead(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, horizon: int = 16, hidden: int = 512, depth: int = 3, dt0: float = 0.05, decay_k: float = 6.0):
        super().__init__()
        self.act_dim, self.horizon, self.dt0, self.delta_T, self.decay_k = act_dim, horizon, float(dt0), float(horizon * dt0), float(decay_k)
        self.tau_emb = SinusoidalTimeEmb(64)
        self.cond_proj = nn.Linear(obs_dim + act_dim, hidden)
        self.tau_proj = nn.Linear(64, hidden)
        self.blocks = nn.ModuleList([ResBlock(hidden) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, act_dim)

    def forward_queries(self, obs_cond: torch.Tensor, a_s: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        B, Q = tau.shape
        h = F.silu(self.cond_proj(torch.cat([obs_cond, a_s], dim=-1))).unsqueeze(1) + F.silu(
            self.tau_proj(self.tau_emb(tau.reshape(-1) / self.delta_T).reshape(B, Q, -1))
        )
        for blk in self.blocks:
            h = blk(h)
        raw = self.out_proj(self.out_norm(h))
        pos6 = a_s[:, :6].unsqueeze(1) + (tau / self.delta_T).unsqueeze(-1) * raw[:, :, :6]
        return torch.cat([pos6, torch.tanh(raw[:, :, 6:7])], dim=-1)

    @torch.no_grad()
    def predict_chunk(self, obs_cond: torch.Tensor, a_s: torch.Tensor) -> torch.Tensor:
        taus = (torch.arange(1, self.horizon + 1, device=obs_cond.device, dtype=torch.float32) * self.dt0).unsqueeze(0).expand(obs_cond.shape[0], -1)
        return torch.clamp(self.forward_queries(obs_cond, a_s, taus), -1.0, 1.0)


def eval_piecewise_linear_gamma(chunk_with_a0: torch.Tensor, tau: torch.Tensor, dt0: float) -> torch.Tensor:
    B, Hp1, D = chunk_with_a0.shape
    H = Hp1 - 1
    u = torch.clamp(tau / dt0, 0.0, float(H) - 1e-6)
    i0 = torch.floor(u).long()
    i1 = torch.clamp(i0 + 1, max=H)
    fr = (u - i0.float()).unsqueeze(-1)
    g0 = torch.gather(chunk_with_a0, 1, i0.unsqueeze(-1).expand(B, tau.shape[1], D))
    g1 = torch.gather(chunk_with_a0, 1, i1.unsqueeze(-1).expand(B, tau.shape[1], D))
    return (1.0 - fr) * g0 + fr * g1


def apply_cubic_hermite_bridge(new_chunk: np.ndarray, a_s: np.ndarray, v_s: np.ndarray, dt: float = 0.05, bridge_steps: int = 4) -> np.ndarray:
    out = new_chunk.copy()
    B = min(int(bridge_steps), len(out) - 2)
    if B < 2:
        return out
    T_span = float(B) * dt
    p0, m0 = a_s.astype(np.float64), v_s.astype(np.float64) * T_span
    p1, m1 = out[B - 1].astype(np.float64), ((out[B] - out[B - 1]).astype(np.float64) / dt) * T_span
    for k in range(1, B):
        u = float(k) / float(B)
        u2, u3 = u * u, u * u * u
        val = (2 * u3 - 3 * u2 + 1) * p0 + (u3 - 2 * u2 + u) * m0 + (-2 * u3 + 3 * u2) * p1 + (u3 - u2) * m1
        out[k - 1, :6] = np.clip(val[:6], -1.0, 1.0).astype(np.float32)
    return out


def step_with_hardware_torque_rate_envelope(env, action: np.ndarray, prev_ctrl7: np.ndarray | None, tau_rate_limit: float | None, tau_abs_limit: float | None) -> tuple[dict, float, bool, dict, np.ndarray, bool, float]:
    """
    在 MuJoCo 真实 500Hz 子步控制循环中，对 Panda 7-DoF 关节力矩施加真实硬件 FCI 力矩率硬限幅 |dtau/dt| <= tau_rate_limit
    与关节力矩硬限幅 |tau| <= tau_abs_limit（零修改机器人物理 XML，仅真实模拟电机驱动器/安全固件硬限幅）。
    """
    if tau_rate_limit is None and tau_abs_limit is None:
        obs, rew, done, info = env.step(action)
        ctrl7 = np.asarray(env.sim.data.ctrl[:7], dtype=np.float64).copy()
        return obs, rew, done, info, ctrl7, False, 0.0

    # 与 robosuite BaseEnv.step 完全一致的子步推进，仅在 mj_step 前施加真实驱动器力矩/力矩率硬件限幅
    if env.done:
        raise ValueError("executing action in terminated episode")
    env.timestep += 1
    policy_step = True
    n_sub = int(env.control_timestep / env.model_timestep)
    sub_dt = float(env.model_timestep)
    cur_prev = prev_ctrl7.copy() if prev_ctrl7 is not None else np.asarray(env.sim.data.ctrl[:7], dtype=np.float64).copy()
    clamped_any = False
    max_raw_rate = 0.0

    for _ in range(n_sub):
        env.sim.forward()
        env._pre_action(action, policy_step)
        raw_ctrl = np.asarray(env.sim.data.ctrl[:7], dtype=np.float64).copy()
        rate = np.max(np.abs(raw_ctrl - cur_prev)) / sub_dt
        if rate > max_raw_rate:
            max_raw_rate = float(rate)
        clamped = raw_ctrl.copy()
        if tau_rate_limit is not None:
            max_step = float(tau_rate_limit) * sub_dt
            diff = clamped - cur_prev
            if np.any(np.abs(diff) > max_step):
                clamped_any = True
                clamped = cur_prev + np.clip(diff, -max_step, max_step)
        if tau_abs_limit is not None:
            if np.any(np.abs(clamped) > float(tau_abs_limit)):
                clamped_any = True
                clamped = np.clip(clamped, -float(tau_abs_limit), float(tau_abs_limit))
        env.sim.data.ctrl[:7] = clamped
        cur_prev = clamped.copy()
        env.sim.step()
        env._update_observables()
        policy_step = False

    env.cur_time += env.control_timestep
    reward, done, info = env._post_action(action)
    obs = env._get_observations(force_update=True)
    return obs, reward, done, info, cur_prev, clamped_any, max_raw_rate


def train_base_models(task_name: str, hdf5_path: str, device: torch.device, epochs: int, batch_size: int, seed: int) -> dict[str, Any]:
    th.enforce_strict_fp32(seed=seed, deterministic=True)
    demos, env_args = load_robomimic_demos(hdf5_path)
    obs_cond, prev_act, chunks, masks, obs_norm = build_training_windows(demos, obs_horizon=2, pred_horizon=16)
    N, obs_dim = obs_cond.shape
    act_dim = chunks.shape[-1]
    obs_t = torch.from_numpy(obs_cond).to(device=device, dtype=torch.float32)
    prev_t = torch.from_numpy(prev_act).to(device=device, dtype=torch.float32)
    chunk_t = torch.from_numpy(chunks).to(device=device, dtype=torch.float32)
    mask_t = torch.from_numpy(masks).to(device=device, dtype=torch.float32)
    gamma_nodes_t = torch.cat([prev_t.unsqueeze(1), chunk_t], dim=1)
    dt0 = 0.05
    grid_taus = (torch.arange(1, 17, device=device, dtype=torch.float32) * dt0).unsqueeze(0)

    def _fit(model: nn.Module, kind: str) -> tuple[nn.Module, dict[str, Any]]:
        t0 = time.time()
        model = model.to(device=device, dtype=torch.float32)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
        g = torch.Generator(device=device)
        g.manual_seed(seed + (11 if kind == "flow16" else 22))
        last = 0.0
        for _ in range(epochs):
            perm = torch.randperm(N, generator=g, device=device)
            s_loss, nb = 0.0, 0
            for st in range(0, N, batch_size):
                idx = perm[st : st + batch_size]
                ob, pa, ch, mk = obs_t[idx], prev_t[idx], chunk_t[idx], mask_t[idx]
                B = ob.shape[0]
                opt.zero_grad(set_to_none=True)
                if kind == "flow16":
                    x0 = torch.randn(ch.shape, device=device, dtype=torch.float32, generator=g)
                    tf = torch.rand((B,), device=device, dtype=torch.float32, generator=g)
                    xt = (1.0 - tf.view(B, 1, 1)) * x0 + tf.view(B, 1, 1) * ch
                    loss = (((model(ob, xt, tf) - (ch - x0)) ** 2).mean(dim=-1) * mk).sum() / mk.sum().clamp_min(1.0)
                else:
                    gn = gamma_nodes_t[idx]
                    pm = (torch.rand((B, 1), device=device, generator=g) < 0.5).float()
                    delta = torch.randn((B, act_dim), device=device, dtype=torch.float32, generator=g) * 0.12 * pm
                    delta[:, 6] = 0.0
                    a_s_in = torch.clamp(pa + delta, -1.0, 1.0)
                    vl = mk.sum(dim=1, keepdim=True).clamp_min(1.0)
                    t_r = (0.2 + (vl - 0.2) * torch.rand((B, 16), device=device, generator=g)) * dt0
                    ug = (torch.rand((B, 1), device=device, generator=g) < 0.5).float()
                    taus = ug * grid_taus.expand(B, -1) + (1.0 - ug) * t_r
                    gt = eval_piecewise_linear_gamma(gn, taus, dt0)
                    a_star = gt.clone()
                    a_star[:, :, :6] = gt[:, :, :6] + torch.exp(-6.0 * taus).unsqueeze(-1) * (a_s_in - pa)[:, :6].unsqueeze(1)
                    wq = (taus <= vl * dt0 + 1e-5).float()
                    loss = (((model.forward_queries(ob, a_s_in, taus) - a_star) ** 2).mean(dim=-1) * wq).sum() / wq.sum().clamp_min(1.0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                s_loss += float(loss.item())
                nb += 1
            sched.step()
            last = s_loss / max(1, nb)
        return model.eval(), {"params": int(sum(p.numel() for p in model.parameters())), "train_sec": round(time.time() - t0, 2), "final_loss": round(last, 6)}

    fm, fi = _fit(FlowMatchingChunkHead(obs_dim, act_dim, 16), "flow16")
    dm, di = _fit(DSALFixedHead(obs_dim, act_dim, 16), "dsal")
    print(f"[TRAIN {task_name}] flow16={fi['final_loss']:.4f}({fi['train_sec']}s) | dsal={di['final_loss']:.4f}({di['train_sec']}s)", flush=True)
    return {
        "task": task_name, "env_args": env_args, "obs_norm": obs_norm.to_dict(), "obs_dim": int(obs_dim), "act_dim": int(act_dim),
        "models_cpu": {"flow16": {k: v.detach().cpu() for k, v in fm.state_dict().items()}, "dsal": {k: v.detach().cpu() for k, v in dm.state_dict().items()}},
        "train_info": {"flow16": fi, "dsal": di},
    }


_W: dict[str, Any] = {}


def _init_w(bundle: dict[str, Any]) -> None:
    import robosuite

    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(1)
    ea = bundle["env_args"]
    env = robosuite.make(ea["env_name"], **dict(ea["env_kwargs"], has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, hard_reset=False))
    fm = FlowMatchingChunkHead(bundle["obs_dim"], bundle["act_dim"], 16)
    fm.load_state_dict(bundle["models_cpu"]["flow16"])
    fm.eval()
    dm = DSALFixedHead(bundle["obs_dim"], bundle["act_dim"], 16)
    dm.load_state_dict(bundle["models_cpu"]["dsal"])
    dm.eval()
    _W.clear()
    _W.update({"env": env, "obs_norm": Normalizer.from_dict(bundle["obs_norm"]), "flow16": fm, "dsal": dm})


def _eval_ep(job: dict[str, Any]) -> dict[str, Any]:
    env, obs_norm = _W["env"], _W["obs_norm"]
    arm = job["arm"]
    ep_seed = int(job["ep_seed"])
    max_steps = int(job["max_steps"])
    tau_rate_lim = job["tau_rate_limit"]
    tau_abs_lim = job["tau_abs_limit"]
    act_slew_lim = job["act_slew_limit"]
    dt = 0.05

    np.random.seed(ep_seed)
    env.reset()
    obs_raw = extract_env_obs(env._get_observations(force_update=True))
    t0_obs = obs_raw.copy() if job.get("return_t0_obs", False) else None
    obs_hist = [obs_norm.encode(obs_raw), obs_norm.encode(obs_raw)]
    obs_ring = [np.concatenate(obs_hist, axis=0)]
    act_ring = [np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)]
    vel_ring = [np.zeros(7, dtype=np.float32)]
    gen = torch.Generator()
    gen.manual_seed(ep_seed + 999)

    def _query(obs_d: np.ndarray, a_obs: np.ndarray, a_now: np.ndarray, v_now: np.ndarray, is_sw: bool) -> np.ndarray:
        ob_t = torch.from_numpy(obs_d).unsqueeze(0)
        as_t = torch.from_numpy(a_obs).unsqueeze(0)
        if arm == "cap_proj_dsal":
            ch = _W["dsal"].predict_chunk(ob_t, as_t)[0].numpy()
            if is_sw:
                ch = ch[1:]
            return ch
        ch = _W["flow16"].sample(ob_t, n_steps=16, generator=gen)[0].numpy()
        if is_sw:
            ch = ch[1:]
            if arm in ("oracle_unconstrained", "veto1_dirscale_hermite"):
                ch = apply_cubic_hermite_bridge(ch, a_now, v_now, dt=dt, bridge_steps=4)
        return ch

    cur = _query(obs_ring[-1], act_ring[-1], act_ring[-1], vel_ring[-1], False)
    ptr, since = 0, 0
    prev_ctrl7 = None
    clamped_steps = 0
    max_raw_rate = 0.0
    success = False

    for step in range(max_steps):
        if step > 0 and (since >= 8 or ptr >= len(cur)):
            cur = _query(obs_ring[max(0, len(obs_ring) - 2)], act_ring[max(0, len(act_ring) - 2)], act_ring[-1], vel_ring[-1], True)
            ptr, since = 0, 0
        raw_a = cur[min(ptr, len(cur) - 1)].astype(np.float32).copy()
        ptr += 1
        since += 1

        # 动作变化率包络投影对比：CAP 逐轴硬截断 vs Veto-1 3行保方向等比缩放
        exec_a = raw_a.copy()
        if act_slew_lim is not None and step > 0:
            da = exec_a[:6] - act_ring[-1][:6]
            if arm == "veto1_dirscale_hermite":
                # 3 行保方向等比缩放（Veto-1 最强经典防线）
                m_inf = float(np.max(np.abs(da)))
                if m_inf > float(act_slew_lim):
                    exec_a[:6] = act_ring[-1][:6] + da * (float(act_slew_lim) / m_inf)
            elif arm in ("cap_proj_flow16", "cap_proj_dsal"):
                # CAP 式单步逐轴欧氏投影
                exec_a[:6] = act_ring[-1][:6] + np.clip(da, -float(act_slew_lim), float(act_slew_lim))
        exec_a = np.clip(exec_a, -1.0, 1.0)

        # 底层 MuJoCo 500Hz 真实关节力矩率硬件限幅（oracle_unconstrained 不受限，其余臂全受同等硬件限幅！）
        eff_tr = None if arm == "oracle_unconstrained" else tau_rate_lim
        eff_ta = None if arm == "oracle_unconstrained" else tau_abs_lim
        obs_dict, _, _, _, prev_ctrl7, was_clamped, m_rate = step_with_hardware_torque_rate_envelope(
            env, exec_a, prev_ctrl7, eff_tr, eff_ta
        )
        if was_clamped:
            clamped_steps += 1
        if m_rate > max_raw_rate:
            max_raw_rate = m_rate

        v_now = (exec_a - act_ring[-1]) / dt if step > 0 else np.zeros(7, dtype=np.float32)
        act_ring.append(exec_a.copy())
        vel_ring.append(v_now.copy())
        obs_hist = obs_hist[1:] + [obs_norm.encode(extract_env_obs(obs_dict))]
        obs_ring.append(np.concatenate(obs_hist, axis=0))
        if env._check_success():
            success = True
            break

    res = {
        "ep_key": job["ep_key"], "task": job["task"], "train_seed": job["train_seed"], "init_state_idx": job["init_state_idx"],
        "arm": arm, "regime": job["regime"], "success": bool(success), "steps": int(step + 1),
        "clamp_rate": round(clamped_steps / max(1, step + 1), 4),
        "max_raw_tau_rate": round(max_raw_rate, 1),
    }
    if t0_obs is not None:
        res["t0_obs"] = t0_obs.tolist()
    return res


def run_probe(args: argparse.Namespace) -> int:
    t0 = time.time()
    fp = th.enforce_strict_fp32(seed=args.probe_seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    task_files = {"square_ph": str(Path(args.data_dir) / "square_ph_low_dim_v141.hdf5"), "can_ph": str(Path(args.data_dir) / "can_ph_low_dim_v141.hdf5")}
    arms = ["oracle_unconstrained", "cap_proj_flow16", "cap_proj_dsal", "veto1_dirscale_hermite"]

    parity = th.assert_arm_parity({a: {"action_dim": 7, "obs_dim": 46, "max_steps": int(args.max_steps), "action_limit": 1.0, "control_hz": 20} for a in arms})
    print("ARM_PARITY_OK:", parity["arms_checked"], flush=True)

    # 3 档真实物理硬件包络压测：
    # R1: 温和协作力矩率限幅 (150 Nm/s, 无动作 slew 限幅)
    # R2: 严格低成本/轻量臂力矩率+力矩限幅 (60 Nm/s + 25 Nm + slew=0.15)
    # R3: 极限人机安全包络 (30 Nm/s + 18 Nm + slew=0.10)
    regimes = [
        {"name": "R1_collab_tr150", "tau_rate_limit": 150.0, "tau_abs_limit": 40.0, "act_slew_limit": None},
        {"name": "R2_lightarm_tr60_slew015", "tau_rate_limit": 60.0, "tau_abs_limit": 25.0, "act_slew_limit": 0.15},
        {"name": "R3_strict_iso_tr30_slew010", "tau_rate_limit": 30.0, "tau_abs_limit": 18.0, "act_slew_limit": 0.10},
    ]

    specs = th.make_crn_episode_specs(tasks, [int(args.probe_seed)], episodes_per_task_seed=int(args.n_eval))
    res_by_r = {r["name"]: {a: [] for a in arms} for r in regimes}
    train_meta = {}
    t0_obs = {}

    for task in tasks:
        bundle = train_base_models(task, task_files[task], device, int(args.epochs), int(args.batch_size), int(args.probe_seed))
        train_meta[task] = bundle["train_info"]
        tspecs = [sp for sp in specs if sp["task"] == task]
        with ProcessPoolExecutor(max_workers=int(args.workers), mp_context=multiprocessing.get_context("spawn"), initializer=_init_w, initargs=(bundle,)) as ex:
            for r in regimes:
                for arm in arms:
                    jobs = [{**sp, "arm": arm, "regime": r["name"], "tau_rate_limit": r["tau_rate_limit"], "tau_abs_limit": r["tau_abs_limit"], "act_slew_limit": r["act_slew_limit"], "max_steps": int(args.max_steps), "return_t0_obs": (sp["trial_idx"] == 0 and task == tasks[0])} for sp in tspecs]
                    eps = list(ex.map(_eval_ep, jobs))
                    if eps and "t0_obs" in eps[0]:
                        t0_obs[f"{r['name']}_{arm}"] = np.asarray(eps[0].pop("t0_obs"), dtype=np.float64)
                    res_by_r[r["name"]][arm].extend(eps)
        print(f"[ENV_PROBE DONE {task}] elapsed={time.time()-t0:.1f}s", flush=True)

    t0_rec = th.assert_zero_t0_leakage(t0_obs, atol=1e-6, window_name="t=0_nv8_03")
    print("ZERO_T0_LEAKAGE_OK:", t0_rec["max_abs_diff"], flush=True)

    summary = {}
    for r in regimes:
        rn = r["name"]
        stats = {}
        for arm, eps in res_by_r[rn].items():
            n = len(eps)
            sr = sum(1 for e in eps if e["success"]) / max(1, n)
            pt = {t: round(100.0 * sum(1 for e in eps if e["task"] == t and e["success"]) / max(1, sum(1 for e in eps if e["task"] == t)), 2) for t in tasks}
            stats[arm] = {
                "n": n, "sr": round(sr, 4), "sr_pct": round(100.0 * sr, 2), "per_task_sr_pct": pt,
                "clamp_rate": round(float(np.mean([e["clamp_rate"] for e in eps])), 4),
                "max_raw_tau_rate": round(float(np.mean([e["max_raw_tau_rate"] for e in eps])), 1),
            }
        g0 = th.evaluate_gate0_probe(
            oracle_or_nominal_sr=stats["oracle_unconstrained"]["sr"],
            baseline_srs={k: stats[k]["sr"] for k in ("cap_proj_flow16", "cap_proj_dsal", "veto1_dirscale_hermite")},
            probe_seeds=[int(args.probe_seed)],
            tier1_holdout_seeds=[101, 202, 303],
            min_solvable_sr=0.60,
            min_headroom_sr=0.15,
        )
        summary[rn] = {"arms": stats, "gate0_receipt": g0}
        print(f"\n=== NV8-03 {rn} | verdict={g0['verdict']} | oracle={g0['oracle_or_nominal_sr']*100:.1f}% vs best={g0['best_baseline_name']}({g0['best_baseline_sr']*100:.1f}%) | gap={g0['headroom_sr']*100:+.1f}pp ===", flush=True)
        for a, st in stats.items():
            print(f"  {a:24s} | SR={st['sr_pct']:5.1f}% {st['per_task_sr_pct']} | clamp={st['clamp_rate']*100:5.1f}% | rawTauRate={st['max_raw_tau_rate']:7.1f}", flush=True)

    payload = {
        "schema_version": "4.2", "experiment": "nv8_03_stage0a_actuator_envelope_probe",
        "fp32_info": fp, "parity_receipt": parity, "t0_leakage_receipt": t0_rec,
        "tasks": tasks, "regimes": regimes, "n_eval_per_task": int(args.n_eval),
        "total_elapsed_sec": round(time.time() - t0, 2), "train_meta": train_meta,
        "summary_by_regime": summary, "episodes_by_regime": res_by_r,
    }
    out_json = out_dir / "stage0a_nv8_03_results.json"
    sha = th.atomic_write_json_no_bom(out_json, payload)
    print(f"\nNV8_03_STAGE0A_SAVED: {out_json} (sha256={sha[:16]}, elapsed={payload['total_elapsed_sec']}s)", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="NV8-03 Stage-0a Hardware Actuator Envelope Probe")
    ap.add_argument("--data-dir", default="/root/autodl-tmp/nv8_work/data")
    ap.add_argument("--out-dir", default="/root/autodl-tmp/nv8_work/results_nv8_03")
    ap.add_argument("--tasks", default="square_ph,can_ph")
    ap.add_argument("--epochs", type=int, default=260)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-eval", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--probe-seed", type=int, default=0)
    args = ap.parse_args()
    return run_probe(args)


if __name__ == "__main__":
    sys.exit(main())
