#!/usr/bin/env python3
"""
VAL-02 Stage 3: Real 3D MuJoCo 7-DoF Franka Panda (RoboMimic Square & Can)
Bottleneck Null-Space Collapse Spectrum J_z(s) & Real 3D Online RL (DSRL vs ResiP vs NSCS-RL)
=============================================================================================
直接加载 VAL-01 Stage 3 训好的标准高精度 3D OT Flow Matching Chunk Policy：
  Part A: 沿真实 3D MuJoCo 成功轨迹，按客观物理相位（Approach / Grasp / Transport / Peg-Insertion Bottleneck）
          精确计算潜-动雅可比 J_z(s) = ∂G_θ(z; s)/∂z ∈ R^{7 x 56} 的全相位奇异值谱、
          平移(XY vs Z)/旋转(RPY)/夹爪可控能及各向异性反转！
  Part B: 在真实 3D NutAssemblySquare 施加真机常见微小外参标定偏移（如 +1.8cm 水平标定误差），
          使用 16 进程并行真实 3D MuJoCo + 零 Oracle 纯稀疏成功奖励（env._check_success()），
          同台对比 Frozen Flow / DSRL (CoRL'25 Oral) / Action-Residual RL (ResiP) / NSCS-RL (Ours)！
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.robomimic_vec_env import SubprocRobosuiteVecEnv, extract_live_obs
try:
    from exp01.run_stage3_robomimic_3d import FlowChunkPolicy, set_seed
except ImportError:
    from exp01_restoring_field_blindspot.run_stage3_robomimic_3d import FlowChunkPolicy, set_seed


def load_pretrained_flow(ckpt_path: Path, device: torch.device) -> Tuple[FlowChunkPolicy, Dict]:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = FlowChunkPolicy(
        obs_dim=ck["obs_dim"],
        act_dim=ck["act_dim"],
        chunk_h=ck["chunk_h"],
        hidden=512,
        n_blocks=4,
        n_steps=10,
    ).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ck


# ---------------------------------------------------------------------------
# Part A: 真实 3D 7-DoF Franka Panda 全相位 J_z(s) 奇异值坍缩谱
# ---------------------------------------------------------------------------
def measure_real_3d_jacobian_spectrum(
    ckpt_path: Path,
    n_rollouts: int = 24,
    max_steps: int = 400,
    device: torch.device = torch.device("cuda"),
    robosuite_deps: str = "/home/zhaobo/qll_auto_research/robosuite_deps",
) -> Dict:
    os.environ.setdefault("MUJOCO_GL", "egl")
    if robosuite_deps not in sys.path:
        sys.path.insert(0, robosuite_deps)
    import robosuite

    model, ck = load_pretrained_flow(ckpt_path, device)
    task = ck["task"]
    H_obs = ck["obs_horizon"]
    exec_k = ck["exec_k"]
    obs_m = torch.from_numpy(ck["obs_mean"]).to(device)
    obs_s = torch.from_numpy(ck["obs_std"]).to(device)
    act_m = ck["act_mean"]
    act_s = ck["act_std"]

    kw = dict(ck["env_kwargs"])
    kw.update(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, hard_reset=False)
    env = robosuite.make(ck["env_name"], **kw)

    # 获取方柱或目标槽物理参考位置
    peg_xy = None
    if task == "square":
        try:
            pid = env.sim.model.body_name2id("peg1")
            peg_xy = env.sim.data.body_xpos[pid][:2].copy()
        except Exception:
            peg_xy = np.array([0.23, 0.10], dtype=np.float32)

    phase_obs: Dict[str, List[np.ndarray]] = {
        "phase1_free_approach": [],
        "phase2_grasp_bottleneck": [],
        "phase3_free_transport": [],
        "phase4_insert_or_place_bottleneck": [],
    }
    g = torch.Generator(device=device).manual_seed(2026)
    n_suc = 0

    try:
        for ep in range(n_rollouts):
            np.random.seed(5000 + ep)
            obs_dict = env.reset()
            if task == "square":
                try:
                    peg_xy = env.sim.data.body_xpos[env.sim.model.body_name2id("peg1")][:2].copy()
                except Exception:
                    pass
            raw = extract_live_obs(obs_dict)
            init_obj_z = float(raw[2])
            hist = [raw.copy() for _ in range(H_obs)]
            chunk_buf = None
            ep_records = []
            ep_ok = False

            for t in range(max_steps):
                stacked = np.concatenate(hist, axis=-1) if H_obs > 1 else hist[-1]
                obs_n = ((torch.from_numpy(stacked).to(device) - obs_m) / obs_s).unsqueeze(0)
                if t % exec_k == 0 or chunk_buf is None:
                    with torch.no_grad():
                        z = torch.randn(1, model.out_dim, device=device, generator=g)
                        chunk_buf = model.sample(obs_n, z=z).view(model.chunk_h, model.act_dim).cpu().numpy()
                act_phys = np.clip(chunk_buf[t % exec_k] * act_s + act_m, -1.0, 1.0)

                # 客观物理相位标注
                obj_pos = raw[:3]
                eef_pos = obs_dict["robot0_eef_pos"]
                d_eef_obj = float(np.linalg.norm(eef_pos - obj_pos))
                lifted = float(obj_pos[2] - init_obj_z) > 0.045
                if task == "square":
                    d_peg_xy = float(np.linalg.norm(obj_pos[:2] - peg_xy))
                    if not lifted and d_eef_obj > 0.07:
                        ph = "phase1_free_approach"
                    elif not lifted:
                        ph = "phase2_grasp_bottleneck"
                    elif d_peg_xy > 0.055:
                        ph = "phase3_free_transport"
                    else:
                        ph = "phase4_insert_or_place_bottleneck"
                else:
                    # PickPlaceCan: 原箱在 y<0，目标槽在 y>0.05
                    if not lifted and d_eef_obj > 0.075:
                        ph = "phase1_free_approach"
                    elif not lifted:
                        ph = "phase2_grasp_bottleneck"
                    elif obj_pos[1] < 0.08:
                        ph = "phase3_free_transport"
                    else:
                        ph = "phase4_insert_or_place_bottleneck"
                ep_records.append((ph, obs_n.squeeze(0).cpu().numpy()))

                obs_dict, _, _, _ = env.step(act_phys)
                raw = extract_live_obs(obs_dict)
                hist = (hist[1:] + [raw]) if H_obs > 1 else [raw]
                if env._check_success():
                    ep_ok = True
                    break
            if ep_ok:
                n_suc += 1
                for ph, on in ep_records:
                    phase_obs[ph].append(on)
    finally:
        env.close()

    print(f"[{task.upper()} Part A] Collected {n_suc}/{n_rollouts} successful 3D trajectories!", flush=True)
    phase_summary = {}
    rng = np.random.default_rng(123)

    for ph, obs_list in phase_obs.items():
        if len(obs_list) == 0:
            phase_summary[ph] = {"n_states": 0}
            continue
        k_sample = min(24, len(obs_list))
        sel = rng.choice(len(obs_list), size=k_sample, replace=False)
        eranks, c_xy, c_z, c_rot, c_grip, s_xy, s_z, s_rot, cond_xy_z, ratio_max_min = (
            [], [], [], [], [], [], [], [], [], []
        )
        for idx in sel:
            o_vec = torch.from_numpy(obs_list[idx]).to(device).unsqueeze(0)
            # 1) M=32 并行采样输出标准差（物理动作空间尺度）
            with torch.no_grad():
                zs = torch.randn(32, model.out_dim, device=device, generator=g)
                a0_n = model.sample(o_vec.expand(32, -1), z=zs).view(32, model.chunk_h, model.act_dim)[:, 0, :]
                a0_p = a0_n * torch.from_numpy(act_s).to(device)
                sd = a0_p.std(dim=0)
                s_xy.append(float(sd[:2].mean().item()))
                s_z.append(float(sd[2].item()))
                s_rot.append(float(sd[3:6].mean().item()))

            # 2) 精确解析雅可比 J_z(s) = ∂a0_phys / ∂z ∈ R^{7 x 56} (4 probes/state)
            z_probes = torch.randn(4, model.out_dim, device=device, generator=g)
            act_s_t = torch.from_numpy(act_s).to(device)
            for m in range(4):
                zm = z_probes[m : m + 1].detach().clone().requires_grad_(True)
                out7 = model.sample(o_vec, z=zm).view(model.chunk_h, model.act_dim)[0] * act_s_t
                rows = [torch.autograd.grad(out7[d], zm, retain_graph=(d < 6))[0].squeeze(0) for d in range(7)]
                J = torch.stack(rows, dim=0)  # (7, 56)
                J6 = J[:6]
                sv = torch.linalg.svdvals(J6)
                p = (sv ** 2) / (torch.sum(sv ** 2) + 1e-12)
                eranks.append(float(torch.exp(-torch.sum(p * torch.log(p + 1e-12))).item()))
                ratio_max_min.append(float((sv[0] / sv[-1].clamp(min=1e-6)).item()))

                n_xy = 0.5 * (torch.norm(J[0]).item() + torch.norm(J[1]).item())
                n_z = torch.norm(J[2]).item()
                n_rot = (torch.norm(J[3]).item() + torch.norm(J[4]).item() + torch.norm(J[5]).item()) / 3.0
                n_gr = torch.norm(J[6]).item()
                c_xy.append(n_xy)
                c_z.append(n_z)
                c_rot.append(n_rot)
                c_grip.append(n_gr)
                cond_xy_z.append(n_z / max(n_xy, 1e-6))

        phase_summary[ph] = {
            "n_states_total": len(obs_list),
            "erank_6d": float(np.mean(eranks)),
            "sv_max_over_min": float(np.mean(ratio_max_min)),
            "ctrl_xy": float(np.mean(c_xy)),
            "ctrl_z": float(np.mean(c_z)),
            "ctrl_rot": float(np.mean(c_rot)),
            "ctrl_grip": float(np.mean(c_grip)),
            "aniso_z_over_xy": float(np.mean(cond_xy_z)),
            "std_xy": float(np.mean(s_xy)),
            "std_z": float(np.mean(s_z)),
            "std_rot": float(np.mean(s_rot)),
        }
    return {
        "task": task,
        "nominal_success_rate": float(n_suc / n_rollouts),
        "phases": phase_summary,
    }


# ---------------------------------------------------------------------------
# Part B: 真实 3D 零空间投影算子 + 无 Oracle 在线 PPO (DSRL vs ResiP vs NSCS-RL)
# ---------------------------------------------------------------------------
@torch.no_grad()
def auto_calibrate_tau_3d(model: FlowChunkPolicy, sample_obs: torch.Tensor, device: torch.device) -> float:
    B = min(128, sample_obs.shape[0])
    obs = sample_obs[:B]
    M = 16
    g = torch.Generator(device=device).manual_seed(77)
    zs = torch.randn(B * M, model.out_dim, device=device, generator=g)
    sub = model.sample(obs.unsqueeze(1).expand(B, M, -1).reshape(B * M, -1), z=zs)
    sp = sub.view(B, M, model.chunk_h, model.act_dim)[:, :, :2, :6].mean(dim=2)  # (B, M, 6)
    c = sp - sp.mean(dim=1, keepdim=True)
    cov = torch.bmm(c.transpose(1, 2), c) / (M - 1)
    ev = torch.linalg.eigvalsh(cov).clamp(min=1e-10)
    med_max = float(torch.median(torch.sqrt(ev[:, -1])).item())
    q20_min = float(torch.quantile(torch.sqrt(ev[:, 0]), 0.20).item())
    return float((med_max * q20_min) ** 0.5)


@torch.no_grad()
def compute_spatial_null_projector_6d(
    model: FlowChunkPolicy,
    obs_n: torch.Tensor,
    tau_collapse: float,
    m_probes: int = 12,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    B = obs_n.shape[0]
    zs = torch.randn(B * m_probes, model.out_dim, device=obs_n.device, generator=generator)
    sub = model.sample(obs_n.unsqueeze(1).expand(B, m_probes, -1).reshape(B * m_probes, -1), z=zs)
    sp = sub.view(B, m_probes, model.chunk_h, model.act_dim)[:, :, :2, :6].mean(dim=2)  # (B, M, 6)
    c = sp - sp.mean(dim=1, keepdim=True)
    cov = torch.bmm(c.transpose(1, 2), c) / max(m_probes - 1, 1)
    evals, evecs = torch.linalg.eigh(cov)
    sig2 = evals.clamp(min=0.0)
    tau2 = tau_collapse ** 2
    gate = (tau2 ** 3) / (sig2 ** 3 + tau2 ** 3)  # (B, 6)
    return torch.bmm(evecs * gate.unsqueeze(1), evecs.transpose(1, 2))  # (B, 6, 6)


class ActorCritic3D(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256, init_log_std: float = -0.8):
        super().__init__()
        self.actor_mean = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.Tanh(),
            nn.Linear(hidden, act_dim),
        )
        nn.init.zeros_(self.actor_mean[-1].weight)
        nn.init.zeros_(self.actor_mean[-1].bias)
        self.log_std = nn.Parameter(torch.full((act_dim,), init_log_std))
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def dist(self, obs: torch.Tensor):
        m = self.actor_mean(obs)
        s = torch.exp(self.log_std.clamp(-2.5, 0.3)).expand_as(m)
        return torch.distributions.Normal(m, s)

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)


def run_real_3d_online_rl(
    ckpt_path: Path,
    obs_shift_xy: Tuple[float, float] = (0.025, -0.020),
    n_iters: int = 25,
    n_workers: int = 16,
    n_eval: int = 32,
    seed: int = 0,
    device: torch.device = torch.device("cuda"),
) -> Dict:
    """
    在真实 3D MuJoCo NutAssemblySquare 上施加真机外参标定偏移 obs_shift_xy（平移物体观测坐标，
    不改真实物理，等价于相机手眼标定偏移 2.5cm），以纯稀疏任务成功奖励 (+10) 跑真实 3D 在线 PPO！
    """
    model, ck = load_pretrained_flow(ckpt_path, device)
    obs_m = torch.from_numpy(ck["obs_mean"]).to(device)
    obs_s = torch.from_numpy(ck["obs_std"]).to(device)
    act_m = ck["act_mean"]
    act_s = ck["act_std"]
    H_obs = ck["obs_horizon"]
    exec_k = ck["exec_k"]
    chunk_h = ck["chunk_h"]
    obs_dim = ck["obs_dim"]
    max_steps = 360

    def shift_raw(raw_arr: np.ndarray) -> np.ndarray:
        out = raw_arr.copy()
        # 偏移物体 XY 观测与相对末端 XY 观测（模拟真实相机手眼外参标定漂移！）
        out[..., 0] += obs_shift_xy[0]
        out[..., 1] += obs_shift_xy[1]
        out[..., 7] += obs_shift_xy[0]
        out[..., 8] += obs_shift_xy[1]
        return out

    vec_env = SubprocRobosuiteVecEnv(ck["env_name"], ck["env_kwargs"], n_workers=n_workers)
    results = {"obs_shift_xy": list(obs_shift_xy), "methods": {}}

    try:
        # 先自动校准 tau_auto (使用真实 3D 观测抽样)
        raw0 = vec_env.reset_all([100 + i for i in range(n_workers)])
        st0 = np.concatenate([raw0 for _ in range(H_obs)], axis=-1) if H_obs > 1 else raw0
        o0_n = (torch.from_numpy(st0).to(device) - obs_m) / obs_s
        tau_auto = auto_calibrate_tau_3d(model, o0_n, device)
        results["tau_auto"] = tau_auto
        print(f"\n[Part B: Real 3D Online RL @ shift={obs_shift_xy}] auto tau={tau_auto:.4f}", flush=True)

        # 评估零微调基线 (Frozen Flow)
        def eval_mode(rl_mode: str, agent: ActorCritic3D | None, eval_n: int, seed_base: int, det: bool = True):
            W = n_workers
            g = torch.Generator(device=device).manual_seed(seed_base)
            n_batches = (eval_n + W - 1) // W
            suc_all = []
            trajs_store = []
            for b in range(n_batches):
                cur_n = min(W, eval_n - b * W)
                raw = shift_raw(vec_env.reset_all([seed_base + b * W + i for i in range(W)]))
                hist = [raw.copy() for _ in range(H_obs)]
                active = np.zeros(W, dtype=bool)
                active[:cur_n] = True
                succeeded = np.zeros(W, dtype=bool)
                buf_o, buf_u, buf_lp, buf_v, buf_r, buf_d, buf_m = [], [], [], [], [], [], []
                max_dec = max_steps // exec_k

                for _ in range(max_dec):
                    if not active.any():
                        break
                    stacked = np.concatenate(hist, axis=-1) if H_obs > 1 else hist[-1]
                    obs_n = (torch.from_numpy(stacked).to(device) - obs_m) / obs_s
                    cur_act_mask = active.copy()

                    with torch.no_grad():
                        if rl_mode == "frozen_flow":
                            z0 = torch.randn(W, model.out_dim, device=device, generator=g)
                            chunk_n = model.sample(obs_n, z=z0).view(W, chunk_h, 7)
                            u = lp = val = None
                        else:
                            dist = agent.dist(obs_n)
                            u = dist.mean if det else dist.sample()
                            lp = dist.log_prob(u).sum(dim=-1)
                            val = agent.value(obs_n)
                            if rl_mode == "dsrl_bounded":
                                chunk_n = model.sample(obs_n, z=torch.clamp(u, -2.5, 2.5)).view(W, chunk_h, 7)
                            elif rl_mode == "action_residual_rl":
                                z0 = torch.randn(W, model.out_dim, device=device, generator=g)
                                base_c = model.sample(obs_n, z=z0).view(W, chunk_h, 7)
                                res6 = torch.tanh(u) * 0.45
                                delta = torch.zeros_like(base_c)
                                delta[:, :, :6] = res6.unsqueeze(1)
                                chunk_n = base_c + delta
                            elif rl_mode == "nscs_rl_ours":
                                z0 = torch.randn(W, model.out_dim, device=device, generator=g)
                                base_c = model.sample(obs_n, z=z0).view(W, chunk_h, 7)
                                P_null = compute_spatial_null_projector_6d(model, obs_n, tau_collapse=tau_auto, m_probes=12, generator=g)
                                res6 = torch.tanh(u) * 0.45
                                proj6 = torch.bmm(P_null, res6.unsqueeze(-1)).squeeze(-1)
                                delta = torch.zeros_like(base_c)
                                delta[:, :, :6] = proj6.unsqueeze(1)
                                chunk_n = base_c + delta
                            else:
                                raise ValueError(rl_mode)

                    chunk_np = chunk_n.cpu().numpy()
                    step_r = np.zeros(W, dtype=np.float32)
                    step_d = np.zeros(W, dtype=np.float32)
                    for k in range(exec_k):
                        if not active.any():
                            break
                        act_phys = np.clip(chunk_np[:, k, :] * act_s + act_m, -1.0, 1.0)
                        next_obs_list, suc_step = vec_env.step_active(act_phys, active)
                        next_raw = hist[-1].copy()
                        for i in range(cur_n):
                            if active[i]:
                                if suc_step[i]:
                                    succeeded[i] = True
                                    step_r[i] += 10.0  # 纯稀疏真实成功奖励！
                                    step_d[i] = 1.0
                                    active[i] = False
                                else:
                                    next_raw[i] = shift_raw(next_obs_list[i])
                        hist = (hist[1:] + [next_raw]) if H_obs > 1 else [next_raw]

                    if not det and agent is not None:
                        buf_o.append(obs_n[:cur_n])
                        buf_u.append(u[:cur_n])
                        buf_lp.append(lp[:cur_n])
                        buf_v.append(val[:cur_n])
                        buf_r.append(torch.from_numpy(step_r[:cur_n]).to(device))
                        buf_d.append(torch.from_numpy(step_d[:cur_n]).to(device))
                        buf_m.append(torch.from_numpy(cur_act_mask[:cur_n].astype(np.float32)).to(device))

                suc_all.extend(succeeded[:cur_n].astype(np.float32).tolist())
                if not det and buf_o:
                    trajs_store.append((
                        torch.stack(buf_o), torch.stack(buf_u), torch.stack(buf_lp),
                        torch.stack(buf_v), torch.stack(buf_r), torch.stack(buf_d), torch.stack(buf_m),
                    ))
            return float(np.mean(suc_all)), trajs_store

        zero_shot_sr, _ = eval_mode("frozen_flow", None, eval_n=n_eval, seed_base=30000, det=True)
        results["frozen_flow_shifted_sr"] = zero_shot_sr
        print(f"  [frozen_flow_shifted] Zero-Shot SR = {100*zero_shot_sr:.1f}%", flush=True)

        for rl_mode in ["dsrl_bounded", "action_residual_rl", "nscs_rl_ours"]:
            set_seed(seed * 100 + abs(hash(rl_mode)) % 97)
            rl_dim = model.out_dim if rl_mode == "dsrl_bounded" else 6
            init_ls = -0.20 if rl_mode == "dsrl_bounded" else -0.80
            agent = ActorCritic3D(obs_dim, rl_dim, hidden=256, init_log_std=init_ls).to(device)
            opt = torch.optim.Adam(agent.parameters(), lr=3e-4)
            curve_it, curve_sr = [0], [zero_shot_sr]

            for it in range(1, n_iters + 1):
                tr_sr, trajs = eval_mode(rl_mode, agent, eval_n=n_workers * 2, seed_base=40000 + it * 100, det=False)
                # GAE + PPO update across collected batch trajectories
                obs_f, act_f, lp_f, adv_f, ret_f = [], [], [], [], []
                for bo, bu, blp, bv, br, bd, bm in trajs:
                    T_len, B_n = br.shape
                    adv = torch.zeros_like(br)
                    lg = torch.zeros(B_n, device=device)
                    for t in reversed(range(T_len)):
                        nv = bv[t + 1] if t + 1 < T_len else torch.zeros(B_n, device=device)
                        delta = br[t] + 0.99 * nv * (1.0 - bd[t]) - bv[t]
                        lg = delta + 0.99 * 0.95 * (1.0 - bd[t]) * lg
                        adv[t] = lg
                    ret = adv + bv
                    m = bm.reshape(-1) > 0.5
                    obs_f.append(bo.reshape(-1, obs_dim)[m])
                    act_f.append(bu.reshape(-1, rl_dim)[m])
                    lp_f.append(blp.reshape(-1)[m])
                    adv_f.append(adv.reshape(-1)[m])
                    ret_f.append(ret.reshape(-1)[m])

                f_o = torch.cat(obs_f, dim=0)
                f_a = torch.cat(act_f, dim=0)
                f_lp = torch.cat(lp_f, dim=0)
                f_adv = torch.cat(adv_f, dim=0)
                f_ret = torch.cat(ret_f, dim=0)
                f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-6)
                N_s = f_o.shape[0]
                mb = min(256, N_s)
                for _ in range(4):
                    perm = torch.randperm(N_s, device=device)
                    for st in range(0, N_s, mb):
                        idx = perm[st : st + mb]
                        dist = agent.dist(f_o[idx])
                        nlp = dist.log_prob(f_a[idx]).sum(dim=-1)
                        ratio = torch.exp((nlp - f_lp[idx]).clamp(-4.0, 4.0))
                        s1 = ratio * f_adv[idx]
                        s2 = torch.clamp(ratio, 0.8, 1.2) * f_adv[idx]
                        loss = -torch.min(s1, s2).mean() + 0.5 * F.mse_loss(agent.value(f_o[idx]), f_ret[idx]) - 0.003 * dist.entropy().sum(dim=-1).mean()
                        opt.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                        opt.step()

                if it in (5, 10, 15, 20, n_iters):
                    ev_sr, _ = eval_mode(rl_mode, agent, eval_n=n_eval, seed_base=30000, det=True)
                    curve_it.append(it)
                    curve_sr.append(ev_sr)
                    print(f"    [{rl_mode:18s} iter={it:2d}] train_SR={100*tr_sr:5.1f}% | eval_SR={100*ev_sr:5.1f}%", flush=True)

            results["methods"][rl_mode] = {
                "final_sr": curve_sr[-1],
                "best_sr": float(max(curve_sr)),
                "curve_iters": curve_it,
                "curve_sr": curve_sr,
            }
    finally:
        vec_env.close()
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpts", nargs="+", required=True)
    parser.add_argument("--run_rl_ckpt", type=str, default="")
    parser.add_argument("--rl_iters", type=int, default=25)
    parser.add_argument("--n_workers", type=int, default=16)
    parser.add_argument("--out_name", type=str, default="metrics_stage3_robomimic_3d.json")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(__file__).resolve().parent / "results_stage3"
    out_dir.mkdir(parents=True, exist_ok=True)

    output = {"part_a_spectra": {}, "part_b_online_rl": None}
    for ck_str in args.ckpts:
        p = Path(ck_str)
        spec = measure_real_3d_jacobian_spectrum(p, n_rollouts=24, device=device)
        output["part_a_spectra"][spec["task"]] = spec
        print(f"\n=== [{spec['task'].upper()}] Real 3D 7-DoF J_z(s) Collapse Spectrum (NomSR={100*spec['nominal_success_rate']:.1f}%) ===")
        print(f"  {'Phase':34s} | {'N':>4s} | {'eRank':>5s} | {'svMax/Min':>9s} | {'Ctrl_XY':>7s} | {'Ctrl_Z':>6s} | {'Ctrl_R':>6s} | {'Z/XY':>5s} | {'Std_XY':>6s} | {'Std_Z':>6s}")
        for ph, d in spec["phases"].items():
            if d.get("n_states_total", 0) == 0:
                continue
            print(
                f"  {ph:34s} | {d['n_states_total']:4d} | {d['erank_6d']:5.2f} | {d['sv_max_over_min']:9.2f} | "
                f"{d['ctrl_xy']:7.4f} | {d['ctrl_z']:6.4f} | {d['ctrl_rot']:6.4f} | {d['aniso_z_over_xy']:5.2f} | "
                f"{d['std_xy']:6.4f} | {d['std_z']:6.4f}"
            )

    if args.run_rl_ckpt:
        output["part_b_online_rl"] = run_real_3d_online_rl(
            Path(args.run_rl_ckpt), obs_shift_xy=(0.025, -0.020),
            n_iters=args.rl_iters, n_workers=args.n_workers, n_eval=32, seed=0, device=device,
        )

    output["elapsed_sec"] = round(time.time() - t0, 2)
    out_path = out_dir / args.out_name
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\n[VAL-02 Stage 3] Finished in {output['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
