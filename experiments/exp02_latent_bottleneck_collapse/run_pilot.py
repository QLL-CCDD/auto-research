#!/usr/bin/env python3
"""
VAL-02 Pilot Experiment: Bottleneck Null-Space Collapse of Latent Steering
(生成式策略潜噪声雅可比的瓶颈零空间坍缩)
==========================================================================
核心假说：
  H1 (相位依赖各向异性坍缩): 在「多模态绕障 -> 狭窄插槽瓶颈」连续任务上训练标准高精
      Flow Matching Policy G_θ(z; s)，精确计算潜-动雅可比 J_z(s) = ∂G_θ/∂z 的奇异值谱：
      从自由多模态相位进入狭窄接触瓶颈相位时，最小奇异值/横向可控能暴跌 >= 5x-10x，
      且残存方差集中在沿轨迹切向（速度方向），横向纠偏方向掉入近零空间。
  H2 (Best-of-N 与 DSRL 天花板): 在瓶颈处施加微小几何标定偏移（模拟真机外参/物体偏差）后，
      即使配备上帝视角 Oracle Verifier，Vanilla Best-of-N (N=1 -> 512) 与有界潜空间
      Steering (DSRL 上界, ||z|| <= R) 均在瓶颈处撞上低成功率天花板；若强行放开 ||z||，
      需把潜噪声推向极端 OOD 长尾，触发速度场畸变与失稳。
  H3 (NSCS 极简破局): 提出 Null-Space Complementary Steering (NSCS)，无需重训流场权重、
      无需完整反向雅可比，仅凭少量 M=16 并行样本协方差识别近零空间投影 P_⊥(s)，只在
      流场坍缩的互补零空间方向注入小幅受控纠偏残差，在自由空间自动退化为纯潜空间采样，
      大幅突破 Best-of-N 与 Bounded Latent Steering 的瓶颈天花板！
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. 环境：双模绕障 (Phase 1 自由多模态) -> 汇聚 (Phase 2) -> 狭窄插槽 (Phase 3 瓶颈)
# ---------------------------------------------------------------------------
class BimodalObstacleToSlotEnv:
    """
    2D 末端速度/增量位姿控制（动作 chunk 维数 H=4, d_a=2 => 总动作维度 D=8）。
    - 起点: x = -0.80, y ∈ [-0.08, 0.08]
    - 中央圆障碍物: center = (-0.28, 0.0), radius = 0.19 (Phase 1: 上/下 50%-50% 多模态绕行!)
    - 狭窄接触插槽: x ∈ [0.22, 0.85], 中心线 y = slot_y_offset (训练时 0.0; 测试时可偏移 δ),
      半宽 half_w = 0.058 (窄容差接触瓶颈!)
    - 专家演示特征：
      - Phase 1 (x < -0.05): 50% 走上支路 (+0.34), 50% 走下支路 (-0.34) -> 强多模态大方差
      - Phase 2 (-0.05 <= x < 0.22): 两条支路汇聚对准狭缝中心
      - Phase 3 (x >= 0.22): 紧贴狭缝中心直线推进，存在真实遥操作式速度异质性 (v ∈ [0.28, 0.56])
        -> 注意！这模拟了真实人类遥操作：切向速度有自然方差，而横向位置高度一致！
    """

    def __init__(self, dt: float = 0.06, max_steps: int = 75, device: str = "cuda"):
        self.dt = dt
        self.max_steps = max_steps
        self.device = torch.device(device)
        self.obs_center = (-0.28, 0.0)
        self.obs_radius = 0.185
        self.slot_x_start = 0.22
        self.slot_x_end = 0.85
        self.slot_half_w = 0.058
        self.goal_x = 0.78

    def expert_velocity(
        self,
        pos: torch.Tensor,
        mode: torch.Tensor,
        speed_scale: torch.Tensor,
        slot_y_offset: float = 0.0,
    ) -> torch.Tensor:
        """
        pos: (B, 2), mode: (B,) in {-1, +1}, speed_scale: (B,) in [0.7, 1.35]
        """
        x, y = pos[:, 0], pos[:, 1]
        # 期望路径中心 y_ref(x): 绕过 (-0.28, 0) 后平滑收敛至 slot_y_offset
        bump = mode * 0.34 * torch.exp(-(((x + 0.28) / 0.24) ** 2))
        y_ref = bump + slot_y_offset

        # 前瞻切线方向 + 横向恢复
        x_next = torch.clamp(x + 0.08, -0.9, 0.9)
        y_ref_next = mode * 0.34 * torch.exp(-(((x_next + 0.28) / 0.24) ** 2)) + slot_y_offset
        tx = x_next - x
        ty = y_ref_next - y_ref
        tnorm = torch.sqrt(tx ** 2 + ty ** 2 + 1e-8)
        ux, uy = tx / tnorm, ty / tnorm

        # 狭缝内横向恢复强，切向速度存在遥操作风格差异 speed_scale
        in_slot = (x >= self.slot_x_start - 0.06).float()
        base_speed = (0.42 - 0.04 * in_slot) * speed_scale
        k_lat = 2.6 + 3.2 * in_slot
        vx = base_speed * ux
        vy = base_speed * uy - k_lat * (y - y_ref)
        vel = torch.stack([vx, vy], dim=-1)
        return torch.clamp(vel, -0.85, 0.85)

    def step(
        self,
        pos: torch.Tensor,
        vel_cmd: torch.Tensor,
        slot_y_offset: float = 0.0,
        act_noise: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cmd = torch.clamp(vel_cmd, -0.85, 0.85)
        if act_noise > 0.0:
            cmd = cmd + torch.randn_like(cmd) * act_noise
        next_pos = pos + self.dt * cmd

        # 障碍物碰撞检测
        dx_o = next_pos[:, 0] - self.obs_center[0]
        dy_o = next_pos[:, 1] - self.obs_center[1]
        hit_obs = (dx_o ** 2 + dy_o ** 2) < (self.obs_radius ** 2)

        # 狭缝壁面碰撞检测 (受 slot_y_offset 影响 — 模拟标定/sim-to-real 偏移)
        in_slot = (next_pos[:, 0] >= self.slot_x_start) & (next_pos[:, 0] <= self.slot_x_end)
        hit_slot = in_slot & (torch.abs(next_pos[:, 1] - slot_y_offset) > self.slot_half_w)

        out_b = (next_pos[:, 0] < -1.0) | (next_pos[:, 0] > 1.0) | (torch.abs(next_pos[:, 1]) > 0.72)
        crashed = hit_obs | hit_slot | out_b
        reached = (
            (next_pos[:, 0] >= self.goal_x)
            & (torch.abs(next_pos[:, 1] - slot_y_offset) <= self.slot_half_w)
            & (~crashed)
        )
        return next_pos, crashed, reached

    @torch.no_grad()
    def collect_demos(self, n_traj: int = 240, chunk_h: int = 4, seed: int = 0) -> Dict[str, torch.Tensor]:
        g = torch.Generator(device=self.device)
        g.manual_seed(seed)
        obs_all, chunk_all, phase_all = [], [], []

        for i in range(n_traj):
            mode = torch.tensor([1.0 if (i % 2 == 0) else -1.0], device=self.device)
            speed_scale = 0.72 + 0.62 * torch.rand(1, device=self.device, generator=g)
            x0 = -0.82 + 0.06 * torch.rand(1, device=self.device, generator=g)
            y0 = -0.06 + 0.12 * torch.rand(1, device=self.device, generator=g)
            pos = torch.stack([x0, y0], dim=-1)

            ep_pos, ep_act = [], []
            ok = False
            for _ in range(self.max_steps):
                v = self.expert_velocity(pos, mode, speed_scale, slot_y_offset=0.0)
                v_exec = v + torch.randn(v.shape, device=self.device, generator=g) * 0.008
                ep_pos.append(pos.squeeze(0))
                ep_act.append(v.squeeze(0))
                pos, crashed, reached = self.step(pos, v_exec, slot_y_offset=0.0)
                if crashed.item():
                    break
                if reached.item():
                    ok = True
                    break
            if ok and len(ep_pos) >= chunk_h + 2:
                P = torch.stack(ep_pos)  # (L, 2)
                A = torch.stack(ep_act)  # (L, 2)
                L = P.shape[0]
                for t in range(L):
                    idxs = [min(t + h, L - 1) for h in range(chunk_h)]
                    obs_all.append(P[t])
                    chunk_all.append(A[idxs].reshape(-1))  # (2*H,)
                    px = P[t, 0].item()
                    ph = 0 if px < -0.08 else (1 if px < self.slot_x_start else 2)
                    phase_all.append(ph)

        return {
            "obs": torch.stack(obs_all),            # (N, 2)
            "actions": torch.stack(chunk_all),      # (N, 2*H)
            "phases": torch.tensor(phase_all, dtype=torch.long, device=self.device),
        }


# ---------------------------------------------------------------------------
# 2. 标准高精度 OT Conditional Flow Matching Action-Chunk Policy
# ---------------------------------------------------------------------------
class FlowChunkPolicy(nn.Module):
    def __init__(self, obs_dim: int = 2, act_dim: int = 8, hidden: int = 256, n_steps: int = 10):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.n_steps = n_steps
        self.time_mlp = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64))
        self.obs_mlp = nn.Sequential(nn.Linear(obs_dim, 64), nn.SiLU(), nn.Linear(64, 64))
        self.net = nn.Sequential(
            nn.Linear(act_dim + 128, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, act_dim),
        )

    def velocity(self, x_t: torch.Tensor, t: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        h_t = self.time_mlp(t)
        h_o = self.obs_mlp(obs)
        return self.net(torch.cat([x_t, h_o, h_t], dim=-1))

    def loss(self, obs: torch.Tensor, a_target: torch.Tensor) -> torch.Tensor:
        t = torch.rand(obs.shape[0], 1, device=obs.device)
        z = torch.randn_like(a_target)
        x_t = (1.0 - t) * z + t * a_target
        v_pred = self.velocity(x_t, t, obs)
        return F.mse_loss(v_pred, a_target - z)

    def map_z(self, z: torch.Tensor, obs: torch.Tensor, n_steps: int | None = None) -> torch.Tensor:
        """确定性 ODE 映射 a = G_θ(z; s), 完全可微支持 jacrev 与 latent steering!"""
        steps = n_steps or self.n_steps
        x = z
        dt = 1.0 / steps
        for k in range(steps):
            t = torch.full((obs.shape[0], 1), k * dt, device=obs.device)
            x = x + dt * self.velocity(x, t, obs)
        return x


def train_flow_policy(demos: Dict[str, torch.Tensor], seed: int, epochs: int = 450) -> FlowChunkPolicy:
    set_seed(seed)
    device = demos["obs"].device
    X, Y = demos["obs"], demos["actions"]
    model = FlowChunkPolicy(obs_dim=X.shape[-1], act_dim=Y.shape[-1], hidden=256, n_steps=10).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    bs = 512
    N = X.shape[0]
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(N, device=device)
        for st in range(0, N, bs):
            idx = perm[st : st + bs]
            loss = model.loss(X[idx], Y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model


# ---------------------------------------------------------------------------
# 3. 精确测量全相位潜-动雅可比 SVD 谱 & 切向 vs 法向可控能 (验证 H1)
# ---------------------------------------------------------------------------
def measure_jacobian_spectrum(
    policy: FlowChunkPolicy,
    probe_states: Dict[str, torch.Tensor],
    n_z_probes: int = 16,
    seed: int = 0,
) -> Dict[str, Dict[str, float]]:
    """
    计算每个相位典型状态处，第 1 步动作 (vx, vy) 相对潜噪声 z ∈ R^8 的精确雅可比 J_z ∈ R^{2x8}
    以及全 chunk 动作相对 z 的完整雅可比 J_full ∈ R^{8x8} 的奇异值谱。
    """
    policy.eval()
    device = next(policy.parameters()).device
    g = torch.Generator(device=device)
    g.manual_seed(seed)

    results = {}
    for phase_name, states in probe_states.items():
        # states: (K, 2)
        smax_full, smin_full, erank_full = [], [], []
        ctrl_vx, ctrl_vy, aniso_ratio, sample_std_x, sample_std_y = [], [], [], [], []

        for k in range(states.shape[0]):
            s_vec = states[k : k + 1]  # (1, 2)
            # 先测 128 个潜噪声样本的实际动作分散度
            with torch.no_grad():
                zs_big = torch.randn(128, policy.act_dim, device=device, generator=g)
                acts = policy.map_z(zs_big, s_vec.expand(128, -1))  # (128, 8)
                a0 = acts[:, :2]
                std_xy = a0.std(dim=0)
                sample_std_x.append(std_xy[0].item())
                sample_std_y.append(std_xy[1].item())

            # 精确求多个 z 点处的雅可比奇异值
            zs = torch.randn(n_z_probes, policy.act_dim, device=device, generator=g)
            for m in range(n_z_probes):
                z_m = zs[m : m + 1].detach().clone().requires_grad_(True)
                out = policy.map_z(z_m, s_vec).squeeze(0)  # (8,)
                rows = []
                for d in range(policy.act_dim):
                    grad = torch.autograd.grad(out[d], z_m, retain_graph=(d < policy.act_dim - 1))[0].squeeze(0)
                    rows.append(grad)
                J = torch.stack(rows, dim=0)  # (8, 8)
                sv = torch.linalg.svdvals(J)
                p = (sv ** 2) / (torch.sum(sv ** 2) + 1e-12)
                erank = torch.exp(-torch.sum(p * torch.log(p + 1e-12))).item()
                smax_full.append(sv[0].item())
                smin_full.append(sv[-1].item())
                erank_full.append(erank)

                # 首步切向 (x 推进) vs 法向 (y 横向纠偏) 的局部可控能 ||∂a_x/∂z||_2 vs ||∂a_y/∂z||_2
                cx = torch.norm(J[0]).item()
                cy = torch.norm(J[1]).item()
                ctrl_vx.append(cx)
                ctrl_vy.append(cy)
                aniso_ratio.append(cx / (cy + 1e-6))

        results[phase_name] = {
            "sigma_max_full": float(np.mean(smax_full)),
            "sigma_min_full": float(np.mean(smin_full)),
            "effective_rank": float(np.mean(erank_full)),
            "ctrl_tangential_x": float(np.mean(ctrl_vx)),
            "ctrl_transverse_y": float(np.mean(ctrl_vy)),
            "anisotropy_x_over_y": float(np.mean(aniso_ratio)),
            "sample_std_vx": float(np.mean(sample_std_x)),
            "sample_std_vy": float(np.mean(sample_std_y)),
        }
    return results


# ---------------------------------------------------------------------------
# 4. 偏移瓶颈上的闭环压力测试：Vanilla / Best-of-N / Latent Steering (DSRL) / NSCS
# ---------------------------------------------------------------------------
def oracle_step_score(
    env: BimodalObstacleToSlotEnv,
    pos: torch.Tensor,
    cand_chunks: torch.Tensor,
    slot_y_offset: float,
) -> torch.Tensor:
    """
    上帝视角局部 4 步 Oracle 评价器（评估每条候选 chunk 的安全推进得分）：
    专门用来给 Best-of-N 和 DSRL 上界最强、最公平的引导——即便有完美 Verifier，
    如果流场本身在横向把动作坍缩进了零空间，它依然无法跨越偏移瓶颈！
    pos: (B, 2), cand_chunks: (B, N, 8) -> scores: (B, N)
    """
    B, N, _ = cand_chunks.shape
    H = 4
    acts = cand_chunks.view(B, N, H, 2)
    cur = pos.unsqueeze(1).expand(B, N, 2).clone()
    alive = torch.ones(B, N, dtype=torch.bool, device=pos.device)
    score = torch.zeros(B, N, device=pos.device)

    for h in range(H):
        cmd = torch.clamp(acts[:, :, h, :], -0.85, 0.85)
        nxt = cur + env.dt * cmd
        dx_o = nxt[:, :, 0] - env.obs_center[0]
        dy_o = nxt[:, :, 1] - env.obs_center[1]
        hit_obs = (dx_o ** 2 + dy_o ** 2) < (env.obs_radius ** 2)
        in_slot = (nxt[:, :, 0] >= env.slot_x_start) & (nxt[:, :, 0] <= env.slot_x_end)
        hit_slot = in_slot & (torch.abs(nxt[:, :, 1] - slot_y_offset) > env.slot_half_w)
        crashed = hit_obs | hit_slot
        alive = alive & (~crashed)

        # 奖励前进 + 靠近目标插槽中心线（尤其在接近和进入狭缝时），碰撞重罚
        near_slot = torch.sigmoid((nxt[:, :, 0] - 0.0) * 8.0)
        y_err = torch.abs(nxt[:, :, 1] - slot_y_offset)
        step_r = 2.0 * (nxt[:, :, 0] - cur[:, :, 0]) - (1.5 + 8.0 * near_slot) * (y_err ** 2)
        score = score + torch.where(alive, step_r, torch.full_like(step_r, -5.0))
        cur = nxt

    return score


def eval_steering_strategy(
    env: BimodalObstacleToSlotEnv,
    policy: FlowChunkPolicy,
    mode: str,
    slot_y_offset: float,
    n_episodes: int = 128,
    n_samples: int = 64,
    z_bound: float = 2.5,
    nscs_eps: float = 0.22,
    seed: int = 123,
) -> Dict[str, float]:
    """
    mode:
      - 'vanilla': 标准单样本 Flow Matching (N=1)
      - 'best_of_n': Oracle Best-of-N (RoboMonkey 上界)
      - 'latent_steer_bounded': Oracle 梯度上升优化潜噪声 z, ||z||_inf <= z_bound (DSRL 上界)
      - 'latent_steer_unbounded': 无约束优化 z (观察 ||z|| 范数爆炸与 OOD 畸变)
      - 'iso_action_noise': 固定各向同性动作空间采样叠加 (消融对比：自由空间会破坏多模态/碰障)
      - 'nscs_ours': Null-Space Complementary Steering — 仅在线用 M=16 样本协方差检测低方差近零空间,
                     只在坍缩的互补零空间方向注入小幅受控纠偏残差 (<= nscs_eps)!
    """
    policy.eval()
    g = torch.Generator(device=env.device)
    g.manual_seed(seed)

    x0 = -0.82 + 0.06 * torch.rand(n_episodes, device=env.device, generator=g)
    y0 = -0.06 + 0.12 * torch.rand(n_episodes, device=env.device, generator=g)
    pos = torch.stack([x0, y0], dim=-1)

    active = torch.ones(n_episodes, dtype=torch.bool, device=env.device)
    success = torch.zeros(n_episodes, dtype=torch.bool, device=env.device)
    crashed_phase = torch.zeros(n_episodes, dtype=torch.long, device=env.device)  # 1:obs, 2:slot
    upper_branch_cnt = 0
    total_branch_cnt = 0
    z_norms_bottleneck: List[float] = []
    nscs_extra_norms_free: List[float] = []
    nscs_extra_norms_slot: List[float] = []

    exec_k = 2
    chunk_buf = None
    act_dim = policy.act_dim

    for t in range(env.max_steps):
        if not active.any():
            break
        if t % exec_k == 0 or chunk_buf is None:
            B = n_episodes
            if mode == "vanilla":
                with torch.no_grad():
                    z = torch.randn(B, act_dim, device=env.device, generator=g)
                    chosen = policy.map_z(z, pos)  # (B, 8)
            elif mode == "best_of_n":
                with torch.no_grad():
                    z = torch.randn(B * n_samples, act_dim, device=env.device, generator=g)
                    cands = policy.map_z(z, pos.unsqueeze(1).expand(B, n_samples, 2).reshape(-1, 2)).view(B, n_samples, act_dim)
                    scores = oracle_step_score(env, pos, cands, slot_y_offset)
                    best = torch.argmax(scores, dim=-1)
                    chosen = cands[torch.arange(B, device=env.device), best]
            elif mode in ("latent_steer_bounded", "latent_steer_unbounded"):
                # 从多起点潜噪声初始化并用梯度上升直接优化 Oracle 目标（最强 DSRL 上界）
                z = torch.randn(B, act_dim, device=env.device, generator=g) * 0.5
                z = z.detach().clone().requires_grad_(True)
                opt_z = torch.optim.Adam([z], lr=0.45)
                for _ in range(12):
                    a_pred = policy.map_z(z, pos).unsqueeze(1)
                    sc = oracle_step_score(env, pos, a_pred, slot_y_offset).squeeze(1)
                    opt_z.zero_grad()
                    (-sc.sum()).backward()
                    opt_z.step()
                    if mode == "latent_steer_bounded":
                        with torch.no_grad():
                            z.clamp_(-z_bound, z_bound)
                with torch.no_grad():
                    chosen = policy.map_z(z, pos)
                    in_bn = active & (pos[:, 0] >= 0.05) & (pos[:, 0] <= 0.70)
                    if in_bn.any():
                        z_norms_bottleneck.extend((torch.norm(z[in_bn], dim=-1) / math.sqrt(act_dim)).tolist())
            elif mode == "iso_action_noise":
                with torch.no_grad():
                    z = torch.randn(B * n_samples, act_dim, device=env.device, generator=g)
                    base = policy.map_z(z, pos.unsqueeze(1).expand(B, n_samples, 2).reshape(-1, 2)).view(B, n_samples, act_dim)
                    # 无区分在所有方向叠加同样幅度动作噪声
                    noise = torch.randn(B, n_samples, act_dim, device=env.device, generator=g) * nscs_eps
                    cands = base + noise
                    scores = oracle_step_score(env, pos, cands, slot_y_offset)
                    best = torch.argmax(scores, dim=-1)
                    chosen = cands[torch.arange(B, device=env.device), best]
            elif mode == "nscs_ours":
                with torch.no_grad():
                    # 1. 先从预训练流场并行采 n_samples 个基础样本
                    z = torch.randn(B * n_samples, act_dim, device=env.device, generator=g)
                    base = policy.map_z(z, pos.unsqueeze(1).expand(B, n_samples, 2).reshape(-1, 2)).view(B, n_samples, act_dim)
                    # 2. 用前 M=16 个样本实时估计每个状态的动作协方差 Σ_a(s)（零反向传播开销！）
                    M = min(16, n_samples)
                    sub = base[:, :M, :]  # (B, M, D)
                    centered = sub - sub.mean(dim=1, keepdim=True)
                    cov = torch.bmm(centered.transpose(1, 2), centered) / max(M - 1, 1)  # (B, D, D)
                    # 特征分解识别流场自然方差不足的近零空间方向: weight_i = tau^2 / (lambda_i + tau^2)
                    evals, evecs = torch.linalg.eigh(cov)  # evals >= 0, (B, D)
                    tau_sq = 0.008  # 当方向标准差 << 0.09 时自动开启互补零空间；自由多模态方向自动关闭！
                    null_gate = tau_sq / (evals.clamp(min=0.0) + tau_sq)  # (B, D) in (0, 1]
                    # 构造互补零空间投影算子 P_null(s) = V diag(null_gate) V^T
                    # 将零空间探索仅注入到候选的后半部分（保留前半部分纯流场先验）
                    raw_eps = torch.randn(B, n_samples, act_dim, device=env.device, generator=g) * nscs_eps
                    # 投影到近零空间
                    proj_coeff = torch.bmm(raw_eps, evecs) * null_gate.unsqueeze(1)
                    null_delta = torch.bmm(proj_coeff, evecs.transpose(1, 2))
                    # 仅对后 75% 候选注入零空间互补探索
                    mask_half = torch.zeros(1, n_samples, 1, device=env.device)
                    mask_half[:, n_samples // 4 :, :] = 1.0
                    cands = base + mask_half * null_delta

                    # 记录自由空间 vs 瓶颈空间的实际零空间注入幅度（证明自动退化性！）
                    free_m = active & (pos[:, 0] < -0.10)
                    slot_m = active & (pos[:, 0] >= 0.15)
                    if free_m.any():
                        nscs_extra_norms_free.append(torch.norm(null_delta[free_m], dim=-1).mean().item())
                    if slot_m.any():
                        nscs_extra_norms_slot.append(torch.norm(null_delta[slot_m], dim=-1).mean().item())

                    scores = oracle_step_score(env, pos, cands, slot_y_offset)
                    best = torch.argmax(scores, dim=-1)
                    chosen = cands[torch.arange(B, device=env.device), best]
            else:
                raise ValueError(mode)
            chunk_buf = chosen.view(B, 4, 2)

        act = chunk_buf[:, t % exec_k, :]
        next_pos, crashed, reached = env.step(pos, act, slot_y_offset=slot_y_offset, act_noise=0.01)

        # 统计通过障碍物中线时的上下分支分布（验证自由空间多模态保留）
        crossed = active & (pos[:, 0] < -0.28) & (next_pos[:, 0] >= -0.28)
        if crossed.any():
            upper_branch_cnt += int((next_pos[crossed, 1] > 0.0).sum().item())
            total_branch_cnt += int(crossed.sum().item())

        newly_crashed = active & crashed
        if newly_crashed.any():
            slot_fail = newly_crashed & (next_pos[:, 0] >= env.slot_x_start - 0.02)
            crashed_phase = torch.where(slot_fail, torch.full_like(crashed_phase, 2), crashed_phase)
            crashed_phase = torch.where(newly_crashed & (~slot_fail), torch.full_like(crashed_phase, 1), crashed_phase)

        pos = torch.where(active.unsqueeze(-1), next_pos, pos)
        success = success | (active & reached)
        active = active & (~(crashed | reached))

    out = {
        "success_rate": float(success.float().mean().item()),
        "slot_crash_rate": float((crashed_phase == 2).float().mean().item()),
        "obs_crash_rate": float((crashed_phase == 1).float().mean().item()),
        "upper_branch_ratio": float(upper_branch_cnt / max(total_branch_cnt, 1)),
    }
    if z_norms_bottleneck:
        out["mean_rel_z_norm_bottleneck"] = float(np.mean(z_norms_bottleneck))
        out["max_rel_z_norm_bottleneck"] = float(np.max(z_norms_bottleneck))
    if nscs_extra_norms_free:
        out["nscs_inject_norm_free"] = float(np.mean(nscs_extra_norms_free))
    if nscs_extra_norms_slot:
        out["nscs_inject_norm_slot"] = float(np.mean(nscs_extra_norms_slot))
    return out


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    env = BimodalObstacleToSlotEnv(device=device)
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = [0, 1, 2]
    all_spectra = []
    all_scaling = []
    all_methods = []

    probe_states = {
        "phase1_free_bimodal": torch.tensor([[-0.55, 0.0], [-0.48, 0.02], [-0.48, -0.02], [-0.42, 0.0]], device=device),
        "phase2_funnel_transition": torch.tensor([[0.00, 0.14], [0.00, -0.14], [0.10, 0.06], [0.10, -0.06]], device=device),
        "phase3_narrow_bottleneck": torch.tensor([[0.28, 0.0], [0.40, 0.0], [0.55, 0.0], [0.68, 0.0]], device=device),
    }

    print(f"[VAL-02] Running on {device} across {len(seeds)} seeds...")
    for s in seeds:
        demos = env.collect_demos(n_traj=240, chunk_h=4, seed=100 + s)
        policy = train_flow_policy(demos, seed=200 + s, epochs=450)

        # 验证基座策略在标称无偏移任务上足够强（公平基线）
        nom = eval_steering_strategy(env, policy, "vanilla", slot_y_offset=0.0, n_episodes=128, seed=300 + s)
        print(f"  [Seed {s}] Base Flow Policy Nominal SR = {100*nom['success_rate']:.1f}% (upper_branch={100*nom['upper_branch_ratio']:.1f}%)")

        # H1: 全相位潜-动雅可比 SVD 谱测量
        spec = measure_jacobian_spectrum(policy, probe_states, n_z_probes=16, seed=400 + s)
        spec["seed"] = s
        spec["nominal_sr"] = nom["success_rate"]
        all_spectra.append(spec)

        # H2a: 施加微小标定偏移 (slot_y_offset = +0.085, 约 1.46× 狭缝半宽) 测 Best-of-N 缩放天花板
        shift = 0.085
        sc_row = {"seed": s, "shift": shift}
        for N in [1, 4, 16, 64, 256, 512]:
            res_n = eval_steering_strategy(env, policy, "best_of_n", slot_y_offset=shift, n_episodes=128, n_samples=N, seed=500 + s)
            sc_row[f"N_{N}"] = res_n["success_rate"]
        all_scaling.append(sc_row)

        # H2b & H3: 多方法同预算对比 (N=64) @ shift = 0.085 和更大偏移 0.11
        for sh in [0.075, 0.095]:
            for mode in ["vanilla", "best_of_n", "latent_steer_bounded", "latent_steer_unbounded", "iso_action_noise", "nscs_ours"]:
                res_m = eval_steering_strategy(
                    env, policy, mode=mode, slot_y_offset=sh, n_episodes=128,
                    n_samples=64, z_bound=2.5, nscs_eps=0.22, seed=600 + s,
                )
                all_methods.append({"seed": s, "shift": sh, "mode": mode, **res_m})

    # 汇总统计
    def agg_spec(phase: str, key: str) -> Tuple[float, float]:
        vals = [x[phase][key] for x in all_spectra]
        return float(np.mean(vals)), float(np.std(vals))

    spec_summary = {}
    for ph in probe_states.keys():
        spec_summary[ph] = {
            k: {"mean": agg_spec(ph, k)[0], "std": agg_spec(ph, k)[1]}
            for k in ["sigma_max_full", "sigma_min_full", "effective_rank", "ctrl_tangential_x", "ctrl_transverse_y", "anisotropy_x_over_y", "sample_std_vx", "sample_std_vy"]
        }

    scaling_summary = {
        f"N_{N}": {
            "mean": float(np.mean([x[f"N_{N}"] for x in all_scaling])),
            "std": float(np.std([x[f"N_{N}"] for x in all_scaling])),
        }
        for N in [1, 4, 16, 64, 256, 512]
    }

    methods_summary = {}
    for sh in [0.075, 0.095]:
        methods_summary[f"shift_{sh}"] = {}
        for mode in ["vanilla", "best_of_n", "latent_steer_bounded", "latent_steer_unbounded", "iso_action_noise", "nscs_ours"]:
            sub = [x for x in all_methods if x["shift"] == sh and x["mode"] == mode]
            entry = {
                "sr_mean": float(np.mean([x["success_rate"] for x in sub])),
                "sr_std": float(np.std([x["success_rate"] for x in sub])),
                "slot_crash_mean": float(np.mean([x["slot_crash_rate"] for x in sub])),
                "obs_crash_mean": float(np.mean([x["obs_crash_rate"] for x in sub])),
                "upper_branch_mean": float(np.mean([x["upper_branch_ratio"] for x in sub])),
            }
            if "mean_rel_z_norm_bottleneck" in sub[0]:
                entry["rel_z_norm_mean"] = float(np.mean([x["mean_rel_z_norm_bottleneck"] for x in sub]))
                entry["rel_z_norm_max"] = float(np.mean([x["max_rel_z_norm_bottleneck"] for x in sub]))
            if "nscs_inject_norm_free" in sub[0]:
                entry["nscs_inject_free"] = float(np.mean([x["nscs_inject_norm_free"] for x in sub]))
                entry["nscs_inject_slot"] = float(np.mean([x["nscs_inject_norm_slot"] for x in sub]))
            methods_summary[f"shift_{sh}"][mode] = entry

    output = {
        "elapsed_sec": round(time.time() - t0, 2),
        "device": device,
        "nominal_base_sr_mean": float(np.mean([x["nominal_sr"] for x in all_spectra])),
        "jacobian_spectrum": spec_summary,
        "best_of_n_scaling_at_0.085": scaling_summary,
        "methods_comparison": methods_summary,
        "raw": {"spectra": all_spectra, "scaling": all_scaling, "methods": all_methods},
    }
    (out_dir / "metrics.json").write_text(json.dumps(output, indent=2), encoding="utf-8")

    # 清晰打印结果摘要
    print("\n================ VAL-02 PILOT SUMMARY ================")
    print(f"Base Flow Policy Nominal SR: {100*output['nominal_base_sr_mean']:.1f}%")
    print("\n[H1] Phase-Dependent Latent-to-Action Jacobian Spectrum (mean over 3 seeds):")
    print(f"  {'Phase':26s} | {'eRank':>5s} | {'s_max':>6s} | {'s_min':>6s} | {'Ctrl_X':>6s} | {'Ctrl_Y':>6s} | {'X/Y':>5s} | {'Std_vy':>6s}")
    for ph, d in spec_summary.items():
        print(
            f"  {ph:26s} | {d['effective_rank']['mean']:5.2f} | {d['sigma_max_full']['mean']:6.3f} | "
            f"{d['sigma_min_full']['mean']:6.4f} | {d['ctrl_tangential_x']['mean']:6.3f} | "
            f"{d['ctrl_transverse_y']['mean']:6.4f} | {d['anisotropy_x_over_y']['mean']:5.2f} | {d['sample_std_vy']['mean']:6.4f}"
        )

    print("\n[H2a] Oracle Best-of-N Test-Time Scaling Ceiling @ shift=0.085:")
    for k, v in scaling_summary.items():
        print(f"  {k:6s}: SR = {100*v['mean']:5.1f} ± {100*v['std']:4.1f}%")

    for shk, tbl in methods_summary.items():
        print(f"\n[H2b & H3] Steering Methods Comparison ({shk}, N=64):")
        for mode, v in tbl.items():
            extra = ""
            if "rel_z_norm_mean" in v:
                extra = f" | ||z||/√d={v['rel_z_norm_mean']:.2f} (max {v['rel_z_norm_max']:.2f})"
            if "nscs_inject_free" in v:
                extra = f" | inject free={v['nscs_inject_free']:.3f} vs slot={v['nscs_inject_slot']:.3f}"
            print(
                f"  {mode:24s}: SR={100*v['sr_mean']:5.1f}±{100*v['sr_std']:4.1f}% "
                f"(slot_crash={100*v['slot_crash_mean']:4.1f}%, obs_crash={100*v['obs_crash_mean']:4.1f}%){extra}"
            )
    print(f"\nFinished in {output['elapsed_sec']}s -> {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
