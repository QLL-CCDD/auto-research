#!/usr/bin/env python3
"""NV7-02 核心算子模块: Policy-Conditioned Asymmetric Return-Time Quasimetric (QBR-RL).

严格遵守数值与科研红线:
- 严格 FP32 (torch.float32, 禁 bf16/fp16/tf32)
- 严格满足准度量三公理:
  1) 非负性: d(u, v) >= 0
  2) 自反性: d(u, u) == 0
  3) 三角不等式: d(u, w) <= d(u, v) + d(v, w)
  4) 严格非对称性: 一般 d(u, v) != d(v, u) (采用 Max-Positive-Difference / IQE-style 分块准度量)
- 零人类干预标签: 仅从 Backward 策略实际恢复轨迹与超限恢复片段在线自监督学习
  策略条件回程步数 d_theta^{pi_b}(u, v), 并配合 1-step 残差状态转移预测器计算:
  (1) 全局可控吸引域回程步数 T_ret(s') = min_{s0 in M0} d_theta(s', s0)
  (2) 一步局部不可逆悬崖斜率 kappa(s -> s') = d_theta(s', s)
"""

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class AsymmetricQuasimetricNet(nn.Module):
    """基于区间准度量嵌入 (IQE / Max-ReLU Block Quasimetric) 的严格非对称准度量网络.

    数学性质 (Wang & Isola, ICML 2022 IQE 简化连续形式):
    将状态编码为 z = phi(s) in R^{C x G}:
      对于每个组件 c in {1..C}, 定义成分准度量:
        d_c(u, v) = max_{g in 1..G} ReLU(z_u[c, g] - z_v[c, g])
      对所有组件做非负加权求和 (w_c = softplus(alpha_c)):
        d(u, v) = sum_c w_c * d_c(u, v)
    易证:
      - d(u, u) = 0 (精确自反)
      - d(u, v) >= 0 (非负)
      - d(u, w) <= d(u, v) + d(v, w) (因为 ReLU(a-c) <= ReLU(a-b) + ReLU(b-c), 逐元素 max 与非负和保持三角不等式!)
      - 一般 d(u, v) != d(v, u) (严格非对称, 能表达“往前推1步掉悬崖、往回拉100步拉不回”的物理非对称性!)
    """

    def __init__(
        self,
        obs_dim: int,
        hidden: int = 256,
        num_components: int = 16,
        group_size: int = 8,
        symmetric_ablation: bool = False,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.num_components = num_components
        self.group_size = group_size
        self.latent_dim = num_components * group_size
        self.symmetric_ablation = symmetric_ablation

        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, self.latent_dim),
        )
        # 非负组件权重 (初始化使输出尺度自然落在步数 [0, 150] 区间)
        self.raw_weights = nn.Parameter(torch.zeros(num_components, dtype=torch.float32))

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        z = self.encoder(obs)
        return z.view(*obs.shape[:-1], self.num_components, self.group_size)

    def distance_from_latents(self, zu: torch.Tensor, zv: torch.Tensor) -> torch.Tensor:
        """zu, zv: (..., C, G) -> d(u, v): (...) 单位: 预计 Backward 恢复步数."""
        w = F.softplus(self.raw_weights)  # (C,)
        if self.symmetric_ablation:
            # 消融对照: 强制对称度量 (无法区分推向悬崖与拉回中心的方向差异)
            diff = torch.abs(zu - zv).max(dim=-1).values  # (..., C)
        else:
            # 严格非对称准度量: max_g ReLU(zu - zv)
            diff = F.relu(zu - zv).max(dim=-1).values  # (..., C)
        return (diff * w).sum(dim=-1)

    def forward(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return self.distance_from_latents(self.encode(u), self.encode(v))


class ResidualDynamicsModel(nn.Module):
    """轻量化 FP32 1-step 残差动力学前瞻模型 s' = s + f(s, a), 用于动作执行前的准度量预演."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, obs_dim),
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, act], dim=-1)
        return obs + self.net(x)


class TrajectoryRingBuffer:
    """存储连续轨迹片段与 S_0 初始锚点池, 用于零标签策略条件准度量自监督采样."""

    def __init__(self, obs_dim: int, max_transitions: int = 120000, max_home_anchors: int = 512):
        self.obs_dim = obs_dim
        self.max_transitions = max_transitions
        self.obs = np.zeros((max_transitions, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((max_transitions, obs_dim), dtype=np.float32)
        self.mode_is_bwd = np.zeros(max_transitions, dtype=np.bool_)
        self.traj_id = np.zeros(max_transitions, dtype=np.int64)
        self.step_in_traj = np.zeros(max_transitions, dtype=np.int32)
        self.ptr = 0
        self.size = 0

        # 失败恢复锚点 (Backward 超时仍未回到 S_0 的起点状态, 零人类标签!)
        self.max_fail = 4096
        self.fail_obs = np.zeros((self.max_fail, obs_dim), dtype=np.float32)
        self.fail_ptr = 0
        self.fail_size = 0

        # S_0 初始/安全归位锚点池
        self.max_home_anchors = max_home_anchors
        self.home_obs = np.zeros((max_home_anchors, obs_dim), dtype=np.float32)
        self.home_ptr = 0
        self.home_size = 0

    def add_step(self, s: np.ndarray, ns: np.ndarray, is_bwd: bool, tid: int, step_idx: int, in_home: bool):
        self.obs[self.ptr] = s
        self.next_obs[self.ptr] = ns
        self.mode_is_bwd[self.ptr] = bool(is_bwd)
        self.traj_id[self.ptr] = int(tid)
        self.step_in_traj[self.ptr] = int(step_idx)
        self.ptr = (self.ptr + 1) % self.max_transitions
        self.size = min(self.size + 1, self.max_transitions)

        if in_home:
            self.home_obs[self.home_ptr] = ns
            self.home_ptr = (self.home_ptr + 1) % self.max_home_anchors
            self.home_size = min(self.home_size + 1, self.max_home_anchors)

    def add_failed_recovery_state(self, s: np.ndarray):
        self.fail_obs[self.fail_ptr] = s
        self.fail_ptr = (self.fail_ptr + 1) % self.max_fail
        self.fail_size = min(self.fail_size + 1, self.max_fail)


class PolicyConditionedQuasimetricGate:
    """QBR-RL 策略条件非对称准度量学习器与前瞻可控吸引域门控器."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        device: torch.device,
        lr: float = 3e-4,
        horizon_cap: float = 150.0,
        symmetric_ablation: bool = False,
    ):
        self.device = device
        self.horizon_cap = float(horizon_cap)
        self.qnet = AsymmetricQuasimetricNet(
            obs_dim=obs_dim,
            hidden=256,
            num_components=16,
            group_size=8,
            symmetric_ablation=symmetric_ablation,
        ).to(device)
        self.dyn = ResidualDynamicsModel(obs_dim=obs_dim, act_dim=act_dim, hidden=256).to(device)

        self.q_opt = torch.optim.Adam(self.qnet.parameters(), lr=lr)
        self.dyn_opt = torch.optim.Adam(self.dyn.parameters(), lr=lr)

    def update_dynamics(self, s: torch.Tensor, a: torch.Tensor, ns: torch.Tensor) -> float:
        pred_ns = self.dyn(s, a)
        loss = F.mse_loss(pred_ns, ns)
        self.dyn_opt.zero_grad()
        loss.backward()
        self.dyn_opt.step()
        return float(loss.item())

    def update_quasimetric(self, traj_buf: TrajectoryRingBuffer, batch_size: int = 256, max_k: int = 40) -> float:
        """零人类标签、严格策略条件的非对称回程准度量更新:
        1) 同轨迹正向 k 步到达回归 (仅采样 Backward 轨迹或短步 k<=3 局部双向流):
           对 Backward 轨迹上的状态对 (s_t, s_{t+k}), 拟合期望恢复步数 d(s_t, s_{t+k}) ~ k,
           同时施加局部一步单调上界 d(s_t, s_{t+1}) <= 1.0。
        2) 随机非关联状态对下界推离 (防止准度量塌缩至全 0, 类似 QRL 的 contrastive/margin 正则,
           但上界锚定在 horizon_cap 保证物理步数量纲稳定)。
        3) 自主恢复超时锚点 (fail_obs -> home_obs):
           当 Backward 策略在 phase_horizon 步内无法把 s_fail 带回 S_0 时,
           零人工标签自监督压高 d(s_fail, s_home) >= horizon_cap。
        """
        if traj_buf.size < batch_size + max_k + 4 or traj_buf.home_size < 16:
            return 0.0

        valid_n = traj_buf.size
        # 1. 采样同轨迹多步对 (优先 Backward 轨迹, 保证策略条件性)
        idx_u = np.random.randint(0, valid_n - max_k - 1, size=batch_size)
        ks = np.random.randint(1, max_k + 1, size=batch_size)
        idx_v = idx_u + ks

        same_traj = (traj_buf.traj_id[idx_u] == traj_buf.traj_id[idx_v]) & (
            traj_buf.step_in_traj[idx_v] - traj_buf.step_in_traj[idx_u] == ks
        )
        # 仅在 Backward 轨迹上做长程 k 步拟合 (严格反映当前 pi_b 恢复步数), Forward 上仅允许 k=1 局部一步连接
        is_bwd_pair = traj_buf.mode_is_bwd[idx_u] & traj_buf.mode_is_bwd[idx_v]
        use_pair = same_traj & (is_bwd_pair | (ks == 1))

        if int(use_pair.sum()) < 16:
            # 回退到单步转移对
            idx_u = np.random.randint(0, valid_n, size=batch_size)
            u_t = torch.as_tensor(traj_buf.obs[idx_u], dtype=torch.float32, device=self.device)
            v_t = torch.as_tensor(traj_buf.next_obs[idx_u], dtype=torch.float32, device=self.device)
            k_t = torch.ones(batch_size, dtype=torch.float32, device=self.device)
        else:
            sel_u = idx_u[use_pair]
            sel_v = idx_v[use_pair]
            sel_k = ks[use_pair].astype(np.float32)
            u_t = torch.as_tensor(traj_buf.obs[sel_u], dtype=torch.float32, device=self.device)
            v_t = torch.as_tensor(traj_buf.obs[sel_v], dtype=torch.float32, device=self.device)
            k_t = torch.as_tensor(sel_k, dtype=torch.float32, device=self.device)

        d_uv = self.qnet(u_t, v_t)
        # 非对称加权回归: 低估恢复步数(危险漏拦)惩罚更重 (expectile tau=0.75)
        err = k_t - d_uv
        w_asym = torch.where(err > 0.0, 0.75, 0.25)
        loss_pos = (w_asym * F.smooth_l1_loss(d_uv, k_t, reduction="none")).mean()

        # 2. 随机远端负样本对软推离 (避免全零塌缩, 目标软截断到 horizon_cap)
        r1 = np.random.randint(0, valid_n, size=batch_size)
        r2 = np.random.randint(0, valid_n, size=batch_size)
        ru = torch.as_tensor(traj_buf.obs[r1], dtype=torch.float32, device=self.device)
        rv = torch.as_tensor(traj_buf.obs[r2], dtype=torch.float32, device=self.device)
        d_rand = self.qnet(ru, rv)
        # 温和拉大未连接随机对的准度量 (softplus margin, 避免破坏局部光滑性)
        loss_spread = F.relu(0.5 * self.horizon_cap - d_rand).mean() * 0.05

        # 3. 零标签 Backward 超时失败锚点监督: d(s_fail, s_home) >= horizon_cap
        loss_fail = torch.tensor(0.0, dtype=torch.float32, device=self.device)
        if traj_buf.fail_size >= 8:
            nf = min(64, traj_buf.fail_size)
            fi = np.random.randint(0, traj_buf.fail_size, size=nf)
            hi = np.random.randint(0, traj_buf.home_size, size=nf)
            fu = torch.as_tensor(traj_buf.fail_obs[fi], dtype=torch.float32, device=self.device)
            hv = torch.as_tensor(traj_buf.home_obs[hi], dtype=torch.float32, device=self.device)
            d_fail = self.qnet(fu, hv)
            loss_fail = F.relu(self.horizon_cap - d_fail).pow(2).mean() * 0.02

        loss = loss_pos + loss_spread + loss_fail
        self.q_opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.qnet.parameters(), 10.0)
        self.q_opt.step()
        return float(loss.item())

    @torch.no_grad()
    def score_candidate_actions(
        self,
        obs: np.ndarray,
        candidate_actions: np.ndarray,
        home_anchors: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """前瞻评估 K 个候选 Forward 动作:
        返回:
          t_ret: (K,) 预测执行该动作后, 当前 pi_b 回到 S_0 所需的全局回程准度量步数
          kappa: (K,) 预测一步局部不可逆悬崖斜率 d(s', s) (退回上一步所需步数)
        """
        k_n = candidate_actions.shape[0]
        s_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0).expand(k_n, -1)
        a_t = torch.as_tensor(candidate_actions, dtype=torch.float32, device=self.device)
        ns_pred = self.dyn(s_t, a_t)  # (K, D)

        z_s = self.qnet.encode(s_t)         # (K, C, G)
        z_ns = self.qnet.encode(ns_pred)    # (K, C, G)

        # 1) 一步局部回程悬崖斜率: d(s', s)
        kappa = self.qnet.distance_from_latents(z_ns, z_s)  # (K,)

        # 2) 全局回程步数: min_{h in M0} d(s', h) (取最近 20% 锚点均值抗单点噪声)
        h_t = torch.as_tensor(home_anchors, dtype=torch.float32, device=self.device)  # (M, D)
        z_h = self.qnet.encode(h_t)  # (M, C, G)
        # 广播 (K, 1, C, G) vs (1, M, C, G) -> (K, M)
        d_mat = self.qnet.distance_from_latents(z_ns.unsqueeze(1), z_h.unsqueeze(0))
        top_m = max(1, min(8, d_mat.shape[1] // 4))
        t_ret = torch.topk(d_mat, k=top_m, dim=-1, largest=False).values.mean(dim=-1)  # (K,)
        return t_ret.cpu().numpy(), kappa.cpu().numpy()


def _self_test():
    """纯 CPU 1 秒数学公理自检: 验证非负性、精确自反、三角不等式与严格非对称性."""
    torch.manual_seed(0)
    net = AsymmetricQuasimetricNet(obs_dim=42, hidden=64, num_components=8, group_size=4)
    u = torch.randn(32, 42)
    v = torch.randn(32, 42)
    w = torch.randn(32, 42)
    d_uu = net(u, u)
    d_uv = net(u, v)
    d_vu = net(v, u)
    d_vw = net(v, w)
    d_uw = net(u, w)
    assert torch.allclose(d_uu, torch.zeros_like(d_uu), atol=1e-7), f"Identity failed: {d_uu.max()}"
    assert (d_uv >= -1e-7).all(), "Non-negativity failed"
    tri_viol = (d_uw - (d_uv + d_vw)).max().item()
    assert tri_viol <= 1e-5, f"Triangle inequality violated: {tri_viol}"
    asym_diff = (d_uv - d_vu).abs().mean().item()
    assert asym_diff > 1e-3, f"Asymmetry vanished: {asym_diff}"
    print(f"QUASIMETRIC_AXIOMS_PASS | max_tri_viol={tri_viol:.2e} | mean_asym_diff={asym_diff:.4f}")


if __name__ == "__main__":
    _self_test()
