#!/usr/bin/env python3
"""
AR109-01 Veto-1h Steelman: Strict-FP32 Model-Free SimBaV2 SAC (Lee et al., ICML 2025, arXiv:2502.15280).

Implements the exact core SimBaV2 components in strict torch.float32 (allow_tf32=False):
  - RSNorm (running observation standardization)
  - Shift-concat (c_shift=3.0) + L2-normalization onto unit hypersphere
  - Hyperspherical LERP residual blocks (HyperDense bias-free unit-norm rows + learnable scalers)
  - HyperCategoricalValue critic (2 critics, 101-bin symlog two-hot, unprojected readout head w/ bias)
  - Tanh-squashed Gaussian actor with automatic SAC entropy temperature tuning
  - GPU-resident replay buffer + CUDA Graph updates for matched physical-GPU dual-axis timing (G12)
"""

from __future__ import annotations

import copy
import math as pymath
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tdmpc2_core import (
    HyperDense,
    HyperEmbed,
    HyperResidualBlock,
    RunningObsNorm,
    l2_normalize,
    two_hot,
    two_hot_inv,
)


@dataclass
class SimBaV2Config:
    obs_dim: int = 15
    action_dim: int = 4
    episode_length: int = 500
    action_repeat: int = 2
    action_limit: float = 1.0
    control_hz: float = 25.0

    hidden_dim: int = 512
    num_blocks: int = 2
    c_shift: float = 3.0
    alpha_init: float = 0.5
    num_bins: int = 101
    vmin: float = -10.0
    vmax: float = 10.0

    batch_size: int = 256
    lr: float = 3e-4
    tau: float = 0.005
    gamma: float = 0.99
    init_temp: float = 0.1
    temp_lr: float = 3e-4
    log_std_min: float = -10.0
    log_std_max: float = 2.0
    utd: int = 4
    buffer_size: int = 100_000


class SimBaV2Actor(nn.Module):
    def __init__(self, cfg: SimBaV2Config):
        super().__init__()
        self.embed = HyperEmbed(cfg.obs_dim, cfg.hidden_dim, c_shift=cfg.c_shift)
        self.blocks = nn.ModuleList([
            HyperResidualBlock(cfg.hidden_dim, alpha_init=cfg.alpha_init)
            for _ in range(cfg.num_blocks)
        ])
        # Unprojected readout per SimBaV2 (simbaV2_layer.py), rescaled by sqrt(D) to match RMS=1.0
        self.readout_scale = pymath.sqrt(cfg.hidden_dim)
        self.fc_out = nn.Linear(cfg.hidden_dim, 2 * cfg.action_dim)
        self.register_buffer("log_std_min", torch.tensor(cfg.log_std_min, dtype=torch.float32))
        self.register_buffer("log_std_dif", torch.tensor(cfg.log_std_max - cfg.log_std_min, dtype=torch.float32))

    def forward(self, obs_norm: torch.Tensor):
        h = self.embed(obs_norm)
        for blk in self.blocks:
            h = blk(h)
        mean, raw_ls = self.fc_out(h * self.readout_scale).chunk(2, dim=-1)
        log_std = self.log_std_min + 0.5 * self.log_std_dif * (torch.tanh(raw_ls) + 1.0)
        std = log_std.exp()
        eps = torch.randn_like(mean)
        u = mean + std * eps
        act = torch.tanh(u)
        mu = torch.tanh(mean)
        log_prob = (-0.5 * eps.pow(2) - log_std - 0.9189385175704956).sum(dim=-1, keepdim=True)
        log_prob = log_prob - torch.log(F.relu(1.0 - act.pow(2)) + 1e-6).sum(dim=-1, keepdim=True)
        return act, log_prob, mu

    @torch.no_grad()
    def project_weights_(self) -> None:
        for m in self.modules():
            if isinstance(m, HyperDense):
                m.project_weights_()


class SimBaV2Critic(nn.Module):
    """HyperCategoricalValue critic: unit-norm hidden blocks + unconstrained readout head."""

    def __init__(self, cfg: SimBaV2Config):
        super().__init__()
        self.embed = HyperEmbed(cfg.obs_dim + cfg.action_dim, cfg.hidden_dim, c_shift=cfg.c_shift)
        self.blocks = nn.ModuleList([
            HyperResidualBlock(cfg.hidden_dim, alpha_init=cfg.alpha_init)
            for _ in range(cfg.num_blocks)
        ])
        # SimBaV2 HyperCategoricalValue: unprojected readout w/ bias (zero-init) + sqrt(D) RMS scaling
        self.readout_scale = pymath.sqrt(cfg.hidden_dim)
        self.fc_out = nn.Linear(cfg.hidden_dim, cfg.num_bins)
        nn.init.zeros_(self.fc_out.weight)
        nn.init.zeros_(self.fc_out.bias)

    def forward(self, obs_norm: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        h = self.embed(torch.cat([obs_norm, act], dim=-1))
        for blk in self.blocks:
            h = blk(h)
        return self.fc_out(h * self.readout_scale)

    @torch.no_grad()
    def project_weights_(self) -> None:
        for m in self.modules():
            if isinstance(m, HyperDense):
                m.project_weights_()


class GPUFlatReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, action_dim: int, device: torch.device):
        self.capacity = int(capacity)
        self.device = device
        self.obs = torch.zeros((capacity, obs_dim), dtype=torch.float32, device=device)
        self.next_obs = torch.zeros((capacity, obs_dim), dtype=torch.float32, device=device)
        self.act = torch.zeros((capacity, action_dim), dtype=torch.float32, device=device)
        self.rew = torch.zeros((capacity, 1), dtype=torch.float32, device=device)
        self.ptr = 0
        self.size = 0

    def add(self, obs: np.ndarray, act: np.ndarray, rew: float, next_obs: np.ndarray) -> None:
        self.obs[self.ptr].copy_(torch.as_tensor(obs, dtype=torch.float32))
        self.next_obs[self.ptr].copy_(torch.as_tensor(next_obs, dtype=torch.float32))
        self.act[self.ptr].copy_(torch.as_tensor(act, dtype=torch.float32))
        self.rew[self.ptr, 0] = float(rew)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return self.obs[idx], self.act[idx], self.rew[idx], self.next_obs[idx]


class SimBaV2SACAgent:
    def __init__(self, cfg: SimBaV2Config, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.obs_norm = RunningObsNorm(cfg.obs_dim).to(device)
        self.actor = SimBaV2Actor(cfg).to(device)
        self.q1 = SimBaV2Critic(cfg).to(device)
        self.q2 = SimBaV2Critic(cfg).to(device)
        self.q1_tgt = copy.deepcopy(self.q1)
        self.q2_tgt = copy.deepcopy(self.q2)
        for p in list(self.q1_tgt.parameters()) + list(self.q2_tgt.parameters()):
            p.requires_grad_(False)

        self.log_alpha = nn.Parameter(torch.tensor(pymath.log(cfg.init_temp), dtype=torch.float32, device=device))
        self.target_entropy = -float(cfg.action_dim) / 2.0
        self.dreg_bins = torch.linspace(cfg.vmin, cfg.vmax, cfg.num_bins, dtype=torch.float32, device=device)
        self.bin_size = (cfg.vmax - cfg.vmin) / (cfg.num_bins - 1)

        kw = {"foreach": True, "capturable": device.type == "cuda"}
        self.q_params = list(self.q1.parameters()) + list(self.q2.parameters())
        self.q_tgt_params = list(self.q1_tgt.parameters()) + list(self.q2_tgt.parameters())
        self.q_opt = torch.optim.Adam(self.q_params, lr=cfg.lr, **kw)
        self.pi_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr, **kw)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg.temp_lr, **kw)

        self._cg: torch.cuda.CUDAGraph | None = None
        self._s_obs: torch.Tensor | None = None
        self._s_act: torch.Tensor | None = None
        self._s_rew: torch.Tensor | None = None
        self._s_nobs: torch.Tensor | None = None
        self.total_updates = 0

    @torch.no_grad()
    def act(self, obs: np.ndarray, eval_mode: bool = False) -> np.ndarray:
        self.actor.eval()
        o = self.obs_norm(torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0))
        a, _, mu = self.actor(o)
        out = mu if eval_mode else a
        return out.squeeze(0).clamp(-1.0, 1.0).cpu().numpy()

    @torch.no_grad()
    def predict_q(self, obs: np.ndarray, act: np.ndarray) -> float:
        o = self.obs_norm(torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0))
        a = torch.as_tensor(act, dtype=torch.float32, device=self.device).unsqueeze(0)
        q1_v = two_hot_inv(self.q1(o, a), self.dreg_bins)
        q2_v = two_hot_inv(self.q2(o, a), self.dreg_bins)
        return float((0.5 * (q1_v + q2_v)).item())

    def _update_eager(self, obs: torch.Tensor, act: torch.Tensor, rew: torch.Tensor, next_obs: torch.Tensor) -> None:
        o = self.obs_norm(obs)
        no = self.obs_norm(next_obs)
        alpha = self.log_alpha.exp().detach()

        with torch.no_grad():
            na, nlogp, _ = self.actor(no)
            nq1 = two_hot_inv(self.q1_tgt(no, na), self.dreg_bins)
            nq2 = two_hot_inv(self.q2_tgt(no, na), self.dreg_bins)
            nq = torch.minimum(nq1, nq2) - alpha * nlogp
            td_tgt = rew + self.cfg.gamma * nq
            tgt_2hot = two_hot(td_tgt, self.cfg.num_bins, self.cfg.vmin, self.cfg.vmax, self.bin_size)

        l1 = F.log_softmax(self.q1(o, act), dim=-1)
        l2 = F.log_softmax(self.q2(o, act), dim=-1)
        q_loss = (-(tgt_2hot * l1).sum(dim=-1).mean() - (tgt_2hot * l2).sum(dim=-1).mean())

        self.q_opt.zero_grad(set_to_none=True)
        q_loss.backward()
        self.q_opt.step()
        self.q1.project_weights_()
        self.q2.project_weights_()

        # Actor update
        for p in self.q_params:
            p.requires_grad_(False)
        a_pi, logp_pi, _ = self.actor(o)
        q1_pi = two_hot_inv(self.q1(o, a_pi), self.dreg_bins)
        q2_pi = two_hot_inv(self.q2(o, a_pi), self.dreg_bins)
        q_pi = torch.minimum(q1_pi, q2_pi)
        pi_loss = (alpha * logp_pi - q_pi).mean()
        self.pi_opt.zero_grad(set_to_none=True)
        pi_loss.backward()
        self.pi_opt.step()
        self.actor.project_weights_()
        for p in self.q_params:
            p.requires_grad_(True)

        # Alpha update
        alpha_loss = -(self.log_alpha * (logp_pi.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()

        # Target EMA
        with torch.no_grad():
            torch._foreach_lerp_(self.q_tgt_params, self.q_params, self.cfg.tau)

    def update(self, obs: torch.Tensor, act: torch.Tensor, rew: torch.Tensor, next_obs: torch.Tensor) -> None:
        if self.device.type != "cuda":
            self._update_eager(obs, act, rew, next_obs)
            self.total_updates += 1
            return
        if self._cg is None:
            self._s_obs = obs.clone()
            self._s_act = act.clone()
            self._s_rew = rew.clone()
            self._s_nobs = next_obs.clone()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._update_eager(self._s_obs, self._s_act, self._s_rew, self._s_nobs)
            torch.cuda.current_stream().wait_stream(s)
            self._cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._cg):
                self._update_eager(self._s_obs, self._s_act, self._s_rew, self._s_nobs)
            self.total_updates += 3
        self._s_obs.copy_(obs)
        self._s_act.copy_(act)
        self._s_rew.copy_(rew)
        self._s_nobs.copy_(next_obs)
        self._cg.replay()
        self.total_updates += 1
