#!/usr/bin/env python3
"""
Faithful Strict-FP32 Decoder-Free R2-Dreamer Backbone & Atari/DMC Wrappers (AR108-14).

Matches R2-Dreamer (arXiv:2603.18202, ICLR 2026):
  - 64x64x3 RGB CNN encoder
  - GRU deterministic RSSM (d_h=512) + K=32 x C=32 discrete categorical stochastic latent
  - unimix=0.01, free_bits=1.0, KL balancing (0.5 * dyn_loss + 0.1 * rep_loss)
  - Barlow Twins redundancy-reduction objective replacing pixel decoder
  - Symlog reward head + continue head + H=15 imagined Actor-Critic
  - Supports drop-in replacement of the transition prior head with any BasePrior arm.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from treeprior_modules import (
    ActionRoutedMixturePrior,
    BasePrior,
    BlockARPrior,
    DeeperFactorizedPrior,
    FactorizedPrior,
    LatentMixturePrior,
    ProductMixturePrior,
    StateBucketedDependenceEstimator,
    TreePriorWM,
    build_depth_bounded_prim_tree,
    make_fixed_topology,
    sample_categorical_st,
    unimix_probs,
)


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * (torch.expm1(torch.abs(x)))


def resize_rgb_64(img: np.ndarray) -> np.ndarray:
    """Resize RGB uint8 frame to 64x64x3 uint8."""
    if img.shape[0] == 64 and img.shape[1] == 64:
        return img.astype(np.uint8, copy=False)
    pil = Image.fromarray(img)
    pil = pil.resize((64, 64), Image.BILINEAR)
    return np.asarray(pil, dtype=np.uint8)


class AtariEnvWrapper:
    """Non-maze Atari-100k wrapper with configurable ALE sticky action probability."""

    def __init__(self, game: str, sticky: float = 0.0, seed: int = 101, max_steps: int = 27000) -> None:
        import ale_py
        import gymnasium as gym

        gym.register_envs(ale_py)
        self.game = game
        self.sticky = float(sticky)
        self.max_steps = int(max_steps)
        self.env = gym.make(
            f"ALE/{game}-v5",
            repeat_action_probability=self.sticky,
            frameskip=4,
            full_action_space=False,
        )
        self.is_discrete = True
        self.action_dim = int(self.env.action_space.n)
        self.obs_dim = (3, 64, 64)
        self.action_limit = 1.0
        self.control_hz = 15.0  # 60Hz / frameskip 4
        self._step_count = 0
        self._base_seed = int(seed)
        self._ep_idx = 0

    def reset(self, seed: int | None = None) -> np.ndarray:
        s = self._base_seed + self._ep_idx * 997 if seed is None else int(seed)
        self._ep_idx += 1
        self._step_count = 0
        obs, _ = self.env.reset(seed=s)
        return resize_rgb_64(obs)

    def step(self, action_onehot_or_idx: np.ndarray | int) -> tuple[np.ndarray, float, bool]:
        if isinstance(action_onehot_or_idx, (int, np.integer)):
            act = int(action_onehot_or_idx)
        else:
            act = int(np.argmax(action_onehot_or_idx))
        obs, reward, term, trunc, _ = self.env.step(act)
        self._step_count += 1
        done = bool(term or trunc or self._step_count >= self.max_steps)
        return resize_rgb_64(obs), float(reward), done

    def close(self) -> None:
        self.env.close()


class DMCVisionWrapper:
    """DeepMind Control Suite visual control wrapper (clean, sticky+noise, or E>=4 per-limb multi-factor)."""

    def __init__(
        self,
        domain: str = "walker",
        task: str = "walk",
        sticky: float = 0.0,
        actuator_noise: float = 0.0,
        per_group_factors: int = 1,
        action_repeat: int = 2,
        seed: int = 101,
    ) -> None:
        from dm_control import suite

        self.domain = domain
        self.task = task
        self.sticky = float(sticky)
        self.actuator_noise = float(actuator_noise)
        self.per_group_factors = int(per_group_factors)
        self.action_repeat = int(action_repeat)
        self._base_seed = int(seed)
        self._ep_idx = 0
        self._rng = np.random.default_rng(seed)
        self.env = suite.load(domain, task, task_kwargs={"random": seed})
        spec = self.env.action_spec()
        self.is_discrete = False
        self.action_dim = int(spec.shape[0])
        self.obs_dim = (3, 64, 64)
        self.max_steps = 500  # 1000 physics steps / action_repeat 2
        self.action_limit = 1.0
        self.control_hz = 20.0
        self._prev_action = np.zeros(self.action_dim, dtype=np.float32)

    def _render(self) -> np.ndarray:
        return self.env.physics.render(height=64, width=64, camera_id=0).astype(np.uint8)

    def reset(self, seed: int | None = None) -> np.ndarray:
        from dm_control import suite

        s = self._base_seed + self._ep_idx * 997 if seed is None else int(seed)
        self._ep_idx += 1
        self._rng = np.random.default_rng(s + 17)
        self.env = suite.load(self.domain, self.task, task_kwargs={"random": s})
        self.env.reset()
        self._prev_action = np.zeros(self.action_dim, dtype=np.float32)
        return self._render()

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool]:
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0).copy()
        if self.per_group_factors > 1 and self.action_dim % self.per_group_factors == 0:
            # P0-6: E independent concurrent stochastic events (e.g. 4 independent legs on quadruped_walk)
            g_sz = self.action_dim // self.per_group_factors
            for g in range(self.per_group_factors):
                s0, s1 = g * g_sz, (g + 1) * g_sz
                if self.sticky > 0.0 and float(self._rng.random()) < self.sticky:
                    act[s0:s1] = self._prev_action[s0:s1]
                if self.actuator_noise > 0.0:
                    # Discrete binary slip/perturbation + Gaussian noise per independent limb
                    slip = 1.0 if float(self._rng.random()) < 0.5 else -1.0
                    act[s0:s1] = np.clip(
                        act[s0:s1] + slip * self.actuator_noise + self._rng.normal(0.0, 0.05, size=g_sz).astype(np.float32),
                        -1.0,
                        1.0,
                    )
        else:
            if self.sticky > 0.0 and float(self._rng.random()) < self.sticky:
                act = self._prev_action.copy()
            if self.actuator_noise > 0.0:
                act = np.clip(act + self._rng.normal(0.0, self.actuator_noise, size=act.shape).astype(np.float32), -1.0, 1.0)
        self._prev_action = act.copy()

        total_r = 0.0
        done = False
        for _ in range(self.action_repeat):
            ts = self.env.step(act)
            total_r += float(ts.reward or 0.0)
            if ts.last():
                done = True
                break
        return self._render(), total_r, done

    def close(self) -> None:
        pass


class SequenceReplayBuffer:
    """Compact multi-track uint8-image sequence replay buffer (zero cross-env boundary leakage)."""

    def __init__(self, n_envs: int, cap_per_env: int, action_dim: int) -> None:
        self.n_envs = int(n_envs)
        self.cap_per_env = int(cap_per_env)
        self.action_dim = int(action_dim)
        self.obs = np.empty((self.n_envs, self.cap_per_env, 64, 64, 3), dtype=np.uint8)
        self.actions = np.zeros((self.n_envs, self.cap_per_env, action_dim), dtype=np.float32)
        self.rewards = np.zeros((self.n_envs, self.cap_per_env), dtype=np.float32)
        self.dones = np.zeros((self.n_envs, self.cap_per_env), dtype=np.float32)
        self.is_first = np.zeros((self.n_envs, self.cap_per_env), dtype=np.float32)
        self.steps_per_env = 0
        self.ptr = 0

    @property
    def total_size(self) -> int:
        return self.n_envs * self.steps_per_env

    def add_batch(
        self,
        obs_nhwc: np.ndarray,
        actions_na: np.ndarray,
        rewards_n: np.ndarray,
        dones_n: np.ndarray,
        is_first_n: np.ndarray,
    ) -> None:
        t = self.ptr
        self.obs[:, t] = obs_nhwc
        self.actions[:, t] = actions_na
        self.rewards[:, t] = rewards_n
        self.dones[:, t] = dones_n
        self.is_first[:, t] = is_first_n
        self.ptr = (self.ptr + 1) % self.cap_per_env
        self.steps_per_env = min(self.steps_per_env + 1, self.cap_per_env)

    def sample_sequences(
        self,
        batch_size: int,
        seq_len: int,
        rng: np.random.Generator,
        device: torch.device,
        step_lo: int = 0,
        step_hi: int | None = None,
    ) -> dict[str, torch.Tensor]:
        hi = self.steps_per_env if step_hi is None else min(step_hi, self.steps_per_env)
        max_start = hi - seq_len
        if max_start <= step_lo:
            raise ValueError(f"Buffer range [{step_lo}, {hi}) too small for seq_len={seq_len}")
        env_ids = rng.integers(0, self.n_envs, size=batch_size)[:, None]
        starts = rng.integers(step_lo, max_start, size=batch_size)[:, None]
        t_idx = starts + np.arange(seq_len)[None, :]  # (B, T)

        obs_bt = self.obs[env_ids, t_idx]  # (B, T, 64, 64, 3)
        obs_t = torch.from_numpy(obs_bt).to(device=device, dtype=torch.float32).permute(0, 1, 4, 2, 3) / 255.0 - 0.5
        act_t = torch.from_numpy(self.actions[env_ids, t_idx]).to(device=device, dtype=torch.float32)
        rew_t = torch.from_numpy(self.rewards[env_ids, t_idx]).to(device=device, dtype=torch.float32)
        done_t = torch.from_numpy(self.dones[env_ids, t_idx]).to(device=device, dtype=torch.float32)
        first_t = torch.from_numpy(self.is_first[env_ids, t_idx]).to(device=device, dtype=torch.float32)
        return {"obs": obs_t, "actions": act_t, "rewards": rew_t, "dones": done_t, "is_first": first_t}


class ConvEncoder64(nn.Module):
    """4-layer DreamerV3 / R2-Dreamer CNN encoder (64x64x3 -> d_embed=512)."""

    def __init__(self, d_embed: int = 512) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, d_embed),
            nn.LayerNorm(d_embed),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-3]
        out = self.fc(self.conv(x.reshape(-1, 3, 64, 64)))
        return out.reshape(*lead, -1)


def make_prior_arm(
    arm_name: str,
    d_h: int,
    action_dim: int,
    k_slots: int = 32,
    c_classes: int = 32,
    unimix: float = 0.01,
    seed: int = 2027,
) -> BasePrior:
    if arm_name == "B0_Factorized":
        return FactorizedPrior(d_h, k_slots, c_classes, hidden_dim=512, unimix=unimix)
    if arm_name == "Veto1e_SaturatedFactorizedMLP":
        return DeeperFactorizedPrior(d_h, k_slots, c_classes, hidden_dim=1024, unimix=unimix)
    if arm_name == "TreePrior_WM_R1":
        return TreePriorWM(
            d_h, k_slots, c_classes, hidden_dim=512, rank=1, low_rank_inner=0,
            max_depth=4, max_out_degree=6, unimix=unimix, rep_parent_mode="detach", chunk_k=8, seed=seed,
        )
    if arm_name == "TreePrior_WM_R4_LowRank":
        return TreePriorWM(
            d_h, k_slots, c_classes, hidden_dim=512, rank=4, low_rank_inner=8,
            max_depth=4, max_out_degree=6, unimix=unimix, rep_parent_mode="detach", chunk_k=8, seed=seed,
        )
    if arm_name == "TreePrior_WM_R4_Full":
        return TreePriorWM(
            d_h, k_slots, c_classes, hidden_dim=512, rank=4, low_rank_inner=0,
            max_depth=4, max_out_degree=6, unimix=unimix, rep_parent_mode="detach", chunk_k=8, seed=seed,
        )
    if arm_name == "TreePrior_Unconstrained_CL":
        return TreePriorWM(
            d_h, k_slots, c_classes, hidden_dim=512, rank=1, low_rank_inner=0,
            max_depth=k_slots - 1, max_out_degree=k_slots, unimix=unimix, rep_parent_mode="detach", chunk_k=8, seed=seed,
        )
    if arm_name == "Veto1c_FixedBalancedTree":
        topo = make_fixed_topology("balanced", k=k_slots, max_depth=4, seed=seed)
        return TreePriorWM(
            d_h, k_slots, c_classes, hidden_dim=512, rank=1, low_rank_inner=0,
            max_depth=4, max_out_degree=6, unimix=unimix, fixed_topology=topo, use_detached_marginal=False,
            rep_parent_mode="detach", chunk_k=8, seed=seed,
        )
    if arm_name == "Veto1c_FixedRandTree":
        topo = make_fixed_topology("random_depth4", k=k_slots, max_depth=4, seed=seed)
        return TreePriorWM(
            d_h, k_slots, c_classes, hidden_dim=512, rank=1, low_rank_inner=0,
            max_depth=4, max_out_degree=6, unimix=unimix, fixed_topology=topo, use_detached_marginal=False,
            rep_parent_mode="detach", chunk_k=8, seed=seed,
        )
    if arm_name == "Veto1c_FixedChain":
        topo = make_fixed_topology("chain", k=k_slots, max_depth=k_slots - 1, seed=seed)
        return TreePriorWM(
            d_h, k_slots, c_classes, hidden_dim=512, rank=1, low_rank_inner=0,
            max_depth=k_slots - 1, max_out_degree=1, unimix=unimix, fixed_topology=topo, use_detached_marginal=False,
            rep_parent_mode="detach", chunk_k=8, seed=seed,
        )
    if arm_name == "Veto1c_FixedStar":
        topo = make_fixed_topology("star", k=k_slots, max_depth=1, seed=seed)
        return TreePriorWM(
            d_h, k_slots, c_classes, hidden_dim=512, rank=1, low_rank_inner=0,
            max_depth=1, max_out_degree=k_slots, unimix=unimix, fixed_topology=topo, use_detached_marginal=False,
            rep_parent_mode="detach", chunk_k=8, seed=seed,
        )
    if arm_name == "Veto1b_AnalyticMix_M4":
        return LatentMixturePrior(d_h, k_slots, c_classes, n_components=4, hidden_dim=512, delta_bottleneck=64, unimix=unimix)
    if arm_name == "Veto1b_AnalyticMix_M8":
        return LatentMixturePrior(d_h, k_slots, c_classes, n_components=8, hidden_dim=512, delta_bottleneck=64, unimix=unimix)
    if arm_name == "Veto1g_ProdMix_4x4":
        return ProductMixturePrior(d_h, k_slots, c_classes, n_groups=4, n_components=4, hidden_dim=512, delta_bottleneck=48, unimix=unimix)
    if arm_name == "Veto1d_MixturePrior_ActionRouted":
        return ActionRoutedMixturePrior(d_h, action_dim, k_slots, c_classes, n_components=4, hidden_dim=512, unimix=unimix)
    if arm_name == "Veto1a_4BlockAR":
        return BlockARPrior(d_h, k_slots, c_classes, n_blocks=4, hidden_dim=512, unimix=unimix)
    if arm_name == "Veto1f_2BlockAR":
        return BlockARPrior(d_h, k_slots, c_classes, n_blocks=2, hidden_dim=512, unimix=unimix)
    raise ValueError(f"Unknown arm_name: {arm_name}")


class R2DreamerAgent(nn.Module):
    """
    Decoder-Free R2-Dreamer (Barlow Twins RSSM + K=32xC=32 discrete latents + H=15 Actor-Critic).
    """

    def __init__(
        self,
        action_dim: int,
        is_discrete: bool,
        prior_arm_name: str = "B0_Factorized",
        d_h: int = 512,
        d_embed: int = 512,
        k_slots: int = 32,
        c_classes: int = 32,
        unimix: float = 0.01,
        free_bits: float = 1.0,
        seed: int = 101,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.is_discrete = is_discrete
        self.d_h = d_h
        self.d_embed = d_embed
        self.k_slots = k_slots
        self.c_classes = c_classes
        self.z_dim = k_slots * c_classes
        self.feat_dim = d_h + self.z_dim
        self.unimix = unimix
        self.free_bits = free_bits
        self.prior_arm_name = prior_arm_name

        self.encoder = ConvEncoder64(d_embed=d_embed)
        self.img_in = nn.Sequential(
            nn.Linear(self.z_dim + action_dim, d_h),
            nn.LayerNorm(d_h),
            nn.SiLU(),
        )
        self.gru = nn.GRUCell(d_h, d_h)
        self.post_net = nn.Sequential(
            nn.Linear(d_h + d_embed, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Linear(512, self.z_dim),
        )
        self.prior: BasePrior = make_prior_arm(
            prior_arm_name, d_h=d_h, action_dim=action_dim, k_slots=k_slots, c_classes=c_classes, unimix=unimix, seed=seed
        )

        # Barlow Twins projectors (decoder-free representation alignment, R2-Dreamer 2603.18202)
        self.bt_proj_feat = nn.Sequential(
            nn.Linear(self.feat_dim, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Linear(512, d_embed),
        )
        self.bt_proj_enc = nn.Sequential(
            nn.Linear(d_embed, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Linear(512, d_embed),
        )

        # Reward (symlog) and Continue heads
        self.reward_head = nn.Sequential(
            nn.Linear(self.feat_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )
        self.continue_head = nn.Sequential(
            nn.Linear(self.feat_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )

        # Actor & Critic
        self.actor = nn.Sequential(
            nn.Linear(self.feat_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, action_dim * (1 if is_discrete else 2)),
        )
        self.critic = nn.Sequential(
            nn.Linear(self.feat_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )

        # P0-3: Online dependence estimator with G=8 buckets and D=16 orthonormal projection (NO JL8!)
        self.dep_estimator: StateBucketedDependenceEstimator | None = None
        if isinstance(self.prior, TreePriorWM) and not self.prior.fixed_topology:
            self.dep_estimator = StateBucketedDependenceEstimator(
                d_h=d_h, k_slots=k_slots, c_classes=c_classes, n_buckets=8, jl_dim=16, ema_alpha=0.04, seed=seed
            )

    def init_state(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        h = torch.zeros(batch_size, self.d_h, device=device, dtype=torch.float32)
        z = torch.zeros(batch_size, self.k_slots, self.c_classes, device=device, dtype=torch.float32)
        return h, z

    def rss_step(
        self, h_prev: torch.Tensor, z_prev: torch.Tensor, a_prev: torch.Tensor, is_first: torch.Tensor | None = None
    ) -> torch.Tensor:
        if is_first is not None:
            keep = (1.0 - is_first).unsqueeze(-1)
            h_prev = h_prev * keep
            z_prev = z_prev * keep.unsqueeze(-1)
            a_prev = a_prev * keep
        z_flat = z_prev.reshape(z_prev.shape[0], self.z_dim)
        x = self.img_in(torch.cat([z_flat, a_prev], dim=-1))
        return self.gru(x, h_prev)

    def posterior_probs(self, h: torch.Tensor, embed: torch.Tensor) -> torch.Tensor:
        logits = self.post_net(torch.cat([h, embed], dim=-1)).reshape(*h.shape[:-1], self.k_slots, self.c_classes)
        return unimix_probs(logits, self.unimix)

    @torch.no_grad()
    def act(
        self,
        obs_hwc: np.ndarray,
        h_prev: torch.Tensor,
        z_prev: torch.Tensor,
        a_prev: torch.Tensor,
        is_first: bool,
        device: torch.device,
        explore: bool = True,
    ) -> tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-env real interaction uses posterior q(z_t | h_t, o_t) only -> exact 1.00x test-time cost."""
        obs_b = np.ascontiguousarray(obs_hwc)[None, ...]
        first_b = np.array([1.0 if is_first else 0.0], dtype=np.float32)
        a_np, h, z_oh, a_t = self.act_batch(obs_b, h_prev, z_prev, a_prev, first_b, device, explore=explore)
        return a_np[0], h, z_oh, a_t

    @torch.no_grad()
    def act_batch(
        self,
        obs_nhwc: np.ndarray,
        h_prev: torch.Tensor,
        z_prev: torch.Tensor,
        a_prev: torch.Tensor,
        is_first_n: np.ndarray,
        device: torch.device,
        explore: bool = True,
    ) -> tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Batched real environment interaction across N parallel envs (posterior only -> 1.00x test cost)."""
        n_env = obs_nhwc.shape[0]
        obs_t = torch.from_numpy(np.ascontiguousarray(obs_nhwc)).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0 - 0.5
        first_t = torch.from_numpy(np.ascontiguousarray(is_first_n)).to(device=device, dtype=torch.float32)
        h = self.rss_step(h_prev, z_prev, a_prev, first_t)
        embed = self.encoder(obs_t)
        q_probs = self.posterior_probs(h, embed)
        z_oh, _ = sample_categorical_st(q_probs)
        feat = torch.cat([h, z_oh.reshape(n_env, self.z_dim)], dim=-1)
        out = self.actor(feat)
        if self.is_discrete:
            probs = unimix_probs(out, 0.05 if explore else 0.0)
            if explore:
                idx = torch.multinomial(probs, num_samples=1).squeeze(-1)
            else:
                idx = probs.argmax(dim=-1)
            a_t = F.one_hot(idx, num_classes=self.action_dim).to(dtype=torch.float32)
            a_np = a_t.cpu().numpy()
        else:
            mean, log_std = out.chunk(2, dim=-1)
            mean = torch.tanh(mean)
            std = F.softplus(log_std).clamp(0.05, 0.6)
            a_t = torch.clamp(mean + (std * torch.randn_like(mean) if explore else 0.0), -1.0, 1.0)
            a_np = a_t.cpu().numpy()
        return a_np, h, z_oh, a_t

    def barlow_twins_loss(self, feat: torch.Tensor, embed: torch.Tensor, lam: float = 5e-3, scale: float = 0.05) -> torch.Tensor:
        """
        Decoder-free R2-Dreamer (2603.18202) Barlow Twins cross-correlation loss between [h; z] and Enc(o).
        Sum-scaled across D=512 (scale=0.05 -> ~10-30 magnitude matching DreamerV3 reconstruction vs KL
        so z_t carries full unpredictable visual innovation without posterior collapse below free_bits=1.0).
        """
        z1 = self.bt_proj_feat(feat).reshape(-1, self.d_embed)
        z2 = self.bt_proj_enc(embed).reshape(-1, self.d_embed)
        n = z1.shape[0]
        z1_n = (z1 - z1.mean(dim=0)) / (z1.std(dim=0, unbiased=False) + 1e-4)
        z2_n = (z2 - z2.mean(dim=0)) / (z2.std(dim=0, unbiased=False) + 1e-4)
        c = (z1_n.t() @ z2_n) / float(n)
        on_diag = torch.diagonal(c).add_(-1.0).pow_(2).sum()
        off_mask = ~torch.eye(self.d_embed, dtype=torch.bool, device=c.device)
        off_diag = c[off_mask].pow(2).sum()
        return scale * (on_diag + lam * off_diag)

    def world_model_step(
        self,
        batch: dict[str, torch.Tensor],
        opt_wm: torch.optim.Optimizer,
        opt_ac: torch.optim.Optimizer,
        grad_step: int,
        tree_update_interval: int = 400,
        imag_horizon: int = 15,
    ) -> dict[str, float]:
        obs = batch["obs"]  # (B, T, 3, 64, 64)
        actions = batch["actions"]  # (B, T, A)
        rewards = batch["rewards"]  # (B, T)
        dones = batch["dones"]  # (B, T)
        is_first = batch["is_first"]  # (B, T)
        bsz, t_len = obs.shape[:2]
        device = obs.device

        embeds = self.encoder(obs)  # (B, T, d_embed)
        h, z = self.init_state(bsz, device)
        a_prev = torch.zeros(bsz, self.action_dim, device=device, dtype=torch.float32)

        h_list, z_list, q_list, aprev_list = [], [], [], []
        for t in range(t_len):
            h = self.rss_step(h, z, a_prev, is_first[:, t])
            q_probs = self.posterior_probs(h, embeds[:, t])
            z, _ = sample_categorical_st(q_probs)
            h_list.append(h)
            z_list.append(z)
            q_list.append(q_probs)
            aprev_list.append(a_prev)
            a_prev = actions[:, t]

        h_seq = torch.stack(h_list, dim=1)  # (B, T, d_h)
        z_seq = torch.stack(z_list, dim=1)  # (B, T, K, C)
        q_seq = torch.stack(q_list, dim=1)  # (B, T, K, C)
        aprev_seq = torch.stack(aprev_list, dim=1)  # (B, T, A)
        feat_seq = torch.cat([h_seq, z_seq.reshape(bsz, t_len, self.z_dim)], dim=-1)

        # KL loss with free_bits=1.0 and KL balancing (0.5 dyn + 0.1 rep)
        dyn_raw, rep_raw = self.prior.kl_dyn_and_rep(h_seq, q_seq, prev_action=aprev_seq)
        dyn_loss = torch.clamp(dyn_raw, min=self.free_bits).mean()
        rep_loss = torch.clamp(rep_raw, min=self.free_bits).mean()
        aux_loss = self.prior.extra_aux_loss(h_seq, q_seq)

        # Barlow Twins + Reward (symlog) + Continue losses
        bt_loss = self.barlow_twins_loss(feat_seq, embeds)
        rew_pred = self.reward_head(feat_seq).squeeze(-1)
        rew_loss = F.mse_loss(rew_pred, symlog(rewards))
        cont_logit = self.continue_head(feat_seq).squeeze(-1)
        cont_loss = F.binary_cross_entropy_with_logits(cont_logit, 1.0 - dones)

        wm_loss = bt_loss + rew_loss + cont_loss + 0.5 * dyn_loss + 0.1 * rep_loss + aux_loss
        opt_wm.zero_grad(set_to_none=True)
        wm_loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), 100.0)
        opt_wm.step()

        # Update online dependence estimator & tree topology (if dynamic TreePriorWM)
        swapped_count = 0
        if self.dep_estimator is not None and isinstance(self.prior, TreePriorWM):
            with torch.no_grad():
                p_marg = self.prior.marginal_probs(h_seq)
                self.dep_estimator.update(h_seq, q_seq, p_marg)
            if grad_step > 0 and grad_step % tree_update_interval == 0:
                s_mat = self.dep_estimator.score_matrix()
                tree_info = build_depth_bounded_prim_tree(
                    s_mat,
                    max_depth=self.prior.max_depth,
                    max_out_degree=self.prior.max_out_degree,
                    prev_parents=self.prior.parents_list,
                    prev_root=self.prior.root,
                    hysteresis=1.25,
                )
                swapped = self.prior.apply_topology_update(
                    tree_info["root"], tree_info["parents"], optimizer=opt_wm, seed=grad_step + 17
                )
                swapped_count = len(swapped)

        # H=15 Open-loop Imagination Actor-Critic Update
        with torch.no_grad():
            n_start = min(bsz * 4, bsz * t_len)
            h_im = h_seq.detach().reshape(-1, self.d_h)[:n_start]
            z_im = z_seq.detach().reshape(-1, self.k_slots, self.c_classes)[:n_start]

        im_feats, im_logps, im_ents = [], [], []
        for _ in range(imag_horizon):
            feat_im = torch.cat([h_im, z_im.reshape(n_start, self.z_dim)], dim=-1)
            im_feats.append(feat_im)
            a_out = self.actor(feat_im)
            if self.is_discrete:
                probs = unimix_probs(a_out, 0.01)
                a_st, a_idx = sample_categorical_st(probs)
                lp = torch.log(torch.clamp(probs, min=1e-12)).gather(-1, a_idx.unsqueeze(-1)).squeeze(-1)
                ent = -(probs * torch.log(torch.clamp(probs, min=1e-12))).sum(dim=-1)
                a_im = a_st
            else:
                mean, log_std = a_out.chunk(2, dim=-1)
                mean = torch.tanh(mean)
                std = F.softplus(log_std).clamp(0.05, 0.6)
                eps = torch.randn_like(mean)
                a_im = torch.clamp(mean + std * eps, -1.0, 1.0)
                # Sum log-prob over action dimensions (strict G20 compliance: .sum not .mean!)
                lp = (-0.5 * (((a_im - mean) / std) ** 2 + 2.0 * torch.log(std) + math.log(2.0 * math.pi))).sum(dim=-1)
                ent = (0.5 + 0.5 * math.log(2.0 * math.pi) + torch.log(std)).sum(dim=-1)
            im_logps.append(lp)
            im_ents.append(ent)
            with torch.no_grad():
                h_im = self.rss_step(h_im, z_im, a_im.detach())
                z_im, _ = self.prior.sample(h_im, prev_action=a_im.detach())

        im_feats_t = torch.stack(im_feats, dim=0)  # (H, N, F)
        im_logps_t = torch.stack(im_logps, dim=0)  # (H, N)
        im_ents_t = torch.stack(im_ents, dim=0)  # (H, N)

        with torch.no_grad():
            im_rew = symexp(self.reward_head(im_feats_t).squeeze(-1))  # (H, N)
            im_cont = torch.sigmoid(self.continue_head(im_feats_t).squeeze(-1)) * 0.99
            im_val_det = self.critic(im_feats_t).squeeze(-1)
            # Lambda-returns (lam=0.95)
            rets = torch.zeros_like(im_rew)
            nxt = im_val_det[-1]
            for t in reversed(range(imag_horizon)):
                rets[t] = im_rew[t] + im_cont[t] * (0.05 * im_val_det[t] + 0.95 * nxt)
                nxt = rets[t]
            adv = rets - im_val_det
            adv = (adv - adv.mean()) / (adv.std() + 1e-5)

        val_pred = self.critic(im_feats_t.detach()).squeeze(-1)
        critic_loss = F.mse_loss(val_pred, rets.detach())
        actor_loss = -(im_logps_t * adv.detach()).mean() - 3e-4 * im_ents_t.mean()
        ac_loss = actor_loss + critic_loss
        opt_ac.zero_grad(set_to_none=True)
        ac_loss.backward()
        nn.utils.clip_grad_norm_(list(self.actor.parameters()) + list(self.critic.parameters()), 100.0)
        opt_ac.step()

        return {
            "kl_raw": float(dyn_raw.mean().item()),
            "bt_loss": float(bt_loss.item()),
            "rew_loss": float(rew_loss.item()),
            "swapped_count": float(swapped_count),
        }

    @torch.no_grad()
    def extract_posterior_trajectories(
        self,
        buf: SequenceReplayBuffer,
        n_seqs: int,
        seq_len: int,
        step_lo: int,
        step_hi: int,
        rng: np.random.Generator,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Run frozen encoder + GRU + posterior on sequences from [step_lo, step_hi)."""
        self.eval()
        batch = buf.sample_sequences(n_seqs, seq_len, rng=rng, device=device, step_lo=step_lo, step_hi=step_hi)
        obs = batch["obs"]
        actions = batch["actions"]
        rewards = batch["rewards"]
        is_first = batch["is_first"]
        bsz, t_len = obs.shape[:2]

        embeds = self.encoder(obs)
        h, z = self.init_state(bsz, device)
        a_prev = torch.zeros(bsz, self.action_dim, device=device, dtype=torch.float32)
        h_list, z_list, q_list, aprev_list = [], [], [], []
        for t in range(t_len):
            h = self.rss_step(h, z, a_prev, is_first[:, t])
            q_probs = self.posterior_probs(h, embeds[:, t])
            z, _ = sample_categorical_st(q_probs)
            h_list.append(h)
            z_list.append(z)
            q_list.append(q_probs)
            aprev_list.append(a_prev)
            a_prev = actions[:, t]

        return {
            "h": torch.stack(h_list, dim=1),  # (B, T, d_h)
            "z": torch.stack(z_list, dim=1),  # (B, T, K, C)
            "q": torch.stack(q_list, dim=1),  # (B, T, K, C)
            "actions": actions,  # (B, T, A)
            "prev_actions": torch.stack(aprev_list, dim=1),  # (B, T, A)
            "rewards": rewards,  # (B, T)
            "is_first": is_first,  # (B, T)
            "embeds": embeds,  # (B, T, d_embed)
        }


@torch.no_grad()
def evaluate_open_loop_h15_and_chimera(
    agent: R2DreamerAgent,
    prior: BasePrior,
    val_traj: dict[str, torch.Tensor],
    top_pairs: list[tuple[int, int]],
    horizon: int = 15,
) -> dict[str, float]:
    """
    Open-loop H=15 imagination audit:
      - Start at real (h_t, z_t) at t=4 (warmed-up hidden state), roll out H=15 steps using real actions
        and sampling z_{t+k} ~ prior(. | h_hat_{t+k}).
      - Measure:
        (1) h15_nll_nats: mean step-wise -log p_arm(z_real_argmax | h_hat_{t+k}) across H=15
        (2) h15_reward_symlog_mse: MSE between reward_head([h_hat, z_hat]) and symlog(real_reward)
        (3) h15_h_cosine_dist: 1 - cos(h_hat, h_real)
        (4) chimera_oos_rate & pairwise_joint_tv on top-10 correlated slot pairs!
    """
    agent.eval()
    prior.eval()
    h_real = val_traj["h"]  # (B, T, d_h)
    z_real = val_traj["z"]  # (B, T, K, C)
    q_real = val_traj["q"]  # (B, T, K, C)
    actions = val_traj["actions"]  # (B, T, A)
    rewards = val_traj["rewards"]  # (B, T)
    is_first = val_traj["is_first"]  # (B, T)
    bsz, t_len = h_real.shape[:2]

    t0 = 4
    h_end = min(t0 + horizon, t_len)
    actual_h = h_end - t0

    # Filter sequences with no episode reset inside [t0, h_end)
    valid_mask = (is_first[:, t0:h_end].sum(dim=1) == 0.0)
    if int(valid_mask.sum().item()) < 16:
        valid_mask = torch.ones(bsz, dtype=torch.bool, device=h_real.device)

    h_im = h_real[valid_mask, t0 - 1].clone()
    z_im = z_real[valid_mask, t0 - 1].clone()
    a_prev = actions[valid_mask, t0 - 1].clone()
    h_gt = h_real[valid_mask, t0:h_end]
    q_gt = q_real[valid_mask, t0:h_end]
    r_gt = symlog(rewards[valid_mask, t0:h_end])
    act_seq = actions[valid_mask, t0:h_end]
    n_seq = h_im.shape[0]

    nll_steps, rew_mses, cos_dists = [], [], []
    sampled_idx_list = []
    real_idx_list = []

    for k in range(actual_h):
        h_im = agent.rss_step(h_im, z_im, a_prev)
        # Real posterior sample for exact token NLL and pairwise distribution comparison
        _, z_real_idx = sample_categorical_st(q_gt[:, k])
        lp = prior.log_prob_of_tokens(h_im, z_real_idx, prev_action=a_prev)
        nll_steps.append(float((-lp).mean().item()))

        z_im, z_im_idx = prior.sample(h_im, prev_action=a_prev)
        sampled_idx_list.append(z_im_idx)
        real_idx_list.append(z_real_idx)

        feat_im = torch.cat([h_im, z_im.reshape(n_seq, agent.z_dim)], dim=-1)
        rew_p = agent.reward_head(feat_im).squeeze(-1)
        rew_mses.append(float(F.mse_loss(rew_p, r_gt[:, k]).item()))
        cos = F.cosine_similarity(h_im, h_gt[:, k], dim=-1)
        cos_dists.append(float((1.0 - cos).mean().item()))
        a_prev = act_seq[:, k]

    # Chimera audit on top correlated slot pairs across all H imagined steps vs real validation posteriors
    # Also compute 1-step conditioned chimera rate on exact real h_gt (isolating prior correlation from rollout drift)
    z_im_1step_oh, z_im_1step_idx = prior.sample(
        h_gt.reshape(-1, agent.d_h),
        prev_action=val_traj["prev_actions"][valid_mask, t0:h_end].reshape(-1, agent.action_dim),
    )
    _, z_gt_1step_idx = sample_categorical_st(q_gt.reshape(-1, agent.k_slots, agent.c_classes))

    c_classes = agent.c_classes
    im_all = torch.cat(sampled_idx_list, dim=0).cpu().numpy()  # (H*N, K)
    gt_all = torch.cat(real_idx_list, dim=0).cpu().numpy()  # (H*N, K)
    im_1s = z_im_1step_idx.cpu().numpy()
    gt_1s = z_gt_1step_idx.cpu().numpy()

    def _pair_chimera_metrics(real_tok: np.ndarray, samp_tok: np.ndarray) -> tuple[float, float]:
        oos_rates = []
        tv_dists = []
        for (i, j) in top_pairs:
            # Empirical 2D joint table (C, C)
            ri, rj = real_tok[:, i], real_tok[:, j]
            si, sj = samp_tok[:, i], samp_tok[:, j]
            real_joint = np.zeros((c_classes, c_classes), dtype=np.float64)
            np.add.at(real_joint, (ri, rj), 1.0)
            real_joint /= max(1.0, real_joint.sum())

            samp_joint = np.zeros((c_classes, c_classes), dtype=np.float64)
            np.add.at(samp_joint, (si, sj), 1.0)
            samp_joint /= max(1.0, samp_joint.sum())

            tv = 0.5 * float(np.abs(real_joint - samp_joint).sum())
            tv_dists.append(tv)

            # Out-of-support chimera cells: real joint prob < 0.002 while marginals are active (>= 0.02)
            marg_i = real_joint.sum(axis=1, keepdims=True)
            marg_j = real_joint.sum(axis=0, keepdims=True)
            chimera_mask = (real_joint < 0.002) & (marg_i >= 0.02) & (marg_j >= 0.02)
            if chimera_mask.any():
                oos_rates.append(float(samp_joint[chimera_mask].sum()))
            else:
                oos_rates.append(float(samp_joint[real_joint < 0.002].sum()))
        return float(np.mean(oos_rates)) if oos_rates else 0.0, float(np.mean(tv_dists)) if tv_dists else 0.0

    chimera_h15_oos, pair_h15_tv = _pair_chimera_metrics(gt_all, im_all)
    chimera_1step_oos, pair_1step_tv = _pair_chimera_metrics(gt_1s, im_1s)

    return {
        "h15_nll_nats": float(np.mean(nll_steps)),
        "h15_reward_symlog_mse": float(np.mean(rew_mses)),
        "h15_h_cosine_dist": float(np.mean(cos_dists)),
        "chimera_h15_oos_rate": chimera_h15_oos,
        "pairwise_h15_tv": pair_h15_tv,
        "chimera_1step_oos_rate": chimera_1step_oos,
        "pairwise_1step_tv": pair_1step_tv,
    }
