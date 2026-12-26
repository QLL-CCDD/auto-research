"""Core implementation of ShiftReg-WM and delayed RL baselines on NM512/r2dreamer.

Strictly FP32 (torch.float32, allow_tf32=False, cudnn.allow_tf32=False).
Uses verbatim NM512/r2dreamer modules (RSSM, MultiEncoder, MLPHead, Projector,
ReturnEMA, LaProp, clip_grad_agc_, distributions, tools) with zero bfloat16 autocast
and zero privileged simulator state at deployment.
"""

from __future__ import annotations

import copy
import math
import sys
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR


def load_r2dreamer_modules(r2dreamer_dir: str | Path) -> dict[str, Any]:
    """Import verbatim NM512/r2dreamer modules from the specified directory."""
    r2_path = str(Path(r2dreamer_dir).resolve())
    if r2_path not in sys.path:
        sys.path.insert(0, r2_path)
    import distributions as r2_dists
    import networks as r2_networks
    import optim as r2_optim
    import rssm as r2_rssm
    import tools as r2_tools

    return {
        "rssm": r2_rssm,
        "networks": r2_networks,
        "distributions": r2_dists,
        "optim": r2_optim,
        "tools": r2_tools,
    }


def sample_monotonic_arrival_ages(
    num_trajs: int,
    horizon: int,
    d_max: int,
    rng: np.random.Generator,
    init_ages: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorized exact monotonic latest-arrived age Markov chain d^eff_{0:horizon-1}.

    At each step t, observation o_t is emitted with exogenous delay d_tilde_t ~ Uniform{0..d_max},
    arriving at time t + d_tilde_t. The latest arrived observation timestamp is:
        tau*(t) = max{tau <= t : tau + d_tilde_tau <= t}
    giving d^eff_t = t - tau*(t) satisfying 0 <= d^eff_t <= d_max and
    d^eff_{t+1} <= d^eff_t + 1 identically.

    If init_ages is provided (shape (num_trajs,)), pending unarrived emissions from
    tau in {-init_ages+1 .. 0} are conditioned on not having arrived by h=0, i.e.,
    arrival time ~ Uniform{1 .. tau + d_max}.
    """
    out = np.zeros((num_trajs, horizon), dtype=np.int64)
    if d_max <= 0:
        return out

    if init_ages is None:
        d_tilde = rng.integers(0, d_max + 1, size=(num_trajs, horizon), dtype=np.int64)
        d_tilde[:, 0] = 0  # o_0 arrives immediately at t=0 (zero t=0 leakage)
        taus_all = np.arange(horizon, dtype=np.int64)[None, :]
        arr = taus_all + d_tilde
        latest = np.zeros((num_trajs,), dtype=np.int64)
        for t in range(1, horizon):
            lo = max(0, t - d_max)
            mask = arr[:, lo : t + 1] <= t
            taus = np.arange(lo, t + 1, dtype=np.int64)[None, :]
            cand = np.where(mask, taus, -1).max(axis=1)
            latest = np.maximum(latest, cand)
            out[:, t] = t - latest
        return out

    init_ages = np.clip(np.asarray(init_ages, dtype=np.int64), 0, d_max)
    assert init_ages.shape == (num_trajs,)
    # Emissions tau in [-d_max, horizon - 1] mapped to index idx = tau + d_max
    total_len = d_max + horizon
    taus_grid = np.arange(-d_max, horizon, dtype=np.int64)[None, :]  # (1, total_len)
    arr = np.full((num_trajs, total_len), horizon + d_max + 5, dtype=np.int64)

    # 1. tau <= -d0 already arrived by h=0
    arrived_init = taus_grid <= (-init_ages[:, None])
    arr[arrived_init] = 0

    # 2. Pending in-flight emissions: -d0 < tau <= 0 (only when d0 > 0)
    pending_mask = (taus_grid > (-init_ages[:, None])) & (taus_grid <= 0)
    if np.any(pending_mask):
        # Conditioned on tau + d_tilde >= 1 and d_tilde <= d_max => arr in {1 .. tau + d_max}
        hi_grid = np.maximum(taus_grid + d_max, 1)
        rand_arr = rng.integers(1, hi_grid + 1, size=(num_trajs, total_len), dtype=np.int64)
        arr[pending_mask] = rand_arr[pending_mask]

    # 3. Future emissions: tau >= 1 => d_tilde ~ Uniform{0..d_max}
    fut_d = rng.integers(0, d_max + 1, size=(num_trajs, max(horizon - 1, 0)), dtype=np.int64)
    if horizon > 1:
        arr[:, d_max + 1 :] = np.arange(1, horizon, dtype=np.int64)[None, :] + fut_d

    # Exact latest arrived tau*(h) for h = 0 .. horizon - 1
    for h in range(horizon):
        idx_lo = h  # tau = h - d_max
        idx_hi = h + d_max + 1  # tau = h (inclusive)
        mask = arr[:, idx_lo:idx_hi] <= h
        taus = np.arange(h - d_max, h + 1, dtype=np.int64)[None, :]
        latest = np.where(mask, taus, -d_max - 1).max(axis=1)
        out[:, h] = h - latest
    return out


def compute_stationary_arrival_probs(d_max: int, n_steps: int = 20000, seed: int = 0) -> np.ndarray:
    """Empirical stationary distribution of d^eff_t under Uniform{0..d_max} emission delays."""
    rng = np.random.default_rng(seed)
    ages = sample_monotonic_arrival_ages(1, n_steps, d_max, rng, init_ages=None)[0, 500:]
    counts = np.bincount(ages, minlength=d_max + 1).astype(np.float64)
    return counts / counts.sum()


class DelayedStochasticMujocoEnv:
    """Stochastic delayed MuJoCo wrapper with exact monotonic arrival-age channel.

    Zero privileged simulator state is exposed to the agent at decision time:
    step() returns only newly arrived observations up to tau*(t), the latest
    arrived observation o_{tau*(t)}, buffered actions a_{tau*(t):t-1}, and d^eff_t.
    Ground-truth observations o_t are recorded into the retroactive replay buffer
    strictly as a training-time replay archive (never queried for acting).
    """

    def __init__(
        self,
        env_id: str = "Hopper-v4",
        d_max: int = 8,
        action_noise_alpha: float = 0.3,
        max_steps: int = 1000,
        seed: int = 101,
    ):
        self.env_id = env_id
        self.d_max = int(d_max)
        self.action_noise_alpha = float(action_noise_alpha)
        self.max_steps = int(max_steps)
        self.env = gym.make(env_id)
        self.obs_dim = int(self.env.observation_space.shape[0])
        self.act_dim = int(self.env.action_space.shape[0])
        self.action_limit = float(np.max(np.abs(self.env.action_space.high)))
        self.dt = float(getattr(self.env.unwrapped, "dt", 0.008))
        self.control_hz = round(1.0 / self.dt, 4)
        self.rng = np.random.default_rng(seed)

        self._t = 0
        self._latest_arrived_t = 0
        self._obs_history: list[np.ndarray] = []
        self._act_history: list[np.ndarray] = []
        self._arrival_schedule: dict[int, list[int]] = {}

    def arm_config(self) -> dict[str, Any]:
        return {
            "env_id": self.env_id,
            "action_dim": self.act_dim,
            "obs_dim": self.obs_dim,
            "max_steps": self.max_steps,
            "action_limit": self.action_limit,
            "control_hz": self.control_hz,
            "d_max": self.d_max,
            "action_noise_alpha": self.action_noise_alpha,
        }

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        if seed is not None:
            self.rng = np.random.default_rng(seed + 100003)
            obs, _ = self.env.reset(seed=int(seed))
        else:
            obs, _ = self.env.reset()
        obs = np.asarray(obs, dtype=np.float32)
        self._t = 0
        self._latest_arrived_t = 0
        self._obs_history = [obs.copy()]
        self._act_history = []
        self._arrival_schedule = {}
        return self._build_agent_packet(newly_arrived=[(0, obs.copy())], true_obs=obs.copy())

    def _build_agent_packet(
        self,
        newly_arrived: list[tuple[int, np.ndarray]],
        true_obs: np.ndarray,
    ) -> dict[str, Any]:
        d_eff = self._t - self._latest_arrived_t
        act_buf = np.zeros((self.d_max, self.act_dim), dtype=np.float32)
        act_mask = np.zeros((self.d_max,), dtype=np.float32)
        if d_eff > 0:
            # Ordered from oldest (tau*) to newest (t-1)
            for k in range(d_eff):
                act_buf[k] = self._act_history[self._latest_arrived_t + k]
                act_mask[k] = 1.0
        return {
            "delayed_obs": self._obs_history[self._latest_arrived_t].copy(),
            "act_buf": act_buf,
            "act_mask": act_mask,
            "d_eff": int(d_eff),
            "latest_arrived_t": int(self._latest_arrived_t),
            "step_t": int(self._t),
            "newly_arrived": newly_arrived,
            "replay_obs": true_obs,  # only for retroactive replay archive, never for acting
        }

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        act_cmd = np.clip(np.asarray(action, dtype=np.float32), -self.action_limit, self.action_limit)
        if self.action_noise_alpha > 0.0:
            noise = self.rng.normal(0.0, self.action_noise_alpha, size=act_cmd.shape).astype(np.float32)
            act_exec = np.clip(act_cmd + noise, -self.action_limit, self.action_limit)
        else:
            act_exec = act_cmd

        obs, reward, terminated, truncated, info = self.env.step(act_exec)
        obs = np.asarray(obs, dtype=np.float32)
        self._act_history.append(act_cmd.copy())
        self._t += 1
        self._obs_history.append(obs.copy())
        if self._t >= self.max_steps:
            truncated = True

        prev_latest = self._latest_arrived_t
        if self.d_max > 0:
            d_tilde = int(self.rng.integers(0, self.d_max + 1))
        else:
            d_tilde = 0
        arr_t = self._t + d_tilde
        if arr_t == self._t:
            self._latest_arrived_t = self._t
        else:
            self._arrival_schedule.setdefault(arr_t, []).append(self._t)
        if self._t in self._arrival_schedule:
            self._latest_arrived_t = max(self._latest_arrived_t, max(self._arrival_schedule.pop(self._t)))

        # Strictly causal newly arrived observations between prev_latest+1 and latest_arrived_t
        newly_arrived: list[tuple[int, np.ndarray]] = []
        for tau in range(prev_latest + 1, self._latest_arrived_t + 1):
            newly_arrived.append((tau, self._obs_history[tau].copy()))

        packet = self._build_agent_packet(newly_arrived=newly_arrived, true_obs=obs.copy())
        return packet, float(reward), bool(terminated), bool(truncated), info

    def close(self) -> None:
        self.env.close()


class EpisodeReplayBuffer:
    """Retroactive sequence replay buffer storing complete arrived trajectories for RSSM."""

    def __init__(self, obs_dim: int, act_dim: int, max_episodes: int = 2000, seed: int = 101):
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.max_episodes = int(max_episodes)
        self.rng = np.random.default_rng(seed)
        self.episodes: list[dict[str, np.ndarray]] = []
        self.total_steps = 0

    def add_episode(
        self,
        obs_list: list[np.ndarray],
        prev_act_list: list[np.ndarray],
        rew_list: list[float],
        is_first_list: list[bool],
        is_last_list: list[bool],
        is_term_list: list[bool],
    ) -> None:
        ep = {
            "state": np.asarray(obs_list, dtype=np.float32),
            "action": np.asarray(prev_act_list, dtype=np.float32),
            "reward": np.asarray(rew_list, dtype=np.float32)[:, None],
            "is_first": np.asarray(is_first_list, dtype=np.bool_),
            "is_last": np.asarray(is_last_list, dtype=np.bool_),
            "is_terminal": np.asarray(is_term_list, dtype=np.bool_),
        }
        self.episodes.append(ep)
        self.total_steps += len(obs_list)
        while len(self.episodes) > self.max_episodes:
            old = self.episodes.pop(0)
            self.total_steps -= len(old["state"])

    def sample_sequences(
        self,
        batch_size: int,
        seq_len: int,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Sample (B, T) sequences concatenating across episode boundaries when needed."""
        assert len(self.episodes) > 0
        lengths = np.array([len(e["state"]) for e in self.episodes], dtype=np.float64)
        probs = lengths / lengths.sum()

        out_state = np.zeros((batch_size, seq_len, self.obs_dim), dtype=np.float32)
        out_action = np.zeros((batch_size, seq_len, self.act_dim), dtype=np.float32)
        out_reward = np.zeros((batch_size, seq_len, 1), dtype=np.float32)
        out_first = np.zeros((batch_size, seq_len), dtype=np.bool_)
        out_last = np.zeros((batch_size, seq_len), dtype=np.bool_)
        out_term = np.zeros((batch_size, seq_len), dtype=np.bool_)

        for b in range(batch_size):
            filled = 0
            ep_idx = int(self.rng.choice(len(self.episodes), p=probs))
            ep = self.episodes[ep_idx]
            ep_len = len(ep["state"])
            if ep_len >= seq_len:
                start = int(self.rng.integers(0, ep_len - seq_len + 1))
            else:
                start = 0
            while filled < seq_len:
                take = min(seq_len - filled, ep_len - start)
                sl = slice(filled, filled + take)
                esl = slice(start, start + take)
                out_state[b, sl] = ep["state"][esl]
                out_action[b, sl] = ep["action"][esl]
                out_reward[b, sl] = ep["reward"][esl]
                out_first[b, sl] = ep["is_first"][esl]
                out_last[b, sl] = ep["is_last"][esl]
                out_term[b, sl] = ep["is_terminal"][esl]
                filled += take
                if filled < seq_len:
                    ep_idx = int(self.rng.choice(len(self.episodes), p=probs))
                    ep = self.episodes[ep_idx]
                    ep_len = len(ep["state"])
                    start = 0

        return {
            "state": torch.as_tensor(out_state, dtype=torch.float32, device=device),
            "action": torch.as_tensor(out_action, dtype=torch.float32, device=device),
            "reward": torch.as_tensor(out_reward, dtype=torch.float32, device=device),
            "is_first": torch.as_tensor(out_first, dtype=torch.bool, device=device),
            "is_last": torch.as_tensor(out_last, dtype=torch.bool, device=device),
            "is_terminal": torch.as_tensor(out_term, dtype=torch.bool, device=device),
        }


def build_r2dreamer_config(
    device: str = "cuda:0",
    deter: int = 512,
    hidden: int = 256,
    units: int = 256,
    stoch: int = 32,
    discrete: int = 16,
    imag_horizon: int = 15,
    lr: float = 1e-4,
    warmup: int = 200,
    rep_loss: str = "r2dreamer",
) -> SimpleNamespace:
    """Compact proprioceptive NM512/r2dreamer config matching AR109-08 scope.json."""
    return SimpleNamespace(
        device=device,
        rep_loss=rep_loss,
        act_entropy=3e-4,
        kl_free=1.0,
        imag_horizon=imag_horizon,
        horizon=333,
        lamb=0.95,
        lr=lr,
        agc=0.3,
        pmin=1e-3,
        eps=1e-20,
        beta1=0.9,
        beta2=0.999,
        warmup=warmup,
        slow_target_update=1,
        slow_target_fraction=0.02,
        r2dreamer=SimpleNamespace(lambd=5e-4),
        loss_scales={
            "barlow": 0.05,
            "recon": 1.0,
            "rew": 1.0,
            "con": 1.0,
            "dyn": 1.0,
            "rep": 0.1,
            "policy": 1.0,
            "value": 1.0,
            "repval": 0.3,
        },
        rssm=SimpleNamespace(
            stoch=stoch,
            deter=deter,
            hidden=hidden,
            discrete=discrete,
            img_layers=2,
            obs_layers=1,
            dyn_layers=1,
            blocks=8,
            act="SiLU",
            norm=True,
            unimix_ratio=0.01,
            initial="learned",
            device=device,
        ),
        encoder=SimpleNamespace(
            mlp_keys=".*",
            cnn_keys="$^",
            mlp=SimpleNamespace(
                shape=None,
                layers=3,
                units=units,
                act="SiLU",
                norm=True,
                device=device,
                outscale=None,
                symlog_inputs=True,
                name="mlp_encoder",
            ),
            cnn=SimpleNamespace(act="SiLU", norm=True, kernel_size=5, minres=4, depth=16, mults=[2, 3, 4, 4]),
        ),
        reward=SimpleNamespace(
            shape=(255,),
            layers=1,
            units=units,
            act="SiLU",
            norm=True,
            dist=SimpleNamespace(name="symexp_twohot", bin_num=255),
            outscale=0.0,
            device=device,
            symlog_inputs=False,
            name="reward",
        ),
        cont=SimpleNamespace(
            shape=(1,),
            layers=1,
            units=units,
            act="SiLU",
            norm=True,
            dist=SimpleNamespace(name="binary"),
            outscale=1.0,
            device=device,
            symlog_inputs=False,
            name="cont",
        ),
        actor=SimpleNamespace(
            shape=None,
            layers=3,
            units=units,
            act="SiLU",
            norm=True,
            device=device,
            dist=SimpleNamespace(name="bounded_normal", min_std=0.1, max_std=1.0),
            outscale=0.01,
            symlog_inputs=False,
            name="actor",
        ),
        critic=SimpleNamespace(
            shape=(255,),
            layers=3,
            units=units,
            act="SiLU",
            norm=True,
            device=device,
            dist=SimpleNamespace(name="symexp_twohot", bin_num=255),
            outscale=0.0,
            device_type=device,
            symlog_inputs=False,
            name="value",
        ),
    )


def moment_pool_belief(
    particle_feats: torch.Tensor,
    d_eff: torch.Tensor,
    d_max: int,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Permutation-invariant K-particle moment pooling phi_bel(b) = [mu, sigma, d_eff/D_max].

    Args:
        particle_feats: (..., K, F) tensor of K independent latent particle features.
        d_eff: (...,) integer/float effective arrival ages.
        d_max: maximum delay D_max.

    Returns:
        phi_bel: (..., 2*F + 1)
        mu: (..., F)
        sigma: (..., F)
    """
    k_count = particle_feats.shape[-2]
    mu = particle_feats.mean(dim=-2)
    if k_count >= 2:
        diff = particle_feats - mu.unsqueeze(-2)
        var = (diff * diff).sum(dim=-2) / float(k_count - 1)
        sigma = torch.sqrt(var + eps)
    else:
        sigma = torch.zeros_like(mu)
    d_norm = (d_eff.to(dtype=mu.dtype) / float(max(d_max, 1))).unsqueeze(-1)
    phi_bel = torch.cat([mu, sigma, d_norm], dim=-1)
    return phi_bel, mu, sigma


class ShiftRegDreamerAgent(nn.Module):
    """Strict-FP32 NM512/r2dreamer agent supporting all 4 delayed world-model arms.

    Modes:
      - 'B0_DA_Dreamer_K1': Single-track delayed imagination, K=1, repval disabled (0.0).
      - 'B0_DA_Dreamer_K1_repval_restored': Single-track delayed imagination, K=1, repval restored (0.3).
      - 'Veto1d_TwoTrack_OpenLoop': Two-track decoupling (Track 1 plant, Track 2 K=2 pure open-loop
        with zero shift register), moment-pooled belief actor, joint plant-belief asymmetric critic,
        repval restored (0.3).
      - 'ShiftReg_WM_K2': Full ShiftReg-WM with vectorized Causal Shift Register (lanes 1..D_max, K=2),
        exact monotonic arrival-age Markov chain, moment-pooled belief actor, joint plant-belief
        asymmetric critic, and restored repval (0.3).
    """

    def __init__(
        self,
        mode: str,
        obs_dim: int,
        act_dim: int,
        r2_mods: dict[str, Any],
        d_max: int = 8,
        k_starts: int = 16,
        k_particles: int = 2,
        deter: int = 512,
        hidden: int = 256,
        units: int = 256,
        stoch: int = 32,
        discrete: int = 16,
        imag_horizon: int = 15,
        lr: float = 1e-4,
        warmup: int = 200,
        use_fused_adam: bool = False,
        device: str = "cuda:0",
        seed: int = 101,
    ):
        super().__init__()
        assert mode in (
            "B0_DA_Dreamer_K1",
            "B0_DA_Dreamer_K1_repval_restored",
            "Veto1d_TwoTrack_OpenLoop",
            "ShiftReg_WM_K2",
        ), f"Unknown mode: {mode}"
        self.mode = mode
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.d_max = int(d_max)
        self.k_starts = int(k_starts)
        self.k_particles = int(k_particles) if mode in ("Veto1d_TwoTrack_OpenLoop", "ShiftReg_WM_K2") else 1
        self.device = torch.device(device)
        self.r2 = r2_mods
        self.np_rng = np.random.default_rng(seed + 7919)
        self.stationary_d_probs = compute_stationary_arrival_probs(d_max=self.d_max, seed=seed + 17)

        cfg = build_r2dreamer_config(
            device=device,
            deter=deter,
            hidden=hidden,
            units=units,
            stoch=stoch,
            discrete=discrete,
            imag_horizon=imag_horizon,
            lr=lr,
            warmup=warmup,
            rep_loss="r2dreamer",
        )
        self.cfg = cfg
        self.act_entropy = float(cfg.act_entropy)
        self.kl_free = float(cfg.kl_free)
        self.imag_horizon = int(cfg.imag_horizon)
        self.horizon = int(cfg.horizon)
        self.lamb = float(cfg.lamb)
        self.barlow_lambd = float(cfg.r2dreamer.lambd)
        self.slow_target_update = int(cfg.slow_target_update)
        self.slow_target_fraction = float(cfg.slow_target_fraction)
        self._loss_scales = dict(cfg.loss_scales)
        if mode == "B0_DA_Dreamer_K1":
            # Verbatim DA-Dreamer App. A: replay value loss disabled
            self._loss_scales["repval"] = 0.0

        networks = r2_mods["networks"]
        rssm_mod = r2_mods["rssm"]
        optim_mod = r2_mods["optim"]

        self.return_ema = networks.ReturnEMA(device=self.device)
        shapes = {"state": (self.obs_dim,)}
        self.encoder = networks.MultiEncoder(cfg.encoder, shapes)
        self.embed_size = self.encoder.out_dim
        self.rssm = rssm_mod.RSSM(cfg.rssm, self.embed_size, self.act_dim)
        self.feat_size = self.rssm.feat_size
        self.prj = networks.Projector(self.feat_size, self.embed_size)
        self.reward = networks.MLPHead(cfg.reward, self.feat_size)
        self.cont = networks.MLPHead(cfg.cont, self.feat_size)

        self.use_two_track = mode in ("Veto1d_TwoTrack_OpenLoop", "ShiftReg_WM_K2")
        self.actor_inp_dim = (2 * self.feat_size + 1) if self.use_two_track else self.feat_size
        self.critic_inp_dim = (self.feat_size + self.actor_inp_dim) if self.use_two_track else self.feat_size

        actor_cfg = copy.deepcopy(cfg.actor)
        actor_cfg.shape = (self.act_dim,)
        critic_cfg = copy.deepcopy(cfg.critic)

        self.actor = networks.MLPHead(actor_cfg, self.actor_inp_dim)
        self.value = networks.MLPHead(critic_cfg, self.critic_inp_dim)
        self._slow_value = copy.deepcopy(self.value)
        for p in self._slow_value.parameters():
            p.requires_grad_(False)
        self._slow_value_updates = 0

        modules = {
            "rssm": self.rssm,
            "encoder": self.encoder,
            "projector": self.prj,
            "reward": self.reward,
            "cont": self.cont,
            "actor": self.actor,
            "value": self.value,
        }
        self._named_params = OrderedDict()
        for mname, mod in modules.items():
            for pname, p in mod.named_parameters():
                self._named_params[f"{mname}.{pname}"] = p

        self._clip_grad_agc = optim_mod.clip_grad_agc_
        if use_fused_adam and self.device.type == "cuda":
            self._optimizer = torch.optim.Adam(
                self._named_params.values(),
                lr=cfg.lr,
                betas=(cfg.beta1, cfg.beta2),
                eps=1e-5,
                fused=True,
            )
        else:
            self._optimizer = optim_mod.LaProp(
                self._named_params.values(),
                lr=cfg.lr,
                betas=(cfg.beta1, cfg.beta2),
                eps=cfg.eps,
            )
        self._scheduler = LambdaLR(
            self._optimizer,
            lr_lambda=lambda step: min(1.0, (step + 1) / cfg.warmup) if cfg.warmup else 1.0,
        )
        self.to(self.device)
        self.train()

        # Deployment causal posterior cache (reset each episode)
        self._dep_stoch: torch.Tensor | None = None
        self._dep_deter: torch.Tensor | None = None
        self._dep_last_tau: int = -1
        self._dep_act_history: list[np.ndarray] = []

    def _update_slow_target(self) -> None:
        if self._slow_value_updates % self.slow_target_update == 0:
            with torch.no_grad():
                mix = self.slow_target_fraction
                for v, s in zip(self.value.parameters(), self._slow_value.parameters()):
                    s.data.copy_(mix * v.data + (1.0 - mix) * s.data)
        self._slow_value_updates += 1

    def reset_deployment_state(self) -> None:
        stoch, deter = self.rssm.initial(1)
        self._dep_stoch = stoch
        self._dep_deter = deter
        self._dep_last_tau = -1
        self._dep_act_history = []

    @torch.no_grad()
    def act_delayed(
        self,
        packet: dict[str, Any],
        eval_mode: bool = False,
        return_diagnostics: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Strictly causal delayed inference using ONLY arrived observations up to tau*(t)."""
        if self._dep_stoch is None or packet["step_t"] == 0:
            self.reset_deployment_state()

        # Advance filtered posterior using ONLY newly arrived observations
        for tau, obs_arr in packet["newly_arrived"]:
            if tau <= self._dep_last_tau:
                continue
            obs_t = torch.as_tensor(obs_arr, dtype=torch.float32, device=self.device).unsqueeze(0)
            embed = self.encoder({"state": obs_t})
            if tau == 0:
                prev_act = torch.zeros((1, self.act_dim), dtype=torch.float32, device=self.device)
                is_first = torch.ones((1,), dtype=torch.bool, device=self.device)
            else:
                prev_act = torch.as_tensor(
                    self._dep_act_history[tau - 1], dtype=torch.float32, device=self.device
                ).unsqueeze(0)
                is_first = torch.zeros((1,), dtype=torch.bool, device=self.device)
            self._dep_stoch, self._dep_deter, _ = self.rssm.obs_step(
                self._dep_stoch, self._dep_deter, prev_act, embed, is_first
            )
            self._dep_last_tau = tau

        d_eff = int(packet["d_eff"])
        k = self.k_particles
        cur_stoch = self._dep_stoch.expand(k, -1, -1).contiguous()
        cur_deter = self._dep_deter.expand(k, -1).contiguous()
        for m in range(d_eff):
            act_m = torch.as_tensor(
                packet["act_buf"][m], dtype=torch.float32, device=self.device
            ).unsqueeze(0).expand(k, -1)
            cur_stoch, cur_deter = self.rssm.img_step(cur_stoch, cur_deter, act_m)

        # (K, F)
        p_feats = self.rssm.get_feat(cur_stoch, cur_deter)
        if self.use_two_track:
            d_tensor = torch.tensor([d_eff], dtype=torch.float32, device=self.device)
            phi_bel, mu_bel, sigma_bel = moment_pool_belief(p_feats.unsqueeze(0), d_tensor, self.d_max)
            actor_in = phi_bel
        else:
            actor_in = p_feats[0:1]
            mu_bel = p_feats[0:1]
            sigma_bel = torch.zeros_like(mu_bel)

        dist = self.actor(actor_in)
        act_t = dist.mode if eval_mode else dist.rsample()
        act_t = torch.clamp(act_t, -1.0, 1.0)
        act_np = act_t[0].detach().cpu().numpy().astype(np.float32)
        self._dep_act_history.append(act_np.copy())

        diag: dict[str, Any] = {}
        if return_diagnostics:
            # Also compute imagined value estimate for B0 overestimation check (purely diagnostic)
            if self.use_two_track:
                val_est = float(self.value(torch.cat([mu_bel, actor_in], dim=-1)).mode()[0, 0].item())
            else:
                val_est = float(self.value(actor_in).mode()[0, 0].item())
            diag["belief_mu"] = mu_bel[0].detach().cpu().numpy()
            diag["belief_sigma_norm"] = float(torch.linalg.norm(sigma_bel[0]).item())
            diag["value_est"] = val_est
            diag["d_eff"] = d_eff
        return act_np, diag

    @torch.no_grad()
    def _roll_roots_open_loop(
        self,
        post_stoch: torch.Tensor,
        post_deter: torch.Tensor,
        action: torch.Tensor,
        b_idx: torch.Tensor,
        t_idx: torch.Tensor,
        d0_t: torch.Tensor,
        k_particles: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Minimal exact d0-step open-loop rollout for N subsampled roots only (no full B*T sweep)."""
        N = b_idx.shape[0]
        S, C = post_stoch.shape[2], post_stoch.shape[3]
        D = post_deter.shape[2]
        K = k_particles
        max_d = int(d0_t.max().item()) if N > 0 else 0
        # Anchor at t_idx - d0_t
        anchor_t = torch.clamp(t_idx - d0_t, min=0)
        cur_s = post_stoch[b_idx, anchor_t].unsqueeze(1).expand(N, K, S, C).contiguous()
        cur_d = post_deter[b_idx, anchor_t].unsqueeze(1).expand(N, K, D).contiguous()
        for step_m in range(1, max_d + 1):
            active = d0_t >= step_m
            if not active.any():
                continue
            act_t = torch.clamp(anchor_t + step_m, max=action.shape[1] - 1)
            a_step = action[b_idx[active], act_t[active]].unsqueeze(1).expand(-1, K, self.act_dim)
            ns, nd = self.rssm.img_step(
                cur_s[active].reshape(-1, S, C),
                cur_d[active].reshape(-1, D),
                a_step.reshape(-1, self.act_dim),
            )
            cur_s[active] = ns.reshape(-1, K, S, C)
            cur_d[active] = nd.reshape(-1, K, D)
        return cur_s, cur_d

    @torch.no_grad()
    def _build_replay_shift_lanes(
        self,
        post_stoch: torch.Tensor,
        post_deter: torch.Tensor,
        action: torch.Tensor,
        is_first: torch.Tensor,
        k_particles: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute retroactive open-loop delayed lanes m=0..D_max across all (B, T) in O(D_max) calls.

        Lane m at time t is the m-step open-loop prior rollout from z_{t-m}^{post} under
        actual buffer actions a_{t-m:t-1}, with k_particles independent RNG streams.
        Also returns steps_since_first (B, T) so episode boundaries are never crossed.
        """
        B, T, S, C = post_stoch.shape
        D = post_deter.shape[-1]
        K = k_particles

        # Compute steps_since_first[b, t] (max safe backward lag without crossing episode start)
        sf = torch.zeros((B, T), dtype=torch.long, device=self.device)
        for t in range(1, T):
            sf[:, t] = torch.where(is_first[:, t], torch.zeros_like(sf[:, t - 1]), sf[:, t - 1] + 1)

        lanes_stoch = [post_stoch.unsqueeze(2).expand(B, T, K, S, C).contiguous()]
        lanes_deter = [post_deter.unsqueeze(2).expand(B, T, K, D).contiguous()]

        # lane_m[:, t] = img_step(lane_{m-1}[:, t-1], action[:, t]) for t=1..T-1
        act_shift = action[:, 1:].unsqueeze(2).expand(B, T - 1, K, self.act_dim).reshape(-1, self.act_dim)
        for m in range(1, self.d_max + 1):
            prev_s = lanes_stoch[m - 1][:, :-1].reshape(-1, S, C)
            prev_d = lanes_deter[m - 1][:, :-1].reshape(-1, D)
            next_s, next_d = self.rssm.img_step(prev_s, prev_d, act_shift)
            next_s = next_s.reshape(B, T - 1, K, S, C)
            next_d = next_d.reshape(B, T - 1, K, D)
            # Pad t=0 with post[:, 0] (clamped by sf[:, 0] == 0 anyway)
            pad_s = lanes_stoch[0][:, 0:1]
            pad_d = lanes_deter[0][:, 0:1]
            lanes_stoch.append(torch.cat([pad_s, next_s], dim=1))
            lanes_deter.append(torch.cat([pad_d, next_d], dim=1))

        # Stack lanes: (B, T, D_max+1, K, S, C) and (B, T, D_max+1, K, D)
        return torch.stack(lanes_stoch, dim=2), torch.stack(lanes_deter, dim=2), sf

    @torch.no_grad()
    def _lambda_return(
        self,
        last: torch.Tensor,
        term: torch.Tensor,
        reward: torch.Tensor,
        value: torch.Tensor,
        boot: torch.Tensor,
        disc: float,
        lamb: float,
    ) -> torch.Tensor:
        live = (1.0 - term.to(torch.float32))[:, 1:] * disc
        cont = (1.0 - last.to(torch.float32))[:, 1:] * lamb
        interm = reward[:, 1:] + (1.0 - cont) * live * boot[:, 1:]
        out = [boot[:, -1]]
        for i in reversed(range(live.shape[1])):
            out.append(interm[:, i] + live[:, i] * cont[:, i] * out[-1])
        return torch.stack(list(reversed(out))[:-1], dim=1)

    def update(self, data: dict[str, torch.Tensor], collect_diagnostics: bool = False) -> dict[str, Any]:
        """One strict-FP32 gradient update (NO autocast, NO bfloat16)."""
        self._update_slow_target()
        to_f32 = self.r2["tools"].to_f32

        B, T = data["state"].shape[:2]
        losses: dict[str, torch.Tensor] = {}
        metrics: dict[str, Any] = {}

        # === 1. World Model (Identical across all 4 arms) ===
        initial = self.rssm.initial(B)
        embed = self.encoder({"state": data["state"]})
        post_stoch, post_deter, post_logit = self.rssm.observe(
            embed, data["action"], initial, data["is_first"]
        )
        _, prior_logit = self.rssm.prior(post_deter)
        dyn_loss, rep_loss = self.rssm.kl_loss(post_logit, prior_logit, self.kl_free)
        losses["dyn"] = torch.mean(dyn_loss)
        losses["rep"] = torch.mean(rep_loss)

        feat = self.rssm.get_feat(post_stoch, post_deter)  # (B, T, F)

        # R2-Dreamer Barlow Twins redundancy reduction
        x1 = self.prj(feat.reshape(B * T, -1))
        x2 = embed.reshape(B * T, -1).detach()
        x1_norm = (x1 - x1.mean(0)) / (x1.std(0) + 1e-8)
        x2_norm = (x2 - x2.mean(0)) / (x2.std(0) + 1e-8)
        c_mat = torch.mm(x1_norm.T, x2_norm) / float(B * T)
        inv_loss = (torch.diagonal(c_mat) - 1.0).pow(2).sum()
        off_mask = ~torch.eye(x1.shape[-1], dtype=torch.bool, device=self.device)
        red_loss = c_mat[off_mask].pow(2).sum()
        losses["barlow"] = inv_loss + self.barlow_lambd * red_loss

        losses["rew"] = torch.mean(-self.reward(feat).log_prob(to_f32(data["reward"])))
        cont_target = 1.0 - to_f32(data["is_terminal"]).unsqueeze(-1)
        losses["con"] = torch.mean(-self.cont(feat).log_prob(cont_target))

        # === 2. Subsample K_starts roots and prepare delayed anchors (no_grad) ===
        post_stoch_det = post_stoch.detach()
        post_deter_det = post_deter.detach()

        # Compute steps_since_first (B, T) so episode boundaries are never crossed
        with torch.no_grad():
            sf = torch.zeros((B, T), dtype=torch.long, device=self.device)
            for t in range(1, T):
                sf[:, t] = torch.where(
                    data["is_first"][:, t], torch.zeros_like(sf[:, t - 1]), sf[:, t - 1] + 1
                )

        # Subsample K_starts roots per sequence (preferring t >= d_max so full retroactive history exists)
        t_low = min(self.d_max, max(0, T - self.k_starts))
        t_choices = np.arange(t_low, T, dtype=np.int64)
        if len(t_choices) >= self.k_starts:
            sel_t = np.stack(
                [self.np_rng.choice(t_choices, size=self.k_starts, replace=False) for _ in range(B)], axis=0
            )
        else:
            sel_t = np.tile(np.arange(T, dtype=np.int64)[None, :], (B, 1))
        k_st = sel_t.shape[1]
        N = B * k_st
        b_idx = torch.arange(B, device=self.device)[:, None].expand(B, k_st).reshape(-1)
        t_idx = torch.as_tensor(sel_t, dtype=torch.long, device=self.device).reshape(-1)
        sf_roots = sf[b_idx, t_idx].cpu().numpy()

        # Sample initial arrival ages from stationary distribution, clamped to episode age sf_roots
        d0_raw = self.np_rng.choice(self.d_max + 1, size=N, p=self.stationary_d_probs)
        d0_np = np.minimum(d0_raw, sf_roots)
        d0_t = torch.as_tensor(d0_np, dtype=torch.long, device=self.device)
        H_tot = self.imag_horizon + 1  # H+1 states: h = 0 .. H

        # Only build full (B, T, D_max+1) lanes when needed (ShiftReg_WM_K2 or repval_loss > 0)
        lanes_s = None
        lanes_d = None
        if self.mode == "ShiftReg_WM_K2" or self._loss_scales["repval"] > 0.0:
            lanes_s, lanes_d, _ = self._build_replay_shift_lanes(
                post_stoch_det, post_deter_det, data["action"], data["is_first"], self.k_particles
            )

        # === 3. Imagination Rollout (Branch by Arm Mode, strictly no_grad on dynamics) ===
        S_dim, C_dim = self.rssm._stoch, self.rssm._discrete
        D_dim = self.rssm._deter
        K = self.k_particles

        with torch.no_grad():
            if not self.use_two_track:
                # B0_DA_Dreamer_K1 / B0_DA_Dreamer_K1_repval_restored:
                # Single-track clairvoyant imagination rooted at delayed open-loop state repfeat_d
                if lanes_s is not None:
                    cur_s = lanes_s[b_idx, t_idx, d0_t, 0]
                    cur_d = lanes_d[b_idx, t_idx, d0_t, 0]
                else:
                    ol_s, ol_d = self._roll_roots_open_loop(
                        post_stoch_det, post_deter_det, data["action"], b_idx, t_idx, d0_t, k_particles=1
                    )
                    cur_s, cur_d = ol_s[:, 0], ol_d[:, 0]
                plant_feats_list = []
                actor_ins_list = []
                actions_list = []
                for _ in range(H_tot):
                    f_h = self.rssm.get_feat(cur_s, cur_d)
                    act_h = self.actor(f_h).rsample()
                    plant_feats_list.append(f_h)
                    actor_ins_list.append(f_h)
                    actions_list.append(act_h)
                    cur_s, cur_d = self.rssm.img_step(cur_s, cur_d, act_h)
                plant_feats = torch.stack(plant_feats_list, dim=1)  # (N, H+1, F)
                actor_ins = torch.stack(actor_ins_list, dim=1)      # (N, H+1, F)
                critic_ins = plant_feats
                imag_actions = torch.stack(actions_list, dim=1)     # (N, H+1, A)

                if collect_diagnostics:
                    metrics["diag_div_h_curve"] = [0.0] * H_tot
                    metrics["diag_d_eff_h_curve"] = [float(np.mean(d0_np))] + [0.0] * (H_tot - 1)

            elif self.mode == "Veto1d_TwoTrack_OpenLoop":
                # Track 1: real filtered posterior z_t^{post}
                p_s = post_stoch_det[b_idx, t_idx]  # (N, S, C)
                p_d = post_deter_det[b_idx, t_idx]  # (N, D)
                # Track 2: K=2 open-loop delayed particles at lag d0 (NO shift register arrivals!)
                b_s = lanes_s[b_idx, t_idx, d0_t]  # (N, K, S, C)
                b_d = lanes_d[b_idx, t_idx, d0_t]  # (N, K, D)

                plant_feats_list, actor_ins_list, actions_list = [], [], []
                div_curve, d_curve = [], []
                for h in range(H_tot):
                    f_plant = self.rssm.get_feat(p_s, p_d)         # (N, F)
                    f_bel = self.rssm.get_feat(b_s, b_d)           # (N, K, F)
                    d_ol = torch.clamp(d0_t + h, max=self.d_max)   # grows open-loop with no arrivals
                    phi_bel, mu_bel, _ = moment_pool_belief(f_bel, d_ol, self.d_max)
                    act_h = self.actor(phi_bel).rsample()
                    plant_feats_list.append(f_plant)
                    actor_ins_list.append(phi_bel)
                    actions_list.append(act_h)
                    if collect_diagnostics:
                        div_h = torch.linalg.norm(f_plant - mu_bel, dim=-1).mean().item()
                        div_curve.append(float(div_h))
                        d_curve.append(float(d_ol.float().mean().item()))

                    # Single batched img_step for Track 1 + Track 2 (1 + K) streams
                    all_s = torch.cat([p_s.unsqueeze(1), b_s], dim=1).reshape(N * (1 + K), S_dim, C_dim)
                    all_d = torch.cat([p_d.unsqueeze(1), b_d], dim=1).reshape(N * (1 + K), D_dim)
                    all_a = act_h.unsqueeze(1).expand(N, 1 + K, self.act_dim).reshape(N * (1 + K), self.act_dim)
                    nxt_s, nxt_d = self.rssm.img_step(all_s, all_d, all_a)
                    nxt_s = nxt_s.reshape(N, 1 + K, S_dim, C_dim)
                    nxt_d = nxt_d.reshape(N, 1 + K, D_dim)
                    p_s, p_d = nxt_s[:, 0], nxt_d[:, 0]
                    b_s, b_d = nxt_s[:, 1:], nxt_d[:, 1:]

                plant_feats = torch.stack(plant_feats_list, dim=1)
                actor_ins = torch.stack(actor_ins_list, dim=1)
                critic_ins = torch.cat([plant_feats, actor_ins], dim=-1)
                imag_actions = torch.stack(actions_list, dim=1)
                if collect_diagnostics:
                    metrics["diag_div_h_curve"] = div_curve
                    metrics["diag_d_eff_h_curve"] = d_curve

            else:
                # ShiftReg_WM_K2: Vectorized Causal Shift Register + Monotonic Arrival-Age Chain
                # Track 1: u_0^{(0)} = z_t^{post}
                p_s = lanes_s[b_idx, t_idx, 0, 0]        # (N, S, C)
                p_d = lanes_d[b_idx, t_idx, 0, 0]        # (N, D)
                # Shift Register lanes m = 1..D_max: reg[:, m-1] = lane_m at (b, t)
                reg_s = lanes_s[b_idx, t_idx, 1:].clone()  # (N, D_max, K, S, C)
                reg_d = lanes_d[b_idx, t_idx, 1:].clone()  # (N, D_max, K, D)

                # Exact monotonic arrival-age Markov chain d^eff_{0..H}
                d_chain_np = sample_monotonic_arrival_ages(
                    num_trajs=N, horizon=H_tot, d_max=self.d_max, rng=self.np_rng, init_ages=d0_np
                )
                d_chain = torch.as_tensor(d_chain_np, dtype=torch.long, device=self.device)  # (N, H+1)
                n_arange = torch.arange(N, device=self.device)

                plant_feats_list, actor_ins_list, actions_list = [], [], []
                div_curve, d_curve = [], []
                div_lt_d, div_ge_d = [], []
                for h in range(H_tot):
                    f_plant = self.rssm.get_feat(p_s, p_d)  # (N, F)
                    # Build indexable all_lanes: lane 0 = Track 1 repeated K, lanes 1..D_max = shift register
                    lane0_s = p_s.unsqueeze(1).expand(N, K, S_dim, C_dim)
                    lane0_d = p_d.unsqueeze(1).expand(N, K, D_dim)
                    all_lanes_s = torch.cat([lane0_s.unsqueeze(1), reg_s], dim=1)  # (N, D_max+1, K, S, C)
                    all_lanes_d = torch.cat([lane0_d.unsqueeze(1), reg_d], dim=1)  # (N, D_max+1, K, D)

                    d_h = d_chain[:, h]  # (N,)
                    sel_s = all_lanes_s[n_arange, d_h]  # (N, K, S, C)
                    sel_d = all_lanes_d[n_arange, d_h]  # (N, K, D)
                    f_bel = self.rssm.get_feat(sel_s, sel_d)  # (N, K, F)

                    phi_bel, mu_bel, _ = moment_pool_belief(f_bel, d_h, self.d_max)
                    act_h = self.actor(phi_bel).rsample()
                    plant_feats_list.append(f_plant)
                    actor_ins_list.append(phi_bel)
                    actions_list.append(act_h)

                    if collect_diagnostics:
                        dists_n = torch.linalg.norm(f_plant - mu_bel, dim=-1)
                        div_curve.append(float(dists_n.mean().item()))
                        d_curve.append(float(d_h.float().mean().item()))
                        # Track divergence separately for h < d_h and h >= d_h (excluding d_h == 0)
                        mask_pos = d_h > 0
                        mask_lt = mask_pos & (h < d_h)
                        mask_ge = mask_pos & (h >= d_h)
                        if mask_lt.any():
                            div_lt_d.append(float(dists_n[mask_lt].mean().item()))
                        if mask_ge.any():
                            div_ge_d.append(float(dists_n[mask_ge].mean().item()))

                    # Vectorized single-kernel shift-register update:
                    # Input slots: [p (Track 1), lane0 (becomes m=1), reg[:, 0..D_max-2] (becomes m=2..D_max)]
                    if self.d_max > 1:
                        src_reg_s = torch.cat([lane0_s.unsqueeze(1), reg_s[:, :-1]], dim=1)  # (N, D_max, K, S, C)
                        src_reg_d = torch.cat([lane0_d.unsqueeze(1), reg_d[:, :-1]], dim=1)  # (N, D_max, K, D)
                    else:
                        src_reg_s = lane0_s.unsqueeze(1)
                        src_reg_d = lane0_d.unsqueeze(1)

                    n_streams = 1 + self.d_max * K
                    in_s = torch.cat(
                        [p_s.unsqueeze(1), src_reg_s.reshape(N, self.d_max * K, S_dim, C_dim)], dim=1
                    ).reshape(N * n_streams, S_dim, C_dim)
                    in_d = torch.cat(
                        [p_d.unsqueeze(1), src_reg_d.reshape(N, self.d_max * K, D_dim)], dim=1
                    ).reshape(N * n_streams, D_dim)
                    in_a = act_h.unsqueeze(1).expand(N, n_streams, self.act_dim).reshape(N * n_streams, self.act_dim)

                    nxt_s, nxt_d = self.rssm.img_step(in_s, in_d, in_a)
                    nxt_s = nxt_s.reshape(N, n_streams, S_dim, C_dim)
                    nxt_d = nxt_d.reshape(N, n_streams, D_dim)
                    p_s, p_d = nxt_s[:, 0], nxt_d[:, 0]
                    reg_s = nxt_s[:, 1:].reshape(N, self.d_max, K, S_dim, C_dim)
                    reg_d = nxt_d[:, 1:].reshape(N, self.d_max, K, D_dim)

                plant_feats = torch.stack(plant_feats_list, dim=1)
                actor_ins = torch.stack(actor_ins_list, dim=1)
                critic_ins = torch.cat([plant_feats, actor_ins], dim=-1)
                imag_actions = torch.stack(actions_list, dim=1)
                if collect_diagnostics:
                    metrics["diag_div_h_curve"] = div_curve
                    metrics["diag_d_eff_h_curve"] = d_curve
                    metrics["diag_div_h_lt_d_mean"] = float(np.mean(div_lt_d)) if div_lt_d else 0.0
                    metrics["diag_div_h_ge_d_mean"] = float(np.mean(div_ge_d)) if div_ge_d else 0.0
                    metrics["diag_latent_feat_std"] = float(
                        torch.linalg.norm(plant_feats.std(dim=(0, 1))).item()
                    )

            # Imagined rewards, continuations, values (strictly evaluated on Track-1 plant!)
            imag_reward = self.reward(plant_feats).mode()       # (N, H+1, 1)
            imag_cont = self.cont(plant_feats).mean             # (N, H+1, 1)
            imag_value = self.value(critic_ins).mode()          # (N, H+1, 1)
            imag_slow_value = self._slow_value(critic_ins).mode()
            disc = 1.0 - 1.0 / self.horizon
            weight = torch.cumprod(imag_cont * disc, dim=1)
            last = torch.zeros_like(imag_cont)
            term = 1.0 - imag_cont
            ret = self._lambda_return(last, term, imag_reward, imag_value, imag_value, disc, self.lamb)
            ret_offset, ret_scale = self.return_ema(ret)
            adv = (ret - imag_value[:, :-1]) / ret_scale

        # === 4. Actor & Critic Imagination Losses ===
        policy_dist = self.actor(actor_ins.detach())
        # Independent(Normal, 1).log_prob sums across action dims (joint log-prob, G20 compliant)
        logpi = policy_dist.log_prob(imag_actions.detach())[:, :-1].unsqueeze(-1)
        entropy = policy_dist.entropy()[:, :-1].unsqueeze(-1)
        losses["policy"] = torch.mean(
            weight[:, :-1].detach() * -(logpi * adv.detach() + self.act_entropy * entropy)
        )

        imag_value_dist = self.value(critic_ins.detach())
        tar_padded = torch.cat([ret, torch.zeros_like(ret[:, -1:])], dim=1)
        losses["value"] = torch.mean(
            weight[:, :-1].detach()
            * (
                -imag_value_dist.log_prob(tar_padded.detach())
                - imag_value_dist.log_prob(imag_slow_value.detach())
            )[:, :-1].unsqueeze(-1)
        )

        # === 5. Replay Value Learning (repval: 0.0 for B0, 0.3 for B0+repval / Veto1d / ShiftReg) ===
        if self._loss_scales["repval"] > 0.0:
            rep_last = to_f32(data["is_last"]).unsqueeze(-1)
            rep_term = to_f32(data["is_terminal"]).unsqueeze(-1)
            rep_rew = to_f32(data["reward"])
            with torch.no_grad():
                # Sample stationary monotonic arrival-age trajectories along each replay sequence
                d_rep_np = sample_monotonic_arrival_ages(B, T, self.d_max, self.np_rng, init_ages=None)
                d_rep = torch.minimum(torch.as_tensor(d_rep_np, dtype=torch.long, device=self.device), sf)
                bb = torch.arange(B, device=self.device)[:, None].expand(B, T)
                tt = torch.arange(T, device=self.device)[None, :].expand(B, T)
                if self.use_two_track:
                    rep_bel_s = lanes_s[bb, tt, d_rep]  # (B, T, K, S, C)
                    rep_bel_d = lanes_d[bb, tt, d_rep]  # (B, T, K, D)
                    rep_bel_f = self.rssm.get_feat(rep_bel_s, rep_bel_d)
                    rep_phi, _, _ = moment_pool_belief(rep_bel_f, d_rep, self.d_max)
                    rep_val_in_det = torch.cat([feat.detach(), rep_phi], dim=-1)
                else:
                    rep_bel_s = lanes_s[bb, tt, d_rep, 0]
                    rep_bel_d = lanes_d[bb, tt, d_rep, 0]
                    rep_val_in_det = self.rssm.get_feat(rep_bel_s, rep_bel_d)
                rep_val = self.value(rep_val_in_det).mode()
                rep_slow = self._slow_value(rep_val_in_det).mode()
                rep_ret = self._lambda_return(rep_last, rep_term, rep_rew, rep_val, rep_val, disc, self.lamb)
                rep_ret_padded = torch.cat([rep_ret, torch.zeros_like(rep_ret[:, -1:])], dim=1)

            # Attach world-model gradient on Track-1 plant feat for two-track arms
            if self.use_two_track:
                rep_val_in = torch.cat([feat, rep_phi.detach()], dim=-1)
            else:
                rep_val_in = feat
            rep_val_dist = self.value(rep_val_in)
            rep_w = 1.0 - rep_last
            losses["repval"] = torch.mean(
                rep_w[:, :-1]
                * (
                    -rep_val_dist.log_prob(rep_ret_padded.detach())
                    - rep_val_dist.log_prob(rep_slow.detach())
                )[:, :-1].unsqueeze(-1)
            )
        else:
            losses["repval"] = torch.zeros((), dtype=torch.float32, device=self.device)

        total_loss = sum(v * self._loss_scales[k] for k, v in losses.items())
        self._optimizer.zero_grad(set_to_none=True)
        total_loss.backward()

        grads = [p.grad for p in self._named_params.values() if p.grad is not None]
        n_bad = int((~torch.isfinite(torch.stack(torch._foreach_norm(grads)))).sum()) if grads else 0
        if n_bad == 0:
            self._clip_grad_agc(self._named_params.values(), float(self.cfg.agc), float(self.cfg.pmin), foreach=True)
            self._optimizer.step()
            self._scheduler.step()
        self._optimizer.zero_grad(set_to_none=True)

        metrics["loss_total"] = float(total_loss.item())
        metrics["loss_dyn"] = float(losses["dyn"].item())
        metrics["loss_rew"] = float(losses["rew"].item())
        metrics["loss_policy"] = float(losses["policy"].item())
        metrics["loss_value"] = float(losses["value"].item())
        metrics["loss_repval"] = float(losses["repval"].item())
        metrics["imag_val_mean"] = float(imag_value.mean().item())
        metrics["imag_ret_mean"] = float(ret.mean().item())
        metrics["nonfinite_grads"] = n_bad
        return metrics


# =============================================================================
# External Model-Free SOTA Baseline: Veto1c_DRT_Encoding (ICLR 2024 Spotlight)
# =============================================================================


class DRTSequenceEncoder(nn.Module):
    """Delay-Reconciled Transformer encoder over [o_{tau*}, a_{tau*:t-1}, d_eff/D_max]."""

    def __init__(self, obs_dim: int, act_dim: int, d_max: int, d_model: int = 128, out_dim: int = 256):
        super().__init__()
        self.d_max = int(d_max)
        self.obs_proj = nn.Sequential(
            nn.Linear(obs_dim + 1, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.act_proj = nn.Sequential(
            nn.Linear(act_dim + 2, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, d_max + 1, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=256,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.out_proj = nn.Sequential(
            nn.Linear(2 * d_model, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(self, obs: torch.Tensor, act_buf: torch.Tensor, act_mask: torch.Tensor, d_eff: torch.Tensor) -> torch.Tensor:
        B = obs.shape[0]
        d_norm = (d_eff.to(obs.dtype) / float(max(self.d_max, 1))).unsqueeze(-1)
        tok0 = self.obs_proj(torch.cat([obs, d_norm], dim=-1)).unsqueeze(1)  # (B, 1, D)

        lags = torch.arange(1, self.d_max + 1, dtype=obs.dtype, device=obs.device) / float(max(self.d_max, 1))
        lags = lags.view(1, self.d_max, 1).expand(B, self.d_max, 1)
        act_in = torch.cat([act_buf, lags, act_mask.unsqueeze(-1)], dim=-1)
        act_toks = self.act_proj(act_in)  # (B, D_max, D)

        seq = torch.cat([tok0, act_toks], dim=1) + self.pos_emb  # (B, 1+D_max, D)
        # key_padding_mask: True means IGNORE
        pad_mask = torch.cat(
            [torch.zeros((B, 1), dtype=torch.bool, device=obs.device), act_mask < 0.5], dim=1
        )
        h = self.encoder(seq, src_key_padding_mask=pad_mask)
        # Pool token 0 (observation anchor) + masked mean over valid tokens
        valid = (~pad_mask).to(obs.dtype).unsqueeze(-1)
        mean_pool = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        return self.out_proj(torch.cat([h[:, 0], mean_pool], dim=-1))


class DRTEncodingSACAgent(nn.Module):
    """Strict-FP32 Delay-Reconciled Transformer SAC (Veto1c_DRT_Encoding)."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        d_max: int = 8,
        batch_size: int = 256,
        buffer_capacity: int = 200000,
        gamma: float = 0.99,
        tau: float = 0.005,
        lr: float = 3e-4,
        device: str = "cuda:0",
        seed: int = 101,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.d_max = int(d_max)
        self.batch_size = int(batch_size)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed + 4242)

        enc_dim = 256
        self.actor_enc = DRTSequenceEncoder(obs_dim, act_dim, d_max, d_model=128, out_dim=enc_dim)
        self.actor_head = nn.Sequential(
            nn.Linear(enc_dim, 256), nn.SiLU(), nn.Linear(256, 2 * act_dim)
        )
        self.critic_enc = DRTSequenceEncoder(obs_dim, act_dim, d_max, d_model=128, out_dim=enc_dim)
        self.q1 = nn.Sequential(nn.Linear(enc_dim + act_dim, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 1))
        self.q2 = nn.Sequential(nn.Linear(enc_dim + act_dim, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 1))

        self.target_critic_enc = copy.deepcopy(self.critic_enc)
        self.target_q1 = copy.deepcopy(self.q1)
        self.target_q2 = copy.deepcopy(self.q2)
        for mod in (self.target_critic_enc, self.target_q1, self.target_q2):
            for p in mod.parameters():
                p.requires_grad_(False)

        self.log_alpha = nn.Parameter(torch.tensor(math.log(0.2), dtype=torch.float32))
        self.target_entropy = -float(act_dim)

        self.to(self.device)
        self.actor_opt = torch.optim.Adam(
            list(self.actor_enc.parameters()) + list(self.actor_head.parameters()), lr=lr
        )
        self.critic_opt = torch.optim.Adam(
            list(self.critic_enc.parameters()) + list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr
        )
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)

        # Flat delayed transition replay buffer
        cap = int(buffer_capacity)
        self._cap = cap
        self._ptr = 0
        self._size = 0
        self._obs = np.zeros((cap, obs_dim), dtype=np.float32)
        self._abuf = np.zeros((cap, d_max, act_dim), dtype=np.float32)
        self._amask = np.zeros((cap, d_max), dtype=np.float32)
        self._deff = np.zeros((cap,), dtype=np.int64)
        self._act = np.zeros((cap, act_dim), dtype=np.float32)
        self._rew = np.zeros((cap, 1), dtype=np.float32)
        self._done = np.zeros((cap, 1), dtype=np.float32)
        self._nobs = np.zeros((cap, obs_dim), dtype=np.float32)
        self._nabuf = np.zeros((cap, d_max, act_dim), dtype=np.float32)
        self._namask = np.zeros((cap, d_max), dtype=np.float32)
        self._ndeff = np.zeros((cap,), dtype=np.int64)

    def add_transition(
        self,
        pkt: dict[str, Any],
        action: np.ndarray,
        reward: float,
        next_pkt: dict[str, Any],
        terminated: bool,
    ) -> None:
        i = self._ptr
        self._obs[i] = pkt["delayed_obs"]
        self._abuf[i] = pkt["act_buf"]
        self._amask[i] = pkt["act_mask"]
        self._deff[i] = pkt["d_eff"]
        self._act[i] = action
        self._rew[i, 0] = reward
        self._done[i, 0] = 1.0 if terminated else 0.0
        self._nobs[i] = next_pkt["delayed_obs"]
        self._nabuf[i] = next_pkt["act_buf"]
        self._namask[i] = next_pkt["act_mask"]
        self._ndeff[i] = next_pkt["d_eff"]
        self._ptr = (self._ptr + 1) % self._cap
        self._size = min(self._size + 1, self._cap)

    def _sample_action_and_logp(
        self,
        obs: torch.Tensor,
        abuf: torch.Tensor,
        amask: torch.Tensor,
        deff: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        enc = self.actor_enc(obs, abuf, amask, deff)
        mean, log_std = torch.chunk(self.actor_head(enc), 2, dim=-1)
        log_std = torch.clamp(log_std, -5.0, 2.0)
        std = torch.exp(log_std)
        if deterministic:
            a = torch.tanh(mean)
            logp = torch.zeros((obs.shape[0], 1), dtype=torch.float32, device=obs.device)
            return a, logp
        dist = torch.distributions.Normal(mean, std)
        u = dist.rsample()
        a = torch.tanh(u)
        # Joint log-prob summed across action dimensions (G20 compliant)
        logp_u = dist.log_prob(u).sum(dim=-1, keepdim=True)
        logp_corr = torch.log(1.0 - a.pow(2) + 1e-6).sum(dim=-1, keepdim=True)
        return a, logp_u - logp_corr

    @torch.no_grad()
    def act_delayed(self, packet: dict[str, Any], eval_mode: bool = False) -> np.ndarray:
        obs = torch.as_tensor(packet["delayed_obs"], dtype=torch.float32, device=self.device).unsqueeze(0)
        abuf = torch.as_tensor(packet["act_buf"], dtype=torch.float32, device=self.device).unsqueeze(0)
        amask = torch.as_tensor(packet["act_mask"], dtype=torch.float32, device=self.device).unsqueeze(0)
        deff = torch.tensor([packet["d_eff"]], dtype=torch.long, device=self.device)
        a, _ = self._sample_action_and_logp(obs, abuf, amask, deff, deterministic=eval_mode)
        return a[0].detach().cpu().numpy().astype(np.float32)

    def update_from_batch(
        self,
        obs: torch.Tensor,
        abuf: torch.Tensor,
        amask: torch.Tensor,
        deff: torch.Tensor,
        act: torch.Tensor,
        rew: torch.Tensor,
        done: torch.Tensor,
        nobs: torch.Tensor,
        nabuf: torch.Tensor,
        namask: torch.Tensor,
        ndeff: torch.Tensor,
    ) -> dict[str, float]:
        alpha = self.log_alpha.exp().detach()
        with torch.no_grad():
            nact, nlogp = self._sample_action_and_logp(nobs, nabuf, namask, ndeff, deterministic=False)
            t_enc = self.target_critic_enc(nobs, nabuf, namask, ndeff)
            tq = torch.minimum(self.target_q1(torch.cat([t_enc, nact], dim=-1)), self.target_q2(torch.cat([t_enc, nact], dim=-1)))
            target_y = rew + self.gamma * (1.0 - done) * (tq - alpha * nlogp)

        c_enc = self.critic_enc(obs, abuf, amask, deff)
        q1_val = self.q1(torch.cat([c_enc, act], dim=-1))
        q2_val = self.q2(torch.cat([c_enc, act], dim=-1))
        critic_loss = F.mse_loss(q1_val, target_y) + F.mse_loss(q2_val, target_y)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.critic_enc.parameters()) + list(self.q1.parameters()) + list(self.q2.parameters()), 10.0
        )
        self.critic_opt.step()

        # Actor update (freeze critic params temporarily)
        for p in list(self.critic_enc.parameters()) + list(self.q1.parameters()) + list(self.q2.parameters()):
            p.requires_grad_(False)
        pi_act, pi_logp = self._sample_action_and_logp(obs, abuf, amask, deff, deterministic=False)
        c_enc_pi = self.critic_enc(obs, abuf, amask, deff)
        q_pi = torch.minimum(self.q1(torch.cat([c_enc_pi, pi_act], dim=-1)), self.q2(torch.cat([c_enc_pi, pi_act], dim=-1)))
        actor_loss = (alpha * pi_logp - q_pi).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.actor_enc.parameters()) + list(self.actor_head.parameters()), 10.0
        )
        self.actor_opt.step()
        for p in list(self.critic_enc.parameters()) + list(self.q1.parameters()) + list(self.q2.parameters()):
            p.requires_grad_(True)

        alpha_loss = -(self.log_alpha * (pi_logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()

        with torch.no_grad():
            for src, dst in (
                (self.critic_enc, self.target_critic_enc),
                (self.q1, self.target_q1),
                (self.q2, self.target_q2),
            ):
                for ps, pd in zip(src.parameters(), dst.parameters()):
                    pd.data.mul_(1.0 - self.tau).add_(self.tau * ps.data)

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "alpha": float(self.log_alpha.exp().item()),
        }

    def update(self) -> dict[str, float]:
        if self._size < self.batch_size:
            return {"critic_loss": 0.0, "actor_loss": 0.0, "alpha": float(self.log_alpha.exp().item())}
        idx = self.rng.integers(0, self._size, size=self.batch_size)
        return self.update_from_batch(
            torch.as_tensor(self._obs[idx], dtype=torch.float32, device=self.device),
            torch.as_tensor(self._abuf[idx], dtype=torch.float32, device=self.device),
            torch.as_tensor(self._amask[idx], dtype=torch.float32, device=self.device),
            torch.as_tensor(self._deff[idx], dtype=torch.long, device=self.device),
            torch.as_tensor(self._act[idx], dtype=torch.float32, device=self.device),
            torch.as_tensor(self._rew[idx], dtype=torch.float32, device=self.device),
            torch.as_tensor(self._done[idx], dtype=torch.float32, device=self.device),
            torch.as_tensor(self._nobs[idx], dtype=torch.float32, device=self.device),
            torch.as_tensor(self._nabuf[idx], dtype=torch.float32, device=self.device),
            torch.as_tensor(self._namask[idx], dtype=torch.float32, device=self.device),
            torch.as_tensor(self._ndeff[idx], dtype=torch.long, device=self.device),
        )
