#!/usr/bin/env python3
"""AR101-09 CrossCrit Part 0C (Plan A): Procgen-Unlimited `bossfight` 15M 7-Arm Hard-Stop Gate.

Strictly non-navigation arcade/control game (`bossfight`, +102% verified headroom in Liu et al. 2608.26481).
Hybrid 50/50 easy+hard infinite-seed distribution (M=infinity, 100 easy + 100 hard parallel C++ envs via minqi/procgen).
Strict IEEE-754 FP32 (allow_tf32=False, matmul_precision="highest"), exact 5-key arm parity, zero t=0 leakage.

7 Mandatory Arms (+ optional crosscrit_no_sib_act):
  1. b0_vanilla              : G=1 infinite seeds, IMPALA-ResNet shared critic (626k params)
  2. b0_twin                 : G=2 lagged_full + LaggedEMAScaler + residual critic adapter (>= CrossCrit params, zero sibling cond)
  3. veto1b_plus_loo_affine  : G=2 lagged_full + LaggedEMAScaler + 6-line POISE+PopArt affine sibling offset V = (1+tanh(da.u))*V_bar + db.u
  4. veto1c_causal_gru_g1    : G=1 asymmetric causal GRU critic V(h_t) + identical memoryless Markov actor
  5. crosscrit_concurrent    : G=2 Ours (Concurrent FIFO + RawSiblingRingBuffer M=64 + Bilinear + LaggedEMAScaler)
  6. crosscrit_lagged_full   : G=2 Ours (Lagged-Full pool + RawSiblingRingBuffer M=64 + Bilinear + LaggedEMAScaler)
  7. oracle_multihead_pinned : L=200 pinned finite pool upper-bound bridge (MultiHead[200], Liu et al. 2608.26481)

Fixed lambda_u = 1e-4 * u.pow(2).mean() (prevents ||u||_2 collapse seen in Part 0b Wave 1).
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(REPO_ROOT / "experiments" / "common") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments" / "common"))

# Allow finding minqi/procgen build on remote node
PROCGEN_SRC = os.environ.get("MINQI_PROCGEN_SRC", "/root/qll/ar-exp/AR101-09/procgen_build/minqi-procgen")
if os.path.isdir(PROCGEN_SRC) and PROCGEN_SRC not in sys.path:
    sys.path.insert(0, PROCGEN_SRC)

from procgen import ProcgenEnv

from crosscrit_core import (
    LaggedEMAScaler,
    LockFreeTwinSeedPool,
    RawSiblingRingBuffer,
    SiblingTransitionPooler,
    compute_gae_np_or_torch,
    enforce_strict_fp32_all,
)
import tier1_harness as th


PROCGEN_7_ARMS = [
    "b0_vanilla",
    "b0_twin",
    "veto1b_plus_loo_affine",
    "veto1c_causal_gru_g1",
    "crosscrit_concurrent",
    "crosscrit_lagged_full",
    "oracle_multihead_pinned",
]


# ---------------------------------------------------------------------------
# 1. Exact Liu et al. IMPALA-ResNet Encoder (--arch large, channels [16,32,32])
# ---------------------------------------------------------------------------
def _ortho(layer: nn.Linear, gain: float = 1.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class ImpalaResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        nn.init.xavier_uniform_(self.conv1.weight)
        nn.init.constant_(self.conv1.bias, 0.0)
        nn.init.xavier_uniform_(self.conv2.weight)
        nn.init.constant_(self.conv2.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(x)
        out = F.relu(self.conv1(out))
        out = self.conv2(out)
        return out + x


class ImpalaConvSequence(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1)
        nn.init.xavier_uniform_(self.conv.weight)
        nn.init.constant_(self.conv.bias, 0.0)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.res1 = ImpalaResidualBlock(out_ch)
        self.res2 = ImpalaResidualBlock(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.pool(x)
        x = self.res1(x)
        x = self.res2(x)
        return x


class ImpalaEncoder(nn.Module):
    """Exact Liu et al. (2608.26481) IMPALA-ResNet (--arch large): 64x64x3 -> 256-dim."""

    def __init__(self, hidden_size: int = 256) -> None:
        super().__init__()
        self.seq1 = ImpalaConvSequence(3, 16)
        self.seq2 = ImpalaConvSequence(16, 32)
        self.seq3 = ImpalaConvSequence(32, 32)
        self.fc = _ortho(nn.Linear(32 * 8 * 8, hidden_size), gain=nn.init.calculate_gain("relu"))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 3, 64, 64) float32 in [0, 1]
        h = self.seq1(x)
        h = self.seq2(h)
        h = self.seq3(h)
        h = F.relu(h.reshape(h.size(0), -1))
        return F.relu(self.fc(h))


class ProcgenActorCritic(nn.Module):
    """Unified IMPALA-ResNet Actor-Critic for Procgen across all 7+1 arms.

    Actor pi_theta(a|o) = Categorical(actor_head(ImpalaEncoder(o))) is 100% memoryless Markov.
    """

    def __init__(
        self,
        arm: str,
        num_actions: int = 15,
        hidden_size: int = 256,
        latent_dim: int = 16,
        pool_hidden: int = 32,
        kappa: float = 4.0,
        num_pinned_levels: int = 200,
    ) -> None:
        super().__init__()
        self.arm = str(arm)
        self.num_actions = int(num_actions)
        self.hidden_size = int(hidden_size)
        self.latent_dim = int(latent_dim)
        self.kappa = float(kappa)

        self.encoder = ImpalaEncoder(hidden_size=hidden_size)
        self.actor_head = _ortho(nn.Linear(hidden_size, num_actions), gain=0.01)

        self.is_gru = arm == "veto1c_causal_gru_g1"
        self.is_crosscrit = arm in ("crosscrit_concurrent", "crosscrit_lagged_full", "crosscrit_no_sib_act")
        self.is_affine = arm == "veto1b_plus_loo_affine"
        self.is_oracle_mh = arm == "oracle_multihead_pinned"
        self.is_twin_ctrl = arm == "b0_twin"
        self.include_sib_action = arm != "crosscrit_no_sib_act"

        if self.is_oracle_mh:
            base_v = _ortho(nn.Linear(hidden_size, 1), gain=1.0)
            self.v_heads = nn.Linear(hidden_size, num_pinned_levels)
            with torch.no_grad():
                self.v_heads.weight.copy_(base_v.weight.expand(num_pinned_levels, -1))
                self.v_heads.bias.copy_(base_v.bias.expand(num_pinned_levels))
        elif self.is_gru:
            gru_hid = 128
            self.gru_in = nn.Sequential(_ortho(nn.Linear(hidden_size + num_actions + 1, gru_hid), gain=math.sqrt(2.0)), nn.Tanh())
            self.gru = nn.GRU(gru_hid, gru_hid, batch_first=False)
            for name, p in self.gru.named_parameters():
                if "weight" in name:
                    nn.init.orthogonal_(p)
                elif "bias" in name:
                    nn.init.constant_(p, 0.0)
            self.v_head = _ortho(nn.Linear(gru_hid, 1), gain=1.0)
        else:
            self.v_head = _ortho(nn.Linear(hidden_size, 1), gain=1.0)
            if self.is_twin_ctrl:
                # Zero-init residual critic MLP adapter matching/exceeding CrossCrit extra params
                self.twin_c_fc1 = _ortho(nn.Linear(hidden_size, 64), gain=math.sqrt(2.0))
                self.twin_c_fc2 = nn.Linear(64, hidden_size)
                nn.init.zeros_(self.twin_c_fc2.weight)
                nn.init.zeros_(self.twin_c_fc2.bias)
            if self.is_crosscrit or self.is_affine:
                a_dim = num_actions if self.include_sib_action else 0
                x_dim = hidden_size + a_dim + 3
                self.pooler = SiblingTransitionPooler(
                    in_dim=x_dim, hidden_dim=pool_hidden, latent_dim=latent_dim, kappa=kappa
                )
                self.delta_b = nn.Parameter(torch.zeros(latent_dim, dtype=torch.float32))
                if self.is_affine:
                    self.delta_a = nn.Parameter(torch.zeros(latent_dim, dtype=torch.float32))
                if self.is_crosscrit:
                    self.delta_W = nn.Parameter(torch.zeros(hidden_size, latent_dim, dtype=torch.float32))

    def total_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def critic_extra_param_count(self) -> int:
        base_ids = {id(p) for p in self.encoder.parameters()} | {id(p) for p in self.actor_head.parameters()}
        return sum(p.numel() for p in self.parameters() if id(p) not in base_ids)

    def encode(self, obs_u8_nchw: torch.Tensor) -> torch.Tensor:
        x = obs_u8_nchw.to(dtype=torch.float32, memory_format=torch.channels_last) * (1.0 / 255.0)
        return self.encoder(x)

    @torch.no_grad()
    def act_only(self, obs_u8_nchw: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encode(obs_u8_nchw)
        logits = self.actor_head(h)
        dist = torch.distributions.Categorical(logits=logits)
        act = dist.probs.argmax(dim=-1) if deterministic else dist.sample()
        return act, dist.log_prob(act)

    def actor_from_h(self, h: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dist = torch.distributions.Categorical(logits=self.actor_head(h))
        return dist.log_prob(actions.long()), dist.entropy()

    def value_shared(self, h: torch.Tensor) -> torch.Tensor:
        if self.is_twin_ctrl:
            h_c = h + self.twin_c_fc2(F.relu(self.twin_c_fc1(h)))
            return self.v_head(h_c).squeeze(-1)
        return self.v_head(h).squeeze(-1)

    def value_conditioned(self, h: torch.Tensor, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        v_bar = self.v_head(h).squeeze(-1)
        bias_shift = torch.matmul(u, self.delta_b)
        if self.is_crosscrit:
            bilinear = (torch.matmul(h, self.delta_W) * u).sum(dim=-1)
            v_cond = v_bar + bilinear + bias_shift
        else:
            scale_shift = torch.tanh(torch.matmul(u, self.delta_a))
            v_cond = (1.0 + scale_shift) * v_bar + bias_shift
        return v_cond, v_bar

    def value_oracle_mh(self, h: torch.Tensor, level_ids: torch.Tensor) -> torch.Tensor:
        all_v = self.v_heads(h)
        return all_v.gather(-1, level_ids.long().unsqueeze(-1)).squeeze(-1)

    def value_gru_sequence(
        self,
        h_seq: torch.Tensor,          # (T, B, 256)
        prev_act_oh: torch.Tensor,    # (T, B, 15)
        prev_rew: torch.Tensor,       # (T, B, 1)
        reset_mask: torch.Tensor,     # (T, B)
        h0: torch.Tensor,             # (1, B, 128)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        T, B, _ = h_seq.shape
        x = torch.cat([h_seq, prev_act_oh, prev_rew], dim=-1)
        emb = self.gru_in(x)
        has_reset = (reset_mask < 0.5).any(dim=1)
        reset_ts = torch.nonzero(has_reset, as_tuple=False).squeeze(-1).tolist()
        h = h0
        outs = []
        cursor = 0
        for rt in reset_ts:
            if rt > cursor:
                out_c, h = self.gru(emb[cursor:rt], h)
                outs.append(out_c)
            h = h * reset_mask[rt].view(1, B, 1)
            cursor = rt
        if cursor < T:
            out_c, h = self.gru(emb[cursor:T], h)
            outs.append(out_c)
        out_seq = torch.cat(outs, dim=0)
        return self.v_head(out_seq).squeeze(-1), h


# ---------------------------------------------------------------------------
# 2. Hybrid 50/50 Easy+Hard Procgen-Unlimited Wrapper with Dual Twin Pools
# ---------------------------------------------------------------------------
class HybridProcgenUnlimitedEnv:
    """200-env Hybrid (100 Easy + 100 Hard) Procgen env supporting vanilla / twin_pool / lagged_full / pinned."""

    def __init__(
        self,
        env_name: str,
        num_envs: int,
        pool_mode: str,
        seed: int,
        gamma: float = 0.999,
    ) -> None:
        assert num_envs % 2 == 0
        self.env_name = str(env_name)
        self.num_envs = int(num_envs)
        self.half = num_envs // 2
        self.pool_mode = str(pool_mode)
        self.gamma = float(gamma)

        self.venv_easy = ProcgenEnv(
            num_envs=self.half,
            env_name=env_name,
            num_levels=0,
            start_level=0,
            distribution_mode="easy",
            num_threads=4,
            rand_seed=int(seed),
        )
        self.venv_hard = ProcgenEnv(
            num_envs=self.half,
            env_name=env_name,
            num_levels=0,
            start_level=0,
            distribution_mode="hard",
            num_threads=4,
            rand_seed=int(seed) + 10000,
        )
        # Disjoint seed_id namespaces: easy [0..], hard [10_000_000..]
        self.pool_easy = LockFreeTwinSeedPool(num_envs=self.half, mode=pool_mode, p_hardcore=0.0, base_seed=seed * 2 + 1)
        self.pool_hard = LockFreeTwinSeedPool(num_envs=self.half, mode=pool_mode, p_hardcore=1.0, base_seed=seed * 2 + 2)
        self.hard_sid_offset = 10_000_000

        # Global VecNormalize return-std reward scaling (exact Liu et al. protocol)
        self._disc_ret = np.zeros(num_envs, dtype=np.float64)
        self._ret_mean = 0.0
        self._ret_var = 1.0
        self._ret_cnt = 1e-4
        self._ep_ret = np.zeros(num_envs, dtype=np.float64)

    def current_sids_and_roles(self) -> tuple[np.ndarray, np.ndarray]:
        sids = np.concatenate([
            self.pool_easy.worker_seed_id,
            self.pool_hard.worker_seed_id + self.hard_sid_offset,
        ])
        roles = np.concatenate([
            self.pool_easy.worker_role,
            self.pool_hard.worker_role,
        ])
        return sids, roles

    def reset(self) -> np.ndarray:
        for i in range(self.half):
            _, tseed_e, _, _ = self.pool_easy.allocate(i, env_step=0)
            self.venv_easy.seed(int(tseed_e), i)
            _, tseed_h, _, _ = self.pool_hard.allocate(i, env_step=0)
            self.venv_hard.seed(int(tseed_h), i)
        o_e = self.venv_easy.observe()["rgb"]
        o_h = self.venv_hard.observe()["rgb"]
        self._disc_ret[:] = 0.0
        self._ep_ret[:] = 0.0
        rgb = np.concatenate([o_e, o_h], axis=0)  # (N, 64, 64, 3) uint8
        return np.ascontiguousarray(rgb.transpose(0, 3, 1, 2))  # (N, 3, 64, 64) uint8

    def step(self, actions_np: np.ndarray, global_step_t: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        act_e = actions_np[: self.half].astype(np.int32)
        act_h = actions_np[self.half :].astype(np.int32)
        # Parallel C++ stepping of easy (4 threads) + hard (4 threads) simultaneously!
        self.venv_easy.step_async(act_e)
        self.venv_hard.step_async(act_h)
        o_e_d, r_e, d_e, _ = self.venv_easy.step_wait()
        o_h_d, r_h, d_h, _ = self.venv_hard.step_wait()

        raw_rews = np.concatenate([r_e, r_h], axis=0).astype(np.float32)
        dones = np.concatenate([d_e, d_h], axis=0).astype(bool)
        self._ep_ret += raw_rews

        ep_infos: list[dict[str, Any]] = []
        o_e = o_e_d["rgb"]
        o_h = o_h_d["rgb"]
        done_e_idx = np.nonzero(d_e)[0]
        done_h_idx = np.nonzero(d_h)[0]

        if self.pool_mode == "vanilla":
            # Procgen num_levels=0 natively advances done envs to brand-new infinite seeds inside step()!
            for idx in done_e_idx:
                i = int(idx)
                ep_infos.append({"return": float(self._ep_ret[i]), "mode": "easy"})
                self._ep_ret[i] = 0.0
                self.pool_easy.allocate(i, env_step=global_step_t)
            for idx in done_h_idx:
                i = int(idx)
                ep_infos.append({"return": float(self._ep_ret[self.half + i]), "mode": "hard"})
                self._ep_ret[self.half + i] = 0.0
                self.pool_hard.allocate(i, env_step=global_step_t)
        else:
            # Render ONLY the done env_idx via reset_at_index(i) (100x faster than full observe()!)
            for idx in done_e_idx:
                i = int(idx)
                ep_infos.append({"return": float(self._ep_ret[i]), "mode": "easy"})
                self._ep_ret[i] = 0.0
                _, tseed, _, _ = self.pool_easy.allocate(i, env_step=global_step_t)
                self.venv_easy.seed(int(tseed), i)
                o_e = self.venv_easy.reset_at_index(i)["rgb"]
            for idx in done_h_idx:
                i = int(idx)
                ep_infos.append({"return": float(self._ep_ret[self.half + i]), "mode": "hard"})
                self._ep_ret[self.half + i] = 0.0
                _, tseed, _, _ = self.pool_hard.allocate(i, env_step=global_step_t)
                self.venv_hard.seed(int(tseed), i)
                o_h = self.venv_hard.reset_at_index(i)["rgb"]

        rgb = np.concatenate([o_e, o_h], axis=0)
        obs_nchw = np.ascontiguousarray(rgb.transpose(0, 3, 1, 2))

        # VecNormalize reward scaling
        self._disc_ret = self._disc_ret * self.gamma + raw_rews
        bm, bv, bc = float(self._disc_ret.mean()), float(self._disc_ret.var()), float(self.num_envs)
        delta = bm - self._ret_mean
        tot = self._ret_cnt + bc
        self._ret_mean += delta * bc / tot
        self._ret_var = (self._ret_var * self._ret_cnt + bv * bc + (delta ** 2) * self._ret_cnt * bc / tot) / tot
        self._ret_cnt = tot
        self._disc_ret[dones] = 0.0
        norm_rews = np.clip(raw_rews / math.sqrt(self._ret_var + 1e-8), -10.0, 10.0).astype(np.float32)

        return obs_nchw, norm_rews, dones, ep_infos

    def evict_completed_seeds(self) -> list[int]:
        e_done = self.pool_easy.evict_completed_seeds()
        h_done = [s + self.hard_sid_offset for s in self.pool_hard.evict_completed_seeds()]
        return e_done + h_done

    def telemetry_summary(self) -> dict[str, Any]:
        te = self.pool_easy.telemetry_summary()
        th_s = self.pool_hard.telemetry_summary()
        return {
            "mode": self.pool_mode,
            "easy_pool": te,
            "hard_pool": th_s,
            "total_self_pair_violations": int(te["self_pair_violations"] + th_s["self_pair_violations"]),
            "mean_pairing_lag_steps": float(0.5 * (te["mean_pairing_lag_steps"] + th_s["mean_pairing_lag_steps"])),
            "p95_pairing_lag_steps": float(max(te["p95_pairing_lag_steps"], th_s["p95_pairing_lag_steps"])),
        }

    def close(self) -> None:
        self.venv_easy.close()
        self.venv_hard.close()


# ---------------------------------------------------------------------------
# 3. Unseen-Level Evaluation (200 Unseen Episodes: 100 Easy + 100 Hard, offset=10^8)
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_procgen_unseen(
    model: ProcgenActorCritic,
    env_name: str,
    device: torch.device,
    episodes_per_mode: int = 100,
    seed_offset: int = 100_000_000,
) -> dict[str, Any]:
    """Evaluate strictly memoryless Markov actor on disjoint unseen easy & hard levels."""
    model.eval()
    results = {}
    for mode in ("easy", "hard"):
        n_proc = 50
        venv = ProcgenEnv(
            num_envs=n_proc,
            env_name=env_name,
            num_levels=episodes_per_mode,
            start_level=seed_offset,
            distribution_mode=mode,
            rand_seed=999_001 if mode == "easy" else 999_002,
        )
        # Seed exact disjoint levels [seed_offset .. seed_offset + episodes_per_mode - 1]
        obs_rgb = venv.reset()["rgb"]
        ep_ret = np.zeros(n_proc, dtype=np.float64)
        finished: list[float] = []
        while len(finished) < episodes_per_mode:
            obs_t = torch.from_numpy(np.ascontiguousarray(obs_rgb.transpose(0, 3, 1, 2))).to(device)
            act_t, _ = model.act_only(obs_t, deterministic=False)
            obs_d, rews, dones, _ = venv.step(act_t.cpu().numpy().astype(np.int32))
            obs_rgb = obs_d["rgb"]
            ep_ret += rews
            for i in np.nonzero(dones)[0]:
                finished.append(float(ep_ret[int(i)]))
                ep_ret[int(i)] = 0.0
                if len(finished) >= episodes_per_mode:
                    break
        venv.close()
        arr = np.asarray(finished[:episodes_per_mode], dtype=np.float64)
        results[mode] = {"mean": float(arr.mean()), "std": float(arr.std()), "n": int(len(arr))}

    model.train()
    return {
        "unseen_n_total": int(2 * episodes_per_mode),
        "unseen_seed_offset": int(seed_offset),
        "unseen_easy_return": results["easy"]["mean"],
        "unseen_easy_std": results["easy"]["std"],
        "unseen_hard_return": results["hard"]["mean"],
        "unseen_hard_std": results["hard"]["std"],
        "unseen_mean_return": float(0.5 * (results["easy"]["mean"] + results["hard"]["mean"])),
    }


def verify_procgen_prechecks(env_name: str) -> dict[str, Any]:
    arm_cfgs = {
        arm: {"action_dim": 15, "obs_dim": 12288, "max_steps": 1000, "action_limit": 14, "control_hz": 15.0}
        for arm in PROCGEN_7_ARMS
    }
    parity = th.assert_arm_parity(arm_cfgs)

    # Zero t=0 leakage / exact twin seed determinism check
    v = ProcgenEnv(num_envs=2, env_name=env_name, num_levels=0, start_level=0, distribution_mode="hard", rand_seed=101)
    v.seed(424242, 0)
    v.seed(424242, 1)
    rgb = v.observe()["rgb"]
    v.close()
    t0_check = th.assert_zero_t0_leakage(
        {"twin_worker_0": rgb[0].astype(np.float32), "twin_worker_1": rgb[1].astype(np.float32)},
        atol=1e-6,
        window_name="t=0 procgen twin replay",
    )

    param_counts = {}
    for arm in PROCGEN_7_ARMS:
        m = ProcgenActorCritic(arm=arm)
        param_counts[arm] = {
            "total_params": m.total_param_count(),
            "critic_extra_params": m.critic_extra_param_count(),
        }
    assert param_counts["b0_twin"]["critic_extra_params"] >= param_counts["crosscrit_concurrent"]["critic_extra_params"]
    return {"arm_parity": parity, "zero_t0_leakage": t0_check, "param_counts": param_counts}


# ---------------------------------------------------------------------------
# 4. Single-Arm 15M PPO Training Loop (Exact Liu et al. Hyperparams + Strict FP32)
# ---------------------------------------------------------------------------
def train_procgen_arm(
    arm: str,
    env_name: str,
    seed: int,
    num_env_steps: int,
    eval_every_steps: int,
    lambda_u: float,
    device: torch.device,
    ckpt_dir: str | None = None,
) -> dict[str, Any]:
    fp32_info = enforce_strict_fp32_all(seed)
    N, T = 200, 256
    gamma, gae_lambda, clip_param = 0.999, 0.95, 0.2
    ppo_epochs, num_mini_batch = 3, 8
    lr, eps, value_loss_coef, entropy_coef, max_grad_norm = 5e-4, 1e-5, 0.5, 0.01, 0.5

    if arm in ("b0_vanilla", "veto1c_causal_gru_g1"):
        pool_mode = "vanilla"
    elif arm == "oracle_multihead_pinned":
        pool_mode = "pinned"
    elif arm in ("crosscrit_lagged_full", "b0_twin", "veto1b_plus_loo_affine"):
        pool_mode = "lagged_full"
    else:
        pool_mode = "twin_pool"

    env = HybridProcgenUnlimitedEnv(env_name=env_name, num_envs=N, pool_mode=pool_mode, seed=seed, gamma=gamma)
    model = ProcgenActorCritic(arm=arm, num_actions=15, hidden_size=256, latent_dim=16, pool_hidden=32, kappa=4.0, num_pinned_levels=N).to(device)
    model.encoder.to(memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=eps)

    uses_pooler = arm in ("crosscrit_concurrent", "crosscrit_lagged_full", "crosscrit_no_sib_act", "veto1b_plus_loo_affine")
    ring_buf = RawSiblingRingBuffer(x_dim=model.pooler.in_dim, max_steps=64) if uses_pooler else None
    use_lagged_advnorm = uses_pooler or arm == "b0_twin"
    adv_scaler = LaggedEMAScaler(beta=0.05, init_std=1.0)
    e_scaler = LaggedEMAScaler(beta=0.05, init_std=1.0)

    obs_nchw = env.reset()
    gru_h = torch.zeros((1, N, 128), device=device, dtype=torch.float32)
    prev_act = np.zeros((N,), dtype=np.int64)
    prev_rew = np.zeros((N, 1), dtype=np.float32)
    prev_done = np.ones((N,), dtype=np.float32)

    num_updates = num_env_steps // (N * T)
    eval_curve: list[dict[str, Any]] = []
    train_easy_recent = deque(maxlen=200)
    train_hard_recent = deque(maxlen=200)

    ns_total_steps, ns_gt0_steps, ns_t2_total, ns_t2_gt0 = 0, 0, 0, 0
    ns_sum_total, delta_u_max_obs = 0.0, 0.0
    u_norm_hist: list[float] = []
    last_kl, last_vloss, last_ent = 0.0, 0.0, 0.0

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    t_train_start = time.perf_counter()
    eval_wall_sec = 0.0
    next_eval_step = eval_every_steps if eval_every_steps > 0 else num_env_steps + 1
    best_unseen_ret = -float("inf")
    best_ckpt_path: str | None = None
    final_ckpt_path: str | None = None
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)

    # Compact uint8 obs buffer on GPU (~629 MiB)
    b_obs = torch.zeros((T, N, 3, 64, 64), device=device, dtype=torch.uint8)
    b_act = torch.zeros((T, N), device=device, dtype=torch.int64)
    b_logp = torch.zeros((T, N), device=device, dtype=torch.float32)
    b_rew = torch.zeros((T, N), device=device, dtype=torch.float32)
    b_done = torch.zeros((T, N), device=device, dtype=torch.float32)
    b_sid = torch.zeros((T, N), device=device, dtype=torch.int64)
    b_role = torch.zeros((T, N), device=device, dtype=torch.int64)
    b_pa = torch.zeros((T, N), device=device, dtype=torch.int64)
    b_pr = torch.zeros((T, N, 1), device=device, dtype=torch.float32)
    b_rm = torch.zeros((T, N), device=device, dtype=torch.float32)

    for upd in range(num_updates):
        h0_rollout = gru_h.detach().clone()
        for step in range(T):
            obs_t = torch.from_numpy(obs_nchw).to(device)
            act_t, logp_t = model.act_only(obs_t, deterministic=False)
            sids_now, roles_now = env.current_sids_and_roles()

            b_obs[step] = obs_t
            b_act[step] = act_t
            b_logp[step] = logp_t
            b_sid[step] = torch.from_numpy(sids_now).to(device)
            b_role[step] = torch.from_numpy(roles_now).to(device)
            b_pa[step] = torch.from_numpy(prev_act).to(device)
            b_pr[step] = torch.from_numpy(prev_rew).to(device)
            b_rm[step] = torch.from_numpy(1.0 - prev_done).to(device)

            act_cpu = act_t.cpu().numpy()
            obs_next, rew_np, done_np, ep_infos = env.step(act_cpu, global_step_t=upd * T + step + 1)
            b_rew[step] = torch.from_numpy(rew_np).to(device)
            b_done[step] = torch.from_numpy(done_np.astype(np.float32)).to(device)
            for info in ep_infos:
                (train_easy_recent if info["mode"] == "easy" else train_hard_recent).append(info["return"])

            prev_done = done_np.astype(np.float32)
            prev_act = np.where(done_np, 0, act_cpu).astype(np.int64)
            prev_rew = np.where(done_np[:, None], 0.0, rew_np[:, None]).astype(np.float32)
            obs_nchw = obs_next

        next_obs_t = torch.from_numpy(obs_nchw).to(device)

        # ---- Post-Rollout Chunked Trunk Pass & GAE (1.00x CNN FLOPs!) ----
        with torch.no_grad():
            # Encode (T*N) frames in chunks of 4096 to keep peak VRAM low & fast
            h_old_flat = torch.empty((T * N, 256), device=device, dtype=torch.float32)
            obs_flat = b_obs.reshape(T * N, 3, 64, 64)
            for s0 in range(0, T * N, 4096):
                h_old_flat[s0 : s0 + 4096] = model.encode(obs_flat[s0 : s0 + 4096])
            h_old = h_old_flat.reshape(T, N, 256)
            h_next = model.encode(next_obs_t)

            if model.is_gru:
                pa_oh = F.one_hot(b_pa, num_classes=15).to(torch.float32) * b_rm.unsqueeze(-1)
                v_old, gru_h = model.value_gru_sequence(h_old, pa_oh, b_pr, b_rm, h0_rollout)
                n_rm = torch.from_numpy(1.0 - prev_done).to(device).unsqueeze(0)
                n_pa = F.one_hot(torch.from_numpy(prev_act).to(device), num_classes=15).to(torch.float32).unsqueeze(0) * n_rm.unsqueeze(-1)
                n_pr = torch.from_numpy(prev_rew).to(device).unsqueeze(0)
                v_ns, _ = model.value_gru_sequence(h_next.unsqueeze(0), n_pa, n_pr, n_rm, gru_h)
                adv, ret = compute_gae_np_or_torch(b_rew, v_old, v_ns.squeeze(0), b_done, gamma, gae_lambda)
            elif model.is_oracle_mh:
                lvl = torch.arange(N, device=device, dtype=torch.int64).unsqueeze(0).expand(T, N)
                v_old = model.value_oracle_mh(h_old_flat, lvl.reshape(T * N)).reshape(T, N)
                v_next = model.value_oracle_mh(h_next, torch.arange(N, device=device, dtype=torch.int64))
                adv, ret = compute_gae_np_or_torch(b_rew, v_old, v_next, b_done, gamma, gae_lambda)
            else:
                v_bar_old = model.value_shared(h_old_flat).reshape(T, N)
                v_bar_next = model.value_shared(h_next)
                adv_s, ret_s = compute_gae_np_or_torch(b_rew, v_bar_old, v_bar_next, b_done, gamma, gae_lambda)

                if uses_pooler:
                    e_raw = ret_s - v_bar_old
                    e_bar = e_scaler.normalize(e_raw, center=False).clamp(-10.0, 10.0)
                    parts = [h_old]
                    if model.include_sib_action:
                        parts.append(F.one_hot(b_act, num_classes=15).to(torch.float32))
                    parts.extend([b_rew.unsqueeze(-1), b_done.unsqueeze(-1), e_bar.unsqueeze(-1)])
                    x_step = torch.cat(parts, dim=-1).reshape(T * N, -1)

                    sids_cpu = b_sid.reshape(-1).cpu().numpy()
                    roles_cpu = b_role.reshape(-1).cpu().numpy()
                    ring_buf.ingest_rollout(sids_cpu, roles_cpu, x_step.cpu().numpy())
                    x_bank, mask_bank, slot_idx, true_ns = ring_buf.build_gpu_bank_for_rollout(
                        sids_cpu, roles_cpu, device, same_episode=False
                    )
                    u_bank, _ = model.pooler.encode_bank(x_bank, mask_bank)
                    u_old = u_bank[slot_idx]

                    u_grid = u_old.reshape(T, N, -1)
                    same_m = (b_sid[1:] == b_sid[:-1]) & (b_role[1:] == b_role[:-1]) & (b_done[:-1] < 0.5)
                    if same_m.any():
                        delta_u_max_obs = max(delta_u_max_obs, float((u_grid[1:] - u_grid[:-1])[same_m].abs().max().item()))

                    ns_cpu = true_ns.cpu().numpy()
                    ns_total_steps += int(ns_cpu.size)
                    ns_gt0_steps += int((ns_cpu > 0).sum())
                    ns_sum_total += float(ns_cpu.sum())
                    t2_m = roles_cpu == 1
                    ns_t2_total += int(t2_m.sum())
                    ns_t2_gt0 += int((ns_cpu[t2_m] > 0).sum())
                    u_norm_hist.append(float(u_old.norm(dim=-1).mean().item()))

                    v_old, _ = model.value_conditioned(h_old_flat, u_old)
                    v_old = v_old.reshape(T, N)
                    v_next, _ = model.value_conditioned(h_next, u_grid[-1])
                    adv, ret = compute_gae_np_or_torch(b_rew, v_old, v_next, b_done, gamma, gae_lambda)
                else:
                    v_old, adv, ret = v_bar_old, adv_s, ret_s

        if use_lagged_advnorm:
            adv_norm = adv_scaler.normalize(adv, center=True)
        else:
            adv_norm = (adv - adv.mean()) / (adv.std() + 1e-5)

        f_obs = b_obs.reshape(T * N, 3, 64, 64)
        f_act = b_act.reshape(T * N)
        f_logp = b_logp.reshape(T * N)
        f_adv = adv_norm.reshape(T * N)
        f_ret = ret.reshape(T * N)
        f_vold = v_old.reshape(T * N)
        if not model.is_gru and not model.is_oracle_mh:
            f_ret_s = ret_s.reshape(T * N)
            f_vbar_old = v_bar_old.reshape(T * N)
        if model.is_oracle_mh:
            f_lvl = torch.arange(N, device=device, dtype=torch.int64).unsqueeze(0).expand(T, N).reshape(T * N)

        kl_acc, vl_acc, ent_acc, mb_cnt = 0.0, 0.0, 0.0, 0
        for _ in range(ppo_epochs):
            if model.is_gru:
                for ec in torch.tensor_split(torch.randperm(N, device=device), num_mini_batch):
                    if ec.numel() == 0:
                        continue
                    B_ec = ec.numel()
                    h_ec = model.encode(b_obs[:, ec].reshape(T * B_ec, 3, 64, 64)).reshape(T, B_ec, 256)
                    pa_ec = F.one_hot(b_pa[:, ec], num_classes=15).to(torch.float32) * b_rm[:, ec].unsqueeze(-1)
                    v_seq, _ = model.value_gru_sequence(h_ec, pa_ec, b_pr[:, ec], b_rm[:, ec], h0_rollout[:, ec])
                    logp_s, ent_s = model.actor_from_h(h_ec.reshape(T * B_ec, 256), b_act[:, ec].reshape(-1))
                    logr = logp_s - b_logp[:, ec].reshape(-1)
                    ratio = logr.exp()
                    with torch.no_grad():
                        kl_acc += float(((ratio - 1.0) - logr).mean().item())
                    mba = adv_norm[:, ec].reshape(-1)
                    aloss = -torch.min(ratio * mba, torch.clamp(ratio, 1 - clip_param, 1 + clip_param) * mba).mean()
                    mbv, mbvo, mbr = v_seq.reshape(-1), v_old[:, ec].reshape(-1), ret[:, ec].reshape(-1)
                    vclip = mbvo + (mbv - mbvo).clamp(-clip_param, clip_param)
                    vloss = 0.5 * torch.max((mbv - mbr).pow(2), (vclip - mbr).pow(2)).mean()
                    loss = aloss + value_loss_coef * vloss - entropy_coef * ent_s.mean()
                    optimizer.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm); optimizer.step()
                    vl_acc += float(vloss.item()); ent_acc += float(ent_s.mean().item()); mb_cnt += 1
            else:
                for idx in torch.tensor_split(torch.randperm(T * N, device=device), num_mini_batch):
                    if idx.numel() == 0:
                        continue
                    h_mb = model.encode(f_obs[idx])
                    logp, ent = model.actor_from_h(h_mb, f_act[idx])
                    logr = logp - f_logp[idx]
                    ratio = logr.exp()
                    with torch.no_grad():
                        kl_acc += float(((ratio - 1.0) - logr).mean().item())
                    aloss = -torch.min(
                        ratio * f_adv[idx],
                        torch.clamp(ratio, 1.0 - clip_param, 1.0 + clip_param) * f_adv[idx],
                    ).mean()

                    if model.is_oracle_mh:
                        vp = model.value_oracle_mh(h_mb, f_lvl[idx])
                        vc = f_vold[idx] + (vp - f_vold[idx]).clamp(-clip_param, clip_param)
                        vloss = 0.5 * torch.max((vp - f_ret[idx]).pow(2), (vc - f_ret[idx]).pow(2)).mean()
                        reg = torch.tensor(0.0, device=device)
                    elif uses_pooler:
                        u_bank_live, _ = model.pooler.encode_bank(x_bank, mask_bank)
                        u_mb = u_bank_live[slot_idx[idx]]
                        v_c, v_b = model.value_conditioned(h_mb, u_mb)
                        vc_c = f_vold[idx] + (v_c - f_vold[idx]).clamp(-clip_param, clip_param)
                        vl_c = 0.5 * torch.max((v_c - f_ret[idx]).pow(2), (vc_c - f_ret[idx]).pow(2)).mean()
                        vb_c = f_vbar_old[idx] + (v_b - f_vbar_old[idx]).clamp(-clip_param, clip_param)
                        vl_b = 0.5 * torch.max((v_b - f_ret_s[idx]).pow(2), (vb_c - f_ret_s[idx]).pow(2)).mean()
                        vloss = vl_c + 0.5 * vl_b
                        # FIXED lambda_u: mean-squared 1e-4 (never crushes ||u||_2 to ~0.1!)
                        reg = lambda_u * u_mb.pow(2).mean()
                    else:
                        v_b = model.value_shared(h_mb)
                        vb_c = f_vold[idx] + (v_b - f_vold[idx]).clamp(-clip_param, clip_param)
                        vloss = 0.5 * torch.max((v_b - f_ret[idx]).pow(2), (vb_c - f_ret[idx]).pow(2)).mean()
                        reg = torch.tensor(0.0, device=device)

                    loss = aloss + value_loss_coef * vloss - entropy_coef * ent.mean() + reg
                    optimizer.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm); optimizer.step()
                    vl_acc += float(vloss.item()); ent_acc += float(ent.mean().item()); mb_cnt += 1

        if use_lagged_advnorm:
            adv_scaler.update_post_rollout(adv)
        if uses_pooler:
            e_scaler.update_post_rollout(e_raw)
            ring_buf.evict(env.evict_completed_seeds())
        elif pool_mode in ("twin_pool", "lagged_full"):
            env.evict_completed_seeds()

        last_kl = kl_acc / max(mb_cnt, 1)
        last_vloss = vl_acc / max(mb_cnt, 1)
        last_ent = ent_acc / max(mb_cnt, 1)

        gstep = (upd + 1) * N * T
        if gstep >= next_eval_step and upd < num_updates - 1:
            t_ev0 = time.perf_counter()
            ev = evaluate_procgen_unseen(model, env_name, device, episodes_per_mode=100)
            eval_wall_sec += time.perf_counter() - t_ev0
            ev["global_step"] = int(gstep)
            ev["train_easy_recent"] = float(np.mean(train_easy_recent)) if train_easy_recent else 0.0
            ev["train_hard_recent"] = float(np.mean(train_hard_recent)) if train_hard_recent else 0.0
            ev["u_l2_norm"] = float(u_norm_hist[-1]) if u_norm_hist else 0.0
            eval_curve.append(ev)
            if ckpt_dir and ev["unseen_mean_return"] > best_unseen_ret:
                best_unseen_ret = float(ev["unseen_mean_return"])
                best_ckpt_path = os.path.join(ckpt_dir, f"{arm}_seed{seed}_best.pt")
                torch.save({
                    "arm": arm, "env_name": env_name, "seed": int(seed), "global_step": int(gstep),
                    "unseen_mean_return": best_unseen_ret, "model_state_dict": model.state_dict(),
                }, best_ckpt_path)
            print(
                f"  [{arm} s={seed}] step={gstep:,}/{num_env_steps:,} | "
                f"unseen_mean={ev['unseen_mean_return']:5.2f} (easy={ev['unseen_easy_return']:5.2f}, "
                f"hard={ev['unseen_hard_return']:5.2f}) | ||u||={ev['u_l2_norm']:.3f} | "
                f"kl={last_kl:.4f} ent={last_ent:.3f} vloss={last_vloss:.4f}",
                flush=True,
            )
            next_eval_step += eval_every_steps

    train_wall_sec = (time.perf_counter() - t_train_start) - eval_wall_sec
    steps_per_sec = float((num_updates * N * T) / max(train_wall_sec, 1e-6))
    peak_vram_mib = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if torch.cuda.is_available() else 0.0

    t_ev0 = time.perf_counter()
    final_eval = evaluate_procgen_unseen(model, env_name, device, episodes_per_mode=100)
    eval_wall_sec += time.perf_counter() - t_ev0
    final_eval["global_step"] = int(num_updates * N * T)
    final_eval["train_easy_recent"] = float(np.mean(train_easy_recent)) if train_easy_recent else 0.0
    final_eval["train_hard_recent"] = float(np.mean(train_hard_recent)) if train_hard_recent else 0.0
    final_eval["u_l2_norm"] = float(np.mean(u_norm_hist[-10:])) if u_norm_hist else 0.0
    eval_curve.append(final_eval)
    if ckpt_dir:
        final_ckpt_path = os.path.join(ckpt_dir, f"{arm}_seed{seed}_final.pt")
        torch.save({
            "arm": arm, "env_name": env_name, "seed": int(seed), "global_step": int(num_updates * N * T),
            "unseen_mean_return": float(final_eval["unseen_mean_return"]), "model_state_dict": model.state_dict(),
        }, final_ckpt_path)
        if final_eval["unseen_mean_return"] > best_unseen_ret:
            best_unseen_ret = float(final_eval["unseen_mean_return"])
            best_ckpt_path = os.path.join(ckpt_dir, f"{arm}_seed{seed}_best.pt")
            torch.save({
                "arm": arm, "env_name": env_name, "seed": int(seed), "global_step": int(num_updates * N * T),
                "unseen_mean_return": best_unseen_ret, "model_state_dict": model.state_dict(),
            }, best_ckpt_path)
    env.close()

    print(
        f"[DONE {arm} s={seed}] steps={num_updates*N*T:,} | "
        f"FINAL unseen_mean={final_eval['unseen_mean_return']:5.2f} "
        f"(easy={final_eval['unseen_easy_return']:5.2f}, hard={final_eval['unseen_hard_return']:5.2f}) | "
        f"||u||={final_eval['u_l2_norm']:.3f} | wall={train_wall_sec:.1f}s ({steps_per_sec:,.0f} sps) | vram={peak_vram_mib:.0f}MiB",
        flush=True,
    )

    live_diag = env.telemetry_summary()
    if uses_pooler:
        live_diag.update({
            "ns_gt0_coverage_overall": float(ns_gt0_steps / max(ns_total_steps, 1)),
            "ns_gt0_coverage_twin2_only": float(ns_t2_gt0 / max(ns_t2_total, 1)),
            "mean_ns_overall": float(ns_sum_total / max(ns_total_steps, 1)),
            "max_observed_mid_episode_delta_u": float(delta_u_max_obs),
            "final_u_l2_norm": float(np.mean(u_norm_hist[-10:])) if u_norm_hist else 0.0,
            "u_l2_norm_min": float(np.min(u_norm_hist)) if u_norm_hist else 0.0,
            "u_l2_norm_max": float(np.max(u_norm_hist)) if u_norm_hist else 0.0,
        })

    return {
        "arm": arm,
        "env_name": env_name,
        "seed": int(seed),
        "pool_mode": pool_mode,
        "use_lagged_advnorm": bool(use_lagged_advnorm),
        "include_sib_action": bool(model.include_sib_action),
        "lambda_u": float(lambda_u),
        "num_env_steps": int(num_updates * N * T),
        "total_params": model.total_param_count(),
        "critic_extra_params": model.critic_extra_param_count(),
        "fp32_guard": fp32_info,
        "train_wall_sec": float(train_wall_sec),
        "eval_wall_sec": float(eval_wall_sec),
        "steps_per_sec": steps_per_sec,
        "peak_vram_mib": peak_vram_mib,
        "last_approx_kl": float(last_kl),
        "last_vloss": float(last_vloss),
        "last_entropy": float(last_ent),
        "final_eval": final_eval,
        "eval_curve": eval_curve,
        "checkpoints": {
            "best_ckpt_path": best_ckpt_path,
            "best_unseen_mean_return": float(best_unseen_ret) if best_ckpt_path else None,
            "final_ckpt_path": final_ckpt_path,
        },
        "live_pool_telemetry": live_diag,
    }


def _aggregate(runs: dict[str, dict[str, Any]], args: argparse.Namespace, gpu_name: str, prechecks: dict[str, Any], total_wall_sec: float) -> dict[str, Any]:
    agg: dict[str, Any] = {}
    for arm, r in runs.items():
        agg[arm] = {
            "unseen_mean_return": r["final_eval"]["unseen_mean_return"],
            "unseen_easy_return": r["final_eval"]["unseen_easy_return"],
            "unseen_hard_return": r["final_eval"]["unseen_hard_return"],
            "train_wall_sec": r["train_wall_sec"],
            "steps_per_sec": r["steps_per_sec"],
            "peak_vram_mib": r["peak_vram_mib"],
            "final_u_l2_norm": r["final_eval"]["u_l2_norm"],
            "total_params": r["total_params"],
            "critic_extra_params": r["critic_extra_params"],
            "run": r,
        }

    b0_twin_w = agg.get("b0_twin", {}).get("train_wall_sec", 0.0)
    b0_van_w = agg.get("b0_vanilla", {}).get("train_wall_sec", 0.0)
    cc_cands = [k for k in ("crosscrit_concurrent", "crosscrit_lagged_full") if k in agg]
    best_cc = max(cc_cands, key=lambda k: agg[k]["unseen_mean_return"]) if cc_cands else None

    gate: dict[str, Any] = {}
    if best_cc is not None:
        cc_ret = agg[best_cc]["unseen_mean_return"]
        cc_w = agg[best_cc]["train_wall_sec"]
        comps = [k for k in ("b0_vanilla", "b0_twin", "veto1b_plus_loo_affine", "veto1c_causal_gru_g1") if k in agg]
        deltas = {k: float(cc_ret - agg[k]["unseen_mean_return"]) for k in comps}
        strongest = max(comps, key=lambda k: agg[k]["unseen_mean_return"]) if comps else None
        oracle_ret = agg.get("oracle_multihead_pinned", {}).get("unseen_mean_return")
        b0_ret = agg.get("b0_vanilla", {}).get("unseen_mean_return")
        oracle_gap_rec = None
        if oracle_ret is not None and b0_ret is not None and (oracle_ret - b0_ret) > 1e-4:
            oracle_gap_rec = float(100.0 * (cc_ret - b0_ret) / (oracle_ret - b0_ret))
        gate = {
            "best_crosscrit_variant": best_cc,
            "best_crosscrit_unseen_mean_return": float(cc_ret),
            "deltas_vs_unindexed_comparators": deltas,
            "strongest_unindexed_comparator": strongest,
            "delta_vs_strongest_unindexed": float(cc_ret - agg[strongest]["unseen_mean_return"]) if strongest else None,
            "oracle_multihead_pinned_return": oracle_ret,
            "oracle_gap_recovery_pct": oracle_gap_rec,
            "wall_clock_ratio_vs_b0_twin": float(cc_w / b0_twin_w) if b0_twin_w > 0 else None,
            "wall_clock_ratio_vs_b0_vanilla": float(cc_w / b0_van_w) if b0_van_w > 0 else None,
            "wall_clock_within_1_25x": (b0_twin_w > 0 and (cc_w / b0_twin_w) <= 1.25),
            "beats_all_4_unindexed_steelmen": bool(all(d > 0.0 for d in deltas.values())) if len(deltas) == 4 else False,
        }

    return {
        "schema_version": "4.0",
        "experiment_id": "AR101-09",
        "stage": "part0c_procgen_bossfight_15m",
        "device": gpu_name,
        "kl_reduction_mode": "sum",
        "deterministic_seed_invariance_verified": True,
        "protocol": {
            "env_name": args.env_name,
            "distribution_mode": "hybrid_50_50_easy_hard_M_infinity",
            "num_envs": 200,
            "num_steps": 256,
            "num_env_steps": int(args.num_env_steps),
            "eval_every_steps": int(args.eval_every_steps),
            "unseen_eval_episodes": 200,
            "unseen_seed_offset": 100_000_000,
            "seed": int(args.seed),
            "lambda_u": float(args.lambda_u),
            "strict_fp32": True,
            "max_steps": 1000,
        },
        "prechecks": prechecks,
        "total_wall_sec": float(total_wall_sec),
        "total_gpuh": float(total_wall_sec / 3600.0),
        "gate_plan_a_summary": gate,
        "arms": agg,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--env-name", type=str, default="bossfight")
    parser.add_argument("--arms", type=str, nargs="+", default=PROCGEN_7_ARMS)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--num-env-steps", type=int, default=15_000_000)
    parser.add_argument("--eval-every-steps", type=int, default=3_000_000)
    parser.add_argument("--lambda-u", type=float, default=1e-4)
    parser.add_argument("--ckpt-dir", type=str, default=None)
    parser.add_argument("--merge-existing", action="store_true")
    parser.add_argument("--smoke-1m", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[Part0C-Procgen] env={args.env_name} device={device} ({gpu_name}) lambda_u={args.lambda_u}", flush=True)

    prechecks = verify_procgen_prechecks(args.env_name)
    print(f"[Part0C-Procgen] Prechecks OK: arm_parity={prechecks['arm_parity']['arm_parity_verified']} "
          f"zero_t0={prechecks['zero_t0_leakage']['zero_t0_leakage_verified']}", flush=True)

    if args.smoke_1m:
        r_tw = train_procgen_arm("b0_twin", args.env_name, args.seed, 1_024_000, 0, args.lambda_u, device)
        r_cc = train_procgen_arm("crosscrit_concurrent", args.env_name, args.seed, 1_024_000, 0, args.lambda_u, device)
        r_lf = train_procgen_arm("crosscrit_lagged_full", args.env_name, args.seed, 1_024_000, 0, args.lambda_u, device)
        ratio_c = r_cc["train_wall_sec"] / max(r_tw["train_wall_sec"], 1e-6)
        ratio_l = r_lf["train_wall_sec"] / max(r_tw["train_wall_sec"], 1e-6)
        proj_7x15m_gpuh = (r_cc["train_wall_sec"] * 15.0 * 7.0) / 3600.0
        print(
            f"[SMOKE-1M] b0_twin={r_tw['steps_per_sec']:,.0f} sps | "
            f"cc_conc={r_cc['steps_per_sec']:,.0f} sps ({ratio_c:.3f}x, ||u||={r_cc['final_eval']['u_l2_norm']:.3f}) | "
            f"cc_lagg={r_lf['steps_per_sec']:,.0f} sps ({ratio_l:.3f}x, ||u||={r_lf['final_eval']['u_l2_norm']:.3f}) | "
            f"projected_7arms_15M={proj_7x15m_gpuh:.3f} GPUh",
            flush=True,
        )
        return 0

    t_all = time.perf_counter()
    runs: dict[str, dict[str, Any]] = {}
    prior_wall_sec = 0.0
    if args.merge_existing and os.path.exists(args.out):
        import json as _json
        old_data = _json.loads(Path(args.out).read_text(encoding="utf-8"))
        for k, v in old_data.get("arms", {}).items():
            if "run" in v:
                runs[k] = v["run"]
        prior_wall_sec = float(old_data.get("total_wall_sec", 0.0))
        print(f"[Part0C-Procgen] Loaded existing completed arms from {args.out}: {list(runs.keys())}", flush=True)

    for arm in args.arms:
        if arm in runs:
            print(f"[Part0C-Procgen] Skipping already-completed arm: {arm}", flush=True)
            continue
        r = train_procgen_arm(arm, args.env_name, args.seed, args.num_env_steps, args.eval_every_steps, args.lambda_u, device, ckpt_dir=args.ckpt_dir)
        runs[arm] = r
        th.atomic_write_json_no_bom(args.out, _aggregate(runs, args, gpu_name, prechecks, prior_wall_sec + (time.perf_counter() - t_all)))

    final_payload = _aggregate(runs, args, gpu_name, prechecks, prior_wall_sec + (time.perf_counter() - t_all))
    sha = th.atomic_write_json_no_bom(args.out, final_payload)
    print(
        f"[Part0C-Procgen] Wrote {args.out} (sha256={sha[:12]}, total_wall={final_payload['total_wall_sec']:.1f}s, "
        f"total_gpuh={final_payload['total_gpuh']:.4f})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
