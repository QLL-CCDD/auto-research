#!/usr/bin/env python3
"""AR101-09 CrossCrit core components (v2 — incorporating all 6 P0 patches from External Audit #87).

Key P0 upgrades:
  P0-1: Abolished pseudo pair-axis minibatching and post-MLP 17-float drift cache ->
        replaced with RawSiblingRingBuffer (M<=64 compact raw step tuples per (seed_id, role),
        re-encoded LIVE under current pooler weights psi_k) + whole-batch sg(h) scatter-pool;
        added LockFreeTwinSeedPool mode="lagged_full" (Twin-2 runs after Twin-1 completes,
        eliminating truncation blind-spot!) alongside mode="twin_pool" (concurrent FIFO).
  P0-2: Sealed paired AdvNorm 40-sigma leakage via strictly lagged EMA std (sigma_adv_old,
        sigma_e_old) updated ONLY after PPO epochs; added sibling-action ablation flag
        (include_sib_action=True/False).
  P0-3: Added 6-line Veto-1b+ LOO-AffineOffset (V = (1 + a(u))*V_bar + b(u), sequential-MDP
        analogue of POISE+PopArt) and 1-bit Mode-Oracle[easy/hard] critic comparator.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def enforce_strict_fp32_all(seed: int) -> dict[str, Any]:
    """Enforce strict IEEE-754 FP32 (no TF32, no bf16/fp16) and deterministic seeding."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.set_default_dtype(torch.float32)
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    return {
        "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        "matmul_precision": str(torch.get_float32_matmul_precision()),
        "default_dtype": str(torch.get_default_dtype()),
        "seed": int(seed),
    }


def _ortho_init(layer: nn.Linear, gain: float = math.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.constant_(layer.bias, 0.0)
    return layer


# ---------------------------------------------------------------------------
# 1. Strictly Lagged EMA Scaler (P0-2: Zero Intra-Batch Paired Leakage)
# ---------------------------------------------------------------------------
class LaggedEMAScaler:
    """Strictly lagged running std/mean updated ONLY after a rollout's PPO epochs finish.

    Because scale_old depends exclusively on rollouts < k, dividing current-rollout
    advantages or residuals by scale_old introduces EXACTLY ZERO coupling between
    paired twins (i, -i) inside rollout k.
    """

    def __init__(self, beta: float = 0.05, init_std: float = 1.0, eps: float = 1e-5) -> None:
        self.beta = float(beta)
        self.eps = float(eps)
        self._initialized = False
        self.mean = 0.0
        self.var = float(init_std ** 2)

    @property
    def std(self) -> float:
        return math.sqrt(max(self.var, 1e-8)) + self.eps

    def normalize(self, x: torch.Tensor, center: bool = False) -> torch.Tensor:
        if center:
            return (x - self.mean) / self.std
        return x / self.std

    @torch.no_grad()
    def update_post_rollout(self, x: torch.Tensor) -> None:
        xm = float(x.mean().item())
        xv = float(x.var(unbiased=False).item())
        if not math.isfinite(xm) or not math.isfinite(xv):
            return
        if not self._initialized:
            self.mean = xm
            self.var = max(xv, 1e-6)
            self._initialized = True
        else:
            b = self.beta
            self.mean = (1.0 - b) * self.mean + b * xm
            self.var = (1.0 - b) * self.var + b * max(xv, 1e-6)


# ---------------------------------------------------------------------------
# 2. Lock-Free Global Twin-Matching Seed Pool (Concurrent FIFO & Lagged-Full)
# ---------------------------------------------------------------------------
class LockFreeTwinSeedPool:
    """Global lock-free twin-matching seed pool with Concurrent-FIFO & Lagged-Full modes.

    Modes:
      - "vanilla": G=1, fresh infinite seed every reset.
      - "twin_pool": G=2 concurrent FIFO waiting queue (Twin-2 starts as soon as any other
        worker resets after Twin-1 starts).
      - "lagged_full": G=2 full-episode lagged queue (Twin-1 runs to completion FIRST, then
        seed z enters ready_seeds so Twin-2 starts with Twin-1's 100% COMPLETE trajectory,
        eliminating truncation blind-spot!).
      - "pinned": fixed finite pool L=num_envs for Oracle-ID MultiHead[z] bridge.
    """

    def __init__(
        self,
        num_envs: int,
        mode: str = "twin_pool",
        p_hardcore: float = 0.90,
        base_seed: int = 1000,
        pinned_n_hardcore: int | None = None,
    ) -> None:
        if mode not in ("vanilla", "twin_pool", "lagged_full", "pinned"):
            raise ValueError(f"Unknown pool mode: {mode}")
        self.num_envs = int(num_envs)
        self.mode = mode
        self.p_hardcore = float(p_hardcore)
        self.base_seed = int(base_seed)
        self.rng = np.random.default_rng(self.base_seed)

        self._next_seed_id = 0
        self._diff_queue: deque[bool] = deque()

        if pinned_n_hardcore is None:
            pinned_n_hardcore = int(round(self.num_envs * self.p_hardcore))
        self.pinned_n_normal = self.num_envs - pinned_n_hardcore
        self.pinned_n_hardcore = pinned_n_hardcore

        # Queue of (seed_id, terrain_seed, is_hardcore, origin_worker, push_step)
        self.waiting_seeds: deque[tuple[int, int, bool, int, int]] = deque()
        self.worker_seed_id = np.full(self.num_envs, -1, dtype=np.int64)
        self.worker_role = np.zeros(self.num_envs, dtype=np.int64)
        self.worker_is_hardcore = np.zeros(self.num_envs, dtype=bool)
        self.worker_last_seed = np.full(self.num_envs, -1, dtype=np.int64)

        self.seed_meta: dict[int, dict[str, Any]] = {}
        self.global_step_counter = 0

        # Telemetry
        self.total_resets = 0
        self.fresh_draws = 0
        self.matched_pops = 0
        self.self_pair_guard_skips = 0
        self.self_pair_violations = 0
        self.queue_lens: list[int] = []
        self.pairing_lags: list[int] = []

    def _draw_fresh(self) -> tuple[int, int, bool]:
        if not self._diff_queue:
            block = [False] * int(round(100 * (1.0 - self.p_hardcore))) + [True] * int(round(100 * self.p_hardcore))
            while len(block) < 100:
                block.append(self.p_hardcore >= 0.5)
            self.rng.shuffle(block)
            self._diff_queue.extend(block)
        seed_id = self._next_seed_id
        self._next_seed_id += 1
        is_hc = bool(self._diff_queue.popleft())
        terrain_seed = int((self.base_seed * 100003 + seed_id * 9973 + 17) % 50_000_000)
        return seed_id, terrain_seed, is_hc

    def allocate(self, worker_id: int, env_step: int | None = None) -> tuple[int, int, bool, int]:
        """Allocate (seed_id, terrain_seed, is_hardcore, twin_role) for worker_id."""
        if env_step is not None:
            self.global_step_counter = int(env_step)
        self.total_resets += 1

        # Complete previous episode on this worker
        prev_sid = int(self.worker_seed_id[worker_id])
        prev_role = int(self.worker_role[worker_id])
        if prev_sid >= 0:
            self.worker_last_seed[worker_id] = prev_sid
            if prev_sid in self.seed_meta:
                meta = self.seed_meta[prev_sid]
                meta["finished"] += 1
                # In lagged_full mode, push seed onto waiting_seeds ONLY once Twin-1 (role=0) finishes!
                if self.mode == "lagged_full" and prev_role == 0 and not meta.get("pushed_ready", False):
                    meta["pushed_ready"] = True
                    meta["ready_step"] = self.global_step_counter
                    self.waiting_seeds.append(
                        (prev_sid, meta["terrain_seed"], meta["is_hardcore"], int(worker_id), self.global_step_counter)
                    )

        if self.mode == "pinned":
            sid = int(worker_id)
            is_hc = sid >= self.pinned_n_normal
            terrain_seed = int(self.base_seed * 1000 + sid)
            role = 0
            self.worker_seed_id[worker_id] = sid
            self.worker_role[worker_id] = role
            self.worker_is_hardcore[worker_id] = is_hc
            return sid, terrain_seed, is_hc, role

        if self.mode == "vanilla":
            sid, terrain_seed, is_hc = self._draw_fresh()
            self.fresh_draws += 1
            role = 0
            self.worker_seed_id[worker_id] = sid
            self.worker_role[worker_id] = role
            self.worker_is_hardcore[worker_id] = is_hc
            return sid, terrain_seed, is_hc, role

        # twin_pool or lagged_full (G=2)
        self.queue_lens.append(len(self.waiting_seeds))
        matched = None
        rotated: list[tuple[int, int, bool, int, int]] = []
        while self.waiting_seeds:
            cand = self.waiting_seeds.popleft()
            c_sid, c_tseed, c_hc, c_origin, c_push_step = cand
            if c_origin != worker_id and c_sid != int(self.worker_last_seed[worker_id]):
                matched = cand
                break
            else:
                self.self_pair_guard_skips += 1
                rotated.append(cand)
        for item in reversed(rotated):
            self.waiting_seeds.appendleft(item)

        if matched is not None:
            sid, terrain_seed, is_hc, origin_worker, push_step = matched
            if origin_worker == worker_id:
                self.self_pair_violations += 1
            role = 1
            self.matched_pops += 1
            lag = max(0, self.global_step_counter - push_step)
            self.pairing_lags.append(int(lag))
            meta = self.seed_meta[sid]
            meta["started"] += 1
            meta["pop_step"] = self.global_step_counter
            meta["workers"].append(int(worker_id))
        else:
            sid, terrain_seed, is_hc = self._draw_fresh()
            role = 0
            self.fresh_draws += 1
            self.seed_meta[sid] = {
                "started": 1,
                "finished": 0,
                "push_step": self.global_step_counter,
                "pop_step": None,
                "workers": [int(worker_id)],
                "terrain_seed": terrain_seed,
                "is_hardcore": is_hc,
                "pushed_ready": False,
            }
            if self.mode == "twin_pool":
                self.waiting_seeds.append((sid, terrain_seed, is_hc, int(worker_id), self.global_step_counter))

        self.worker_seed_id[worker_id] = sid
        self.worker_role[worker_id] = role
        self.worker_is_hardcore[worker_id] = is_hc
        return sid, terrain_seed, is_hc, role

    def evict_completed_seeds(self) -> list[int]:
        done_ids = [
            sid for sid, m in self.seed_meta.items()
            if m["started"] >= 2 and m["finished"] >= 2
        ]
        for sid in done_ids:
            del self.seed_meta[sid]
        return done_ids

    def telemetry_summary(self) -> dict[str, Any]:
        lags = np.asarray(self.pairing_lags, dtype=np.float64) if self.pairing_lags else np.zeros(1)
        qlens = np.asarray(self.queue_lens, dtype=np.float64) if self.queue_lens else np.zeros(1)
        return {
            "mode": self.mode,
            "total_resets": int(self.total_resets),
            "fresh_draws": int(self.fresh_draws),
            "matched_pops": int(self.matched_pops),
            "self_pair_guard_skips": int(self.self_pair_guard_skips),
            "self_pair_violations": int(self.self_pair_violations),
            "mean_queue_len": float(qlens.mean()),
            "max_queue_len": int(qlens.max()),
            "mean_pairing_lag_steps": float(lags.mean()),
            "median_pairing_lag_steps": float(np.median(lags)),
            "p95_pairing_lag_steps": float(np.percentile(lags, 95)),
            "max_pairing_lag_steps": int(lags.max()),
            "active_seeds_remaining": int(len(self.seed_meta)),
        }


# ---------------------------------------------------------------------------
# 3. Raw-Feature Ring Buffer + Live Re-Encoding Sibling Pooler (P0-1)
# ---------------------------------------------------------------------------
class SiblingTransitionPooler(nn.Module):
    """Precision-gated transition pooler mapping raw detached sibling tuples -> (phi, alpha)."""

    def __init__(self, in_dim: int, hidden_dim: int = 32, latent_dim: int = 16, kappa: float = 4.0) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.latent_dim = int(latent_dim)
        self.kappa = float(kappa)
        self.fc1 = _ortho_init(nn.Linear(in_dim, hidden_dim), gain=math.sqrt(2.0))
        self.ln = nn.LayerNorm(hidden_dim)
        self.fc2 = _ortho_init(nn.Linear(hidden_dim, latent_dim + 1), gain=1.0)

    def encode_bank(self, x_bank: torch.Tensor, mask_bank: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode padded raw sibling bank x_bank (K, M, in_dim), mask_bank (K, M) -> (u_bank [K, d], n_s [K]).

        Re-encoded LIVE under current pooler weights psi_k (ZERO parameter-rotation drift!).
        Exact u = 0 when n_s == 0.
        """
        h = torch.tanh(self.ln(self.fc1(x_bank)))  # (K, M, hidden)
        out = self.fc2(h)                           # (K, M, d+1)
        phi = torch.tanh(out[..., : self.latent_dim])
        alpha = F.softplus(out[..., self.latent_dim :])  # (K, M, 1)
        m = mask_bank.unsqueeze(-1).to(torch.float32)    # (K, M, 1)
        num = (alpha * phi * m).sum(dim=1)               # (K, d)
        den = (alpha * m).sum(dim=1)                     # (K, 1)
        n_s = mask_bank.sum(dim=1).to(torch.int64)       # (K,)
        u = num / (self.kappa + den)
        u = u * (n_s > 0).unsqueeze(-1).to(torch.float32)
        return u, n_s


class RawSiblingRingBuffer:
    """Compact raw-feature reservoir/ring buffer (M <= 64 steps per (seed_id, role)).

    Replaces the post-MLP 17-float drift cache (P0-1): stores compact raw step tuples
    [sg(h_old), (opt) a, r, d, sg(e_bar)] so episodes spanning rollout boundaries or
    lagged-full completions are re-encoded LIVE under current pooler weights psi_k!
    """

    def __init__(self, x_dim: int, max_steps: int = 64) -> None:
        self.x_dim = int(x_dim)
        self.max_steps = int(max_steps)
        # (seed_id, role) -> (arr [<=M, x_dim] float32, total_seen_steps int)
        self._store: dict[tuple[int, int], tuple[np.ndarray, int]] = {}

    def ingest_rollout(self, seed_ids: np.ndarray, roles: np.ndarray, x_step_np: np.ndarray) -> None:
        """Append current rollout's raw step tuples per (seed_id, role), uniformly striding if > M."""
        keys = seed_ids.astype(np.int64) * 2 + roles.astype(np.int64)
        uniq, inv = np.unique(keys, return_inverse=True)
        for u_idx, k in enumerate(uniq):
            sid = int(k // 2)
            role = int(k % 2)
            new_rows = x_step_np[inv == u_idx]  # (L_new, x_dim)
            n_new = int(new_rows.shape[0])
            prev = self._store.get((sid, role))
            if prev is None:
                combined = new_rows
                tot_seen = n_new
            else:
                prev_rows, prev_seen = prev
                combined = np.concatenate([prev_rows, new_rows], axis=0)
                tot_seen = prev_seen + n_new
            if combined.shape[0] > self.max_steps:
                # Uniformly cover entire episode from start to latest step (never drop early or late!)
                idx = np.linspace(0, combined.shape[0] - 1, self.max_steps, dtype=np.int64)
                combined = combined[idx]
            self._store[(sid, role)] = (combined.astype(np.float32, copy=False), tot_seen)

    def build_gpu_bank_for_rollout(
        self,
        seed_ids: np.ndarray,
        roles: np.ndarray,
        device: torch.device,
        same_episode: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build padded GPU bank (x_bank [K, M, x_dim], mask_bank [K, M], sib_key_idx [T*N], true_ns [T*N]).

        Each step (sid, role) maps to its target key (sid, 1-role) if same_episode=False else (sid, role).
        Key 0 is reserved as an all-zero empty dummy entry for n_s == 0!
        """
        tgt_roles = roles if same_episode else (1 - roles)
        tgt_keys = seed_ids.astype(np.int64) * 2 + tgt_roles.astype(np.int64)
        uniq_tk, inv_tk = np.unique(tgt_keys, return_inverse=True)
        K = len(uniq_tk) + 1  # slot 0 = empty fallback
        x_bank = np.zeros((K, self.max_steps, self.x_dim), dtype=np.float32)
        mask_bank = np.zeros((K, self.max_steps), dtype=bool)
        ns_by_slot = np.zeros((K,), dtype=np.int64)

        for ui, tk in enumerate(uniq_tk):
            slot = ui + 1
            item = self._store.get((int(tk // 2), int(tk % 2)))
            if item is not None:
                rows, tot_seen = item
                L = int(rows.shape[0])
                x_bank[slot, :L] = rows
                mask_bank[slot, :L] = True
                ns_by_slot[slot] = tot_seen

        step_slot_idx = (inv_tk + 1).astype(np.int64)
        true_ns = ns_by_slot[step_slot_idx]
        return (
            torch.from_numpy(x_bank).to(device),
            torch.from_numpy(mask_bank).to(device),
            torch.from_numpy(step_slot_idx).to(device),
            torch.from_numpy(true_ns).to(device),
        )

    def evict(self, seed_ids: list[int]) -> None:
        for sid in seed_ids:
            self._store.pop((int(sid), 0), None)
            self._store.pop((int(sid), 1), None)


# ---------------------------------------------------------------------------
# 4. Unified Symmetric Actor-Critic Policy (All Part 0 Arms + P0-3 Steelmen)
# ---------------------------------------------------------------------------
class SymmetricActorCritic(nn.Module):
    """Unified Actor-Critic supporting CrossCrit & all P0-3 steelman comparator arms."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        arm: str,
        discrete: bool = False,
        hidden: int = 64,
        twin_critic_hidden: int = 87,
        latent_dim: int = 16,
        pool_hidden: int = 32,
        kappa: float = 4.0,
        num_pinned_levels: int = 100,
        include_sib_action: bool = True,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.arm = str(arm)
        self.discrete = bool(discrete)
        self.hidden = int(hidden)
        self.latent_dim = int(latent_dim)
        self.kappa = float(kappa)
        self.num_pinned_levels = int(num_pinned_levels)
        self.include_sib_action = bool(include_sib_action)

        # ---- Memoryless Markov Actor (100% IDENTICAL across all arms) ----
        self.actor_net = nn.Sequential(
            _ortho_init(nn.Linear(obs_dim, hidden)),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden, hidden)),
            nn.Tanh(),
        )
        self.actor_head = _ortho_init(nn.Linear(hidden, act_dim), gain=0.01)
        if not self.discrete:
            self.log_std = nn.Parameter(torch.zeros(act_dim, dtype=torch.float32))

        # ---- Critic Flags ----
        self.is_gru = arm in ("veto1c_causal_gru_g1", "veto1c_causal_gru_g2")
        self.is_crosscrit = arm in (
            "crosscrit",
            "crosscrit_concurrent",
            "crosscrit_lagged_full",
            "crosscrit_no_sib_act",
            "veto1e_same_ep_retro",
        )
        self.is_scalar_offset = arm == "veto1b_loo_scalar"
        self.is_affine_offset = arm == "veto1b_plus_loo_affine"
        self.is_mode_oracle = arm == "mode_oracle_1bit"
        self.is_oracle_mh = arm == "oracle_multihead_pinned"

        if arm == "crosscrit_no_sib_act":
            self.include_sib_action = False

        if self.is_gru:
            gru_in_dim = obs_dim + act_dim + 1
            self.gru_in = nn.Sequential(_ortho_init(nn.Linear(gru_in_dim, hidden)), nn.Tanh())
            self.gru = nn.GRU(hidden, hidden, batch_first=False)
            for name, param in self.gru.named_parameters():
                if "weight" in name:
                    nn.init.orthogonal_(param)
                elif "bias" in name:
                    nn.init.constant_(param, 0.0)
            self.v_head = _ortho_init(nn.Linear(hidden, 1), gain=1.0)
        else:
            c_hid = twin_critic_hidden if arm == "b0_twin" else hidden
            self.critic_hidden = c_hid
            c_in = obs_dim + 1 if self.is_mode_oracle else obs_dim
            self.critic_trunk = nn.Sequential(
                _ortho_init(nn.Linear(c_in, c_hid)),
                nn.Tanh(),
                _ortho_init(nn.Linear(c_hid, c_hid)),
                nn.Tanh(),
            )
            if self.is_oracle_mh:
                self.v_heads = _ortho_init(nn.Linear(c_hid, num_pinned_levels), gain=1.0)
                with torch.no_grad():
                    self.v_heads.weight.copy_(self.v_heads.weight[0:1].expand_as(self.v_heads.weight))
                    self.v_heads.bias.zero_()
            elif self.is_mode_oracle:
                # 2-head (easy/hard) + 1-bit mode input -> strongest possible 1-bit binary mode oracle!
                self.v_heads = _ortho_init(nn.Linear(c_hid, 2), gain=1.0)
                with torch.no_grad():
                    self.v_heads.weight.copy_(self.v_heads.weight[0:1].expand_as(self.v_heads.weight))
                    self.v_heads.bias.zero_()
            else:
                self.v_head = _ortho_init(nn.Linear(c_hid, 1), gain=1.0)

            if self.is_crosscrit or self.is_scalar_offset or self.is_affine_offset:
                a_feat_dim = act_dim if self.include_sib_action else 0
                x_dim = c_hid + a_feat_dim + 3
                self.pooler = SiblingTransitionPooler(
                    in_dim=x_dim,
                    hidden_dim=pool_hidden,
                    latent_dim=latent_dim,
                    kappa=kappa,
                )
                self.delta_b = nn.Parameter(torch.zeros(latent_dim, dtype=torch.float32))
                if self.is_affine_offset:
                    self.delta_a = nn.Parameter(torch.zeros(latent_dim, dtype=torch.float32))
                if self.is_crosscrit:
                    self.delta_W = nn.Parameter(torch.zeros(c_hid, latent_dim, dtype=torch.float32))

    def critic_param_count(self) -> int:
        actor_ids = {id(p) for p in self.actor_net.parameters()} | {id(p) for p in self.actor_head.parameters()}
        if not self.discrete:
            actor_ids.add(id(self.log_std))
        return sum(p.numel() for p in self.parameters() if id(p) not in actor_ids)

    def actor_param_count(self) -> int:
        cnt = sum(p.numel() for p in self.actor_net.parameters()) + sum(p.numel() for p in self.actor_head.parameters())
        if not self.discrete:
            cnt += self.log_std.numel()
        return cnt

    def _dist(self, obs: torch.Tensor):
        h_a = self.actor_net(obs)
        out = self.actor_head(h_a)
        if self.discrete:
            return torch.distributions.Categorical(logits=out)
        std = self.log_std.exp().expand_as(out)
        return torch.distributions.Normal(out, std)

    @torch.no_grad()
    def act_only(self, obs: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        dist = self._dist(obs)
        if deterministic:
            act = dist.probs.argmax(dim=-1) if self.discrete else dist.mean
        else:
            act = dist.sample()
        logp = dist.log_prob(act) if self.discrete else dist.log_prob(act).sum(dim=-1)
        return act, logp

    def evaluate_actor(self, obs: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dist = self._dist(obs)
        if self.discrete:
            logp = dist.log_prob(actions.long())
            ent = dist.entropy()
        else:
            logp = dist.log_prob(actions).sum(dim=-1)
            ent = dist.entropy().sum(dim=-1)
        return logp, ent

    def critic_features(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic_trunk(obs)

    def value_shared(self, h: torch.Tensor) -> torch.Tensor:
        return self.v_head(h).squeeze(-1)

    def value_conditioned(self, h: torch.Tensor, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute (V_cond, V_bar) for CrossCrit, Veto-1b Scalar, or Veto-1b+ AffineOffset."""
        v_bar = self.v_head(h).squeeze(-1)
        bias_shift = torch.matmul(u, self.delta_b)
        if self.is_crosscrit:
            bilinear = (torch.matmul(h, self.delta_W) * u).sum(dim=-1)
            v_cond = v_bar + bilinear + bias_shift
        elif self.is_affine_offset:
            # 6-line Veto-1b+ LOO-AffineOffset (sequential-MDP analogue of POISE + PopArt)
            scale_shift = torch.tanh(torch.matmul(u, self.delta_a))
            v_cond = (1.0 + scale_shift) * v_bar + bias_shift
        else:
            v_cond = v_bar + bias_shift
        return v_cond, v_bar

    def value_mode_oracle(self, obs: torch.Tensor, mode_bit: torch.Tensor) -> torch.Tensor:
        """1-bit Mode-Oracle[easy/hard]: critic sees is_hardcore bit & selects head 0 or 1."""
        x = torch.cat([obs, mode_bit.to(torch.float32).unsqueeze(-1)], dim=-1)
        h = self.critic_trunk(x)
        all_v = self.v_heads(h)
        return all_v.gather(-1, mode_bit.long().unsqueeze(-1)).squeeze(-1)

    def value_oracle_mh(self, obs: torch.Tensor, level_ids: torch.Tensor) -> torch.Tensor:
        h = self.critic_trunk(obs)
        all_v = self.v_heads(h)
        return all_v.gather(-1, level_ids.long().unsqueeze(-1)).squeeze(-1)

    def value_gru_sequence(
        self,
        obs_seq: torch.Tensor,
        prev_act_seq: torch.Tensor,
        prev_rew_seq: torch.Tensor,
        reset_mask_seq: torch.Tensor,
        h0: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        T, B, _ = obs_seq.shape
        x = torch.cat([obs_seq, prev_act_seq, prev_rew_seq], dim=-1)
        emb = self.gru_in(x)
        # Fast exact chunked cuDNN GRU: split ONLY at timesteps where at least one env resets!
        has_reset = (reset_mask_seq < 0.5).any(dim=1)
        reset_ts = torch.nonzero(has_reset, as_tuple=False).squeeze(-1).tolist()
        h = h0
        outs = []
        cursor = 0
        for rt in reset_ts:
            if rt > cursor:
                out_c, h = self.gru(emb[cursor:rt], h)
                outs.append(out_c)
            h = h * reset_mask_seq[rt].view(1, B, 1)
            cursor = rt
        if cursor < T:
            out_c, h = self.gru(emb[cursor:T], h)
            outs.append(out_c)
        h_seq = torch.cat(outs, dim=0)
        vals = self.v_head(h_seq).squeeze(-1)
        return vals, h


def compute_gae_np_or_torch(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_value: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    T, N = rewards.shape
    adv = torch.zeros((T, N), dtype=torch.float32, device=rewards.device)
    gae = torch.zeros((N,), dtype=torch.float32, device=rewards.device)
    for t in reversed(range(T)):
        next_nonterminal = 1.0 - dones[t]
        next_v = next_value if t == T - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_v * next_nonterminal - values[t]
        gae = delta + gamma * gae_lambda * next_nonterminal * gae
        adv[t] = gae
    returns = adv + values
    return adv, returns
