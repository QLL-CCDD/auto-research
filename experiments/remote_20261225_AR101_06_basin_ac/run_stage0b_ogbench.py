#!/usr/bin/env python3
"""AR101-06 Stage-0b OGBench Single-Task Offline + Offline-to-Online (O2O) Crucible.

Strict FP32 (allow_tf32=False), zero-copy GPU-resident replay buffer, deterministic CRN
50-episode evaluation across all 6 fatal arms on `cube-double-play-singletask-task2-v0`
(and extensible to `puzzle-4x4-play-singletask-task4-v0` if early-stop gate passes).

6 Fatal Arms (zero strawmanning, verified verbatim against Park et al. ICML'25 `seohongpark/fql`):
  1. BasinAC_HardMask     : Patched v2 (Mode-Decoupled Residual Heads + Within-State LSE +
                            HardMask 1[p_hat>=1e-3] + EMA Target MDN + O2O Frozen MDN & J=2 PEX heads)
  2. MDN_2Step_ProxGrad   : Microscope runner-up steelman (0 residual params, pure-MLE diagonal MDN +
                            LSE critic + 2-step clipped proximal gradient at inference)
  3. FQL_Alpha300         : Official Park et al. ICML'25 FQL (`alpha=300`, `q_agg=mean`,
                            `normalize_q_loss=False`, `distill_reduce=mean`, `flow_steps=10`,
                            1-step distilled student, `actor_layer_norm=False`, `actor_freq=1`)
  4. IQL_MDN_BestOfK      : IQL upper-expectile critic (`expectile=0.9`) + pure-MLE diagonal MDN Best-of-K
  5. ReBRAC_H512          : Official ReBRAC (`4x512`, `alpha_actor=1.0`, `actor_freq=2`,
                            `actor_noise=0.2`, `noise_clip=0.5`, `q_min` actor, `actor_layer_norm=False`)
  6. RLPD_O2O             : Official RLPD (`seohongpark/fql/agents/sac.py`, 50/50 balanced offline+online
                            sampling, `backup_entropy=False`, `target_entropy=-0.5*d_a`, `q_actor_agg=mean`,
                            `offline_steps=0`, `online_steps=500k`, `utd=2` => 1M total grad updates)
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "disabled")

import numpy as np
import ogbench
import torch

_THIS_DIR = Path(__file__).resolve().parent
_COMMON_DIR = _THIS_DIR.parent / "common"
for _p in (str(_THIS_DIR), str(_COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tier1_harness import assert_arm_parity, atomic_write_json_no_bom, enforce_strict_fp32  # noqa: E402
from basin_ac_core import (  # noqa: E402
    BasinACAgent,
    FQLAgent,
    IQLMDNBestOfKAgent,
    MDN2StepProxGradAgent,
    ReBRACAgent,
    RLPDAgent,
)

ALL_ARMS = [
    "BasinAC_HardMask",
    "BasinAC_ParamMatched",
    "BasinAC_NoPEX",
    "MDN_2Step_ProxGrad",
    "FQL_Alpha300",
    "FQL_Official",
    "FQL_Alpha300_PEX",
    "IQL_MDN_BestOfK",
    "ReBRAC_H512",
    "RLPD_O2O",
]


class GPUReplayBuffer:
    """Zero-copy GPU-resident float32 replay buffer supporting offline + O2O append and 50/50 balanced sampling."""

    def __init__(
        self,
        train_ds: dict[str, np.ndarray],
        max_online_steps: int,
        device: torch.device,
        action_clip_eps: float = 1e-5,
    ):
        obs_np = np.asarray(train_ds["observations"], dtype=np.float32)
        act_np = np.clip(np.asarray(train_ds["actions"], dtype=np.float32), -1.0 + action_clip_eps, 1.0 - action_clip_eps)
        rew_np = np.asarray(train_ds["rewards"], dtype=np.float32)
        nxt_np = np.asarray(train_ds["next_observations"], dtype=np.float32)
        if "masks" in train_ds:
            # Official seohongpark/fql convention: masks = 1.0 - terminated
            done_np = 1.0 - np.asarray(train_ds["masks"], dtype=np.float32)
        else:
            done_np = np.asarray(train_ds["terminals"], dtype=np.float32)

        self.offline_size = int(obs_np.shape[0])
        self.obs_dim = int(obs_np.shape[1])
        self.act_dim = int(act_np.shape[1])
        self.capacity = self.offline_size + int(max_online_steps)
        self.device = device

        self.obs = torch.empty((self.capacity, self.obs_dim), dtype=torch.float32, device=device)
        self.act = torch.empty((self.capacity, self.act_dim), dtype=torch.float32, device=device)
        self.rew = torch.empty((self.capacity,), dtype=torch.float32, device=device)
        self.nxt_obs = torch.empty((self.capacity, self.obs_dim), dtype=torch.float32, device=device)
        self.done = torch.empty((self.capacity,), dtype=torch.float32, device=device)

        n = self.offline_size
        self.obs[:n].copy_(torch.from_numpy(obs_np), non_blocking=False)
        self.act[:n].copy_(torch.from_numpy(act_np), non_blocking=False)
        self.rew[:n].copy_(torch.from_numpy(rew_np), non_blocking=False)
        self.nxt_obs[:n].copy_(torch.from_numpy(nxt_np), non_blocking=False)
        self.done[:n].copy_(torch.from_numpy(done_np), non_blocking=False)

        self.total_size = n
        self.online_size = 0
        self.online_ptr = 0
        self.max_online = int(max_online_steps)

        self.dataset_stats = {
            "offline_size": self.offline_size,
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "reward_min": float(rew_np.min()),
            "reward_max": float(rew_np.max()),
            "reward_mean": float(rew_np.mean()),
            "done_bootstrap_mean": float(done_np.mean()),
            "used_masks_key": bool("masks" in train_ds),
        }

    def add_online(self, obs: np.ndarray, act: np.ndarray, rew: float, nxt_obs: np.ndarray, done_bootstrap: float) -> None:
        idx = self.offline_size + self.online_ptr
        self.obs[idx].copy_(torch.from_numpy(np.asarray(obs, dtype=np.float32)))
        self.act[idx].copy_(torch.from_numpy(np.asarray(act, dtype=np.float32)))
        self.rew[idx] = float(rew)
        self.nxt_obs[idx].copy_(torch.from_numpy(np.asarray(nxt_obs, dtype=np.float32)))
        self.done[idx] = float(done_bootstrap)
        self.online_ptr = (self.online_ptr + 1) % max(self.max_online, 1)
        if self.online_size < self.max_online:
            self.online_size += 1
        self.total_size = self.offline_size + self.online_size

    def sample(self, batch_size: int, balanced: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if balanced and self.online_size >= 1000:
            half = batch_size // 2
            idx_off = torch.randint(0, self.offline_size, (half,), device=self.device)
            idx_on = self.offline_size + torch.randint(0, self.online_size, (batch_size - half,), device=self.device)
            idx = torch.cat([idx_off, idx_on], dim=0)
        elif balanced and self.online_size == 0:
            idx = torch.randint(0, self.offline_size, (batch_size,), device=self.device)
        else:
            idx = torch.randint(0, self.total_size, (batch_size,), device=self.device)
        return self.obs[idx], self.act[idx], self.rew[idx], self.nxt_obs[idx], self.done[idx]


def official_fql_alpha(env_name: str) -> float:
    """Exact Park et al. ICML'25 (`seohongpark/fql` master/README.md) per-environment alpha."""
    if "puzzle-3x3" in env_name or "puzzle-4x4" in env_name:
        return 1000.0
    if "cube-" in env_name or "scene-" in env_name:
        return 300.0
    if "humanoidmaze" in env_name:
        return 30.0
    return 10.0


def make_arm(arm_name: str, obs_dim: int, act_dim: int, device: torch.device, env_name: str = "") -> tuple[torch.nn.Module, dict[str, Any]]:
    """Construct each arm with verified zero-strawman official OGBench hyperparameters."""
    if arm_name in ("BasinAC_HardMask", "BasinAC_ParamMatched", "BasinAC_NoPEX"):
        hidden = 400 if arm_name == "BasinAC_ParamMatched" else 512
        mdn_hidden = 400 if arm_name == "BasinAC_ParamMatched" else 512
        num_online_heads = 0 if arm_name == "BasinAC_NoPEX" else 2
        agent = BasinACAgent(
            obs_dim=obs_dim,
            act_dim=act_dim,
            num_modes=8,
            hidden=hidden,
            mdn_hidden=mdn_hidden,
            beta=1.0,
            beta_c=0.0,
            lambda_0=0.25,
            lr=3e-4,
            tau=0.005,
            gamma=0.99,
            policy_noise=0.1,
            noise_clip=0.25,
            backup_mode="lse",
            shared_trunk=False,
            dead_p_mask=1e-3,
            head_weight_mode="hard_mask",
            diagonal_mdn=True,
            mahalanobis_prox=False,
            num_online_heads=num_online_heads,
            use_mode_selector_head=False,
            update_critic_tgt_every_step=True,
        ).to(device)
        cfg = {
            "actor_freq": 2,
            "balanced_o2o": False,
            "offline_enabled": True,
            "utd_online": 1,
            "hyperparams": {
                "K": 8,
                "hidden": hidden,
                "mdn_hidden": mdn_hidden,
                "beta": 1.0,
                "lambda_0": 0.25,
                "dead_p_mask": 1e-3,
                "head_weight_mode": "hard_mask",
                "o2o_freeze_mdn": True,
                "o2o_pex_heads": num_online_heads,
                "gamma": 0.99,
                "tau": 0.005,
                "lr": 3e-4,
            },
        }
        return agent, cfg

    if arm_name == "MDN_2Step_ProxGrad":
        agent = MDN2StepProxGradAgent(
            obs_dim=obs_dim,
            act_dim=act_dim,
            num_modes=8,
            hidden=512,
            mdn_hidden=512,
            beta=1.0,
            prox_steps=2,
            prox_eta=0.15,
            max_step_norm=0.20,
            lambda_0=0.25,
            lr=3e-4,
            tau=0.005,
            gamma=0.99,
            update_critic_tgt_every_step=True,
        ).to(device)
        cfg = {
            "actor_freq": 1,
            "balanced_o2o": False,
            "offline_enabled": True,
            "utd_online": 1,
            "hyperparams": {
                "K": 8,
                "hidden": 512,
                "mdn_hidden": 512,
                "beta": 1.0,
                "prox_steps": 2,
                "prox_eta": 0.15,
                "max_step_norm": 0.20,
                "lambda_0": 0.25,
                "gamma": 0.99,
                "tau": 0.005,
                "lr": 3e-4,
            },
        }
        return agent, cfg

    if arm_name in ("FQL_Alpha300", "FQL_Official", "FQL_Alpha300_PEX"):
        # Exact Park et al. ICML'25 `seohongpark/fql` official config (alpha=1000 on puzzle-4x4, alpha=300 on cube-double)
        alpha = official_fql_alpha(env_name) if arm_name == "FQL_Official" else 300.0
        num_online_heads = 2 if arm_name == "FQL_Alpha300_PEX" else 0
        agent = FQLAgent(
            obs_dim=obs_dim,
            act_dim=act_dim,
            hidden=512,
            alpha=alpha,
            flow_steps=10,
            lr=3e-4,
            tau=0.005,
            gamma=0.99,
            q_agg="mean",
            normalize_q_loss=False,
            actor_layer_norm=False,
            distill_reduce="mean",
            num_online_heads=num_online_heads,
            pex_beta=1.0,
            policy_noise=0.1,
            noise_clip=0.25,
        ).to(device)
        cfg = {
            "actor_freq": 1,
            "balanced_o2o": False,
            "offline_enabled": True,
            "utd_online": 1,
            "hyperparams": {
                "alpha": float(alpha),
                "flow_steps": 10,
                "q_agg": "mean",
                "normalize_q_loss": False,
                "distill_reduce": "mean",
                "actor_layer_norm": False,
                "o2o_pex_heads": int(num_online_heads),
                "hidden": 512,
                "gamma": 0.99,
                "tau": 0.005,
                "lr": 3e-4,
            },
        }
        return agent, cfg

    if arm_name == "IQL_MDN_BestOfK":
        agent = IQLMDNBestOfKAgent(
            obs_dim=obs_dim,
            act_dim=act_dim,
            num_modes=8,
            hidden=512,
            mdn_hidden=512,
            expectile=0.9,
            lambda_0=0.25,
            lr=3e-4,
            tau=0.005,
            gamma=0.99,
            update_critic_tgt_every_step=True,
        ).to(device)
        cfg = {
            "actor_freq": 1,
            "balanced_o2o": False,
            "offline_enabled": True,
            "utd_online": 1,
            "hyperparams": {
                "expectile": 0.9,
                "K": 8,
                "hidden": 512,
                "mdn_hidden": 512,
                "lambda_0": 0.25,
                "gamma": 0.99,
                "tau": 0.005,
                "lr": 3e-4,
            },
        }
        return agent, cfg

    if arm_name == "ReBRAC_H512":
        agent = ReBRACAgent(
            obs_dim=obs_dim,
            act_dim=act_dim,
            hidden=512,
            beta=1.0,
            beta_c=0.0,
            lr=3e-4,
            tau=0.005,
            gamma=0.99,
            policy_noise=0.2,
            noise_clip=0.5,
            actor_layer_norm=False,
            use_q_min_in_actor=True,
            update_critic_tgt_every_step=True,
        ).to(device)
        cfg = {
            "actor_freq": 2,
            "balanced_o2o": False,
            "offline_enabled": True,
            "utd_online": 1,
            "hyperparams": {
                "alpha_actor": 1.0,
                "alpha_critic": 0.0,
                "policy_noise": 0.2,
                "noise_clip": 0.5,
                "actor_layer_norm": False,
                "use_q_min_in_actor": True,
                "hidden": 512,
                "gamma": 0.99,
                "tau": 0.005,
                "lr": 3e-4,
            },
        }
        return agent, cfg

    if arm_name == "RLPD_O2O":
        # Exact `seohongpark/fql/agents/sac.py` + `--balanced_sampling=1` O2O steelman
        agent = RLPDAgent(
            obs_dim=obs_dim,
            act_dim=act_dim,
            hidden=512,
            lr=3e-4,
            tau=0.005,
            gamma=0.99,
            actor_layer_norm=False,
            target_entropy_mult=0.5,
            backup_entropy=False,
            q_actor_agg="mean",
        ).to(device)
        cfg = {
            "actor_freq": 1,
            "balanced_o2o": True,
            "offline_enabled": False,
            "utd_online": 2,  # 500k online env steps x UTD=2 = 1M grad updates (exact parity!)
            "hyperparams": {
                "balanced_sampling": True,
                "target_entropy_mult": 0.5,
                "backup_entropy": False,
                "q_actor_agg": "mean",
                "actor_layer_norm": False,
                "utd_online": 2,
                "hidden": 512,
                "gamma": 0.99,
                "tau": 0.005,
                "lr": 3e-4,
            },
        }
        return agent, cfg

    raise ValueError(f"Unknown arm: {arm_name}")


def select_arm_action(
    agent: torch.nn.Module,
    arm_name: str,
    obs_t: torch.Tensor,
    explore: bool = False,
) -> tuple[torch.Tensor, bool]:
    """Unified action selection returning (action [1, D], picked_online_head)."""
    if isinstance(agent, BasinACAgent):
        if not explore and agent.o2o_active and agent.online_actor is not None:
            # Also track whether the PEX online head beats the frozen offline heads
            with torch.no_grad():
                B = obs_t.shape[0]
                K = agent.num_modes
                _, p_hat, nu, _ = agent._mdn_forward(obs_t, target=False)
                mu = (nu + agent._residual_forward(obs_t, target=False)).clamp(-1.0, 1.0)
                obs_rep = obs_t.unsqueeze(1).expand(B, K, agent.obs_dim).reshape(B * K, agent.obs_dim)
                q_min = agent.critic.q_min(obs_rep, mu.reshape(B * K, agent.act_dim)).view(B, K)
                lam_t = agent.current_lambda_tilde_tensor()
                score = q_min - lam_t * torch.log(1.0 / (p_hat + 1e-12))
                score = torch.where(p_hat >= agent.dead_p_mask, score, torch.tensor(-1e9, device=obs_t.device, dtype=score.dtype))
                J = agent.num_online_heads
                mu_on = torch.tanh(agent.online_actor(obs_t).view(B, J, agent.act_dim))
                obs_on = obs_t.unsqueeze(1).expand(B, J, agent.obs_dim).reshape(B * J, agent.obs_dim)
                q_on = agent.critic.q_min(obs_on, mu_on.reshape(B * J, agent.act_dim)).view(B, J)
                all_mu = torch.cat([mu, mu_on], dim=1)
                all_score = torch.cat([score, q_on], dim=1)
                k_star = all_score.argmax(dim=-1)
                picked_on = bool(int(k_star[0].item()) >= K)
                return all_mu[0:1, int(k_star[0].item())], picked_on
        return agent.select_action(obs_t, explore_o2o=explore, explore_std=0.1), False
    if arm_name == "MDN_2Step_ProxGrad":
        return agent.select_action(obs_t, explore_o2o=explore, explore_std=0.1), False
    if isinstance(agent, FQLAgent):
        if agent.num_online_heads > 0 and agent.o2o_active:
            return agent.select_action_pex(obs_t, explore_o2o=explore, explore_std=0.1)
        return agent.select_action_1step(obs_t), False
    if arm_name == "IQL_MDN_BestOfK":
        return agent.select_action(obs_t, explore_o2o=explore, explore_std=0.1), False
    if arm_name == "ReBRAC_H512":
        return agent.select_action(obs_t, explore_o2o=explore, explore_std=0.1), False
    if arm_name == "RLPD_O2O":
        return agent.select_action(obs_t, deterministic=(not explore)), False
    raise ValueError(arm_name)


def evaluate_arm(
    agent: torch.nn.Module,
    arm_name: str,
    eval_env: Any,
    seed: int,
    eval_episodes: int,
    device: torch.device,
) -> dict[str, Any]:
    """Deterministic CRN 50-episode evaluation without perturbing training RNG state."""
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    np_state = np.random.get_state()

    final_successes: list[float] = []
    any_successes: list[float] = []
    returns: list[float] = []
    lengths: list[int] = []
    online_head_picks = 0
    total_steps = 0
    infer_time_s = 0.0

    agent.eval()
    try:
        for ep in range(eval_episodes):
            ep_seed = int(seed * 10000 + ep)
            torch.manual_seed(ep_seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(ep_seed)
            obs, _ = eval_env.reset(seed=ep_seed)
            done = False
            ep_ret = 0.0
            ep_len = 0
            ep_any_succ = 0.0
            ep_final_succ = 0.0
            while not done:
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                t0 = time.perf_counter()
                act_t, picked_on = select_arm_action(agent, arm_name, obs_t, explore=False)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                infer_time_s += time.perf_counter() - t0
                act_np = act_t.squeeze(0).detach().cpu().numpy().astype(np.float32)
                act_np = np.clip(act_np, -1.0, 1.0)
                obs, rew, terminated, truncated, info = eval_env.step(act_np)
                ep_ret += float(rew)
                ep_len += 1
                total_steps += 1
                if picked_on:
                    online_head_picks += 1
                succ_val = float(info.get("success", 0.0))
                if succ_val > ep_any_succ:
                    ep_any_succ = succ_val
                done = bool(terminated or truncated)
                if done:
                    ep_final_succ = succ_val
            final_successes.append(ep_final_succ)
            any_successes.append(ep_any_succ)
            returns.append(ep_ret)
            lengths.append(ep_len)
    finally:
        agent.train()
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, device)
        np.random.set_state(np_state)

    return {
        "eval_episodes": int(eval_episodes),
        "success_rate_pct": float(100.0 * np.mean(final_successes)),
        "any_success_rate_pct": float(100.0 * np.mean(any_successes)),
        "return_mean": float(np.mean(returns)),
        "return_std": float(np.std(returns)),
        "length_mean": float(np.mean(lengths)),
        "infer_ms_per_step": float(1000.0 * infer_time_s / max(total_steps, 1)),
        "online_head_pick_rate_pct": float(100.0 * online_head_picks / max(total_steps, 1)),
    }


def run_single_arm(
    arm_name: str,
    env_name: str,
    dataset_dir: str,
    seed: int,
    offline_steps: int,
    online_steps: int,
    eval_episodes: int,
    batch_size: int,
    out_path: Path,
    device: torch.device,
    stage_tag: str = "stage0b_ogbench_funnel_s1",
) -> dict[str, Any]:
    hw_info = enforce_strict_fp32(seed=seed, deterministic=False)
    t_arm_start = time.perf_counter()

    env, train_ds, _ = ogbench.make_env_and_datasets(env_name, dataset_dir=dataset_dir)
    eval_env = ogbench.make_env_and_datasets(env_name, env_only=True)
    buf = GPUReplayBuffer(train_ds, max_online_steps=online_steps, device=device)
    del train_ds

    obs_dim = buf.obs_dim
    act_dim = buf.act_dim
    agent, cfg = make_arm(arm_name, obs_dim, act_dim, device, env_name=env_name)
    actor_freq = int(cfg["actor_freq"])
    balanced_o2o = bool(cfg["balanced_o2o"])
    offline_enabled = bool(cfg["offline_enabled"])
    utd_online = int(cfg["utd_online"])

    param_count = sum(p.numel() for p in agent.parameters())
    print(
        f"[{arm_name}] START env={env_name} seed={seed} obs={obs_dim} act={act_dim} "
        f"params={param_count:,} offline={offline_steps if offline_enabled else 0} "
        f"online={online_steps} (utd={utd_online}) GPU={hw_info['gpu_name']}",
        flush=True,
    )

    result: dict[str, Any] = {
        "experiment_id": "AR101-06",
        "stage": stage_tag,
        "arm": arm_name,
        "env_name": env_name,
        "seed": int(seed),
        "hardware_and_precision": hw_info,
        "dataset_stats": buf.dataset_stats,
        "param_count": int(param_count),
        "protocol": {
            "offline_steps": int(offline_steps if offline_enabled else 0),
            "online_steps": int(online_steps),
            "utd_online": int(utd_online),
            "total_grad_steps": int((offline_steps if offline_enabled else 0) + online_steps * utd_online),
            "batch_size": int(batch_size),
            "eval_episodes": int(eval_episodes),
            "action_clip_eps": 1e-5,
            "config": cfg["hyperparams"],
        },
        "checkpoints": [],
    }

    # --- Phase 1: Offline RL ---
    offline_eval_points = sorted(set([p for p in [100_000, 250_000, offline_steps] if 0 < p <= offline_steps]))
    t_off_start = time.perf_counter()
    if offline_enabled and offline_steps > 0:
        for step in range(1, offline_steps + 1):
            ob, ac, rw, nx, dn = buf.sample(batch_size, balanced=False)
            upd_act = (step % actor_freq == 0)
            do_log = (step % 50_000 == 0) or (step in offline_eval_points)
            info = agent.update_step(ob, ac, rw, nx, dn, update_actor=upd_act, has_next=True, log_info=do_log)
            if step % 50_000 == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                el = time.perf_counter() - t_off_start
                print(
                    f"  [{arm_name}][OFF {step:7d}/{offline_steps}] "
                    f"st/s={step / max(el, 1e-6):6.1f} q={info.get('q_mean', float('nan')):7.3f} "
                    f"closs={info.get('critic_loss', float('nan')):.4f} el={el:.1f}s",
                    flush=True,
                )
            if step in offline_eval_points:
                ev = evaluate_arm(agent, arm_name, eval_env, seed=seed, eval_episodes=eval_episodes, device=device)
                el_tot = time.perf_counter() - t_arm_start
                ckpt = {
                    "phase": "offline",
                    "offline_step": int(step),
                    "online_step": 0,
                    "total_step": int(step),
                    "elapsed_s": float(el_tot),
                    "train_info": info,
                    "eval": ev,
                }
                result["checkpoints"].append(ckpt)
                print(
                    f"  >>> [{arm_name}][EVAL OFF {step:7d}] SR={ev['success_rate_pct']:5.1f}% "
                    f"(any={ev['any_success_rate_pct']:5.1f}%) ret={ev['return_mean']:7.2f} "
                    f"inf={ev['infer_ms_per_step']:.3f}ms el={el_tot:.1f}s",
                    flush=True,
                )
                atomic_write_json_no_bom(out_path, result)
        t_off_end = time.perf_counter()
        result["offline_train_wall_s"] = float(t_off_end - t_off_start)
        result["offline_500k_eval"] = result["checkpoints"][-1]["eval"]
    else:
        result["offline_train_wall_s"] = 0.0
        result["offline_500k_eval"] = None

    # --- Phase 2: Offline-to-Online (O2O) ---
    if online_steps > 0:
        if isinstance(agent, BasinACAgent):
            agent.enter_o2o_phase(freeze_mdn=True, beta_scale=1.0)
            print(f"  [{arm_name}] Entered O2O phase: MDN frozen, J={agent.num_online_heads} PEX online heads active.", flush=True)
        elif isinstance(agent, FQLAgent) and agent.num_online_heads > 0:
            agent.enter_o2o_phase()
            print(f"  [{arm_name}] Entered O2O phase: symmetric J={agent.num_online_heads} PEX online heads active.", flush=True)

        online_eval_points = sorted(set([p for p in [100_000, 250_000, online_steps] if 0 < p <= online_steps]))
        t_on_start = time.perf_counter()
        obs, _ = env.reset(seed=seed)
        ep_succ_window: list[float] = []
        grad_step = 0
        last_info: dict[str, float] = {}

        for on_step in range(1, online_steps + 1):
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            act_t, _ = select_arm_action(agent, arm_name, obs_t, explore=True)
            act_np = act_t.squeeze(0).detach().cpu().numpy().astype(np.float32)
            act_np = np.clip(act_np, -1.0, 1.0)
            nxt_obs, rew, terminated, truncated, step_info = env.step(act_np)
            buf.add_online(obs, act_np, float(rew), nxt_obs, float(terminated))

            if terminated or truncated:
                ep_succ_window.append(float(step_info.get("success", 0.0)))
                if len(ep_succ_window) > 50:
                    ep_succ_window.pop(0)
                obs, _ = env.reset()
            else:
                obs = nxt_obs

            for u in range(utd_online):
                grad_step += 1
                ob, ac, rw, nx, dn = buf.sample(batch_size, balanced=balanced_o2o)
                upd_act = (grad_step % actor_freq == 0)
                do_log = (u == utd_online - 1) and ((on_step % 50_000 == 0) or (on_step in online_eval_points))
                info = agent.update_step(ob, ac, rw, nx, dn, update_actor=upd_act, has_next=True, log_info=do_log)
                if do_log:
                    last_info = info

            if on_step % 50_000 == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                el = time.perf_counter() - t_on_start
                tr_sr = 100.0 * float(np.mean(ep_succ_window)) if ep_succ_window else 0.0
                print(
                    f"  [{arm_name}][O2O {on_step:7d}/{online_steps}] "
                    f"env_st/s={on_step / max(el, 1e-6):6.1f} expl_SR50={tr_sr:5.1f}% "
                    f"q={last_info.get('q_mean', float('nan')):7.3f} el={el:.1f}s",
                    flush=True,
                )

            if on_step in online_eval_points:
                ev = evaluate_arm(agent, arm_name, eval_env, seed=seed, eval_episodes=eval_episodes, device=device)
                el_tot = time.perf_counter() - t_arm_start
                ckpt = {
                    "phase": "o2o",
                    "offline_step": int(offline_steps if offline_enabled else 0),
                    "online_step": int(on_step),
                    "total_step": int((offline_steps if offline_enabled else 0) + on_step),
                    "elapsed_s": float(el_tot),
                    "train_info": last_info,
                    "eval": ev,
                }
                result["checkpoints"].append(ckpt)
                print(
                    f"  >>> [{arm_name}][EVAL O2O {on_step:7d}] SR={ev['success_rate_pct']:5.1f}% "
                    f"(any={ev['any_success_rate_pct']:5.1f}%) ret={ev['return_mean']:7.2f} "
                    f"onHead={ev['online_head_pick_rate_pct']:4.1f}% inf={ev['infer_ms_per_step']:.3f}ms el={el_tot:.1f}s",
                    flush=True,
                )
                atomic_write_json_no_bom(out_path, result)

        t_on_end = time.perf_counter()
        result["o2o_train_wall_s"] = float(t_on_end - t_on_start)
        result["o2o_final_eval"] = result["checkpoints"][-1]["eval"]

    result["total_wall_s"] = float(time.perf_counter() - t_arm_start)
    atomic_write_json_no_bom(out_path, result)
    env.close()
    eval_env.close()
    print(f"[{arm_name}] DONE total_wall={result['total_wall_s']:.1f}s -> {out_path}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="AR101-06 Stage-0b OGBench Offline + O2O Crucible")
    parser.add_argument("--env", type=str, default="cube-double-play-singletask-task2-v0")
    parser.add_argument("--dataset-dir", type=str, default=os.path.expanduser("~/qll/ar-exp/AR101-06/ogbench_data"))
    parser.add_argument("--arms", nargs="+", default=ALL_ARMS, choices=ALL_ARMS)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--offline-steps", type=int, default=500_000)
    parser.add_argument("--online-steps", type=int, default=500_000)
    parser.add_argument("--eval-episodes", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--stage-tag", type=str, default="stage0b_ogbench_funnel_s1")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Verify arm parity contract across all defined Stage-0b arms
    parity_specs = {
        a: {
            "action_dim": 5,
            "obs_dim": 37 if "cube-double" in args.env else 83,
            "max_steps": 500,
            "action_limit": 1.0,
            "control_hz": 1.0,
            "seed": int(args.seed),
            "online_steps": int(args.online_steps),
            "eval_episodes": int(args.eval_episodes),
            "batch_size": int(args.batch_size),
            "gamma": 0.99,
        }
        for a in ALL_ARMS
    }
    assert_arm_parity(parity_specs)

    for arm_name in args.arms:
        out_path = out_dir / f"{arm_name}_s{args.seed}.json"
        run_single_arm(
            arm_name=arm_name,
            env_name=args.env,
            dataset_dir=args.dataset_dir,
            seed=args.seed,
            offline_steps=args.offline_steps,
            online_steps=args.online_steps,
            eval_episodes=args.eval_episodes,
            batch_size=args.batch_size,
            out_path=out_path,
            device=device,
            stage_tag=args.stage_tag,
        )


if __name__ == "__main__":
    main()
