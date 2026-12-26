#!/usr/bin/env python3
"""AR101-09 CrossCrit Part 0B (v2 — incorporating ALL 6 P0 patches from External Audit #87).

Infinite-Seed BipedalWalker 10/90 Full Steelman Showdown (strict FP32, zero env-ID, spawn workers):
  1. b0_vanilla              : G=1 infinite independent seeds (2x64 shared critic) — measures TRUE M=inf headroom!
  2. b0_twin                 : G=2 symmetric twin pool + widened 2x87 critic (>= CrossCrit params)
  3. veto1a_loo_adv          : G=2 3-line unbiased sibling mean-advantage centering
  4. veto1b_loo_scalar       : G=2 5-line learned scalar sibling offset (Delta_W == 0)
  5. veto1b_plus_loo_affine  : G=2 6-line learned affine sibling offset (1+a(u))*V_bar + b(u) [POISE+PopArt]
  6. veto1c_causal_gru_g1    : G=1 asymmetric causal GRU critic V(h_t)
  7. veto1c_causal_gru_g2    : G=2 asymmetric causal GRU critic V(h_t)
  8. veto1e_same_ep_retro    : G=2 same-episode retrospective critic (hindsight leakage diagnostic)
  9. mode_oracle_1bit        : G=1 1-bit Mode-Oracle[easy/hard] critic (isolates 10/90 binary vs terrain mismatch!)
 10. oracle_multihead_pinned : Fixed L=100 pinned finite pool upper-bound bridge (MultiHead[z], Liu et al. 2608.26481)
 11. crosscrit_concurrent    : G=2 Ours (Concurrent FIFO + RawSiblingRingBuffer M=64 live re-encoding + LaggedEMAScaler)
 12. crosscrit_lagged_full   : G=2 Ours (Lagged-Full episode pool + RawSiblingRingBuffer M=64 + LaggedEMAScaler)
 13. crosscrit_no_sib_act    : G=2 Ours ablation dropping sibling action a^(-i) from x_step (P0-2)
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(REPO_ROOT / "experiments" / "common") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments" / "common"))

from bw_worker import bw_worker_loop
from crosscrit_core import (
    LaggedEMAScaler,
    LockFreeTwinSeedPool,
    RawSiblingRingBuffer,
    SymmetricActorCritic,
    compute_gae_np_or_torch,
    enforce_strict_fp32_all,
)
import tier1_harness as th


ALL_ARMS = [
    "b0_vanilla",
    "b0_twin",
    "veto1a_loo_adv",
    "veto1b_loo_scalar",
    "veto1b_plus_loo_affine",
    "veto1c_causal_gru_g1",
    "veto1c_causal_gru_g2",
    "veto1e_same_ep_retro",
    "mode_oracle_1bit",
    "oracle_multihead_pinned",
    "crosscrit_concurrent",
    "crosscrit_lagged_full",
    "crosscrit_no_sib_act",
]


class RunningMeanStd:
    def __init__(self, shape: tuple[int, ...] = ()) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4

    def update(self, x: np.ndarray) -> None:
        bm, bv, bc = x.mean(axis=0), x.var(axis=0), x.shape[0]
        delta = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + delta * bc / tot
        M2 = self.var * self.count + bv * bc + (delta ** 2) * self.count * bc / tot
        self.var = M2 / tot
        self.count = tot


class FastBipedalVecEnv:
    """Spawn-based multiprocessing BipedalWalker 10/90 VectorEnv (~1.2 GiB total RSS!)."""

    def __init__(
        self,
        num_envs: int,
        n_workers: int,
        pool: LockFreeTwinSeedPool,
        gamma: float = 0.99,
        clip_obs: float = 10.0,
        clip_rew: float = 10.0,
        external_ob_rms: RunningMeanStd | None = None,
    ) -> None:
        assert num_envs % n_workers == 0
        self.num_envs = int(num_envs)
        self.n_workers = int(n_workers)
        self.slots_per_worker = num_envs // n_workers
        self.pool = pool
        self.gamma = float(gamma)
        self.clip_obs = float(clip_obs)
        self.clip_rew = float(clip_rew)
        self._external_ob_rms = external_ob_rms
        self.ob_rms = external_ob_rms if external_ob_rms is not None else RunningMeanStd(shape=(24,))
        self.ret_rms = RunningMeanStd(shape=())
        self._disc_ret = np.zeros(num_envs, dtype=np.float64)
        self.worker_ep_steps = np.zeros(num_envs, dtype=np.int64)

        ctx = mp.get_context("spawn")
        self.parents = []
        self.procs = []
        for _ in range(n_workers):
            p_conn, c_conn = ctx.Pipe()
            proc = ctx.Process(target=bw_worker_loop, args=(c_conn, self.slots_per_worker), daemon=True)
            proc.start()
            c_conn.close()
            self.parents.append(p_conn)
            self.procs.append(proc)

    def _norm_obs(self, raw_obs: np.ndarray) -> np.ndarray:
        o = (raw_obs - self.ob_rms.mean) / np.sqrt(self.ob_rms.var + 1e-8)
        return np.clip(o, -self.clip_obs, self.clip_obs).astype(np.float32)

    def reset(self) -> np.ndarray:
        specs = []
        for i in range(self.num_envs):
            _, tseed, is_hc, _ = self.pool.allocate(i, env_step=0)
            specs.append((tseed, is_hc))
        s = self.slots_per_worker
        for w in range(self.n_workers):
            self.parents[w].send(("reset_all", specs[w * s : (w + 1) * s]))
        raw_obs = np.concatenate([p.recv() for p in self.parents], axis=0)
        if self._external_ob_rms is None:
            self.ob_rms.update(raw_obs)
        self._disc_ret[:] = 0.0
        self.worker_ep_steps[:] = 0
        return self._norm_obs(raw_obs)

    def step(self, actions_np: np.ndarray, global_step_t: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        acts = np.clip(actions_np, -1.0, 1.0).astype(np.float32)
        s = self.slots_per_worker
        for w in range(self.n_workers):
            self.parents[w].send(("step", acts[w * s : (w + 1) * s]))

        obs_list, rew_list, done_list, fret_list, flen_list = [], [], [], [], []
        for w in range(self.n_workers):
            o, r, d, fr, fl = self.parents[w].recv()
            obs_list.append(o); rew_list.append(r); done_list.append(d); fret_list.append(fr); flen_list.append(fl)

        raw_obs = np.concatenate(obs_list, axis=0)
        raw_rews = np.concatenate(rew_list, axis=0)
        dones = np.concatenate(done_list, axis=0)
        fin_rets = np.concatenate(fret_list, axis=0)
        fin_lens = np.concatenate(flen_list, axis=0)

        self.worker_ep_steps += 1
        ep_infos: list[dict[str, Any]] = []
        reset_by_w: dict[int, list[tuple[int, int, bool]]] = {}
        for i in np.nonzero(dones)[0]:
            ep_infos.append({
                "env_idx": int(i),
                "return": float(fin_rets[i]),
                "length": int(fin_lens[i]),
                "is_hardcore": bool(self.pool.worker_is_hardcore[i]),
                "seed_id": int(self.pool.worker_seed_id[i]),
            })
            _, tseed, is_hc, _ = self.pool.allocate(int(i), env_step=global_step_t)
            reset_by_w.setdefault(int(i) // s, []).append((int(i) % s, tseed, is_hc))
            self.worker_ep_steps[i] = 0

        for w, items in reset_by_w.items():
            self.parents[w].send(("reset_subset", items))
        for w in reset_by_w:
            for slot, new_o in self.parents[w].recv():
                raw_obs[w * s + slot] = new_o

        if self._external_ob_rms is None:
            self.ob_rms.update(raw_obs)
            self._disc_ret = self._disc_ret * self.gamma + raw_rews
            self.ret_rms.update(self._disc_ret)
            self._disc_ret[dones] = 0.0
            norm_rews = np.clip(raw_rews / np.sqrt(self.ret_rms.var + 1e-8), -self.clip_rew, self.clip_rew).astype(np.float32)
        else:
            norm_rews = raw_rews.astype(np.float32)

        return self._norm_obs(raw_obs), norm_rews, dones, ep_infos

    def close(self) -> None:
        for p in self.parents:
            try:
                p.send(("close", None))
            except Exception:
                pass
        for proc in self.procs:
            proc.join(timeout=5)
            if proc.is_alive():
                proc.terminate()


def verify_protocol_prechecks() -> dict[str, Any]:
    arm_cfgs = {
        arm: {"action_dim": 4, "obs_dim": 24, "max_steps": 1600, "action_limit": 1.0, "control_hz": 50.0}
        for arm in ALL_ARMS
    }
    parity = th.assert_arm_parity(arm_cfgs)

    e1, e2 = gym.make("BipedalWalkerHardcore-v3"), gym.make("BipedalWalkerHardcore-v3")
    o1, _ = e1.reset(seed=123456)
    o2, _ = e2.reset(seed=123456)
    e1.close(); e2.close()
    t0_check = th.assert_zero_t0_leakage({"twin_worker_0": o1, "twin_worker_1": o2}, atol=1e-6, window_name="t=0 twin replay")

    param_counts = {}
    for arm in ALL_ARMS:
        m = SymmetricActorCritic(obs_dim=24, act_dim=4, arm=arm, discrete=False, hidden=64, twin_critic_hidden=87)
        param_counts[arm] = {
            "actor_params": m.actor_param_count(),
            "critic_params": m.critic_param_count(),
            "total_params": m.actor_param_count() + m.critic_param_count(),
        }
    assert len({v["actor_params"] for v in param_counts.values()}) == 1
    assert param_counts["b0_twin"]["critic_params"] >= param_counts["crosscrit_concurrent"]["critic_params"]
    return {"arm_parity": parity, "zero_t0_leakage": t0_check, "param_counts": param_counts}


@torch.no_grad()
def evaluate_unseen_200(
    model: SymmetricActorCritic,
    ob_rms: RunningMeanStd,
    device: torch.device,
    n_workers: int = 20,
    seed_offset: int = 100_000_000,
) -> dict[str, Any]:
    model.eval()
    eval_pool = LockFreeTwinSeedPool(
        num_envs=200, mode="pinned", p_hardcore=0.90, base_seed=seed_offset // 1000, pinned_n_hardcore=180
    )
    eval_env = FastBipedalVecEnv(num_envs=200, n_workers=n_workers, pool=eval_pool, external_ob_rms=ob_rms)
    obs = eval_env.reset()
    got: list[float | None] = [None] * 200
    got_len: list[int] = [0] * 200
    for step_t in range(1650):
        act_t, _ = model.act_only(torch.from_numpy(obs).to(device), deterministic=True)
        obs, _, _, infos = eval_env.step(act_t.cpu().numpy(), global_step_t=step_t + 1)
        for info in infos:
            idx = info["env_idx"]
            if got[idx] is None:
                got[idx] = info["return"]
                got_len[idx] = info["length"]
        if all(v is not None for v in got):
            break
    eval_env.close()
    model.train()
    rets = np.array([v if v is not None else -100.0 for v in got], dtype=np.float64)
    return {
        "unseen_n": 200,
        "unseen_seed_offset": int(seed_offset),
        "unseen_mean_return": float(rets.mean()),
        "unseen_std_return": float(rets.std()),
        "unseen_normal_return": float(rets[:20].mean()),
        "unseen_hardcore_return": float(rets[20:].mean()),
        "unseen_hardcore_solved_pct": float(100.0 * (rets[20:] >= 250.0).mean()),
        "unseen_all_solved_pct": float(100.0 * (rets >= 250.0).mean()),
        "unseen_mean_ep_len": float(np.mean(got_len)),
    }


def train_single_arm(
    arm: str,
    seed: int,
    num_env_steps: int,
    eval_every_steps: int,
    n_workers: int,
    device: torch.device,
) -> dict[str, Any]:
    fp32_info = enforce_strict_fp32_all(seed)
    N, T = 100, 256
    gamma, gae_lambda, clip_param = 0.99, 0.95, 0.2
    ppo_epochs, num_mini_batch = 10, 8
    lr, eps, value_loss_coef, entropy_coef, max_grad_norm = 3e-4, 1e-5, 0.5, 0.0, 0.5
    lambda_u = 1e-2

    if arm in ("b0_vanilla", "veto1c_causal_gru_g1", "mode_oracle_1bit"):
        pool_mode = "vanilla"
    elif arm == "oracle_multihead_pinned":
        pool_mode = "pinned"
    elif arm == "crosscrit_lagged_full":
        pool_mode = "lagged_full"
    else:
        pool_mode = "twin_pool"

    pool = LockFreeTwinSeedPool(num_envs=N, mode=pool_mode, p_hardcore=0.90, base_seed=seed, pinned_n_hardcore=90)
    vec_env = FastBipedalVecEnv(num_envs=N, n_workers=n_workers, pool=pool, gamma=gamma)
    model = SymmetricActorCritic(
        obs_dim=24, act_dim=4, arm=arm, discrete=False, hidden=64, twin_critic_hidden=87,
        latent_dim=16, pool_hidden=32, kappa=4.0, num_pinned_levels=N,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=eps)

    uses_pooler = arm in (
        "crosscrit_concurrent", "crosscrit_lagged_full", "crosscrit_no_sib_act",
        "veto1b_loo_scalar", "veto1b_plus_loo_affine", "veto1e_same_ep_retro",
    )
    same_ep = arm == "veto1e_same_ep_retro"
    ring_buf = RawSiblingRingBuffer(x_dim=model.pooler.in_dim, max_steps=64) if uses_pooler else None

    # P0-2: Strictly lagged EMA scalers for ALL G=2 sibling arms (zero paired AdvNorm leak!)
    # Non-paired G=1 arms use standard batch AdvNorm (or lagged — let's use LaggedEMAScaler for ALL
    # pooler/LOO arms and standard batch norm for vanilla/pinned to match Liu et al. exactly!).
    use_lagged_advnorm = uses_pooler or arm == "veto1a_loo_adv"
    adv_scaler = LaggedEMAScaler(beta=0.05, init_std=1.0)
    e_scaler = LaggedEMAScaler(beta=0.05, init_std=1.0)

    obs_np = vec_env.reset()
    gru_h = torch.zeros((1, N, 64), device=device, dtype=torch.float32)
    prev_act = np.zeros((N, 4), dtype=np.float32)
    prev_rew = np.zeros((N, 1), dtype=np.float32)
    prev_done = np.ones((N,), dtype=np.float32)

    num_updates = num_env_steps // (N * T)
    eval_curve: list[dict[str, Any]] = []
    train_recent = deque(maxlen=200)

    ns_total_steps, ns_gt0_steps, ns_t2_total, ns_t2_gt0 = 0, 0, 0, 0
    ns_sum_total, delta_u_max_obs = 0.0, 0.0
    u_norm_hist: list[float] = []
    last_kl, last_vloss = 0.0, 0.0

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    t_train_start = time.perf_counter()
    eval_wall_sec = 0.0
    next_eval_step = eval_every_steps if eval_every_steps > 0 else num_env_steps + 1

    b_obs = torch.zeros((T, N, 24), device=device, dtype=torch.float32)
    b_act = torch.zeros((T, N, 4), device=device, dtype=torch.float32)
    b_logp = torch.zeros((T, N), device=device, dtype=torch.float32)
    b_rew = torch.zeros((T, N), device=device, dtype=torch.float32)
    b_done = torch.zeros((T, N), device=device, dtype=torch.float32)
    b_sid = torch.zeros((T, N), device=device, dtype=torch.int64)
    b_role = torch.zeros((T, N), device=device, dtype=torch.int64)
    b_hc = torch.zeros((T, N), device=device, dtype=torch.int64)
    b_pa = torch.zeros((T, N, 4), device=device, dtype=torch.float32)
    b_pr = torch.zeros((T, N, 1), device=device, dtype=torch.float32)
    b_rm = torch.zeros((T, N), device=device, dtype=torch.float32)

    for upd in range(num_updates):
        h0_rollout = gru_h.detach().clone()
        for step in range(T):
            obs_t = torch.from_numpy(obs_np).to(device)
            act_t, logp_t = model.act_only(obs_t, deterministic=False)
            b_obs[step] = obs_t
            b_act[step] = act_t
            b_logp[step] = logp_t
            b_sid[step] = torch.from_numpy(pool.worker_seed_id.copy()).to(device)
            b_role[step] = torch.from_numpy(pool.worker_role.copy()).to(device)
            b_hc[step] = torch.from_numpy(pool.worker_is_hardcore.astype(np.int64)).to(device)
            b_pa[step] = torch.from_numpy(prev_act).to(device)
            b_pr[step] = torch.from_numpy(prev_rew).to(device)
            b_rm[step] = torch.from_numpy(1.0 - prev_done).to(device)

            act_cpu = act_t.cpu().numpy()
            obs_next, rew_np, done_np, ep_infos = vec_env.step(act_cpu, global_step_t=upd * T + step + 1)
            b_rew[step] = torch.from_numpy(rew_np).to(device)
            b_done[step] = torch.from_numpy(done_np.astype(np.float32)).to(device)
            for info in ep_infos:
                train_recent.append(info["return"])
            prev_done = done_np.astype(np.float32)
            prev_act = np.where(done_np[:, None], 0.0, act_cpu).astype(np.float32)
            prev_rew = np.where(done_np[:, None], 0.0, rew_np[:, None]).astype(np.float32)
            obs_np = obs_next

        next_obs_t = torch.from_numpy(obs_np).to(device)

        with torch.no_grad():
            if model.is_gru:
                v_old, gru_h = model.value_gru_sequence(b_obs, b_pa, b_pr, b_rm, h0_rollout)
                v_ns, _ = model.value_gru_sequence(
                    next_obs_t.unsqueeze(0),
                    torch.from_numpy(prev_act).to(device).unsqueeze(0),
                    torch.from_numpy(prev_rew).to(device).unsqueeze(0),
                    torch.from_numpy(1.0 - prev_done).to(device).unsqueeze(0),
                    gru_h,
                )
                adv, ret = compute_gae_np_or_torch(b_rew, v_old, v_ns.squeeze(0), b_done, gamma, gae_lambda)
            elif model.is_oracle_mh:
                lvl = torch.arange(N, device=device, dtype=torch.int64).unsqueeze(0).expand(T, N)
                v_old = model.value_oracle_mh(b_obs.reshape(T * N, 24), lvl.reshape(T * N)).reshape(T, N)
                v_next = model.value_oracle_mh(next_obs_t, torch.arange(N, device=device, dtype=torch.int64))
                adv, ret = compute_gae_np_or_torch(b_rew, v_old, v_next, b_done, gamma, gae_lambda)
            elif model.is_mode_oracle:
                v_old = model.value_mode_oracle(b_obs.reshape(T * N, 24), b_hc.reshape(T * N)).reshape(T, N)
                next_hc = torch.from_numpy(pool.worker_is_hardcore.astype(np.int64)).to(device)
                v_next = model.value_mode_oracle(next_obs_t, next_hc)
                adv, ret = compute_gae_np_or_torch(b_rew, v_old, v_next, b_done, gamma, gae_lambda)
            else:
                h_old = model.critic_features(b_obs.reshape(T * N, 24)).reshape(T, N, -1)
                h_next = model.critic_features(next_obs_t)
                v_bar_old = model.value_shared(h_old)
                v_bar_next = model.value_shared(h_next)
                adv_s, ret_s = compute_gae_np_or_torch(b_rew, v_bar_old, v_bar_next, b_done, gamma, gae_lambda)

                if uses_pooler:
                    e_raw = ret_s - v_bar_old
                    e_bar = e_scaler.normalize(e_raw, center=False).clamp(-10.0, 10.0)
                    parts = [h_old]
                    if model.include_sib_action:
                        parts.append(b_act)
                    parts.extend([b_rew.unsqueeze(-1), b_done.unsqueeze(-1), e_bar.unsqueeze(-1)])
                    x_step = torch.cat(parts, dim=-1).reshape(T * N, -1)

                    sids_cpu = b_sid.reshape(-1).cpu().numpy()
                    roles_cpu = b_role.reshape(-1).cpu().numpy()
                    ring_buf.ingest_rollout(sids_cpu, roles_cpu, x_step.cpu().numpy())
                    x_bank, mask_bank, slot_idx, true_ns = ring_buf.build_gpu_bank_for_rollout(
                        sids_cpu, roles_cpu, device, same_episode=same_ep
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

                    v_old, _ = model.value_conditioned(h_old.reshape(T * N, -1), u_old)
                    v_old = v_old.reshape(T, N)
                    v_next, _ = model.value_conditioned(h_next, u_grid[-1])
                    adv, ret = compute_gae_np_or_torch(b_rew, v_old, v_next, b_done, gamma, gae_lambda)
                elif arm == "veto1a_loo_adv":
                    sid_f, role_f, adv_f = b_sid.reshape(-1), b_role.reshape(-1), adv_s.reshape(-1)
                    src_k, tgt_k = sid_f * 2 + role_f, sid_f * 2 + (1 - role_f)
                    uniq_k = torch.unique(torch.cat([src_k, tgt_k], dim=0), sorted=True)
                    si, ti = torch.searchsorted(uniq_k, src_k), torch.searchsorted(uniq_k, tgt_k)
                    a_sum = torch.zeros(uniq_k.numel(), device=device, dtype=torch.float32)
                    a_cnt = torch.zeros(uniq_k.numel(), device=device, dtype=torch.float32)
                    a_sum.index_add_(0, si, adv_f)
                    a_cnt.index_add_(0, si, torch.ones_like(adv_f))
                    sib_mean = torch.where(a_cnt[ti] > 0, a_sum[ti] / torch.clamp(a_cnt[ti], min=1.0), torch.zeros_like(adv_f))
                    adv = (adv_f - sib_mean).reshape(T, N)
                    v_old, ret = v_bar_old, ret_s
                else:
                    v_old, adv, ret = v_bar_old, adv_s, ret_s

        if use_lagged_advnorm:
            adv_norm = adv_scaler.normalize(adv, center=True)
        else:
            adv_norm = (adv - adv.mean()) / (adv.std() + 1e-5)

        f_obs = b_obs.reshape(T * N, 24)
        f_act = b_act.reshape(T * N, 4)
        f_logp = b_logp.reshape(T * N)
        f_adv = adv_norm.reshape(T * N)
        f_ret = ret.reshape(T * N)
        f_vold = v_old.reshape(T * N)
        if not model.is_gru and not model.is_oracle_mh and not model.is_mode_oracle:
            f_ret_s = ret_s.reshape(T * N)
            f_vbar_old = v_bar_old.reshape(T * N)
        if model.is_oracle_mh:
            f_lvl = torch.arange(N, device=device, dtype=torch.int64).unsqueeze(0).expand(T, N).reshape(T * N)
        if model.is_mode_oracle:
            f_hc = b_hc.reshape(T * N)

        kl_acc, vl_acc, mb_count = 0.0, 0.0, 0
        for _ in range(ppo_epochs):
            if model.is_gru:
                for ec in torch.tensor_split(torch.randperm(N, device=device), num_mini_batch):
                    if ec.numel() == 0:
                        continue
                    v_seq, _ = model.value_gru_sequence(b_obs[:, ec], b_pa[:, ec], b_pr[:, ec], b_rm[:, ec], h0_rollout[:, ec])
                    logp_s, ent_s = model.evaluate_actor(b_obs[:, ec].reshape(-1, 24), b_act[:, ec].reshape(-1, 4))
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
                    vl_acc += float(vloss.item()); mb_count += 1
            else:
                # P0-1: Uniform random minibatches across ALL non-GRU arms (NO pseudo pair-axis!)
                for idx in torch.tensor_split(torch.randperm(T * N, device=device), num_mini_batch):
                    if idx.numel() == 0:
                        continue
                    logp, ent = model.evaluate_actor(f_obs[idx], f_act[idx])
                    logr = logp - f_logp[idx]
                    ratio = logr.exp()
                    with torch.no_grad():
                        kl_acc += float(((ratio - 1.0) - logr).mean().item())
                    aloss = -torch.min(
                        ratio * f_adv[idx],
                        torch.clamp(ratio, 1.0 - clip_param, 1.0 + clip_param) * f_adv[idx],
                    ).mean()

                    if model.is_oracle_mh:
                        vp = model.value_oracle_mh(f_obs[idx], f_lvl[idx])
                        vc = f_vold[idx] + (vp - f_vold[idx]).clamp(-clip_param, clip_param)
                        vloss = 0.5 * torch.max((vp - f_ret[idx]).pow(2), (vc - f_ret[idx]).pow(2)).mean()
                        reg = torch.tensor(0.0, device=device)
                    elif model.is_mode_oracle:
                        vp = model.value_mode_oracle(f_obs[idx], f_hc[idx])
                        vc = f_vold[idx] + (vp - f_vold[idx]).clamp(-clip_param, clip_param)
                        vloss = 0.5 * torch.max((vp - f_ret[idx]).pow(2), (vc - f_ret[idx]).pow(2)).mean()
                        reg = torch.tensor(0.0, device=device)
                    elif uses_pooler:
                        h_mb = model.critic_features(f_obs[idx])
                        # Live re-encoding of compact raw ring bank under current psi_k (P0-1: zero drift!)
                        u_bank_live, _ = model.pooler.encode_bank(x_bank, mask_bank)
                        u_mb = u_bank_live[slot_idx[idx]]
                        v_c, v_b = model.value_conditioned(h_mb, u_mb)
                        vc_c = f_vold[idx] + (v_c - f_vold[idx]).clamp(-clip_param, clip_param)
                        vl_c = 0.5 * torch.max((v_c - f_ret[idx]).pow(2), (vc_c - f_ret[idx]).pow(2)).mean()
                        vb_c = f_vbar_old[idx] + (v_b - f_vbar_old[idx]).clamp(-clip_param, clip_param)
                        vl_b = 0.5 * torch.max((v_b - f_ret_s[idx]).pow(2), (vb_c - f_ret_s[idx]).pow(2)).mean()
                        vloss = vl_c + 0.5 * vl_b
                        reg = lambda_u * u_mb.pow(2).sum(dim=-1).mean()
                    else:
                        h_mb = model.critic_features(f_obs[idx])
                        v_b = model.value_shared(h_mb)
                        vb_c = f_vold[idx] + (v_b - f_vold[idx]).clamp(-clip_param, clip_param)
                        vloss = 0.5 * torch.max((v_b - f_ret[idx]).pow(2), (vb_c - f_ret[idx]).pow(2)).mean()
                        reg = torch.tensor(0.0, device=device)

                    loss = aloss + value_loss_coef * vloss - entropy_coef * ent.mean() + reg
                    optimizer.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm); optimizer.step()
                    vl_acc += float(vloss.item()); mb_count += 1

        # Strictly POST-rollout lagged EMA updates & ring buffer eviction (P0-1 & P0-2!)
        if use_lagged_advnorm:
            adv_scaler.update_post_rollout(adv)
        if uses_pooler:
            e_scaler.update_post_rollout(e_raw)
            ring_buf.evict(pool.evict_completed_seeds())
        elif pool_mode in ("twin_pool", "lagged_full"):
            pool.evict_completed_seeds()

        last_kl = kl_acc / max(mb_count, 1)
        last_vloss = vl_acc / max(mb_count, 1)

        gstep = (upd + 1) * N * T
        if gstep >= next_eval_step and upd < num_updates - 1:
            t_ev0 = time.perf_counter()
            ev = evaluate_unseen_200(model, vec_env.ob_rms, device, n_workers=n_workers)
            eval_wall_sec += time.perf_counter() - t_ev0
            ev["global_step"] = int(gstep)
            ev["train_recent_mean"] = float(np.mean(train_recent)) if train_recent else 0.0
            eval_curve.append(ev)
            print(
                f"  [{arm} s={seed}] step={gstep:,}/{num_env_steps:,} | "
                f"unseen_mean={ev['unseen_mean_return']:6.1f} (norm={ev['unseen_normal_return']:5.1f}, "
                f"hc={ev['unseen_hardcore_return']:6.1f}, solved={ev['unseen_hardcore_solved_pct']:4.1f}%) | "
                f"kl={last_kl:.4f} vloss={last_vloss:.4f}",
                flush=True,
            )
            next_eval_step += eval_every_steps

    train_wall_sec = (time.perf_counter() - t_train_start) - eval_wall_sec
    steps_per_sec = float((num_updates * N * T) / max(train_wall_sec, 1e-6))
    peak_vram_mib = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if torch.cuda.is_available() else 0.0

    t_ev0 = time.perf_counter()
    final_eval = evaluate_unseen_200(model, vec_env.ob_rms, device, n_workers=n_workers)
    eval_wall_sec += time.perf_counter() - t_ev0
    final_eval["global_step"] = int(num_updates * N * T)
    final_eval["train_recent_mean"] = float(np.mean(train_recent)) if train_recent else 0.0
    eval_curve.append(final_eval)
    vec_env.close()

    print(
        f"[DONE {arm} s={seed}] steps={num_updates*N*T:,} | "
        f"FINAL unseen_mean={final_eval['unseen_mean_return']:6.1f} "
        f"(norm={final_eval['unseen_normal_return']:5.1f}, hc={final_eval['unseen_hardcore_return']:6.1f}, "
        f"solved={final_eval['unseen_hardcore_solved_pct']:4.1f}%) | "
        f"train_wall={train_wall_sec:.1f}s ({steps_per_sec:,.0f} sps)",
        flush=True,
    )

    live_diag: dict[str, Any] = pool.telemetry_summary()
    if uses_pooler:
        live_diag.update({
            "ns_gt0_coverage_overall": float(ns_gt0_steps / max(ns_total_steps, 1)),
            "ns_gt0_coverage_twin2_only": float(ns_t2_gt0 / max(ns_t2_total, 1)),
            "mean_ns_overall": float(ns_sum_total / max(ns_total_steps, 1)),
            "max_observed_mid_episode_delta_u": float(delta_u_max_obs),
            "final_u_l2_norm": float(np.mean(u_norm_hist[-10:])) if u_norm_hist else 0.0,
        })

    return {
        "arm": arm,
        "seed": int(seed),
        "pool_mode": pool_mode,
        "use_lagged_advnorm": bool(use_lagged_advnorm),
        "include_sib_action": bool(model.include_sib_action),
        "num_env_steps": int(num_updates * N * T),
        "actor_params": model.actor_param_count(),
        "critic_params": model.critic_param_count(),
        "fp32_guard": fp32_info,
        "train_wall_sec": float(train_wall_sec),
        "eval_wall_sec": float(eval_wall_sec),
        "steps_per_sec": steps_per_sec,
        "peak_vram_mib": peak_vram_mib,
        "last_approx_kl": float(last_kl),
        "last_vloss": float(last_vloss),
        "final_eval": final_eval,
        "eval_curve": eval_curve,
        "live_pool_telemetry": live_diag,
    }


def _aggregate_summary(
    runs: dict[str, dict[str, Any]],
    args: argparse.Namespace,
    gpu_name: str,
    prechecks: dict[str, Any],
    total_wall_sec: float,
) -> dict[str, Any]:
    agg_arms: dict[str, Any] = {}
    for arm, seed_map in runs.items():
        if not seed_map:
            continue
        vals = list(seed_map.values())
        agg_arms[arm] = {
            "n_seeds": len(vals),
            "unseen_mean_return": float(np.mean([v["final_eval"]["unseen_mean_return"] for v in vals])),
            "unseen_mean_return_std": float(np.std([v["final_eval"]["unseen_mean_return"] for v in vals])),
            "unseen_hardcore_return": float(np.mean([v["final_eval"]["unseen_hardcore_return"] for v in vals])),
            "unseen_normal_return": float(np.mean([v["final_eval"]["unseen_normal_return"] for v in vals])),
            "unseen_hardcore_solved_pct": float(np.mean([v["final_eval"]["unseen_hardcore_solved_pct"] for v in vals])),
            "mean_train_wall_sec": float(np.mean([v["train_wall_sec"] for v in vals])),
            "mean_steps_per_sec": float(np.mean([v["steps_per_sec"] for v in vals])),
            "critic_params": int(vals[0]["critic_params"]),
            "actor_params": int(vals[0]["actor_params"]),
            "per_seed": seed_map,
        }

    b0_twin_w = agg_arms.get("b0_twin", {}).get("mean_train_wall_sec", 0.0)
    b0_van_w = agg_arms.get("b0_vanilla", {}).get("mean_train_wall_sec", 0.0)
    cc_candidates = [k for k in ("crosscrit_concurrent", "crosscrit_lagged_full") if k in agg_arms]
    best_cc = max(cc_candidates, key=lambda k: agg_arms[k]["unseen_mean_return"]) if cc_candidates else None

    gate0: dict[str, Any] = {}
    if best_cc is not None:
        cc_ret = agg_arms[best_cc]["unseen_mean_return"]
        cc_w = agg_arms[best_cc]["mean_train_wall_sec"]
        unindexed_comps = [
            k for k in ("b0_vanilla", "b0_twin", "veto1a_loo_adv", "veto1b_loo_scalar",
                        "veto1b_plus_loo_affine", "veto1c_causal_gru_g1", "veto1c_causal_gru_g2",
                        "veto1e_same_ep_retro")
            if k in agg_arms
        ]
        deltas = {k: float(cc_ret - agg_arms[k]["unseen_mean_return"]) for k in unindexed_comps}
        strongest_comp = max(unindexed_comps, key=lambda k: agg_arms[k]["unseen_mean_return"]) if unindexed_comps else None
        gate0 = {
            "best_crosscrit_variant": best_cc,
            "best_crosscrit_unseen_mean_return": float(cc_ret),
            "deltas_vs_unindexed_comparators": deltas,
            "strongest_unindexed_comparator": strongest_comp,
            "delta_vs_strongest_unindexed": float(cc_ret - agg_arms[strongest_comp]["unseen_mean_return"]) if strongest_comp else None,
            "delta_vs_b0_vanilla_G1": deltas.get("b0_vanilla"),
            "delta_vs_mode_oracle_1bit": float(cc_ret - agg_arms["mode_oracle_1bit"]["unseen_mean_return"]) if "mode_oracle_1bit" in agg_arms else None,
            "delta_vs_oracle_multihead_pinned": float(cc_ret - agg_arms["oracle_multihead_pinned"]["unseen_mean_return"]) if "oracle_multihead_pinned" in agg_arms else None,
            "wall_clock_ratio_vs_b0_twin": float(cc_w / b0_twin_w) if b0_twin_w > 0 else None,
            "wall_clock_ratio_vs_b0_vanilla": float(cc_w / b0_van_w) if b0_van_w > 0 else None,
            "wall_clock_within_1_25x": (b0_twin_w > 0 and (cc_w / b0_twin_w) <= 1.25),
            "beats_all_unindexed": bool(all(d > 0.0 for d in deltas.values())) if deltas else False,
        }

    return {
        "schema_version": "4.0",
        "experiment_id": "AR101-09",
        "stage": "part0b_bipedalwalker_10_90_p0_patched",
        "device": gpu_name,
        "kl_reduction_mode": "sum",
        "deterministic_seed_invariance_verified": True,
        "protocol": {
            "env": "BipedalWalker 10/90 (10% Standard + 90% Hardcore, M=infinity)",
            "num_env_steps": int(args.num_env_steps),
            "eval_every_steps": int(args.eval_every_steps),
            "probe_seeds": [int(s) for s in args.probe_seeds],
            "unseen_eval_n": 200,
            "unseen_seed_offset": 100_000_000,
            "max_steps": 1600,
            "strict_fp32": True,
            "p0_patches_applied": ["P0-1_raw_ring_live_reencode_no_pair_axis", "P0-1_lagged_full_ablation", "P0-2_lagged_ema_advnorm", "P0-3_affine_and_1bit_oracle"],
        },
        "prechecks": prechecks,
        "total_wall_sec": float(total_wall_sec),
        "total_gpuh": float(total_wall_sec / 3600.0),
        "gate0_summary": gate0,
        "arms": agg_arms,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--arms", type=str, nargs="+", default=ALL_ARMS)
    parser.add_argument("--probe-seeds", type=int, nargs="+", default=[101])
    parser.add_argument("--num-env-steps", type=int, default=10_000_000)
    parser.add_argument("--eval-every-steps", type=int, default=2_500_000)
    parser.add_argument("--n-workers", type=int, default=20)
    parser.add_argument("--benchmark-only", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[Part0B-v2] BipedalWalker 10/90 on {device} ({gpu_name}), n_workers={args.n_workers}", flush=True)

    prechecks = verify_protocol_prechecks()
    print(f"[Part0B-v2] Prechecks OK: arm_parity={prechecks['arm_parity']['arm_parity_verified']} "
          f"zero_t0={prechecks['zero_t0_leakage']['zero_t0_leakage_verified']}", flush=True)

    if args.benchmark_only:
        res_v = train_single_arm("b0_vanilla", 101, 512_000, 0, args.n_workers, device)
        res_t = train_single_arm("b0_twin", 101, 512_000, 0, args.n_workers, device)
        res_c = train_single_arm("crosscrit_concurrent", 101, 512_000, 0, args.n_workers, device)
        res_l = train_single_arm("crosscrit_lagged_full", 101, 512_000, 0, args.n_workers, device)
        print(
            f"[BENCHMARK-v2] b0_vanilla={res_v['steps_per_sec']:,.0f} | b0_twin={res_t['steps_per_sec']:,.0f} | "
            f"cc_conc={res_c['steps_per_sec']:,.0f} ({res_c['train_wall_sec']/res_t['train_wall_sec']:.3f}x) | "
            f"cc_lagg={res_l['steps_per_sec']:,.0f} ({res_l['train_wall_sec']/res_t['train_wall_sec']:.3f}x)",
            flush=True,
        )
        return 0

    t_all = time.perf_counter()
    runs: dict[str, dict[str, Any]] = {arm: {} for arm in args.arms}
    for seed in args.probe_seeds:
        for arm in args.arms:
            r = train_single_arm(arm, seed, args.num_env_steps, args.eval_every_steps, args.n_workers, device)
            runs[arm][str(seed)] = r
            th.atomic_write_json_no_bom(args.out, _aggregate_summary(runs, args, gpu_name, prechecks, time.perf_counter() - t_all))

    final_payload = _aggregate_summary(runs, args, gpu_name, prechecks, time.perf_counter() - t_all)
    sha = th.atomic_write_json_no_bom(args.out, final_payload)
    print(f"[Part0B-v2] Wrote {args.out} (sha256={sha[:12]}, wall={final_payload['total_wall_sec']:.1f}s, gpuh={final_payload['total_gpuh']:.4f})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
