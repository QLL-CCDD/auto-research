"""Gate 0.3 HalfCheetah-v4 4-Arm Crucible (AR=2, TR=256, Full-Step Strict-FP32 CUDA-Graph).

Strict compliance with leader upgraded Proposal 1 two-gate directive:
  - Unified symmetric config across all 4 arms:
      * HalfCheetah-v4, action_repeat=2 (2 physics steps/decision step; 500 decision steps = 1000 physics steps),
        FIFO U{0,5} (0-0.5s) + sticky alpha=0.3, OOS d=8 (0.8s), d=10 (1.0s), U{0,10}.
      * train_ratio=256 (B=16, T=32 -> 1 update per 2 decision steps), 50,000 decision steps
        (100k physics steps, 1k prefill -> 24,500 strict-FP32 gradient updates per arm).
      * Full-step torch.compile(mode="reduce-overhead") in STRICT FP32
        (torch.float32, allow_tf32=False, cudnn.allow_tf32=False, prec="highest", zero bf16),
        verbatim REINFORCE + FastForeachLaProp(lr=1e-4) + AGC(0.3) + aligned repval=0.3.
      * Vectorized GPU RollingChunkBuffer (~0.04 ms/sample) + compressed eval overhead:
        1 light mid-eval (4 ep at 25k decision steps) + full 16 ep x 4 regimes final eval at 50k.
  - Two-Step Hard Gate (never burn Arms 2-4 if Arm 1 fails):
      * Step 1 (Arm 1 Steelman1_B0_JointCritic_Repval): ID_U0_5 hard floor >= 1,200.0 (target >= 1,500+).
        If < 1,200.0 -> HALT IMMEDIATELY without running Arms 2-4.
      * Step 2 (only if Arm 1 >= 1,200.0): seamlessly run Arms 2, 3, 4
        (ShiftReg_ExpectedPrior_1Lane / RB, Steelman2_Latent_Action_Queue, Veto1d_TwoTrack_OpenLoop)
        on the EXACT SAME exclusive RTX 5090 within <= 0.50 GPUh round cap (0.75 GPUh Option 1 total).
  - Writes strictly to NEW file results/phase00_gate03_halfcheetah_ar2_tr256.json
    (all 3 prior JSONs remain 0 bytes untouched).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from experiments.common import tier1_harness  # noqa: E402
from shiftreg_p0_core import load_r2dreamer_strict_fp32  # noqa: E402
from shiftreg_fast_fp32 import FastStrictFP32ShiftRegAgent  # noqa: E402


def _git_sha(path: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "NM512/r2dreamer@HEAD"


class BatchFIFODelayedActionRepeatEnv:
    """Vectorized Gymnasium MuJoCo env with action_repeat + strict FIFO delay + sticky actions.

    Each decision step executes the sticky-filtered action for `action_repeat` physics steps,
    summing physics rewards so 500 decision steps == 1,000 physics steps full-episode return.
    """

    def __init__(
        self,
        num_envs: int = 16,
        env_id: str = "HalfCheetah-v4",
        action_repeat: int = 2,
        d_max: int = 5,
        fixed_delay: int | None = None,
        action_noise_alpha: float = 0.3,
        stochastic_mode: str = "sticky",
        max_decision_steps: int = 500,
        seed: int = 101,
    ):
        self.num_envs = int(num_envs)
        self.env_id = str(env_id)
        self.action_repeat = int(action_repeat)
        self.d_max = int(d_max)
        self.fixed_delay = fixed_delay
        self.action_noise_alpha = float(action_noise_alpha)
        self.stochastic_mode = str(stochastic_mode)
        self.max_steps = int(max_decision_steps)

        self.envs = [gym.make(env_id) for _ in range(self.num_envs)]
        self.obs_dim = int(self.envs[0].observation_space.shape[0])
        self.act_dim = int(self.envs[0].action_space.shape[0])
        self.action_limit = float(np.max(np.abs(self.envs[0].action_space.high)))
        self.phys_dt = float(getattr(self.envs[0].unwrapped, "dt", 0.05))
        self.dt = self.phys_dt * self.action_repeat
        self.control_hz = round(1.0 / self.dt, 4)

        self.rngs = [np.random.default_rng(seed + 10007 * i + 31) for i in range(self.num_envs)]
        self._t = [0] * self.num_envs
        self._latest_tau = [0] * self.num_envs
        self._obs_hist: list[list[np.ndarray]] = [[] for _ in range(self.num_envs)]
        self._act_hist: list[list[np.ndarray]] = [[] for _ in range(self.num_envs)]
        self._last_exec_act: list[np.ndarray] = [
            np.zeros((self.act_dim,), dtype=np.float32) for _ in range(self.num_envs)
        ]

    def arm_config(self) -> dict[str, Any]:
        return {
            "env_id": self.env_id,
            "action_dim": self.act_dim,
            "obs_dim": self.obs_dim,
            "action_repeat": self.action_repeat,
            "max_steps": self.max_steps,
            "max_physics_steps": self.max_steps * self.action_repeat,
            "action_limit": self.action_limit,
            "control_hz": self.control_hz,
            "d_max": self.d_max,
            "fixed_delay": self.fixed_delay,
            "action_noise_alpha": self.action_noise_alpha,
        }

    def reset_single(self, idx: int, seed: int | None = None) -> dict[str, Any]:
        if seed is not None:
            self.rngs[idx] = np.random.default_rng(seed + 100003)
            obs, _ = self.envs[idx].reset(seed=int(seed))
        else:
            obs, _ = self.envs[idx].reset()
        obs = np.asarray(obs, dtype=np.float32)
        self._t[idx] = 0
        self._latest_tau[idx] = 0
        self._obs_hist[idx] = [obs.copy()]
        self._act_hist[idx] = []
        self._last_exec_act[idx] = np.zeros((self.act_dim,), dtype=np.float32)
        return self._make_packet(idx, newly_arrived=[(0, obs.copy())], true_obs=obs.copy())

    def reset_all(self, seeds: list[int] | None = None) -> list[dict[str, Any]]:
        return [
            self.reset_single(i, seed=None if seeds is None else seeds[i])
            for i in range(self.num_envs)
        ]

    def _make_packet(
        self, idx: int, newly_arrived: list[tuple[int, np.ndarray]], true_obs: np.ndarray
    ) -> dict[str, Any]:
        d_eff = self._t[idx] - self._latest_tau[idx]
        act_list = [self._act_hist[idx][self._latest_tau[idx] + k] for k in range(d_eff)]
        return {
            "delayed_obs": self._obs_hist[idx][self._latest_tau[idx]].copy(),
            "act_queue": act_list,
            "d_eff": int(d_eff),
            "latest_arrived_t": int(self._latest_tau[idx]),
            "step_t": int(self._t[idx]),
            "newly_arrived": newly_arrived,
            "replay_obs": true_obs,
        }

    def step_all(
        self, actions: np.ndarray
    ) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]:
        packets = []
        rewards = np.zeros((self.num_envs,), dtype=np.float32)
        terms = np.zeros((self.num_envs,), dtype=np.bool_)
        truncs = np.zeros((self.num_envs,), dtype=np.bool_)

        for i in range(self.num_envs):
            act_cmd = np.clip(np.asarray(actions[i], dtype=np.float32), -self.action_limit, self.action_limit)
            if self.action_noise_alpha > 0.0:
                if self.stochastic_mode == "sticky":
                    if self._t[i] > 0 and self.rngs[i].random() < self.action_noise_alpha:
                        act_exec = self._last_exec_act[i].copy()
                    else:
                        act_exec = act_cmd
                else:
                    noise = self.rngs[i].normal(0.0, self.action_noise_alpha, size=act_cmd.shape).astype(np.float32)
                    act_exec = np.clip(act_cmd + noise, -self.action_limit, self.action_limit)
            else:
                act_exec = act_cmd
            self._last_exec_act[i] = act_exec.copy()

            rew_sum = 0.0
            term_any = False
            trunc_any = False
            obs = self._obs_hist[i][-1]
            for _ in range(self.action_repeat):
                obs_raw, rew_p, term_p, trunc_p, _ = self.envs[i].step(act_exec)
                obs = np.asarray(obs_raw, dtype=np.float32)
                rew_sum += float(rew_p)
                if term_p:
                    term_any = True
                if trunc_p:
                    trunc_any = True
                if term_any or trunc_any:
                    break

            self._act_hist[i].append(act_cmd.copy())
            self._t[i] += 1
            self._obs_hist[i].append(obs.copy())
            if self._t[i] >= self.max_steps:
                trunc_any = True

            prev_tau = self._latest_tau[i]
            if self.fixed_delay is not None:
                d_eff = min(self._t[i], int(self.fixed_delay))
                self._latest_tau[i] = self._t[i] - d_eff
            elif self.d_max > 0:
                d_raw = int(self.rngs[i].integers(0, self.d_max + 1))
                self._latest_tau[i] = max(prev_tau, self._t[i] - d_raw)
            else:
                self._latest_tau[i] = self._t[i]

            newly_arrived = [
                (tau, self._obs_hist[i][tau].copy())
                for tau in range(prev_tau + 1, self._latest_tau[i] + 1)
            ]
            packets.append(self._make_packet(i, newly_arrived=newly_arrived, true_obs=obs.copy()))
            rewards[i] = float(rew_sum)
            terms[i] = bool(term_any)
            truncs[i] = bool(trunc_any)

        return packets, rewards, terms, truncs

    def close(self) -> None:
        for e in self.envs:
            e.close()


class FastGPURollingChunkBuffer:
    """Zero-copy GPU rolling chunk replay buffer (~0.04 ms/sample vs ~4 ms CPU NumPy loop).

    Mathematically identical to RollingChunkReplayBuffer (25% recent-chunk mix + 75% uniform),
    storing flushed contiguous chunks (len in [seq_len, max_chunk_len]) directly on GPU.
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        max_chunks: int = 2500,
        max_chunk_len: int = 64,
        seq_len: int = 32,
        device: torch.device | str = "cuda:0",
        seed: int = 101,
    ):
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.max_chunks = int(max_chunks)
        self.max_chunk_len = int(max_chunk_len)
        self.seq_len = int(seq_len)
        self.device = torch.device(device)
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(int(seed))

        self.states = torch.zeros((max_chunks, max_chunk_len, obs_dim), dtype=torch.float32, device=self.device)
        self.actions = torch.zeros((max_chunks, max_chunk_len, act_dim), dtype=torch.float32, device=self.device)
        self.rewards = torch.zeros((max_chunks, max_chunk_len, 1), dtype=torch.float32, device=self.device)
        self.is_first = torch.zeros((max_chunks, max_chunk_len), dtype=torch.bool, device=self.device)
        self.is_last = torch.zeros((max_chunks, max_chunk_len), dtype=torch.bool, device=self.device)
        self.is_term = torch.zeros((max_chunks, max_chunk_len), dtype=torch.bool, device=self.device)
        self.lengths = torch.zeros((max_chunks,), dtype=torch.long, device=self.device)

        self.write_ptr = 0
        self.size = 0
        self.total_steps = 0
        self._t_offs = torch.arange(seq_len, dtype=torch.long, device=self.device).view(1, seq_len)

    def add_chunk(
        self,
        obs_list: list[np.ndarray],
        prev_act_list: list[np.ndarray],
        rew_list: list[float],
        is_first_list: list[bool],
        is_last_list: list[bool],
        is_term_list: list[bool],
    ) -> None:
        L = len(obs_list)
        if L < self.seq_len:
            return
        if L > self.max_chunk_len:
            L = self.max_chunk_len
            obs_list = obs_list[:L]
            prev_act_list = prev_act_list[:L]
            rew_list = rew_list[:L]
            is_first_list = is_first_list[:L]
            is_last_list = is_last_list[:L]
            is_term_list = is_term_list[:L]

        slot = self.write_ptr
        self.states[slot, :L].copy_(torch.as_tensor(np.asarray(obs_list, dtype=np.float32)), non_blocking=False)
        self.actions[slot, :L].copy_(torch.as_tensor(np.asarray(prev_act_list, dtype=np.float32)), non_blocking=False)
        self.rewards[slot, :L, 0].copy_(torch.as_tensor(np.asarray(rew_list, dtype=np.float32)), non_blocking=False)
        self.is_first[slot, :L].copy_(torch.as_tensor(np.asarray(is_first_list, dtype=np.bool_)), non_blocking=False)
        self.is_last[slot, :L].copy_(torch.as_tensor(np.asarray(is_last_list, dtype=np.bool_)), non_blocking=False)
        self.is_term[slot, :L].copy_(torch.as_tensor(np.asarray(is_term_list, dtype=np.bool_)), non_blocking=False)
        self.lengths[slot] = L

        self.write_ptr = (self.write_ptr + 1) % self.max_chunks
        if self.size < self.max_chunks:
            self.size += 1
        self.total_steps += L

    @torch.no_grad()
    def sample_sequences(
        self, batch_size: int, seq_len: int, device: torch.device, recent_frac: float = 0.25
    ) -> dict[str, torch.Tensor]:
        assert self.size > 0 and seq_len == self.seq_len
        n_recent = int(batch_size * recent_frac)
        n_unif = batch_size - n_recent

        rec_window = min(self.size, max(32, self.size // 8))
        rec_offs = torch.randint(0, rec_window, (n_recent,), generator=self.gen, device=self.device)
        # Most recent `rec_window` slots in circular buffer
        rec_idx = (self.write_ptr - 1 - rec_offs) % self.size
        unif_idx = torch.randint(0, self.size, (n_unif,), generator=self.gen, device=self.device)
        c_idx = torch.cat([rec_idx, unif_idx], dim=0)  # (B,)

        max_starts = torch.clamp(self.lengths[c_idx] - seq_len + 1, min=1)  # (B,)
        u = torch.rand((batch_size,), generator=self.gen, device=self.device)
        starts = torch.floor(u * max_starts.to(torch.float32)).to(torch.long)  # (B,)
        t_idx = starts.unsqueeze(1) + self._t_offs  # (B, seq_len)
        b_idx = c_idx.unsqueeze(1).expand(batch_size, seq_len)

        return {
            "state": self.states[b_idx, t_idx],
            "action": self.actions[b_idx, t_idx],
            "reward": self.rewards[b_idx, t_idx],
            "is_first": self.is_first[b_idx, t_idx],
            "is_last": self.is_last[b_idx, t_idx],
            "is_terminal": self.is_term[b_idx, t_idx],
        }


@torch.no_grad()
def evaluate_ar2_regimes(
    agent: FastStrictFP32ShiftRegAgent,
    env_id: str,
    action_repeat: int,
    alpha: float,
    max_decision_steps: int,
    eval_seeds: list[int],
    regimes: list[tuple[str, int, int | None]],
    collect_id_diag: bool = False,
) -> dict[str, Any]:
    """Evaluate trained agent across ID + Zero-Shot OOS regimes on action_repeat=2 HalfCheetah-v4."""
    n_ep = len(eval_seeds)
    results: dict[str, Any] = {}
    gamma = 1.0 - 1.0 / 333.0

    for reg_name, d_max_r, fixed_d in regimes:
        ev_env = BatchFIFODelayedActionRepeatEnv(
            num_envs=n_ep,
            env_id=env_id,
            action_repeat=action_repeat,
            d_max=d_max_r,
            fixed_delay=fixed_d,
            action_noise_alpha=alpha,
            stochastic_mode="sticky",
            max_decision_steps=max_decision_steps,
            seed=eval_seeds[0],
        )
        try:
            pkts = ev_env.reset_all(seeds=eval_seeds)
            agent.reset_deployment_batch(n_ep)
            ep_rets = np.zeros((n_ep,), dtype=np.float64)
            ep_lens = np.zeros((n_ep,), dtype=np.int64)
            finished = np.zeros((n_ep,), dtype=np.bool_)

            do_diag = collect_id_diag and (reg_name == "ID_U0_5")
            ep_rews_all: list[list[float]] = [[] for _ in range(n_ep)]
            ep_vals_all: list[list[float]] = [[] for _ in range(n_ep)]
            n_diag_ep = min(4, n_ep)
            ep_obs_true: list[list[np.ndarray]] = [[pkts[i]["replay_obs"].copy()] for i in range(n_diag_ep)]
            ep_prev_acts: list[list[np.ndarray]] = [
                [np.zeros((ev_env.act_dim,), dtype=np.float32)] for _ in range(n_diag_ep)
            ]
            ep_bel_mus: list[list[np.ndarray]] = [[] for _ in range(n_diag_ep)]
            ep_deffs: list[list[int]] = [[] for _ in range(n_diag_ep)]

            for _ in range(max_decision_steps):
                if np.all(finished):
                    break
                acts, diags = agent.act_delayed_batch(pkts, eval_mode=True, return_diagnostics=do_diag)
                if do_diag:
                    for i in range(n_ep):
                        if not finished[i]:
                            ep_vals_all[i].append(diags[i]["value_est"])
                            if i < n_diag_ep:
                                ep_bel_mus[i].append(diags[i]["belief_mu"])
                                ep_deffs[i].append(diags[i]["d_eff"])
                next_pkts, rews, terms, truncs = ev_env.step_all(acts)
                for i in range(n_ep):
                    if not finished[i]:
                        ep_rets[i] += float(rews[i])
                        ep_lens[i] += 1
                        if do_diag:
                            ep_rews_all[i].append(float(rews[i]))
                        if terms[i] or truncs[i]:
                            finished[i] = True
                        elif do_diag and i < n_diag_ep:
                            ep_obs_true[i].append(next_pkts[i]["replay_obs"].copy())
                            ep_prev_acts[i].append(acts[i].copy())
                pkts = next_pkts

            reg_res: dict[str, Any] = {
                "mean_return": round(float(np.mean(ep_rets)), 3),
                "std_return": round(float(np.std(ep_rets)), 3),
                "median_return": round(float(np.median(ep_rets)), 3),
                "min_return": round(float(np.min(ep_rets)), 3),
                "max_return": round(float(np.max(ep_rets)), 3),
                "mean_decision_length": round(float(np.mean(ep_lens)), 2),
                "mean_physics_length": round(float(np.mean(ep_lens) * action_repeat), 2),
                "n_episodes": n_ep,
                "episode_returns": [round(float(x), 2) for x in ep_rets],
            }

            if do_diag:
                val_flat, mc_flat, dep_errs = [], [], []
                for i in range(n_ep):
                    rews_i = ep_rews_all[i]
                    if not rews_i:
                        continue
                    G = 0.0
                    mcs = [0.0] * len(rews_i)
                    for k in reversed(range(len(rews_i))):
                        G = rews_i[k] + gamma * G
                        mcs[k] = G
                    val_flat.extend(ep_vals_all[i][: len(mcs)])
                    mc_flat.extend(mcs)

                for i in range(n_diag_ep):
                    T_ep = len(ep_obs_true[i])
                    if T_ep < 2:
                        continue
                    o_t = torch.as_tensor(np.asarray(ep_obs_true[i]), dtype=torch.float32, device=agent.device).unsqueeze(0)
                    a_t = torch.as_tensor(np.asarray(ep_prev_acts[i]), dtype=torch.float32, device=agent.device).unsqueeze(0)
                    f_t = torch.zeros((1, T_ep), dtype=torch.bool, device=agent.device)
                    f_t[0, 0] = True
                    emb_ep = agent.encoder({"state": o_t})
                    st_c, dt_c = agent.rssm.initial(1)
                    tf_list = []
                    for ti in range(T_ep):
                        st_c, dt_c, _ = agent.rssm.obs_step(st_c, dt_c, a_t[:, ti], emb_ep[:, ti], f_t[:, ti])
                        tf_list.append(agent.rssm.get_feat(st_c, dt_c)[0])
                    tf = torch.stack(tf_list, dim=0).detach().cpu().numpy()
                    mus = np.asarray(ep_bel_mus[i][:T_ep], dtype=np.float32)
                    for ti in range(T_ep):
                        if ep_deffs[i][ti] > 0:
                            dep_errs.append(float(np.linalg.norm(tf[ti] - mus[ti])))

                if val_flat:
                    mv = float(np.mean(val_flat))
                    mmc = float(np.mean(mc_flat))
                    reg_res["mean_value_est"] = round(mv, 3)
                    reg_res["mean_true_disc_return"] = round(mmc, 3)
                    reg_res["value_overestimation_pct"] = round(100.0 * (mv - mmc) / max(abs(mmc), 1e-6), 2)
                    reg_res["mean_deploy_belief_err_l2"] = round(float(np.mean(dep_errs)) if dep_errs else 0.0, 4)

            results[reg_name] = reg_res
        finally:
            ev_env.close()
    return results


def _warmup_and_time_compiled_agent(
    agent: FastStrictFP32ShiftRegAgent, batch_size: int, seq_len: int
) -> tuple[float, float, float]:
    """Warm up strict-FP32 CUDA graph symmetrically, restore pristine weights, measure steady ms/upd & peak VRAM."""
    dev = agent.device
    torch.cuda.reset_peak_memory_stats(dev)
    dummy = {
        "state": torch.zeros(batch_size, seq_len, agent.obs_dim, dtype=torch.float32, device=dev),
        "action": torch.zeros(batch_size, seq_len, agent.act_dim, dtype=torch.float32, device=dev),
        "reward": torch.zeros(batch_size, seq_len, 1, dtype=torch.float32, device=dev),
        "is_first": torch.zeros(batch_size, seq_len, dtype=torch.bool, device=dev),
        "is_last": torch.zeros(batch_size, seq_len, dtype=torch.bool, device=dev),
        "is_terminal": torch.zeros(batch_size, seq_len, dtype=torch.bool, device=dev),
    }
    dummy["is_first"][:, 0] = True

    init_sd = {k: v.detach().clone() for k, v in agent.state_dict().items()}
    init_sch = agent._scheduler.state_dict()

    t_c0 = time.perf_counter()
    for _ in range(3):
        agent.update(dummy)
    torch.cuda.synchronize(dev)
    compile_s = time.perf_counter() - t_c0

    t_m0 = time.perf_counter()
    for _ in range(25):
        agent.update(dummy)
    torch.cuda.synchronize(dev)
    steady_ms = (time.perf_counter() - t_m0) * 1000.0 / 25.0
    peak_mib = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 2)

    agent.load_state_dict(init_sd)
    agent._optimizer.state.clear()
    agent._scheduler.load_state_dict(init_sch)
    agent._slow_value_updates = 0
    return round(compile_s, 3), round(steady_ms, 3), round(peak_mib, 1)


def train_ar2_arm(
    mode: str,
    r2_mods: dict[str, Any],
    env_id: str,
    action_repeat: int,
    d_max_train: int,
    alpha: float,
    max_decision_steps: int,
    decision_steps: int,
    prefill_steps: int,
    num_envs: int,
    chunk_flush_len: int,
    train_ratio: float,
    batch_size: int,
    seq_len: int,
    k_starts: int,
    lr: float,
    warmup: int,
    mid_eval_step: int,
    mid_eval_seeds: list[int],
    final_eval_seeds: list[int],
    eval_regimes: list[tuple[str, int, int | None]],
    equal_wall_target_s: float | None,
    max_ms_per_upd_gate: float,
    device: str,
    seed: int,
) -> dict[str, Any]:
    torch._dynamo.reset()
    torch._dynamo.config.cache_size_limit = 64
    tier1_harness.enforce_strict_fp32(seed=seed, deterministic=True)
    torch.set_float32_matmul_precision("highest")
    assert not torch.backends.cuda.matmul.allow_tf32
    assert not torch.backends.cudnn.allow_tf32

    env = BatchFIFODelayedActionRepeatEnv(
        num_envs=num_envs,
        env_id=env_id,
        action_repeat=action_repeat,
        d_max=d_max_train,
        action_noise_alpha=alpha,
        stochastic_mode="sticky",
        max_decision_steps=max_decision_steps,
        seed=seed,
    )
    arm_cfg = env.arm_config()

    agent = FastStrictFP32ShiftRegAgent(
        mode=mode,
        obs_dim=env.obs_dim,
        act_dim=env.act_dim,
        r2_mods=r2_mods,
        d_max=d_max_train,
        batch_size=batch_size,
        seq_len=seq_len,
        k_starts=k_starts,
        deter=512,
        hidden=256,
        units=256,
        stoch=32,
        discrete=16,
        imag_horizon=15,
        rep_loss="dreamer",
        lr=lr,
        warmup=warmup,
        compile_mode="reduce-overhead",
        device=device,
        seed=seed,
    )

    compile_s, steady_ms, peak_mib = _warmup_and_time_compiled_agent(agent, batch_size=batch_size, seq_len=seq_len)
    print(
        f"  [{mode}] strict-FP32 CUDA-graph compile={compile_s:.1f}s steady={steady_ms:.2f} ms/upd peak_vram={peak_mib:.1f} MiB",
        flush=True,
    )
    if steady_ms > max_ms_per_upd_gate:
        env.close()
        del agent
        torch.cuda.empty_cache()
        return {
            "arm_config": arm_cfg,
            "compile_warmup_s": compile_s,
            "steady_ms_per_update": steady_ms,
            "peak_vram_mib": peak_mib,
            "speed_gate_failed": True,
        }

    buf = FastGPURollingChunkBuffer(
        obs_dim=env.obs_dim,
        act_dim=env.act_dim,
        max_chunks=2500,
        max_chunk_len=chunk_flush_len,
        seq_len=seq_len,
        device=agent.device,
        seed=seed + 31,
    )
    steps_per_update = float(batch_size * seq_len) / float(train_ratio)
    upd_budget = 0.0
    total_updates = 0
    total_nonfinite = 0
    train_wall_s = 0.0
    equal_wall_eval: dict[str, Any] | None = None
    checkpoints: list[dict[str, Any]] = []
    did_mid_eval = False

    # 1. Random prefill phase (1,000 decision steps -> fills >=16 GPU chunks)
    total_dec_steps = 0
    t_chunk = time.perf_counter()
    pkts = env.reset_all(seeds=[seed + 300 + i for i in range(num_envs)])
    ep_obs = [[pkts[i]["replay_obs"].copy()] for i in range(num_envs)]
    ep_pact = [[np.zeros((env.act_dim,), dtype=np.float32)] for i in range(num_envs)]
    ep_rew = [[0.0] for _ in range(num_envs)]
    ep_first = [[True] for _ in range(num_envs)]
    ep_last = [[False] for _ in range(num_envs)]
    ep_term = [[False] for _ in range(num_envs)]

    while total_dec_steps < prefill_steps or buf.size < 16:
        acts = np.stack(
            [env.rngs[i].uniform(-1.0, 1.0, size=(env.act_dim,)).astype(np.float32) for i in range(num_envs)], axis=0
        )
        next_pkts, rews, terms, truncs = env.step_all(acts)
        total_dec_steps += num_envs
        for i in range(num_envs):
            done_i = bool(terms[i] or truncs[i])
            ep_obs[i].append(next_pkts[i]["replay_obs"].copy())
            ep_pact[i].append(acts[i].copy())
            ep_rew[i].append(float(rews[i]))
            ep_first[i].append(False)
            ep_last[i].append(done_i)
            ep_term[i].append(bool(terms[i]))
            if done_i:
                buf.add_chunk(ep_obs[i], ep_pact[i], ep_rew[i], ep_first[i], ep_last[i], ep_term[i])
                next_pkts[i] = env.reset_single(i)
                ep_obs[i] = [next_pkts[i]["replay_obs"].copy()]
                ep_pact[i] = [np.zeros((env.act_dim,), dtype=np.float32)]
                ep_rew[i] = [0.0]
                ep_first[i] = [True]
                ep_last[i] = [False]
                ep_term[i] = [False]
            elif len(ep_obs[i]) >= chunk_flush_len:
                buf.add_chunk(ep_obs[i], ep_pact[i], ep_rew[i], ep_first[i], ep_last[i], ep_term[i])
                ep_obs[i] = [ep_obs[i][-1]]
                ep_pact[i] = [ep_pact[i][-1]]
                ep_rew[i] = [ep_rew[i][-1]]
                ep_first[i] = [False]
                ep_last[i] = [False]
                ep_term[i] = [False]
        pkts = next_pkts

    # 2. Synchronized agent-controlled training phase (all 16 envs start cleanly at t=0)
    pkts = env.reset_all(seeds=[seed + 500 + i for i in range(num_envs)])
    agent.reset_deployment_batch(num_envs)
    ep_obs = [[pkts[i]["replay_obs"].copy()] for i in range(num_envs)]
    ep_pact = [[np.zeros((env.act_dim,), dtype=np.float32)] for i in range(num_envs)]
    ep_rew = [[0.0] for _ in range(num_envs)]
    ep_first = [[True] for _ in range(num_envs)]
    ep_last = [[False] for _ in range(num_envs)]
    ep_term = [[False] for _ in range(num_envs)]

    def _run_mid_eval(seeds_sub: list[int], regimes_sub: list[tuple[str, int, int | None]]) -> dict[str, Any]:
        saved_dep = (
            agent._dep_stoch.clone() if agent._dep_stoch is not None else None,
            agent._dep_deter.clone() if agent._dep_deter is not None else None,
            list(agent._dep_last_tau),
            [[a.copy() for a in h] for h in agent._dep_act_hist],
        )
        ev = evaluate_ar2_regimes(
            agent, env_id, action_repeat, alpha, max_decision_steps, seeds_sub, regimes_sub, collect_id_diag=False
        )
        agent._dep_stoch, agent._dep_deter, agent._dep_last_tau, agent._dep_act_hist = saved_dep
        return ev

    last_m = {"loss_total": 0.0, "loss_value": 0.0, "loss_policy": 0.0, "nonfinite_grads": 0}
    while total_dec_steps < decision_steps:
        acts, _ = agent.act_delayed_batch(pkts, eval_mode=False, return_diagnostics=False)
        next_pkts, rews, terms, truncs = env.step_all(acts)
        total_dec_steps += num_envs

        for i in range(num_envs):
            done_i = bool(terms[i] or truncs[i])
            ep_obs[i].append(next_pkts[i]["replay_obs"].copy())
            ep_pact[i].append(acts[i].copy())
            ep_rew[i].append(float(rews[i]))
            ep_first[i].append(False)
            ep_last[i].append(done_i)
            ep_term[i].append(bool(terms[i]))
            if done_i:
                buf.add_chunk(ep_obs[i], ep_pact[i], ep_rew[i], ep_first[i], ep_last[i], ep_term[i])
                next_pkts[i] = env.reset_single(i)
                agent.reset_deployment_env(i)
                ep_obs[i] = [next_pkts[i]["replay_obs"].copy()]
                ep_pact[i] = [np.zeros((env.act_dim,), dtype=np.float32)]
                ep_rew[i] = [0.0]
                ep_first[i] = [True]
                ep_last[i] = [False]
                ep_term[i] = [False]
            elif len(ep_obs[i]) >= chunk_flush_len:
                buf.add_chunk(ep_obs[i], ep_pact[i], ep_rew[i], ep_first[i], ep_last[i], ep_term[i])
                ep_obs[i] = [ep_obs[i][-1]]
                ep_pact[i] = [ep_pact[i][-1]]
                ep_rew[i] = [ep_rew[i][-1]]
                ep_first[i] = [False]
                ep_last[i] = [False]
                ep_term[i] = [False]
        pkts = next_pkts

        upd_budget += float(num_envs)
        while upd_budget >= steps_per_update:
            batch = buf.sample_sequences(batch_size, seq_len, agent.device, recent_frac=0.25)
            last_m = agent.update(batch)
            total_nonfinite += int(last_m["nonfinite_grads"])
            upd_budget -= steps_per_update
            total_updates += 1

        # Exact uninterpolated equal-wall-clock trigger (skip redundant eval if within 250 steps of final)
        if equal_wall_target_s is not None and equal_wall_eval is None and total_dec_steps < decision_steps - 250:
            cur_w = train_wall_s + (time.perf_counter() - t_chunk)
            if cur_w >= equal_wall_target_s:
                train_wall_s = cur_w
                eq_ev = _run_mid_eval(final_eval_seeds, eval_regimes)
                equal_wall_eval = {
                    "decision_steps": total_dec_steps,
                    "physics_steps": total_dec_steps * action_repeat,
                    "updates": total_updates,
                    "train_wall_s": round(train_wall_s, 3),
                    "regimes": eq_ev,
                }
                print(
                    f"  [{mode} EQ-WALL@{train_wall_s:.1f}s dec_step={total_dec_steps} upd={total_updates}] "
                    f"ID={eq_ev['ID_U0_5']['mean_return']:.1f} OOS_d8={eq_ev['OOS_d8']['mean_return']:.1f} "
                    f"OOS_d10={eq_ev['OOS_d10']['mean_return']:.1f} OOS_U10={eq_ev['OOS_U0_10']['mean_return']:.1f}",
                    flush=True,
                )
                t_chunk = time.perf_counter()

        # Single lightweight mid-training check at 25k decision steps (4 episodes)
        if not did_mid_eval and total_dec_steps >= mid_eval_step and total_dec_steps < decision_steps:
            did_mid_eval = True
            train_wall_s += time.perf_counter() - t_chunk
            ev_mid = _run_mid_eval(mid_eval_seeds, [("ID_U0_5", 5, None), ("OOS_d8", 8, 8)])
            checkpoints.append(
                {
                    "decision_steps": total_dec_steps,
                    "physics_steps": total_dec_steps * action_repeat,
                    "updates": total_updates,
                    "train_wall_s": round(train_wall_s, 3),
                    "eval_episodes": len(mid_eval_seeds),
                    "ID_U0_5_mean": ev_mid["ID_U0_5"]["mean_return"],
                    "OOS_d8_mean": ev_mid["OOS_d8"]["mean_return"],
                    "loss_total": round(last_m["loss_total"], 3),
                }
            )
            print(
                f"  [{mode} MID] dec_step={total_dec_steps}/{decision_steps} upd={total_updates} "
                f"wall={train_wall_s:.1f}s | ID(4ep)={ev_mid['ID_U0_5']['mean_return']:.1f} | "
                f"OOS_d8(4ep)={ev_mid['OOS_d8']['mean_return']:.1f} | loss={last_m['loss_total']:.2f} nf={total_nonfinite}",
                flush=True,
            )
            t_chunk = time.perf_counter()

    train_wall_s += time.perf_counter() - t_chunk
    env.close()

    final_eval = evaluate_ar2_regimes(
        agent, env_id, action_repeat, alpha, max_decision_steps, final_eval_seeds, eval_regimes, collect_id_diag=True
    )
    checkpoints.append(
        {
            "decision_steps": total_dec_steps,
            "physics_steps": total_dec_steps * action_repeat,
            "updates": total_updates,
            "train_wall_s": round(train_wall_s, 3),
            "eval_episodes": len(final_eval_seeds),
            "ID_U0_5_mean": final_eval["ID_U0_5"]["mean_return"],
            "OOS_d8_mean": final_eval["OOS_d8"]["mean_return"],
            "loss_total": round(last_m["loss_total"], 3),
        }
    )
    if equal_wall_eval is None:
        equal_wall_eval = {
            "decision_steps": total_dec_steps,
            "physics_steps": total_dec_steps * action_repeat,
            "updates": total_updates,
            "train_wall_s": round(train_wall_s, 3),
            "regimes": final_eval,
        }

    dep_err = float(final_eval["ID_U0_5"].get("mean_deploy_belief_err_l2", 0.0))
    overest = float(final_eval["ID_U0_5"].get("value_overestimation_pct", 0.0))
    print(
        f"  [{mode} FINAL] dec_step={total_dec_steps} (phys={total_dec_steps*action_repeat}) upd={total_updates} "
        f"wall={train_wall_s:.1f}s steady={steady_ms:.2f}ms/upd | "
        f"ID={final_eval['ID_U0_5']['mean_return']:.1f}±{final_eval['ID_U0_5']['std_return']:.1f} | "
        f"OOS_d8={final_eval['OOS_d8']['mean_return']:.1f}±{final_eval['OOS_d8']['std_return']:.1f} | "
        f"OOS_d10={final_eval['OOS_d10']['mean_return']:.1f}±{final_eval['OOS_d10']['std_return']:.1f} | "
        f"OOS_U10={final_eval['OOS_U0_10']['mean_return']:.1f}±{final_eval['OOS_U0_10']['std_return']:.1f} | "
        f"dep_err={dep_err:.2f} overest={overest:+.1f}% nf={total_nonfinite}",
        flush=True,
    )
    del agent, buf
    torch.cuda.empty_cache()

    return {
        "arm_config": arm_cfg,
        "decision_steps": total_dec_steps,
        "physics_steps": total_dec_steps * action_repeat,
        "total_updates": total_updates,
        "total_nonfinite_grads": total_nonfinite,
        "compile_warmup_s": compile_s,
        "steady_ms_per_update": steady_ms,
        "peak_vram_mib": peak_mib,
        "train_wall_s": round(train_wall_s, 3),
        "equal_step_eval": final_eval,
        "equal_wall_eval": equal_wall_eval,
        "checkpoints": checkpoints,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="AR109-08 HalfCheetah-v4 AR=2 TR=256 Strict-FP32 4-Arm Crucible")
    parser.add_argument("--r2dreamer-dir", type=str, default="/root/qll/ar-exp/AR109-08/r2dreamer")
    parser.add_argument(
        "--out-json",
        type=str,
        default=str(THIS_DIR / "results" / "phase00_gate03_halfcheetah_ar2_tr256.json"),
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--action-repeat", type=int, default=2)
    parser.add_argument("--decision-steps", type=int, default=50000)
    parser.add_argument("--prefill-steps", type=int, default=1000)
    parser.add_argument("--train-ratio", type=float, default=256.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--mid-eval-step", type=int, default=25000)
    parser.add_argument("--steelman1-health-floor", type=float, default=1200.0)
    parser.add_argument("--max-ms-per-upd-gate", type=float, default=45.0)
    parser.add_argument("--prior-option1-gpuh", type=float, default=0.25129)
    parser.add_argument("--round-cap-gpuh", type=float, default=0.50)
    args = parser.parse_args()

    t_all = time.perf_counter()
    fp32_info = tier1_harness.enforce_strict_fp32(seed=args.seed, deterministic=True)
    r2_mods = load_r2dreamer_strict_fp32(args.r2dreamer_dir)

    env_id = "HalfCheetah-v4"
    d_max_train = 5
    alpha = 0.3
    max_decision_steps = 1000 // args.action_repeat
    num_envs = 16
    mid_eval_seeds = [args.seed * 100 + i for i in range(4)]
    final_eval_seeds = [args.seed * 100 + i for i in range(16)]
    eval_regimes: list[tuple[str, int, int | None]] = [
        ("ID_U0_5", 5, None),
        ("OOS_d8", 8, 8),
        ("OOS_d10", 10, 10),
        ("OOS_U0_10", 10, None),
    ]

    # Mandatory zero t=0 leakage verification on action_repeat=2 HalfCheetah-v4
    e0 = BatchFIFODelayedActionRepeatEnv(
        num_envs=2, env_id=env_id, action_repeat=args.action_repeat, d_max=0, action_noise_alpha=0.0,
        stochastic_mode="sticky", max_decision_steps=max_decision_steps, seed=args.seed,
    )
    e1 = BatchFIFODelayedActionRepeatEnv(
        num_envs=2, env_id=env_id, action_repeat=args.action_repeat, d_max=5, action_noise_alpha=alpha,
        stochastic_mode="sticky", max_decision_steps=max_decision_steps, seed=args.seed,
    )
    e2 = BatchFIFODelayedActionRepeatEnv(
        num_envs=2, env_id=env_id, action_repeat=args.action_repeat, d_max=10, action_noise_alpha=alpha,
        stochastic_mode="sticky", max_decision_steps=max_decision_steps, seed=args.seed,
    )
    t0_receipt = tier1_harness.assert_zero_t0_leakage(
        {
            "undelayed_d0": e0.reset_all(seeds=[args.seed, args.seed + 1])[0]["delayed_obs"],
            "fifo_d5_sticky03_ar2": e1.reset_all(seeds=[args.seed, args.seed + 1])[0]["delayed_obs"],
            "fifo_d10_sticky03_ar2": e2.reset_all(seeds=[args.seed, args.seed + 1])[0]["delayed_obs"],
        },
        atol=1e-6,
        window_name="HalfCheetah_v4_AR2_Gate03_t0",
    )
    e0.close()
    e1.close()
    e2.close()

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arms_out: dict[str, Any] = {}
    # Leader-specified order: Arm 1 Steelman-1 health gate -> Arm 2 ShiftReg-RB -> Arm 3 Steelman-2 -> Arm 4 Veto1d
    arm_order = (
        "Steelman1_B0_JointCritic_Repval",
        "ShiftReg_ExpectedPrior_1Lane",
        "Steelman2_Latent_Action_Queue",
        "Veto1d_TwoTrack_OpenLoop",
    )
    t_wall_ref: float | None = None
    early_stop_reason: str | None = None

    def _save_progress(verdict_str: str, verdict_details: dict[str, Any] | None = None) -> None:
        parity_rcpt = None
        if len(arms_out) >= 2:
            parity_rcpt = tier1_harness.assert_arm_parity({k: v["arm_config"] for k, v in arms_out.items()})

        comparisons: dict[str, Any] = {}
        wall_ratios: dict[str, float] = {}
        if "Steelman1_B0_JointCritic_Repval" in arms_out:
            s1_ms = float(arms_out["Steelman1_B0_JointCritic_Repval"]["steady_ms_per_update"])
            for k, v in arms_out.items():
                wall_ratios[k] = round(float(v["steady_ms_per_update"]) / max(s1_ms, 1e-6), 4)

        if "ShiftReg_ExpectedPrior_1Lane" in arms_out and not arms_out["ShiftReg_ExpectedPrior_1Lane"].get("speed_gate_failed"):
            sr_step = arms_out["ShiftReg_ExpectedPrior_1Lane"]["equal_step_eval"]
            sr_wall = arms_out["ShiftReg_ExpectedPrior_1Lane"]["equal_wall_eval"]["regimes"]
            for bname in ("Steelman1_B0_JointCritic_Repval", "Steelman2_Latent_Action_Queue", "Veto1d_TwoTrack_OpenLoop"):
                if bname not in arms_out or arms_out[bname].get("speed_gate_failed"):
                    continue
                b_step = arms_out[bname]["equal_step_eval"]
                b_wall = arms_out[bname]["equal_wall_eval"]["regimes"]
                comp_b: dict[str, Any] = {}
                for rname, _, _ in eval_regimes:
                    sr_s = float(sr_step[rname]["mean_return"])
                    bs_s = float(b_step[rname]["mean_return"])
                    sr_w = float(sr_wall[rname]["mean_return"])
                    bs_w = float(b_wall[rname]["mean_return"])
                    comp_b[rname] = {
                        "baseline_eq_step": bs_s,
                        "shiftreg_eq_step": sr_s,
                        "eq_step_delta": round(sr_s - bs_s, 3),
                        "eq_step_gain_pct": round(100.0 * (sr_s - bs_s) / max(abs(bs_s), 1e-6), 2),
                        "baseline_eq_wall": bs_w,
                        "shiftreg_eq_wall": sr_w,
                        "eq_wall_delta": round(sr_w - bs_w, 3),
                        "eq_wall_gain_pct": round(100.0 * (sr_w - bs_w) / max(abs(bs_w), 1e-6), 2),
                    }
                comparisons[bname] = comp_b

        wall_total_s = time.perf_counter() - t_all
        round_gpuh = wall_total_s / 3600.0
        opt1_cum_gpuh = float(args.prior_option1_gpuh) + round_gpuh
        payload = {
            "experiment_id": "AR109-08",
            "method": "ShiftReg_RB_ExpectedPrior_1Lane (Rao-Blackwellized Expected-Prior 1-Lane)",
            "stage": "phase00_gate03_halfcheetah_ar2_tr256",
            "r2dreamer_git_sha": _git_sha(Path(args.r2dreamer_dir)),
            "fp32_hardware_receipt": fp32_info,
            "strict_fp32_verified": {
                "default_dtype": str(torch.get_default_dtype()),
                "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
                "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
                "float32_matmul_precision": torch.get_float32_matmul_precision(),
                "bfloat16_autocast_disabled": True,
                "compile_mode": "reduce-overhead (full-step static-tensor strict-FP32 CUDA graph)",
            },
            "protocol": {
                "env_id": env_id,
                "seed": args.seed,
                "action_repeat": args.action_repeat,
                "max_decision_steps": max_decision_steps,
                "max_physics_steps": max_decision_steps * args.action_repeat,
                "train_delay_regime": "FIFO_U{0,5} (0-0.5s)",
                "eval_delay_regimes": ["ID_U0_5", "OOS_d8", "OOS_d10", "OOS_U0_10"],
                "action_noise_alpha": alpha,
                "stochastic_mode": "sticky (DA-Dreamer arXiv:2509.20869 Table 3)",
                "actor_grad": "reinforce (verbatim NM512/r2dreamer)",
                "optimizer": "FastForeachLaProp(lr=1e-4, betas=(0.9,0.999), eps=1e-20) + AGC(0.3)",
                "decision_steps": args.decision_steps,
                "physics_steps": args.decision_steps * args.action_repeat,
                "prefill_steps": args.prefill_steps,
                "train_ratio": args.train_ratio,
                "batch_size": 16,
                "seq_len": 32,
                "contiguous_suffix_k_starts": 16,
                "rep_loss": "dreamer",
                "repval_aligned_all_arms": 0.3,
                "mid_eval_decision_step": args.mid_eval_step,
                "mid_eval_episodes": len(mid_eval_seeds),
                "final_eval_episodes_per_regime": len(final_eval_seeds),
                "equal_wall_ref_s": round(t_wall_ref or 0.0, 3),
            },
            "tier1_zero_t0_leakage_receipt": t0_receipt,
            "arm_parity_receipt": parity_rcpt,
            "early_stop_reason": early_stop_reason,
            "step_wall_ratio_vs_steelman1": wall_ratios,
            "arms": arms_out,
            "shiftreg_comparisons": comparisons,
            "verdict_details": verdict_details,
            "gate03_verdict": verdict_str,
            "budget_accounting": {
                "prior_option1_gpuh": round(float(args.prior_option1_gpuh), 5),
                "round_wall_s": round(wall_total_s, 3),
                "round_gpuh": round(round_gpuh, 5),
                "round_cap_gpuh": float(args.round_cap_gpuh),
                "option1_cumulative_gpuh": round(opt1_cum_gpuh, 5),
                "option1_total_cap_gpuh": 0.75,
                "within_round_cap": bool(round_gpuh <= float(args.round_cap_gpuh)),
                "within_option1_total_cap": bool(opt1_cum_gpuh <= 0.75),
            },
        }
        tier1_harness.atomic_write_json_no_bom(out_path, payload)

    for arm in arm_order:
        print(
            f"\n=== [AR=2 TR=256 Gate 0.3] Running {arm} on {env_id} "
            f"(dec_steps={args.decision_steps}, phys={args.decision_steps*args.action_repeat}, tr={args.train_ratio}) ===",
            flush=True,
        )
        arms_out[arm] = train_ar2_arm(
            mode=arm,
            r2_mods=r2_mods,
            env_id=env_id,
            action_repeat=args.action_repeat,
            d_max_train=d_max_train,
            alpha=alpha,
            max_decision_steps=max_decision_steps,
            decision_steps=args.decision_steps,
            prefill_steps=args.prefill_steps,
            num_envs=num_envs,
            chunk_flush_len=64,
            train_ratio=args.train_ratio,
            batch_size=16,
            seq_len=32,
            k_starts=16,
            lr=args.lr,
            warmup=args.warmup,
            mid_eval_step=args.mid_eval_step,
            mid_eval_seeds=mid_eval_seeds,
            final_eval_seeds=final_eval_seeds,
            eval_regimes=eval_regimes,
            equal_wall_target_s=t_wall_ref,
            max_ms_per_upd_gate=args.max_ms_per_upd_gate,
            device=args.device,
            seed=args.seed,
        )
        if arms_out[arm].get("speed_gate_failed"):
            early_stop_reason = f"SPEED_GATE_FAILED_{arm}_{arms_out[arm]['steady_ms_per_update']}ms_gt_{args.max_ms_per_upd_gate}ms"
            print(f"[SPEED GATE TRIGGERED] {early_stop_reason}", flush=True)
            _save_progress("STOPPED_SPEED_GATE_FAILED")
            return

        if arm == "Steelman1_B0_JointCritic_Repval":
            t_wall_ref = float(arms_out[arm]["train_wall_s"])
            s1_id = float(arms_out[arm]["equal_step_eval"]["ID_U0_5"]["mean_return"])
            print(
                f"[STEP-1 HEALTH GATE] Steelman1 ID_U0_5 = {s1_id:.1f} (hard floor = {args.steelman1_health_floor:.1f})",
                flush=True,
            )
            if s1_id < args.steelman1_health_floor:
                early_stop_reason = f"STEELMAN1_HEALTH_GATE_FAILED_ID={s1_id:.1f}_lt_{args.steelman1_health_floor:.1f}"
                print(f"[HEALTH GATE TRIGGERED] {early_stop_reason} — halting without burning Arms 2-4!", flush=True)
                _save_progress("STOPPED_STEELMAN1_HEALTH_GATE")
                return
            print("[STEP-1 HEALTH GATE PASSED!] Proceeding seamlessly to Step 2 (Arms 2-4) on SAME exclusive GPU!", flush=True)

        _save_progress("IN_PROGRESS")

    # Binary Gate 0.3 Verdict per Leader Constraint #5
    s1_ms = float(arms_out["Steelman1_B0_JointCritic_Repval"]["steady_ms_per_update"])
    sr_ms = float(arms_out["ShiftReg_ExpectedPrior_1Lane"]["steady_ms_per_update"])
    wall_ratio_sr = sr_ms / max(s1_ms, 1e-6)
    wall_ok = wall_ratio_sr <= 1.15

    baselines = ("Steelman1_B0_JointCritic_Repval", "Steelman2_Latent_Action_Queue", "Veto1d_TwoTrack_OpenLoop")
    oos_names = ("OOS_d8", "OOS_d10", "OOS_U0_10")

    sr_step = arms_out["ShiftReg_ExpectedPrior_1Lane"]["equal_step_eval"]
    sr_wall = arms_out["ShiftReg_ExpectedPrior_1Lane"]["equal_wall_eval"]["regimes"]

    id_beats_all_step = all(
        float(sr_step["ID_U0_5"]["mean_return"]) > float(arms_out[b]["equal_step_eval"]["ID_U0_5"]["mean_return"])
        for b in baselines
    )
    id_beats_all_wall = all(
        float(sr_wall["ID_U0_5"]["mean_return"]) > float(arms_out[b]["equal_wall_eval"]["regimes"]["ID_U0_5"]["mean_return"])
        for b in baselines
    )
    oos_wins_step = sum(
        1
        for r in oos_names
        if all(float(sr_step[r]["mean_return"]) > float(arms_out[b]["equal_step_eval"][r]["mean_return"]) for b in baselines)
    )
    oos_wins_wall = sum(
        1
        for r in oos_names
        if all(float(sr_wall[r]["mean_return"]) > float(arms_out[b]["equal_wall_eval"]["regimes"][r]["mean_return"]) for b in baselines)
    )

    verdict_details = {
        "shiftreg_wall_ratio_vs_steelman1": round(wall_ratio_sr, 4),
        "wall_ratio_le_1p15": wall_ok,
        "id_beats_all_baselines_eq_step": id_beats_all_step,
        "id_beats_all_baselines_eq_wall": id_beats_all_wall,
        "oos_regimes_beating_all_baselines_eq_step": oos_wins_step,
        "oos_regimes_beating_all_baselines_eq_wall": oos_wins_wall,
    }
    passed = wall_ok and id_beats_all_step and id_beats_all_wall and (oos_wins_step >= 2) and (oos_wins_wall >= 2)
    final_verdict = "GO_STAGE0A" if passed else "STOP_FALSIFIED"
    _save_progress(final_verdict, verdict_details=verdict_details)
    print(f"\n=== [AR=2 TR=256 Gate 0.3 DONE] VERDICT={final_verdict} | details={verdict_details} ===", flush=True)


if __name__ == "__main__":
    main()
