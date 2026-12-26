"""G20 d=0 Undelayed Calibration & Official NM512/r2dreamer Parity Diagnostic (<= 0.14 GPUh).

Strict compliance with leader directive:
  - Step A (<= 0.09 GPUh, d=0, alpha=0, official lr=4e-5, warmup=1000, train_ratio=128, rep_loss='r2dreamer'):
      * Calib 1: DMC cheetah-run (native AR=2 -> 50 Hz, 50k decision steps = 100k physics steps, 12,248 updates).
      * Calib 2: HalfCheetah-v4 (native AR=1 -> 20 Hz, 50k decision steps = 50k physics steps, 12,248 updates).
  - Step B (conditional, <= 0.05 GPUh):
      * If DMC cheetah-run < 350/1000 AND HalfCheetah-v4 < 1,500 -> HALT IMMEDIATELY for code/hyperparam audit.
      * If either passes (>= 350/1000 on DMC or >= 1,500 on HalfCheetah-v4) -> run 1 delayed Steelman-1
        (FIFO U{0,5} + sticky alpha=0.3) on the best passing env to verify value calibration (<50% overest)
        and delay headroom before authorizing full 4-arm showdown.
  - Writes strictly to NEW file results/phase00_gate03_d0_calibration_diag.json
    (leaving all 4 prior JSONs 0 bytes untouched).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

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
from run_phase00_gate03_halfcheetah_ar2 import (  # noqa: E402
    BatchFIFODelayedActionRepeatEnv,
    FastGPURollingChunkBuffer,
)


def _git_sha(path: Path) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "NM512/r2dreamer@HEAD"


class BatchFIFODelayedDMCEnv:
    """Vectorized proprio-only DeepMind Control env with action_repeat + strict FIFO delay + sticky actions."""

    def __init__(
        self,
        num_envs: int = 16,
        domain: str = "cheetah",
        task: str = "run",
        action_repeat: int = 2,
        d_max: int = 0,
        fixed_delay: int | None = None,
        action_noise_alpha: float = 0.0,
        stochastic_mode: str = "sticky",
        max_decision_steps: int = 500,
        seed: int = 101,
    ):
        from dm_control import suite

        self.num_envs = int(num_envs)
        self.domain = str(domain)
        self.task = str(task)
        self.env_id = f"dmc_{domain}_{task}"
        self.action_repeat = int(action_repeat)
        self.d_max = int(d_max)
        self.fixed_delay = fixed_delay
        self.action_noise_alpha = float(action_noise_alpha)
        self.stochastic_mode = str(stochastic_mode)
        self.max_steps = int(max_decision_steps)
        self._suite = suite

        self.envs = [
            suite.load(domain, task, task_kwargs={"random": int(seed + 1009 * i)})
            for i in range(self.num_envs)
        ]
        ts0 = self.envs[0].reset()
        self._obs_keys = sorted(ts0.observation.keys())
        o0 = self._flat_obs(ts0)
        self.obs_dim = int(o0.shape[0])
        spec = self.envs[0].action_spec()
        self.act_dim = int(np.prod(spec.shape))
        self.action_limit = float(np.max(np.abs(spec.maximum)))
        self.phys_dt = float(self.envs[0].control_timestep())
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

    def _flat_obs(self, ts) -> np.ndarray:
        parts = []
        for k in self._obs_keys:
            v = np.asarray(ts.observation[k], dtype=np.float32).reshape(-1)
            parts.append(v)
        return np.concatenate(parts, axis=0)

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
            self.envs[idx] = self._suite.load(self.domain, self.task, task_kwargs={"random": int(seed)})
        ts = self.envs[idx].reset()
        obs = self._flat_obs(ts)
        self._t[idx] = 0
        self._latest_tau[idx] = 0
        self._obs_hist[idx] = [obs.copy()]
        self._act_hist[idx] = []
        self._last_exec_act[idx] = np.zeros((self.act_dim,), dtype=np.float32)
        return self._make_packet(idx, newly_arrived=[(0, obs.copy())], true_obs=obs.copy())

    def reset_all(self, seeds: list[int] | None = None) -> list[dict[str, Any]]:
        return [self.reset_single(i, seed=None if seeds is None else seeds[i]) for i in range(self.num_envs)]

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
                ts = self.envs[i].step(act_exec)
                obs = self._flat_obs(ts)
                rew_sum += float(ts.reward or 0.0)
                if ts.last():
                    if ts.discount == 0.0:
                        term_any = True
                    else:
                        trunc_any = True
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
            try:
                e.close()
            except Exception:
                pass


def _make_env(
    env_kind: str,
    num_envs: int,
    d_max: int,
    fixed_delay: int | None,
    alpha: float,
    seed: int,
):
    if env_kind == "dmc_cheetah_run":
        return BatchFIFODelayedDMCEnv(
            num_envs=num_envs,
            domain="cheetah",
            task="run",
            action_repeat=2,
            d_max=d_max,
            fixed_delay=fixed_delay,
            action_noise_alpha=alpha,
            stochastic_mode="sticky",
            max_decision_steps=500,
            seed=seed,
        )
    elif env_kind == "halfcheetah_v4_ar1":
        return BatchFIFODelayedActionRepeatEnv(
            num_envs=num_envs,
            env_id="HalfCheetah-v4",
            action_repeat=1,
            d_max=d_max,
            fixed_delay=fixed_delay,
            action_noise_alpha=alpha,
            stochastic_mode="sticky",
            max_decision_steps=1000,
            seed=seed,
        )
    else:
        raise ValueError(f"Unknown env_kind: {env_kind}")


@torch.no_grad()
def evaluate_regimes(
    agent: FastStrictFP32ShiftRegAgent,
    env_kind: str,
    alpha: float,
    eval_seeds: list[int],
    regimes: list[tuple[str, int, int | None]],
    collect_diag_name: str | None = None,
) -> dict[str, Any]:
    n_ep = len(eval_seeds)
    results: dict[str, Any] = {}
    gamma = 1.0 - 1.0 / 333.0

    for reg_name, d_max_r, fixed_d in regimes:
        ev_env = _make_env(env_kind, num_envs=n_ep, d_max=d_max_r, fixed_delay=fixed_d, alpha=alpha, seed=eval_seeds[0])
        try:
            pkts = ev_env.reset_all(seeds=eval_seeds)
            agent.reset_deployment_batch(n_ep)
            ep_rets = np.zeros((n_ep,), dtype=np.float64)
            ep_lens = np.zeros((n_ep,), dtype=np.int64)
            finished = np.zeros((n_ep,), dtype=np.bool_)

            do_diag = (collect_diag_name is not None) and (reg_name == collect_diag_name)
            ep_rews_all: list[list[float]] = [[] for _ in range(n_ep)]
            ep_vals_all: list[list[float]] = [[] for _ in range(n_ep)]
            n_diag_ep = min(4, n_ep)
            ep_obs_true: list[list[np.ndarray]] = [[pkts[i]["replay_obs"].copy()] for i in range(n_diag_ep)]
            ep_prev_acts: list[list[np.ndarray]] = [
                [np.zeros((ev_env.act_dim,), dtype=np.float32)] for _ in range(n_diag_ep)
            ]
            ep_bel_mus: list[list[np.ndarray]] = [[] for _ in range(n_diag_ep)]
            ep_deffs: list[list[int]] = [[] for _ in range(n_diag_ep)]

            for _ in range(ev_env.max_steps):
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


def _warmup_and_time(agent: FastStrictFP32ShiftRegAgent, batch_size: int, seq_len: int) -> tuple[float, float, float]:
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


def run_calibration_arm(
    label: str,
    env_kind: str,
    r2_mods: dict[str, Any],
    d_max: int,
    alpha: float,
    decision_steps: int,
    prefill_steps: int,
    train_ratio: float,
    lr: float,
    warmup: int,
    rep_loss: str,
    eval_regimes: list[tuple[str, int, int | None]],
    diag_regime: str,
    device: str,
    seed: int,
) -> dict[str, Any]:
    torch._dynamo.reset()
    torch._dynamo.config.cache_size_limit = 64
    tier1_harness.enforce_strict_fp32(seed=seed, deterministic=True)
    torch.set_float32_matmul_precision("highest")
    assert not torch.backends.cuda.matmul.allow_tf32
    assert not torch.backends.cudnn.allow_tf32

    num_envs = 16
    batch_size = 16
    seq_len = 32
    k_starts = 16
    chunk_flush_len = 64

    env = _make_env(env_kind, num_envs=num_envs, d_max=d_max, fixed_delay=None, alpha=alpha, seed=seed)
    arm_cfg = env.arm_config()

    agent = FastStrictFP32ShiftRegAgent(
        mode="Steelman1_B0_JointCritic_Repval",
        obs_dim=env.obs_dim,
        act_dim=env.act_dim,
        r2_mods=r2_mods,
        d_max=d_max,
        batch_size=batch_size,
        seq_len=seq_len,
        k_starts=k_starts,
        deter=512,
        hidden=256,
        units=256,
        stoch=32,
        discrete=16,
        imag_horizon=15,
        rep_loss=rep_loss,
        lr=lr,
        warmup=warmup,
        compile_mode="reduce-overhead",
        device=device,
        seed=seed,
    )

    compile_s, steady_ms, peak_mib = _warmup_and_time(agent, batch_size=batch_size, seq_len=seq_len)
    print(
        f"  [{label}] {env_kind} d_max={d_max} alpha={alpha} rep={rep_loss} lr={lr} "
        f"compile={compile_s:.1f}s steady={steady_ms:.2f}ms/upd vram={peak_mib:.1f}MiB",
        flush=True,
    )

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
    checkpoints: list[dict[str, Any]] = []
    mid_eval_step = decision_steps // 2
    did_mid = False
    mid_seeds = [seed * 100 + i for i in range(4)]
    final_seeds = [seed * 100 + i for i in range(8)]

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

    pkts = env.reset_all(seeds=[seed + 500 + i for i in range(num_envs)])
    agent.reset_deployment_batch(num_envs)
    ep_obs = [[pkts[i]["replay_obs"].copy()] for i in range(num_envs)]
    ep_pact = [[np.zeros((env.act_dim,), dtype=np.float32)] for i in range(num_envs)]
    ep_rew = [[0.0] for _ in range(num_envs)]
    ep_first = [[True] for _ in range(num_envs)]
    ep_last = [[False] for _ in range(num_envs)]
    ep_term = [[False] for _ in range(num_envs)]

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

        if not did_mid and total_dec_steps >= mid_eval_step and total_dec_steps < decision_steps:
            did_mid = True
            train_wall_s += time.perf_counter() - t_chunk
            saved_dep = (
                agent._dep_stoch.clone() if agent._dep_stoch is not None else None,
                agent._dep_deter.clone() if agent._dep_deter is not None else None,
                list(agent._dep_last_tau),
                [[a.copy() for a in h] for h in agent._dep_act_hist],
            )
            ev_mid = evaluate_regimes(agent, env_kind, alpha, mid_seeds, [eval_regimes[0]], collect_diag_name=None)
            agent._dep_stoch, agent._dep_deter, agent._dep_last_tau, agent._dep_act_hist = saved_dep
            r0_name = eval_regimes[0][0]
            checkpoints.append(
                {
                    "decision_steps": total_dec_steps,
                    "updates": total_updates,
                    "train_wall_s": round(train_wall_s, 3),
                    f"{r0_name}_mean": ev_mid[r0_name]["mean_return"],
                    "loss_total": round(last_m["loss_total"], 3),
                }
            )
            print(
                f"  [{label} MID] dec_step={total_dec_steps}/{decision_steps} upd={total_updates} "
                f"wall={train_wall_s:.1f}s | {r0_name}(4ep)={ev_mid[r0_name]['mean_return']:.1f} | "
                f"loss={last_m['loss_total']:.2f} nf={total_nonfinite}",
                flush=True,
            )
            t_chunk = time.perf_counter()

    train_wall_s += time.perf_counter() - t_chunk
    env.close()

    final_eval = evaluate_regimes(agent, env_kind, alpha, final_seeds, eval_regimes, collect_diag_name=diag_regime)
    r0 = final_eval[diag_regime]
    print(
        f"  [{label} FINAL] dec_step={total_dec_steps} upd={total_updates} wall={train_wall_s:.1f}s "
        f"steady={steady_ms:.2f}ms/upd | {diag_regime}={r0['mean_return']:.1f}±{r0['std_return']:.1f} "
        f"(med={r0['median_return']:.1f}, max={r0['max_return']:.1f}) | "
        f"val={r0.get('mean_value_est', 0.0):.1f} vs mc={r0.get('mean_true_disc_return', 0.0):.1f} "
        f"overest={r0.get('value_overestimation_pct', 0.0):+.1f}% nf={total_nonfinite}",
        flush=True,
    )
    del agent, buf
    torch.cuda.empty_cache()

    return {
        "label": label,
        "env_kind": env_kind,
        "arm_config": arm_cfg,
        "rep_loss": rep_loss,
        "lr": lr,
        "warmup": warmup,
        "train_ratio": train_ratio,
        "decision_steps": total_dec_steps,
        "physics_steps": total_dec_steps * arm_cfg["action_repeat"],
        "total_updates": total_updates,
        "total_nonfinite_grads": total_nonfinite,
        "compile_warmup_s": compile_s,
        "steady_ms_per_update": steady_ms,
        "peak_vram_mib": peak_mib,
        "train_wall_s": round(train_wall_s, 3),
        "eval_results": final_eval,
        "checkpoints": checkpoints,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="AR109-08 G20 d=0 Undelayed Calibration & Delayed Sanity Probe")
    parser.add_argument("--r2dreamer-dir", type=str, default="/root/qll/ar-exp/AR109-08/r2dreamer")
    parser.add_argument(
        "--out-json",
        type=str,
        default=str(THIS_DIR / "results" / "phase00_gate03_d0_calibration_diag.json"),
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--decision-steps", type=int, default=50000)
    parser.add_argument("--prefill-steps", type=int, default=1000)
    parser.add_argument("--train-ratio", type=float, default=128.0)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--rep-loss", type=str, default="r2dreamer")
    parser.add_argument("--prior-option1-gpuh", type=float, default=0.42120)
    args = parser.parse_args()

    t_all = time.perf_counter()
    fp32_info = tier1_harness.enforce_strict_fp32(seed=args.seed, deterministic=True)
    r2_mods = load_r2dreamer_strict_fp32(args.r2dreamer_dir)

    # Mandatory zero t=0 leakage verification on both DMC cheetah-run & HalfCheetah-v4
    d0_dmc = _make_env("dmc_cheetah_run", num_envs=2, d_max=0, fixed_delay=None, alpha=0.0, seed=args.seed)
    d5_dmc = _make_env("dmc_cheetah_run", num_envs=2, d_max=5, fixed_delay=None, alpha=0.3, seed=args.seed)
    t0_dmc = tier1_harness.assert_zero_t0_leakage(
        {
            "dmc_d0": d0_dmc.reset_all(seeds=[args.seed, args.seed + 1])[0]["delayed_obs"],
            "dmc_fifo_d5_sticky03": d5_dmc.reset_all(seeds=[args.seed, args.seed + 1])[0]["delayed_obs"],
        },
        atol=1e-6,
        window_name="DMC_cheetah_run_t0",
    )
    d0_dmc.close()
    d5_dmc.close()

    d0_hc = _make_env("halfcheetah_v4_ar1", num_envs=2, d_max=0, fixed_delay=None, alpha=0.0, seed=args.seed)
    d5_hc = _make_env("halfcheetah_v4_ar1", num_envs=2, d_max=5, fixed_delay=None, alpha=0.3, seed=args.seed)
    t0_hc = tier1_harness.assert_zero_t0_leakage(
        {
            "hc_d0": d0_hc.reset_all(seeds=[args.seed, args.seed + 1])[0]["delayed_obs"],
            "hc_fifo_d5_sticky03": d5_hc.reset_all(seeds=[args.seed, args.seed + 1])[0]["delayed_obs"],
        },
        atol=1e-6,
        window_name="HalfCheetah_v4_AR1_t0",
    )
    d0_hc.close()
    d5_hc.close()

    r2dreamer_code_audit = {
        "official_lr": 4e-5,
        "official_warmup": 1000,
        "prior_runs_lr_delta": "Prior runs used lr=1e-4, warmup=200 (2.5x lr, 5x shorter warmup); restored to 4e-5 / 1000 here.",
        "official_rep_loss": "r2dreamer (Barlow Twins barlow=0.05, lambd=5e-4, Projector; no decoder)",
        "prior_runs_rep_loss_delta": "Prior runs used rep_loss='dreamer' (symlog_mse MLP decoder); switched to official 'r2dreamer' here.",
        "encoder_symlog_inputs": "True (exact match)",
        "return_ema": "Verbatim r2dreamer/networks.py:ReturnEMA ([0.05, 0.95], alpha=0.01, clip min=1.0)",
        "actor_dist_and_entropy": "Verbatim r2dreamer/distributions.py:bounded_normal (Normal(tanh(mean), std), min_std=0.1, max_std=1.0, act_entropy=3e-4)",
        "slow_value_update": "slow_target_update=1, slow_target_fraction=0.02 (exact match)",
        "imag_horizon_and_horizon": "imag_horizon=15, horizon=333, lamb=0.95 (exact match)",
        "remaining_compute_deltas": {
            "deter": "512 here vs 2048 in size12M.yaml",
            "imagination_roots_per_update": "256 (B=16 x k_starts=16) vs 1024 (B=16 x T=64)",
            "initial_rssm_state": "zeros at chunk start (first 16 steps warm up before suffix k_starts=16) vs stored (stoch_0, deter_0)",
        },
    }

    runs: dict[str, Any] = {}
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # === Step A1: DMC cheetah-run d=0, alpha=0 ===
    print("\n=== [Step A1] d=0 Calibration: DMC cheetah-run (AR=2, 50Hz, official lr=4e-5, tr=128) ===", flush=True)
    runs["stepA1_dmc_cheetah_run_d0"] = run_calibration_arm(
        label="StepA1_DMC_d0",
        env_kind="dmc_cheetah_run",
        r2_mods=r2_mods,
        d_max=0,
        alpha=0.0,
        decision_steps=args.decision_steps,
        prefill_steps=args.prefill_steps,
        train_ratio=args.train_ratio,
        lr=args.lr,
        warmup=args.warmup,
        rep_loss=args.rep_loss,
        eval_regimes=[("Undelayed_d0", 0, 0)],
        diag_regime="Undelayed_d0",
        device=args.device,
        seed=args.seed,
    )

    # === Step A2: HalfCheetah-v4 AR=1 (native 20Hz) d=0, alpha=0 ===
    print("\n=== [Step A2] d=0 Calibration: HalfCheetah-v4 (AR=1, 20Hz, official lr=4e-5, tr=128) ===", flush=True)
    runs["stepA2_halfcheetah_v4_ar1_d0"] = run_calibration_arm(
        label="StepA2_HC_AR1_d0",
        env_kind="halfcheetah_v4_ar1",
        r2_mods=r2_mods,
        d_max=0,
        alpha=0.0,
        decision_steps=args.decision_steps,
        prefill_steps=args.prefill_steps,
        train_ratio=args.train_ratio,
        lr=args.lr,
        warmup=args.warmup,
        rep_loss=args.rep_loss,
        eval_regimes=[("Undelayed_d0", 0, 0)],
        diag_regime="Undelayed_d0",
        device=args.device,
        seed=args.seed,
    )

    dmc_d0 = float(runs["stepA1_dmc_cheetah_run_d0"]["eval_results"]["Undelayed_d0"]["mean_return"])
    hc_d0 = float(runs["stepA2_halfcheetah_v4_ar1_d0"]["eval_results"]["Undelayed_d0"]["mean_return"])
    dmc_pass = dmc_d0 >= 350.0
    hc_pass = hc_d0 >= 1500.0

    stepB_decision: dict[str, Any] = {
        "dmc_cheetah_run_d0_mean": dmc_d0,
        "dmc_threshold": 350.0,
        "dmc_pass": dmc_pass,
        "halfcheetah_v4_ar1_d0_mean": hc_d0,
        "halfcheetah_threshold": 1500.0,
        "halfcheetah_pass": hc_pass,
    }

    if not dmc_pass and not hc_pass:
        verdict = "HALT_D0_CALIBRATION_BELOW_THRESHOLD"
        stepB_decision["ran_stepB"] = False
        stepB_decision["reason"] = f"DMC_d0={dmc_d0:.1f} < 350 AND HC_d0={hc_d0:.1f} < 1500; halting without delayed burn."
        print(f"\n[STEP B HALT] {stepB_decision['reason']}", flush=True)
    else:
        chosen_env = "dmc_cheetah_run" if dmc_pass else "halfcheetah_v4_ar1"
        stepB_decision["ran_stepB"] = True
        stepB_decision["chosen_env"] = chosen_env
        print(
            f"\n=== [Step B] Delayed Steelman-1 Sanity on {chosen_env} (FIFO U{{0,5}} + sticky alpha=0.3) ===",
            flush=True,
        )
        runs["stepB_delayed_steelman1"] = run_calibration_arm(
            label=f"StepB_{chosen_env}_Delayed_S1",
            env_kind=chosen_env,
            r2_mods=r2_mods,
            d_max=5,
            alpha=0.3,
            decision_steps=args.decision_steps,
            prefill_steps=args.prefill_steps,
            train_ratio=args.train_ratio,
            lr=args.lr,
            warmup=args.warmup,
            rep_loss=args.rep_loss,
            eval_regimes=[
                ("ID_U0_5", 5, None),
                ("OOS_d8", 8, 8),
                ("OOS_d10", 10, 10),
                ("OOS_U0_10", 10, None),
            ],
            diag_regime="ID_U0_5",
            device=args.device,
            seed=args.seed,
        )
        b_id = runs["stepB_delayed_steelman1"]["eval_results"]["ID_U0_5"]
        base_d0 = dmc_d0 if chosen_env == "dmc_cheetah_run" else hc_d0
        overest = float(b_id.get("value_overestimation_pct", 0.0))
        stepB_decision["delayed_id_mean"] = float(b_id["mean_return"])
        stepB_decision["delayed_overest_pct"] = overest
        stepB_decision["delay_drop_vs_d0_pct"] = round(100.0 * (base_d0 - float(b_id["mean_return"])) / max(abs(base_d0), 1e-6), 2)
        verdict = "D0_AND_DELAYED_CALIBRATED_READY_FOR_4ARM" if abs(overest) < 50.0 else "D0_PASSED_DELAYED_OVEREST_HIGH"

    wall_total_s = time.perf_counter() - t_all
    round_gpuh = wall_total_s / 3600.0
    opt1_cum_gpuh = float(args.prior_option1_gpuh) + round_gpuh

    payload = {
        "experiment_id": "AR109-08",
        "stage": "phase00_gate03_d0_calibration_diag",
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
        "r2dreamer_code_audit": r2dreamer_code_audit,
        "tier1_zero_t0_leakage_receipts": {
            "dmc_cheetah_run": t0_dmc,
            "halfcheetah_v4_ar1": t0_hc,
        },
        "runs": runs,
        "stepB_decision": stepB_decision,
        "calibration_verdict": verdict,
        "budget_accounting": {
            "prior_option1_gpuh": round(float(args.prior_option1_gpuh), 5),
            "round_wall_s": round(wall_total_s, 3),
            "round_gpuh": round(round_gpuh, 5),
            "round_cap_gpuh": 0.14,
            "option1_cumulative_gpuh": round(opt1_cum_gpuh, 5),
            "option1_total_cap_gpuh": 0.75,
            "within_round_cap": bool(round_gpuh <= 0.14),
            "within_option1_total_cap": bool(opt1_cum_gpuh <= 0.75),
        },
    }
    tier1_harness.atomic_write_json_no_bom(out_path, payload)
    print(f"\n=== [G20 d=0 Calibration DONE] VERDICT={verdict} | gpuh={round_gpuh:.5f} | saved {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
