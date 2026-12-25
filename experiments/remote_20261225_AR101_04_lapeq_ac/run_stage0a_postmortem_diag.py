"""AR101-04 Causal Root-Cause Diagnostic for LapEq-AC Collapse on Stage-0a Dense SAC LQR.

Isolates the exact mathematical failure mechanism of LapEq-AC on Dense 6-Task 10^5x LQR (SAC, seed=101):
1. lapeq_lam20: 5x stronger JS weight (lambda_tr=20.0)
2. lapeq_lam100: 25x stronger JS weight (lambda_tr=100.0)
3. lapeq_zero_mu: set mu(s) === 0 (tests if (mu(s') - mu(s))/S(s) phantom shaping drives divergence)
4. lapeq_const_edge_pair: force mu_sp = mu_s, S_sp = S_s inside Bellman target (isolates edge mismatch)
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from lapeq_core import AgentConfig, EpisodicReplayBuffer, UnifiedActorCritic, enforce_fp32
from lqr_bank import DEFAULT_SCALES, SHIFT_SCHEDULES, HeterogeneousLQRBank
from run_stage0a_lqr import atomic_write_json, collect_episodes_to_buffer, set_seed


def run_diag_variant(
    name: str,
    device: torch.device,
    lambda_tr: float = 4.0,
    zero_mu: bool = False,
    const_edge: bool = False,
    total_updates: int = 4000,
    seed: int = 101,
) -> Dict[str, Any]:
    set_seed(seed)
    bank = HeterogeneousLQRBank(
        scales=DEFAULT_SCALES, shifts=SHIFT_SCHEDULES["matched"], gamma=0.95, horizon=50,
        shift_mode="return_equiv", reward_mode="dense",
    )
    cfg = AgentConfig(algo="sac", arm="lapeq_ac", obs_dim=12, act_dim=6, num_tasks=6, gamma=0.95, lambda_tr=lambda_tr)
    agent = UnifiedActorCritic(cfg, device)
    buf = EpisodicReplayBuffer(capacity=100_000, obs_dim=12, act_dim=6, device=device)
    rng = np.random.RandomState(seed)

    # Monkey-patch sensor decode_ema_pair cleanly for diagnostic isolation
    orig_decode_pair = agent.sensor.decode_ema_pair

    def patched_decode_pair(obs_n: torch.Tensor, next_obs_n: torch.Tensor):
        mu_s, S_s, mu_sp, S_sp = orig_decode_pair(obs_n, next_obs_n)
        if zero_mu:
            mu_s = torch.zeros_like(mu_s)
            mu_sp = torch.zeros_like(mu_sp)
        if const_edge:
            mu_sp = mu_s
            S_sp = S_s
        return mu_s, S_s, mu_sp, S_sp

    agent.sensor.decode_ema_pair = patched_decode_pair  # type: ignore[method-assign]

    collect_episodes_to_buffer(bank, agent, buf, rng, n_rounds=4, random_policy=True)
    agent.warmup_sensor(buf, steps=250, batch_size=256)

    t0 = time.perf_counter()
    num_rounds = total_updates // bank.horizon
    for _ in range(num_rounds):
        collect_episodes_to_buffer(bank, agent, buf, rng, n_rounds=1, random_policy=False)
        for _ in range(bank.horizon):
            agent.update(buf, batch_size=256)

    # Restore for true sensor evaluation
    agent.sensor.decode_ema_pair = orig_decode_pair  # type: ignore[method-assign]
    ev = bank.evaluate_policy(agent, eval_seed=7777, episodes_per_task=30)
    res = {
        "variant": name,
        "lambda_tr": lambda_tr,
        "zero_mu": zero_mu,
        "const_edge": const_edge,
        "wall_s": round(time.perf_counter() - t0, 2),
        "mean_opt": round(ev["mean_opt"], 4),
        "low_scale_opt": round(ev["low_scale_opt"], 4),
        "high_scale_opt": round(ev["high_scale_opt"], 4),
        "per_task_opt": [round(x, 4) for x in ev["per_task_opt"]],
        "r2_log_scale": ev["r2_log_scale"],
        "edge_abs_log_ratio_p95": ev["edge_abs_log_ratio_p95"],
        "edge_gamma_ratio_max": ev["edge_gamma_ratio_max"],
        "edge_sq_ratio_mean": ev["edge_sq_ratio_mean"],
    }
    print(
        f"  [DIAG {name:22s}] opt={res['mean_opt']:8.4f} low={res['low_scale_opt']:8.4f} "
        f"high={res['high_scale_opt']:8.4f} p95_log={res['edge_abs_log_ratio_p95']:.4f} "
        f"edge_max={res['edge_gamma_ratio_max']:.4f} R2={res['r2_log_scale']:.4f}",
        flush=True,
    )
    return res


def main() -> None:
    enforce_fp32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_file = Path("/home/dengke/qll/ar-exp/AR101-04/results/stage0a_postmortem_diag.json")
    variants = [
        ("lapeq_lam20", 20.0, False, False),
        ("lapeq_lam100", 100.0, False, False),
        ("lapeq_zero_mu_lam4", 4.0, True, False),
        ("lapeq_const_edge_lam4", 4.0, False, True),
        ("lapeq_const_edge_lam20", 20.0, False, True),
    ]
    out = {"experiment": "AR101-04_stage0a_postmortem_causal_diag", "results": []}
    for name, lam, zmu, cedge in variants:
        out["results"].append(run_diag_variant(name, device, lambda_tr=lam, zero_mu=zmu, const_edge=cedge))
        atomic_write_json(out_file, out)
    print(f"[DONE] Saved postmortem diag to {out_file}", flush=True)


if __name__ == "__main__":
    main()
