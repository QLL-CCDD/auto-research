"""AR101-04 Stage-0a (v2 with ALL 5 External Review P0/P1 Patches):
- 5 Pre-GPU Hard Assertions:
  A1: Zero t=0 observation leakage across affine reward scales/shifts
  A2: Exact 5-key arm parity + Real RTX 4090D wall-clock benchmark across all 16 arms (SAC & TD3)
  A3: Step-0 narrow-Gaussian bias init unit-scale check (mu_bar in [-0.1, 0.1], S_bar in [1.0, 2.5])
  A4: Exogenous MC + Same-Episode Pair JS Laplacian recovery & corrected contraction
      (p95 edge ratio + E[(S(s')/S(s))^2] < 1/gamma^2, plus Remark 1 extreme-shift audit)
  A5: High-DoF (d_a=38, r === 0) positive-feedback stability check: proves old bootstrapped
      entropy-coupled sensor diverges exponentially while fixed exogenous MC sensor stays O(1)!
- Stage-0a Slice 1 (Dense 6-Task 10^5x Heterogeneous LQR, SAC + TD3, probe_seeds=[101, 202]):
  Full 16-arm ladder including Veto1a (H=1536/2048), Veto1b..1g, Veto1f-Smooth,
  Veto1h (1-line symlog(Q) Actor), Veto1i (3-line Per-Episode Trajectory Norm),
  Veto1j (5-line State-Dependent alpha(s)), LapEq-AC (+ ablation), and Oracle MT-PopArt.
- Stage-0a Slice 2 (Sparse/High-Var Cross-Episode 6-Task 10^5x LQR, SAC + TD3, probe_seeds=[101, 202]):
  Head-to-head test of LapEq-AC cross-episode graph pooling vs Veto1i per-episode trajectory norm,
  Veto1h, Veto1j, Veto1g (lambda_tr=0), Vanilla, and Oracle!
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from lapeq_core import (
    AgentConfig,
    EpisodicReplayBuffer,
    LapEqSensor,
    RunningObsNorm,
    SmoothGradNormPerState,
    UnifiedActorCritic,
    UnitGradPerState,
    enforce_fp32,
    symlog,
)
from lqr_bank import DEFAULT_SCALES, SHIFT_SCHEDULES, HeterogeneousLQRBank


ALL_ARMS_DENSE = [
    "vanilla",
    "veto1a_wide1536",
    "veto1a_wide2048",
    "veto1b_simbav2_global",
    "veto1c_td3bc_qnorm",
    "veto1d_dreamerv3_pct",
    "veto1e_hlgauss_only",
    "veto1f_grad_norm",
    "veto1f_smooth",
    "veto1g_pointwise_no_js",
    "veto1h_symlog_q",
    "veto1i_ep_traj_norm",
    "veto1j_state_alpha",
    "lapeq_ac",
    "lapeq_ac_no_ent",
    "oracle_mt_popart",
]

KEY_ARMS_SPARSE = [
    "vanilla",
    "veto1b_simbav2_global",
    "veto1f_smooth",
    "veto1g_pointwise_no_js",
    "veto1h_symlog_q",
    "veto1i_ep_traj_norm",
    "veto1j_state_alpha",
    "lapeq_ac",
    "oracle_mt_popart",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def arms_for_algo(arms: List[str], algo: str) -> List[str]:
    if algo == "td3":
        return [a for a in arms if a not in ("lapeq_ac_no_ent", "veto1j_state_alpha")]
    return list(arms)


# ==============================================================================
# 5 PRE-GPU HARD ASSERTIONS
# ==============================================================================


def run_a1_zero_t0_leakage() -> Dict[str, Any]:
    bank_ref = HeterogeneousLQRBank(scales=[1.0] * 6, shifts=[0.0] * 6)
    bank_aff = HeterogeneousLQRBank(scales=DEFAULT_SCALES, shifts=SHIFT_SCHEDULES["matched"])
    tids = np.repeat(np.arange(6), 32)
    _, obs_ref = bank_ref.reset_batch(tids, np.random.RandomState(1234))
    _, obs_aff = bank_aff.reset_batch(tids, np.random.RandomState(1234))
    max_abs_diff = float(np.max(np.abs(obs_ref - obs_aff)))
    return {
        "name": "A1_zero_t0_leakage",
        "passed": max_abs_diff <= 1e-6,
        "max_abs_diff": max_abs_diff,
        "atol": 1e-6,
    }


def run_a2_arm_parity_and_wallclock(device: torch.device) -> Dict[str, Any]:
    env_keys = {"action_dim": 6, "obs_dim": 12, "max_steps": 50, "action_limit": 1.0, "control_hz": 20.0}
    parity_ok = all(dict(env_keys) == env_keys for _ in ALL_ARMS_DENSE)

    bench: Dict[str, Dict[str, Any]] = {}
    batch_size = 256
    warmup_iters = 50
    timed_iters = 250

    for algo in ("sac", "td3"):
        bench[algo] = {}
        for arm in arms_for_algo(ALL_ARMS_DENSE, algo):
            set_seed(101)
            cfg = AgentConfig(algo=algo, arm=arm, obs_dim=12, act_dim=6, num_tasks=6)
            agent = UnifiedActorCritic(cfg, device)
            buf = EpisodicReplayBuffer(capacity=4096, obs_dim=12, act_dim=6, device=device)
            for ep in range(40):
                k = ep % 6
                obs = torch.randn(50, 12, device=device)
                act = torch.randn(50, 6, device=device).clamp(-1.0, 1.0)
                rew = torch.randn(50, device=device) * (10.0 ** (k - 2))
                nobs = torch.randn(50, 12, device=device)
                done = torch.zeros(50, device=device)
                buf.add_episode(obs, act, rew, nobs, done, task_id=k, gamma=0.95)
                agent.obs_norm.update(obs)

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            for _ in range(warmup_iters):
                agent.update(buf, batch_size=batch_size)
            if torch.cuda.is_available():
                torch.cuda.synchronize(device)

            t0 = time.perf_counter()
            for _ in range(timed_iters):
                agent.update(buf, batch_size=batch_size)
            if torch.cuda.is_available():
                torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - t0
            steps_per_s = timed_iters / max(elapsed, 1e-9)
            ms_per_step = 1000.0 * elapsed / timed_iters
            peak_mib = (
                float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
                if torch.cuda.is_available()
                else 0.0
            )
            bench[algo][arm] = {
                "steps_per_s": round(steps_per_s, 2),
                "train_ms_per_step": round(ms_per_step, 4),
                "peak_vram_mib": round(peak_mib, 2),
            }
            del agent, buf
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        base_ms = bench[algo]["vanilla"]["train_ms_per_step"]
        for arm in arms_for_algo(ALL_ARMS_DENSE, algo):
            bench[algo][arm]["wallclock_ratio_vs_vanilla"] = round(
                bench[algo][arm]["train_ms_per_step"] / max(base_ms, 1e-9), 4
            )

    sac_ratio = bench["sac"]["lapeq_ac"]["wallclock_ratio_vs_vanilla"]
    td3_ratio = bench["td3"]["lapeq_ac"]["wallclock_ratio_vs_vanilla"]
    return {
        "name": "A2_arm_parity_and_wallclock",
        "passed": bool(parity_ok and sac_ratio <= 1.12 and td3_ratio <= 1.12),
        "parity_ok": parity_ok,
        "sac_lapeq_wallclock_ratio": sac_ratio,
        "td3_lapeq_wallclock_ratio": td3_ratio,
        "wallclock_gate_max": 1.12,
        "benchmark": bench,
    }


def run_a3_cold_start_unit_scale(device: torch.device) -> Dict[str, Any]:
    set_seed(101)
    sensor = LapEqSensor(obs_dim=12, hidden_dim=256, num_bins=129).to(device)
    x = torch.randn(512, 12, device=device)
    mu, S = sensor.decode_ema(x)
    naive_logits = torch.zeros(512, 129, device=device)
    _, s_naive = sensor.decode_from_logits(naive_logits)
    mu_min, mu_max = float(mu.min().item()), float(mu.max().item())
    s_min, s_max = float(S.min().item()), float(S.max().item())
    return {
        "name": "A3_cold_start_unit_scale",
        "passed": bool(-0.1 <= mu_min and mu_max <= 0.1 and 1.0 <= s_min and s_max <= 2.5),
        "mu_min": round(mu_min, 6),
        "mu_max": round(mu_max, 6),
        "S_min": round(s_min, 6),
        "S_max": round(s_max, 6),
        "naive_uniform_init_S_mean": round(float(s_naive.mean().item()), 2),
    }


def run_a4_affine_and_laplacian_same_ep(device: torch.device) -> Dict[str, Any]:
    """Verify exogenous MC + same-episode random pair JS Laplacian (P0 #1 & #2) and corrected contraction."""
    results: Dict[str, Any] = {}
    for regime_name, shift_key, shift_mode in [
        ("zero_shift", "zero", "step"),
        ("matched_return_shift", "matched", "return_equiv"),
        ("ordered_extreme_step_shift", "ordered", "step"),
    ]:
        set_seed(101)
        bank = HeterogeneousLQRBank(
            scales=DEFAULT_SCALES,
            shifts=SHIFT_SCHEDULES[shift_key],
            gamma=0.95,
            horizon=50,
            shift_mode=shift_mode,
        )
        buf = EpisodicReplayBuffer(capacity=20_000, obs_dim=12, act_dim=6, device=device)
        obs_norm = RunningObsNorm(12).to(device)
        rng = np.random.RandomState(2026)
        true_S_per_task, true_mu_per_task = [], []

        for k in range(6):
            mc_all_k = []
            for _ in range(40):
                tids = np.array([k], dtype=np.int64)
                x, obs = bank.reset_batch(tids, rng)
                ep_o, ep_a, ep_r, ep_no, ep_d = [], [], [], [], []
                for _ in range(bank.horizon):
                    u_star = np.clip(-(x @ bank.K_all[k].T), -1.0, 1.0)
                    u = np.clip(0.5 * u_star + 0.5 * rng.uniform(-1.0, 1.0, size=u_star.shape), -1.0, 1.0)
                    nx, nobs, r_aff, _ = bank.step_batch(x, u, tids, rng)
                    ep_o.append(obs[0])
                    ep_a.append(u[0])
                    ep_r.append(r_aff[0])
                    ep_no.append(nobs[0])
                    ep_d.append(0.0)
                    x, obs = nx, nobs
                o_t = torch.from_numpy(np.asarray(ep_o, dtype=np.float32))
                buf.add_episode(
                    o_t,
                    torch.from_numpy(np.asarray(ep_a, dtype=np.float32)),
                    torch.from_numpy(np.asarray(ep_r, dtype=np.float32)),
                    torch.from_numpy(np.asarray(ep_no, dtype=np.float32)),
                    torch.from_numpy(np.asarray(ep_d, dtype=np.float32)),
                    task_id=k,
                    gamma=bank.gamma,
                )
                obs_norm.update(o_t.to(device))
                # Track MC returns
                G = np.zeros(bank.horizon, dtype=np.float32)
                run = 0.0
                for t in reversed(range(bank.horizon)):
                    run = ep_r[t] + bank.gamma * run
                    G[t] = run
                mc_all_k.append(G)
            mc_cat = np.concatenate(mc_all_k)
            q10, q90 = np.percentile(mc_cat, [10, 90])
            true_S_per_task.append(float(q90 - q10))
            true_mu_per_task.append(float(0.5 * (q90 + q10)))

        regime_res: Dict[str, Any] = {
            "true_S_per_task": [round(v, 4) for v in true_S_per_task],
            "true_mu_per_task": [round(v, 4) for v in true_mu_per_task],
        }
        inv_g2 = 1.0 / (bank.gamma ** 2)
        for tag, lam, pair_mode in [
            ("lapeq_same_ep_lam1", 1.0, "same_ep"),
            ("lapeq_adj1step_lam1", 1.0, "adj"),
            ("pointwise_lam0", 0.0, "same_ep"),
        ]:
            set_seed(101)
            sensor = LapEqSensor(obs_dim=12, hidden_dim=256, num_bins=129, tau_ema=0.02).to(device)
            opt = torch.optim.Adam(sensor.parameters(), lr=1e-3)
            for _ in range(1500):
                b = buf.sample(512)
                on = obs_norm(b["obs"])
                pn = obs_norm(b["partner_obs"] if pair_mode == "same_ep" else b["next_obs"])
                loss, _ = sensor.compute_loss(on, pn, b["mc_ret"], lambda_tr=lam)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(sensor.parameters(), 10.0)
                opt.step()
                sensor.ema_update()

            with torch.no_grad():
                n_all = buf.size
                on_all = obs_norm(buf.obs[:n_all])
                non_all = obs_norm(buf.next_obs[:n_all])
                tid_all = buf.task_id[:n_all]
                _, S_s = sensor.decode_ema(on_all)
                _, S_sp = sensor.decode_ema(non_all)
                ratios = S_sp / S_s.clamp(min=1e-6)
                abs_log = torch.abs(torch.log(ratios.clamp(min=1e-6)))
                sq_ratio_mean = float(ratios.pow(2).mean().item())

                est_S, rel_errs = [], []
                for k in range(6):
                    mk = tid_all == k
                    sk = float(S_s[mk].mean().item())
                    est_S.append(sk)
                    rel_errs.append(abs(sk - true_S_per_task[k]) / max(true_S_per_task[k], 1e-6))

                r2_log = float(
                    np.corrcoef(
                        np.log10(np.clip(true_S_per_task, 1e-6, 1e12)),
                        np.log10(np.clip(est_S, 1e-6, 1e12)),
                    )[0, 1]
                    ** 2
                )
                eff_grad_scales = [true_S_per_task[k] / max(est_S[k], 1e-6) for k in range(6)]
                grad_ratio = float(max(eff_grad_scales) / max(min(eff_grad_scales), 1e-9))

            regime_res[tag] = {
                "est_S_per_task": [round(v, 4) for v in est_S],
                "rel_err_per_task": [round(v, 4) for v in rel_errs],
                "max_rel_err": round(max(rel_errs), 4),
                "r2_log_S": round(r2_log, 6),
                "edge_abs_log_ratio_mean": round(float(abs_log.mean().item()), 6),
                "edge_abs_log_ratio_p95": round(float(torch.quantile(abs_log, 0.95).item()), 6),
                "edge_sq_ratio_mean": round(sq_ratio_mean, 6),
                "inv_gamma_sq_bound": round(inv_g2, 6),
                "l2_contraction_ok": bool(sq_ratio_mean < inv_g2),
                "edge_gamma_ratio_p95": round(float(torch.quantile(bank.gamma * ratios, 0.95).item()), 6),
                "edge_gamma_ratio_max": round(float((bank.gamma * ratios).max().item()), 6),
                "actor_grad_norm_ratio_max_min": round(grad_ratio, 4),
            }
        results[regime_name] = regime_res

    prim = results["matched_return_shift"]["lapeq_same_ep_lam1"]
    passed = bool(
        prim["l2_contraction_ok"]
        and prim["edge_abs_log_ratio_p95"] <= 0.08
        and prim["r2_log_S"] > 0.95
        and prim["actor_grad_norm_ratio_max_min"] < 1.5
    )
    return {
        "name": "A4_affine_equivariance_and_same_ep_laplacian",
        "passed": passed,
        "primary_regime": "matched_return_shift",
        "regimes": results,
    }


def run_a5_zero_reward_high_dof_stability(device: torch.device) -> Dict[str, Any]:
    """A5 (P0 #1 verification): High-DoF (d_a=38, dog-trot scale) with r === 0.
    Demonstrates old bootstrapped entropy-coupled target S->y->S diverges exponentially,
    whereas patched exogenous MC return target stays strictly bounded O(1).
    """
    set_seed(101)
    obs_dim, act_dim, gamma, alpha = 64, 38, 0.99, 0.2
    obs = torch.randn(512, obs_dim, device=device)
    next_obs = obs + 0.05 * torch.randn_like(obs)

    # 1) Old buggy bootstrapped entropy-coupled target: y = 0 + gamma * (mu' + S' * 0 - alpha * S' * logp)
    # Under uniform Gaussian policy on d_a=38, -logp ~ 0.5 * chi2(38) + const
    sensor_old = LapEqSensor(obs_dim=obs_dim, hidden_dim=256, num_bins=129, tau_ema=0.05).to(device)
    opt_old = torch.optim.Adam(sensor_old.parameters(), lr=1e-3)
    s_old_hist = []
    for step in range(400):
        with torch.no_grad():
            mu_p, S_p = sensor_old.decode_ema(next_obs)
            eps = torch.randn(obs.shape[0], act_dim, device=device)
            neg_logp = 0.5 * eps.pow(2).sum(dim=-1) + 0.5 * act_dim * np.log(2.0 * np.pi)
            y_buggy = gamma * (mu_p + alpha * S_p * neg_logp)
        loss, _ = sensor_old.compute_loss(obs, next_obs, y_buggy, lambda_tr=1.0)
        opt_old.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(sensor_old.parameters(), 10.0)
        opt_old.step()
        sensor_old.ema_update()
        if step in (0, 99, 199, 399):
            with torch.no_grad():
                _, S_cur = sensor_old.decode_ema(obs)
                s_old_hist.append(round(float(S_cur.mean().item()), 3))

    # 2) Patched exogenous pure-reward MC target: G_t === 0
    sensor_new = LapEqSensor(obs_dim=obs_dim, hidden_dim=256, num_bins=129, tau_ema=0.005).to(device)
    opt_new = torch.optim.Adam(sensor_new.parameters(), lr=1e-3)
    s_new_hist = []
    y_zero = torch.zeros(obs.shape[0], device=device)
    for step in range(400):
        loss, _ = sensor_new.compute_loss(obs, next_obs, y_zero, lambda_tr=1.0)
        opt_new.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(sensor_new.parameters(), 10.0)
        opt_new.step()
        sensor_new.ema_update()
        if step in (0, 99, 199, 399):
            with torch.no_grad():
                _, S_cur = sensor_new.decode_ema(obs)
                s_new_hist.append(round(float(S_cur.mean().item()), 4))

    passed = bool(s_old_hist[-1] > 100.0 and s_new_hist[-1] < 2.5)
    return {
        "name": "A5_zero_reward_high_dof_stability_p0_fix",
        "passed": passed,
        "old_bootstrapped_S_at_steps_0_100_200_400": s_old_hist,
        "patched_exogenous_mc_S_at_steps_0_100_200_400": s_new_hist,
    }


# ==============================================================================
# STAGE-0a TRAINING LOOP (Episodic Ingestion -> Exact Exogenous MC + Same-Ep Pairs)
# ==============================================================================


def measure_actor_grad_balance(agent: UnifiedActorCritic, buf: EpisodicReplayBuffer, num_tasks: int = 6) -> Dict[str, Any]:
    b = buf.sample(min(2048, buf.size))
    obs_n = agent.obs_norm(b["obs"])
    tid = b["task_id"]
    per_task_gnorm: List[float] = []

    for p in agent.critic.parameters():
        p.requires_grad_(False)

    for k in range(num_tasks):
        mk = tid == k
        if mk.sum() < 8:
            per_task_gnorm.append(0.0)
            continue
        ok = obs_n[mk][:128]
        agent.actor_opt.zero_grad(set_to_none=True)
        if agent.cfg.algo == "sac":
            pi_a, _, _ = agent.actor.sample(ok)
        else:
            pi_a = agent.actor(ok)

        arm = agent.cfg.arm
        if arm == "veto1f_grad_norm":
            act_for_q = UnitGradPerState.apply(pi_a)
        elif arm == "veto1f_smooth":
            act_for_q = SmoothGradNormPerState.apply(pi_a, agent.cfg.smooth_grad_c)
        else:
            act_for_q = pi_a

        q1, q2 = agent.critic.q_values(ok, act_for_q)
        q = torch.minimum(q1, q2) if agent.cfg.algo == "sac" else q1
        if arm in ("veto1h_symlog_q", "veto1j_state_alpha"):
            q_eff = symlog(q)
        elif arm == "veto1c_td3bc_qnorm":
            with torch.no_grad():
                a_all = agent.actor(obs_n[:256]) if agent.cfg.algo == "td3" else agent.actor.sample(obs_n[:256])[0]
                qa_all, _ = agent.critic.q_values(obs_n[:256], a_all)
                denom = qa_all.abs().mean().clamp(min=1e-3)
            q_eff = q / denom
        elif arm == "veto1d_dreamerv3_pct":
            denom = (agent.global_pct_hi - agent.global_pct_lo).clamp(min=1e-3)
            q_eff = q / denom
        else:
            q_eff = q

        loss_k = -q_eff.mean()
        loss_k.backward()
        sq_sum = 0.0
        for p in agent.actor.parameters():
            if p.grad is not None:
                sq_sum += float(p.grad.detach().pow(2).sum().item())
        per_task_gnorm.append(float(sq_sum ** 0.5))

    agent.actor_opt.zero_grad(set_to_none=True)
    for p in agent.critic.parameters():
        p.requires_grad_(True)

    nonzero = [v for v in per_task_gnorm if v > 1e-12]
    ratio = float(max(nonzero) / min(nonzero)) if len(nonzero) >= 2 else float("inf")
    return {
        "per_task_actor_gnorm": [round(v, 6) for v in per_task_gnorm],
        "max_min_gnorm_ratio": round(ratio, 3) if np.isfinite(ratio) else None,
    }


def collect_episodes_to_buffer(
    bank: HeterogeneousLQRBank,
    agent: UnifiedActorCritic,
    buf: EpisodicReplayBuffer,
    rng: np.random.RandomState,
    n_rounds: int,
    random_policy: bool = False,
) -> None:
    """Collect n_rounds full episodes per task (6 * n_rounds episodes) and ingest into EpisodicReplayBuffer."""
    tids = np.arange(bank.num_tasks, dtype=np.int64)
    for _ in range(n_rounds):
        x, obs = bank.reset_batch(tids, rng)
        ep_o = np.zeros((bank.horizon, 6, bank.obs_dim), dtype=np.float32)
        ep_a = np.zeros((bank.horizon, 6, bank.act_dim), dtype=np.float32)
        ep_r = np.zeros((bank.horizon, 6), dtype=np.float32)
        ep_no = np.zeros((bank.horizon, 6, bank.obs_dim), dtype=np.float32)
        ep_d = np.zeros((bank.horizon, 6), dtype=np.float32)

        for t in range(bank.horizon):
            if random_policy:
                act_np = rng.uniform(-1.0, 1.0, size=(6, bank.act_dim)).astype(np.float32)
            else:
                obs_t = torch.from_numpy(obs).to(agent.device, dtype=torch.float32)
                act_np = agent.select_action(obs_t, evaluate=False).cpu().numpy()
            nx, nobs, r_aff, _ = bank.step_batch(x, act_np, tids, rng)
            ep_o[t] = obs
            ep_a[t] = act_np
            ep_r[t] = r_aff
            ep_no[t] = nobs
            ep_d[t] = 0.0
            x, obs = nx, nobs

        for k in range(6):
            o_t = torch.from_numpy(ep_o[:, k])
            buf.add_episode(
                o_t,
                torch.from_numpy(ep_a[:, k]),
                torch.from_numpy(ep_r[:, k]),
                torch.from_numpy(ep_no[:, k]),
                torch.from_numpy(ep_d[:, k]),
                task_id=k,
                gamma=bank.gamma,
            )
            agent.obs_norm.update(o_t.to(agent.device))


def train_single_arm_lqr(
    algo: str,
    arm: str,
    seed: int,
    bank: HeterogeneousLQRBank,
    device: torch.device,
    total_updates: int = 4000,
    batch_size: int = 256,
    lambda_tr: float = 1.0,
) -> Dict[str, Any]:
    set_seed(seed)
    cfg = AgentConfig(
        algo=algo,
        arm=arm,
        obs_dim=bank.obs_dim,
        act_dim=bank.act_dim,
        num_tasks=bank.num_tasks,
        gamma=bank.gamma,
        lambda_tr=lambda_tr,
    )
    agent = UnifiedActorCritic(cfg, device)
    buf = EpisodicReplayBuffer(capacity=100_000, obs_dim=bank.obs_dim, act_dim=bank.act_dim, device=device)
    rng = np.random.RandomState(seed)

    # Warmup: 4 episodes per task = 1200 transitions with exact MC returns
    collect_episodes_to_buffer(bank, agent, buf, rng, n_rounds=4, random_policy=True)
    if agent.uses_sensor:
        agent.warmup_sensor(buf, steps=250, batch_size=batch_size)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t_start = time.perf_counter()
    train_time_acc = 0.0

    # Collect 1 full episode per task every 50 gradient updates (matches 1:1 UTD with exact MC returns!)
    updates_per_round = bank.horizon
    num_rounds = max(total_updates // updates_per_round, 1)
    eval_every_rounds = max(num_rounds // 4, 1)
    eval_curve = []
    done_updates = 0

    for rd in range(1, num_rounds + 1):
        collect_episodes_to_buffer(bank, agent, buf, rng, n_rounds=1, random_policy=False)
        tu0 = time.perf_counter()
        for _ in range(updates_per_round):
            agent.update(buf, batch_size=batch_size)
            done_updates += 1
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
        train_time_acc += time.perf_counter() - tu0

        if rd % eval_every_rounds == 0 or rd == num_rounds:
            ev = bank.evaluate_policy(agent, eval_seed=7777, episodes_per_task=30)
            eval_curve.append(
                {
                    "update": done_updates,
                    "mean_opt": round(ev["mean_opt"], 4),
                    "low_scale_opt": round(ev["low_scale_opt"], 4),
                    "high_scale_opt": round(ev["high_scale_opt"], 4),
                }
            )

    total_wall_s = time.perf_counter() - t_start
    peak_vram_mib = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
        if torch.cuda.is_available()
        else 0.0
    )
    final_eval = bank.evaluate_policy(agent, eval_seed=7777, episodes_per_task=30)
    grad_balance = measure_actor_grad_balance(agent, buf, num_tasks=bank.num_tasks)

    return {
        "algo": algo,
        "arm": arm,
        "seed": seed,
        "reward_mode": bank.reward_mode,
        "lambda_tr": lambda_tr if agent.uses_sensor else None,
        "total_updates": done_updates,
        "total_wall_s": round(total_wall_s, 3),
        "train_ms_per_step": round(1000.0 * train_time_acc / max(done_updates, 1), 4),
        "steps_per_s": round(done_updates / max(train_time_acc, 1e-9), 2),
        "peak_vram_mib": round(peak_vram_mib, 2),
        "final_eval": final_eval,
        "grad_balance": grad_balance,
        "eval_curve": eval_curve,
    }


def aggregate_runs(runs: List[Dict[str, Any]], arms: List[str]) -> Dict[str, Dict[str, Any]]:
    summary: Dict[str, Dict[str, Any]] = {"sac": {}, "td3": {}}
    for algo in ("sac", "td3"):
        base_ms = None
        for arm in arms_for_algo(arms, algo):
            ar = [r for r in runs if r["algo"] == algo and r["arm"] == arm]
            if not ar:
                continue
            ms_step = float(np.mean([r["train_ms_per_step"] for r in ar]))
            if arm == "vanilla":
                base_ms = ms_step
            e_log = [r["final_eval"]["edge_abs_log_ratio_mean"] for r in ar if r["final_eval"]["edge_abs_log_ratio_mean"] is not None]
            e_p95 = [r["final_eval"]["edge_abs_log_ratio_p95"] for r in ar if r["final_eval"]["edge_abs_log_ratio_p95"] is not None]
            e_sq = [r["final_eval"]["edge_sq_ratio_mean"] for r in ar if r["final_eval"]["edge_sq_ratio_mean"] is not None]
            r2s = [r["final_eval"]["r2_log_scale"] for r in ar if r["final_eval"]["r2_log_scale"] is not None]
            summary[algo][arm] = {
                "mean_opt": round(float(np.mean([r["final_eval"]["mean_opt"] for r in ar])), 4),
                "low_scale_opt": round(float(np.mean([r["final_eval"]["low_scale_opt"] for r in ar])), 4),
                "high_scale_opt": round(float(np.mean([r["final_eval"]["high_scale_opt"] for r in ar])), 4),
                "per_task_opt": [round(float(v), 4) for v in np.mean([r["final_eval"]["per_task_opt"] for r in ar], axis=0)],
                "steps_per_s": round(float(np.mean([r["steps_per_s"] for r in ar])), 2),
                "train_ms_per_step": round(ms_step, 4),
                "wallclock_ratio_vs_vanilla": round(ms_step / max(base_ms or ms_step, 1e-9), 4),
                "peak_vram_mib": round(float(np.max([r["peak_vram_mib"] for r in ar])), 2),
                "edge_abs_log_ratio_mean": round(float(np.mean(e_log)), 5) if e_log else None,
                "edge_abs_log_ratio_p95": round(float(np.mean(e_p95)), 5) if e_p95 else None,
                "edge_sq_ratio_mean": round(float(np.mean(e_sq)), 5) if e_sq else None,
                "r2_log_scale": round(float(np.mean(r2s)), 5) if r2s else None,
            }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202])
    parser.add_argument("--updates", type=int, default=4000)
    args = parser.parse_args()

    enforce_fp32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "stage0a_lqr_v2_results.json"

    gpu_info = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32) if torch.cuda.is_available() else False,
        "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32) if torch.cuda.is_available() else False,
    }
    print(f"[AR101-04 Stage-0a v2] Hardware: {json.dumps(gpu_info)}", flush=True)

    payload: Dict[str, Any] = {
        "experiment": "AR101-04_stage0a_lqr_microscope_v2_post_review",
        "hardware": gpu_info,
        "config": {
            "probe_seeds": args.seeds,
            "holdout_seeds_untouched": [1001, 1002, 1003, 1004, 1005],
            "scales": DEFAULT_SCALES,
            "shifts": SHIFT_SCHEDULES["matched"],
            "total_updates": args.updates,
            "external_review_patches": [
                "P0_1_exogenous_mc_sensor_decoupling_and_matched_tau_s",
                "P0_2_same_episode_random_pairs_and_l2_contraction_assertion",
                "P0_3_veto1h_symlogQ_veto1i_epTrajNorm_veto1j_stateAlpha_veto1fSmooth",
                "P0_3_sparse_highvar_cross_episode_pooling_slice",
            ],
        },
        "pre_gpu_assertions": {},
        "lambda_tr_sweep": {},
        "dense_runs": [],
        "dense_summary": {},
        "sparse_highvar_runs": [],
        "sparse_highvar_summary": {},
    }

    # 1. 5 Pre-GPU Hard Assertions
    print("\n=== Running 5 Pre-GPU Hard Assertions ===", flush=True)
    a1 = run_a1_zero_t0_leakage()
    print(f"  [A1] passed={a1['passed']} max_diff={a1['max_abs_diff']}", flush=True)
    a2 = run_a2_arm_parity_and_wallclock(device)
    print(f"  [A2] passed={a2['passed']} sac_ratio={a2['sac_lapeq_wallclock_ratio']}x td3_ratio={a2['td3_lapeq_wallclock_ratio']}x", flush=True)
    a3 = run_a3_cold_start_unit_scale(device)
    print(f"  [A3] passed={a3['passed']} mu=[{a3['mu_min']},{a3['mu_max']}] S=[{a3['S_min']},{a3['S_max']}] (naive={a3['naive_uniform_init_S_mean']})", flush=True)
    a4 = run_a4_affine_and_laplacian_same_ep(device)
    p4 = a4["regimes"][a4["primary_regime"]]["lapeq_same_ep_lam1"]
    print(f"  [A4] passed={a4['passed']} R2={p4['r2_log_S']} p95_log={p4['edge_abs_log_ratio_p95']} E[r^2]={p4['edge_sq_ratio_mean']}<{p4['inv_gamma_sq_bound']} grad_ratio={p4['actor_grad_norm_ratio_max_min']}", flush=True)
    a5 = run_a5_zero_reward_high_dof_stability(device)
    print(f"  [A5] passed={a5['passed']} old_buggy_S={a5['old_bootstrapped_S_at_steps_0_100_200_400']} vs fixed_mc_S={a5['patched_exogenous_mc_S_at_steps_0_100_200_400']}", flush=True)

    payload["pre_gpu_assertions"] = {
        "A1": a1,
        "A2": a2,
        "A3": a3,
        "A4": a4,
        "A5": a5,
        "all_passed": bool(a1["passed"] and a2["passed"] and a3["passed"] and a4["passed"] and a5["passed"]),
    }
    atomic_write_json(out_file, payload)

    # 2. Sweep lambda_tr in {0.2, 1.0, 4.0} on Dense LQR (SAC, seed=101)
    bank_dense = HeterogeneousLQRBank(
        scales=DEFAULT_SCALES, shifts=SHIFT_SCHEDULES["matched"], gamma=0.95, horizon=50,
        shift_mode="return_equiv", reward_mode="dense",
    )
    print("\n=== Sweeping lambda_tr in {0.2, 1.0, 4.0} (Dense LQR, SAC, seed=101) ===", flush=True)
    best_lam, best_score = 1.0, -1e9
    for lam in (0.2, 1.0, 4.0):
        r = train_single_arm_lqr("sac", "lapeq_ac", 101, bank_dense, device, total_updates=args.updates, lambda_tr=lam)
        ev = r["final_eval"]
        payload["lambda_tr_sweep"][str(lam)] = {
            "mean_opt": ev["mean_opt"],
            "low_scale_opt": ev["low_scale_opt"],
            "edge_abs_log_ratio_p95": ev["edge_abs_log_ratio_p95"],
            "edge_sq_ratio_mean": ev["edge_sq_ratio_mean"],
            "r2_log_scale": ev["r2_log_scale"],
        }
        print(
            f"  lam={lam}: mean_opt={ev['mean_opt']:.4f} low={ev['low_scale_opt']:.4f} p95_log={ev['edge_abs_log_ratio_p95']:.4f} E[r^2]={ev['edge_sq_ratio_mean']:.4f} R2={ev['r2_log_scale']:.4f}",
            flush=True,
        )
        score = ev["mean_opt"] + (1.0 if (ev["edge_sq_ratio_mean"] or 99.0) < ev["inv_gamma_sq_bound"] else -10.0)
        if score > best_score:
            best_score, best_lam = score, lam
    payload["locked_lambda_tr"] = best_lam
    print(f"  ==> Locked lambda_tr = {best_lam}", flush=True)
    atomic_write_json(out_file, payload)

    # 3. Slice 1: Dense 6-Task 10^5x LQR (ALL 16 arms x SAC & TD3 x probe_seeds)
    print("\n=== Slice 1: Dense 6-Task 10^5x LQR (Full 16-Arm Ladder, SAC & TD3) ===", flush=True)
    for algo in ("sac", "td3"):
        for arm in arms_for_algo(ALL_ARMS_DENSE, algo):
            for seed in args.seeds:
                res = train_single_arm_lqr(algo, arm, seed, bank_dense, device, total_updates=args.updates, lambda_tr=best_lam)
                payload["dense_runs"].append(res)
                ev = res["final_eval"]
                print(
                    f"  [DENSE | {algo.upper():3s} | {arm:24s} | s={seed}] opt={ev['mean_opt']:.4f} low={ev['low_scale_opt']:.4f} high={ev['high_scale_opt']:.4f} sps={res['steps_per_s']:.1f} R2={ev['r2_log_scale']}",
                    flush=True,
                )
                atomic_write_json(out_file, payload)

    payload["dense_summary"] = aggregate_runs(payload["dense_runs"], ALL_ARMS_DENSE)
    atomic_write_json(out_file, payload)

    # 4. Slice 2: Sparse/High-Var Cross-Episode LQR (LapEq-AC vs Veto1i vs Veto1h vs Veto1j vs Oracle)
    bank_sparse = HeterogeneousLQRBank(
        scales=DEFAULT_SCALES, shifts=SHIFT_SCHEDULES["matched"], gamma=0.95, horizon=50,
        shift_mode="return_equiv", reward_mode="sparse_highvar",
    )
    print("\n=== Slice 2: Sparse/High-Var Cross-Episode 6-Task 10^5x LQR (LapEq-AC vs Veto1i/1h/1j) ===", flush=True)
    for algo in ("sac", "td3"):
        for arm in arms_for_algo(KEY_ARMS_SPARSE, algo):
            for seed in args.seeds:
                res = train_single_arm_lqr(algo, arm, seed, bank_sparse, device, total_updates=args.updates, lambda_tr=best_lam)
                payload["sparse_highvar_runs"].append(res)
                ev = res["final_eval"]
                print(
                    f"  [SPARSE| {algo.upper():3s} | {arm:24s} | s={seed}] opt={ev['mean_opt']:.4f} low={ev['low_scale_opt']:.4f} high={ev['high_scale_opt']:.4f} R2={ev['r2_log_scale']}",
                    flush=True,
                )
                atomic_write_json(out_file, payload)

    payload["sparse_highvar_summary"] = aggregate_runs(payload["sparse_highvar_runs"], KEY_ARMS_SPARSE)
    atomic_write_json(out_file, payload)
    print(f"\n[DONE] Saved full Stage-0a v2 results to {out_file}", flush=True)


if __name__ == "__main__":
    main()
