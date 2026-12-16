#!/usr/bin/env python3
"""
NV3-05 v2 Rapid 1-Seed Root-Cause Probe on RTX 5090 (qianlei-2):
Tests Per-Dimension Standardized Epistemic Mahalanobis Residual + Unsupervised Active-Channel Gate
with STRICT total batch_size=256 parity (128 global + 128 D_now when alpha_g < 0.99).
Zero task-specific tuning (G30): identical formula and hyperparameters on Ant-v5 (105D, 54 dead dims)
and HalfCheetah-v5 (17D, 0 dead dims).
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_tier1 as base  # reuse exact env physics, SAC nets, eval_policy, Config

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")


def train_perdim_run(
    task_name: str,
    arm: str,
    lr: float,
    seed: int,
    cfg: base.Config,
    eval_seeds: list[int],
    device: torch.device,
) -> dict[str, Any]:
    if arm == "SlidingWindow_Veto1":
        return base.train_single_run(task_name, arm, lr, seed, 3 * cfg.phase_steps, cfg, eval_seeds, device)

    t0 = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    envs = [gym.make(task_name) for _ in range(cfg.num_envs)]
    base_phys = [base.snapshot_base_physics(e.unwrapped.model) for e in envs]
    s_dim = int(envs[0].observation_space.shape[0])
    a_dim = int(envs[0].action_space.shape[0])
    act_scale = float(envs[0].action_space.high[0])

    actor = base.ActorNet(s_dim, a_dim, cfg.hidden_dim).to(device)
    q1 = base.CriticNet(s_dim, a_dim, cfg.hidden_dim).to(device)
    q2 = base.CriticNet(s_dim, a_dim, cfg.hidden_dim).to(device)
    q1_t = base.CriticNet(s_dim, a_dim, cfg.hidden_dim).to(device)
    q2_t = base.CriticNet(s_dim, a_dim, cfg.hidden_dim).to(device)
    q1_t.load_state_dict(q1.state_dict())
    q2_t.load_state_dict(q2.state_dict())

    c_params = list(q1.parameters()) + list(q2.parameters())
    ct_params = list(q1_t.parameters()) + list(q2_t.parameters())
    use_fused = device.type == "cuda"
    opt_a = torch.optim.AdamW(actor.parameters(), lr=lr, weight_decay=cfg.weight_decay, fused=use_fused)
    opt_c = torch.optim.AdamW(c_params, lr=lr, weight_decay=cfg.weight_decay, fused=use_fused)
    log_alpha = torch.zeros(1, device=device, requires_grad=True)
    opt_alpha = torch.optim.Adam([log_alpha], lr=lr)
    target_ent = -float(a_dim)

    dyn_ens = base.MicroDynEnsemble(s_dim, a_dim, cfg.dyn_hidden, k=3).to(device)
    opt_dyn = torch.optim.AdamW(dyn_ens.parameters(), lr=cfg.dyn_lr, weight_decay=1e-4, fused=use_fused)

    cap = cfg.buffer_capacity
    s_buf = torch.zeros((cap, s_dim), dtype=torch.float32, device=device)
    a_buf = torch.zeros((cap, a_dim), dtype=torch.float32, device=device)
    r_buf = torch.zeros(cap, dtype=torch.float32, device=device)
    ns_buf = torch.zeros((cap, s_dim), dtype=torch.float32, device=device)
    d_buf = torch.zeros(cap, dtype=torch.float32, device=device)
    phase_buf = torch.zeros(cap, dtype=torch.int32, device=device)
    ptr, size = 0, 0

    ncap = cfg.micro_window_cap
    ns_s = torch.zeros((ncap, s_dim), dtype=torch.float32, device=device)
    ns_a = torch.zeros((ncap, a_dim), dtype=torch.float32, device=device)
    ns_r = torch.zeros(ncap, dtype=torch.float32, device=device)
    ns_ns = torch.zeros((ncap, s_dim), dtype=torch.float32, device=device)
    ns_d = torch.zeros(ncap, dtype=torch.float32, device=device)
    # Per-dimension prequential squared error ring [ncap, s_dim]
    pre_err_ring = torch.ones((ncap, s_dim), dtype=torch.float32, device=device)
    nptr, nsize = 0, 0

    cur_phase, cur_regime = 1, "normal"
    for e_i, bp in zip(envs, base_phys):
        base.apply_physics_regime(e_i.unwrapped.model, bp, cur_regime)
    obs = np.stack([np.asarray(e.reset(seed=seed + i * 31)[0], dtype=np.float32) for i, e in enumerate(envs)], axis=0)
    rng_act = np.random.default_rng(seed + 777)

    total_steps = 3 * cfg.phase_steps
    n_iters = total_steps // cfg.num_envs
    checkpoints, diag_p1_w1, diag_p1_w2, diag_p1_w3 = [], [], [], []
    diag_active_dims = []

    half_bs = cfg.batch_size // 2  # 128 + 128 = strict 256 total batch parity!

    for it in range(1, n_iters + 1):
        env_step = it * cfg.num_envs
        new_phase, new_regime = base.get_phase_regime(env_step, cfg.phase_steps)
        if new_regime != cur_regime:
            cur_phase, cur_regime = new_phase, new_regime
            for e_i, bp in zip(envs, base_phys):
                base.apply_physics_regime(e_i.unwrapped.model, bp, cur_regime)

        if env_step <= cfg.warmup_steps:
            acts = rng_act.uniform(-1.0, 1.0, size=(cfg.num_envs, a_dim)).astype(np.float32)
        else:
            with torch.no_grad():
                a_t, _, _ = actor.sample(torch.from_numpy(obs).to(device))
            acts = a_t.cpu().numpy()

        rews = np.empty(cfg.num_envs, dtype=np.float32)
        terms = np.empty(cfg.num_envs, dtype=np.float32)
        real_nobs = np.empty((cfg.num_envs, s_dim), dtype=np.float32)
        next_obs = np.empty((cfg.num_envs, s_dim), dtype=np.float32)
        for e_i, env_i in enumerate(envs):
            no, r_i, term_i, trunc_i, _ = env_i.step(acts[e_i] * act_scale)
            no = np.asarray(no, dtype=np.float32)
            rews[e_i] = float(r_i)
            terms[e_i] = 1.0 if term_i else 0.0
            real_nobs[e_i] = no
            if term_i or trunc_i:
                ro, _ = env_i.reset()
                next_obs[e_i] = np.asarray(ro, dtype=np.float32)
            else:
                next_obs[e_i] = no

        t_obs = torch.from_numpy(obs).to(device)
        t_act = torch.from_numpy(acts).to(device)
        t_rew = torch.from_numpy(rews).to(device)
        t_nobs = torch.from_numpy(real_nobs).to(device)
        t_term = torch.from_numpy(terms).to(device)

        if nsize >= 256:
            with torch.no_grad():
                ds_now_all = ns_ns[:nsize] - ns_s[:nsize]
                ds_std_raw = ds_now_all.std(dim=0)
                ds_std = ds_std_raw.clamp_min(0.05)
                mu_new = dyn_ens.forward_all(t_obs, t_act).mean(dim=0)
                ds_new_norm = (t_nobs - t_obs) / ds_std
                pre_sq_d = (ds_new_norm - mu_new).pow(2)  # [8, s_dim]
        else:
            pre_sq_d = torch.ones((cfg.num_envs, s_dim), device=device)

        nend = nptr + cfg.num_envs
        ns_s[nptr:nend].copy_(t_obs)
        ns_a[nptr:nend].copy_(t_act)
        ns_r[nptr:nend].copy_(t_rew)
        ns_ns[nptr:nend].copy_(t_nobs)
        ns_d[nptr:nend].copy_(t_term)
        pre_err_ring[nptr:nend].copy_(pre_sq_d)
        nptr = nend % ncap
        nsize = min(nsize + cfg.num_envs, ncap)

        end = ptr + cfg.num_envs
        if end <= cap:
            s_buf[ptr:end].copy_(t_obs); a_buf[ptr:end].copy_(t_act); r_buf[ptr:end].copy_(t_rew)
            ns_buf[ptr:end].copy_(t_nobs); d_buf[ptr:end].copy_(t_term); phase_buf[ptr:end].fill_(cur_phase)
        else:
            k1 = cap - ptr; k2 = cfg.num_envs - k1
            s_buf[ptr:].copy_(t_obs[:k1]); s_buf[:k2].copy_(t_obs[k1:])
            a_buf[ptr:].copy_(t_act[:k1]); a_buf[:k2].copy_(t_act[k1:])
            r_buf[ptr:].copy_(t_rew[:k1]); r_buf[:k2].copy_(t_rew[k1:])
            ns_buf[ptr:].copy_(t_nobs[:k1]); ns_buf[:k2].copy_(t_nobs[k1:])
            d_buf[ptr:].copy_(t_term[:k1]); d_buf[:k2].copy_(t_term[k1:])
            phase_buf[ptr:].fill_(cur_phase); phase_buf[:k2].fill_(cur_phase)
        ptr = end % cap
        size = min(size + cfg.num_envs, cap)
        obs = next_obs

        if nsize >= 256:
            with torch.no_grad():
                ds_now_all = ns_ns[:nsize] - ns_s[:nsize]
                ds_std_raw = ds_now_all.std(dim=0)
                active_mask = ds_std_raw > 1e-3
                if not active_mask.any():
                    active_mask = torch.ones(s_dim, dtype=torch.bool, device=device)
                ds_std = ds_std_raw.clamp_min(0.05)
                act_f = active_mask.float()
                act_denom = act_f.sum().clamp_min(1.0)
            for _ in range(cfg.dyn_updates_per_chunk):
                loss_dyn = 0.0
                for m_k in dyn_ens.models:
                    didx = torch.randint(0, nsize, (256,), device=device)
                    ds_t = (ns_ns[didx] - ns_s[didx]) / ds_std
                    pred_k = m_k(torch.cat([ns_s[didx], ns_a[didx]], dim=-1))
                    # Train dynamics loss strictly over active channels (zero dead-channel gradient dilution!)
                    loss_dyn = loss_dyn + ((pred_k - ds_t).pow(2) * act_f).sum(dim=-1).mean() / act_denom
                opt_dyn.zero_grad(set_to_none=True)
                loss_dyn.backward()
                nn.utils.clip_grad_norm_(dyn_ens.parameters(), 5.0)
                opt_dyn.step()

        if env_step >= cfg.warmup_steps and size >= cfg.batch_size:
            alpha = log_alpha.exp().detach()
            with torch.no_grad():
                # Per-dimension prequential calibration (75th quantile per dim)
                sigma_pre_d = torch.quantile(pre_err_ring[:nsize], 0.75, dim=0).clamp_min(1e-3)  # [s_dim]

            for u in range(cfg.critic_updates_per_chunk):
                idx = torch.randint(0, size, (cfg.batch_size,), device=device)
                sb, ab, rb, nsb, db = s_buf[idx], a_buf[idx], r_buf[idx], ns_buf[idx], d_buf[idx]

                with torch.no_grad():
                    preds_g = dyn_ens.forward_all(sb, ab)  # [K, B, s_dim]
                    mu_g = preds_g.mean(dim=0)
                    epi_var_d = preds_g.var(dim=0, unbiased=False)  # [B, s_dim]
                    ds_g_norm = (nsb - sb) / ds_std
                    sq_err_d = (ds_g_norm - mu_g).pow(2)  # [B, s_dim]
                    # Per-dimension epistemic-discounted Mahalanobis residual, averaged over active dims ONLY!
                    z_d = (sq_err_d / (sigma_pre_d + cfg.lam_epi * epi_var_d + 1e-3)).clamp_max(25.0)
                    z_g = (z_d * act_f).sum(dim=-1) / act_denom  # [B]
                    w_phy = torch.exp(-cfg.phy_kappa * (z_g - cfg.phy_c0).clamp_min(0.0))
                    w_bar = float(w_phy.mean().item())

                    if u == 0 and (it % 100 == 0):
                        diag_active_dims.append(int(active_mask.sum().item()))
                        m_p1 = phase_buf[idx] == 1
                        if m_p1.any():
                            v_p1 = float(w_phy[m_p1].mean().item())
                            if cur_phase == 1:
                                diag_p1_w1.append(v_p1)
                            elif cur_phase == 2:
                                diag_p1_w2.append(v_p1)
                            else:
                                diag_p1_w3.append(v_p1)

                alpha_g = min(1.0, w_bar / 0.80)
                if alpha_g < 0.99:
                    # STRICT total batch_size=256 parity: 128 global + 128 D_now!
                    sb_g, ab_g, rb_g, nsb_g, db_g, w_g = sb[:half_bs], ab[:half_bs], rb[:half_bs], nsb[:half_bs], db[:half_bs], w_phy[:half_bs]
                    nidx = torch.randint(0, nsize, (half_bs,), device=device)
                    sn, an, rn, nsn, dn = ns_s[nidx], ns_a[nidx], ns_r[nidx], ns_ns[nidx], ns_d[nidx]
                    with torch.no_grad():
                        na_all, nlp_all, _ = actor.sample(torch.cat([nsb_g, nsn], dim=0))
                        q_t_all = torch.minimum(q1_t(torch.cat([nsb_g, nsn], dim=0), na_all), q2_t(torch.cat([nsb_g, nsn], dim=0), na_all)) - alpha * nlp_all
                        y_g = rb_g + cfg.gamma * (1.0 - db_g) * q_t_all[:half_bs]
                        y_n = rn + cfg.gamma * (1.0 - dn) * q_t_all[half_bs:]
                    s_cat = torch.cat([sb_g, sn], dim=0)
                    a_cat = torch.cat([ab_g, an], dim=0)
                    c1_all, c2_all = q1(s_cat, a_cat), q2(s_cat, a_cat)
                    w_norm = w_g / w_g.sum().clamp_min(1e-4)
                    loss_g = (w_norm * ((c1_all[:half_bs] - y_g).pow(2) + (c2_all[:half_bs] - y_g).pow(2))).sum()
                    loss_n = F.mse_loss(c1_all[half_bs:], y_n) + F.mse_loss(c2_all[half_bs:], y_n)
                    loss_c = alpha_g * loss_g + (1.0 - alpha_g) * loss_n
                else:
                    with torch.no_grad():
                        na, nlp, _ = actor.sample(nsb)
                        y_g = rb + cfg.gamma * (1.0 - db) * (torch.minimum(q1_t(nsb, na), q2_t(nsb, na)) - alpha * nlp)
                    c1_g, c2_g = q1(sb, ab), q2(sb, ab)
                    w_norm = w_phy / w_phy.sum().clamp_min(1e-4)
                    loss_c = (w_norm * ((c1_g - y_g).pow(2) + (c2_g - y_g).pow(2))).sum()
                    s_cat = None

                opt_c.zero_grad(set_to_none=True)
                loss_c.backward()
                nn.utils.clip_grad_norm_(c_params, cfg.max_grad_norm)
                opt_c.step()

                with torch.no_grad():
                    torch._foreach_lerp_(ct_params, c_params, cfg.tau_target)

                if (u + 1) % cfg.policy_delay == 0:
                    if s_cat is not None:
                        a_pi, lp_pi, _ = actor.sample(s_cat)
                        q_pi = torch.minimum(q1(s_cat, a_pi), q2(s_cat, a_pi))
                        loss_a_g = (w_norm.detach() * (alpha * lp_pi[:half_bs] - q_pi[:half_bs])).sum()
                        loss_a_n = (alpha * lp_pi[half_bs:] - q_pi[half_bs:]).mean()
                        loss_a = alpha_g * loss_a_g + (1.0 - alpha_g) * loss_a_n
                        lp_for_alpha = alpha_g * (w_norm.detach() * lp_pi[:half_bs].detach()).sum() + (1.0 - alpha_g) * lp_pi[half_bs:].detach().mean()
                    else:
                        a_pi, lp_pi, _ = actor.sample(sb)
                        q_pi = torch.minimum(q1(sb, a_pi), q2(sb, a_pi))
                        loss_a = (w_norm.detach() * (alpha * lp_pi - q_pi)).sum()
                        lp_for_alpha = (w_norm.detach() * lp_pi.detach()).sum()
                    loss_alpha = -(log_alpha * (lp_for_alpha + target_ent))
                    opt_a.zero_grad(set_to_none=True)
                    loss_a.backward()
                    nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm)
                    opt_a.step()
                    opt_alpha.zero_grad(set_to_none=True)
                    loss_alpha.backward()
                    opt_alpha.step()

        if env_step % cfg.eval_every == 0:
            ev = base.evaluate_policy(task_name, actor, cur_regime, eval_seeds, act_scale, device)
            checkpoints.append({"step": env_step, "phase": cur_phase, "regime": cur_regime, "mean_ret": ev["mean_ret"]})

    for e_i in envs:
        e_i.close()

    p1 = [c["mean_ret"] for c in checkpoints if c["phase"] == 1]
    p2 = [c["mean_ret"] for c in checkpoints if c["phase"] == 2]
    p3 = [c["mean_ret"] for c in checkpoints if c["phase"] == 3]
    return {
        "task": task_name, "arm": arm, "lr": lr, "seed": seed,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "p1_auc": round(float(np.mean(p1)), 2),
        "p2_shift_auc": round(float(np.mean(p2)), 2),
        "p3_recur_auc": round(float(np.mean(p3)), 2),
        "p3_early20k_ret": round(float(np.mean(p3[:2])), 2),
        "p2_p3_nonstat_auc": round(float(np.mean(p2 + p3)), 2),
        "overall_auc": round(float(np.mean(p1 + p2 + p3)), 2),
        "active_dims_mean": round(float(np.mean(diag_active_dims)), 1) if diag_active_dims else s_dim,
        "wP1": [
            round(float(np.mean(diag_p1_w1)), 3) if diag_p1_w1 else None,
            round(float(np.mean(diag_p1_w2)), 3) if diag_p1_w2 else None,
            round(float(np.mean(diag_p1_w3)), 3) if diag_p1_w3 else None,
        ],
    }


def main() -> None:
    cfg = base.Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_seeds = [70_000 + k for k in range(cfg.eval_episodes)]
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[NV3-05 v2 PERDIM PROBE] GPU={gpu_name} | strict batch=256 parity | FP32", flush=True)
    # Run Ant-v5 FIRST (the failure case!) then HalfCheetah-v5 (regression check) on seed=101
    specs = [("Ant-v5", 1e-4, 101), ("HalfCheetah-v5", 6e-4, 101)]
    out = {"gpu": gpu_name, "runs": []}
    for task_name, lr, seed in specs:
        for arm in ("SlidingWindow_Veto1", "Ours_PerDim_256"):
            r = train_perdim_run(task_name, arm, lr, seed, cfg, eval_seeds, device)
            out["runs"].append(r)
            print(
                f"  [{task_name:14s}] seed={seed} {arm:20s} | P1={r['p1_auc']:6.1f} | P2={r['p2_shift_auc']:6.1f} | "
                f"P3={r['p3_recur_auc']:6.1f} (E20k={r['p3_early20k_ret']:6.1f}) | NS_AUC={r['p2_p3_nonstat_auc']:6.1f} | "
                f"act_d={r.get('active_dims_mean')} | wP1={r.get('wP1')} ({r['elapsed_s']}s)",
                flush=True,
            )
    out_p = Path("results/nv3_05_perdim_v2_probe.json")
    base.atomic_write_json(out_p, out)
    print(f"[PROBE DONE] saved={out_p}", flush=True)


if __name__ == "__main__":
    main()
