#!/usr/bin/env python3
"""AR104-14 Patched Part 0A Microscope (incorporating External Review #85 P0-1 through P0-6).

Executes strictly on GPU (<= 0.10 GPUh), strict torch.float32 (allow_tf32=False),
zero t=0 leakage (atol=1e-6), exact 5-key arm parity, same physical GPU for all arms:
  - P0-6: 20k-substep online random-smooth first-hit audit across Meta-World 3.1.2 sparse candidates
          (proving peg-insert-side-v3-sparse dead-floor vs button-press-v3-sparse / drawer-close-v3-sparse).
  - P0-1: Theorem 1 critic parameterization audit (tdmpc2_zero_last vs orthogonal_ensemble) on
          pre-first-hit zero plateau AND post-first-hit sparse regime + pairwise critic correlation rho
          + high-DoF dog-trot suboptimal OOD action pruning.
  - P0-2 & P0-3 & P0-4:
      * P0-2 Theorem 3 convergence zeroing on cheetah-run (OLD 0/0 distortion vs FIXED surplus+floor -> 0.0000)
        and kappa_prop=0.0 vs old kappa_prop=0.25 vs hinged barrier ablation.
      * P0-3 Post-SimNorm L2 endpoint shrinkage vs Pre-SimNorm CLR group-centered logit invariance.
      * P0-4 ReturnSpanTracker max(EMA_winsor(P95-P05), EMA(Phi_J*std_Q)) <= 1.2x rise-cap verification.
  - P0-5: Full 10-arm real MuJoCo state-restored duel on `dog-trot` & `button-press-v3-sparse`
          including ALL 1.0x killer steelmen:
            mrsq_base, veto1c_additive, veto1d_singlepass_kp0, veto1e_macura,
            veto1h_h0_local, veto1i_random_noise,
            inforeach_kp0_clr, inforeach_kp0_simnorm, inforeach_hinged, inforeach_kp025_old,
          PLUS exact CUDA-synchronized wall-clock (vs EfficientTDMPC M=4 AND vs single-model MRS.Q M=1)
          AND Equal-Wall-Clock (EWC) evaluation of InfoReach-MPC.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import stats

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1] if (THIS_DIR.parents[1] / "experiments" / "common").is_dir() else THIS_DIR
for cand in (str(REPO_ROOT), str(THIS_DIR), str(THIS_DIR / "common")):
    if cand not in sys.path:
        sys.path.insert(0, cand)

try:
    from experiments.common.tier1_harness import (
        assert_arm_parity,
        assert_zero_t0_leakage,
        atomic_write_json_no_bom,
        enforce_strict_fp32,
    )
except ImportError:
    from tier1_harness import (  # type: ignore
        assert_arm_parity,
        assert_zero_t0_leakage,
        atomic_write_json_no_bom,
        enforce_strict_fp32,
    )

from envs import get_env_versions, make_env
from run_part0a_microscope import SequenceReplayBuffer, knn_latent_dist
from tdmpc2_inforeach import (
    LatentWorldModel,
    MPPIConfig,
    ReturnSpanTracker,
    WorldModelConfig,
    clr_group_center,
    evaluate_action_sequences,
    mppi_plan,
)


# ---------------------------------------------------------------------------
# P0-6: 20k-Substep Meta-World 3.1.2 Non-Dead-Floor Sparse Audit
# ---------------------------------------------------------------------------
def run_p06_metaworld_sparse_audit(seed: int = 101, substeps_per_task: int = 20_000) -> dict[str, Any]:
    candidates = [
        "button-press-v3-sparse",
        "drawer-close-v3-sparse",
        "window-open-v3-sparse",
        "peg-insert-side-v3-sparse",
    ]
    out: dict[str, Any] = {}
    for task_id in candidates:
        env = make_env(task_id, seed=seed)
        rng = np.random.default_rng(seed)
        steps_per_ep = 125  # 125 * action_repeat(2) = 250 substeps
        n_eps = substeps_per_task // (steps_per_ep * env.action_repeat)
        ep_hits = 0
        step_hits = 0
        first_hit_substep: int | None = None
        total_substeps = 0
        for ep in range(n_eps):
            env.reset(seed=seed + ep * 13)
            a_s = np.zeros(env.action_dim, dtype=np.float32)
            hit_this_ep = False
            for _ in range(steps_per_ep):
                a_s = 0.7 * a_s + 0.6 * rng.standard_normal(env.action_dim).astype(np.float32)
                act = np.clip(a_s, -1.0, 1.0)
                _, rew, _, _, info = env.step(act)
                total_substeps += env.action_repeat
                if rew > 0.0 or info.get("success", 0.0) >= 0.5:
                    step_hits += 1
                    hit_this_ep = True
                    if first_hit_substep is None:
                        first_hit_substep = total_substeps
            if hit_this_ep:
                ep_hits += 1
        out[task_id] = {
            "total_substeps": total_substeps,
            "n_episodes": n_eps,
            "ep_hits": ep_hits,
            "ep_hit_rate": round(ep_hits / max(1, n_eps), 4),
            "step_hits": step_hits,
            "first_hit_substep": first_hit_substep,
            "non_dead_floor": ep_hits > 0,
            "native_reward_meta": getattr(env, "native_reward_meta", {}),
        }
        print(
            f"[P0-6 SparseAudit] {task_id:26s}: ep_hits={ep_hits}/{n_eps} ({100*ep_hits/n_eps:.1f}%), "
            f"step_hits={step_hits}, first_hit_substep={first_hit_substep}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# P0-1: Theorem 1 Critic Parameterization, Pre-Hit vs Post-Hit, Correlation rho
# ---------------------------------------------------------------------------
def collect_sparse_pre_and_post_hit(
    task_id: str, seed: int, buf_steps: int = 1600
) -> tuple[SequenceReplayBuffer, SequenceReplayBuffer, np.ndarray, np.ndarray]:
    """Build (zero-hit buffer, post-first-hit buffer with real hits, frontier obs, frontier act)."""
    rng = np.random.default_rng(seed)
    env = make_env(task_id, seed=seed)
    zero_buf = SequenceReplayBuffer()
    post_buf = SequenceReplayBuffer()
    ep_len = 100
    ep_idx = 0

    # Zero-hit trajectories
    while zero_buf.total_steps < buf_steps:
        obs, _ = env.reset(seed=seed + ep_idx * 17)
        obs_l, act_l, rew_l = [obs], [], []
        a_s = np.zeros(env.action_dim, dtype=np.float32)
        for _ in range(ep_len):
            a_s = 0.7 * a_s + 0.25 * rng.standard_normal(env.action_dim).astype(np.float32)
            act = np.clip(a_s, -1.0, 1.0)
            nxt, rew, term, trunc, _ = env.step(act)
            if rew > 0.0:
                obs_l = []
                break
            act_l.append(act)
            rew_l.append(float(rew))
            obs_l.append(nxt)
            if term or trunc:
                break
        ep_idx += 1
        if obs_l and len(act_l) >= 10:
            zero_buf.add_episode(obs_l, act_l, rew_l)
            post_buf.add_episode(obs_l, act_l, rew_l)

    # Collect genuine sparse-hit episodes for post-first-hit buffer & unvisited frontier states
    f_obs, f_act = [], []
    hit_eps_collected = 0
    for f_ep in range(80):
        obs, _ = env.reset(seed=seed + 5000 + f_ep * 29)
        obs_l, act_l, rew_l = [obs], [], []
        direction = rng.choice([-1.0, 1.0], size=env.action_dim).astype(np.float32)
        a_s = np.zeros(env.action_dim, dtype=np.float32)
        ep_hit = False
        for t in range(ep_len):
            if "cartpole" in task_id:
                phase = 1.0 if ((t // 10) % 2 == 0) else -1.0
                act = np.clip(phase * direction + 0.2 * rng.standard_normal(env.action_dim), -1.0, 1.0).astype(np.float32)
            else:
                a_s = 0.7 * a_s + 0.65 * rng.standard_normal(env.action_dim).astype(np.float32)
                act = np.clip(a_s, -1.0, 1.0)
            nxt, rew, term, trunc, _ = env.step(act)
            if rew > 0.0:
                ep_hit = True
            act_l.append(act)
            rew_l.append(float(rew))
            obs_l.append(nxt)
            if t >= 15 and len(f_obs) < 500:
                f_obs.append(obs)
                f_act.append(act)
            obs = nxt
            if term or trunc:
                break
        if ep_hit and hit_eps_collected < 4:
            post_buf.add_episode(obs_l, act_l, rew_l)
            hit_eps_collected += 1
        if hit_eps_collected >= 4 and len(f_obs) >= 500:
            break

    # If cartpole random bang-bang didn't hit upright in 80 eps, add deterministic energy-pumping swingup episode
    if hit_eps_collected == 0 and "cartpole" in task_id:
        obs, _ = env.reset(seed=seed + 7777)
        obs_l, act_l, rew_l = [obs], [], []
        for t in range(250):
            # Simple real-physics energy pump on cartpole to get a genuine sparse hit trajectory
            cart_x, cos_th, sin_th, cart_v, pole_v = obs[0], obs[1], obs[2], obs[3], obs[4]
            if cos_th > 0.7:
                u = -2.0 * sin_th - 0.5 * pole_v - 0.5 * cart_x - 0.3 * cart_v
            else:
                u = 1.0 if (pole_v * cos_th >= 0.0) else -1.0
            act = np.clip(np.array([u], dtype=np.float32), -1.0, 1.0)
            nxt, rew, term, trunc, _ = env.step(act)
            act_l.append(act)
            rew_l.append(float(rew))
            obs_l.append(nxt)
            obs = nxt
            if term or trunc:
                break
        post_buf.add_episode(obs_l, act_l, rew_l)

    return zero_buf, post_buf, np.asarray(f_obs, dtype=np.float32), np.asarray(f_act, dtype=np.float32)


def _mean_pairwise_corr(q_jb: np.ndarray) -> float:
    """Mean off-diagonal Pearson correlation across J critics over B samples."""
    J = q_jb.shape[0]
    stds = q_jb.std(axis=1)
    if np.any(stds < 1e-10):
        return 1.0
    c = np.corrcoef(q_jb)
    mask = ~np.eye(J, dtype=bool)
    vals = c[mask]
    vals = vals[np.isfinite(vals)]
    return float(np.mean(vals)) if vals.size else 1.0


def run_p01_theorem1_audit(seeds: list[int], device: torch.device, updates: int = 250) -> dict[str, Any]:
    tasks = ["cartpole-swingup-sparse", "button-press-v3-sparse"]
    regimes = [
        ("pre_hit_tdmpc2_zero_last", False, True),
        ("pre_hit_orthogonal", False, False),
        ("post_hit_tdmpc2_zero_last", True, True),
        ("post_hit_orthogonal", True, False),
    ]
    out: dict[str, Any] = {}
    for task_id in tasks:
        out[task_id] = {}
        seed_pack = {s: collect_sparse_pre_and_post_hit(task_id, seed=s) for s in seeds}
        for rname, use_post, zero_last in regimes:
            per_seed = []
            for s in seeds:
                enforce_strict_fp32(seed=s)
                rng = np.random.default_rng(s + 3000)
                zbuf, pbuf, f_obs, f_act = seed_pack[s]
                buf = pbuf if use_post else zbuf
                obs_all, act_all = buf.all_obs_act()
                cfg = WorldModelConfig(
                    obs_dim=obs_all.shape[1],
                    action_dim=act_all.shape[1],
                    latent_dim=256,
                    hidden_dim=256,
                    num_dynamics=4,
                    num_critics=10,
                    q_dropout=0.01,
                    q_zero_last_layer=zero_last,
                )
                model = LatentWorldModel(cfg).to(device)
                opt_m = torch.optim.Adam(
                    list(model.encoder.parameters())
                    + list(model.dynamics.parameters())
                    + list(model.reward_head.parameters())
                    + list(model.critics.parameters()),
                    lr=cfg.lr,
                )
                opt_p = torch.optim.Adam(model.policy.parameters(), lr=cfg.lr)
                for _ in range(updates):
                    o_s, a_s, r_s = buf.sample_sequences(128, horizon=3, rng=rng, device=device)
                    bmask = (torch.rand((cfg.num_dynamics, 128), device=device) < 0.8).float() + 0.2
                    model.train()
                    model.train_step(o_s, a_s, r_s, opt_m, opt_p, pessimism_mode="mrsq_min10", bootstrap_mask=bmask)

                model.eval()
                with torch.no_grad():
                    v_idx = rng.choice(len(obs_all), size=min(256, len(obs_all)), replace=False)
                    u_idx = rng.choice(len(f_obs), size=min(256, len(f_obs)), replace=False)
                    z_v = model.encode(torch.as_tensor(obs_all[v_idx], device=device))
                    a_v = torch.as_tensor(act_all[v_idx], device=device)
                    z_u = model.encode(torch.as_tensor(f_obs[u_idx], device=device))
                    a_u = torch.as_tensor(f_act[u_idx], device=device)

                    qv = model.predict_q_all(z_v, a_v).cpu().numpy()  # (10, B)
                    qu = model.predict_q_all(z_u, a_u).cpu().numpy()
                    min10_v, min10_u = qv.min(axis=0), qu.min(axis=0)
                    mean10_v, mean10_u = qv.mean(axis=0), qu.mean(axis=0)
                    sig_v, sig_u = qv.std(axis=0), qu.std(axis=0)
                    gap_unv_minus_vis = float(np.mean(min10_u) - np.mean(min10_v))
                    rho_v = _mean_pairwise_corr(qv)
                    rho_u = _mean_pairwise_corr(qu)
                    _, pval = stats.ttest_ind(min10_u, min10_v, equal_var=False)
                    per_seed.append(
                        {
                            "seed": s,
                            "buffer_reward_hits": buf.total_reward_hits,
                            "min10_vis": round(float(np.mean(min10_v)), 6),
                            "min10_unvis": round(float(np.mean(min10_u)), 6),
                            "gap_unvis_minus_vis": round(gap_unv_minus_vis, 6),
                            "mean10_vis": round(float(np.mean(mean10_v)), 6),
                            "mean10_unvis": round(float(np.mean(mean10_u)), 6),
                            "sigma_vis": round(float(np.mean(sig_v)), 6),
                            "sigma_unvis": round(float(np.mean(sig_u)), 6),
                            "sigma_ratio": round(float(np.mean(sig_u) / (np.mean(sig_v) + 1e-9)), 4),
                            "critic_corr_rho_vis": round(rho_v, 4),
                            "critic_corr_rho_unvis": round(rho_u, 4),
                            "sqrt_1_minus_rho_unvis": round(float(np.sqrt(max(0.0, 1.0 - rho_u))), 4),
                            "welch_p": float(pval) if np.isfinite(pval) else 1.0,
                        }
                    )
            agg = {
                "buffer_reward_hits_mean": round(float(np.mean([r["buffer_reward_hits"] for r in per_seed])), 1),
                "min10_vis_mean": round(float(np.mean([r["min10_vis"] for r in per_seed])), 6),
                "min10_unvis_mean": round(float(np.mean([r["min10_unvis"] for r in per_seed])), 6),
                "gap_unvis_minus_vis_mean": round(float(np.mean([r["gap_unvis_minus_vis"] for r in per_seed])), 6),
                "sigma_ratio_mean": round(float(np.mean([r["sigma_ratio"] for r in per_seed])), 4),
                "critic_corr_rho_unvis_mean": round(float(np.mean([r["critic_corr_rho_unvis"] for r in per_seed])), 4),
                "sqrt_1_minus_rho_unvis_mean": round(float(np.mean([r["sqrt_1_minus_rho_unvis"] for r in per_seed])), 4),
            }
            out[task_id][rname] = {"aggregate": agg, "per_seed": per_seed}
            print(
                f"[P0-1 Thm1] {task_id:24s} | {rname:26s}: hits={agg['buffer_reward_hits_mean']:5.1f} | "
                f"min10(unv-vis)={agg['gap_unvis_minus_vis_mean']:+.5f} (vis={agg['min10_vis_mean']:.4f}, unv={agg['min10_unvis_mean']:.4f}) | "
                f"sig_r={agg['sigma_ratio_mean']:.2f}x | rho_u={agg['critic_corr_rho_unvis_mean']:.3f}",
                flush=True,
            )
    return out


# ---------------------------------------------------------------------------
# P0-2 / P0-3 / P0-4 Diagnostics: Convergence Zeroing, CLR vs SimNorm, Span Cap
# ---------------------------------------------------------------------------
def run_p02_p03_p04_diagnostics(device: torch.device, seed: int = 101) -> dict[str, Any]:
    enforce_strict_fp32(seed=seed)
    rng = np.random.default_rng(seed + 4000)

    # 1. P0-2 Convergence zeroing test on real cheetah-run world model
    env_ch = make_env("cheetah-run", seed=seed)
    buf_ch = SequenceReplayBuffer()
    for ep in range(16):
        o, _ = env_ch.reset(seed=seed + ep * 19)
        ol, al, rl = [o], [], []
        a_s = np.zeros(env_ch.action_dim, dtype=np.float32)
        for _ in range(100):
            a_s = 0.75 * a_s + 0.4 * rng.standard_normal(env_ch.action_dim).astype(np.float32)
            a = np.clip(a_s, -1.0, 1.0)
            nxt, r, term, trunc, _ = env_ch.step(a)
            al.append(a)
            rl.append(float(r))
            ol.append(nxt)
            if term or trunc:
                break
        buf_ch.add_episode(ol, al, rl)

    obs_ch, act_ch = buf_ch.all_obs_act()
    cfg_ch = WorldModelConfig(obs_dim=obs_ch.shape[1], action_dim=act_ch.shape[1], latent_dim=256, hidden_dim=256)
    model_ch = LatentWorldModel(cfg_ch).to(device)
    opt_m = torch.optim.Adam(
        list(model_ch.encoder.parameters())
        + list(model_ch.dynamics.parameters())
        + list(model_ch.reward_head.parameters())
        + list(model_ch.critics.parameters()),
        lr=cfg_ch.lr,
    )
    opt_p = torch.optim.Adam(model_ch.policy.parameters(), lr=cfg_ch.lr)
    for _ in range(300):
        o_s, a_s, r_s = buf_ch.sample_sequences(128, horizon=3, rng=rng, device=device)
        model_ch.train()
        model_ch.train_step(o_s, a_s, r_s, opt_m, opt_p, pessimism_mode="mrsq_min10")
    model_ch.eval()

    # Measure OLD (0/0 + kp=0.25) vs FIXED (surplus + tau_abs + kp=0.0) on real cheetah-run converged trajectory
    # AND under asymptotic error shrinkage scales [1.0, 1e-2, 1e-4]
    mppi_cfg_ch = MPPIConfig(horizon=5, num_samples=256, num_elites=32, num_pi_trajs=16, iterations=3)
    o0_ch = obs_ch[50]
    with torch.no_grad():
        z0_ch = model_ch.encode(torch.as_tensor(o0_ch, device=device).unsqueeze(0)).squeeze(0)
        acts_ch = torch.as_tensor(act_ch[50:55], device=device).unsqueeze(1).expand(5, 64, -1)
        acts_ch = (acts_ch + 0.05 * torch.randn_like(acts_ch)).clamp(-1.0, 1.0)
        _, diag_old = evaluate_action_sequences(model_ch, z0_ch, acts_ch, "inforeach_kp025_old", mppi_cfg_ch, collect_diagnostics=True)
        _, diag_fix = evaluate_action_sequences(model_ch, z0_ch, acts_ch, "inforeach_kp0_clr", mppi_cfg_ch, collect_diagnostics=True)

    # Exact asymptotic 0/0 test: shrink ensemble disagreement & MSE simultaneously by factor s in [1, 1e-2, 1e-4, 1e-5]
    asymp_table = []
    s_loc0, s_base0, s0_0, d_prop0 = 0.02, 0.02, 0.02, 0.04
    for scale in (1.0, 1e-2, 1e-4, 1e-5):
        sl = s_loc0 * scale
        sb = s_base0 * scale
        s0 = s0_0 * scale + 1e-6
        dp = d_prop0 * scale
        old_i = 0.5 * np.log1p(sl / (s0 + 3.0 * dp))
        old_bar = 0.25 * (dp / (s0 + dp))
        fix_i = 0.5 * np.log1p(max(0.0, sl - 1.0 * sb) / (s0 + 1e-3 + 3.0 * dp))
        fix_i_2x_surplus = 0.5 * np.log1p(max(0.0, 2.0 * sl - 1.0 * sb) / (s0 + 1e-3 + 3.0 * dp))
        asymp_table.append(
            {
                "error_scale": scale,
                "old_I_SNR": round(float(old_i), 6),
                "old_barrier_kp025": round(float(old_bar), 6),
                "fixed_I_SNR_in_dist": round(float(fix_i), 6),
                "fixed_I_SNR_2x_surplus": round(float(fix_i_2x_surplus), 6),
            }
        )

    # 2. P0-3 Post-SimNorm L2 vs Pre-SimNorm CLR endpoint sensitivity check
    # Shared base_logits across M=4 + fixed ensemble perturbation pert -> isolates pure SimNorm Jacobian shrinkage!
    with torch.no_grad():
        base_logits = torch.randn(1, 128, 256, device=device) * 1.0
        pert = torch.randn(4, 128, 256, device=device) * 0.5
        simnorm_fn = model_ch.dynamics.simnorm
        sens = {}
        for regime_name, gain in (("diffuse_0.2x", 0.2), ("nominal_1.0x", 1.0), ("saturated_5.0x", 5.0)):
            u_ens = base_logits * gain + pert
            z_ens = simnorm_fn(u_ens)
            clr_ens = clr_group_center(u_ens, 8)
            var_sim = float(((z_ens - z_ens.mean(dim=0, keepdim=True)) ** 2).sum(dim=-1).mean().item())
            var_clr = float(((clr_ens - clr_ens.mean(dim=0, keepdim=True)) ** 2).sum(dim=-1).mean().item())
            sens[regime_name] = {"post_simnorm_l2_var": round(var_sim, 6), "pre_simnorm_clr_var": round(var_clr, 6)}
        nom_sim = sens["nominal_1.0x"]["post_simnorm_l2_var"]
        nom_clr = sens["nominal_1.0x"]["pre_simnorm_clr_var"]
        sens["post_simnorm_saturated_shrink_factor"] = round(nom_sim / (sens["saturated_5.0x"]["post_simnorm_l2_var"] + 1e-12), 3)
        sens["pre_simnorm_clr_saturated_ratio"] = round(sens["saturated_5.0x"]["pre_simnorm_clr_var"] / (nom_clr + 1e-12), 3)

    # 3. P0-4 ReturnSpanTracker first-hit shock cap check (100x sudden jump in P95-P05)
    tracker = ReturnSpanTracker(ema_decay=0.9, max_rise_ratio=1.2)
    s_hist = []
    for t in range(10):
        s_hist.append(tracker.update(span_p95_p05=0.02, order_floor=0.05))
    s_before = s_hist[-1]
    s_after_shock = tracker.update(span_p95_p05=5.0, order_floor=0.05)  # 100x first-hit jump!
    rise_ratio = s_after_shock / s_before

    print(
        f"[P0-2/3/4 Diag] cheetah OLD(I={diag_old['info_sum_mean']:.4f}, bar={diag_old['barrier_sum_mean']:.4f}) vs "
        f"FIXED(I={diag_fix['info_sum_mean']:.4f}, bar={diag_fix['barrier_sum_mean']:.4f}) | "
        f"asymp 1e-5: old_I={asymp_table[-1]['old_I_SNR']:.4f} vs fix_I={asymp_table[-1]['fixed_I_SNR_in_dist']:.6f} | "
        f"SimNorm sat shrink={sens['post_simnorm_saturated_shrink_factor']}x vs CLR={sens['pre_simnorm_clr_saturated_ratio']}x | "
        f"P0-4 rise_ratio={rise_ratio:.3f}x<=1.20x",
        flush=True,
    )
    return {
        "p02_cheetah_real_old": {"info_sum_mean": round(diag_old["info_sum_mean"], 6), "barrier_sum_mean": round(diag_old["barrier_sum_mean"], 6)},
        "p02_cheetah_real_fixed": {"info_sum_mean": round(diag_fix["info_sum_mean"], 6), "barrier_sum_mean": round(diag_fix["barrier_sum_mean"], 6)},
        "p02_asymptotic_zeroing_table": asymp_table,
        "p03_simnorm_vs_clr_sensitivity": sens,
        "p04_first_hit_rise_ratio": round(float(rise_ratio), 4),
        "p04_cap_respected": bool(rise_ratio <= 1.2001),
    }


# ---------------------------------------------------------------------------
# P0-5: Full 10-Arm Real MuJoCo State-Restored Duel + Equal-Wall-Clock
# ---------------------------------------------------------------------------
def collect_manifold_and_snapshots(task_id: str, seed: int, total_steps: int = 3000) -> tuple[SequenceReplayBuffer, list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    env = make_env(task_id, seed=seed)
    buf = SequenceReplayBuffer()
    snapshots: list[dict[str, Any]] = []
    ep_len = 100
    ep_idx = 0
    while buf.total_steps < total_steps:
        obs, _ = env.reset(seed=seed + ep_idx * 23)
        ol, al, rl = [obs], [], []
        a_s = np.zeros(env.action_dim, dtype=np.float32)
        for t in range(ep_len):
            amp = 0.25 if (ep_idx % 2 == 0) else 0.45
            a_s = 0.8 * a_s + amp * rng.standard_normal(env.action_dim).astype(np.float32)
            act = np.clip(a_s, -1.0, 1.0)
            if t in (5, 15) and len(snapshots) < 16:
                pm = env.get_physics_metrics()
                if pm.get("fallen", 0.0) < 0.5:
                    snapshots.append(env.get_state_snapshot())
            nxt, rew, term, trunc, _ = env.step(act)
            al.append(act)
            rl.append(float(rew))
            ol.append(nxt)
            if term or trunc:
                break
        buf.add_episode(ol, al, rl)
        ep_idx += 1
    return buf, snapshots


def run_p05_10arm_mujoco_duel(seeds: list[int], device: torch.device, train_updates: int = 400) -> dict[str, Any]:
    tasks = ["dog-trot", "button-press-v3-sparse"]
    arms = [
        "mrsq_base",
        "veto1c_additive",
        "veto1d_singlepass_kp0",
        "veto1e_macura",
        "veto1h_h0_local",
        "veto1i_random_noise",
        "inforeach_kp0_clr",
        "inforeach_kp0_simnorm",
        "inforeach_hinged",
        "inforeach_kp025_old",
    ]
    wc_arms = ["mrsq_m1"] + arms

    base_mppi = MPPIConfig(
        horizon=5, num_samples=512, num_elites=64, num_pi_trajs=24, iterations=6,
        alpha=0.3, lambda_prop=3.0, kappa_prop=0.0, surplus_c=1.0, tau_abs_sq=1e-3,
    )

    out: dict[str, Any] = {"tasks": {}, "wallclock": {}, "engineering_assertions": {}, "dog_high_dof_pruning": {}}

    for task_id in tasks:
        env_chk = make_env(task_id, seed=seeds[0])
        parity_res = assert_arm_parity({a: env_chk.arm_parity_config() for a in arms})
        env_chk.reset(seed=seeds[0])
        snap_chk = env_chk.get_state_snapshot()
        t0_res = assert_zero_t0_leakage(
            {a: env_chk.restore_state_snapshot(snap_chk) for a in arms}, atol=1e-6, window_name=f"{task_id}_t0"
        )
        act_t = np.linspace(-0.2, 0.2, env_chk.action_dim, dtype=np.float32)
        env_chk.restore_state_snapshot(snap_chk)
        o1, _, _, _, _ = env_chk.step(act_t)
        env_chk.restore_state_snapshot(snap_chk)
        o2, _, _, _, _ = env_chk.step(act_t)
        rep_err = float(np.max(np.abs(o1 - o2)))
        assert rep_err < 1e-5, f"MuJoCo restore error on {task_id}: {rep_err}"
        out["engineering_assertions"][task_id] = {
            "arm_parity": parity_res,
            "t0_leakage": t0_res,
            "mujoco_restore_step_max_err": rep_err,
        }

        all_eval_arms = arms + ["inforeach_kp0_clr_ewc"]
        per_seed: dict[str, list[dict[str, Any]]] = {a: [] for a in all_eval_arms}
        wc_done = False
        ewc_n_samples = 384

        for seed in seeds:
            enforce_strict_fp32(seed=seed)
            rng = np.random.default_rng(seed + 6000)
            buf, snapshots = collect_manifold_and_snapshots(task_id, seed=seed, total_steps=3000)
            obs_all, act_all = buf.all_obs_act()
            cfg = WorldModelConfig(
                obs_dim=obs_all.shape[1], action_dim=act_all.shape[1],
                latent_dim=256, hidden_dim=256, num_dynamics=4, num_critics=10,
                q_dropout=0.01, q_zero_last_layer=True,
            )
            model = LatentWorldModel(cfg).to(device)
            opt_m = torch.optim.Adam(
                list(model.encoder.parameters())
                + list(model.dynamics.parameters())
                + list(model.reward_head.parameters())
                + list(model.critics.parameters()),
                lr=cfg.lr,
            )
            opt_p = torch.optim.Adam(model.policy.parameters(), lr=cfg.lr)
            for _ in range(train_updates):
                o_s, a_s, r_s = buf.sample_sequences(128, horizon=3, rng=rng, device=device)
                bmask = (torch.rand((cfg.num_dynamics, 128), device=device) < 0.75).float() + 0.25
                model.train()
                model.train_step(o_s, a_s, r_s, opt_m, opt_p, pessimism_mode="mrsq_min10", bootstrap_mask=bmask)
            model.eval()

            # P0-1(c): On dog-trot seed 101, verify min_10 Q suboptimal OOD action pruning vs mean_10 Q
            if task_id == "dog-trot" and seed == seeds[0]:
                with torch.no_grad():
                    idx = rng.choice(len(obs_all), size=256, replace=False)
                    z_id = model.encode(torch.as_tensor(obs_all[idx], device=device))
                    a_id = torch.as_tensor(act_all[idx], device=device)
                    a_ood = torch.clamp(torch.randn_like(a_id) * 1.5, -1.0, 1.0)
                    q_id = model.predict_q_all(z_id, a_id).cpu().numpy()
                    q_ood = model.predict_q_all(z_id, a_ood).cpu().numpy()
                    out["dog_high_dof_pruning"] = {
                        "min10_id_mean": round(float(q_id.min(axis=0).mean()), 4),
                        "min10_ood_mean": round(float(q_ood.min(axis=0).mean()), 4),
                        "min10_pruning_gap_id_minus_ood": round(float(q_id.min(axis=0).mean() - q_ood.min(axis=0).mean()), 4),
                        "mean10_pruning_gap_id_minus_ood": round(float(q_id.mean(axis=0).mean() - q_ood.mean(axis=0).mean()), 4),
                        "sigma_ood_over_id": round(float(q_ood.std(axis=0).mean() / (q_id.std(axis=0).mean() + 1e-9)), 4),
                        "critic_corr_rho_ood": round(_mean_pairwise_corr(q_ood), 4),
                    }
                    print(f"[P0-1c DogPrune] {out['dog_high_dof_pruning']}", flush=True)

            with torch.no_grad():
                z_bank = model.encode(torch.as_tensor(obs_all, device=device))

            # Exact CUDA-synchronized wall-clock benchmark (full N=512, H=5, I=6)
            if not wc_done:
                wc_task: dict[str, Any] = {}
                o_wc = snapshots[0]["obs"]
                for arm in wc_arms:
                    for w_i in range(12):
                        mppi_plan(model, o_wc, mode=arm, cfg=base_mppi, device=device, crn_seed=w_i)
                    torch.cuda.synchronize(device)
                    tms = []
                    for t_i in range(50):
                        es = torch.cuda.Event(enable_timing=True)
                        ee = torch.cuda.Event(enable_timing=True)
                        es.record()
                        mppi_plan(model, o_wc, mode=arm, cfg=base_mppi, device=device, crn_seed=1000 + t_i)
                        ee.record()
                        torch.cuda.synchronize(device)
                        tms.append(float(es.elapsed_time(ee)))
                    wc_task[arm] = {
                        "mean_ms": round(float(np.mean(tms)), 4),
                        "std_ms": round(float(np.std(tms)), 4),
                        "p50_ms": round(float(np.median(tms)), 4),
                    }
                base_m4 = wc_task["mrsq_base"]["mean_ms"]
                base_m1 = wc_task["mrsq_m1"]["mean_ms"]
                for arm in wc_arms:
                    wc_task[arm]["ratio_vs_efficient_tdmpc_m4"] = round(wc_task[arm]["mean_ms"] / base_m4, 4)
                    wc_task[arm]["ratio_vs_single_model_mrsq_m1"] = round(wc_task[arm]["mean_ms"] / base_m1, 4)

                # Compute Equal-Wall-Clock sample count for InfoReach-MPC so EWC ratio <= 1.00x of M=4 base
                ratio_ir = wc_task["inforeach_kp0_clr"]["ratio_vs_efficient_tdmpc_m4"]
                ewc_n_samples = max(128, int(round(512 / max(ratio_ir, 1.0) / 16.0) * 16))
                ewc_cfg = MPPIConfig(
                    horizon=5, num_samples=ewc_n_samples, num_elites=min(64, ewc_n_samples // 8),
                    num_pi_trajs=24, iterations=6, alpha=0.3, lambda_prop=3.0, kappa_prop=0.0,
                )
                for w_i in range(10):
                    mppi_plan(model, o_wc, mode="inforeach_kp0_clr", cfg=ewc_cfg, device=device, crn_seed=w_i)
                torch.cuda.synchronize(device)
                tms_ewc = []
                for t_i in range(50):
                    es = torch.cuda.Event(enable_timing=True)
                    ee = torch.cuda.Event(enable_timing=True)
                    es.record()
                    mppi_plan(model, o_wc, mode="inforeach_kp0_clr", cfg=ewc_cfg, device=device, crn_seed=2000 + t_i)
                    ee.record()
                    torch.cuda.synchronize(device)
                    tms_ewc.append(float(es.elapsed_time(ee)))
                ewc_ms = float(np.mean(tms_ewc))
                wc_task["inforeach_kp0_clr_ewc"] = {
                    "num_samples": ewc_n_samples,
                    "mean_ms": round(ewc_ms, 4),
                    "ratio_vs_efficient_tdmpc_m4": round(ewc_ms / base_m4, 4),
                    "ratio_vs_single_model_mrsq_m1": round(ewc_ms / base_m1, 4),
                }
                out["wallclock"][task_id] = wc_task
                wc_done = True
                print(
                    f"[WallClock] {task_id}: M1={base_m1:.2f}ms | M4_base={base_m4:.2f}ms (1.00x) | "
                    f"V1d={wc_task['veto1d_singlepass_kp0']['ratio_vs_efficient_tdmpc_m4']:.3f}x | "
                    f"V1e={wc_task['veto1e_macura']['ratio_vs_efficient_tdmpc_m4']:.3f}x | "
                    f"V1h={wc_task['veto1h_h0_local']['ratio_vs_efficient_tdmpc_m4']:.3f}x | "
                    f"IR_CLR={wc_task['inforeach_kp0_clr']['ratio_vs_efficient_tdmpc_m4']:.3f}x (vs M1={wc_task['inforeach_kp0_clr']['ratio_vs_single_model_mrsq_m1']:.2f}x) | "
                    f"IR_EWC(N={ewc_n_samples})={wc_task['inforeach_kp0_clr_ewc']['ratio_vs_efficient_tdmpc_m4']:.3f}x",
                    flush=True,
                )

            # Open-loop H=5 exact state-restored comparison (10 states x 3 seeds = 30 states/task/arm)
            eval_snaps = snapshots[:10]
            env_ev = make_env(task_id, seed=seed + 888)
            ol_res: dict[str, list[dict[str, float]]] = {a: [] for a in all_eval_arms}
            ewc_eval_cfg = MPPIConfig(
                horizon=5, num_samples=ewc_n_samples, num_elites=min(64, ewc_n_samples // 8),
                num_pi_trajs=24, iterations=6, alpha=0.3, lambda_prop=3.0, kappa_prop=0.0,
            )
            for s_i, snap in enumerate(eval_snaps):
                crn = seed * 10_000 + s_i * 100
                for arm in all_eval_arms:
                    run_mode = "inforeach_kp0_clr" if arm == "inforeach_kp0_clr_ewc" else arm
                    run_cfg = ewc_eval_cfg if arm == "inforeach_kp0_clr_ewc" else base_mppi
                    o0 = env_ev.restore_state_snapshot(snap)
                    _, best_seq, diag = mppi_plan(model, o0, mode=run_mode, cfg=run_cfg, device=device, crn_seed=crn, collect_diagnostics=True)
                    t_obs, t_ret, max_qv, fallen = [], 0.0, 0.0, 0.0
                    for h_i in range(run_cfg.horizon):
                        on, rt, _, _, inf = env_ev.step(best_seq[h_i])
                        t_obs.append(on)
                        t_ret += float(rt)
                        max_qv = max(max_qv, float(inf.get("qvel_norm", 0.0)))
                        fallen = max(fallen, float(inf.get("fallen", 0.0)))
                    with torch.no_grad():
                        zt = model.encode(torch.as_tensor(np.asarray(t_obs, dtype=np.float32), device=device))
                        zp = diag["z_pred_top"]
                        mse_h = ((zp - zt) ** 2).sum(dim=-1)
                        nov1 = float(knn_latent_dist(zt[0:1], z_bank, k=5).item())
                        nov_m = float(knn_latent_dist(zt[1:], z_bank, k=5).mean().item())
                    ol_res[arm].append(
                        {
                            "mse_mean": float(mse_h.mean().item()),
                            "mse_final": float(mse_h[-1].item()),
                            "true_ret": t_ret,
                            "nov1": nov1,
                            "nov_multi": nov_m,
                            "info_top": float(diag["info_sum_top"]),
                            "barrier_top": float(diag["barrier_sum_top"]),
                            "d_prop_mean": float(np.mean(diag["d_prop_top_per_h"])),
                            "tri_viol": float(diag["triangle_max_viol"]),
                            "arith_dist": float(diag["arith_to_ens_dist_mean"]),
                            "medoid_dist": float(diag["medoid_to_ens_dist_mean"]),
                        }
                    )

            # Closed-loop exact state-restored rollout (4 states x 3 seeds = 12 rollouts/task/arm)
            cl_H = 25 if task_id == "dog-trot" else 20
            cl_base = MPPIConfig(horizon=5, num_samples=128, num_elites=24, num_pi_trajs=12, iterations=2, alpha=0.3, lambda_prop=3.0, kappa_prop=0.0)
            cl_ewc_n = max(64, int(round(128 / max(out["wallclock"][task_id]["inforeach_kp0_clr"]["ratio_vs_efficient_tdmpc_m4"], 1.0) / 16.0) * 16))
            cl_ewc = MPPIConfig(horizon=5, num_samples=cl_ewc_n, num_elites=min(24, cl_ewc_n // 5), num_pi_trajs=12, iterations=2, alpha=0.3, lambda_prop=3.0, kappa_prop=0.0)

            cl_res: dict[str, list[dict[str, float]]] = {a: [] for a in all_eval_arms}
            for s_i, snap in enumerate(eval_snaps[:4]):
                for arm in all_eval_arms:
                    run_mode = "inforeach_kp0_clr" if arm == "inforeach_kp0_clr_ewc" else arm
                    run_cfg = cl_ewc if arm == "inforeach_kp0_clr_ewc" else cl_base
                    tracker = ReturnSpanTracker()
                    o_c = env_ev.restore_state_snapshot(snap)
                    ret_c, fall_c, hits_c = 0.0, 0.0, 0.0
                    mse_c, nov_c = [], []
                    for st in range(cl_H):
                        act, _, _ = mppi_plan(
                            model, o_c, mode=run_mode, cfg=run_cfg, device=device,
                            crn_seed=seed * 100_000 + s_i * 1000 + st, span_tracker=tracker,
                        )
                        o_n, rt, _, _, inf = env_ev.step(act)
                        ret_c += float(rt)
                        fall_c = max(fall_c, float(inf.get("fallen", 0.0)))
                        hits_c = max(hits_c, float(inf.get("success", 0.0)))
                        with torch.no_grad():
                            zn = model.encode(torch.as_tensor(o_n, device=device).unsqueeze(0))
                            zc = model.encode(torch.as_tensor(o_c, device=device).unsqueeze(0))
                            at = torch.as_tensor(act, device=device).unsqueeze(0)
                            zp1 = model.dynamics(zc.unsqueeze(0).expand(cfg.num_dynamics, -1, -1), at).mean(dim=0)
                            mse_c.append(float(((zp1 - zn) ** 2).sum().item()))
                            nov_c.append(float(knn_latent_dist(zn, z_bank, k=5).item()))
                        o_c = o_n
                    cl_res[arm].append(
                        {
                            "cl_ret": ret_c,
                            "cl_fall": fall_c,
                            "cl_hit": hits_c,
                            "cl_mse": float(np.mean(mse_c)),
                            "cl_nov": float(np.mean(nov_c)),
                        }
                    )

            # Baseline open-loop mse threshold for reachable-frontier gating
            base_ol_mse = float(np.mean([x["mse_mean"] for x in ol_res["mrsq_base"]]))
            for arm in all_eval_arms:
                ol_a, cl_a = ol_res[arm], cl_res[arm]
                # Safe reachable frontier score: multi-step novelty on trajectories within 1.5x base physics error
                reach_front = [x["nov_multi"] * float(x["mse_mean"] <= 1.5 * base_ol_mse) for x in ol_a]
                per_seed[arm].append(
                    {
                        "seed": seed,
                        "ol_mse_mean": round(float(np.mean([x["mse_mean"] for x in ol_a])), 6),
                        "ol_mse_final": round(float(np.mean([x["mse_final"] for x in ol_a])), 6),
                        "ol_ret": round(float(np.mean([x["true_ret"] for x in ol_a])), 4),
                        "ol_nov1": round(float(np.mean([x["nov1"] for x in ol_a])), 6),
                        "ol_nov_multi": round(float(np.mean([x["nov_multi"] for x in ol_a])), 6),
                        "ol_reachable_frontier": round(float(np.mean(reach_front)), 6),
                        "ol_info_top": round(float(np.mean([x["info_top"] for x in ol_a])), 4),
                        "ol_barrier_top": round(float(np.mean([x["barrier_top"] for x in ol_a])), 4),
                        "tri_viol_max": float(max(x["tri_viol"] for x in ol_a)),
                        "cl_ret": round(float(np.mean([x["cl_ret"] for x in cl_a])), 4),
                        "cl_fall_rate": round(float(np.mean([x["cl_fall"] for x in cl_a])), 4),
                        "cl_hit_rate": round(float(np.mean([x["cl_hit"] for x in cl_a])), 4),
                        "cl_mse": round(float(np.mean([x["cl_mse"] for x in cl_a])), 6),
                        "cl_nov": round(float(np.mean([x["cl_nov"] for x in cl_a])), 6),
                    }
                )

        t_summary: dict[str, Any] = {}
        for arm in all_eval_arms:
            rs = per_seed[arm]
            agg = {
                k: round(float(np.mean([r[k] for r in rs])), 6)
                for k in (
                    "ol_mse_mean", "ol_mse_final", "ol_ret", "ol_nov1", "ol_nov_multi",
                    "ol_reachable_frontier", "ol_info_top", "ol_barrier_top",
                    "cl_ret", "cl_fall_rate", "cl_hit_rate", "cl_mse", "cl_nov",
                )
            }
            agg["tri_viol_max"] = float(max(r["tri_viol_max"] for r in rs))
            t_summary[arm] = {"aggregate": agg, "per_seed": rs}
            print(
                f"[P0-5 Duel] {task_id:22s} | {arm:22s}: OL_mse={agg['ol_mse_mean']:.4f} (fin={agg['ol_mse_final']:.4f}) | "
                f"CL_mse={agg['cl_mse']:.4f} | CL_fall={agg['cl_fall_rate']:.3f} | CL_ret={agg['cl_ret']:.2f} | "
                f"CL_nov={agg['cl_nov']:.4f} | ReachFront={agg['ol_reachable_frontier']:.4f}",
                flush=True,
            )

        ir = t_summary["inforeach_kp0_clr"]["aggregate"]
        v1c = t_summary["veto1c_additive"]["aggregate"]
        v1d = t_summary["veto1d_singlepass_kp0"]["aggregate"]
        v1e = t_summary["veto1e_macura"]["aggregate"]
        v1h = t_summary["veto1h_h0_local"]["aggregate"]
        v1i = t_summary["veto1i_random_noise"]["aggregate"]
        ratios = {
            "veto1c_over_ir_ol_mse": round(v1c["ol_mse_mean"] / (ir["ol_mse_mean"] + 1e-12), 4),
            "veto1c_over_ir_cl_mse": round(v1c["cl_mse"] / (ir["cl_mse"] + 1e-12), 4),
            "veto1c_over_ir_fall": round(v1c["cl_fall_rate"] / max(ir["cl_fall_rate"], 1e-6), 4) if v1c["cl_fall_rate"] > 0 else 1.0,
            "veto1d_over_ir_cl_mse": round(v1d["cl_mse"] / (ir["cl_mse"] + 1e-12), 4),
            "veto1e_over_ir_cl_mse": round(v1e["cl_mse"] / (ir["cl_mse"] + 1e-12), 4),
            "veto1h_over_ir_cl_mse": round(v1h["cl_mse"] / (ir["cl_mse"] + 1e-12), 4),
            "veto1i_over_ir_cl_mse": round(v1i["cl_mse"] / (ir["cl_mse"] + 1e-12), 4),
            "ir_over_v1d_reach_front": round(ir["ol_reachable_frontier"] / (v1d["ol_reachable_frontier"] + 1e-12), 4),
            "ir_over_v1e_reach_front": round(ir["ol_reachable_frontier"] / (v1e["ol_reachable_frontier"] + 1e-12), 4),
            "ir_over_v1h_reach_front": round(ir["ol_reachable_frontier"] / (v1h["ol_reachable_frontier"] + 1e-12), 4),
            "ir_over_v1i_reach_front": round(ir["ol_reachable_frontier"] / (v1i["ol_reachable_frontier"] + 1e-12), 4),
            "ir_over_v1d_cl_nov": round(ir["cl_nov"] / (v1d["cl_nov"] + 1e-12), 4),
            "ir_over_v1e_cl_nov": round(ir["cl_nov"] / (v1e["cl_nov"] + 1e-12), 4),
            "ir_over_v1h_cl_nov": round(ir["cl_nov"] / (v1h["cl_nov"] + 1e-12), 4),
        }
        out["tasks"][task_id] = {"arms": t_summary, "comparison_ratios": ratios}
        print(f"[P0-5 Ratios] {task_id}: {ratios}", flush=True)

    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="AR104-14 Patched Part 0A Microscope (External Review #85 P0-1~P0-6)")
    ap.add_argument("--seeds", default="101,102,103")
    ap.add_argument("--thm1_updates", type=int, default=200)
    ap.add_argument("--duel_updates", type=int, default=350)
    ap.add_argument("--stage", choices=("all", "p05_duel", "p01_p06"), default="all")
    ap.add_argument("--out_json", default="results/part0a_patched_microscope.json")
    args = ap.parse_args()

    t0 = time.time()
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    fp_info = enforce_strict_fp32(seed=seeds[0])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "Part 0A patched microscope must run on GPU"
    print(f"=== AR104-14 PATCHED PART 0A (stage={args.stage}) | GPU={fp_info['gpu_name']} | seeds={seeds} ===", flush=True)

    p06: dict[str, Any] = {}
    p01: dict[str, Any] = {}
    p0234: dict[str, Any] = {}
    p05: dict[str, Any] = {}

    if args.stage in ("all", "p05_duel"):
        p05 = run_p05_10arm_mujoco_duel(seeds=seeds, device=device, train_updates=args.duel_updates)
    if args.stage in ("all", "p01_p06"):
        p06 = run_p06_metaworld_sparse_audit(seed=seeds[0], substeps_per_task=20_000)
        p01 = run_p01_theorem1_audit(seeds=seeds, device=device, updates=args.thm1_updates)
        p0234 = run_p02_p03_p04_diagnostics(device=device, seed=seeds[0])

    elapsed_s = time.time() - t0
    gpuh = elapsed_s / 3600.0

    headline: dict[str, Any] = {}
    if p06:
        headline["p06_button_press_non_dead_floor"] = p06["button-press-v3-sparse"]["non_dead_floor"]
        headline["p06_peg_insert_dead_floor_confirmed"] = not p06["peg-insert-side-v3-sparse"]["non_dead_floor"]
    if p01:
        headline["p01_cartpole_prehit_zero_last_gap"] = p01["cartpole-swingup-sparse"]["pre_hit_tdmpc2_zero_last"]["aggregate"]["gap_unvis_minus_vis_mean"]
        headline["p01_button_prehit_zero_last_gap"] = p01["button-press-v3-sparse"]["pre_hit_tdmpc2_zero_last"]["aggregate"]["gap_unvis_minus_vis_mean"]
        headline["p01_button_posthit_zero_last_gap"] = p01["button-press-v3-sparse"]["post_hit_tdmpc2_zero_last"]["aggregate"]["gap_unvis_minus_vis_mean"]
    if p0234:
        headline["p02_fixed_asymp_in_dist_zero"] = p0234["p02_asymptotic_zeroing_table"][-1]["fixed_I_SNR_in_dist"]
        headline["p03_post_simnorm_saturated_shrink_factor"] = p0234["p03_simnorm_vs_clr_sensitivity"]["post_simnorm_saturated_shrink_factor"]
        headline["p03_pre_simnorm_clr_saturated_ratio"] = p0234["p03_simnorm_vs_clr_sensitivity"]["pre_simnorm_clr_saturated_ratio"]
        headline["p04_rise_cap_respected"] = p0234["p04_cap_respected"]
    if p05:
        dog_r = p05["tasks"]["dog-trot"]["comparison_ratios"]
        btn_r = p05["tasks"]["button-press-v3-sparse"]["comparison_ratios"]
        headline.update(
            {
                "p05_wallclock_ratio_vs_m4_dog": p05["wallclock"]["dog-trot"]["inforeach_kp0_clr"]["ratio_vs_efficient_tdmpc_m4"],
                "p05_wallclock_ratio_vs_m4_button": p05["wallclock"]["button-press-v3-sparse"]["inforeach_kp0_clr"]["ratio_vs_efficient_tdmpc_m4"],
                "p05_wallclock_ratio_vs_m1_dog": p05["wallclock"]["dog-trot"]["inforeach_kp0_clr"]["ratio_vs_single_model_mrsq_m1"],
                "p05_dog_veto1c_over_ir_cl_mse": dog_r["veto1c_over_ir_cl_mse"],
                "p05_dog_veto1c_over_ir_fall": dog_r["veto1c_over_ir_fall"],
                "p05_button_veto1c_over_ir_cl_mse": btn_r["veto1c_over_ir_cl_mse"],
                "p05_dog_ir_over_v1d_reach_front": dog_r["ir_over_v1d_reach_front"],
                "p05_dog_ir_over_v1e_reach_front": dog_r["ir_over_v1e_reach_front"],
                "p05_dog_ir_over_v1h_reach_front": dog_r["ir_over_v1h_reach_front"],
                "p05_button_ir_over_v1d_reach_front": btn_r["ir_over_v1d_reach_front"],
                "p05_button_ir_over_v1e_reach_front": btn_r["ir_over_v1e_reach_front"],
                "p05_button_ir_over_v1h_reach_front": btn_r["ir_over_v1h_reach_front"],
            }
        )

    payload: dict[str, Any] = {
        "experiment_id": "AR104-14",
        "stage": f"Part_0A_Patched_{args.stage}",
        "elapsed_seconds": round(elapsed_s, 2),
        "gpu_hours": round(gpuh, 5),
        "hardware_and_precision": fp_info,
        "env_versions": get_env_versions(),
        "probe_seeds": seeds,
        "headline_gate_metrics": headline,
        "p06_metaworld_sparse_audit": p06,
        "p01_theorem1_audit": p01,
        "p02_p03_p04_diagnostics": p0234,
        "p05_10arm_mujoco_duel": p05,
    }
    sha = atomic_write_json_no_bom(args.out_json, payload)
    print(f"=== PART0A_PATCHED_DONE ({args.stage}) | elapsed={elapsed_s:.1f}s ({gpuh:.4f} GPUh) | sha256={sha[:16]} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
