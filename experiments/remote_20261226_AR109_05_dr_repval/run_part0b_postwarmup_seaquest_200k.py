"""Part 0b Final Binary Falsification Gate for AR109-05 (DR-RepVal):
Post-Warmup Atari-100k Seaquest 200k-Frame (50k data steps / ~6,242 updates) Single-Checkpoint Microscope.

Strict torch.float32, allow_tf32=False, compile=False, probe_seed=101, <= 0.55 GPUh.
Does NOT modify existing part0_dr_repval_checks.json or part0_stored_latent_alignment.json.
Saves 200k-frame R2-Dreamer checkpoint (.pt) to remote fixed path for HF archival (excluded from Git).

Unconditional Binary Falsification Gates (ALL 3 must pass to unlock Stage-0a; ANY failure => STOP_FALSIFIED):
  (a) corr(true A_B^pi, model A_hat_soft) >= 0.25
  (b) DR-RepVal MC RMSE net reduction vs 5-line Veto1b_Plain_BootVTrace >= 3.0% AND beats B0_Default_RepVal
  (c) Fixed-state Var_pi(delta_DR) / Var_pi(delta_B) < 0.95
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from tensordict import TensorDict

SCRIPT_DIR = Path(__file__).resolve().parent
R2D_ROOT = Path(os.environ.get("R2DREAMER_ROOT", "/root/qll/ar-exp/AR109-05/r2dreamer"))
sys.path.insert(0, str(R2D_ROOT))
sys.path.insert(0, str(SCRIPT_DIR))

import buffer as buffer_mod
import dreamer as dreamer_mod
import tools

from dr_repval_core import (
    VALID_ARMS,
    act_with_logprob,
    compute_importance_weights,
    compute_onestep_wm_advantage_cv,
    compute_vtrace_targets,
    patch_r2dreamer_fp32,
)
from run_part0_dr_repval_checks import (
    _measure_repval_grad_attribution,
    _summarize_error_metrics,
    _weighted_error_metrics,
    clone_atari_full_state,
    eval_fixed_state_all_actions_real_env,
    find_timelimit_wrapper,
    load_r2d_config,
    make_env,
    obs_to_tensordict,
    run_true_mc_rollouts,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--env_steps", type=int, default=200000)
    parser.add_argument("--n_diag_batches", type=int, default=64)
    parser.add_argument("--n_mc_states", type=int, default=32)
    parser.add_argument("--mc_rollouts", type=int, default=6)
    parser.add_argument("--mc_horizon", type=int, default=500)
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    t_global = time.perf_counter()
    fp32_info = patch_r2dreamer_fp32(dreamer_mod)
    device = torch.device("cuda:0")
    tools.set_seed_everywhere(args.seed)

    task = "seaquest"
    task_name = "atari_seaquest"
    cfg = load_r2d_config("atari", task_name, rep_loss="r2dreamer", seed=args.seed, buffer_max_size=100000)
    env, raw_atari = make_env("atari", task, seed=args.seed)
    tl_wrapper = find_timelimit_wrapper(env)
    eval_env, eval_raw_atari = make_env("atari", task, seed=args.seed + 1000)
    eval_env.reset()
    eval_tl = find_timelimit_wrapper(eval_env)

    agent = dreamer_mod.Dreamer(cfg.model, env.observation_space, env.action_space).to(device)
    buf = buffer_mod.Buffer(cfg.buffer)

    action_repeat = int(cfg.env.action_repeat)
    batch_length = int(cfg.batch_length)
    batch_steps = int(cfg.batch_size * cfg.batch_length)
    updates_needed = tools.Every(batch_steps / float(cfg.env.train_ratio) * action_repeat)

    recent_ring = collections.deque(maxlen=batch_length + 1)
    saved_snapshots: List[Dict[str, Any]] = []
    target_snap_interval = max(args.env_steps // 60, 2000)
    next_snap_step = 4000

    agent_state = agent.get_initial_state(1)
    obs = env.reset()
    reward = 0.0
    ep_ret = 0.0
    ep_returns: List[float] = []
    ep_idx = 0
    milestones: List[Dict[str, Any]] = []
    next_milestone = 50000
    episode_id = torch.tensor([0], dtype=torch.int32, device=device)

    step = 0
    data_step = 0
    total_updates = 0
    online_batches = 0
    replay_batches = 0

    print(f"=== [Part0b] Training R2-Dreamer size12M B0 on {task_name} to {args.env_steps} frames (seed={args.seed}, GPU={torch.cuda.get_device_name(0)}) ===")
    while step < args.env_steps:
        ale_snap = clone_atari_full_state(raw_atari, tl_wrapper)
        td = obs_to_tensordict(obs, reward, device)
        act, agent_state, log_prob_mu, mu_probs = act_with_logprob(agent, td, agent_state, eval=False)
        is_last_flag = bool(obs["is_last"])

        td_store = td.clone()
        td_store["action"] = act * (0.0 if is_last_flag else 1.0)
        td_store["log_prob_mu"] = log_prob_mu.unsqueeze(-1)
        td_store["collect_step"] = torch.tensor([[float(step)]], dtype=torch.float32, device=device)
        td_store["stoch"] = agent_state["stoch"]
        td_store["deter"] = agent_state["deter"]
        td_store["episode"] = episode_id
        td_cpu = td_store.detach().cpu()
        buf.add_transition(td_cpu)
        recent_ring.append((td_cpu.clone(), ale_snap, mu_probs[0].cpu().numpy().copy(), ep_idx))

        if step >= next_snap_step and len(recent_ring) == batch_length + 1:
            ring_list = list(recent_ring)
            snap_entries = []
            for t_off in (12, 32, 48):
                td_k, st_k, mup_k, ep_k = ring_list[t_off + 1]
                td_next, _, _, _ = ring_list[t_off + 2]
                if not bool(td_k["is_last"].item()) and not bool(td_next["is_first"].item()):
                    snap_entries.append({
                        "t_off": t_off,
                        "ale_snap": st_k,
                        "mu_probs": mup_k,
                        "ep_idx": ep_k,
                        "collect_step": float(td_k["collect_step"].item()),
                    })
            if snap_entries:
                win_tds = torch.stack([x[0] for x in ring_list], dim=1)
                saved_snapshots.append({"window_td": win_tds, "snap_step": int(step), "entries": snap_entries})
                next_snap_step += target_snap_interval

        if is_last_flag:
            ep_returns.append(ep_ret)
            ep_ret = 0.0
            ep_idx += 1
            obs = env.reset()
            reward = 0.0
        else:
            step += action_repeat
            data_step += 1
            obs, reward, _, _ = env.step(act[0].cpu().numpy())
            ep_ret += float(reward)

        if data_step > batch_length + 2:
            n_upd = updates_needed(step)
            for _ in range(n_upd):
                will_be_online = (buf._online is not None and len(buf._online.queue) >= buf.batch_size)
                if will_be_online:
                    online_batches += 1
                else:
                    replay_batches += 1
                agent.update(buf)
                total_updates += 1

        if step >= next_milestone:
            elapsed = time.perf_counter() - t_global
            m_info = {
                "env_steps": int(step),
                "data_steps": int(data_step),
                "updates": int(total_updates),
                "episodes": int(len(ep_returns)),
                "ret_all_mean": float(np.mean(ep_returns)) if ep_returns else 0.0,
                "ret_last10_mean": float(np.mean(ep_returns[-10:])) if ep_returns else 0.0,
                "elapsed_s": float(elapsed),
            }
            milestones.append(m_info)
            print(
                f"[Part0b:milestone] frames={step} upd={total_updates} eps={len(ep_returns)} "
                f"ret_all={m_info['ret_all_mean']:.1f} ret_last10={m_info['ret_last10_mean']:.1f} "
                f"elapsed={elapsed:.1f}s ({elapsed/3600:.3f} GPUh)"
            )
            next_milestone += 50000

    train_wall_s = time.perf_counter() - t_global
    total_batches = max(online_batches + replay_batches, 1)
    stale_replay_frac = float(replay_batches / total_batches)

    # Save 200k-frame checkpoint for Hugging Face archival
    ckpt_path = Path(args.ckpt_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "idea_id": "AR109-05",
            "task": task_name,
            "seed": int(args.seed),
            "env_steps": int(step),
            "data_steps": int(data_step),
            "total_updates": int(total_updates),
            "r2dreamer_commit": "becf3387a495e5291d2fc7af94763bebc2f9afef",
            "model_state_dict": agent.state_dict(),
            "ep_returns": ep_returns,
        },
        ckpt_path,
    )
    ckpt_size_mb = ckpt_path.stat().st_size / (1024.0 * 1024.0)
    print(f"[Part0b] Saved 200k checkpoint -> {ckpt_path} ({ckpt_size_mb:.2f} MiB) | train_wall={train_wall_s:.1f}s")

    # P0-6: repval_grad & Critic loss share attribution at 200k post-warmup checkpoint
    grad_attribution = _measure_repval_grad_attribution(agent, buf, n_batches=12)

    # ------------------------------------------------------------------
    # Uniform Replay Batch Audit (rho_t, H_eff, 15-step trace, variance)
    # ------------------------------------------------------------------
    agent.eval()
    disc = 1.0 - 1.0 / agent.horizon
    all_rho, all_w, all_age_frac = [], [], []
    all_rho_stored = []
    all_G_B0_minus_B, all_delta_B = [], []
    all_trace15_prod = []
    cv_deltas = {m: [] for m in ("exact_cached", "strat_topk_tail", "k1_reuse")}
    cv_advs = {m: [] for m in ("exact_cached", "strat_topk_tail", "k1_reuse")}
    strat_top2_masses = []

    with torch.no_grad():
        for _ in range(args.n_diag_batches):
            data, _, initial = buf.sample(prefer_online=False)
            p_data = agent.preprocess(data.clone())
            B_sz, T_len = p_data.shape
            embed = agent._frozen_encoder(p_data)
            post_stoch, post_deter, _ = agent._frozen_rssm.observe(
                embed, p_data["action"], initial, p_data["is_first"]
            )
            feat = agent._frozen_rssm.get_feat(post_stoch, post_deter)
            start = (
                post_stoch.reshape(-1, *post_stoch.shape[2:]),
                post_deter.reshape(-1, *post_deter.shape[2:]),
            )
            imag_feat, _ = agent._imagine(start, agent.imag_horizon + 1)
            imag_rew = agent._frozen_reward(imag_feat).mode()
            imag_cont = agent._frozen_cont(imag_feat).mean
            imag_val = agent._frozen_value(imag_feat).mode()
            ret_imag = agent._lambda_return(
                torch.zeros_like(imag_cont), 1.0 - imag_cont, imag_rew, imag_val, imag_val, disc, agent.lamb
            )
            boot = ret_imag[:, 0].reshape(B_sz, T_len, 1)
            val = agent._frozen_value(feat).mode()
            ret_b0 = agent._lambda_return(
                p_data["is_last"], p_data["is_terminal"], p_data["reward"], val, boot, disc, agent.lamb
            )

            actor_dist = agent._frozen_actor(feat[:, :-1])
            iw = compute_importance_weights(
                actor_dist, p_data["action"][:, 1:], p_data["log_prob_mu"][:, :-1],
                p_data["is_last"], p_data["is_first"], rho_bar=1.0, lamb=agent.lamb,
            )
            # Also measure rho on stored collection-time latents for reference
            feat_stored = agent._frozen_rssm.get_feat(p_data["stoch"], p_data["deter"])
            iw_stored = compute_importance_weights(
                agent._frozen_actor(feat_stored[:, :-1]), p_data["action"][:, 1:], p_data["log_prob_mu"][:, :-1],
                p_data["is_last"], p_data["is_first"], rho_bar=1.0, lamb=agent.lamb,
            )

            valid = iw["valid_t"].squeeze(-1) > 0.5
            live = (1.0 - tools.to_f32(p_data["is_terminal"][:, 1:])) * disc
            delta_B = tools.to_f32(p_data["reward"][:, 1:]) + live * boot[:, 1:] - boot[:, :-1]
            age_frac = torch.clamp((float(step) - tools.to_f32(p_data["collect_step"][:, :-1])) / max(float(step), 1.0), 0.0, 1.0)

            all_rho.append(iw["rho"].squeeze(-1)[valid].cpu().numpy())
            all_rho_stored.append(iw_stored["rho"].squeeze(-1)[valid].cpu().numpy())
            all_w.append(iw["w"].squeeze(-1)[valid].cpu().numpy())
            all_age_frac.append(age_frac.squeeze(-1)[valid].cpu().numpy())
            all_G_B0_minus_B.append((ret_b0 - boot[:, :-1]).squeeze(-1)[valid].cpu().numpy())
            all_delta_B.append(delta_B.squeeze(-1)[valid].cpu().numpy())

            gc = (live * iw["c"]).squeeze(-1)
            v_np = valid.cpu().numpy()
            gc_np = gc.cpu().numpy()
            for b_i in range(B_sz):
                for t0 in range(0, T_len - 16, 4):
                    if np.all(v_np[b_i, t0:t0 + 15]):
                        all_trace15_prod.append(float(np.prod(gc_np[b_i, t0:t0 + 15])))

            q1_step0 = (imag_rew[:, 1] + disc * imag_cont[:, 1] * imag_val[:, 1]).reshape(B_sz, T_len)[:, :-1]
            for cv_mode in ("exact_cached", "strat_topk_tail", "k1_reuse"):
                adv_cv, cv_st = compute_onestep_wm_advantage_cv(
                    agent, post_stoch[:, :-1], post_deter[:, :-1],
                    iw["safe_act"], iw["pi_probs"], disc=disc,
                    mode=cv_mode, topk=2, cv_stride=1,
                    imag_q1_step0=q1_step0 if cv_mode == "k1_reuse" else None,
                )
                cv_deltas[cv_mode].append((delta_B - adv_cv).squeeze(-1)[valid].cpu().numpy())
                cv_advs[cv_mode].append(adv_cv.squeeze(-1)[valid].cpu().numpy())
                if cv_mode == "strat_topk_tail":
                    strat_top2_masses.append(cv_st.get("topk_mass_mean", 1.0))

    rho_arr = np.concatenate(all_rho).astype(np.float64)
    rho_st_arr = np.concatenate(all_rho_stored).astype(np.float64)
    w_arr = np.concatenate(all_w).astype(np.float64)
    age_arr = np.concatenate(all_age_frac).astype(np.float64)
    g_minus_b_arr = np.concatenate(all_G_B0_minus_B).astype(np.float64)
    delta_B_arr = np.concatenate(all_delta_B).astype(np.float64)
    trace15_arr = np.asarray(all_trace15_prod, dtype=np.float64)

    def _ess(x: np.ndarray) -> float:
        d = float(np.mean(x ** 2))
        return float((np.mean(x) ** 2) / d) if d > 1e-18 else 0.0

    e_rho = float(np.mean(rho_arr))
    h_eff = float(1.0 / max(1.0 - disc * agent.lamb * e_rho, 1e-12))

    age_bins = {}
    for bname, lo, hi in [
        ("recent_top10pct", 0.0, 0.10),
        ("age_10_25pct", 0.10, 0.25),
        ("age_25_50pct", 0.25, 0.50),
        ("age_50_75pct", 0.50, 0.75),
        ("oldest_75_100pct", 0.75, 1.01),
    ]:
        m = (age_arr >= lo) & (age_arr < hi)
        if np.any(m):
            er_b = float(np.mean(rho_arr[m]))
            age_bins[bname] = {
                "n": int(np.sum(m)),
                "p_rho_gt_0_1": float(np.mean(rho_arr[m] > 0.1)),
                "p_rho_gt_0_5": float(np.mean(rho_arr[m] > 0.5)),
                "rho_mean": er_b,
                "h_eff": float(1.0 / max(1.0 - disc * agent.lamb * er_b, 1e-12)),
                "kish_ess_rho": _ess(rho_arr[m]),
                "mean_G_B0_minus_B": float(np.mean(g_minus_b_arr[m])),
            }

    rho_survival = {
        "n_valid_transitions": int(len(rho_arr)),
        "e_rho": e_rho,
        "e_rho_stored_latent": float(np.mean(rho_st_arr)),
        "p_rho_gt_0_1": float(np.mean(rho_arr > 0.1)),
        "p_rho_gt_0_5": float(np.mean(rho_arr > 0.5)),
        "p_rho_eq_1_0": float(np.mean(rho_arr >= 0.9999)),
        "rho_median": float(np.median(rho_arr)),
        "rho_p10": float(np.percentile(rho_arr, 10)),
        "rho_p25": float(np.percentile(rho_arr, 25)),
        "rho_p75": float(np.percentile(rho_arr, 75)),
        "rho_p90": float(np.percentile(rho_arr, 90)),
        "kish_ess_rho": _ess(rho_arr),
        "kish_ess_w": _ess(w_arr),
        "p0_6_h_eff": h_eff,
        "p0_6_h_b0_uncorrected": float(1.0 / max(1.0 - disc * agent.lamb, 1e-12)),
        "p0_6_trace15_median": float(np.median(trace15_arr)) if len(trace15_arr) else float("nan"),
        "p0_6_trace15_mean": float(np.mean(trace15_arr)) if len(trace15_arr) else float("nan"),
        "p0_6_trace15_p75": float(np.percentile(trace15_arr, 75)) if len(trace15_arr) else float("nan"),
        "p0_6_trace15_p90": float(np.percentile(trace15_arr, 90)) if len(trace15_arr) else float("nan"),
        "p0_6_trace15_gt_0_01_frac": float(np.mean(trace15_arr > 0.01)) if len(trace15_arr) else float("nan"),
        "p0_6_trace15_gt_0_10_frac": float(np.mean(trace15_arr > 0.10)) if len(trace15_arr) else float("nan"),
        "mean_G_B0_minus_B": float(np.mean(g_minus_b_arr)),
        "pass_rho_survival_gt_35pct": bool(np.mean(rho_arr > 0.1) > 0.35),
        "by_age_bin": age_bins,
    }

    var_delta_B = float(np.var(delta_B_arr))
    var_rho_delta_B = float(np.var(rho_arr * delta_B_arr))
    marginal_var_descriptive = {"var_delta_B": var_delta_B, "var_rho_delta_B": var_rho_delta_B, "variants": {}}
    for cv_mode in ("exact_cached", "strat_topk_tail", "k1_reuse"):
        d_dr = np.concatenate(cv_deltas[cv_mode]).astype(np.float64)
        a_hat = np.concatenate(cv_advs[cv_mode]).astype(np.float64)
        entry = {
            "ratio_var_delta_DR_over_B": float(np.var(d_dr) / max(var_delta_B, 1e-12)),
            "ratio_var_rho_delta_DR_over_B": float(np.var(rho_arr * d_dr) / max(var_rho_delta_B, 1e-12)),
            "corr_delta_B_vs_adv_hat": float(np.corrcoef(delta_B_arr, a_hat)[0, 1]) if np.std(a_hat) > 1e-12 else 0.0,
        }
        if cv_mode == "strat_topk_tail":
            entry["top2_mass_mean"] = float(np.mean(strat_top2_masses))
        marginal_var_descriptive["variants"][cv_mode] = entry

    # ------------------------------------------------------------------
    # Fixed-State All-Action Conditional Variance + True MC Return Audit (ALL 12 Arms)
    # ------------------------------------------------------------------
    cand_items = [(s_idx, ent) for s_idx, snap in enumerate(saved_snapshots) for ent in snap["entries"]]
    if len(cand_items) > args.n_mc_states:
        pick_idx = np.linspace(0, len(cand_items) - 1, args.n_mc_states, dtype=int)
        selected_items = [cand_items[i] for i in pick_idx]
    else:
        selected_items = cand_items

    by_snap: Dict[int, List[Dict[str, Any]]] = {}
    for s_idx, ent in selected_items:
        by_snap.setdefault(s_idx, []).append(ent)

    arm_preds: Dict[str, List[float]] = {a: [] for a in VALID_ARMS}
    arm_weights: Dict[str, List[float]] = {a: [] for a in VALID_ARMS}
    mc_targets_boot, mc_targets_raw, mc_se_list, mc_term_list = [], [], [], []
    state_ages, state_rhos, state_is_recent20ep = [], [], []
    fixed_state_rows: List[Dict[str, float]] = []
    dr_exact_slow_preds: List[float] = []

    recency_tau = 15000.0
    recent10_cutoff = 0.10 * float(step)
    recent20ep_cutoff = max(ep_idx - 20, 0)

    for s_idx, entries in by_snap.items():
        snap = saved_snapshots[s_idx]
        win_td = snap["window_td"].to(device)
        initial = (win_td["stoch"][:, 0], win_td["deter"][:, 0])
        data = win_td[:, 1:].clone()
        data.set_("action", win_td["action"][:, :-1].clone())
        p_data = agent.preprocess(data)

        with torch.no_grad():
            embed = agent._frozen_encoder(p_data)
            post_stoch, post_deter, _ = agent._frozen_rssm.observe(embed, p_data["action"], initial, p_data["is_first"])
            feat = agent._frozen_rssm.get_feat(post_stoch, post_deter)
            B_sz, T_len = p_data.shape
            start = (post_stoch.reshape(-1, *post_stoch.shape[2:]), post_deter.reshape(-1, *post_deter.shape[2:]))
            imag_feat, _ = agent._imagine(start, agent.imag_horizon + 1)
            imag_rew = agent._frozen_reward(imag_feat).mode()
            imag_cont = agent._frozen_cont(imag_feat).mean
            imag_val = agent._frozen_value(imag_feat).mode()
            ret_imag = agent._lambda_return(
                torch.zeros_like(imag_cont), 1.0 - imag_cont, imag_rew, imag_val, imag_val, disc, agent.lamb
            )
            boot = ret_imag[:, 0].reshape(B_sz, T_len, 1)
            val = agent._frozen_value(feat).mode()
            ret_b0 = agent._lambda_return(p_data["is_last"], p_data["is_terminal"], p_data["reward"], val, boot, disc, agent.lamb)

            actor_dist = agent._frozen_actor(feat[:, :-1])
            iw = compute_importance_weights(
                actor_dist, p_data["action"][:, 1:], p_data["log_prob_mu"][:, :-1],
                p_data["is_last"], p_data["is_first"], rho_bar=1.0, lamb=agent.lamb,
            )
            ret_v1b, _ = compute_vtrace_targets(p_data["is_last"], p_data["is_terminal"], p_data["reward"], boot, iw["rho"], iw["c"], disc, valid_t=iw["valid_t"], adv_cv=None)
            ret_v1b2, _ = compute_vtrace_targets(p_data["is_last"], p_data["is_terminal"], p_data["reward"], val, iw["rho"], iw["c"], disc, valid_t=iw["valid_t"], adv_cv=None)

            q1_step0 = (imag_rew[:, 1] + disc * imag_cont[:, 1] * imag_val[:, 1]).reshape(B_sz, T_len)[:, :-1]
            adv_exact, _ = compute_onestep_wm_advantage_cv(agent, post_stoch[:, :-1], post_deter[:, :-1], iw["safe_act"], iw["pi_probs"], disc, mode="exact_cached", value_head="frozen_value")
            adv_exact_slow, _ = compute_onestep_wm_advantage_cv(agent, post_stoch[:, :-1], post_deter[:, :-1], iw["safe_act"], iw["pi_probs"], disc, mode="exact_cached", value_head="frozen_slow_value")
            adv_strat1, _ = compute_onestep_wm_advantage_cv(agent, post_stoch[:, :-1], post_deter[:, :-1], iw["safe_act"], iw["pi_probs"], disc, mode="strat_topk_tail", topk=2, cv_stride=1)
            adv_strat2, _ = compute_onestep_wm_advantage_cv(agent, post_stoch[:, :-1], post_deter[:, :-1], iw["safe_act"], iw["pi_probs"], disc, mode="strat_topk_tail", topk=2, cv_stride=2)
            adv_k1, _ = compute_onestep_wm_advantage_cv(agent, post_stoch[:, :-1], post_deter[:, :-1], iw["safe_act"], iw["pi_probs"], disc, mode="k1_reuse", imag_q1_step0=q1_step0)

            ret_dr_exact, _ = compute_vtrace_targets(p_data["is_last"], p_data["is_terminal"], p_data["reward"], boot, iw["rho"], iw["c"], disc, valid_t=iw["valid_t"], adv_cv=adv_exact)
            ret_dr_exact_slow, _ = compute_vtrace_targets(p_data["is_last"], p_data["is_terminal"], p_data["reward"], boot, iw["rho"], iw["c"], disc, valid_t=iw["valid_t"], adv_cv=adv_exact_slow)
            ret_dr_strat1, _ = compute_vtrace_targets(p_data["is_last"], p_data["is_terminal"], p_data["reward"], boot, iw["rho"], iw["c"], disc, valid_t=iw["valid_t"], adv_cv=adv_strat1)
            ret_dr_strat2, _ = compute_vtrace_targets(p_data["is_last"], p_data["is_terminal"], p_data["reward"], boot, iw["rho"], iw["c"], disc, valid_t=iw["valid_t"], adv_cv=adv_strat2)
            ret_dr_k1, _ = compute_vtrace_targets(p_data["is_last"], p_data["is_terminal"], p_data["reward"], boot, iw["rho"], iw["c"], disc, valid_t=iw["valid_t"], adv_cv=adv_k1)

        for ent in entries:
            t_off = int(ent["t_off"])
            age_steps = max(float(step) - float(ent["collect_step"]), 0.0)
            age_f = age_steps / max(float(step), 1.0)
            is_rec20 = 1.0 if int(ent["ep_idx"]) >= recent20ep_cutoff else 0.0

            mc_res = run_true_mc_rollouts(
                agent, eval_env, eval_raw_atari, eval_tl,
                ent["ale_snap"], post_stoch[:, t_off], post_deter[:, t_off],
                disc=disc, n_rollouts=args.mc_rollouts, mc_horizon=args.mc_horizon,
            )
            fs_res = eval_fixed_state_all_actions_real_env(
                agent, eval_env, eval_raw_atari, eval_tl,
                ent["ale_snap"], post_stoch[:, t_off], post_deter[:, t_off],
                boot_t=float(boot[0, t_off, 0].item()),
                pi_probs_s=iw["pi_probs"][0, t_off].cpu().numpy().astype(np.float64),
                mu_probs_s=np.asarray(ent["mu_probs"], dtype=np.float64),
                disc=disc,
            )
            fixed_state_rows.append(fs_res)

            mc_targets_boot.append(mc_res["mc_boot_mean"])
            mc_targets_raw.append(mc_res["mc_raw_mean"])
            mc_se_list.append(mc_res["mc_boot_se"])
            mc_term_list.append(mc_res["term_frac"])
            state_ages.append(age_f)
            state_rhos.append(float(iw["rho"][0, t_off, 0].item()))
            state_is_recent20ep.append(is_rec20)

            g_b0 = float(ret_b0[0, t_off, 0].item())
            b_t = float(boot[0, t_off, 0].item())
            g_v1b = float(ret_v1b[0, t_off, 0].item())
            g_v1b2 = float(ret_v1b2[0, t_off, 0].item())
            w_rec = math.exp(-age_steps / recency_tau)
            w_recent10 = 1.0 if age_steps <= recent10_cutoff else 0.0

            arm_preds["B0_Default_RepVal"].append(g_b0); arm_weights["B0_Default_RepVal"].append(1.0)
            arm_preds["Veto1a_NoRepVal"].append(b_t); arm_weights["Veto1a_NoRepVal"].append(0.0)
            arm_preds["Veto1b_Plain_BootVTrace"].append(g_v1b); arm_weights["Veto1b_Plain_BootVTrace"].append(1.0)
            arm_preds["Veto1b2_2611.19969_Uniform"].append(g_v1b2); arm_weights["Veto1b2_2611.19969_Uniform"].append(1.0)
            arm_preds["Veto1b2_2611.19969_Recent75"].append(g_v1b2); arm_weights["Veto1b2_2611.19969_Recent75"].append(is_rec20)
            arm_preds["Veto1c_Recency_RepVal"].append(w_rec * g_b0 + (1.0 - w_rec) * b_t); arm_weights["Veto1c_Recency_RepVal"].append(w_rec)
            arm_preds["Veto1e_RecentOnly_RepVal"].append(w_recent10 * g_b0 + (1.0 - w_recent10) * b_t); arm_weights["Veto1e_RecentOnly_RepVal"].append(w_recent10)
            arm_preds["Veto1f_BootVTrace_Recent"].append(w_recent10 * g_v1b + (1.0 - w_recent10) * b_t); arm_weights["Veto1f_BootVTrace_Recent"].append(w_recent10)
            arm_preds["DR_RepVal_ExactCached"].append(float(ret_dr_exact[0, t_off, 0].item())); arm_weights["DR_RepVal_ExactCached"].append(1.0)
            arm_preds["DR_RepVal_StratTopK2Tail"].append(float(ret_dr_strat1[0, t_off, 0].item())); arm_weights["DR_RepVal_StratTopK2Tail"].append(1.0)
            arm_preds["DR_RepVal_StratTopK2Tail_S2"].append(float(ret_dr_strat2[0, t_off, 0].item())); arm_weights["DR_RepVal_StratTopK2Tail_S2"].append(1.0)
            arm_preds["DR_RepVal_K1Reuse"].append(float(ret_dr_k1[0, t_off, 0].item())); arm_weights["DR_RepVal_K1Reuse"].append(1.0)
            dr_exact_slow_preds.append(float(ret_dr_exact_slow[0, t_off, 0].item()))

    def _nanmean(k):
        vals = [r[k] for r in fixed_state_rows if not math.isnan(r[k])]
        return float(np.mean(vals)) if vals else float("nan")

    v_pi_b_mean = _nanmean("var_pi_b")
    v_pi_dr_mean = _nanmean("var_pi_dr")
    v_mu_b_mean = _nanmean("var_mu_rho_b")
    v_mu_dr_mean = _nanmean("var_mu_rho_dr")
    ratio_var_pi = float(v_pi_dr_mean / max(v_pi_b_mean, 1e-12))
    corr_soft = _nanmean("corr_true_vs_soft_val")

    fixed_state_audit = {
        "n_states": len(fixed_state_rows),
        "mean_fixed_state_var_pi_B": v_pi_b_mean,
        "mean_fixed_state_var_pi_DR": v_pi_dr_mean,
        "ratio_fixed_state_var_pi_DR_over_B": ratio_var_pi,
        "mean_fixed_state_var_mu_rho_B": v_mu_b_mean,
        "mean_fixed_state_var_mu_rho_DR": v_mu_dr_mean,
        "ratio_fixed_state_var_mu_rho_DR_over_B": float(v_mu_dr_mean / max(v_mu_b_mean, 1e-12)),
        "frac_states_pi_var_reduced": float(np.mean([r["var_pi_dr"] < r["var_pi_b"] for r in fixed_state_rows])),
        "frac_states_mu_rho_var_reduced": float(np.mean([r["var_mu_rho_dr"] < r["var_mu_rho_b"] for r in fixed_state_rows])),
        "corr_true_A_vs_model_soft_val": corr_soft,
        "corr_true_A_vs_model_hard_val": _nanmean("corr_true_vs_hard_val"),
        "corr_true_A_vs_model_soft_slow": _nanmean("corr_true_vs_soft_slow"),
        "p1_corr_soft_vs_hard_prior_Ahat": _nanmean("corr_soft_vs_hard"),
        "p1_mae_soft_vs_hard_prior_Ahat": _nanmean("mae_soft_vs_hard"),
        "p0_3_corr_frozen_value_vs_slow_value_Ahat": _nanmean("corr_val_vs_slow"),
    }

    mc_boot_arr = np.asarray(mc_targets_boot, dtype=np.float64)
    mc_raw_arr = np.asarray(mc_targets_raw, dtype=np.float64)
    st_age_arr = np.asarray(state_ages, dtype=np.float64)
    rec20_arr = np.asarray(state_is_recent20ep, dtype=np.float64)
    stale90_mask = st_age_arr > 0.10
    recent10_mask = st_age_arr <= 0.10

    n_tot = max(len(mc_boot_arr), 1)
    n_rec20 = float(np.sum(rec20_arr))
    w_recent75 = (0.25 / n_tot + 0.75 * (rec20_arr / n_rec20)) if n_rec20 > 0 else np.full(n_tot, 1.0 / n_tot)

    arm_mc_table = {}
    for arm in VALID_ARMS:
        p_arr = np.asarray(arm_preds[arm], dtype=np.float64)
        w_arr_a = np.asarray(arm_weights[arm], dtype=np.float64)
        arm_mc_table[arm] = {
            "overall": _summarize_error_metrics(p_arr, mc_boot_arr, w_arr_a),
            "stale_90pct": _summarize_error_metrics(p_arr[stale90_mask], mc_boot_arr[stale90_mask], w_arr_a[stale90_mask]),
            "recent_10pct": _summarize_error_metrics(p_arr[recent10_mask], mc_boot_arr[recent10_mask], w_arr_a[recent10_mask]),
            "recent75_sampling_weighted": _weighted_error_metrics(p_arr, mc_boot_arr, w_recent75),
            "overall_vs_raw_mc": _summarize_error_metrics(p_arr, mc_raw_arr, w_arr_a),
        }
    arm_mc_table["DR_RepVal_ExactCached_SlowVal_Ablation"] = {
        "overall": _summarize_error_metrics(np.asarray(dr_exact_slow_preds, dtype=np.float64), mc_boot_arr),
        "stale_90pct": _summarize_error_metrics(np.asarray(dr_exact_slow_preds, dtype=np.float64)[stale90_mask], mc_boot_arr[stale90_mask]),
    }

    b0_rmse = arm_mc_table["B0_Default_RepVal"]["overall"]["rmse"]
    v1b_rmse = arm_mc_table["Veto1b_Plain_BootVTrace"]["overall"]["rmse"]
    dr_exact_rmse = arm_mc_table["DR_RepVal_ExactCached"]["overall"]["rmse"]
    dr_strat_rmse = arm_mc_table["DR_RepVal_StratTopK2Tail"]["overall"]["rmse"]
    dr_exact_red_vs_v1b_pct = float((v1b_rmse - dr_exact_rmse) / max(v1b_rmse, 1e-12) * 100.0)
    dr_strat_red_vs_v1b_pct = float((v1b_rmse - dr_strat_rmse) / max(v1b_rmse, 1e-12) * 100.0)

    # Unconditional Binary Falsification Gate Evaluation
    gate_a_corr = bool((not math.isnan(corr_soft)) and (corr_soft >= 0.25))
    gate_b_mc_rmse = bool(
        (max(dr_exact_red_vs_v1b_pct, dr_strat_red_vs_v1b_pct) >= 3.0)
        and (min(dr_exact_rmse, dr_strat_rmse) < b0_rmse)
    )
    gate_c_var_pi = bool((not math.isnan(ratio_var_pi)) and (ratio_var_pi < 0.95))
    all_three_pass = bool(gate_a_corr and gate_b_mc_rmse and gate_c_var_pi)
    verdict = "PASS_UNLOCK_STAGE0A_REVIEW" if all_three_pass else "STOP_FALSIFIED"

    total_wall_s = time.perf_counter() - t_global
    total_gpuh = total_wall_s / 3600.0

    payload = {
        "meta": {
            "idea_id": "AR109-05",
            "slug": "dr_repval",
            "stage": "part0b_postwarmup_seaquest_200k_binary_gate",
            "probe_seed": int(args.seed),
            "gpu_name": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "r2dreamer_commit": "becf3387a495e5291d2fc7af94763bebc2f9afef",
            "fp32_policy": fp32_info,
            "compile_flag": False,
            "checkpoint_path": str(ckpt_path),
            "checkpoint_size_mib": float(ckpt_size_mb),
            "train_wall_s": float(train_wall_s),
            "total_wall_clock_s": float(total_wall_s),
            "total_gpuh": float(total_gpuh),
        },
        "training_summary": {
            "task": task_name,
            "action_dim": int(agent.act_dim),
            "env_steps": int(step),
            "data_steps": int(data_step),
            "total_updates": int(total_updates),
            "warmup_updates_config": int(cfg.model.warmup),
            "post_warmup_multiple": float(total_updates / max(int(cfg.model.warmup), 1)),
            "online_batches": int(online_batches),
            "replay_batches": int(replay_batches),
            "stale_replay_batch_frac": stale_replay_frac,
            "train_episodes": int(len(ep_returns)),
            "train_return_all_mean": float(np.mean(ep_returns)) if ep_returns else 0.0,
            "train_return_last10_mean": float(np.mean(ep_returns[-10:])) if ep_returns else 0.0,
            "train_return_max": float(np.max(ep_returns)) if ep_returns else 0.0,
            "milestones": milestones,
        },
        "p0_6_repval_grad_attribution": grad_attribution,
        "rho_survival": rho_survival,
        "p0_1_fixed_state_all_action_audit": fixed_state_audit,
        "marginal_variance_descriptive_only": marginal_var_descriptive,
        "mc_value_audit": {
            "n_states": int(len(mc_boot_arr)),
            "n_stale_90pct": int(np.sum(stale90_mask)),
            "n_recent_10pct": int(np.sum(recent10_mask)),
            "n_recent_20ep": int(n_rec20),
            "mc_rollouts_per_state": int(args.mc_rollouts),
            "mc_horizon_data_steps": int(args.mc_horizon),
            "mc_boot_mean": float(np.mean(mc_boot_arr)) if len(mc_boot_arr) else float("nan"),
            "mc_boot_se_mean": float(np.mean(mc_se_list)) if mc_se_list else float("nan"),
            "mc_natural_termination_frac": float(np.mean(mc_term_list)) if mc_term_list else float("nan"),
            "evaluated_states_mean_rho": float(np.mean(state_rhos)) if state_rhos else float("nan"),
            "per_arm": arm_mc_table,
        },
        "binary_falsification_gate": {
            "gate_a_corr_true_A_vs_Ahat_soft_ge_0_25": {
                "value": corr_soft,
                "threshold": ">= 0.25",
                "pass": gate_a_corr,
            },
            "gate_b_dr_mc_rmse_reduction_vs_veto1b_ge_3pct_and_beats_b0": {
                "b0_rmse": b0_rmse,
                "veto1b_rmse": v1b_rmse,
                "dr_exact_rmse": dr_exact_rmse,
                "dr_strat_rmse": dr_strat_rmse,
                "dr_exact_reduction_vs_veto1b_pct": dr_exact_red_vs_v1b_pct,
                "dr_strat_reduction_vs_veto1b_pct": dr_strat_red_vs_v1b_pct,
                "beats_b0": bool(min(dr_exact_rmse, dr_strat_rmse) < b0_rmse),
                "threshold": ">= 3.0% vs Veto1b AND < B0 RMSE",
                "pass": gate_b_mc_rmse,
            },
            "gate_c_fixed_state_var_pi_ratio_lt_0_95": {
                "value": ratio_var_pi,
                "threshold": "< 0.95",
                "pass": gate_c_var_pi,
            },
            "all_three_pass": all_three_pass,
            "verdict": verdict,
            "budget_within_0_55_gpuh": bool(total_gpuh <= 0.55),
        },
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, out_path)
    env.close()
    eval_env.close()

    print(f"=== DONE Part 0b in {total_wall_s:.1f}s ({total_gpuh:.4f} GPUh) -> {out_path} ===")
    print("BINARY GATE:", json.dumps(payload["binary_falsification_gate"], indent=2))


if __name__ == "__main__":
    main()
