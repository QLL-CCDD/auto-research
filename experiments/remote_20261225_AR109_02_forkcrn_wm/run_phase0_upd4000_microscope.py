"""Phase 0 Proposal B: Post-Warmup (upd=4000) Real RSSM Microscope for AR109-02 (ForkCRN-WM).

Strictly FP32 (torch.float32, allow_tf32=False), same physical GPU (G12), torch.compile(mode='default').
Preserves all prior Phase 0 JSON files untouched and writes exclusively to:
  phase0_upd4000_microscope.json

Tests 4 post-warmup checkpoints (well past warmup=1000):
  1. Atari Breakout sticky=True (size12M, 32x16, upd=4000, default critic)
  2. Atari Breakout sticky=True (size12M, 32x16, FasterCriticEMA: 2x value LaProp LR + EMA=0.10 + extra critic step,
     branched from upd=4000 and trained +1000 updates to upd=5000 so critic is tightly converged)
  3. MetaWorld peg-insert-side-v3 (metaworld 3.1.2, size12M, 32x16, upd=4000 @ real train_ratio=512):
     directly verifies policy std heterogeneity (weff_p95/p05) and Audit #61 P0-2 GradWeighted vs Unweighted flip.
  4. DMControl walker_run (clean dense-reward proprio G27 guardrail, size12M, 32x16, upd=4000 @ real train_ratio=512):
     verifies non-zero-gradient clean-task safety (Var <= 1.05x B0).
"""

from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["MUJOCO_GL"] = "egl"
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/root/qll/ar-exp/AR109-02/inductor_cache")

R2D_ROOT = "/root/qll/ar-exp/AR109-02/r2dreamer"
sys.path.insert(0, R2D_ROOT)
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from experiments.common import tier1_harness as _tier1_harness  # noqa: F401
except Exception:
    _tier1_harness = None

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from tensordict import TensorDict

import dreamer as dreamer_mod
import envs.atari as atari_mod
import envs.dmc as dmc_mod
import envs.metaworld as mw_mod
import envs.wrappers as wrappers_mod
from buffer import Buffer
from forkcrn_core import (
    compute_analytic_score_norm_sq,
    compute_cross_fitted_beta,
    imagine_forked,
    patch_r2dreamer_fp32,
)
from optim import LaProp
from torch.optim.lr_scheduler import LambdaLR


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_single_env(suite: str, task: str, seed: int, sticky: bool = False, skip_dmc_render: bool = False):
    if suite == "atari":
        e = atari_mod.Atari(
            task, action_repeat=4, size=(64, 64), gray=False, noops=30,
            lives="unused", sticky=sticky, actions="needed", length=108000,
            pooling=2, aggregate="max", resize="pillow", autostart=False,
            clip_reward=False, seed=seed,
        )
        e = wrappers_mod.OneHotAction(e)
        e = wrappers_mod.TimeLimit(e, 108000 // 4)
        return wrappers_mod.Dtype(e)
    elif suite == "metaworld":
        e = mw_mod.MetaWorld(task, action_repeat=2, size=(64, 64), camera="corner2", seed=seed)
        e = wrappers_mod.TimeLimit(e, 500 // 2)
        return wrappers_mod.Dtype(e)
    elif suite == "dmc":
        e = dmc_mod.DeepMindControl(task, action_repeat=2, size=(64, 64), seed=seed)
        if skip_dmc_render:
            # dmc_proprio ignores CNN image key (cnn_keys='$^'); skip unused EGL rendering to save CPU time
            dummy_img = np.zeros((64, 64, 3), dtype=np.uint8)
            e.render = lambda *args, **kwargs: dummy_img
        e = wrappers_mod.NormalizeActions(e)
        e = wrappers_mod.TimeLimit(e, 1000 // 2)
        return wrappers_mod.Dtype(e)
    raise ValueError(suite)


def load_r2d_config(env_yaml: str, model_yaml: str, task_name: str, compile_flag: bool = True):
    base_cfg = OmegaConf.load(f"{R2D_ROOT}/configs/configs.yaml")
    env_cfg = OmegaConf.load(f"{R2D_ROOT}/configs/env/{env_yaml}")
    model_base = OmegaConf.load(f"{R2D_ROOT}/configs/model/_base_.yaml")
    model_size = OmegaConf.load(f"{R2D_ROOT}/configs/model/{model_yaml}")
    model_cfg = OmegaConf.merge(model_base, model_size)
    cfg = OmegaConf.merge(base_cfg, {"env": env_cfg, "model": model_cfg})
    cfg.env.task = task_name
    # We compile explicitly with mode="default" below to avoid 4-minute CUDA-graph capture overhead per task
    cfg.model.compile = False
    cfg.model.rep_loss = "r2dreamer"
    cfg.logdir = "/root/qll/ar-exp/AR109-02/results/tmp_upd4000"
    cfg.device = "cuda:0"
    cfg.seed = 101
    OmegaConf.resolve(cfg)
    return cfg


def compile_agent_default(agent: dreamer_mod.Dreamer) -> None:
    """Compile agent._cal_grad with mode='default' (fast ~35s compile, ~75ms/update in strict FP32)."""
    agent._cal_grad_eager = agent._cal_grad
    agent._cal_grad = torch.compile(agent._cal_grad, mode="default")


def make_obs_td(obs: Dict, rew: float, device: torch.device) -> TensorDict:
    d = {}
    for k, v in obs.items():
        t = torch.as_tensor(v)
        if k == "image":
            t = t.to(torch.uint8)
        elif k in ("is_first", "is_last", "is_terminal"):
            t = t.to(torch.bool)
        else:
            t = t.to(torch.float32)
        t = t.unsqueeze(0)
        if t.ndim == 1:
            t = t.unsqueeze(-1)
        d[k] = t
    d["reward"] = torch.tensor([[float(rew)]], dtype=torch.float32)
    return TensorDict(d, batch_size=[1], device=device)


def train_online_to_updates(
    suite: str,
    task: str,
    env_yaml: str,
    model_yaml: str,
    sticky: bool,
    n_env_steps: int,
    n_updates: int,
    seed: int = 101,
) -> Tuple[dreamer_mod.Dreamer, Buffer, Dict]:
    """Collect real trajectories and train R2-Dreamer online to n_updates in strict FP32 + compile."""
    set_all_seeds(seed)
    device = torch.device("cuda:0")
    skip_dmc_render = (suite == "dmc" and "proprio" in env_yaml)
    env = make_single_env(suite, task, seed=seed, sticky=sticky, skip_dmc_render=skip_dmc_render)
    cfg = load_r2d_config(env_yaml, model_yaml, f"{suite}_{task}")
    agent = dreamer_mod.Dreamer(cfg.model, env.observation_space, env.action_space).to(device)
    compile_agent_default(agent)

    buf_cfg = OmegaConf.create({
        "batch_size": 16,
        "batch_length": 64,
        "max_size": 50000,
        "device": "cuda:0",
        "storage_device": "cuda:0",
        "online": False,
        "update_latents": False,
    })
    buf = Buffer(buf_cfg)

    t0 = time.perf_counter()
    obs = env.reset()
    agent_state = agent.get_initial_state(1)
    ep_id = 0
    ep_returns = []
    cur_ret = 0.0
    updates_done = 0
    warmup_steps = 512
    # Schedule updates smoothly across (n_env_steps - warmup_steps)
    active_steps = max(1, n_env_steps - warmup_steps)
    updates_per_step = float(n_updates) / float(active_steps)
    update_budget = 0.0

    trans = make_obs_td(obs, 0.0, device)
    with torch.no_grad():
        act, agent_state = agent.act(trans.clone(), agent_state, eval=False)
    trans["action"] = act
    trans["stoch"] = agent_state["stoch"]
    trans["deter"] = agent_state["deter"]
    trans["episode"] = torch.tensor([ep_id], dtype=torch.int32, device=device)
    buf.add_transition(trans.detach())

    for step_i in range(n_env_steps):
        if step_i < warmup_steps:
            if hasattr(env.action_space, "discrete") or hasattr(env.action_space, "n"):
                n_a = int(env.action_space.shape[0])
                a_idx = np.random.randint(0, n_a)
                act_np = np.zeros((n_a,), dtype=np.float32)
                act_np[a_idx] = 1.0
            else:
                act_np = np.random.uniform(-1.0, 1.0, size=env.action_space.shape).astype(np.float32)
        else:
            act_np = act[0].detach().cpu().numpy()

        next_obs, rew, done, _ = env.step(act_np)
        cur_ret += float(rew)
        if done:
            ep_returns.append(cur_ret)
            cur_ret = 0.0

        trans = make_obs_td(next_obs, rew, device)
        with torch.no_grad():
            act, agent_state = agent.act(trans.clone(), agent_state, eval=False)
        done_t = torch.tensor([bool(done)], dtype=torch.bool, device=device)
        trans["action"] = act * ~done_t.unsqueeze(-1)
        trans["stoch"] = agent_state["stoch"]
        trans["deter"] = agent_state["deter"]
        trans["episode"] = torch.tensor([ep_id], dtype=torch.int32, device=device)
        buf.add_transition(trans.detach())

        if done:
            next_obs = env.reset()
            trans = make_obs_td(next_obs, 0.0, device)
            with torch.no_grad():
                act, agent_state = agent.act(trans.clone(), agent_state, eval=False)
            trans["action"] = act
            trans["stoch"] = agent_state["stoch"]
            trans["deter"] = agent_state["deter"]
            trans["episode"] = torch.tensor([ep_id], dtype=torch.int32, device=device)
            buf.add_transition(trans.detach())

        if step_i >= warmup_steps and updates_done < n_updates:
            update_budget += updates_per_step
            while update_budget >= 1.0 and updates_done < n_updates:
                agent.update(buf)
                updates_done += 1
                update_budget -= 1.0
                if updates_done in (500, 1000, 2000, 3000, 4000):
                    dt = time.perf_counter() - t0
                    last5 = round(float(np.mean(ep_returns[-5:])), 3) if ep_returns else None
                    print(f"    [{suite}_{task}] upd={updates_done}/{n_updates} step={step_i} elapsed={dt:.1f}s eps={len(ep_returns)} last5_ret={last5}", flush=True)

    while updates_done < n_updates:
        agent.update(buf)
        updates_done += 1

    env.close()
    train_s = time.perf_counter() - t0
    info = {
        "n_env_steps": n_env_steps,
        "n_updates": updates_done,
        "buffer_count": int(buf.count()),
        "episodes_finished": len(ep_returns),
        "mean_ep_return_all": round(float(np.mean(ep_returns)), 3) if ep_returns else None,
        "mean_ep_return_last5": round(float(np.mean(ep_returns[-5:])), 3) if ep_returns else None,
        "max_ep_return": round(float(np.max(ep_returns)), 3) if ep_returns else None,
        "train_wall_s": round(train_s, 2),
        "stoch_x_discrete": f"{agent.rssm._stoch}x{agent.rssm._discrete}",
    }
    return agent, buf, info


def continue_with_faster_critic_ema(
    base_agent: dreamer_mod.Dreamer,
    buf: Buffer,
    cfg,
    extra_updates: int = 1000,
) -> Tuple[dreamer_mod.Dreamer, Dict]:
    """Branch from upd=4000 agent and apply Audit #61 P1-5 FasterCriticEMA (independent 2x LaProp LR + EMA=0.10 + extra critic step)."""
    t0 = time.perf_counter()
    # Restore eager before deepcopy to avoid cloning compiled wrappers
    was_compiled = hasattr(base_agent, "_cal_grad_eager")
    if was_compiled:
        base_agent._cal_grad = base_agent._cal_grad_eager
    agent = copy.deepcopy(base_agent)
    agent.slow_target_fraction = 0.10

    val_params = [p for n, p in agent._named_params.items() if n.startswith("value.")]
    other_params = [p for n, p in agent._named_params.items() if not n.startswith("value.")]
    agent._optimizer = LaProp(
        [
            {"params": other_params, "lr": float(cfg.model.lr)},
            {"params": val_params, "lr": float(cfg.model.lr) * 2.0},
        ],
        lr=float(cfg.model.lr),
        betas=(float(cfg.model.beta1), float(cfg.model.beta2)),
        eps=float(cfg.model.eps),
    )
    agent._scheduler = LambdaLR(agent._optimizer, lambda step: 1.0)  # already post-warmup
    # Re-bind frozen views to cloned parameters!
    agent.clone_and_freeze()
    compile_agent_default(agent)

    for u in range(extra_updates):
        agent.update(buf)
        # 1 extra critic-only update per step (strictly value params only)
        batch, _, initial = buf.sample(prefer_online=False)
        data = agent.preprocess(batch.clone())
        with torch.no_grad():
            embed = agent._frozen_encoder(data)
            post_stoch, post_deter, _ = agent._frozen_rssm.observe(embed, data["action"], initial, data["is_first"])
            start = (post_stoch.reshape(-1, *post_stoch.shape[2:]), post_deter.reshape(-1, *post_deter.shape[2:]))
            imag_feat, _ = agent._imagine(start, agent.imag_horizon + 1)
            imag_reward = agent._frozen_reward(imag_feat).mode()
            imag_cont = agent._frozen_cont(imag_feat).mean
            imag_value = agent._frozen_value(imag_feat).mode()
            imag_slow_value = agent._frozen_slow_value(imag_feat).mode()
            disc = 1.0 - 1.0 / agent.horizon
            weight = torch.cumprod(imag_cont * disc, dim=1)
            ret = agent._lambda_return(
                torch.zeros_like(imag_cont), 1.0 - imag_cont, imag_reward, imag_value, imag_value, disc, agent.lamb
            )
            tar_padded = torch.cat([ret, 0.0 * ret[:, -1:]], dim=1)
        agent._optimizer.zero_grad(set_to_none=True)
        v_dist = agent.value(imag_feat)
        v_loss = torch.mean(
            weight[:, :-1].detach()
            * (-v_dist.log_prob(tar_padded.detach()) - v_dist.log_prob(imag_slow_value.detach()))[:, :-1].unsqueeze(-1)
        )
        v_loss.backward()
        agent._agc(val_params)
        agent._optimizer.step()
        agent._update_slow_target()
        if (u + 1) in (500, 1000):
            print(f"    [breakout_FasterCriticEMA] extra_upd={u+1}/{extra_updates} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    return agent, {
        "base_updates": 4000,
        "extra_updates_with_faster_critic": extra_updates,
        "total_updates": 4000 + extra_updates,
        "critic_lr_mult": 2.0,
        "slow_target_fraction": 0.10,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


@torch.no_grad()
def extract_posterior_root_pool(agent: dreamer_mod.Dreamer, buf: Buffer, n_batches: int = 20):
    stochs, deters = [], []
    for _ in range(n_batches):
        batch, _, initial = buf.sample(prefer_online=False)
        data = agent.preprocess(batch.clone())
        B, T = data.shape[:2]
        embed = agent._frozen_encoder(data)
        post_stoch, post_deter, _ = agent._frozen_rssm.observe(embed, data["action"], initial, data["is_first"])
        stochs.append(post_stoch.reshape(B * T, *post_stoch.shape[2:]))
        deters.append(post_deter.reshape(B * T, *post_deter.shape[2:]))
    return torch.cat(stochs, dim=0), torch.cat(deters, dim=0)


@torch.no_grad()
def compute_rollout_deltas(agent: dreamer_mod.Dreamer, feats: torch.Tensor):
    M, G, T_imag, Fdim = feats.shape
    H = T_imag - 1
    flat_f = feats.reshape(M * G, T_imag, Fdim)
    imag_reward = agent._frozen_reward(flat_f).mode()
    imag_cont = agent._frozen_cont(flat_f).mean
    imag_value = agent._frozen_value(flat_f).mode()
    disc = 1.0 - 1.0 / agent.horizon
    weight = torch.cumprod(imag_cont * disc, dim=1)[:, :-1, 0].reshape(M, G, H)
    ret = agent._lambda_return(
        torch.zeros_like(imag_cont), 1.0 - imag_cont, imag_reward, imag_value, imag_value, disc, agent.lamb
    )
    delta = (ret - imag_value[:, :-1])[:, :, 0].reshape(M, G, H)
    ema_lo, ema_hi = agent.return_ema.ema_vals[0], agent.return_ema.ema_vals[1]
    ret_scale = float(torch.clamp(ema_hi - ema_lo, min=1.0).item())
    return delta, weight, ret[:, :, 0].reshape(M, G, H), ret_scale


@torch.no_grad()
def run_horizon_microscope(agent, pool_stoch, pool_deter, M_roots: int = 1024, G: int = 2, seed: int = 777) -> Dict:
    set_all_seeds(seed)
    idx = torch.randperm(pool_stoch.shape[0], device=pool_stoch.device)[:M_roots]
    st0, dt0 = pool_stoch[idx], pool_deter[idx]
    H_plus = agent.imag_horizon + 1
    H = agent.imag_horizon

    f_crn, _, s_crn = imagine_forked(agent, st0, dt0, H_plus, num_branches=G, use_crn=True)
    d_crn, w_crn, _, _ = compute_rollout_deltas(agent, f_crn)

    f_ind, _, s_ind = imagine_forked(agent, st0, dt0, H_plus, num_branches=G, use_crn=False)
    d_ind, w_ind, _, _ = compute_rollout_deltas(agent, f_ind)

    def _weff(feats_mg, w_mg):
        M_, G_, T_im, F_ = feats_mg.shape
        pol = agent._frozen_actor(feats_mg[:, :, :-1, :].reshape(M_ * G_ * (T_im - 1), F_))
        sn2 = compute_analytic_score_norm_sq(pol).reshape(M_, G_, T_im - 1)
        return (w_mg ** 2) * sn2, sn2, pol

    weff_crn, sn2_crn, pol_crn = _weff(f_crn, w_crn)
    weff_ind, _, _ = _weff(f_ind, w_ind)

    beta_crn_u, loo_crn, rho_crn_u, folds_crn_u = compute_cross_fitted_beta(d_crn, weights=None)
    beta_crn_w, _, rho_crn_w, folds_crn_w = compute_cross_fitted_beta(d_crn, weights=weff_crn)
    beta_ind_w, loo_ind, rho_ind_w, folds_ind_w = compute_cross_fitted_beta(d_ind, weights=weff_ind)
    _, _, rho_ind_u, _ = compute_cross_fitted_beta(d_ind, weights=None)

    def _pearson_per_t(d):
        x = d[:, 0, :] - d[:, 0, :].mean(dim=0, keepdim=True)
        y = d[:, 1, :] - d[:, 1, :].mean(dim=0, keepdim=True)
        r = (x * y).mean(dim=0) / (x.std(dim=0) * y.std(dim=0) + 1e-8)
        return [round(float(v), 4) for v in r.cpu().tolist()]

    def _stoch_match_per_t(s):
        i0 = s[:, 0, :H].argmax(dim=-1)
        i1 = s[:, 1, :H].argmax(dim=-1)
        m = (i0 == i1).to(torch.float32).mean(dim=(0, 2))
        return [round(float(v), 4) for v in m.cpu().tolist()]

    p_crn = _pearson_per_t(d_crn)
    p_ind = _pearson_per_t(d_ind)
    delta_p_cen = [round(p_crn[t] - p_ind[t], 4) for t in range(H)]

    weff_flat_t0 = weff_crn[:, :, 0].reshape(-1)
    weff_flat_all = weff_crn.reshape(-1)
    sn2_flat_all = sn2_crn.reshape(-1)

    std_stats = {}
    if hasattr(pol_crn, "base_dist") and hasattr(pol_crn.base_dist, "stddev"):
        sd = pol_crn.base_dist.stddev.reshape(-1)
        std_stats = {
            "actor_std_p05": round(float(torch.quantile(sd, 0.05).item()), 4),
            "actor_std_p50": round(float(torch.quantile(sd, 0.50).item()), 4),
            "actor_std_p95": round(float(torch.quantile(sd, 0.95).item()), 4),
            "actor_std_max_to_min_ratio": round(float(sd.max().item() / (sd.min().item() + 1e-8)), 2),
        }

    e_delta2 = float(0.5 * ((d_crn[:, :, 0] ** 2).mean().item() + (d_ind[:, :, 0] ** 2).mean().item()))
    e_shared_ind = float((d_ind[:, :, 0] * loo_ind[:, :, 0]).mean().item())
    e_shared_crn = float((d_crn[:, :, 0] * loo_crn[:, :, 0]).mean().item())

    return {
        "M_roots": M_roots,
        "G": G,
        "score_norm_heterogeneity": {
            "weff_p95_to_p05_t0": round(float(torch.quantile(weff_flat_t0, 0.95) / (torch.quantile(weff_flat_t0, 0.05) + 1e-12)), 2),
            "weff_p95_to_p05_all_t": round(float(torch.quantile(weff_flat_all, 0.95) / (torch.quantile(weff_flat_all, 0.05) + 1e-12)), 2),
            "weff_p99_to_p01_all_t": round(float(torch.quantile(weff_flat_all, 0.99) / (torch.quantile(weff_flat_all, 0.01) + 1e-12)), 2),
            "score_norm_sq_p95_to_p05": round(float(torch.quantile(sn2_flat_all, 0.95) / (torch.quantile(sn2_flat_all, 0.05) + 1e-12)), 2),
            **std_stats,
        },
        "t0_orthogonal_decomposition": {
            "E_delta_sq_t0": round(e_delta2, 6),
            "frac_root_critic_lag_indep": round(e_shared_ind / max(1e-12, e_delta2), 4),
            "frac_crn_transition_luck_extra": round((e_shared_crn - e_shared_ind) / max(1e-12, e_delta2), 4),
            "frac_action_plus_resid": round((e_delta2 - e_shared_crn) / max(1e-12, e_delta2), 4),
        },
        "horizon_t0_to_t14": {
            "rho_crn_unweighted": [round(float(v), 4) for v in rho_crn_u.cpu().tolist()],
            "rho_indep_unweighted": [round(float(v), 4) for v in rho_ind_u.cpu().tolist()],
            "rho_crn_gradweighted": [round(float(v), 4) for v in rho_crn_w.cpu().tolist()],
            "rho_indep_gradweighted": [round(float(v), 4) for v in rho_ind_w.cpu().tolist()],
            "pearson_crn": p_crn,
            "pearson_indep": p_ind,
            "delta_rho_cen_crn_minus_indep": delta_p_cen,
            "stoch_match_crn": _stoch_match_per_t(s_crn),
            "stoch_match_indep": _stoch_match_per_t(s_ind),
            "beta_cf_unweighted_mean": [round(float(v), 4) for v in folds_crn_u.mean(dim=0).cpu().tolist()],
            "beta_cf_gradweighted_mean": [round(float(v), 4) for v in folds_crn_w.mean(dim=0).cpu().tolist()],
            "beta_cf_indep_gradweighted_mean": [round(float(v), 4) for v in folds_ind_w.mean(dim=0).cpu().tolist()],
        },
        "summary_means": {
            "mean_rho_crn_gradw_all_t": round(float(rho_crn_w.mean().item()), 4),
            "mean_rho_ind_gradw_all_t": round(float(rho_ind_w.mean().item()), 4),
            "mean_delta_rho_cen_t1_14": round(float(np.mean(delta_p_cen[1:])), 4),
            "delta_rho_cen_t0": delta_p_cen[0],
            "delta_rho_cen_t14": delta_p_cen[-1],
            "stoch_match_crn_t14": _stoch_match_per_t(s_crn)[-1],
            "stoch_match_indep_t14": _stoch_match_per_t(s_ind)[-1],
        },
    }


def _actor_reinforce_grad(agent, feats_flat, actions_flat, weight_flat, adv_flat) -> torch.Tensor:
    agent.actor.zero_grad(set_to_none=True)
    policy = agent.actor(feats_flat)
    lp = policy.log_prob(actions_flat)[:, :-1]
    loss = torch.mean(weight_flat.detach() * -(lp * adv_flat.detach()))
    loss.backward()
    grads = [p.grad.detach().reshape(-1) for p in agent.actor.parameters() if p.grad is not None]
    return torch.cat(grads, dim=0).to(torch.float64)


def run_total_variance_microscope(
    agent: dreamer_mod.Dreamer,
    pool_stoch: torch.Tensor,
    pool_deter: torch.Tensor,
    R_outer: int = 24,
    K_inner: int = 4,
    seed: int = 999,
) -> Dict:
    """Measure matched-B=1024 actor gradient total variance (ANOVA: Between + Within) & unbiasedness."""
    set_all_seeds(seed)
    N_pool = pool_stoch.shape[0]
    H_plus = agent.imag_horizon + 1
    H = agent.imag_horizon
    outer_perms = [torch.randint(0, N_pool, (2048,), device=pool_stoch.device) for _ in range(R_outer)]

    arms = [
        ("B0_Vanilla_G1_B1024", {"mode": "vanilla", "M": 1024, "G": 1}),
        ("Veto1a_LargeBatch_G1_B2048", {"mode": "vanilla", "M": 2048, "G": 1}),
        ("Veto1b_BatchLOO_G1_B1024", {"mode": "batch_loo", "M": 1024, "G": 1}),
        ("Veto1c_IndepRNG_FixedBeta1_G2_B1024", {"mode": "fork", "M": 512, "G": 2, "crn": False, "beta_mode": "fixed1", "grad_w": False}),
        ("Veto1c_IndepRNG_GradWeighted_G2_B1024", {"mode": "fork", "M": 512, "G": 2, "crn": False, "beta_mode": "cf", "grad_w": True}),
        ("ForkCRN_FixedBeta1_G2_B1024", {"mode": "fork", "M": 512, "G": 2, "crn": True, "beta_mode": "fixed1", "grad_w": False}),
        ("ForkCRN_Unweighted_G2_B1024", {"mode": "fork", "M": 512, "G": 2, "crn": True, "beta_mode": "cf", "grad_w": False}),
        ("ForkCRN_GradWeighted_G2_B1024", {"mode": "fork", "M": 512, "G": 2, "crn": True, "beta_mode": "cf", "grad_w": True}),
        ("ForkCRN_GradWeighted_G4_B1024", {"mode": "fork", "M": 256, "G": 4, "crn": True, "beta_mode": "cf", "grad_w": True}),
        ("ForkCRN_CriticDecoupled_M1024_G2_B2048", {"mode": "fork", "M": 1024, "G": 2, "crn": True, "beta_mode": "cf", "grad_w": True}),
        ("ForkCRN_RootOnly_t0_GradW_G2_B1024", {"mode": "fork", "M": 512, "G": 2, "crn": True, "beta_mode": "root_t0", "grad_w": True}),
    ]

    arm_grads: Dict[str, torch.Tensor] = {}
    for arm_name, spec in arms:
        set_all_seeds(seed + 31)
        grads_rk = []
        for r in range(R_outer):
            perm = outer_perms[r]
            inner_list = []
            for k in range(K_inner):
                mode = spec["mode"]
                if mode in ("vanilla", "batch_loo"):
                    M = spec["M"]
                    idx = perm[:M]
                    f, a, _ = imagine_forked(agent, pool_stoch[idx], pool_deter[idx], H_plus, num_branches=1, use_crn=False)
                    delta, weight, _, ret_scale = compute_rollout_deltas(agent, f)
                    if mode == "batch_loo":
                        d_m = delta[:, 0, :]
                        loo_b = (d_m.sum(dim=0, keepdim=True) - d_m) / float(M - 1)
                        adv = (d_m - loo_b) / ret_scale
                    else:
                        adv = delta[:, 0, :] / ret_scale
                    g_vec = _actor_reinforce_grad(
                        agent, f.reshape(M, H_plus, -1), a.reshape(M, H_plus, -1), weight.reshape(M, H), adv
                    )
                else:
                    M, G = spec["M"], spec["G"]
                    idx = perm[:M]
                    f, a, _ = imagine_forked(agent, pool_stoch[idx], pool_deter[idx], H_plus, num_branches=G, use_crn=spec["crn"])
                    delta, weight, _, ret_scale = compute_rollout_deltas(agent, f)
                    w_eff = None
                    if spec.get("grad_w", False):
                        with torch.no_grad():
                            pol = agent._frozen_actor(f[:, :, :-1, :].reshape(M * G * H, -1))
                            sn2 = compute_analytic_score_norm_sq(pol).reshape(M, G, H)
                            w_eff = (weight ** 2) * sn2
                    beta_cf, loo, _, _ = compute_cross_fitted_beta(delta, weights=w_eff)
                    bm = spec["beta_mode"]
                    if bm == "fixed1":
                        adv = (delta - loo) / ret_scale
                    elif bm == "cf":
                        adv = (delta - beta_cf * loo) / ret_scale
                    elif bm == "root_t0":
                        beta_t0 = torch.zeros_like(beta_cf)
                        beta_t0[:, :, 0] = beta_cf[:, :, 0]
                        adv = (delta - beta_t0 * loo) / ret_scale
                    else:
                        raise ValueError(bm)
                    g_vec = _actor_reinforce_grad(
                        agent, f.reshape(M * G, H_plus, -1), a.reshape(M * G, H_plus, -1), weight.reshape(M * G, H), adv.reshape(M * G, H)
                    )
                inner_list.append(g_vec.cpu())
            grads_rk.append(torch.stack(inner_list, dim=0))
        arm_grads[arm_name] = torch.stack(grads_rk, dim=0)  # (R, K, D)

    # Compute BOTH references:
    # (1) LB2048 reference mean (pure unbiased G=1)
    # (2) High-precision low-variance unbiased reference mean from CriticDecoupled_M1024_G2 (96 reps x 2048 CRN rollouts)
    g_ref_lb = arm_grads["Veto1a_LargeBatch_G1_B2048"].mean(dim=(0, 1))
    g_ref_hi = arm_grads["ForkCRN_CriticDecoupled_M1024_G2_B2048"].mean(dim=(0, 1))
    lb_norm = float(torch.linalg.norm(g_ref_lb).item())
    hi_norm = float(torch.linalg.norm(g_ref_hi).item())

    def _anova(G_rk: torch.Tensor) -> Dict:
        R, K, D = G_rk.shape
        g_bar_r = G_rk.mean(dim=1)  # (R, D)
        g_bar = g_bar_r.mean(dim=0)  # (D,)
        diff_in = G_rk - g_bar_r.unsqueeze(1)
        v_within = float(((diff_in ** 2).sum(dim=(1, 2)) / float(K - 1)).mean().item())
        diff_out = g_bar_r - g_bar.unsqueeze(0)
        v_outer_means = float(((diff_out ** 2).sum(dim=1)).sum().item() / float(R - 1))
        v_between = max(0.0, v_outer_means - v_within / float(K))
        v_total = v_between + v_within
        kappa = float(v_between / max(1e-20, v_within))
        cos_lb = float(F.cosine_similarity(g_bar.unsqueeze(0), g_ref_lb.unsqueeze(0)).item()) if lb_norm > 1e-12 else 0.0
        cos_hi = float(F.cosine_similarity(g_bar.unsqueeze(0), g_ref_hi.unsqueeze(0)).item()) if hi_norm > 1e-12 else 0.0
        snr = float((hi_norm ** 2) / max(1e-20, v_total))
        return {
            "v_total": v_total,
            "v_between_roots": v_between,
            "v_within_roots": v_within,
            "kappa_between_over_within": round(kappa, 4),
            "between_share_pct": round(100.0 * v_between / max(1e-20, v_total), 2),
            "within_share_pct": round(100.0 * v_within / max(1e-20, v_total), 2),
            "grad_snr": round(snr, 6),
            "cos_vs_LB2048": round(cos_lb, 5),
            "cos_vs_highprec_ref": round(cos_hi, 5),
        }

    raw = {n: _anova(g) for n, g in arm_grads.items()}
    v_b0 = raw["B0_Vanilla_G1_B1024"]["v_total"]
    v_bloo = raw["Veto1b_BatchLOO_G1_B1024"]["v_total"]
    v_ind = raw["Veto1c_IndepRNG_GradWeighted_G2_B1024"]["v_total"]
    v_lb = raw["Veto1a_LargeBatch_G1_B2048"]["v_total"]

    out = {
        "R_outer": R_outer,
        "K_inner": K_inner,
        "lb2048_mean_l2_norm": lb_norm,
        "highprec_ref_l2_norm": hi_norm,
        "cos_LB2048_vs_highprec_ref": round(float(F.cosine_similarity(g_ref_lb.unsqueeze(0), g_ref_hi.unsqueeze(0)).item()), 5),
        "B0_kappa_between_over_within": raw["B0_Vanilla_G1_B1024"]["kappa_between_over_within"],
        "BatchLOO_kappa_between_over_within": raw["Veto1b_BatchLOO_G1_B1024"]["kappa_between_over_within"],
        "arms": {},
    }
    for n, st in raw.items():
        st["var_ratio_vs_B0"] = round(st["v_total"] / max(1e-20, v_b0), 4)
        st["var_ratio_vs_BatchLOO"] = round(st["v_total"] / max(1e-20, v_bloo), 4)
        st["var_ratio_vs_IndepGradW"] = round(st["v_total"] / max(1e-20, v_ind), 4)
        st["var_ratio_vs_LB2048"] = round(st["v_total"] / max(1e-20, v_lb), 4)
        out["arms"][n] = st
    return out


def eval_checkpoint(tag: str, agent, buf, train_info: Dict) -> Dict:
    pool_st, pool_dt = extract_posterior_root_pool(agent, buf, n_batches=20)
    hor_g2 = run_horizon_microscope(agent, pool_st, pool_dt, M_roots=1024, G=2, seed=777)
    gv = run_total_variance_microscope(agent, pool_st, pool_dt, R_outer=24, K_inner=4, seed=999)

    sm = hor_g2["summary_means"]
    sh = hor_g2["score_norm_heterogeneity"]
    a_unw = gv["arms"]["ForkCRN_Unweighted_G2_B1024"]
    a_gw = gv["arms"]["ForkCRN_GradWeighted_G2_B1024"]
    a_ind = gv["arms"]["Veto1c_IndepRNG_GradWeighted_G2_B1024"]
    a_bloo = gv["arms"]["Veto1b_BatchLOO_G1_B1024"]
    a_dec = gv["arms"]["ForkCRN_CriticDecoupled_M1024_G2_B2048"]

    # Compute theoretical critical kappa* for G=2 at observed mean weighted rho
    rho_bar = max(0.0, min(0.999, sm["mean_rho_crn_gradw_all_t"]))
    # At matched B=M*G (G=2): TotalVar_CRN / TotalVar_B0 = (2*kappa + (1 - rho^2)) / (kappa + 1) < 1 <=> kappa < rho^2
    # Wait: for G=2, M=B/2: between variance scales by G=2, within variance scales by (1 - rho^2) (since each branch has MSE ratio 1-rho^2, average of 2 correlated branches? Let's check exact!)
    # Actually let's record raw kappa directly; the real pass/fail is directly measured TotalGradVar ratio!
    print(
        f"  [{tag}] weff_p95/p05={sh['weff_p95_to_p05_all_t']} | d_rho_cen(t1..14)={sm['mean_delta_rho_cen_t1_14']:+.4f} "
        f"| B0_kappa={gv['B0_kappa_between_over_within']:.4f} (BLOO_kappa={gv['BatchLOO_kappa_between_over_within']:.4f}) "
        f"| cos_LB_vs_hi={gv['cos_LB2048_vs_highprec_ref']:.4f}\n"
        f"    Var/B0: BLOO={a_bloo['var_ratio_vs_B0']:.4f}x, IndGW={a_ind['var_ratio_vs_B0']:.4f}x, "
        f"Unw_G2={a_unw['var_ratio_vs_B0']:.4f}x, GradW_G2={a_gw['var_ratio_vs_B0']:.4f}x "
        f"| GradW_G2/BLOO={a_gw['var_ratio_vs_BatchLOO']:.4f}x, GradW_G2/IndGW={a_gw['var_ratio_vs_IndepGradW']:.4f}x "
        f"| Decoupled/LB2048={a_dec['var_ratio_vs_LB2048']:.4f}x",
        flush=True,
    )
    del pool_st, pool_dt
    return {
        "train_info": train_info,
        "horizon_G2": hor_g2,
        "grad_variance_B1024": gv,
    }


def main():
    t_start = time.perf_counter()
    patch_r2dreamer_fp32(dreamer_mod)

    report = {
        "meta": {
            "experiment": "AR109-02_Phase0_ProposalB_PostWarmup_upd4000",
            "gpu_name": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "compute_dtype": str(dreamer_mod.COMPUTE_DTYPE),
            "compile_mode": "default",
        },
        "checkpoints": {},
    }

    # 1. Atari Breakout sticky=True (upd=4000 default + branched FasterCriticEMA to upd=5000)
    print("[Proposal B · 1/4] Training Atari Breakout sticky (size12M, upd=4000)...", flush=True)
    cfg_brk = load_r2d_config("atari100k.yaml", "size12M.yaml", "atari_breakout")
    agent_brk, buf_brk, info_brk = train_online_to_updates(
        "atari", "breakout", "atari100k.yaml", "size12M.yaml", sticky=True,
        n_env_steps=8000, n_updates=4000, seed=101,
    )
    report["checkpoints"]["atari_breakout_sticky_upd4000_default"] = eval_checkpoint(
        "breakout_upd4000_default", agent_brk, buf_brk, info_brk
    )

    print("[Proposal B · 2/4] Continuing Breakout with FasterCriticEMA (2x value LR + EMA=0.10 + extra critic step, +1000 upd)...", flush=True)
    agent_brk_fast, info_fast = continue_with_faster_critic_ema(agent_brk, buf_brk, cfg_brk, extra_updates=1000)
    report["checkpoints"]["atari_breakout_sticky_upd5000_FasterCriticEMA"] = eval_checkpoint(
        "breakout_upd5000_FasterCriticEMA", agent_brk_fast, buf_brk, info_fast
    )
    del agent_brk, agent_brk_fast, buf_brk
    torch.cuda.empty_cache()

    # 2. MetaWorld peg-insert-side-v3 (upd=4000, exact train_ratio=512: 8000 steps -> 4000 upd)
    print("[Proposal B · 3/4] Training MetaWorld peg-insert-side-v3 (size12M, upd=4000)...", flush=True)
    agent_mw, buf_mw, info_mw = train_online_to_updates(
        "metaworld", "peg-insert-side", "metaworld.yaml", "size12M.yaml", sticky=False,
        n_env_steps=8000, n_updates=4000, seed=101,
    )
    report["checkpoints"]["metaworld_peg_insert_side_v3_upd4000"] = eval_checkpoint(
        "metaworld_peg_upd4000", agent_mw, buf_mw, info_mw
    )
    del agent_mw, buf_mw
    torch.cuda.empty_cache()

    # 3. DMControl walker_run clean dense-reward proprio guardrail (upd=4000, exact train_ratio=512)
    print("[Proposal B · 4/4] Training DMC walker_run clean dense-reward guardrail (size12M, upd=4000)...", flush=True)
    agent_dmc, buf_dmc, info_dmc = train_online_to_updates(
        "dmc", "walker_run", "dmc_proprio.yaml", "size12M.yaml", sticky=False,
        n_env_steps=8000, n_updates=4000, seed=101,
    )
    report["checkpoints"]["dmc_walker_run_clean_upd4000"] = eval_checkpoint(
        "dmc_walker_run_upd4000", agent_dmc, buf_dmc, info_dmc
    )
    del agent_dmc, buf_dmc
    torch.cuda.empty_cache()

    total_s = time.perf_counter() - t_start
    report["meta"]["total_wall_seconds"] = round(total_s, 2)
    report["meta"]["total_gpuh"] = round(total_s / 3600.0, 5)

    out_path = Path("/root/qll/ar-exp/AR109-02/results/phase0_upd4000_microscope.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Proposal B] DONE in {total_s:.1f}s ({total_s/3600.0:.4f} GPUh). Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
