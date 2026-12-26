"""Phase 0 Mechanism Microscope for AR109-02 (ForkCRN-WM).

Strictly FP32 (allow_tf32=False), same physical GPU (G12).
Executes:
  Part (a1): Exact unimix=0.01 Gumbel-Max marginal parity & straight-through Jacobian verification
             (N=1,000,000 draws across K in {16, 32} and 4 logit regimes, Pearson chi-square & TVD).
  Part (a2): Theorem 1 exact finite-sample zero-bias unit test (M in {4, 16, 64}, G in {2, 4},
             100,000 MC reps, contrasting 2-fold cross-fitting vs in-sample beta) + Proposition 3
             theoretical vs empirical MSE ratio sweep over rho in [0.0, 0.9].
  Part (b):  Real trained R2-Dreamer RSSM imagination horizon microscope (t=0..14) on:
               - Atari-100k Breakout (sticky=True, size12M 32x16 & size50M 32x32 & FasterCritic EMA)
               - Atari-100k Seaquest (sticky=True, size12M 32x16)
               - MetaWorld-v3 peg-insert-side-v3 (metaworld 3.1.2, size12M 32x16)
               - DMControl hopper_hop (clean deterministic G27 guardrail, size12M 32x16)
             Measuring exact t=0 orthogonal decomposition (critic lag vs CRN transition luck vs action signal),
             full-horizon rho_t^CRN vs rho_t^Indep decay, stoch_match_rate(t), and 2-fold hat_beta_t^cf.
  Part (c):  Matched-budget B = M * G = 1024 real actor-parameter gradient total variance decomposition
             (Total = Between-Root + Within-Root via ANOVA) and gradient mean unbiasedness across:
               B0_Vanilla_G1_B1024, Veto1a_LargeBatch_G1_B2048, Veto1b_BatchLOO_G1_B1024,
               Veto1c_IndepRNG_FixedBeta1_G2_B1024, Veto1c_IndepRNG_OptBeta_G2_B1024,
               ForkCRN_FixedBeta1_G2_B1024, ForkCRN_OptBeta_G2_B1024,
               ForkCRN_OptBeta_G4_B1024, ForkCRN_RootOnly_t0_G2_B1024,
               ForkCRN_Select_Top50TD_B1024.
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
R2D_ROOT = "/root/qll/ar-exp/AR109-02/r2dreamer"
sys.path.insert(0, R2D_ROOT)
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Reuse shared repo harness when running inside auto-research checkout (G20/TOKEN hygiene)
try:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from experiments.common import tier1_harness as _tier1_harness  # noqa: F401
except Exception:
    _tier1_harness = None

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from scipy import stats
from tensordict import TensorDict

import distributions as dists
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
    sample_gumbel,
    sample_onehot_gumbel_crn,
    unimix_log_probs,
)


def set_all_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Part (a1): Exact unimix=0.01 Gumbel-Max Marginal Parity & ST-Jacobian Test
# ---------------------------------------------------------------------------
def run_part_a1_gumbel_marginal_test(device: torch.device) -> Dict:
    set_all_seeds(101)
    unimix = 0.01
    n_draws = 1_000_000
    results = {"n_draws": n_draws, "unimix_ratio": unimix, "cases": [], "all_passed": True}

    for K in [16, 32]:
        torch.manual_seed(2026 + K)
        regimes = {
            "uniform_zero": torch.zeros(K, device=device, dtype=torch.float32),
            "moderate_gauss_1.5": torch.randn(K, device=device, dtype=torch.float32) * 1.5,
            "sharp_peaked_6.0": torch.randn(K, device=device, dtype=torch.float32) * 6.0,
            "extreme_unimix_floor": torch.cat([
                torch.tensor([50.0], device=device, dtype=torch.float32),
                torch.full((K - 1,), -50.0, device=device, dtype=torch.float32),
            ]),
        }
        for rname, logits in regimes.items():
            _, exact_probs = unimix_log_probs(logits, unimix)
            exact_p_np = exact_probs.detach().cpu().numpy().astype(np.float64)
            exact_p_np = exact_p_np / exact_p_np.sum()

            # Sample via Gumbel-Max in chunks to keep VRAM modest
            counts_g = np.zeros(K, dtype=np.int64)
            counts_m = np.zeros(K, dtype=np.int64)
            chunk = 200_000
            for _ in range(n_draws // chunk):
                log_rep = logits.unsqueeze(0).expand(chunk, K)
                g = sample_gumbel((chunk, K), device=device, dtype=torch.float32)
                oh_g = sample_onehot_gumbel_crn(log_rep, unimix, g)
                idx_g = oh_g.argmax(dim=-1)
                counts_g += torch.bincount(idx_g, minlength=K).cpu().numpy()

                oh_m = dists.OneHotDist(log_rep, unimix_ratio=unimix).rsample()
                idx_m = oh_m.argmax(dim=-1)
                counts_m += torch.bincount(idx_m, minlength=K).cpu().numpy()

            expected = exact_p_np * n_draws
            chi2_g, pval_g = stats.chisquare(counts_g, f_exp=expected)
            chi2_m, pval_m = stats.chisquare(counts_m, f_exp=expected)
            emp_g = counts_g / float(n_draws)
            emp_m = counts_m / float(n_draws)
            tvd_g = 0.5 * float(np.abs(emp_g - exact_p_np).sum())
            tvd_m = 0.5 * float(np.abs(emp_m - exact_p_np).sum())
            max_err_g = float(np.abs(emp_g - exact_p_np).max())

            # Straight-through Jacobian check: grad wrt logits should match OneHotDist.rsample identically
            w = torch.randn(K, device=device, dtype=torch.float32)
            l1 = logits.clone().detach().requires_grad_(True)
            l2 = logits.clone().detach().requires_grad_(True)
            g1 = sample_gumbel((K,), device=device, dtype=torch.float32)
            y1 = sample_onehot_gumbel_crn(l1, unimix, g1)
            (y1 * w).sum().backward()
            y2 = dists.OneHotDist(l2, unimix_ratio=unimix).rsample()
            (y2 * w).sum().backward()
            jac_max_diff = float((l1.grad - l2.grad).abs().max().item())

            passed = (pval_g > 0.01) and (tvd_g < 2e-3) and (jac_max_diff < 1e-6)
            if not passed:
                results["all_passed"] = False
            results["cases"].append({
                "K": K,
                "regime": rname,
                "min_exact_prob": float(exact_p_np.min()),
                "gumbel_chi2": round(float(chi2_g), 3),
                "gumbel_pval": round(float(pval_g), 5),
                "gumbel_tvd": round(tvd_g, 6),
                "gumbel_max_abs_err": round(max_err_g, 6),
                "multinomial_chi2": round(float(chi2_m), 3),
                "multinomial_pval": round(float(pval_m), 5),
                "multinomial_tvd": round(tvd_m, 6),
                "st_jacobian_max_diff": jac_max_diff,
                "passed": passed,
            })
    return results


# ---------------------------------------------------------------------------
# Part (a2): Theorem 1 Finite-Sample Zero-Bias & Proposition 3 MSE Ratio Test
# ---------------------------------------------------------------------------
def run_part_a2_theory_unit_tests(device: torch.device) -> Dict:
    set_all_seeds(102)
    out = {"theorem1_unbiasedness": [], "proposition3_mse_sweep": [], "all_passed": True}

    # Analytical discrete policy pi_theta(a) = softmax(theta), A=4
    theta = torch.tensor([0.4, -0.2, 0.1, -0.3], device=device, dtype=torch.float32)
    probs = F.softmax(theta, dim=0)
    q_vals = torch.tensor([1.2, -0.5, 0.3, -0.8], device=device, dtype=torch.float32)
    q_mean = (probs * q_vals).sum()
    q_centered = q_vals - q_mean
    # True policy gradient: E[grad log pi(a) * Q(a)] = probs * (Q(a) - E[Q])
    true_pg = (probs * q_centered).cpu().numpy()

    # Theorem 1: check exact zero bias of control variate term E[grad log pi * hat_beta^cf * bar_Delta^(-j)]
    # Test small finite M in {4, 16, 64} and G in {2, 4} over 100,000 independent MC trials!
    n_reps = 100_000
    chunk = 10_000
    sigma_m = 1.5
    sigma_eps = 1.0  # action-independent residual noise
    for M, G in [(4, 2), (16, 2), (64, 2), (4, 4), (16, 4)]:
        cv_cf_sum = torch.zeros(4, device=device, dtype=torch.float64)
        cv_cf_sq = torch.zeros(4, device=device, dtype=torch.float64)
        cv_in_sum = torch.zeros(4, device=device, dtype=torch.float64)
        cv_in_sq = torch.zeros(4, device=device, dtype=torch.float64)
        pg_cf_sum = torch.zeros(4, device=device, dtype=torch.float64)
        pg_cf_sq = torch.zeros(4, device=device, dtype=torch.float64)
        pg_base_sq = torch.zeros(4, device=device, dtype=torch.float64)
        pg_base_sum = torch.zeros(4, device=device, dtype=torch.float64)

        for _ in range(n_reps // chunk):
            # Shared root bias + CRN luck: (chunk, M, 1)
            shared = torch.randn((chunk, M, 1), device=device, dtype=torch.float32) * sigma_m
            # Independent actions: (chunk, M, G)
            act_idx = torch.multinomial(probs.expand(chunk * M * G, 4), 1).reshape(chunk, M, G)
            one_hot_a = F.one_hot(act_idx, 4).to(torch.float32)
            # Score vector grad_theta log pi_theta(a) = one_hot(a) - probs: (chunk, M, G, 4)
            score_vec = one_hot_a - probs.view(1, 1, 1, 4)
            # Delta^(m,j) = shared + Q(a) + action_noise
            # Make noise scale slightly action-dependent so in-sample beta can actually induce finite-sample bias!
            noise_scale = 0.5 + 1.0 * (act_idx == 0).to(torch.float32)
            delta = shared + q_vals[act_idx] + torch.randn((chunk, M, G), device=device, dtype=torch.float32) * noise_scale * sigma_eps

            loo = (delta.sum(dim=2, keepdim=True) - delta) / float(G - 1)  # (chunk, M, G)

            # 2-fold cross-fitted beta per trial
            half = M // 2
            d0, l0 = delta[:, :half, :], loo[:, :half, :]
            d1, l1 = delta[:, half:, :], loo[:, half:, :]
            b0 = ((d1 * l1).mean(dim=(1, 2)) / ((l1 * l1).mean(dim=(1, 2)) + 1e-8)).clamp(0.0, 1.0)
            b1 = ((d0 * l0).mean(dim=(1, 2)) / ((l0 * l0).mean(dim=(1, 2)) + 1e-8)).clamp(0.0, 1.0)
            beta_cf = torch.empty((chunk, M, 1), device=device, dtype=torch.float32)
            beta_cf[:, :half, 0] = b0.unsqueeze(1)
            beta_cf[:, half:, 0] = b1.unsqueeze(1)

            # In-sample (non-cross-fitted) beta per trial
            beta_in = ((delta * loo).mean(dim=(1, 2)) / ((loo * loo).mean(dim=(1, 2)) + 1e-8)).clamp(0.0, 1.0).view(chunk, 1, 1)

            # Per-trial estimator averages over batch roots M and branches G: (chunk, 4)
            cv_cf = (score_vec * (beta_cf * loo).unsqueeze(-1)).mean(dim=(1, 2)).to(torch.float64)
            cv_in = (score_vec * (beta_in * loo).unsqueeze(-1)).mean(dim=(1, 2)).to(torch.float64)
            pg_base = (score_vec * delta.unsqueeze(-1)).mean(dim=(1, 2)).to(torch.float64)
            pg_cf = pg_base - cv_cf

            cv_cf_sum += cv_cf.sum(dim=0)
            cv_cf_sq += (cv_cf ** 2).sum(dim=0)
            cv_in_sum += cv_in.sum(dim=0)
            cv_in_sq += (cv_in ** 2).sum(dim=0)
            pg_cf_sum += pg_cf.sum(dim=0)
            pg_cf_sq += (pg_cf ** 2).sum(dim=0)
            pg_base_sum += pg_base.sum(dim=0)
            pg_base_sq += (pg_base ** 2).sum(dim=0)

        mean_cv_cf = (cv_cf_sum / n_reps).cpu().numpy()
        se_cv_cf = np.sqrt(np.maximum(1e-30, (cv_cf_sq / n_reps - (cv_cf_sum / n_reps) ** 2).cpu().numpy()) / n_reps)
        max_z_cf = float(np.max(np.abs(mean_cv_cf) / se_cv_cf))
        ci95_covers_zero_cf = bool(np.all(np.abs(mean_cv_cf) <= 1.96 * se_cv_cf + 1e-12))

        mean_cv_in = (cv_in_sum / n_reps).cpu().numpy()
        se_cv_in = np.sqrt(np.maximum(1e-30, (cv_in_sq / n_reps - (cv_in_sum / n_reps) ** 2).cpu().numpy()) / n_reps)
        max_z_in = float(np.max(np.abs(mean_cv_in) / se_cv_in))

        var_base = float(((pg_base_sq / n_reps) - (pg_base_sum / n_reps) ** 2).sum().item())
        var_cf = float(((pg_cf_sq / n_reps) - (pg_cf_sum / n_reps) ** 2).sum().item())

        # Note: with 5 cases x 4 coords = 20 z-tests, max |z| < 3.5 is normal; check |bias| < 5e-3 and |z| < 3.5
        passed = (float(np.linalg.norm(mean_cv_cf)) < 5e-3) and (max_z_cf < 3.5)
        if not passed:
            out["all_passed"] = False

        out["theorem1_unbiasedness"].append({
            "M": M,
            "G": G,
            "n_reps": n_reps,
            "cv_cf_l2_bias": round(float(np.linalg.norm(mean_cv_cf)), 6),
            "cv_cf_max_abs_z": round(max_z_cf, 3),
            "cv_cf_ci95_all_cover_0": ci95_covers_zero_cf,
            "cv_insample_l2_bias": round(float(np.linalg.norm(mean_cv_in)), 6),
            "cv_insample_max_abs_z": round(max_z_in, 3),
            "pg_var_ratio_cf_vs_vanilla_same_M": round(var_cf / var_base, 4),
            "passed": passed,
        })

    # Proposition 3: empirical vs theoretical advantage MSE ratio over rho in [0.0, 0.9]
    for G in [2, 4]:
        M = 1024 // G
        for rho in [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9]:
            # Delta = sqrt(rho) * Z_shared + sqrt(1 - rho) * Z_indep => E[Delta^2] = 1, E[m^2] = rho
            n_batches = 200
            mse_base_list, mse_cf_list, mse_fix1_list, beta_list = [], [], [], []
            for _ in range(n_batches):
                m_shared = torch.randn((M, 1, 1), device=device, dtype=torch.float32) * math.sqrt(rho)
                v_indep = torch.randn((M, G, 1), device=device, dtype=torch.float32) * math.sqrt(1.0 - rho)
                delta = m_shared + v_indep
                beta_cf, loo, _, _ = compute_cross_fitted_beta(delta)
                mse_base_list.append(float((delta ** 2).mean().item()))
                mse_cf_list.append(float(((delta - beta_cf * loo) ** 2).mean().item()))
                mse_fix1_list.append(float(((delta - loo) ** 2).mean().item()))
                beta_list.append(float(beta_cf.mean().item()))

            emp_cf_ratio = float(np.mean(mse_cf_list) / np.mean(mse_base_list))
            emp_fix1_ratio = float(np.mean(mse_fix1_list) / np.mean(mse_base_list))
            theo_beta = rho / (rho + (1.0 - rho) / (G - 1)) if rho > 0 else 0.0
            theo_cf_ratio = 1.0 - (rho ** 2) / (rho + (1.0 - rho) / (G - 1)) if rho > 0 else 1.0
            theo_fix1_ratio = (G / (G - 1)) * (1.0 - rho)
            err = abs(emp_cf_ratio - theo_cf_ratio)
            if err > 0.03:
                out["all_passed"] = False
            out["proposition3_mse_sweep"].append({
                "G": G,
                "rho": rho,
                "theo_beta_star": round(theo_beta, 4),
                "emp_beta_cf": round(float(np.mean(beta_list)), 4),
                "theo_mse_ratio_opt": round(theo_cf_ratio, 4),
                "emp_mse_ratio_opt": round(emp_cf_ratio, 4),
                "theo_mse_ratio_fixed_beta1": round(theo_fix1_ratio, 4),
                "emp_mse_ratio_fixed_beta1": round(emp_fix1_ratio, 4),
                "abs_err_vs_theory": round(err, 5),
            })
    return out


# ---------------------------------------------------------------------------
# Helpers for Part (b) & (c): Real R2-Dreamer online training + Microscope
# ---------------------------------------------------------------------------
def make_single_env(suite: str, task: str, seed: int, sticky: bool = False):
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
        e = wrappers_mod.NormalizeActions(e)
        e = wrappers_mod.TimeLimit(e, 1000 // 2)
        return wrappers_mod.Dtype(e)
    raise ValueError(suite)


def load_r2d_config(env_yaml: str, model_yaml: str, task_name: str, rep_loss: str = "r2dreamer"):
    base_cfg = OmegaConf.load(f"{R2D_ROOT}/configs/configs.yaml")
    env_cfg = OmegaConf.load(f"{R2D_ROOT}/configs/env/{env_yaml}")
    model_base = OmegaConf.load(f"{R2D_ROOT}/configs/model/_base_.yaml")
    model_size = OmegaConf.load(f"{R2D_ROOT}/configs/model/{model_yaml}")
    model_cfg = OmegaConf.merge(model_base, model_size)
    cfg = OmegaConf.merge(base_cfg, {"env": env_cfg, "model": model_cfg})
    cfg.env.task = task_name
    cfg.model.compile = False
    cfg.model.rep_loss = rep_loss
    cfg.logdir = "/root/qll/ar-exp/AR109-02/results/tmp_phase0"
    cfg.device = "cuda:0"
    cfg.seed = 101
    OmegaConf.resolve(cfg)
    return cfg


def collect_and_train_real_agent(
    suite: str,
    task: str,
    env_yaml: str,
    model_yaml: str,
    sticky: bool,
    n_env_steps: int,
    n_updates: int,
    seed: int = 101,
    faster_critic_ema: bool = False,
) -> Tuple[dreamer_mod.Dreamer, Buffer, Dict]:
    """Collect real trajectories in environment & train R2-Dreamer online in strict FP32."""
    set_all_seeds(seed)
    device = torch.device("cuda:0")
    env = make_single_env(suite, task, seed=seed, sticky=sticky)
    cfg = load_r2d_config(env_yaml, model_yaml, f"{suite}_{task}")
    if faster_critic_ema:
        cfg.model.slow_target_fraction = 0.10
    agent = dreamer_mod.Dreamer(cfg.model, env.observation_space, env.action_space).to(device)
    if faster_critic_ema:
        # P1-5: True independent LaProp param_group with 2x LR for self.value (NOT loss_scale which LaProp RMS cancels!)
        val_params = [p for n, p in agent._named_params.items() if n.startswith("value.")]
        other_params = [p for n, p in agent._named_params.items() if not n.startswith("value.")]
        from optim import LaProp
        from torch.optim.lr_scheduler import LambdaLR
        agent._optimizer = LaProp(
            [
                {"params": other_params, "lr": float(cfg.model.lr)},
                {"params": val_params, "lr": float(cfg.model.lr) * 2.0},
            ],
            lr=float(cfg.model.lr),
            betas=(float(cfg.model.beta1), float(cfg.model.beta2)),
            eps=float(cfg.model.eps),
        )
        agent._scheduler = LambdaLR(
            agent._optimizer,
            lambda step: min(1.0, (step + 1) / float(cfg.model.warmup)) if cfg.model.warmup else 1.0,
        )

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
    act = agent_state["prev_action"].clone()
    ep_id = 0
    ep_returns = []
    cur_ret = 0.0
    updates_done = 0
    # Warmup steps before updates so buffer has enough sequences (>= 128 steps)
    warmup_steps = max(256, min(512, n_env_steps // 4))
    update_interval = max(1, (n_env_steps - warmup_steps) // max(1, n_updates))
    updates_per_trigger = max(1, round(n_updates / max(1, (n_env_steps - warmup_steps) / update_interval)))

    def _obs_to_td(o, rew):
        d = {}
        for k, v in o.items():
            t = torch.as_tensor(v)
            if k == "image":
                t = t.to(torch.uint8)
            elif k in ("is_first", "is_last", "is_terminal"):
                t = t.to(torch.bool)
            else:
                t = t.to(torch.float32)
            t = t.unsqueeze(0)  # (1, ...)
            if t.ndim == 1:
                t = t.unsqueeze(-1)  # lift_dim -> (1, 1)
            d[k] = t
        d["reward"] = torch.tensor([[float(rew)]], dtype=torch.float32)
        return TensorDict(d, batch_size=[1], device=device)

    # First step matching trainer.py protocol (act -> add_transition with action/stoch/deter/episode)
    trans = _obs_to_td(obs, 0.0)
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

        trans = _obs_to_td(next_obs, rew)
        with torch.no_grad():
            act, agent_state = agent.act(trans.clone(), agent_state, eval=False)
        done_t = torch.tensor([bool(done)], dtype=torch.bool, device=device)
        trans["action"] = act * ~done_t.unsqueeze(-1)
        trans["stoch"] = agent_state["stoch"]
        trans["deter"] = agent_state["deter"]
        trans["episode"] = torch.tensor([ep_id], dtype=torch.int32, device=device)
        buf.add_transition(trans.detach())

        if done:
            # Keep episode_id constant just like trainer.py:L116 so short episodes (< 65 steps) remain sampable;
            # RSSM resets cleanly via is_first=True!
            next_obs = env.reset()
            trans = _obs_to_td(next_obs, 0.0)
            with torch.no_grad():
                act, agent_state = agent.act(trans.clone(), agent_state, eval=False)
            trans["action"] = act
            trans["stoch"] = agent_state["stoch"]
            trans["deter"] = agent_state["deter"]
            trans["episode"] = torch.tensor([ep_id], dtype=torch.int32, device=device)
            buf.add_transition(trans.detach())

        if step_i >= warmup_steps and updates_done < n_updates and ((step_i - warmup_steps) % update_interval == 0):
            for _ in range(updates_per_trigger):
                if updates_done >= n_updates:
                    break
                agent.update(buf)
                if faster_critic_ema:
                    batch, _, init_st = buf.sample(prefer_online=False)
                    _extra_critic_step(agent, batch, init_st)
                updates_done += 1

    while updates_done < n_updates:
        agent.update(buf)
        if faster_critic_ema:
            batch, _, init_st = buf.sample(prefer_online=False)
            _extra_critic_step(agent, batch, init_st)
        updates_done += 1

    env.close()
    train_s = time.perf_counter() - t0
    info = {
        "n_env_steps": n_env_steps,
        "n_updates": updates_done,
        "buffer_count": int(buf.count()),
        "episodes_finished": len(ep_returns),
        "mean_ep_return": round(float(np.mean(ep_returns)), 3) if ep_returns else None,
        "train_wall_s": round(train_s, 2),
        "faster_critic_ema": faster_critic_ema,
        "stoch_x_discrete": f"{agent.rssm._stoch}x{agent.rssm._discrete}",
    }
    return agent, buf, info


def _extra_critic_step(agent: dreamer_mod.Dreamer, batch: TensorDict, initial) -> None:
    """Extra critic-only step on imagined rollouts to emulate 2x critic updates + faster EMA."""
    data = agent.preprocess(batch.clone())
    with torch.no_grad():
        embed = agent._frozen_encoder(data)
        post_stoch, post_deter, _ = agent._frozen_rssm.observe(
            embed, data["action"], initial, data["is_first"]
        )
        start = (post_stoch.reshape(-1, *post_stoch.shape[2:]), post_deter.reshape(-1, *post_deter.shape[2:]))
        imag_feat, _ = agent._imagine(start, agent.imag_horizon + 1)
        imag_reward = agent._frozen_reward(imag_feat).mode()
        imag_cont = agent._frozen_cont(imag_feat).mean
        imag_value = agent._frozen_value(imag_feat).mode()
        imag_slow_value = agent._frozen_slow_value(imag_feat).mode()
        disc = 1.0 - 1.0 / agent.horizon
        weight = torch.cumprod(imag_cont * disc, dim=1)
        ret = agent._lambda_return(torch.zeros_like(imag_cont), 1.0 - imag_cont, imag_reward, imag_value, imag_value, disc, agent.lamb)
        tar_padded = torch.cat([ret, 0.0 * ret[:, -1:]], dim=1)

    agent._optimizer.zero_grad(set_to_none=True)
    v_dist = agent.value(imag_feat)
    v_loss = torch.mean(
        weight[:, :-1].detach()
        * (-v_dist.log_prob(tar_padded.detach()) - v_dist.log_prob(imag_slow_value.detach()))[:, :-1].unsqueeze(-1)
    )
    v_loss.backward()
    agent._agc(list(agent.value.parameters()))
    # Only step value parameters via direct manual LaProp-like or optimizer step (zero grad on non-value already)
    agent._optimizer.step()
    agent._update_slow_target()


@torch.no_grad()
def extract_posterior_root_pool(
    agent: dreamer_mod.Dreamer,
    buf: Buffer,
    n_batches: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract a pool of real posterior roots (N_pool, S, K), (N_pool, D) + replay TD-error proxy per root."""
    stochs, deters, td_proxies = [], [], []
    for _ in range(n_batches):
        batch, _, initial = buf.sample(prefer_online=False)
        data = agent.preprocess(batch.clone())
        B, T = data.shape[:2]
        embed = agent._frozen_encoder(data)
        post_stoch, post_deter, _ = agent._frozen_rssm.observe(
            embed, data["action"], initial, data["is_first"]
        )
        # Compute a cheap 1-step replay TD-residual proxy per root for ForkCRN-Select
        feat = agent._frozen_rssm.get_feat(post_stoch, post_deter)
        val = agent._frozen_value(feat).mode().squeeze(-1)  # (B, T)
        disc = 1.0 - 1.0 / agent.horizon
        rew = data["reward"].to(torch.float32).squeeze(-1)
        term = data["is_terminal"].to(torch.float32).squeeze(-1)
        next_val = torch.cat([val[:, 1:], val[:, -1:]], dim=1)
        td_err = (rew + (1.0 - term) * disc * next_val - val).abs()  # (B, T)

        stochs.append(post_stoch.reshape(B * T, *post_stoch.shape[2:]))
        deters.append(post_deter.reshape(B * T, *post_deter.shape[2:]))
        td_proxies.append(td_err.reshape(B * T))

    return torch.cat(stochs, dim=0), torch.cat(deters, dim=0), torch.cat(td_proxies, dim=0)


@torch.no_grad()
def compute_rollout_deltas(
    agent: dreamer_mod.Dreamer,
    feats: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Given feats (M, G, T_imag, F), compute delta=(M,G,H), weight=(M,G,H), ret=(M,G,H), ret_scale."""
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
    )  # (M*G, H, 1)
    delta = (ret - imag_value[:, :-1])[:, :, 0].reshape(M, G, H)
    # Use frozen return_ema scale without mutating EMA state during microscope measurement!
    ema_lo, ema_hi = agent.return_ema.ema_vals[0], agent.return_ema.ema_vals[1]
    ret_scale = float(torch.clamp(ema_hi - ema_lo, min=1.0).item())
    return delta, weight, ret[:, :, 0].reshape(M, G, H), ret_scale


@torch.no_grad()
def run_horizon_microscope(
    agent: dreamer_mod.Dreamer,
    pool_stoch: torch.Tensor,
    pool_deter: torch.Tensor,
    M_roots: int = 1024,
    G: int = 2,
    seed: int = 777,
) -> Dict:
    """Measure full-horizon t=0..14 sibling correlation rho_t (CRN vs IndepRNG),
    stochastic-state match rate, orthogonal t=0 decomposition, and 2-fold hat_beta_t^cf.
    """
    set_all_seeds(seed)
    idx = torch.randperm(pool_stoch.shape[0], device=pool_stoch.device)[:M_roots]
    st0 = pool_stoch[idx]
    dt0 = pool_deter[idx]
    H_plus = agent.imag_horizon + 1
    H = agent.imag_horizon

    # 1. CRN rollout
    f_crn, _, s_crn = imagine_forked(agent, st0, dt0, H_plus, num_branches=G, use_crn=True)
    d_crn, _, _, _ = compute_rollout_deltas(agent, f_crn)  # (M, G, H)
    beta_crn, loo_crn, rho_crn, folds_crn = compute_cross_fitted_beta(d_crn)

    # 2. IndepRNG rollout (same roots!)
    f_ind, _, s_ind = imagine_forked(agent, st0, dt0, H_plus, num_branches=G, use_crn=False)
    d_ind, _, _, _ = compute_rollout_deltas(agent, f_ind)  # (M, G, H)
    beta_ind, loo_ind, rho_ind, folds_ind = compute_cross_fitted_beta(d_ind)

    # Compute exact metrics per t=0..H-1 (including P0-2 mean-centered Pearson delta_rho_cen!)
    def _pearson_per_t(d: torch.Tensor) -> List[float]:
        # Mean-centered Pearson correlation between branch 0 and branch 1 across roots M
        x = d[:, 0, :] - d[:, 0, :].mean(dim=0, keepdim=True)
        y = d[:, 1, :] - d[:, 1, :].mean(dim=0, keepdim=True)
        r = (x * y).mean(dim=0) / (x.std(dim=0) * y.std(dim=0) + 1e-8)
        return [round(float(v), 4) for v in r.cpu().tolist()]

    # Compute state-only analytic score-norm effective weights w_eff(s_t) = weight_t^2 * E[||grad log pi||^2 | s_t]
    def _w_eff_for_feats(feats_mg: torch.Tensor, weight_mg: torch.Tensor) -> torch.Tensor:
        M_, G_, T_im, F_ = feats_mg.shape
        H_ = T_im - 1
        pol = agent._frozen_actor(feats_mg[:, :, :-1, :].reshape(M_ * G_ * H_, F_))
        sn2 = compute_analytic_score_norm_sq(pol).reshape(M_, G_, H_)
        return (weight_mg ** 2) * sn2

    _, w_crn, _, _ = compute_rollout_deltas(agent, f_crn)
    _, w_ind, _, _ = compute_rollout_deltas(agent, f_ind)
    weff_crn = _w_eff_for_feats(f_crn, w_crn)
    weff_ind = _w_eff_for_feats(f_ind, w_ind)
    beta_crn_w, _, rho_crn_w, folds_crn_w = compute_cross_fitted_beta(d_crn, weights=weff_crn)
    beta_ind_w, _, rho_ind_w, folds_ind_w = compute_cross_fitted_beta(d_ind, weights=weff_ind)

    p_crn = _pearson_per_t(d_crn)
    p_ind = _pearson_per_t(d_ind)
    delta_p_cen = [round(p_crn[t] - p_ind[t], 4) for t in range(H)]

    def _stoch_match_per_t(s: torch.Tensor) -> List[float]:
        # Fraction of S categorical slots where branch 0 == branch 1 at step t=0..H-1
        i0 = s[:, 0, :H].argmax(dim=-1)  # (M, H, S)
        i1 = s[:, 1, :H].argmax(dim=-1)
        m = (i0 == i1).to(torch.float32).mean(dim=(0, 2))  # (H,)
        return [round(float(v), 4) for v in m.cpu().tolist()]

    mse_base = (d_crn ** 2).mean(dim=(0, 1)) + 1e-12
    mse_crn_opt = ((d_crn - beta_crn * loo_crn) ** 2).mean(dim=(0, 1))
    mse_crn_b1 = ((d_crn - loo_crn) ** 2).mean(dim=(0, 1))
    mse_ind_base = (d_ind ** 2).mean(dim=(0, 1)) + 1e-12
    mse_ind_opt = ((d_ind - beta_ind * loo_ind) ** 2).mean(dim=(0, 1))
    mse_ind_b1 = ((d_ind - loo_ind) ** 2).mean(dim=(0, 1))

    # Orthogonal decomposition at t=0:
    e_delta2 = float(0.5 * ((d_crn[:, :, 0] ** 2).mean().item() + (d_ind[:, :, 0] ** 2).mean().item()))
    e_shared_indep = float((d_ind[:, :, 0] * loo_ind[:, :, 0]).mean().item())  # pure root critic lag b_psi(s_0)^2
    e_shared_crn = float((d_crn[:, :, 0] * loo_crn[:, :, 0]).mean().item())    # b_psi(s_0)^2 + CRN transition luck E_0
    e_crn_extra = e_shared_crn - e_shared_indep
    e_action_resid = e_delta2 - e_shared_crn

    rho_crn_l = [round(float(v), 4) for v in rho_crn.cpu().tolist()]
    rho_ind_l = [round(float(v), 4) for v in rho_ind.cpu().tolist()]
    delta_rho_l = [round(rho_crn_l[t] - rho_ind_l[t], 4) for t in range(H)]

    return {
        "M_roots": M_roots,
        "G": G,
        "t0_orthogonal_decomposition": {
            "E_delta_sq_t0": round(e_delta2, 6),
            "frac_root_critic_lag_indep": round(e_shared_indep / max(1e-12, e_delta2), 4),
            "frac_crn_transition_luck_extra": round(e_crn_extra / max(1e-12, e_delta2), 4),
            "frac_action_plus_resid": round(e_action_resid / max(1e-12, e_delta2), 4),
            "rho0_crn": rho_crn_l[0],
            "rho0_indep": rho_ind_l[0],
            "delta_rho0_crn_minus_indep": delta_rho_l[0],
        },
        "horizon_t0_to_t14": {
            "rho_crn": rho_crn_l,
            "rho_indep": rho_ind_l,
            "delta_rho_crn_minus_indep": delta_rho_l,
            "pearson_crn": p_crn,
            "pearson_indep": p_ind,
            "delta_rho_cen_crn_minus_indep": delta_p_cen,
            "rho_crn_gradweighted": [round(float(v), 4) for v in rho_crn_w.cpu().tolist()],
            "rho_indep_gradweighted": [round(float(v), 4) for v in rho_ind_w.cpu().tolist()],
            "beta_cf_crn_gradweighted_mean": [round(float(v), 4) for v in folds_crn_w.mean(dim=0).cpu().tolist()],
            "weff_p95_to_p05_ratio_t0": round(float(torch.quantile(weff_crn[:, :, 0].reshape(-1), 0.95) / (torch.quantile(weff_crn[:, :, 0].reshape(-1), 0.05) + 1e-8)), 2),
            "stoch_match_crn": _stoch_match_per_t(s_crn),
            "stoch_match_indep": _stoch_match_per_t(s_ind),
            "beta_cf_crn_mean": [round(float(v), 4) for v in folds_crn.mean(dim=0).cpu().tolist()],
            "beta_cf_crn_fold_abs_diff": [round(float(v), 4) for v in (folds_crn[0] - folds_crn[1]).abs().cpu().tolist()],
            "beta_cf_indep_mean": [round(float(v), 4) for v in folds_ind.mean(dim=0).cpu().tolist()],
            "adv_mse_ratio_crn_opt": [round(float(v), 4) for v in (mse_crn_opt / mse_base).cpu().tolist()],
            "adv_mse_ratio_crn_beta1": [round(float(v), 4) for v in (mse_crn_b1 / mse_base).cpu().tolist()],
            "adv_mse_ratio_indep_opt": [round(float(v), 4) for v in (mse_ind_opt / mse_ind_base).cpu().tolist()],
            "adv_mse_ratio_indep_beta1": [round(float(v), 4) for v in (mse_ind_b1 / mse_ind_base).cpu().tolist()],
        },
        "summary_means": {
            "mean_rho_crn_t1_14": round(float(np.mean(rho_crn_l[1:])), 4),
            "mean_rho_indep_t1_14": round(float(np.mean(rho_ind_l[1:])), 4),
            "mean_delta_rho_t1_14": round(float(np.mean(delta_rho_l[1:])), 4),
            "mean_delta_rho_cen_t1_14": round(float(np.mean(delta_p_cen[1:])), 4),
            "delta_rho_cen_t0": delta_p_cen[0],
            "mean_adv_mse_ratio_crn_opt_all_t": round(float((mse_crn_opt / mse_base).mean().item()), 4),
            "mean_adv_mse_ratio_crn_beta1_all_t": round(float((mse_crn_b1 / mse_base).mean().item()), 4),
            "mean_adv_mse_ratio_indep_beta1_all_t": round(float((mse_ind_b1 / mse_ind_base).mean().item()), 4),
        },
    }


def _actor_reinforce_grad(
    agent: dreamer_mod.Dreamer,
    feats_flat: torch.Tensor,
    actions_flat: torch.Tensor,
    weight_flat: torch.Tensor,
    adv_flat: torch.Tensor,
) -> torch.Tensor:
    """Compute exact flattened actor REINFORCE gradient (pure PG term, no entropy) in strict FP32."""
    agent.actor.zero_grad(set_to_none=True)
    policy = agent.actor(feats_flat)
    logpi = policy.log_prob(actions_flat)[:, :-1]  # (B_total, H)
    loss = torch.mean(weight_flat.detach() * -(logpi * adv_flat.detach()))
    loss.backward()
    grads = [p.grad.detach().reshape(-1) for p in agent.actor.parameters() if p.grad is not None]
    return torch.cat(grads, dim=0).to(torch.float64)


def run_total_variance_tradeoff_microscope(
    agent: dreamer_mod.Dreamer,
    pool_stoch: torch.Tensor,
    pool_deter: torch.Tensor,
    pool_td: torch.Tensor,
    R_outer: int = 20,
    K_inner: int = 4,
    seed: int = 999,
) -> Dict:
    """Measure matched-budget B=1024 real actor-parameter gradient total variance,
    exact ANOVA decomposition (Between-Root vs Within-Root), and gradient unbiasedness.
    """
    set_all_seeds(seed)
    N_pool = pool_stoch.shape[0]
    H_plus = agent.imag_horizon + 1
    H = agent.imag_horizon

    # Pre-sample R_outer independent root index batches WITH REPLACEMENT (length 2048 each)
    # to eliminate any finite-population correction bias when comparing M=2048 vs M=1024 vs M=512 vs M=256.
    outer_perms = [torch.randint(0, N_pool, (2048,), device=pool_stoch.device) for _ in range(R_outer)]

    arms = [
        ("B0_Vanilla_G1_B1024", {"mode": "vanilla", "M": 1024, "G": 1}),
        ("Veto1a_LargeBatch_G1_B2048", {"mode": "vanilla", "M": 2048, "G": 1}),
        ("Veto1b_BatchLOO_G1_B1024", {"mode": "batch_loo", "M": 1024, "G": 1}),
        ("Veto1c_IndepRNG_FixedBeta1_G2_B1024", {"mode": "fork", "M": 512, "G": 2, "crn": False, "beta_mode": "fixed1", "grad_w": False}),
        ("Veto1c_IndepRNG_Unweighted_G2_B1024", {"mode": "fork", "M": 512, "G": 2, "crn": False, "beta_mode": "cf", "grad_w": False}),
        ("Veto1c_IndepRNG_GradWeighted_G2_B1024", {"mode": "fork", "M": 512, "G": 2, "crn": False, "beta_mode": "cf", "grad_w": True}),
        ("ForkCRN_FixedBeta1_G2_B1024", {"mode": "fork", "M": 512, "G": 2, "crn": True, "beta_mode": "fixed1", "grad_w": False}),
        ("ForkCRN_Unweighted_G2_B1024", {"mode": "fork", "M": 512, "G": 2, "crn": True, "beta_mode": "cf", "grad_w": False}),
        ("ForkCRN_GradWeighted_G2_B1024", {"mode": "fork", "M": 512, "G": 2, "crn": True, "beta_mode": "cf", "grad_w": True}),
        ("ForkCRN_GradWeighted_G4_B1024", {"mode": "fork", "M": 256, "G": 4, "crn": True, "beta_mode": "cf", "grad_w": True}),
        ("ForkCRN_CriticDecoupled_M1024_G2_B2048", {"mode": "fork", "M": 1024, "G": 2, "crn": True, "beta_mode": "cf", "grad_w": True}),
        ("ForkCRN_RootOnly_t0_GradW_G2_B1024", {"mode": "fork", "M": 512, "G": 2, "crn": True, "beta_mode": "root_t0", "grad_w": True}),
        ("ForkCRN_Select_Top50TD_GradW_B1024", {"mode": "select", "M_fork": 341, "M_single": 342, "G": 2, "crn": True, "grad_w": True}),
    ]

    arm_grads: Dict[str, torch.Tensor] = {}
    for arm_name, spec in arms:
        set_all_seeds(seed + 17)  # identical RNG start per arm for clean variance comparison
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
                    delta, weight, _, ret_scale = compute_rollout_deltas(agent, f)  # (M, 1, H)
                    if mode == "batch_loo":
                        # 1-line batch-level LOO centering across DIFFERENT roots (G=1)
                        d_m = delta[:, 0, :]  # (M, H)
                        loo_batch = (d_m.sum(dim=0, keepdim=True) - d_m) / float(M - 1)
                        adv = (d_m - loo_batch) / ret_scale
                    else:
                        adv = delta[:, 0, :] / ret_scale
                    g_vec = _actor_reinforce_grad(
                        agent,
                        f.reshape(M, H_plus, -1),
                        a.reshape(M, H_plus, -1),
                        weight.reshape(M, H),
                        adv,
                    )
                elif mode == "fork":
                    M, G = spec["M"], spec["G"]
                    idx = perm[:M]
                    f, a, _ = imagine_forked(agent, pool_stoch[idx], pool_deter[idx], H_plus, num_branches=G, use_crn=spec["crn"])
                    delta, weight, _, ret_scale = compute_rollout_deltas(agent, f)  # (M, G, H)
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
                        agent,
                        f.reshape(M * G, H_plus, -1),
                        a.reshape(M * G, H_plus, -1),
                        weight.reshape(M * G, H),
                        adv.reshape(M * G, H),
                    )
                elif mode == "select":
                    # Take M_total = 683 unique roots; top 341 by TD proxy get G=2 CRN, bottom 342 get G=1 (total B=1024)
                    M_f, M_s = spec["M_fork"], spec["M_single"]
                    idx_all = perm[: (M_f + M_s)]
                    td_sub = pool_td[idx_all]
                    order = torch.argsort(td_sub, descending=True)
                    idx_f = idx_all[order[:M_f]]
                    idx_s = idx_all[order[M_f:]]

                    f_f, a_f, _ = imagine_forked(agent, pool_stoch[idx_f], pool_deter[idx_f], H_plus, num_branches=2, use_crn=True)
                    d_f, w_f, _, ret_scale = compute_rollout_deltas(agent, f_f)
                    w_eff_f = None
                    if spec.get("grad_w", False):
                        with torch.no_grad():
                            pol_f = agent._frozen_actor(f_f[:, :, :-1, :].reshape(M_f * 2 * H, -1))
                            sn2_f = compute_analytic_score_norm_sq(pol_f).reshape(M_f, 2, H)
                            w_eff_f = (w_f ** 2) * sn2_f
                    beta_f, loo_f, _, _ = compute_cross_fitted_beta(d_f, weights=w_eff_f)
                    adv_f = (d_f - beta_f * loo_f) / ret_scale  # (M_f, 2, H)

                    f_s, a_s, _ = imagine_forked(agent, pool_stoch[idx_s], pool_deter[idx_s], H_plus, num_branches=1, use_crn=False)
                    d_s, w_s, _, _ = compute_rollout_deltas(agent, f_s)
                    adv_s = d_s / ret_scale  # (M_s, 1, H)

                    # Importance-unbiased equal-per-unique-root weighting:
                    # each forked branch gets weight 0.5 (so 2 branches sum to 1 root), each single root gets weight 1.0,
                    # normalized by total unique roots (M_f + M_s) -> scale by B_total / (M_f + M_s) so mean() matches unbiased expectation!
                    B_tot = 2 * M_f + M_s
                    scale_f = (0.5 * B_tot) / float(M_f + M_s)
                    scale_s = (1.0 * B_tot) / float(M_f + M_s)

                    feats_cat = torch.cat([f_f.reshape(2 * M_f, H_plus, -1), f_s.reshape(M_s, H_plus, -1)], dim=0)
                    acts_cat = torch.cat([a_f.reshape(2 * M_f, H_plus, -1), a_s.reshape(M_s, H_plus, -1)], dim=0)
                    w_cat = torch.cat([w_f.reshape(2 * M_f, H) * scale_f, w_s.reshape(M_s, H) * scale_s], dim=0)
                    adv_cat = torch.cat([adv_f.reshape(2 * M_f, H), adv_s.reshape(M_s, H)], dim=0)
                    g_vec = _actor_reinforce_grad(agent, feats_cat, acts_cat, w_cat, adv_cat)
                else:
                    raise ValueError(mode)
                inner_list.append(g_vec.cpu())
            grads_rk.append(torch.stack(inner_list, dim=0))  # (K_inner, D)
        arm_grads[arm_name] = torch.stack(grads_rk, dim=0)  # (R_outer, K_inner, D)

    # High-precision reference mean gradient from LargeBatch_G1_B2048 (80 samples x 2048 = 163,840 rollouts)
    g_ref = arm_grads["Veto1a_LargeBatch_G1_B2048"].mean(dim=(0, 1))
    g_ref_norm = float(torch.linalg.norm(g_ref).item())

    # Baseline total variance for relative % reduction
    def _anova_stats(G_rk: torch.Tensor) -> Dict:
        # G_rk: (R, K, D) float64
        R, K, D = G_rk.shape
        g_bar_r = G_rk.mean(dim=1)  # (R, D)
        g_bar = g_bar_r.mean(dim=0)  # (D,)

        # Within-root variance: E_r[ Var_k(g | roots_r) ]
        diff_in = G_rk - g_bar_r.unsqueeze(1)
        v_within = float((diff_in ** 2).sum(dim=2).mean(dim=0).sum().item() * (K / (K - 1)) / K)
        # Wait: exact unbiased sample variance per outer r is sum_k ||g_rk - g_bar_r||^2 / (K - 1)
        v_within = float(((diff_in ** 2).sum(dim=(1, 2)) / float(K - 1)).mean().item())

        # Variance of outer means: Var_r(g_bar_r) = V_between + V_within / K
        diff_out = g_bar_r - g_bar.unsqueeze(0)
        v_outer_means = float(((diff_out ** 2).sum(dim=1)).sum().item() / float(R - 1))
        v_between = max(0.0, v_outer_means - v_within / float(K))
        v_total = v_between + v_within

        cos_ref = float(F.cosine_similarity(g_bar.unsqueeze(0), g_ref.unsqueeze(0)).item()) if g_ref_norm > 1e-12 else 0.0
        rel_bias = float(torch.linalg.norm(g_bar - g_ref).item() / max(1e-12, g_ref_norm))
        snr = float((g_ref_norm ** 2) / max(1e-20, v_total))
        kappa = float(v_between / max(1e-20, v_within))
        return {
            "v_total": v_total,
            "v_between_roots": v_between,
            "v_within_roots": v_within,
            "kappa_between_over_within": round(kappa, 4),
            "between_share_pct": round(100.0 * v_between / max(1e-20, v_total), 2),
            "within_share_pct": round(100.0 * v_within / max(1e-20, v_total), 2),
            "grad_snr": round(snr, 6),
            "cos_vs_ref": round(cos_ref, 5),
            "rel_mean_diff_vs_ref": round(rel_bias, 5),
        }

    raw_stats = {name: _anova_stats(G_rk) for name, G_rk in arm_grads.items()}
    v_b0 = raw_stats["B0_Vanilla_G1_B1024"]["v_total"]
    v_ind_gw = raw_stats["Veto1c_IndepRNG_GradWeighted_G2_B1024"]["v_total"]
    v_ind_fix1 = raw_stats["Veto1c_IndepRNG_FixedBeta1_G2_B1024"]["v_total"]
    v_lb2048 = raw_stats["Veto1a_LargeBatch_G1_B2048"]["v_total"]

    summary = {
        "R_outer": R_outer,
        "K_inner": K_inner,
        "ref_grad_l2_norm": g_ref_norm,
        "B0_kappa_between_over_within": raw_stats["B0_Vanilla_G1_B1024"]["kappa_between_over_within"],
        "arms": {},
    }
    for name, st in raw_stats.items():
        st["var_ratio_vs_B0"] = round(st["v_total"] / max(1e-20, v_b0), 4)
        st["var_ratio_vs_LargeBatch2048"] = round(st["v_total"] / max(1e-20, v_lb2048), 4)
        st["var_reduction_pct_vs_B0"] = round(100.0 * (1.0 - st["v_total"] / max(1e-20, v_b0)), 2)
        st["var_reduction_pct_vs_IndepGradW"] = round(100.0 * (1.0 - st["v_total"] / max(1e-20, v_ind_gw)), 2)
        st["var_reduction_pct_vs_IndepFix1"] = round(100.0 * (1.0 - st["v_total"] / max(1e-20, v_ind_fix1)), 2)
        st["within_var_ratio_vs_B0"] = round(st["v_within_roots"] / max(1e-20, raw_stats["B0_Vanilla_G1_B1024"]["v_within_roots"]), 4)
        summary["arms"][name] = st
    return summary


def main():
    t_start = time.perf_counter()
    patch_r2dreamer_fp32(dreamer_mod)
    device = torch.device("cuda:0")

    report = {
        "meta": {
            "experiment": "AR109-02_Phase0_Mechanism_Microscope",
            "gpu_name": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "compute_dtype": str(dreamer_mod.COMPUTE_DTYPE),
        }
    }

    print("[Phase 0] Running Part (a1): Gumbel-Max unimix=0.01 marginal & ST-Jacobian test...", flush=True)
    report["part_a1_gumbel_marginal"] = run_part_a1_gumbel_marginal_test(device)
    print(f"  Part (a1) all_passed={report['part_a1_gumbel_marginal']['all_passed']}", flush=True)

    print("[Phase 0] Running Part (a2): Theorem 1 finite-sample zero-bias & Prop 3 MSE test...", flush=True)
    report["part_a2_theory_units"] = run_part_a2_theory_unit_tests(device)
    print(f"  Part (a2) all_passed={report['part_a2_theory_units']['all_passed']}", flush=True)

    # Part (b) & (c): Real trained R2-Dreamer checkpoints across 4 tasks + size50M + FasterCritic_EMA
    scenarios = [
        # (key, suite, task, env_yaml, model_yaml, sticky, n_env_steps, n_updates, faster_critic_ema)
        ("atari_breakout_sticky_size12M_upd400", "atari", "breakout", "atari100k.yaml", "size12M.yaml", True, 2500, 400, False),
        ("atari_breakout_sticky_size12M_FasterCriticEMA", "atari", "breakout", "atari100k.yaml", "size12M.yaml", True, 2500, 400, True),
        ("atari_breakout_sticky_size50M_32x32_upd400", "atari", "breakout", "atari100k.yaml", "size50M.yaml", True, 2500, 400, False),
        ("atari_seaquest_sticky_size12M_upd400", "atari", "seaquest", "atari100k.yaml", "size12M.yaml", True, 2500, 400, False),
        ("metaworld_peg_insert_side_v3_size12M_upd400", "metaworld", "peg-insert-side", "metaworld.yaml", "size12M.yaml", False, 2500, 400, False),
        ("dmc_hopper_hop_clean_size12M_upd400", "dmc", "hopper_hop", "dmc_proprio.yaml", "size12M.yaml", False, 2500, 400, False),
    ]

    report["real_rssm_microscope"] = {}
    for key, suite, task, env_yaml, model_yaml, sticky, n_env_steps, n_updates, fast_ema in scenarios:
        print(f"[Phase 0] Scenario {key}: collecting & training real R2-Dreamer...", flush=True)
        agent, buf, tr_info = collect_and_train_real_agent(
            suite, task, env_yaml, model_yaml, sticky, n_env_steps, n_updates, seed=101, faster_critic_ema=fast_ema
        )
        print(f"  Trained in {tr_info['train_wall_s']}s (ep_finished={tr_info['episodes_finished']}, mean_ret={tr_info['mean_ep_return']}). Extracting root pool...", flush=True)
        pool_st, pool_dt, pool_td = extract_posterior_root_pool(agent, buf, n_batches=16)
        hor_g2 = run_horizon_microscope(agent, pool_st, pool_dt, M_roots=1024, G=2, seed=777)
        hor_g4 = run_horizon_microscope(agent, pool_st, pool_dt, M_roots=512, G=4, seed=778)
        grad_var = run_total_variance_tradeoff_microscope(agent, pool_st, pool_dt, pool_td, R_outer=20, K_inner=4, seed=999)

        t0d = hor_g2["t0_orthogonal_decomposition"]
        g_b0 = grad_var["arms"]["B0_Vanilla_G1_B1024"]
        g_crn_unw = grad_var["arms"]["ForkCRN_Unweighted_G2_B1024"]
        g_crn_gw = grad_var["arms"]["ForkCRN_GradWeighted_G2_B1024"]
        g_ind_gw = grad_var["arms"]["Veto1c_IndepRNG_GradWeighted_G2_B1024"]
        g_sel = grad_var["arms"]["ForkCRN_Select_Top50TD_GradW_B1024"]
        g_dec = grad_var["arms"]["ForkCRN_CriticDecoupled_M1024_G2_B2048"]
        print(
            f"  [{key}] d_rho_cen(t1..14)={hor_g2['summary_means']['mean_delta_rho_cen_t1_14']:+.4f} | "
            f"kappa_B0={g_b0['kappa_between_over_within']:.3f} | "
            f"TotalGradVar/B0: Unw_G2={g_crn_unw['var_ratio_vs_B0']:.3f}x, GradW_G2={g_crn_gw['var_ratio_vs_B0']:.3f}x, "
            f"IndepGradW_G2={g_ind_gw['var_ratio_vs_B0']:.3f}x, Select={g_sel['var_ratio_vs_B0']:.3f}x | "
            f"Decoupled_B2048/LB2048={g_dec['var_ratio_vs_LargeBatch2048']:.3f}x",
            flush=True,
        )

        report["real_rssm_microscope"][key] = {
            "train_info": tr_info,
            "horizon_G2": hor_g2,
            "horizon_G4": hor_g4,
            "grad_variance_B1024": grad_var,
        }
        del agent, buf, pool_st, pool_dt, pool_td
        torch.cuda.empty_cache()

    total_s = time.perf_counter() - t_start
    report["meta"]["total_wall_seconds"] = round(total_s, 2)
    report["meta"]["total_gpuh"] = round(total_s / 3600.0, 5)

    out_path = Path("/root/qll/ar-exp/AR109-02/results/phase0_microscope_results.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Phase 0] DONE in {total_s:.1f}s ({total_s/3600.0:.4f} GPUh). Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
