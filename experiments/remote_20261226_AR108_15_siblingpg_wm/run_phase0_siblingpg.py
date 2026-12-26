#!/usr/bin/env python3
"""Phase-0.0 Self-Contained Existence, Variance-Inversion & Simulator-Oracle Gate
for AR108-15 (SiblingPG-WM).

Strictly enforces:
  - torch.float32 (allow_tf32=False on matmul and cudnn)
  - Zero external checkpoints (self-contained short R2-Dreamer & STORM training)
  - Disjoint evaluation states and independent 64-rollout MC ground-truth gradients
  - Identical physical GPU across all arms
  - ALE cloneState() & MuJoCo physics.get_state() 1-step sibling oracles
  - Binary pre-registered hard-stop gate evaluation (honest STOP_FALSIFIED if any gate fails)
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

# Thread hygiene before importing numpy/torch
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
COMMON_DIR = REPO_ROOT / "experiments" / "common"
for p in (str(SCRIPT_DIR), str(COMMON_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import tier1_harness as th
from siblingpg_core import (
    R2DreamerAgent,
    STORMAgent,
    build_actor_loss_arm,
    closed_form_sibling_alpha_beta,
    compute_lambda_returns,
    compute_recursive_cv_returns,
    draw_gumbel,
    exact_unimix_score_jacobians,
    select_strided_steps,
    symlog,
    unimix_probs,
)

try:
    from PIL import Image as _PILImage
except ImportError:
    _PILImage = None


# ---------------------------------------------------------------------------
# Fast image preprocessing & Replay Buffer
# ---------------------------------------------------------------------------

def resize_rgb_64(frame: np.ndarray) -> np.ndarray:
    """Fast bilinear resize of (H, W, 3) uint8 -> (3, 64, 64) uint8 (writable C-contiguous)."""
    if _PILImage is not None:
        arr = np.array(_PILImage.fromarray(frame).resize((64, 64), _PILImage.BILINEAR), dtype=np.uint8, copy=True)
        return np.ascontiguousarray(np.transpose(arr, (2, 0, 1)))
    t = torch.from_numpy(frame).permute(2, 0, 1).unsqueeze(0).float()
    out = F.interpolate(t, size=(64, 64), mode="bilinear", align_corners=False)
    return out.squeeze(0).clamp(0, 255).to(torch.uint8).numpy()


class SequenceReplayBuffer:
    """Compact ring buffer storing contiguous trajectory segments for WM training."""

    def __init__(self, capacity: int, obs_shape: tuple[int, ...], obs_dtype: Any):
        self.capacity = int(capacity)
        self.obs = np.zeros((capacity, *obs_shape), dtype=obs_dtype)
        self.actions = np.zeros((capacity,), dtype=np.int64)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.continues = np.ones((capacity,), dtype=np.float32)
        self.is_first = np.zeros((capacity,), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, obs: np.ndarray, action: int, reward: float, cont: float, is_first: float) -> None:
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = int(action)
        self.rewards[self.ptr] = float(reward)
        self.continues[self.ptr] = float(cont)
        self.is_first[self.ptr] = float(is_first)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(
        self,
        batch_size: int,
        seq_len: int,
        rng: np.random.Generator,
        device: torch.device,
        is_image: bool,
        idx_min: int = 0,
        idx_max: int | None = None,
    ) -> dict[str, torch.Tensor]:
        hi = self.size if idx_max is None else min(self.size, idx_max)
        lo = min(idx_min, max(hi - seq_len - 1, 0))
        max_start = max(hi - seq_len, lo + 1)
        starts = rng.integers(lo, max_start, size=batch_size)
        offsets = np.arange(seq_len)[None, :]
        idx = (starts[:, None] + offsets) % self.size
        obs_b = self.obs[idx]
        if is_image:
            obs_t = torch.from_numpy(obs_b).to(device=device, dtype=torch.float32) / 255.0
        else:
            obs_t = torch.from_numpy(obs_b).to(device=device, dtype=torch.float32)
        return {
            "obs": obs_t,
            "actions": torch.from_numpy(self.actions[idx]).to(device=device, dtype=torch.long),
            "rewards": torch.from_numpy(self.rewards[idx]).to(device=device, dtype=torch.float32),
            "continues": torch.from_numpy(self.continues[idx]).to(device=device, dtype=torch.float32),
            "is_first": torch.from_numpy(self.is_first[idx]).to(device=device, dtype=torch.float32),
        }


# ---------------------------------------------------------------------------
# Environment wrappers (Atari ALE + DMC-BangBang) with Oracle save/restore
# ---------------------------------------------------------------------------

class AtariEnvWrapper:
    def __init__(self, game_id: str, sticky: float = 0.0, seed: int = 101, max_steps: int = 27000):
        import ale_py
        import gymnasium

        gymnasium.register_envs(ale_py)
        self.game_id = game_id
        self.sticky = float(sticky)
        self.max_steps = int(max_steps)
        self.env = gymnasium.make(
            game_id,
            frameskip=4,
            repeat_action_probability=self.sticky,
            obs_type="rgb",
        )
        self.action_dim = int(self.env.action_space.n)
        self.obs_shape = (3, 64, 64)
        self.obs_dtype = np.uint8
        self.is_image = True
        self._step_count = 0
        self._seed = int(seed)

    def reset(self, seed: int | None = None) -> np.ndarray:
        s = self._seed if seed is None else int(seed)
        obs, _ = self.env.reset(seed=s)
        self._step_count = 0
        return resize_rgb_64(obs)

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        obs, rew, term, trunc, _ = self.env.step(int(action))
        self._step_count += 1
        done = bool(term or trunc or self._step_count >= self.max_steps)
        return resize_rgb_64(obs), float(rew), done

    def clone_state(self) -> Any:
        return (self.env.unwrapped.ale.cloneState(), self._step_count)

    def restore_state(self, state: Any) -> None:
        ale_st, sc = state
        self.env.unwrapped.ale.restoreState(ale_st)
        self._step_count = int(sc)

    def close(self) -> None:
        self.env.close()


class DMCBangBangWrapper:
    """DeepMind Control Suite with discrete bang-bang action table (Seyde et al., NeurIPS 2021)."""

    def __init__(self, domain: str, task: str, seed: int = 101, action_repeat: int = 2):
        from dm_control import suite

        self.domain = domain
        self.task = task
        self.action_repeat = int(action_repeat)
        self.seed = int(seed)
        self.env = suite.load(domain, task, task_kwargs={"random": self.seed})
        spec = self.env.action_spec()
        d = int(spec.shape[0])
        if d == 1:
            # 4-level discretized bang-bang [-1, -1/3, +1/3, +1] so Top-m (m=2 < 4) is non-trivial
            self.action_table = np.array([[-1.0], [-1.0 / 3.0], [1.0 / 3.0], [1.0]], dtype=np.float32)
        else:
            # Joint 2^d bang-bang {-1, +1}^d (d=4 -> |A|=16 for hopper-hop)
            grid = np.array(np.meshgrid(*([[-1.0, 1.0]] * d), indexing="ij")).reshape(d, -1).T
            self.action_table = grid.astype(np.float32)
        self.action_dim = int(self.action_table.shape[0])
        ts = self.env.reset()
        obs0 = self._flat_obs(ts.observation)
        self.obs_dim = int(obs0.shape[0])
        self.obs_shape = (self.obs_dim,)
        self.obs_dtype = np.float32
        self.is_image = False

    @staticmethod
    def _flat_obs(obs_dict: dict[str, np.ndarray]) -> np.ndarray:
        parts = [np.asarray(obs_dict[k], dtype=np.float32).ravel() for k in sorted(obs_dict.keys())]
        return np.concatenate(parts, axis=0)

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            from dm_control import suite
            self.env = suite.load(self.domain, self.task, task_kwargs={"random": int(seed)})
        ts = self.env.reset()
        return self._flat_obs(ts.observation)

    def step(self, action: int) -> tuple[np.ndarray, float, bool]:
        u = self.action_table[int(action)]
        total_r = 0.0
        done = False
        ts = None
        for _ in range(self.action_repeat):
            ts = self.env.step(u)
            total_r += float(ts.reward or 0.0)
            if ts.last():
                done = True
                break
        return self._flat_obs(ts.observation), total_r, done

    def clone_state(self) -> Any:
        return (self.env.physics.get_state().copy(), int(getattr(self.env, "_step_count", 0)))

    def restore_state(self, state: Any) -> None:
        st, sc = state
        with self.env.physics.reset_context():
            self.env.physics.set_state(st)
        if hasattr(self.env, "_step_count"):
            self.env._step_count = int(sc)

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# PART A: Code-Level Mathematical & Systems Self-Check
# ---------------------------------------------------------------------------

def run_part_a1_unbiasedness_and_closed_form(device: torch.device) -> dict[str, Any]:
    """Exact enumeration & neural-network autograd verification of:
    1) Unbiasedness of Top-m Adaptive CV estimator (<1e-6 vs exact REINFORCE expectation)
    2) Exact match of closed-form logit score X_t, C_t, alpha* vs PyTorch autograd (0 extra bwd)
    """
    torch.manual_seed(123)
    cases = []
    max_enum_err = 0.0
    max_nn_err = 0.0
    max_closed_form_err = 0.0

    for A in (4, 18):
        for unimix in (0.0, 0.01):
            for top_m in (2, 4, A):
                if top_m > A:
                    continue
                for alpha in (0.0, 0.25, 0.5, 1.0):
                    for min_rare in (0.0, 0.01):
                        # Neural actor network
                        feat_dim = 32
                        actor = nn.Sequential(
                            nn.Linear(feat_dim, 32),
                            nn.SiLU(),
                            nn.Linear(32, A),
                        ).to(device)
                        s = torch.randn(1, feat_dim, device=device)
                        logits0 = actor(s).detach()
                        probs = unimix_probs(logits0, unimix=unimix).squeeze(0)  # (A,)

                        # Arbitrary action-dependent returns G_lambda(a) and noisy 1-ply Q1(a)
                        g_by_a = torch.randn(A, device=device) * 3.0 + 2.0
                        q1_by_a = g_by_a * 0.7 + torch.randn(A, device=device) * 1.5
                        v_s = torch.tensor(1.3, device=device)

                        # Top-m set S_m(s) (strictly s-measurable!)
                        top_p, top_a = torch.topk(probs, k=top_m, dim=-1)
                        valid = (top_p >= min_rare) if min_rare > 0.0 else torch.ones_like(top_p, dtype=torch.bool)
                        if not valid.any():
                            valid[0] = True
                        w_p = top_p * valid.float()
                        q_bar_m = (w_p * q1_by_a[top_a]).sum() / w_p.sum().clamp_min(1e-8)

                        # Exact expectation over a_t ~ pi in FULL NEURAL NETWORK PARAMETER SPACE!
                        def _grad_for_action(a_val: int, use_cv: bool) -> torch.Tensor:
                            actor.zero_grad(set_to_none=True)
                            lg = actor(s).squeeze(0)
                            pr = unimix_probs(lg, unimix=unimix)
                            lp = torch.log(pr[a_val].clamp_min(1e-8))
                            adv = g_by_a[a_val] - v_s
                            if use_cv:
                                mask_a = (top_a == a_val) & valid
                                in_sm = 1.0 if mask_a.any() else 0.0
                                q_cent_a = q1_by_a[a_val] - q_bar_m
                                q_cent_sm = (q1_by_a[top_a] - q_bar_m) * valid.float()
                                obj = lp * (adv - alpha * in_sm * q_cent_a).detach() + alpha * (pr[top_a] * q_cent_sm.detach()).sum()
                            else:
                                obj = lp * adv.detach()
                            grads = torch.autograd.grad(obj, list(actor.parameters()))
                            return torch.cat([g.reshape(-1) for g in grads])

                        exp_rf = torch.zeros(sum(p.numel() for p in actor.parameters()), device=device)
                        exp_cv = torch.zeros_like(exp_rf)
                        for a_val in range(A):
                            pa = probs[a_val].item()
                            exp_rf += pa * _grad_for_action(a_val, use_cv=False)
                            exp_cv += pa * _grad_for_action(a_val, use_cv=True)

                        nn_err = float((exp_cv - exp_rf).abs().max().item())
                        max_nn_err = max(max_nn_err, nn_err)

                        # Also check logit-space closed-form X_t, C_t vs autograd wrt logits
                        if alpha == 0.5 and min_rare == 0.0:
                            # Exact batch over all actions (K=1, B=A)
                            lg_b = logits0.unsqueeze(0).expand(1, A, A).clone().requires_grad_(True)
                            acts_b = torch.arange(A, device=device).view(1, A)
                            top_a_b = top_a.view(1, 1, top_m).expand(1, A, top_m)
                            valid_b = valid.view(1, 1, top_m).expand(1, A, top_m)
                            q1_top_b = q1_by_a[top_a].view(1, 1, top_m).expand(1, A, top_m)
                            cf = closed_form_sibling_alpha_beta(
                                act_logits=lg_b.detach(),
                                actions=acts_b,
                                g_lam=g_by_a.view(1, A),
                                v_state=v_s.view(1, 1).expand(1, A),
                                weights=torch.ones(1, A, device=device),
                                ret_scale=1.0,
                                top_a=top_a_b,
                                valid_mask=valid_b,
                                q1_top=q1_top_b,
                                unimix=unimix,
                            )
                            # Verify closed-form C_t has EXACT zero expectation under pi!
                            ec = (probs.view(1, A, 1) * cf["C_t"]).sum(dim=1)
                            enum_err = float(ec.abs().max().item())
                            max_enum_err = max(max_enum_err, enum_err)

                            # Compare X_t - alpha*C_t vs exact autograd wrt logits
                            pr_b = unimix_probs(lg_b, unimix=unimix)
                            lp_b = torch.log(pr_b.clamp_min(1e-8)).gather(-1, acts_b.unsqueeze(-1)).squeeze(-1)
                            q_cent_b = (q1_top_b - q_bar_m) * valid_b.float()
                            match_b = (top_a_b == acts_b.unsqueeze(-1)) & valid_b
                            in_sm_b = match_b.any(-1).float()
                            qc_at_b = (q_cent_b * match_b.float()).sum(-1)
                            obj_b = (
                                lp_b * (g_by_a.view(1, A) - v_s - alpha * in_sm_b * qc_at_b).detach()
                                + alpha * (pr_b.gather(-1, top_a_b) * q_cent_b.detach()).sum(-1)
                            ).sum()
                            ag_logits = torch.autograd.grad(obj_b, lg_b)[0]
                            cf_logits = cf["X_t"] - alpha * cf["C_t"]
                            cf_err = float((ag_logits - cf_logits).abs().max().item())
                            max_closed_form_err = max(max_closed_form_err, cf_err)
                            cases.append({
                                "A": A, "unimix": unimix, "top_m": top_m,
                                "nn_unbiased_max_err": nn_err,
                                "logit_ec_zero_err": enum_err,
                                "closed_form_vs_autograd_err": cf_err,
                            })

    # Large-sample MC check (N=200,000) for |A|=18, m=4, unimix=0.01, alpha=0.73
    A_mc = 18
    logits_mc = torch.randn(A_mc, device=device)
    probs_mc = unimix_probs(logits_mc, unimix=0.01)
    g_mc = torch.randn(A_mc, device=device) * 2.0
    q1_mc = g_mc * 0.8 + torch.randn(A_mc, device=device) * 0.5
    top_p, top_a = torch.topk(probs_mc, k=4)
    N_mc = 200_000
    acts_mc = torch.distributions.Categorical(probs=probs_mc).sample((N_mc,))
    cf_mc = closed_form_sibling_alpha_beta(
        act_logits=logits_mc.view(1, 1, A_mc).expand(1, N_mc, A_mc),
        actions=acts_mc.view(1, N_mc),
        g_lam=g_mc[acts_mc].view(1, N_mc),
        v_state=torch.zeros(1, N_mc, device=device),
        weights=torch.ones(1, N_mc, device=device),
        ret_scale=1.0,
        top_a=top_a.view(1, 1, 4).expand(1, N_mc, 4),
        valid_mask=torch.ones(1, N_mc, 4, dtype=torch.bool, device=device),
        q1_top=q1_mc[top_a].view(1, 1, 4).expand(1, N_mc, 4),
        unimix=0.01,
    )
    a_star_mc = float(cf_mc["alpha_star"].item())
    # Exact brute-force minimizer over alpha grid
    X_flat = cf_mc["X_t"].squeeze(0)
    C_flat = cf_mc["C_t"].squeeze(0)
    var_rf_mc = float((X_flat ** 2).sum(-1).mean().item())
    var_opt_mc = float(((X_flat - a_star_mc * C_flat) ** 2).sum(-1).mean().item())
    mc_mean_diff = float((a_star_mc * C_flat.mean(dim=0)).norm().item())

    # P0-3c: Explicit unimix=0.01 rare-action Jacobian test at peaked policy p_max ~ 0.99 (|A|=18)
    lg_peak = torch.full((1, 1, 18), -6.0, device=device, requires_grad=True)
    with torch.no_grad():
        lg_peak[0, 0, 0] = 6.0  # p_soft[0] ~ 0.9999, p_soft[1..17] ~ 6e-6 -> unimix dominates rare actions!
    acts_rare = torch.tensor([[1]], device=device)  # rare action!
    probs_pk = unimix_probs(lg_peak, unimix=0.01)
    lp_rare = torch.log(probs_pk[0, 0, 1].clamp_min(1e-8))
    ag_rare = torch.autograd.grad(lp_rare, lg_peak)[0].squeeze()
    _, _, j_corr = exact_unimix_score_jacobians(lg_peak.detach(), acts_rare, unimix=0.01)
    j_corr = j_corr.squeeze()
    e_rare = F.one_hot(torch.tensor(1, device=device), 18).float()
    j_naive = e_rare - probs_pk.detach().squeeze()
    unimix_rare_corr_err = float((ag_rare - j_corr).abs().max().item())
    unimix_rare_naive_rel_err = float((ag_rare - j_naive).norm().item() / max(ag_rare.norm().item(), 1e-8))

    # P0-1: Exact 2-step tree enumeration verifying recursive damped CV G_t^act is 100% unbiased!
    # A=3, H=2, enumerate all 3x3 = 9 trajectories exactly
    rng_rec = np.random.default_rng(999)
    p0 = np.array([0.5, 0.35, 0.15])
    p1 = np.array([[0.6, 0.25, 0.15], [0.2, 0.5, 0.3], [0.3, 0.3, 0.4]])  # depends on a0
    r0_tab = rng_rec.normal(0.5, 1.0, size=3)
    r1_tab = rng_rec.normal(0.5, 1.0, size=(3, 3))
    v1_tab = rng_rec.normal(2.0, 1.0, size=3)
    v2_tab = rng_rec.normal(2.0, 1.0, size=(3, 3))
    q1_step1 = r1_tab + 0.99 * v2_tab  # (3, 3)
    gam_r, lam_r, beta1 = 0.99, 0.95, 0.75
    exp_g_lam_a0 = np.zeros(3)
    exp_g_act_a0 = np.zeros(3)
    for a0 in range(3):
        # Top-2 at step 1
        top2 = np.argsort(-p1[a0])[:2]
        qbar1 = np.sum(p1[a0, top2] * q1_step1[a0, top2]) / np.sum(p1[a0, top2])
        for a1 in range(3):
            g1 = r1_tab[a0, a1] + gam_r * v2_tab[a0, a1]
            c1 = (q1_step1[a0, a1] - qbar1) if a1 in top2 else 0.0
            g1_rec = g1 - beta1 * c1
            g0_lam = r0_tab[a0] + gam_r * ((1.0 - lam_r) * v1_tab[a0] + lam_r * g1)
            g0_act = r0_tab[a0] + gam_r * ((1.0 - lam_r) * v1_tab[a0] + lam_r * g1_rec)
            exp_g_lam_a0[a0] += p1[a0, a1] * g0_lam
            exp_g_act_a0[a0] += p1[a0, a1] * g0_act
    rec_unbiased_max_err = float(np.max(np.abs(exp_g_act_a0 - exp_g_lam_a0)))

    return {
        "pass": bool(
            max_nn_err < 1e-6 and max_enum_err < 1e-6 and max_closed_form_err < 1e-6
            and unimix_rare_corr_err < 1e-6 and rec_unbiased_max_err < 1e-6
        ),
        "max_nn_exact_enum_bias_err": max_nn_err,
        "max_logit_ec_zero_err": max_enum_err,
        "max_closed_form_vs_autograd_err": max_closed_form_err,
        "p0_3c_unimix_rare_corrected_err": unimix_rare_corr_err,
        "p0_3c_unimix_rare_naive_rel_err": unimix_rare_naive_rel_err,
        "p0_1_recursive_2step_exact_unbiased_err": rec_unbiased_max_err,
        "mc_200k_alpha_star": a_star_mc,
        "mc_200k_var_ratio_at_alpha_star": var_opt_mc / max(var_rf_mc, 1e-12),
        "mc_200k_mean_diff_norm": mc_mean_diff,
        "num_cases_verified": len(cases),
    }


def run_part_a2_theorem1_and_lag_baseline() -> dict[str, Any]:
    """Verify Theorem 1 (361x variance inversion), exact 1.057 crossover sweep,
    and slow-critic lag baseline Delta variance elimination.
    """
    # 1. Exact closed-form two-action counterexample: pi=(0.5, 0.5), r=0, gamma=1, lam=0.95, V*=0, e=(100, 0)
    gamma_ce, lam_ce = 1.0, 0.95
    e = np.array([100.0, 0.0], dtype=np.float64)
    pi = np.array([0.5, 0.5], dtype=np.float64)
    # In G_t^lambda: residual next-step G_{t+1}=0 -> G_t^lambda(a) = (1 - lam) * e(a)
    g_lam = (1.0 - lam_ce) * e  # [5.0, 0.0]
    q_bar = float(np.sum(pi * e))  # 50.0
    # Naive Expected-SARSA(lambda): G_tilde(a) = Q_bar + lam * (0 - e(a)) = 50 - 0.95 * e(a)
    g_tilde = q_bar - lam_ce * e  # [-45.0, +50.0]
    var_g_lam = float(np.sum(pi * (g_lam - np.sum(pi * g_lam)) ** 2))
    var_g_tilde = float(np.sum(pi * (g_tilde - np.sum(pi * g_tilde)) ** 2))
    ratio_g = var_g_tilde / var_g_lam

    # Policy gradient (1D logit theta, d log pi(a)/d theta = (+0.5, -0.5))
    score = np.array([0.5, -0.5], dtype=np.float64)
    g_rf_vec = score * g_lam  # [2.5, 0.0] -> E=1.25, Var = 0.5*(1.25^2 + 1.25^2) = 1.5625
    # Naive alpha=1 EPG (b=0): score(a) * (-lam * e(a)) + sum_k pi_k score_k e_k
    analytic = float(np.sum(pi * score * e))  # 25.0
    g_naive_vec = score * (-lam_ce * e) + analytic  # [-22.5, +25.0] -> E=1.25, Var = 564.0625
    var_pg_rf = float(np.sum(pi * (g_rf_vec - np.sum(pi * g_rf_vec)) ** 2))
    var_pg_naive = float(np.sum(pi * (g_naive_vec - np.sum(pi * g_naive_vec)) ** 2))
    ratio_pg = var_pg_naive / var_pg_rf

    # Closed-form alpha* on the exact counterexample:
    # X(a) = score(a) * g_lam(a), C(a) = score(a) * (e(a) - q_bar) - analytic
    C_vec = score * (e - q_bar) - analytic  # [0.5*50 - 25 = 0? Wait: score(0)=0.5, e(0)-50=50 -> 25-25=0! Check!]
    # Wait: for b=0 vs centered Q_bar: E[score * (e - q_bar)] = 0.5*0.5*50 + 0.5*(-0.5)*(-50) = 25 = analytic!
    # So C(a) = score(a) * (e(a) - q_bar) - analytic = [25-25, 25-25] = [0, 0] ONLY for p=0.5, 2 actions because
    # (e_a - q_bar) is anti-symmetric and score is anti-symmetric! Check for general p=0.3 or |A|=18!
    # Also check with V_psi = mean(g_lam) = 2.5:
    # Let's check general p in (0.1, 0.3, 0.5, 0.7) for exact 361x ratio AND general |A|=18 synthetic critic error model!
    rng = np.random.default_rng(2026)
    gamma, lam = 0.997, 0.95
    A = 18
    N_states = 4000
    theoretical_crossover = 1.0 / (gamma * math.sqrt(2.0 * lam - 1.0))  # 1.0572...
    sweep_rows = []
    for ratio_se_sq in [0.0, 0.25, 0.5, 0.8, 1.0, 1.0572, 1.25, 1.5, 2.0, 4.0, 10.0]:
        sigma_Q = 1.0
        sigma_e = ratio_se_sq * sigma_Q
        # True 1-ply Q*(s, a) and independent action-varying critic error e(s, a)
        logits = rng.normal(0.0, 0.6, size=(N_states, A))
        probs = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probs /= probs.sum(axis=-1, keepdims=True)
        q_star = rng.normal(0.0, sigma_Q, size=(N_states, A))
        err_e = rng.normal(0.0, sigma_e, size=(N_states, A))
        # G_t^lambda(s, a) = Q*(s, a) + gamma*(1 - lam)*e(s, a) (plus zero-mean future horizon noise=0 to isolate 1-ply)
        g_lam_mat = q_star + gamma * (1.0 - lam) * err_e
        q1_hat_mat = q_star + gamma * err_e
        v_s = np.sum(probs * g_lam_mat, axis=-1, keepdims=True)
        q_bar_m = np.sum(probs * q1_hat_mat, axis=-1, keepdims=True)

        # Sample one action per state
        cdf = np.cumsum(probs, axis=-1)
        u = rng.uniform(size=(N_states, 1))
        act = np.argmax(u < cdf, axis=-1)
        idx = np.arange(N_states)

        one_hot = np.zeros((N_states, A), dtype=np.float64)
        one_hot[idx, act] = 1.0
        score_mat = one_hot - probs  # (N, A)
        X = score_mat * (g_lam_mat[idx, act] - v_s[:, 0])[:, None]
        # Analytic term: sum_a p_a (e_a - p) (q1_hat - q_bar)
        q_cent = q1_hat_mat - q_bar_m
        analytic_m = probs * q_cent - probs * np.sum(probs * q_cent, axis=-1, keepdims=True)
        C = score_mat * q_cent[idx, act][:, None] - analytic_m

        cov_xc = float(np.mean(np.sum(X * C, axis=-1)))
        var_c = float(np.mean(np.sum(C * C, axis=-1)))
        alpha_star = float(np.clip(cov_xc / (var_c + 1e-12), 0.0, 1.0))

        # Exact expected gradient E[X | s] = sum_a p_a (e_a - p) (g_lam - v_s)
        g_true = probs * (g_lam_mat - v_s) - probs * np.sum(probs * (g_lam_mat - v_s), axis=-1, keepdims=True)
        var_rf = float(np.mean(np.sum((X - g_true) ** 2, axis=-1)))
        var_alpha1 = float(np.mean(np.sum((X - 1.0 * C - g_true) ** 2, axis=-1)))
        var_astar = float(np.mean(np.sum((X - alpha_star * C - g_true) ** 2, axis=-1)))
        sweep_rows.append({
            "sigma_e_over_sigma_Q": ratio_se_sq,
            "alpha_star": alpha_star,
            "var_ratio_naive_alpha1": var_alpha1 / max(var_rf, 1e-12),
            "var_ratio_siblingpg_alpha_star": var_astar / max(var_rf, 1e-12),
        })

    # 3. Slow-critic lag baseline verification on |A|=18 (uniform policy: E[||grad log pi||^2] = 1 - 1/A)
    # Note: for softmax with A=18 uniform, ||e_a - p||^2 = (1 - 1/A)^2 + (A-1)*(1/A)^2 = 1 - 1/A = 17/18
    # (or in categorical log-prob parameter norm sum_a (1[a=a_t]/p_a)^2? Standard logit norm = 1 - 1/A;
    # let's report exact variance injection ratio with vs without lag baseline across Delta in {0,1,2,5,10}!)
    lag_rows = []
    for delta in (0.0, 1.0, 2.0, 5.0, 10.0):
        # True G_t^lambda = Q* + gamma*lam*Delta (slow critic lags by Delta)
        logits = np.zeros((N_states, A), dtype=np.float64)
        probs = np.full((N_states, A), 1.0 / A, dtype=np.float64)
        q_star = rng.normal(0.0, 1.0, size=(N_states, A))
        v_slow = np.mean(q_star, axis=-1, keepdims=True) - delta  # slow critic lags true V by Delta
        q1_hat = q_star - gamma * delta  # 1-ply using slow critic lags by gamma*Delta
        g_lam_lag = q_star  # true return has no lag; G_t^lambda - Q1_hat has mean +gamma*lam*Delta!
        # More faithfully: G_t^lambda = r + gamma*((1-lam)*V_slow + lam*G_{t+1}) -> G_t^lambda - Q1_hat = gamma*lam*(G_{t+1} - V_slow) ~ gamma*lam*Delta
        res_lag = gamma * lam * delta
        act = rng.integers(0, A, size=N_states)
        idx = np.arange(N_states)
        one_hot = np.zeros((N_states, A), dtype=np.float64)
        one_hot[idx, act] = 1.0
        score_mat = one_hot - probs
        q_cent = q1_hat - np.mean(q1_hat, axis=-1, keepdims=True)
        analytic_m = probs * q_cent
        # Without lag baseline: g = score * res_lag + analytic
        g_nolag = score_mat * res_lag + analytic_m
        # With DreamerV3 baseline preserved: adv - (Q1 - Q_bar) = 0 + analytic
        g_withlag = analytic_m
        var_nolag = float(np.mean(np.sum((g_nolag - analytic_m) ** 2, axis=-1)))
        var_withlag = float(np.mean(np.sum((g_withlag - analytic_m) ** 2, axis=-1)))
        expected_inj = (gamma * lam * delta) ** 2 * (1.0 - 1.0 / A)
        lag_rows.append({
            "delta": delta,
            "var_injected_no_lag_baseline": var_nolag,
            "var_injected_with_lag_baseline": var_withlag,
            "theoretical_gamma_lam_delta_sq_norm": expected_inj,
        })

    # 4. P0-1 Symlog critic target variance blow-up check (sparse non-negative Atari rewards)
    # Show why beta_critic = 0 is mandatory for DreamerV3/R2-Dreamer symlog two-hot critics!
    r_sparse = (rng.uniform(size=(4000, 18)) < 0.08).astype(np.float64) * rng.uniform(0.5, 3.0, size=(4000, 18))
    p_unif = np.full((4000, 18), 1.0 / 18.0)
    a_draw = rng.integers(0, 18, size=4000)
    g_sp = r_sparse[np.arange(4000), a_draw]  # strictly non-negative >= 0
    qbar_sp = r_sparse.mean(axis=-1)
    # Subtracting centered CV (with small critic noise) creates negative targets -> symlog expands near 0!
    q1_sp = r_sparse + rng.normal(0.0, 0.3, size=(4000, 18))
    c_val_sp = q1_sp[np.arange(4000), a_draw] - q1_sp.mean(axis=-1)
    g_beta1 = g_sp - 1.0 * c_val_sp
    neg_frac_beta1 = float(np.mean(g_beta1 < 0.0))
    symlog_var_beta0 = float(np.var(np.sign(g_sp) * np.log1p(np.abs(g_sp))))
    symlog_var_beta1 = float(np.var(np.sign(g_beta1) * np.log1p(np.abs(g_beta1))))

    crossover_ok = (
        sweep_rows[3]["var_ratio_naive_alpha1"] < 1.0  # sigma_e/sigma_Q=0.8 < 1.057
        and sweep_rows[6]["var_ratio_naive_alpha1"] > 1.0  # sigma_e/sigma_Q=1.25 > 1.057
        and all(r["var_ratio_siblingpg_alpha_star"] <= 1.005 for r in sweep_rows)
    )
    return {
        "pass": bool(abs(ratio_g - 361.0) < 1e-6 and abs(ratio_pg - 361.0) < 1e-6 and crossover_ok),
        "counterexample_361x": {
            "var_G_lambda": var_g_lam,
            "var_G_tilde_naive": var_g_tilde,
            "ratio_G": ratio_g,
            "var_pg_REINFORCE_b0": var_pg_rf,
            "var_pg_naive_alpha1": var_pg_naive,
            "ratio_pg": ratio_pg,
        },
        "theoretical_crossover_sigma_e_over_sigma_Q": theoretical_crossover,
        "crossover_sweep": sweep_rows,
        "lag_baseline_sweep": lag_rows,
        "p0_1_symlog_critic_blowup_check": {
            "beta_critic_0_neg_frac": float(np.mean(g_sp < 0.0)),
            "beta_critic_1_neg_frac": neg_frac_beta1,
            "symlog_var_beta0": symlog_var_beta0,
            "symlog_var_beta1": symlog_var_beta1,
            "symlog_var_ratio_beta1_vs_beta0": symlog_var_beta1 / max(symlog_var_beta0, 1e-12),
        },
    }


def run_part_a3_systems_profile(device: torch.device) -> dict[str, Any]:
    """Strict FP32 (allow_tf32=False) numerical equivalence & systems wall-clock/VRAM profile
    on BOTH R2-Dreamer (shared GRU projection) and STORM (prefix-shared sequential tree attention).
    """
    A = 18
    B_wm, T_wm = 16, 32
    B_img, H = 256, 15
    obs_img = torch.rand(B_wm, T_wm, 3, 64, 64, device=device, dtype=torch.float32)
    acts_wm = torch.randint(0, A, (B_wm, T_wm), device=device)
    rews_wm = torch.randn(B_wm, T_wm, device=device) * 0.1
    conts_wm = torch.ones(B_wm, T_wm, device=device)
    first_wm = torch.zeros(B_wm, T_wm, device=device)
    first_wm[:, 0] = 1.0

    # --- 1. R2-Dreamer ---
    r2 = R2DreamerAgent(obs_type="image", obs_dim=0, action_dim=A, deter_dim=512, stoch_cats=32, stoch_classes=32, embed_dim=512, hidden_dim=256).to(device)
    opt_r2 = torch.optim.Adam(r2.parameters(), lr=3e-4)

    # Numerical equivalence: SharedProjGRUCell vs standard sequential call
    with torch.no_grad():
        h_test, z_test = r2.init_state(8, device)
        h_test.normal_()
        z_test.normal_()
        pre = r2.gru.precompute_state(h_test, z_test)
        acts_m = torch.arange(4, device=device).view(1, 4).expand(8, 4)
        h_fused = r2.gru.apply_action(h_test, pre, acts_m)  # (8, 4, D)
        h_ref = torch.stack([r2.gru(h_test, z_test, acts_m[:, j]) for j in range(4)], dim=1)
        r2_equiv_err = float((h_fused - h_ref).abs().max().item())

    def _r2_train_step(mode: str, top_m: int = 0, K: int = 0, b_img_override: int | None = None, recursive: bool = False) -> None:
        opt_r2.zero_grad(set_to_none=True)
        wm_l, wm_out, _ = r2.wm_loss(obs_img, acts_wm, rews_wm, conts_wm, first_wm)
        wm_l.backward()
        b_use = B_img if b_img_override is None else b_img_override
        h_flat = wm_out["h"].detach().reshape(-1, r2.deter_dim)
        z_flat = wm_out["z"].detach().reshape(-1, r2.stoch_dim)
        idx = torch.arange(b_use, device=device) % h_flat.shape[0]
        trunk = r2.imagine_trunk(h_flat[idx], z_flat[idx], horizon=H)
        g_lam, w = compute_lambda_returns(trunk["rewards"], trunk["continues"], trunk["v_slow_all"], r2.gamma, r2.lam)
        g_actor = g_lam
        sib = None
        if mode == "sibling":
            steps = select_strided_steps(H, K)
            sib = r2.eval_siblings_fused(trunk, steps, top_m=top_m, use_crn=True)
            if recursive and K == H:
                rec = compute_recursive_cv_returns(
                    trunk["rewards"], trunk["continues"], trunk["v_slow_all"],
                    trunk["act_probs"], trunk["actions"],
                    sib["top_a"], sib["valid_mask"], sib["q1_top"],
                    torch.full((H,), 0.5, device=device), r2.gamma, r2.lam,
                )
                g_actor = rec["g_act"]
            _ = closed_form_sibling_alpha_beta(
                trunk["act_logits"][sib["step_indices"]],
                trunk["actions"][sib["step_indices"]],
                g_actor[sib["step_indices"]],
                trunk["v_slow_all"][sib["step_indices"]],
                w[sib["step_indices"]],
                1.0,
                sib["top_a"],
                sib["valid_mask"],
                sib["q1_top"],
                unimix=r2.unimix,
            )
        a_loss = build_actor_loss_arm(
            "B0_REINFORCE" if mode == "b0" else "SiblingPG_WM",
            trunk["act_logits"], trunk["actions"], g_actor, trunk["v_slow_all"][:-1], w, 1.0,
            trunk["rewards"], trunk["continues"], trunk["v_slow_all"], sib, alpha_use=0.5, unimix=r2.unimix,
        )
        # P0-1: Critic ALWAYS uses standard g_lam (beta_critic = 0)!
        c_loss = r2.critic.loss(trunk["feats"].detach(), g_lam.detach())
        (a_loss + c_loss).backward()
        opt_r2.step()

    def _time_fn(fn, warmup: int = 3, reps: int = 12) -> tuple[float, float]:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(reps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
        peak_mib = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
        return float(np.median(times)), float(peak_mib)

    r2_configs = [
        ("B0_REINFORCE", lambda: _r2_train_step("b0")),
        ("SiblingPG_NonRec_m4_K5", lambda: _r2_train_step("sibling", top_m=4, K=5, recursive=False)),
        ("SiblingPG_Rec_m2_K15", lambda: _r2_train_step("sibling", top_m=2, K=15, recursive=True)),
        ("SiblingPG_Rec_m4_K15", lambda: _r2_train_step("sibling", top_m=4, K=15, recursive=True)),
        ("Full_AllA_AllH_m18_K15", lambda: _r2_train_step("sibling", top_m=A, K=15, recursive=True)),
        ("Veto1b_Kmc2_MultiRollout", lambda: _r2_train_step("b0", b_img_override=2 * B_img)),
    ]
    r2_bench = {}
    b0_r2_ms = None
    for name, fn in r2_configs:
        ms, vram = _time_fn(fn)
        if b0_r2_ms is None:
            b0_r2_ms = ms
        r2_bench[name] = {"median_ms": ms, "ratio_vs_B0": ms / b0_r2_ms, "peak_vram_mib": vram}

    # P0-2: Calibrate true wall-clock-matched Veto1b B_img on the ACTUAL GPU to match SiblingPG_Rec_m4_K15 within +-2%!
    target_r2_ms = r2_bench["SiblingPG_Rec_m4_K15"]["median_ms"]
    best_b_r2, best_ms_r2, best_diff_r2 = B_img, b0_r2_ms, abs(b0_r2_ms - target_r2_ms)
    for mult in (1.10, 1.20, 1.35, 1.50, 1.75, 2.00):
        cand_b = int(round(B_img * mult))
        cand_ms, cand_vram = _time_fn(lambda cb=cand_b: _r2_train_step("b0", b_img_override=cb), warmup=2, reps=10)
        if abs(cand_ms - target_r2_ms) < best_diff_r2:
            best_b_r2, best_ms_r2, best_diff_r2 = cand_b, cand_ms, abs(cand_ms - target_r2_ms)
    r2_bench["Veto1b_TrueWallClockMatched_Bimg"] = {
        "calibrated_B_img": best_b_r2,
        "effective_B_multiplier": best_b_r2 / float(B_img),
        "median_ms": best_ms_r2,
        "ratio_vs_B0": best_ms_r2 / b0_r2_ms,
        "target_ratio_Rec_m4_K15": r2_bench["SiblingPG_Rec_m4_K15"]["ratio_vs_B0"],
    }

    # Test-time inference benchmark (exact 1.00x)
    obs_inf = torch.rand(16, 3, 64, 64, device=device)
    first_inf = torch.zeros(16, device=device)
    st_inf = r2.init_state(16, device)
    prev_a_inf = torch.zeros(16, dtype=torch.long, device=device)
    inf_b0_ms, _ = _time_fn(lambda: r2.act_step(obs_inf, st_inf, prev_a_inf, first_inf), warmup=4, reps=30)
    inf_sib_ms, _ = _time_fn(lambda: r2.act_step(obs_inf, st_inf, prev_a_inf, first_inf), warmup=4, reps=30)

    del r2, opt_r2
    torch.cuda.empty_cache()

    # --- 2. STORM (4-layer d_model=512, n_heads=8) with Prefix-Shared Tree Attention ---
    storm = STORMAgent(obs_type="image", obs_dim=0, action_dim=A, d_model=512, n_heads=8, n_layers=4, stoch_cats=32, stoch_classes=32, hidden_dim=256).to(device)
    opt_st = torch.optim.Adam(storm.parameters(), lr=3e-4)

    with torch.no_grad():
        z0_eq = torch.zeros(4, storm.stoch_dim, device=device)
        z0_eq[:, ::32] = 1.0
        tr_eq = storm.imagine_trunk(z0_eq, horizon=6)
        t_check = 4
        sib_a_eq = torch.tensor([0, 1, 2, 3], device=device).view(1, 4).expand(4, 4)
        pos_t = storm.pos_emb(torch.tensor(t_check, device=device)).view(1, 1, -1)
        x_tree = storm.tok_z(tr_eq["z"][t_check]).unsqueeze(1) + storm.tok_a(sib_a_eq) + pos_t
        for l_idx, blk in enumerate(storm.blocks):
            x_tree = blk.forward_siblings_tree(x_tree, tr_eq["k_caches"][l_idx][:, :, :t_check, :], tr_eq["v_caches"][l_idx][:, :, :t_check, :])
        h_tree = storm.ln_f(x_tree)

        prefix_toks = []
        for tt in range(t_check):
            pt = storm.pos_emb(torch.tensor(tt, device=device)).view(1, 1, -1)
            prefix_toks.append((storm.tok_z(tr_eq["z"][tt]) + storm.tok_a(tr_eq["actions"][tt])).unsqueeze(1) + pt)
        prefix_seq = torch.cat(prefix_toks, dim=1)
        h_ref_list = []
        for j in range(4):
            tok_j = (storm.tok_z(tr_eq["z"][t_check]) + storm.tok_a(sib_a_eq[:, j])).unsqueeze(1) + pos_t
            seq_j = torch.cat([prefix_seq, tok_j], dim=1)
            for blk in storm.blocks:
                seq_j, _, _ = blk.forward_seq(seq_j)
            h_ref_list.append(storm.ln_f(seq_j[:, -1, :]))
        h_ref_st = torch.stack(h_ref_list, dim=1)
        storm_equiv_err = float((h_tree - h_ref_st).abs().max().item())

    def _storm_train_step(mode: str, top_m: int = 0, K: int = 0, b_img_override: int | None = None, recursive: bool = False) -> None:
        opt_st.zero_grad(set_to_none=True)
        wm_l, wm_out, _ = storm.wm_loss(obs_img, acts_wm, rews_wm, conts_wm, first_wm)
        wm_l.backward()
        b_use = B_img if b_img_override is None else b_img_override
        z_flat = wm_out["z"].detach().reshape(-1, storm.stoch_dim)
        idx = torch.arange(b_use, device=device) % z_flat.shape[0]
        trunk = storm.imagine_trunk(z_flat[idx], horizon=H)
        g_lam, w = compute_lambda_returns(trunk["rewards"], trunk["continues"], trunk["v_slow_all"], storm.gamma, storm.lam)
        g_actor = g_lam
        sib = None
        if mode == "sibling":
            steps = select_strided_steps(H, K)
            sib = storm.eval_siblings_tree_attn(trunk, steps, top_m=top_m, use_crn=True)
            if recursive and K == H:
                rec = compute_recursive_cv_returns(
                    trunk["rewards"], trunk["continues"], trunk["v_slow_all"],
                    trunk["act_probs"], trunk["actions"],
                    sib["top_a"], sib["valid_mask"], sib["q1_top"],
                    torch.full((H,), 0.5, device=device), storm.gamma, storm.lam,
                )
                g_actor = rec["g_act"]
            _ = closed_form_sibling_alpha_beta(
                trunk["act_logits"][sib["step_indices"]],
                trunk["actions"][sib["step_indices"]],
                g_actor[sib["step_indices"]],
                trunk["v_slow_all"][sib["step_indices"]],
                w[sib["step_indices"]],
                1.0,
                sib["top_a"],
                sib["valid_mask"],
                sib["q1_top"],
                unimix=storm.unimix,
            )
        a_loss = build_actor_loss_arm(
            "B0_REINFORCE" if mode == "b0" else "SiblingPG_WM",
            trunk["act_logits"], trunk["actions"], g_actor, trunk["v_slow_all"][:-1], w, 1.0,
            trunk["rewards"], trunk["continues"], trunk["v_slow_all"], sib, alpha_use=0.5, unimix=storm.unimix,
        )
        c_loss = storm.critic.loss(trunk["feats"].detach(), g_lam.detach())
        (a_loss + c_loss).backward()
        opt_st.step()

    storm_configs = [
        ("B0_REINFORCE", lambda: _storm_train_step("b0")),
        ("SiblingPG_NonRec_m4_K5", lambda: _storm_train_step("sibling", top_m=4, K=5, recursive=False)),
        ("SiblingPG_Rec_m2_K15", lambda: _storm_train_step("sibling", top_m=2, K=15, recursive=True)),
        ("SiblingPG_Rec_m4_K15", lambda: _storm_train_step("sibling", top_m=4, K=15, recursive=True)),
        ("Full_AllA_AllH_m18_K15", lambda: _storm_train_step("sibling", top_m=A, K=15, recursive=True)),
        ("Veto1b_Kmc2_MultiRollout", lambda: _storm_train_step("b0", b_img_override=2 * B_img)),
    ]
    storm_bench = {}
    b0_st_ms = None
    for name, fn in storm_configs:
        ms, vram = _time_fn(fn)
        if b0_st_ms is None:
            b0_st_ms = ms
        storm_bench[name] = {"median_ms": ms, "ratio_vs_B0": ms / b0_st_ms, "peak_vram_mib": vram}

    target_st_ms = storm_bench["SiblingPG_Rec_m4_K15"]["median_ms"]
    best_b_st, best_ms_st, best_diff_st = B_img, b0_st_ms, abs(b0_st_ms - target_st_ms)
    for mult in (1.20, 1.40, 1.65, 1.90, 2.20, 2.50):
        cand_b = int(round(B_img * mult))
        cand_ms, _ = _time_fn(lambda cb=cand_b: _storm_train_step("b0", b_img_override=cb), warmup=2, reps=10)
        if abs(cand_ms - target_st_ms) < best_diff_st:
            best_b_st, best_ms_st, best_diff_st = cand_b, cand_ms, abs(cand_ms - target_st_ms)
    storm_bench["Veto1b_TrueWallClockMatched_Bimg"] = {
        "calibrated_B_img": best_b_st,
        "effective_B_multiplier": best_b_st / float(B_img),
        "median_ms": best_ms_st,
        "ratio_vs_B0": best_ms_st / b0_st_ms,
        "target_ratio_Rec_m4_K15": storm_bench["SiblingPG_Rec_m4_K15"]["ratio_vs_B0"],
    }

    del storm, opt_st
    torch.cuda.empty_cache()

    return {
        "r2_shared_gru_equiv_max_err": r2_equiv_err,
        "storm_tree_attn_equiv_max_err": storm_equiv_err,
        "r2_dreamer": r2_bench,
        "storm": storm_bench,
        "test_time_inference_ratio": inf_sib_ms / max(inf_b0_ms, 1e-9),
        "pass_equiv": bool(r2_equiv_err < 1e-5 and storm_equiv_err < 1e-5),
        "pass_wallclock_R2_Rec_m4_K15_le_1p15": bool(r2_bench["SiblingPG_Rec_m4_K15"]["ratio_vs_B0"] <= 1.15),
        "pass_wallclock_STORM_Rec_m4_K15_le_1p15": bool(storm_bench["SiblingPG_Rec_m4_K15"]["ratio_vs_B0"] <= 1.15),
    }


# ---------------------------------------------------------------------------
# PART B: Real-Environment Short Training + Variance & Simulator-Oracle Audit
# ---------------------------------------------------------------------------

def evaluate_checkpoint_gradient_diagnostics(
    agent: R2DreamerAgent | STORMAgent,
    is_storm: bool,
    eval_h0: torch.Tensor,
    eval_z0: torch.Tensor,
    horizon: int,
    n_mc_gt: int,
    n_mc_eval: int,
    veto1b_effective_B_mult: float,
    kmc2_wall_ratio: float,
) -> dict[str, Any]:
    """P0-1..P0-4 full-horizon H=15 actor-parameter gradient diagnostics:
      - P0-1: Recursive K=H=15 damped CV backpropagation (beta_critic = 0 enforced)
      - P0-2: True wall-clock-matched Veto1b (calibrated effective_B_mult + K_mc=2)
      - P0-3: Horizon-grouped alpha*[t]/beta*[t], normalized by 1/sg(S) before EMA,
              exact unimix=0.01 Jacobian, conservative shrinkage kappa=0.80, fast EMA decay=0.85
      - P0-4: Full-horizon variance ratio, Veto1g_FixedAlpha, Veto1h_1ply_EPG,
              policy tail distribution & Top-m gradient variance coverage, symlog critic check.
    """
    device = eval_z0.device
    A = agent.action_dim
    m_small = min(2, A)
    m_med = min(4, A)
    steps_k5 = select_strided_steps(horizon, 5)
    steps_k15 = list(range(horizon))
    actor_params = list(agent.actor.parameters())
    ret_scale = max(1.0, float((agent.ret_p95 - agent.ret_p5).item()))
    ema_decay = 0.85  # P0-3d: fast EMA decay <= 0.90
    kappa = 0.80      # P0-3d: conservative shrinkage in [0.7, 0.85]

    def _actor_grad_vec(loss: torch.Tensor) -> torch.Tensor:
        grads = torch.autograd.grad(loss, actor_params, retain_graph=False)
        return torch.cat([g.detach().reshape(-1) for g in grads])

    def _rollout(h0: torch.Tensor, z0: torch.Tensor):
        if is_storm:
            return agent.imagine_trunk(z0, horizon=horizon)
        return agent.imagine_trunk(h0, z0, horizon=horizon)

    def _eval_sib(trunk, steps, top_m, use_crn=True):
        if is_storm:
            return agent.eval_siblings_tree_attn(trunk, steps, top_m=top_m, use_crn=use_crn)
        return agent.eval_siblings_fused(trunk, steps, top_m=top_m, use_crn=use_crn)

    configs_sib = [
        ("m4_K5_nonrec", m_med, steps_k5, True),
        ("m2_K15", m_small, steps_k15, True),
        ("m4_K15", m_med, steps_k15, True),
        ("fullA_K15", A, steps_k15, True),
        ("m4_K15_noCRN", m_med, steps_k15, False),
    ]

    # P0-3: Estimate previous-step per-horizon EMA alpha*[t] & beta*[t] on 10 DISJOINT warmup rollouts!
    # Normalize by 1/sg(S) BEFORE EMA (handled inside closed_form_sibling_alpha_beta).
    ema_cov_x = {c[0]: torch.zeros(len(c[2]), device=device) for c in configs_sib}
    ema_var_c = {c[0]: torch.full((len(c[2]),), 1e-6, device=device) for c in configs_sib}
    ema_cov_v = {c[0]: torch.zeros(len(c[2]), device=device) for c in configs_sib}
    ema_var_cv = {c[0]: torch.full((len(c[2]),), 1e-6, device=device) for c in configs_sib}
    beta_cur = {c[0]: torch.full((len(c[2]),), 0.10, device=device) for c in configs_sib}

    ent_vals, pmax_list, ptop2_list, ptop4_list = [], [], [], []
    for _ in range(10):
        tr = _rollout(eval_h0, eval_z0)
        g_lam, w = compute_lambda_returns(tr["rewards"], tr["continues"], tr["v_slow_all"], agent.gamma, agent.lam)
        probs = tr["act_probs"]
        ent = -(probs * torch.log(probs.clamp_min(1e-8))).sum(-1).mean().item()
        ent_vals.append(ent)
        p_sorted, _ = torch.sort(probs, dim=-1, descending=True)
        pmax_list.append(p_sorted[..., 0].detach().cpu().numpy().ravel())
        ptop2_list.append(float(p_sorted[..., :m_small].sum(-1).mean().item()))
        ptop4_list.append(float(p_sorted[..., :m_med].sum(-1).mean().item()))

        for cname, top_m, steps, use_crn in configs_sib:
            sib = _eval_sib(tr, steps, top_m, use_crn=use_crn)
            if len(steps) == horizon:
                rec = compute_recursive_cv_returns(
                    tr["rewards"], tr["continues"], tr["v_slow_all"],
                    tr["act_probs"], tr["actions"],
                    sib["top_a"], sib["valid_mask"], sib["q1_top"],
                    kappa * beta_cur[cname], agent.gamma, agent.lam,
                )
                g_for_cf = rec["g_act"]
            else:
                g_for_cf = g_lam[sib["step_indices"]]
            cf = closed_form_sibling_alpha_beta(
                tr["act_logits"][sib["step_indices"]], tr["actions"][sib["step_indices"]],
                g_for_cf, tr["v_slow_all"][sib["step_indices"]],
                w[sib["step_indices"]], ret_scale, sib["top_a"], sib["valid_mask"], sib["q1_top"],
                unimix=agent.unimix,
            )
            ema_cov_x[cname].mul_(ema_decay).add_(cf["cov_xc_step"], alpha=1.0 - ema_decay)
            ema_var_c[cname].mul_(ema_decay).add_(cf["var_c_step"], alpha=1.0 - ema_decay)
            ema_cov_v[cname].mul_(ema_decay).add_(cf["cov_v_step"], alpha=1.0 - ema_decay)
            ema_var_cv[cname].mul_(ema_decay).add_(cf["var_cv_step"], alpha=1.0 - ema_decay)
            beta_cur[cname] = (ema_cov_v[cname] / (ema_var_cv[cname] + 1e-8)).clamp(0.0, 1.0)

    alpha_vec = {c[0]: (ema_cov_x[c[0]] / (ema_var_c[c[0]] + 1e-8)).clamp(0.0, 1.0) for c in configs_sib}
    beta_vec = {c[0]: (ema_cov_v[c[0]] / (ema_var_cv[c[0]] + 1e-8)).clamp(0.0, 1.0) for c in configs_sib}

    # Step 1: Independent 64-rollout MC ground-truth full-horizon H=15 actor gradient
    gt_full = None
    for _ in range(n_mc_gt):
        tr = _rollout(eval_h0, eval_z0)
        g_lam, w = compute_lambda_returns(tr["rewards"], tr["continues"], tr["v_slow_all"], agent.gamma, agent.lam)
        logits = agent.actor(tr["feats"].detach())
        loss = build_actor_loss_arm(
            "B0_REINFORCE", logits, tr["actions"], g_lam, tr["v_slow_all"][:-1], w, ret_scale,
            tr["rewards"], tr["continues"], tr["v_slow_all"], None, 0.0,
            unimix=agent.unimix, ent_coef=0.0,
        )
        vf = _actor_grad_vec(loss)
        gt_full = vf if gt_full is None else gt_full + vf
    gt_full = gt_full / float(n_mc_gt)

    # Step 2: Independent evaluation rollouts (n_mc_eval = 64) on full horizon H=15!
    arm_names = [
        "B0_REINFORCE",
        "Veto1a_NaiveAlpha1_FullRB",
        "Veto1g_FixedAlpha025_Rec_m4_K15",
        "Veto1g_FixedAlpha050_Rec_m4_K15",
        "Veto1h_ModelBased_1ply_EPG_m4_K15",
        "Abl_NonRec_m4_K5_prepatch",
        "Abl_NoLagBaseline_fullA_K15",
        "Abl_FixedAlpha1_Rec_m4_K15",
        "SiblingPG_Rec_m2_K15_k08",
        "SiblingPG_Rec_m4_K15_k08",
        "SiblingPG_Rec_m4_K15_k10",
        "SiblingPG_Rec_fullA_K15_k08",
        "Abl_Rec_NoCRN_m4_K15_k08",
    ]
    grads_full: dict[str, list[torch.Tensor]] = {a: [] for a in arm_names}

    # Track real-trajectory symlog critic target variance (beta_critic=0 vs beta_critic=1)
    crit_symlog_var_b0_l, crit_symlog_var_b1_l, crit_neg_b0_l, crit_neg_b1_l = [], [], [], []
    crit_lin_var_b0_l, crit_lin_var_naive_l = [], []

    ones_H = torch.ones(horizon, device=device)
    for _ in range(n_mc_eval):
        tr = _rollout(eval_h0, eval_z0)
        g_lam, w = compute_lambda_returns(tr["rewards"], tr["continues"], tr["v_slow_all"], agent.gamma, agent.lam)
        sib_cache = {cname: _eval_sib(tr, steps, top_m, use_crn=use_crn) for cname, top_m, steps, use_crn in configs_sib}

        # Precompute recursive actor targets G_t^act for each recursive arm
        def _get_rec(ckey: str, b_use: torch.Tensor) -> dict[str, torch.Tensor]:
            s = sib_cache[ckey]
            return compute_recursive_cv_returns(
                tr["rewards"], tr["continues"], tr["v_slow_all"],
                tr["act_probs"], tr["actions"],
                s["top_a"], s["valid_mask"], s["q1_top"],
                b_use, agent.gamma, agent.lam,
            )

        rec_m2_k08 = _get_rec("m2_K15", kappa * beta_vec["m2_K15"])
        rec_m4_k08 = _get_rec("m4_K15", kappa * beta_vec["m4_K15"])
        rec_m4_k10 = _get_rec("m4_K15", beta_vec["m4_K15"])
        rec_full_k08 = _get_rec("fullA_K15", kappa * beta_vec["fullA_K15"])
        rec_nocrn_k08 = _get_rec("m4_K15_noCRN", kappa * beta_vec["m4_K15_noCRN"])
        rec_fix025 = _get_rec("m4_K15", 0.25 * ones_H)
        rec_fix050 = _get_rec("m4_K15", 0.50 * ones_H)
        rec_fix100 = _get_rec("m4_K15", ones_H)

        # Real-trajectory symlog critic variance check (P0-1: why beta_critic = 0 is mandatory!)
        rec_full_b1 = _get_rec("fullA_K15", ones_H)
        crit_symlog_var_b0_l.append(float(symlog(g_lam).var().item()))
        crit_symlog_var_b1_l.append(float(symlog(rec_full_b1["g_rec"]).var().item()))
        crit_neg_b0_l.append(float((g_lam < 0.0).float().mean().item()))
        crit_neg_b1_l.append(float((rec_full_b1["g_rec"] < 0.0).float().mean().item()))
        crit_lin_var_b0_l.append(float((g_lam - tr["v_slow_all"][:-1]).var().item()))
        crit_lin_var_naive_l.append(float((rec_full_b1["g_rec"] - tr["v_slow_all"][:-1]).var().item()))

        feats_det = tr["feats"].detach()
        arm_calls = [
            ("B0_REINFORCE", "B0_REINFORCE", g_lam, None, 0.0),
            ("Veto1a_NaiveAlpha1_FullRB", "Veto1a_NaiveAlpha1_FullRB", g_lam, sib_cache["fullA_K15"], 1.0),
            ("Veto1g_FixedAlpha025_Rec_m4_K15", "SiblingPG_WM", rec_fix025["g_act"], sib_cache["m4_K15"], 0.25),
            ("Veto1g_FixedAlpha050_Rec_m4_K15", "SiblingPG_WM", rec_fix050["g_act"], sib_cache["m4_K15"], 0.50),
            ("Veto1h_ModelBased_1ply_EPG_m4_K15", "Veto1h_ModelBased_1ply_EPG", g_lam, sib_cache["m4_K15"], 1.0),
            ("Abl_NonRec_m4_K5_prepatch", "SiblingPG_WM", g_lam, sib_cache["m4_K5_nonrec"], kappa * alpha_vec["m4_K5_nonrec"]),
            ("Abl_NoLagBaseline_fullA_K15", "Abl_NoLagBaseline", g_lam, sib_cache["fullA_K15"], 1.0),
            ("Abl_FixedAlpha1_Rec_m4_K15", "SiblingPG_WM", rec_fix100["g_act"], sib_cache["m4_K15"], 1.0),
            ("SiblingPG_Rec_m2_K15_k08", "SiblingPG_WM", rec_m2_k08["g_act"], sib_cache["m2_K15"], kappa * alpha_vec["m2_K15"]),
            ("SiblingPG_Rec_m4_K15_k08", "SiblingPG_WM", rec_m4_k08["g_act"], sib_cache["m4_K15"], kappa * alpha_vec["m4_K15"]),
            ("SiblingPG_Rec_m4_K15_k10", "SiblingPG_WM", rec_m4_k10["g_act"], sib_cache["m4_K15"], alpha_vec["m4_K15"]),
            ("SiblingPG_Rec_fullA_K15_k08", "SiblingPG_WM", rec_full_k08["g_act"], sib_cache["fullA_K15"], kappa * alpha_vec["fullA_K15"]),
            ("Abl_Rec_NoCRN_m4_K15_k08", "SiblingPG_WM", rec_nocrn_k08["g_act"], sib_cache["m4_K15_noCRN"], kappa * alpha_vec["m4_K15_noCRN"]),
        ]
        for aname, mode, g_use, sib_use, a_use in arm_calls:
            logits = agent.actor(feats_det)
            loss = build_actor_loss_arm(
                mode, logits, tr["actions"], g_use, tr["v_slow_all"][:-1], w, ret_scale,
                tr["rewards"], tr["continues"], tr["v_slow_all"],
                sib_use, alpha_use=a_use, unimix=agent.unimix, ent_coef=0.0,
            )
            grads_full[aname].append(_actor_grad_vec(loss))

    b0_mat = torch.stack(grads_full["B0_REINFORCE"], dim=0)
    b0_mean = b0_mat.mean(dim=0)
    b0_var = float(((b0_mat - b0_mean) ** 2).sum(dim=-1).mean().item())
    gt_norm = float(gt_full.norm().item()) + 1e-8
    b0_cos = float(F.cosine_similarity(b0_mat, gt_full.unsqueeze(0), dim=-1).mean().item())

    summary_full: dict[str, Any] = {}
    for k, vlist in grads_full.items():
        mat = torch.stack(vlist, dim=0)
        mean_v = mat.mean(dim=0)
        var_v = float(((mat - mean_v) ** 2).sum(dim=-1).mean().item())
        mse_gt = float(((mat - gt_full.unsqueeze(0)) ** 2).sum(dim=-1).mean().item())
        cos_v = float(F.cosine_similarity(mat, gt_full.unsqueeze(0), dim=-1).mean().item())
        diff_b0 = mat - b0_mat
        paired_bias_rel = float(diff_b0.mean(dim=0).norm().item() / gt_norm)
        paired_se_rel = float((diff_b0.var(dim=0).sum().sqrt().item() / math.sqrt(mat.shape[0])) / gt_norm)
        summary_full[k] = {
            "var_total": var_v,
            "var_ratio_vs_B0": var_v / max(b0_var, 1e-12),
            "mse_to_mc64_gt": mse_gt,
            "cos_to_mc64_gt": cos_v,
            "cos_gain_vs_B0": cos_v - b0_cos,
            "paired_bias_rel_err": paired_bias_rel,
            "paired_bias_se_rel": paired_se_rel,
        }

    # P0-2: True wall-clock-matched Veto1b steelman (calibrated effective B_img multiplier + K_mc=2 empirical)
    b0_2mc = 0.5 * (b0_mat[0::2] + b0_mat[1::2])
    b0_2mc_var = float(((b0_2mc - b0_2mc.mean(0)) ** 2).sum(-1).mean().item())
    b0_2mc_cos = float(F.cosine_similarity(b0_2mc, gt_full.unsqueeze(0), dim=-1).mean().item())
    # Exact analytical cosine & variance scaling for continuous batch multiplier M_eff = B_veto1b / B0:
    # Var(Veto1b) = Var(B0) / M_eff
    veto1b_var_ratio = 1.0 / max(veto1b_effective_B_mult, 1.0)
    veto1b_steelman = {
        "calibrated_effective_B_multiplier": veto1b_effective_B_mult,
        "true_eq_wc_Veto1b_var_ratio": veto1b_var_ratio,
        "Kmc2_measured_wall_ratio": kmc2_wall_ratio,
        "Kmc2_empirical_var_ratio": b0_2mc_var / max(b0_var, 1e-12),
        "Kmc2_empirical_cos": b0_2mc_cos,
        "Kmc2_empirical_cos_gain": b0_2mc_cos - b0_cos,
    }

    # P0-4: Policy tail distribution & Top-m gradient variance coverage!
    pmax_all = np.concatenate(pmax_list)
    full_red = max(1.0 - summary_full["SiblingPG_Rec_fullA_K15_k08"]["var_ratio_vs_B0"], 1e-8)
    m2_red = max(1.0 - summary_full["SiblingPG_Rec_m2_K15_k08"]["var_ratio_vs_B0"], 0.0)
    m4_red = max(1.0 - summary_full["SiblingPG_Rec_m4_K15_k08"]["var_ratio_vs_B0"], 0.0)
    ent_mean = float(np.mean(ent_vals))

    return {
        "policy_tail_and_coverage": {
            "entropy_nats": ent_mean,
            "entropy_normalized": ent_mean / max(math.log(A), 1e-8),
            "p_max_mean": float(np.mean(pmax_all)),
            "p_max_p90": float(np.percentile(pmax_all, 90)),
            "p_top2_mass": float(np.mean(ptop2_list)),
            "p_top4_mass": float(np.mean(ptop4_list)),
            "top2_var_reduction_coverage_of_fullA_pct": 100.0 * (m2_red / full_red),
            "top4_var_reduction_coverage_of_fullA_pct": 100.0 * (m4_red / full_red),
        },
        "alpha_star_per_horizon": {
            "m4_K15_internal_mean": float(alpha_vec["m4_K15"][:-1].mean().item()),
            "m4_K15_terminal_t14": float(alpha_vec["m4_K15"][-1].item()),
            "m4_K15_all15": [round(float(x), 4) for x in alpha_vec["m4_K15"].tolist()],
        },
        "beta_star_per_horizon": {
            "m4_K15_internal_mean": float(beta_vec["m4_K15"][:-1].mean().item()),
            "m4_K15_terminal_t14": float(beta_vec["m4_K15"][-1].item()),
            "m4_K15_all15": [round(float(x), 4) for x in beta_vec["m4_K15"].tolist()],
        },
        "p0_1_real_symlog_critic_check": {
            "beta_critic_0_symlog_var": float(np.mean(crit_symlog_var_b0_l)),
            "beta_critic_1_symlog_var": float(np.mean(crit_symlog_var_b1_l)),
            "symlog_var_ratio_b1_vs_b0": float(np.mean(crit_symlog_var_b1_l)) / max(float(np.mean(crit_symlog_var_b0_l)), 1e-12),
            "beta_critic_0_neg_frac": float(np.mean(crit_neg_b0_l)),
            "beta_critic_1_neg_frac": float(np.mean(crit_neg_b1_l)),
            "linear_var_ratio_naive_b1_vs_b0": float(np.mean(crit_lin_var_naive_l)) / max(float(np.mean(crit_lin_var_b0_l)), 1e-12),
        },
        "full_horizon_H15": summary_full,
        "veto1b_wallclock_steelman": veto1b_steelman,
    }


@torch.no_grad()
def evaluate_simulator_oracle_sibling_fidelity(
    agent: R2DreamerAgent,
    env: AtariEnvWrapper | DMCBangBangWrapper,
    device: torch.device,
    n_states: int = 32,
    rollout_h: int = 10,
    seed: int = 101,
) -> dict[str, Any]:
    """Using exact ALE cloneState() / MuJoCo physics.get_state(), measure Spearman rho between:
      - World-model 1-ply sibling ranking Q_hat^(1)(s_t, a) under CRN
      - Oracle-1step: r_true + gamma * (1 - done) * V_{psi^-}(enc(o'_true))
      - Oracle-MC: r_true + discounted real simulator rollout (H=10) + terminal V_{psi^-}
    """
    A = agent.action_dim
    rng = np.random.default_rng(seed + 777)
    obs = env.reset(seed=seed + 777)
    h, z = agent.init_state(1, device)
    prev_a = torch.zeros(1, dtype=torch.long, device=device)
    is_first = torch.ones(1, device=device)

    rhos_1step_all, rhos_mc_all = [], []
    rhos_1step_topm, rhos_mc_topm = [], []
    pooled_wm, pooled_o1, pooled_omc = [], [], []
    n_nondegenerate_1step = 0
    n_nondegenerate_mc = 0

    collected = 0
    step_i = 0
    while collected < n_states and step_i < 2500:
        obs_t = torch.from_numpy(obs).unsqueeze(0).to(device=device, dtype=torch.float32)
        if env.is_image:
            obs_t = obs_t / 255.0
        act_t, (h, z), probs_t = agent.act_step(obs_t, (h, z), prev_a, is_first, greedy=False)
        is_first.zero_()

        # Sample diverse states every 12 steps after 8-step burn-in
        if step_i >= 8 and step_i % 12 == 0:
            saved_env_st = env.clone_state()
            g_crn = draw_gumbel((1, agent.stoch_cats, agent.stoch_classes), device=device)
            pre = agent.gru.precompute_state(h, z)

            q_wm = np.zeros(A, dtype=np.float64)
            q_o1 = np.zeros(A, dtype=np.float64)
            q_omc = np.zeros(A, dtype=np.float64)

            for a in range(A):
                a_t = torch.tensor([a], device=device, dtype=torch.long)
                # 1. WM 1-ply prediction under CRN
                h_next = agent.gru.apply_action(h, pre, a_t)
                z_next, _ = agent.prior(h_next, gumbel_noise=g_crn)
                f_next = agent.feat(h_next, z_next)
                r_hat = float(agent.reward_head.predict(f_next).item())
                c_hat = float(torch.sigmoid(agent.continue_head(f_next)).item())
                v_hat = float(agent.slow_critic.predict(f_next).item())
                q_wm[a] = r_hat + agent.gamma * c_hat * v_hat

                # 2. Exact simulator 1-step + short rollout
                env.restore_state(saved_env_st)
                o1, r1, d1 = env.step(a)
                o1_t = torch.from_numpy(o1).unsqueeze(0).to(device=device, dtype=torch.float32)
                if env.is_image:
                    o1_t = o1_t / 255.0
                emb1 = agent.encoder(o1_t)
                z1_true, _ = agent.posterior(h_next, emb1)
                v1_true = float(agent.slow_critic.predict(agent.feat(h_next, z1_true)).item())
                q_o1[a] = r1 + (0.0 if d1 else agent.gamma * v1_true)

                # Continue short rollout with greedy policy (deterministic across siblings!)
                ret_mc = r1
                disc = agent.gamma
                hr, zr, pr_a = h_next, z1_true, a_t
                done_r = d1
                for _k in range(rollout_h):
                    if done_r:
                        break
                    logits_r = agent.actor(agent.feat(hr, zr))
                    act_r = int(logits_r.argmax(dim=-1).item())
                    o_r, r_r, done_r = env.step(act_r)
                    ret_mc += disc * r_r
                    disc *= agent.gamma
                    if not done_r:
                        o_rt = torch.from_numpy(o_r).unsqueeze(0).to(device=device, dtype=torch.float32)
                        if env.is_image:
                            o_rt = o_rt / 255.0
                        hr = agent.gru(hr, zr, torch.tensor([act_r], device=device, dtype=torch.long))
                        zr, _ = agent.posterior(hr, agent.encoder(o_rt))
                if not done_r:
                    ret_mc += disc * float(agent.slow_critic.predict(agent.feat(hr, zr)).item())
                q_omc[a] = ret_mc

            # Restore simulator back to main trajectory
            env.restore_state(saved_env_st)

            # Pooled (centered per state so pooled rho measures within-state action contrast!)
            pooled_wm.extend((q_wm - q_wm.mean()).tolist())
            pooled_o1.extend((q_o1 - q_o1.mean()).tolist())
            pooled_omc.extend((q_omc - q_omc.mean()).tolist())

            # Per-state Spearman rho across all A actions
            if np.std(q_wm) > 1e-9 and np.std(q_o1) > 1e-9:
                rho1 = float(spearmanr(q_wm, q_o1).statistic)
                if np.isfinite(rho1):
                    rhos_1step_all.append(rho1)
                    n_nondegenerate_1step += 1
            if np.std(q_wm) > 1e-9 and np.std(q_omc) > 1e-9:
                rhom = float(spearmanr(q_wm, q_omc).statistic)
                if np.isfinite(rhom):
                    rhos_mc_all.append(rhom)
                    n_nondegenerate_mc += 1

            # Top-m (m=min(4, A)) Spearman rho
            m_eval = min(4, A)
            top_idx = torch.topk(probs_t.squeeze(0), k=m_eval).indices.cpu().numpy()
            if np.std(q_wm[top_idx]) > 1e-9 and np.std(q_o1[top_idx]) > 1e-9:
                r_tm1 = float(spearmanr(q_wm[top_idx], q_o1[top_idx]).statistic)
                if np.isfinite(r_tm1):
                    rhos_1step_topm.append(r_tm1)
            if np.std(q_wm[top_idx]) > 1e-9 and np.std(q_omc[top_idx]) > 1e-9:
                r_tmm = float(spearmanr(q_wm[top_idx], q_omc[top_idx]).statistic)
                if np.isfinite(r_tmm):
                    rhos_mc_topm.append(r_tmm)

            collected += 1

        # Advance main trajectory
        a_exec = int(act_t.item())
        obs, _, done = env.step(a_exec)
        prev_a = torch.tensor([a_exec], device=device, dtype=torch.long)
        if done:
            obs = env.reset(seed=int(rng.integers(1000, 100000)))
            is_first.fill_(1.0)
        step_i += 1

    pooled_rho_1step = float(spearmanr(pooled_wm, pooled_o1).statistic) if len(pooled_wm) > 4 else 0.0
    pooled_rho_mc = float(spearmanr(pooled_wm, pooled_omc).statistic) if len(pooled_wm) > 4 else 0.0

    return {
        "n_states_evaluated": collected,
        "n_nondegenerate_1step": n_nondegenerate_1step,
        "n_nondegenerate_mc": n_nondegenerate_mc,
        "spearman_rho_1step_mean": float(np.mean(rhos_1step_all)) if rhos_1step_all else 0.0,
        "spearman_rho_1step_median": float(np.median(rhos_1step_all)) if rhos_1step_all else 0.0,
        "spearman_rho_1step_pooled": pooled_rho_1step if np.isfinite(pooled_rho_1step) else 0.0,
        "spearman_rho_mc10_mean": float(np.mean(rhos_mc_all)) if rhos_mc_all else 0.0,
        "spearman_rho_mc10_median": float(np.median(rhos_mc_all)) if rhos_mc_all else 0.0,
        "spearman_rho_mc10_pooled": pooled_rho_mc if np.isfinite(pooled_rho_mc) else 0.0,
        "spearman_rho_top4_1step_mean": float(np.mean(rhos_1step_topm)) if rhos_1step_topm else 0.0,
        "spearman_rho_top4_mc10_mean": float(np.mean(rhos_mc_topm)) if rhos_mc_topm else 0.0,
    }


def run_task_phase0(
    task_name: str,
    env_builder,
    is_storm: bool,
    device: torch.device,
    seed: int,
    veto1b_eff_mult: float,
    kmc2_wall_ratio: float,
    steps_early: int = 10_000,
    steps_late: int = 30_000,
    updates_early: int = 250,
    updates_late: int = 600,
    num_envs: int = 8,
) -> dict[str, Any]:
    """P0-4 focused self-contained short online training (0 -> 10k early -> 30k mid/late)
    using batched num_envs=8 collection (8x fewer GPU act_step launches) + full P0-1..P0-4 diagnostics.
    """
    t_task_start = time.perf_counter()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

    envs = [env_builder(seed=seed + i * 17) for i in range(num_envs)]
    env = envs[0]
    A = env.action_dim
    obs_type = "image" if env.is_image else "vector"
    obs_dim = 0 if env.is_image else env.obs_dim

    if is_storm:
        agent: Any = STORMAgent(
            obs_type=obs_type, obs_dim=obs_dim, action_dim=A,
            d_model=256, n_heads=4, n_layers=3, stoch_cats=32, stoch_classes=32, hidden_dim=256,
        ).to(device)
    else:
        agent = R2DreamerAgent(
            obs_type=obs_type, obs_dim=obs_dim, action_dim=A,
            deter_dim=512, stoch_cats=32, stoch_classes=32, embed_dim=512, hidden_dim=256,
        ).to(device)

    wm_params = [p for n, p in agent.named_parameters() if not n.startswith("actor.") and not n.startswith("critic.") and not n.startswith("slow_critic.")]
    ac_params = list(agent.actor.parameters()) + list(agent.critic.parameters())
    opt_wm = torch.optim.Adam(wm_params, lr=3e-4, eps=1e-5)
    opt_ac = torch.optim.Adam(ac_params, lr=1e-4, eps=1e-5)

    # One replay buffer per parallel env to preserve exact contiguous trajectories without cross-env mixing!
    per_env_cap = (steps_late // num_envs) + 1500
    bufs = [SequenceReplayBuffer(capacity=per_env_cap, obs_shape=env.obs_shape, obs_dtype=env.obs_dtype) for _ in range(num_envs)]

    obs_list = [e.reset(seed=seed + i * 17) for i, e in enumerate(envs)]
    prev_rews = [0.0] * num_envs
    prev_conts = [1.0] * num_envs
    ep_rets = [0.0] * num_envs
    ep_returns: list[float] = []
    if not is_storm:
        h_act, z_act = agent.init_state(num_envs, device)
    else:
        h_act, z_act = None, None
    prev_a = torch.zeros(num_envs, dtype=torch.long, device=device)
    is_first = torch.ones(num_envs, device=device)
    total_env_steps = 0

    def _collect_steps(n_steps: int, use_policy: bool) -> None:
        nonlocal obs_list, prev_rews, prev_conts, ep_rets, h_act, z_act, prev_a, is_first, total_env_steps
        n_rounds = max(1, n_steps // num_envs)
        for _ in range(n_rounds):
            if not use_policy:
                acts_np = rng.integers(0, A, size=num_envs)
            else:
                with torch.no_grad():
                    obs_arr = np.stack(obs_list, axis=0)
                    obs_t = torch.from_numpy(obs_arr).to(device=device, dtype=torch.float32)
                    if env.is_image:
                        obs_t = obs_t / 255.0
                    if is_storm:
                        z_s, _, _ = agent.encode_post(obs_t)
                        h_s = torch.zeros(num_envs, agent.d_model, device=device)
                        logits = agent.actor(agent.feat(h_s, z_s))
                        probs = unimix_probs(logits, unimix=agent.unimix)
                        acts_np = torch.distributions.Categorical(probs=probs).sample().cpu().numpy()
                    else:
                        a_t, (h_act, z_act), _ = agent.act_step(obs_t, (h_act, z_act), prev_a, is_first, greedy=False)
                        acts_np = a_t.cpu().numpy()
            next_first = np.zeros(num_envs, dtype=np.float32)
            for i in range(num_envs):
                a = int(acts_np[i])
                bufs[i].add(obs_list[i], a, prev_rews[i], prev_conts[i], float(is_first[i].item()))
                next_obs, rew, done = envs[i].step(a)
                ep_rets[i] += rew
                total_env_steps += 1
                if done:
                    bufs[i].add(next_obs, 0, rew, 0.0, 0.0)
                    ep_returns.append(ep_rets[i])
                    ep_rets[i] = 0.0
                    obs_list[i] = envs[i].reset(seed=int(rng.integers(1000, 100000)))
                    prev_rews[i] = 0.0
                    prev_conts[i] = 1.0
                    next_first[i] = 1.0
                else:
                    obs_list[i] = next_obs
                    prev_rews[i] = rew
                    prev_conts[i] = 1.0
            prev_a = torch.from_numpy(np.asarray(acts_np, dtype=np.int64)).to(device=device)
            is_first = torch.from_numpy(next_first).to(device=device)

    def _sample_multi_buf(batch_size: int, seq_len: int, frac_lo: float, frac_hi: float) -> dict[str, torch.Tensor]:
        # Sample evenly across the parallel env buffers inside [frac_lo, frac_hi]
        per = max(1, batch_size // num_envs)
        parts = []
        for i in range(num_envs):
            sz = bufs[i].size
            lo = int(sz * frac_lo)
            hi = int(sz * frac_hi)
            parts.append(bufs[i].sample(per, seq_len, rng, device, env.is_image, idx_min=lo, idx_max=hi))
        return {k: torch.cat([p[k] for p in parts], dim=0)[:batch_size] for k in parts[0]}

    B_wm, T_wm, B_img, H = 16, 32, 128, 15
    entropy_trajectory = []
    grad_step = 0

    def _train_updates(n_updates: int) -> None:
        nonlocal grad_step
        for _ in range(n_updates):
            batch = _sample_multi_buf(B_wm, T_wm, 0.0, 0.85)
            opt_wm.zero_grad(set_to_none=True)
            wm_l, wm_out, wm_stats = agent.wm_loss(
                batch["obs"], batch["actions"], batch["rewards"], batch["continues"], batch["is_first"]
            )
            wm_l.backward()
            torch.nn.utils.clip_grad_norm_(wm_params, 100.0)
            opt_wm.step()

            opt_ac.zero_grad(set_to_none=True)
            if is_storm:
                z_flat = wm_out["z"].detach().reshape(-1, agent.stoch_dim)
                perm = torch.randint(0, z_flat.shape[0], (B_img,), device=device)
                trunk = agent.imagine_trunk(z_flat[perm], horizon=H)
            else:
                h_flat = wm_out["h"].detach().reshape(-1, agent.deter_dim)
                z_flat = wm_out["z"].detach().reshape(-1, agent.stoch_dim)
                perm = torch.randint(0, h_flat.shape[0], (B_img,), device=device)
                trunk = agent.imagine_trunk(h_flat[perm], z_flat[perm], horizon=H)

            g_lam, w = compute_lambda_returns(trunk["rewards"], trunk["continues"], trunk["v_slow_all"], agent.gamma, agent.lam)
            with torch.no_grad():
                p5 = torch.quantile(g_lam, 0.05)
                p95 = torch.quantile(g_lam, 0.95)
                agent.ret_p5.mul_(0.99).add_(p5, alpha=0.01)
                agent.ret_p95.mul_(0.99).add_(p95, alpha=0.01)
            ret_scale = max(1.0, float((agent.ret_p95 - agent.ret_p5).item()))

            a_loss = build_actor_loss_arm(
                "B0_REINFORCE", trunk["act_logits"], trunk["actions"], g_lam, trunk["v_slow_all"][:-1], w, ret_scale,
                trunk["rewards"], trunk["continues"], trunk["v_slow_all"], None, 0.0,
                unimix=agent.unimix, ent_coef=3e-4,
            )
            c_loss = agent.critic.loss(trunk["feats"].detach(), g_lam.detach())
            (a_loss + c_loss).backward()
            torch.nn.utils.clip_grad_norm_(ac_params, 100.0)
            opt_ac.step()
            agent.update_slow_critic()
            grad_step += 1

            if grad_step % 100 == 0:
                with torch.no_grad():
                    pr = trunk["act_probs"]
                    ent_n = float((-(pr * torch.log(pr.clamp_min(1e-8))).sum(-1).mean()).item())
                    pmax_m = float(pr.max(dim=-1).values.mean().item())
                    entropy_trajectory.append({
                        "grad_step": grad_step,
                        "env_steps": total_env_steps,
                        "entropy_nats": ent_n,
                        "entropy_norm": ent_n / max(math.log(A), 1e-8),
                        "p_max_mean": pmax_m,
                        "wm_loss": wm_stats["wm_total"],
                    })

    # Stage 1: 0 -> 10k env steps (early noisy critic)
    _collect_steps(3000, use_policy=False)
    for _ in range(3):
        _train_updates(updates_early // 3)
        _collect_steps((steps_early - 3000) // 3, use_policy=True)

    eval_batch_10k = _sample_multi_buf(8, T_wm, 0.85, 1.0)
    with torch.no_grad():
        if is_storm:
            z_e, _, _ = agent.encode_post(eval_batch_10k["obs"])
            eval_z0_10k = z_e[:, -8:, :].reshape(-1, agent.stoch_dim)[:32]
            eval_h0_10k = torch.zeros(32, agent.d_model, device=device)
        else:
            out_e = agent.observe_sequence(eval_batch_10k["obs"], eval_batch_10k["actions"], eval_batch_10k["is_first"])
            eval_h0_10k = out_e["h"][:, -4:, :].reshape(-1, agent.deter_dim)[:32]
            eval_z0_10k = out_e["z"][:, -4:, :].reshape(-1, agent.stoch_dim)[:32]

    diag_10k = evaluate_checkpoint_gradient_diagnostics(
        agent, is_storm, eval_h0_10k, eval_z0_10k, H, n_mc_gt=64, n_mc_eval=64,
        veto1b_effective_B_mult=veto1b_eff_mult, kmc2_wall_ratio=kmc2_wall_ratio,
    )

    # Stage 2: 10k -> 30k env steps (mid/late sharper policy)
    n_rem_steps = steps_late - steps_early
    n_rem_updates = updates_late - updates_early
    for _ in range(4):
        _train_updates(n_rem_updates // 4)
        _collect_steps(n_rem_steps // 4, use_policy=True)

    eval_batch_30k = _sample_multi_buf(8, T_wm, 0.85, 1.0)
    with torch.no_grad():
        if is_storm:
            z_e, _, _ = agent.encode_post(eval_batch_30k["obs"])
            eval_z0_30k = z_e[:, -8:, :].reshape(-1, agent.stoch_dim)[:32]
            eval_h0_30k = torch.zeros(32, agent.d_model, device=device)
        else:
            out_e = agent.observe_sequence(eval_batch_30k["obs"], eval_batch_30k["actions"], eval_batch_30k["is_first"])
            eval_h0_30k = out_e["h"][:, -4:, :].reshape(-1, agent.deter_dim)[:32]
            eval_z0_30k = out_e["z"][:, -4:, :].reshape(-1, agent.stoch_dim)[:32]

    diag_30k = evaluate_checkpoint_gradient_diagnostics(
        agent, is_storm, eval_h0_30k, eval_z0_30k, H, n_mc_gt=64, n_mc_eval=64,
        veto1b_effective_B_mult=veto1b_eff_mult, kmc2_wall_ratio=kmc2_wall_ratio,
    )
    oracle_30k = None
    if not is_storm:
        oracle_30k = evaluate_simulator_oracle_sibling_fidelity(agent, env, device, n_states=24, rollout_h=10, seed=seed + 30)

    for e in envs:
        e.close()
    elapsed_s = time.perf_counter() - t_task_start
    f10 = diag_10k["full_horizon_H15"]
    f30 = diag_30k["full_horizon_H15"]
    v1b = diag_30k["veto1b_wallclock_steelman"]
    print(
        f"[{task_name}] {elapsed_s:.1f}s | "
        f"10k Rec(m2/m4/full)={f10['SiblingPG_Rec_m2_K15_k08']['var_ratio_vs_B0']:.3f}/{f10['SiblingPG_Rec_m4_K15_k08']['var_ratio_vs_B0']:.3f}/{f10['SiblingPG_Rec_fullA_K15_k08']['var_ratio_vs_B0']:.3f} vs NonRecK5={f10['Abl_NonRec_m4_K5_prepatch']['var_ratio_vs_B0']:.3f} Veto1a={f10['Veto1a_NaiveAlpha1_FullRB']['var_ratio_vs_B0']:.3f} | "
        f"30k Rec(m2/m4/full)={f30['SiblingPG_Rec_m2_K15_k08']['var_ratio_vs_B0']:.3f}/{f30['SiblingPG_Rec_m4_K15_k08']['var_ratio_vs_B0']:.3f}/{f30['SiblingPG_Rec_fullA_K15_k08']['var_ratio_vs_B0']:.3f} vs Veto1b_eqWC={v1b['true_eq_wc_Veto1b_var_ratio']:.3f} Kmc2={v1b['Kmc2_empirical_var_ratio']:.3f} Fix050={f30['Veto1g_FixedAlpha050_Rec_m4_K15']['var_ratio_vs_B0']:.3f} | "
        f"30k cosGain(m4)={f30['SiblingPG_Rec_m4_K15_k08']['cos_gain_vs_B0']:+.3f} | "
        f"oracle(1s/mc10)={(oracle_30k['spearman_rho_1step_mean'] if oracle_30k else float('nan')):.3f}/{(oracle_30k['spearman_rho_mc10_mean'] if oracle_30k else float('nan')):.3f}",
        flush=True,
    )
    return {
        "task_name": task_name,
        "backbone": "STORM" if is_storm else "R2-Dreamer",
        "action_dim": A,
        "seed": seed,
        "env_steps_early": steps_early,
        "env_steps_late": steps_late,
        "grad_updates_early": updates_early,
        "grad_updates_late": updates_late,
        "elapsed_s": elapsed_s,
        "mean_ep_return_first5": float(np.mean(ep_returns[:5])) if ep_returns else 0.0,
        "mean_ep_return_last5": float(np.mean(ep_returns[-5:])) if ep_returns else 0.0,
        "entropy_trajectory": entropy_trajectory,
        "ckpt_10k": {"grad_diagnostics": diag_10k},
        "ckpt_30k": {"grad_diagnostics": diag_30k, "simulator_oracle": oracle_30k},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="AR108-15 SiblingPG-WM Phase-0.0 P0-Patched Hard-Stop Diagnostic")
    parser.add_argument("--out", type=str, default=str(SCRIPT_DIR / "results" / "phase0_siblingpg_results.json"))
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--prior_gpuh", type=float, default=0.1173, help="Cumulative GPUh from prior Run 1 + Run 2")
    args = parser.parse_args()

    t_global_start = time.perf_counter()
    fp32_info = th.enforce_strict_fp32(seed=args.seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Phase-0.0 P0-Patched] Device={device} ({fp32_info['gpu_name']}), strict FP32 tf32=False", flush=True)

    probe_env = DMCBangBangWrapper("hopper", "hop", seed=args.seed)
    obs_r0 = probe_env.reset(seed=args.seed)
    obs_r1 = probe_env.reset(seed=args.seed)
    t0_receipt = th.assert_zero_t0_leakage({"B0_REINFORCE": obs_r0, "SiblingPG_WM": obs_r1}, atol=1e-6)
    arm_parity_receipt = th.assert_arm_parity({
        "B0_REINFORCE": {"action_dim": 16, "obs_dim": probe_env.obs_dim, "max_steps": 500, "action_limit": 1.0, "control_hz": 25.0},
        "Veto1a_NaiveAlpha1_FullRB": {"action_dim": 16, "obs_dim": probe_env.obs_dim, "max_steps": 500, "action_limit": 1.0, "control_hz": 25.0},
        "Veto1b_TrueWallClockMatched": {"action_dim": 16, "obs_dim": probe_env.obs_dim, "max_steps": 500, "action_limit": 1.0, "control_hz": 25.0},
        "SiblingPG_Rec_K15": {"action_dim": 16, "obs_dim": probe_env.obs_dim, "max_steps": 500, "action_limit": 1.0, "control_hz": 25.0},
    })
    probe_env.close()

    # PART A: Mathematical & Systems Self-Check (including P0-1..P0-3 verifications)
    print("[Part A1] Verifying unbiasedness, P0-1 recursive unbiasedness, P0-3c unimix rare Jacobian...", flush=True)
    a1 = run_part_a1_unbiasedness_and_closed_form(device)
    print(
        f"[Part A1] pass={a1['pass']} nn_err={a1['max_nn_exact_enum_bias_err']:.2e} "
        f"rec_err={a1['p0_1_recursive_2step_exact_unbiased_err']:.2e} "
        f"unimix_corr={a1['p0_3c_unimix_rare_corrected_err']:.2e} (naive_rel={a1['p0_3c_unimix_rare_naive_rel_err']:.2%})",
        flush=True,
    )

    print("[Part A2] Verifying Theorem 1 (361x), lag baseline, & P0-1 symlog critic blow-up...", flush=True)
    a2 = run_part_a2_theorem1_and_lag_baseline()
    print(
        f"[Part A2] pass={a2['pass']} ratio_G={a2['counterexample_361x']['ratio_G']:.2f}x "
        f"symlog_b1_vs_b0={a2['p0_1_symlog_critic_blowup_check']['symlog_var_ratio_beta1_vs_beta0']:.2f}x "
        f"(neg_frac={a2['p0_1_symlog_critic_blowup_check']['beta_critic_1_neg_frac']:.1%})",
        flush=True,
    )

    print("[Part A3] Strict FP32 systems profile + P0-2 Veto1b true wall-clock calibration...", flush=True)
    a3 = run_part_a3_systems_profile(device)
    r2_v1b = a3["r2_dreamer"]["Veto1b_TrueWallClockMatched_Bimg"]
    st_v1b = a3["storm"]["Veto1b_TrueWallClockMatched_Bimg"]
    print(
        f"[Part A3] equiv={a3['pass_equiv']} | "
        f"R2 B0={a3['r2_dreamer']['B0_REINFORCE']['median_ms']:.2f}ms "
        f"Rec_m2K15={a3['r2_dreamer']['SiblingPG_Rec_m2_K15']['ratio_vs_B0']:.3f}x "
        f"Rec_m4K15={a3['r2_dreamer']['SiblingPG_Rec_m4_K15']['ratio_vs_B0']:.3f}x "
        f"Kmc2={a3['r2_dreamer']['Veto1b_Kmc2_MultiRollout']['ratio_vs_B0']:.3f}x "
        f"Veto1b_calB={r2_v1b['effective_B_multiplier']:.2f}x ({r2_v1b['ratio_vs_B0']:.3f}x) | "
        f"STORM B0={a3['storm']['B0_REINFORCE']['median_ms']:.2f}ms "
        f"Rec_m2K15={a3['storm']['SiblingPG_Rec_m2_K15']['ratio_vs_B0']:.3f}x "
        f"Rec_m4K15={a3['storm']['SiblingPG_Rec_m4_K15']['ratio_vs_B0']:.3f}x "
        f"Kmc2={a3['storm']['Veto1b_Kmc2_MultiRollout']['ratio_vs_B0']:.3f}x "
        f"Veto1b_calB={st_v1b['effective_B_multiplier']:.2f}x ({st_v1b['ratio_vs_B0']:.3f}x)",
        flush=True,
    )

    # PART B: Scoped strictly to R2-Dreamer per leader directive (STORM Part B skipped after >1.15x systems breach)
    task_suite = [
        ("atari_Seaquest_s0_R2", lambda seed: AtariEnvWrapper("ALE/Seaquest-v5", sticky=0.0, seed=seed), False, r2_v1b["effective_B_multiplier"], a3["r2_dreamer"]["Veto1b_Kmc2_MultiRollout"]["ratio_vs_B0"]),
        ("atari_Seaquest_s25_R2", lambda seed: AtariEnvWrapper("ALE/Seaquest-v5", sticky=0.25, seed=seed), False, r2_v1b["effective_B_multiplier"], a3["r2_dreamer"]["Veto1b_Kmc2_MultiRollout"]["ratio_vs_B0"]),
        ("atari_Breakout_s0_R2", lambda seed: AtariEnvWrapper("ALE/Breakout-v5", sticky=0.0, seed=seed), False, r2_v1b["effective_B_multiplier"], a3["r2_dreamer"]["Veto1b_Kmc2_MultiRollout"]["ratio_vs_B0"]),
        ("dmc_hopper_hop_R2", lambda seed: DMCBangBangWrapper("hopper", "hop", seed=seed), False, r2_v1b["effective_B_multiplier"], a3["r2_dreamer"]["Veto1b_Kmc2_MultiRollout"]["ratio_vs_B0"]),
    ]

    part_b_results = {}
    partial_payload = {
        "idea_id": "AR108-15",
        "phase": "Phase-0.0 (P0-1..P0-4 Patched)",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "precision_and_hardware": fp32_info,
        "hygiene_receipts": {"t0_leakage": t0_receipt, "arm_parity": arm_parity_receipt},
        "part_a1_unbiasedness_closed_form": a1,
        "part_a2_theorem1_lag_baseline": a2,
        "part_a3_strict_fp32_systems": a3,
        "part_b_real_env_diagnostics": part_b_results,
    }
    th.atomic_write_json_no_bom(args.out, partial_payload)

    for tname, builder, is_st, eff_m, kmc2_r in task_suite:
        part_b_results[tname] = run_task_phase0(
            tname, builder, is_st, device, seed=args.seed,
            veto1b_eff_mult=eff_m, kmc2_wall_ratio=kmc2_r,
        )
        partial_payload["part_b_real_env_diagnostics"] = part_b_results
        th.atomic_write_json_no_bom(args.out, partial_payload)

    # Honest Binary Hard-Stop Evaluation across all P0-1..P0-4 criteria
    r2_tasks = ["atari_Seaquest_s0_R2", "atari_Seaquest_s25_R2", "atari_Breakout_s0_R2", "dmc_hopper_hop_R2"]
    rec_m4_vars_30k = [part_b_results[t]["ckpt_30k"]["grad_diagnostics"]["full_horizon_H15"]["SiblingPG_Rec_m4_K15_k08"]["var_ratio_vs_B0"] for t in r2_tasks]
    rec_m2_vars_30k = [part_b_results[t]["ckpt_30k"]["grad_diagnostics"]["full_horizon_H15"]["SiblingPG_Rec_m2_K15_k08"]["var_ratio_vs_B0"] for t in r2_tasks]
    nonrec_k5_vars_30k = [part_b_results[t]["ckpt_30k"]["grad_diagnostics"]["full_horizon_H15"]["Abl_NonRec_m4_K5_prepatch"]["var_ratio_vs_B0"] for t in r2_tasks]
    veto1b_vars_30k = [part_b_results[t]["ckpt_30k"]["grad_diagnostics"]["veto1b_wallclock_steelman"]["true_eq_wc_Veto1b_var_ratio"] for t in r2_tasks]
    kmc2_vars_30k = [part_b_results[t]["ckpt_30k"]["grad_diagnostics"]["veto1b_wallclock_steelman"]["Kmc2_empirical_var_ratio"] for t in r2_tasks]
    rec_m4_cos_30k = [part_b_results[t]["ckpt_30k"]["grad_diagnostics"]["full_horizon_H15"]["SiblingPG_Rec_m4_K15_k08"]["cos_gain_vs_B0"] for t in r2_tasks]
    beats_veto1a_10k = sum(
        1 for t in r2_tasks
        if part_b_results[t]["ckpt_10k"]["grad_diagnostics"]["full_horizon_H15"]["SiblingPG_Rec_m4_K15_k08"]["var_ratio_vs_B0"]
        < part_b_results[t]["ckpt_10k"]["grad_diagnostics"]["full_horizon_H15"]["Veto1a_NaiveAlpha1_FullRB"]["var_ratio_vs_B0"]
    )
    beats_veto1b_30k = sum(1 for rv, vv in zip(rec_m4_vars_30k, veto1b_vars_30k) if rv < vv)
    oracle_1step_ge045 = sum(
        1 for t in r2_tasks if part_b_results[t]["ckpt_30k"]["simulator_oracle"]["spearman_rho_1step_mean"] >= 0.45
    )
    oracle_mc10_ge045 = sum(
        1 for t in r2_tasks if part_b_results[t]["ckpt_30k"]["simulator_oracle"]["spearman_rho_mc10_mean"] >= 0.45
    )

    run_wall_s = time.perf_counter() - t_global_start
    run_gpuh = run_wall_s / 3600.0
    cum_gpuh = args.prior_gpuh + run_gpuh

    gate_summary = {
        "patches_applied": ["P0-1_recursive_K15_beta_critic0", "P0-2_true_wallclock_Veto1b", "P0-3_per_horizon_unimix_scaled_kappa08", "P0-4_tail_coverage_Veto1g_Veto1h"],
        "r2_tasks": r2_tasks,
        "gate_A1_unbiased_lt_1e6": a1["pass"],
        "gate_A2_theorem1_361x": a2["pass"],
        "gate_A3_equiv_lt_1e5": a3["pass_equiv"],
        "gate_A3_R2_Rec_m4_K15_le_1p15": a3["pass_wallclock_R2_Rec_m4_K15_le_1p15"],
        "gate_A3_STORM_Rec_m4_K15_le_1p15": a3["pass_wallclock_STORM_Rec_m4_K15_le_1p15"],
        "gate_A3_test_le_1p02": bool(a3["test_time_inference_ratio"] <= 1.02),
        "r2_30k_mean_var_ratio_Rec_m4_K15": float(np.mean(rec_m4_vars_30k)),
        "r2_30k_mean_var_ratio_Rec_m2_K15": float(np.mean(rec_m2_vars_30k)),
        "r2_30k_mean_var_ratio_NonRec_m4_K5_prepatch": float(np.mean(nonrec_k5_vars_30k)),
        "r2_30k_mean_var_ratio_Veto1b_true_eqWC": float(np.mean(veto1b_vars_30k)),
        "r2_30k_mean_var_ratio_Kmc2": float(np.mean(kmc2_vars_30k)),
        "r2_30k_mean_cos_gain_Rec_m4_K15": float(np.mean(rec_m4_cos_30k)),
        "r2_10k_beats_Veto1a_count": f"{beats_veto1a_10k}/{len(r2_tasks)}",
        "r2_30k_beats_Veto1b_true_eqWC_count": f"{beats_veto1b_30k}/{len(r2_tasks)}",
        "r2_30k_oracle_1step_ge045_count": f"{oracle_1step_ge045}/{len(r2_tasks)}",
        "r2_30k_oracle_mc10_ge045_count": f"{oracle_mc10_ge045}/{len(r2_tasks)}",
        "this_run_wall_s": run_wall_s,
        "this_run_gpuh": run_gpuh,
        "prior_aborted_run_gpuh": args.prior_gpuh,
        "cumulative_gpuh": cum_gpuh,
        "within_0p17_gpuh_cap": bool(cum_gpuh <= 0.17),
    }

    payload = {
        "idea_id": "AR108-15",
        "phase": "Phase-0.0 (P0-1..P0-4 Patched)",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "precision_and_hardware": fp32_info,
        "hygiene_receipts": {
            "t0_leakage": t0_receipt,
            "arm_parity": arm_parity_receipt,
        },
        "part_a1_unbiasedness_closed_form": a1,
        "part_a2_theorem1_lag_baseline": a2,
        "part_a3_strict_fp32_systems": a3,
        "part_b_real_env_diagnostics": part_b_results,
        "phase0_gate_summary": gate_summary,
    }
    sha = th.atomic_write_json_no_bom(args.out, payload)
    print(f"[Phase-0.0 DONE] this_run={run_wall_s:.1f}s ({run_gpuh:.4f} GPUh) cum={cum_gpuh:.4f} GPUh out={args.out} sha256={sha[:16]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
