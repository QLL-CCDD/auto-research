"""Fixed MPC-CEM Planners (Goal-CEM & Frozen-Rep Reward-CEM) and Mechanism Probes for AR108-01.

Implements ALL P0 external-review evaluation & diagnostic mandates:
  1. Suite 1 (Distracting Control Suite): World model frozen after reward-free training ->
     fit identical lightweight offline reward readout MLP r_hat(z_t, a_t) -> run Reward-CEM
     reporting standard DMControl 0-1000 Episode Return (+ reacher-hard Goal-CEM SR).
  2. Suite 2 (OGBench Visual Manipulation): cross-contact k-step reachable subgoal Goal-CEM SR.
  3. Zero-extra-compute internal probes on EVERY eval:
     - Action-Echoing R^2: R^2_arm vs R^2_dorm_cube
     - Subspace Variance Monopoly: Var(z_arm) vs Var(z_cube) and ratio Var(z_arm)/Var(z_cube)
     - Sigma_err eigenvalue spectrum vs eps (min/median/max over eps, frac below eps)
     - Multi-step prediction R^2 (pred_r2_h4) & distractor R^2_dist + ANOVA hijack_ratio
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import r2_score

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from experiments.common import tier1_harness as th  # noqa: F401 - shared harness contract

from distractors import DAVISVideoBank, composite_background
from envs_and_data import BaseVisualEnv, EpisodeRecord, EvalSubgoal
from models import WorldModelArm


def _obs_to_tensor(obs_uint8: np.ndarray, device: torch.device) -> torch.Tensor:
    arr = np.asarray(obs_uint8, dtype=np.float32) / 255.0
    if arr.ndim == 3:
        arr = np.transpose(arr, (2, 0, 1))
    elif arr.ndim == 4:
        arr = np.transpose(arr, (0, 3, 1, 2))
    else:
        raise ValueError(f"Unsupported shape: {arr.shape}")
    return torch.from_numpy(np.ascontiguousarray(arr)).to(device=device, dtype=torch.float32)


@torch.no_grad()
def encode_episodes(
    model: WorldModelArm,
    episodes: List[EpisodeRecord],
    device: torch.device,
    batch_size: int = 256,
) -> List[np.ndarray]:
    model.eval()
    zs: List[np.ndarray] = []
    for ep in episodes:
        T = ep.obs.shape[0]
        chunks = []
        for i in range(0, T, batch_size):
            x = _obs_to_tensor(ep.obs[i : i + batch_size], device)
            chunks.append(model.encoder(x).cpu().numpy().astype(np.float32))
        zs.append(np.concatenate(chunks, axis=0))
    return zs


def _fit_eval_ridge_r2(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    alpha: float = 1.0,
) -> float:
    if len(X_train) < 20 or len(X_test) < 10:
        return float("nan")
    std = Y_test.std(axis=0)
    keep = std > 0.01
    if not np.any(keep):
        return float("nan")
    # Standardize latent features so RidgeCV regularization is strictly scale-invariant across arms
    mu_x = X_train.mean(axis=0, keepdims=True)
    sd_x = X_train.std(axis=0, keepdims=True) + 1e-6
    X_tr_n = (X_train - mu_x) / sd_x
    X_te_n = (X_test - mu_x) / sd_x
    reg = RidgeCV(alphas=(1.0, 10.0, 100.0, 500.0))
    reg.fit(X_tr_n, Y_train[:, keep])
    pred = reg.predict(X_te_n)
    val = float(r2_score(Y_test[:, keep], pred, multioutput="uniform_average"))
    return float(np.clip(val, -1.0, 1.0))


def _subspace_explained_variance(
    S_train: np.ndarray,
    Z_train: np.ndarray,
    S_test: np.ndarray,
    Z_test: np.ndarray,
    alpha: float = 1.0,
) -> float:
    """Measure latent variance Var(E[z | s]) explained by physical state factor s (arm vs cube)."""
    if len(S_train) < 20 or len(S_test) < 10:
        return float("nan")
    # Standardize state features so Ridge alpha is comparable across arm vs cube
    mu = S_train.mean(axis=0, keepdims=True)
    sd = S_train.std(axis=0, keepdims=True) + 1e-6
    X_tr = (S_train - mu) / sd
    X_te = (S_test - mu) / sd
    reg = Ridge(alpha=alpha)
    reg.fit(X_tr, Z_train)
    Z_hat = reg.predict(X_te)
    return float(np.sum(np.var(Z_hat, axis=0, ddof=1)))


@torch.no_grad()
def compute_mechanism_probes(
    model: WorldModelArm,
    probe_train_eps: List[EpisodeRecord],
    probe_test_eps: List[EpisodeRecord],
    anova_grid: np.ndarray,
    device: torch.device,
) -> Dict[str, float]:
    """Full Action-Echoing, Subspace Variance Monopoly, Sigma_err/eps, and Distractor ANOVA diagnostics."""
    model.eval()
    z_tr_list = encode_episodes(model, probe_train_eps, device)
    z_te_list = encode_episodes(model, probe_test_eps, device)

    Z_tr = np.concatenate(z_tr_list, axis=0)
    Z_te = np.concatenate(z_te_list, axis=0)
    arm_tr = np.concatenate([e.arm_state for e in probe_train_eps], axis=0)
    arm_te = np.concatenate([e.arm_state for e in probe_test_eps], axis=0)
    obj_tr = np.concatenate([e.obj_state for e in probe_train_eps], axis=0)
    obj_te = np.concatenate([e.obj_state for e in probe_test_eps], axis=0)
    bg_tr = np.concatenate([e.bg_feat for e in probe_train_eps], axis=0)
    bg_te = np.concatenate([e.bg_feat for e in probe_test_eps], axis=0)
    dorm_tr = np.concatenate([e.dormant_mask for e in probe_train_eps], axis=0)
    dorm_te = np.concatenate([e.dormant_mask for e in probe_test_eps], axis=0)
    cont_tr = np.concatenate([e.contact_mask for e in probe_train_eps], axis=0)
    cont_te = np.concatenate([e.contact_mask for e in probe_test_eps], axis=0)

    r2_arm = _fit_eval_ridge_r2(Z_tr, arm_tr, Z_te, arm_te)
    r2_all_obj = _fit_eval_ridge_r2(Z_tr, obj_tr, Z_te, obj_te)
    r2_dorm_obj = _fit_eval_ridge_r2(Z_tr[dorm_tr], obj_tr[dorm_tr], Z_te[dorm_te], obj_te[dorm_te])
    r2_contact_obj = _fit_eval_ridge_r2(Z_tr[cont_tr], obj_tr[cont_tr], Z_te[cont_te], obj_te[cont_te])
    r2_dist = _fit_eval_ridge_r2(Z_tr, bg_tr, Z_te, bg_te)

    # P0 External-Review Probe #1: Var(z_arm) vs Var(z_cube) (checks O(1/sqrt(eps)) monopoly!)
    var_z_arm = _subspace_explained_variance(arm_tr, Z_tr, arm_te, Z_te)
    var_z_cube = _subspace_explained_variance(obj_tr, Z_tr, obj_te, Z_te)
    arm_to_cube_var_ratio = float(var_z_arm / (var_z_cube + 1e-12)) if np.isfinite(var_z_cube) else float("nan")

    # Exact 2D Counterfactual ANOVA: (S, K, 64, 64, 3)
    S, K = anova_grid.shape[:2]
    flat_imgs = anova_grid.reshape(S * K, 64, 64, 3)
    z_grid_chunks = []
    for i in range(0, S * K, 256):
        x = _obs_to_tensor(flat_imgs[i : i + 256], device)
        z_grid_chunks.append(model.encoder(x).cpu().numpy().astype(np.float32))
    Z_grid = np.concatenate(z_grid_chunks, axis=0).reshape(S, K, -1)

    var_dist = float(np.mean(np.sum(np.var(Z_grid, axis=1, ddof=1), axis=-1)))
    var_ego = float(np.mean(np.sum(np.var(Z_grid, axis=0, ddof=1), axis=-1)))
    hijack_ratio = float(var_dist / (var_ego + 1e-12))

    # Effective rank of test latents
    Z_c = Z_te - Z_te.mean(axis=0, keepdims=True)
    cov_z = (Z_c.T @ Z_c) / max(1, len(Z_c) - 1)
    evals_z = np.maximum(np.linalg.eigvalsh(cov_z), 0.0)
    p = evals_z / (evals_z.sum() + 1e-12)
    p = p[p > 1e-12]
    eff_rank = float(np.exp(-np.sum(p * np.log(p)))) if len(p) > 0 else 0.0

    # P0 External-Review Probe #2: Sigma_err eigenvalues vs eps + prediction R^2 (guards against InnovCov abuse!)
    k = model.hist_len
    h_eval = min(4, model.max_h)
    z_var_total = float(np.mean(np.sum((Z_te - Z_te.mean(axis=0, keepdims=True)) ** 2, axis=-1))) + 1e-8
    err_vecs_all, err_all, err_contact = [], [], []
    for ep, z_ep in zip(probe_test_eps, z_te_list):
        T = len(z_ep)
        if T <= k + h_eval:
            continue
        hist_b, act_b, tgt_b, is_cont = [], [], [], []
        for t in range(k - 1, T - h_eval):
            hist_b.append(z_ep[t - k + 1 : t + 1])
            act_b.append(ep.actions[t : t + h_eval])
            tgt_b.append(z_ep[t + h_eval])
            is_cont.append(bool(np.any(ep.contact_mask[t : t + h_eval + 1])))
        hz = torch.from_numpy(np.asarray(hist_b, dtype=np.float32)).to(device)
        ac = torch.from_numpy(np.asarray(act_b, dtype=np.float32)).to(device)
        tg = torch.from_numpy(np.asarray(tgt_b, dtype=np.float32)).to(device)
        pred_seq = model.rollout_predict(hz, ac, detach_auto=True)
        diff = (tg - pred_seq[:, h_eval - 1, :]).cpu().numpy()
        err_vecs_all.append(diff)
        sq_err = np.sum(diff ** 2, axis=-1) / z_var_total
        err_all.append(sq_err)
        c_mask = np.asarray(is_cont, dtype=bool)
        if np.any(c_mask):
            err_contact.append(sq_err[c_mask])

    pred_nmse_all = float(np.mean(np.concatenate(err_all))) if err_all else float("nan")
    pred_r2_h4 = float(1.0 - pred_nmse_all) if np.isfinite(pred_nmse_all) else float("nan")
    pred_nmse_contact = float(np.mean(np.concatenate(err_contact))) if err_contact else float("nan")

    if err_vecs_all:
        E_all = np.concatenate(err_vecs_all, axis=0)
        E_c = E_all - E_all.mean(axis=0, keepdims=True)
        cov_err = (E_c.T @ E_c) / max(1, len(E_c) - 1)
        eigs_err = np.maximum(np.linalg.eigvalsh(cov_err), 0.0)
        ratio_eps = eigs_err / max(1e-8, float(model.cmi_eps))
        eig_min_eps = float(np.min(ratio_eps))
        eig_med_eps = float(np.median(ratio_eps))
        eig_max_eps = float(np.max(ratio_eps))
        frac_below_eps = float(np.mean(ratio_eps < 1.0))
    else:
        eig_min_eps = eig_med_eps = eig_max_eps = frac_below_eps = float("nan")

    action_echoing_gap = float(r2_arm - r2_dorm_obj) if (np.isfinite(r2_arm) and np.isfinite(r2_dorm_obj)) else float("nan")

    return {
        "r2_arm": r2_arm,
        "r2_dorm_cube": r2_dorm_obj,
        "r2_all_cube": r2_all_obj,
        "r2_contact_cube": r2_contact_obj,
        "r2_dist": r2_dist,
        "var_z_arm": var_z_arm,
        "var_z_cube": var_z_cube,
        "arm_to_cube_var_ratio": arm_to_cube_var_ratio,
        "var_dist": var_dist,
        "var_ego": var_ego,
        "hijack_ratio": hijack_ratio,
        "action_echoing_gap": action_echoing_gap,
        "latent_eff_rank": eff_rank,
        "pred_r2_h4": pred_r2_h4,
        "pred_nmse_h4": pred_nmse_all,
        "collision_pred_nmse_h4": pred_nmse_contact,
        "sigma_err_eig_min_over_eps": eig_min_eps,
        "sigma_err_eig_med_over_eps": eig_med_eps,
        "sigma_err_eig_max_over_eps": eig_max_eps,
        "sigma_err_frac_below_eps": frac_below_eps,
        "dormant_frame_frac": float(dorm_te.mean()),
    }


class FrozenRewardHead(nn.Module):
    """Identical lightweight offline reward readout r_hat(z_{t-k:t}, a_t) fitted on frozen WM latents."""

    def __init__(self, latent_dim: int, hist_len: int, action_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim * hist_len + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, hist_z_flat: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([hist_z_flat, a], dim=-1)).squeeze(-1)


def train_frozen_reward_head(
    model: WorldModelArm,
    train_episodes: List[EpisodeRecord],
    device: torch.device,
    seed: int,
    steps: int = 800,
    batch_size: int = 256,
) -> Tuple[FrozenRewardHead, float]:
    """Freeze WM completely, fit offline reward head r_hat(z_{t-k:t}, a_t) -> r_t in strict FP32."""
    model.eval()
    k = model.hist_len
    z_list = encode_episodes(model, train_episodes, device)
    H_list, A_list, R_list = [], [], []
    for z_ep, ep in zip(z_list, train_episodes):
        T = len(z_ep)
        for t in range(T - 1):
            idxs = [max(0, t - (k - 1 - j)) for j in range(k)]
            H_list.append(z_ep[idxs].reshape(-1))
            A_list.append(ep.actions[t])
            R_list.append(ep.rewards[t])

    H_all = np.asarray(H_list, dtype=np.float32)
    A_all = np.asarray(A_list, dtype=np.float32)
    R_all = np.asarray(R_list, dtype=np.float32)

    H_t = torch.from_numpy(H_all).to(device=device, dtype=torch.float32)
    A_t = torch.from_numpy(A_all).to(device=device, dtype=torch.float32)
    R_t = torch.from_numpy(R_all).to(device=device, dtype=torch.float32)

    z_mu = H_t.mean(dim=0, keepdim=True)
    z_sd = H_t.std(dim=0, keepdim=True) + 1e-4

    g = torch.Generator(device=device)
    g.manual_seed(int(seed) + 8888)
    head = FrozenRewardHead(model.latent_dim, k, model.action_dim).to(device=device, dtype=torch.float32)
    head.register_buffer("z_mu", z_mu)
    head.register_buffer("z_sd", z_sd)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)

    N = H_t.shape[0]
    head.train()
    for _ in range(steps):
        idx = torch.randint(0, N, (batch_size,), generator=g, device=device)
        h_norm = (H_t[idx] - z_mu) / z_sd
        pred_r = head(h_norm, A_t[idx])
        loss = F.mse_loss(pred_r, R_t[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    head.eval()
    with torch.no_grad():
        pred_all = head((H_t - z_mu) / z_sd, A_t).cpu().numpy()
        rew_r2 = float(r2_score(R_all, pred_all)) if float(np.std(R_all)) > 1e-6 else float("nan")
    return head, rew_r2


@torch.no_grad()
def plan_reward_cem(
    model: WorldModelArm,
    reward_head: FrozenRewardHead,
    init_hist_z: torch.Tensor,
    plan_horizon: int = 10,
    num_samples: int = 256,
    num_elites: int = 32,
    num_iters: int = 5,
) -> np.ndarray:
    model.eval()
    reward_head.eval()
    device = init_hist_z.device
    A = model.action_dim
    D = model.latent_dim
    k = model.hist_len
    lim = model.action_limit

    mean = torch.zeros((plan_horizon, A), device=device, dtype=torch.float32)
    std = torch.full((plan_horizon, A), 0.75 * lim, device=device, dtype=torch.float32)
    hz = init_hist_z.unsqueeze(0).expand(num_samples, -1, -1).contiguous()

    for _ in range(num_iters):
        eps = torch.randn((num_samples, plan_horizon, A), device=device, dtype=torch.float32)
        acts = torch.clamp(mean.unsqueeze(0) + std.unsqueeze(0) * eps, -lim, lim)
        preds = model.rollout_predict(hz, acts, detach_auto=True)  # (N, H, D)
        # Build sliding k-frame latent histories for each planned step t=0..H-1
        full_z = torch.cat([hz, preds[:, :-1, :]], dim=1)  # (N, k + H - 1, D)
        hist_windows = torch.stack([full_z[:, h : h + k, :].reshape(num_samples, k * D) for h in range(plan_horizon)], dim=1)
        h_norm = (hist_windows - reward_head.z_mu.unsqueeze(0)) / reward_head.z_sd.unsqueeze(0)
        rews = reward_head(h_norm.reshape(-1, k * D), acts.reshape(-1, A)).reshape(num_samples, plan_horizon)
        ret = rews.sum(dim=-1)

        elite_idx = torch.topk(ret, k=num_elites, largest=True).indices
        elites = acts[elite_idx]
        mean = 0.2 * mean + 0.8 * elites.mean(dim=0)
        std = torch.clamp(0.2 * std + 0.8 * elites.std(dim=0), min=0.08 * lim, max=lim)

    return mean.cpu().numpy().astype(np.float32)


@torch.no_grad()
def evaluate_reward_cem(
    model: WorldModelArm,
    reward_head: FrozenRewardHead,
    env: BaseVisualEnv,
    davis_bank: Optional[DAVISVideoBank],
    regime: str,
    device: torch.device,
    num_episodes: int = 8,
    seed: int = 101,
    plan_horizon: int = 10,
    replan_every: int = 2,
) -> Dict[str, float]:
    """Evaluate frozen-rep Reward-CEM on standard 1000-physics-step DMControl episodes (0-1000 Return)."""
    model.eval()
    k = model.hist_len
    returns_1000: List[float] = []
    rng_ep = np.random.default_rng(int(seed) + 55555)

    for ep_i in range(num_episodes):
        ep_seed = int(seed * 10000 + 88000 + ep_i * 29)
        env.reset_with_seed(ep_seed)
        ep_bg = (
            {"regime": "clean", "split": "eval", "vid_idx": 0, "n_vids": 1}
            if (regime == "clean" or davis_bank is None)
            else davis_bank.sample_episode_state(regime=regime, split="eval", rng=rng_ep)
        )
        rng_step = np.random.default_rng(ep_seed + 13)

        rgb0, mask0 = env.render_rgb_and_bgmask()
        bg0 = None if (regime == "clean" or davis_bank is None) else davis_bank.render_background(ep_bg, step=0, rng=rng_step)[0]
        obs0 = composite_background(rgb0, mask0, bg0)
        z0 = model.encoder(_obs_to_tensor(obs0, device).unsqueeze(0)).squeeze(0)
        hist = [z0 for _ in range(k)]

        ep_ret = 0.0
        t = 0
        max_steps = env.max_steps
        while t < max_steps:
            rem = min(plan_horizon, max_steps - t)
            plan = plan_reward_cem(model, reward_head, torch.stack(hist[-k:], dim=0), plan_horizon=rem)
            steps_exec = min(replan_every, max_steps - t)
            for j in range(steps_exec):
                r = env.step_action(plan[j])
                ep_ret += float(r)
                t += 1
                if t >= max_steps:
                    break
                rgb_t, mask_t = env.render_rgb_and_bgmask()
                bg_t = None if (regime == "clean" or davis_bank is None) else davis_bank.render_background(ep_bg, step=t, rng=rng_step)[0]
                obs_t = composite_background(rgb_t, mask_t, bg_t)
                z_t = model.encoder(_obs_to_tensor(obs_t, device).unsqueeze(0)).squeeze(0)
                hist.append(z_t)

        returns_1000.append(ep_ret)

    mean_ret = float(np.mean(returns_1000))
    return {
        "reward_cem_return_1000": mean_ret,
        "cem_sr_pct": float(mean_ret / 10.0),  # Normalized 0-100 scale matching 0-1000 DMControl return
        "n_episodes": int(num_episodes),
    }


@torch.no_grad()
def plan_cem_actions(
    model: WorldModelArm,
    init_hist_z: torch.Tensor,
    z_goal: torch.Tensor,
    plan_horizon: int,
    num_samples: int = 512,
    num_elites: int = 48,
    num_iters: int = 8,
) -> np.ndarray:
    model.eval()
    device = init_hist_z.device
    A = model.action_dim
    lim = model.action_limit

    mean = torch.zeros((plan_horizon, A), device=device, dtype=torch.float32)
    std = torch.full((plan_horizon, A), 0.85 * lim, device=device, dtype=torch.float32)
    hz = init_hist_z.unsqueeze(0).expand(num_samples, -1, -1).contiguous()
    zg = z_goal.view(1, 1, -1)

    for it in range(num_iters):
        # Smooth colored-noise proposals (AR(1) rho=0.65) so CEM explores coherent trajectories, identical across all arms
        raw_eps = torch.randn((num_samples, plan_horizon, A), device=device, dtype=torch.float32)
        if it == 0 and plan_horizon > 1:
            rho = 0.65
            scale = (1.0 - rho * rho) ** 0.5
            eps = torch.empty_like(raw_eps)
            eps[:, 0, :] = raw_eps[:, 0, :]
            for h in range(1, plan_horizon):
                eps[:, h, :] = rho * eps[:, h - 1, :] + scale * raw_eps[:, h, :]
        else:
            eps = raw_eps
        acts = torch.clamp(mean.unsqueeze(0) + std.unsqueeze(0) * eps, -lim, lim)
        preds = model.rollout_predict(hz, acts, detach_auto=True)
        term_cost = ((preds[:, -1, :] - z_goal.view(1, -1)) ** 2).sum(dim=-1)
        path_cost = ((preds - zg) ** 2).sum(dim=-1).mean(dim=-1)
        cost = term_cost + 0.15 * path_cost

        elite_idx = torch.topk(cost, k=num_elites, largest=False).indices
        elites = acts[elite_idx]
        mean = 0.15 * mean + 0.85 * elites.mean(dim=0)
        std = torch.clamp(0.15 * std + 0.85 * elites.std(dim=0), min=0.06 * lim, max=lim)

    return mean.cpu().numpy().astype(np.float32)


@torch.no_grad()
def evaluate_cem_planning(
    model: WorldModelArm,
    env: BaseVisualEnv,
    davis_bank: Optional[DAVISVideoBank],
    subgoals: List[EvalSubgoal],
    device: torch.device,
    plan_horizon: int = 12,
    replan_every: int = 4,
    max_steps: int = 24,
    use_cross_bg_goal: bool = False,
) -> Dict[str, float]:
    """Evaluate fixed MPC Goal-CEM on held-out cross-contact k-step reachable subgoals."""
    model.eval()
    k = model.hist_len
    successes: List[float] = []
    final_errors: List[float] = []

    for sg in subgoals:
        env.set_physics_state(sg.init_qpos, sg.init_qvel)
        rng = np.random.default_rng(int(sg.eval_seed) + 4242)
        goal_img = sg.goal_obs_cross_bg if use_cross_bg_goal else sg.goal_obs
        z_goal = model.encoder(_obs_to_tensor(goal_img, device).unsqueeze(0)).squeeze(0)

        rgb0, mask0 = env.render_rgb_and_bgmask()
        bg0 = None if (sg.ep_bg_state.get("regime") == "clean" or davis_bank is None) else davis_bank.render_background(sg.ep_bg_state, step=0, rng=rng)[0]
        obs0 = composite_background(rgb0, mask0, bg0)
        z0 = model.encoder(_obs_to_tensor(obs0, device).unsqueeze(0)).squeeze(0)
        hist = [z0 for _ in range(k)]

        t = 0
        achieved = False
        best_err = float("inf")
        while t < max_steps:
            rem = min(plan_horizon, max_steps - t)
            plan = plan_cem_actions(model, torch.stack(hist[-k:], dim=0), z_goal, plan_horizon=rem)
            steps_to_exec = min(replan_every, max_steps - t)
            for j in range(steps_to_exec):
                env.step_action(plan[j])
                t += 1
                rgb_t, mask_t = env.render_rgb_and_bgmask()
                bg_t = None if (sg.ep_bg_state.get("regime") == "clean" or davis_bank is None) else davis_bank.render_background(sg.ep_bg_state, step=t, rng=rng)[0]
                obs_t = composite_background(rgb_t, mask_t, bg_t)
                z_t = model.encoder(_obs_to_tensor(obs_t, device).unsqueeze(0)).squeeze(0)
                hist.append(z_t)

                cur_arm, cur_obj = env.get_arm_and_obj_state()
                ok, err = env.evaluate_goal_success(
                    cur_arm, cur_obj, sg.init_arm_state, sg.init_obj_state, sg.goal_arm_state, sg.goal_obj_state
                )
                best_err = min(best_err, err)
                if ok:
                    achieved = True
                    break
            if achieved:
                break

        cur_arm, cur_obj = env.get_arm_and_obj_state()
        ok_end, err_end = env.evaluate_goal_success(
            cur_arm, cur_obj, sg.init_arm_state, sg.init_obj_state, sg.goal_arm_state, sg.goal_obj_state
        )
        successes.append(1.0 if (achieved or ok_end) else 0.0)
        final_errors.append(min(best_err, err_end))

    return {
        "cem_sr_pct": float(100.0 * np.mean(successes)),
        "cem_mean_err": float(np.mean(final_errors)),
        "n_subgoals": int(len(subgoals)),
    }
