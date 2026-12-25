#!/usr/bin/env python3
"""AR108-02 (MarkovFlow-WM) Stage-0a & Stage-0b Strict-FP32 Single-GPU Runner.

Implements all original contract requirements + external review surgical patches:
  - Strict torch.float32 + allow_tf32=False on ONE physical GPU across all arms (G12)
  - Strictly OGBench Visual Manipulation ONLY (cube-single-play, 64x64 RGB, Clean + Textured-Table)
  - Shared Conv-Flow Invertible Backbone (NO Conv vs Transformer confounding; NO shallow Level-1 split)
  - Stage-0a (5 primary arms + 2 zero-retrain Veto1d scorers + Veto1e LeWM+PixRecon):
      1. NFWM_PureNLL (flat full-dim Conv-Flow, pure cond NLL, lambda_inv=0)
         + Veto1d_NFWM_PureNLL_CondNLL (0-retrain, 100% scale-invariant -log p_phi scoring)
         + Veto1d_NFWM_PureNLL_VarWeightedL2 (0-retrain, cross-candidate variance-weighted L2)
      2. NFWM_Full_InvDyn (flat full-dim Conv-Flow + tuned lambda_inv * L_inv)
      3. Veto1_NFWM_Anchored_NoSplit (flat full-dim Conv-Flow + exact t=0 N(0,I_D) anchor, no split)
      4. LeWM_SIGReg (64D non-invertible JEPA + Epps-Pulley SIGReg)
      5. Veto1e_LeWM_PixRecon (64D LeWM_SIGReg + lightweight pixel recon decoder, zero InvDyn)
      6. Veto1_AE_Flow (Compact 64D AE-WM / Dreamer-style pixel recon + 64D conditional Gaussian dynamics, zero InvDyn)
  - Stage-0b (3 deep-split multi-scale invertible flow arms, all lambda_inv=0 pure exact MLE):
      7. Ours_MarkovFlow_Strict (deep 8x8 split r=64 + compact p_phi + autonomous action-free p_psi + t=0 anchor)
      8. Veto1_StaticPrior_SplitFlow (identical architecture, static i.i.d. N(0,I) prior on z^n)
      9. Abl_WeakCoupled_p_psi (Action-Conditioned VideoFlow: p_psi(..., low-rank sg(z_{t+1}^d)))
  - Pre-launch assertions: assert_zero_t0_leakage(atol=1e-6) + 5-key assert_arm_parity
  - Separate Cube vs Arm RidgeCV linear probe R^2 on held-out trajectories (primary gate: R^2_cube(z^d)-R^2_cube(z^n)>=0.30)
  - Exact invertibility reconstruction error ||x - f^{-1}(f(x))||_2 (<1e-4) + counterfactual latent swap MSE
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

_HERE = Path(__file__).resolve().parent
for _cand in [_HERE, _HERE.parent / "common"]:
    if (_cand / "tier1_harness.py").exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

import tier1_harness as th  # noqa: E402
from env_ogbench_visual import (  # noqa: E402
    OGBenchVisualCubeEnv,
    collect_paired_dataset_and_eval_bank,
    verify_clean_vs_textured_zero_physics_leakage,
)
from models_markovflow import (  # noqa: E402
    CompactLatentWM,
    FlatConvNFWM,
    IMG_D,
    MarkovFlowWM,
    gaussian_log_prob_sum,
)


def get_gpu_uuid() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        return out.splitlines()[0] if out else "unknown"
    except Exception:
        return "unknown"


def preprocess_images_uint8_to_float(
    imgs_uint8: np.ndarray,
    device: torch.device,
    dequantize: bool = False,
) -> torch.Tensor:
    """Identical observation noise protocol across ALL arms: 8-bit uniform dequantization into [-1, 1]."""
    x = torch.from_numpy(imgs_uint8).to(device=device, dtype=torch.float32)
    if x.ndim == 3:
        x = x.permute(2, 0, 1)
    elif x.ndim == 4:
        x = x.permute(0, 3, 1, 2)
    elif x.ndim == 5:
        x = x.permute(0, 1, 4, 2, 3)
    else:
        raise ValueError(f"Unexpected image ndim={x.ndim}")
    if dequantize:
        u = torch.rand_like(x)
        x = (x + u) / 256.0
    else:
        x = (x + 0.5) / 256.0
    return x * 2.0 - 1.0


class WindowDataset:
    """Indexes (T+1)-frame windows from play episodes without crossing episode boundaries."""

    def __init__(self, imgs_uint8: np.ndarray, actions: np.ndarray, window_t: int = 4):
        self.imgs = imgs_uint8  # (N_ep, L+1, 64, 64, 3)
        self.acts = actions     # (N_ep, L, act_dim)
        self.window_t = window_t
        n_ep, lp1 = imgs_uint8.shape[0], imgs_uint8.shape[1]
        max_start = lp1 - 1 - window_t
        self.index = [(e, s) for e in range(n_ep) for s in range(max_start + 1)]

    def __len__(self) -> int:
        return len(self.index)

    def sample_batch(self, batch_indices: np.ndarray, device: torch.device, dequantize: bool) -> tuple[torch.Tensor, torch.Tensor]:
        t = self.window_t
        x_list = []
        a_list = []
        for idx in batch_indices:
            e, s = self.index[int(idx)]
            x_list.append(self.imgs[e, s : s + t + 1])
            a_list.append(self.acts[e, s : s + t])
        x_np = np.stack(x_list, axis=0)
        a_np = np.stack(a_list, axis=0)
        x_t = preprocess_images_uint8_to_float(x_np, device=device, dequantize=dequantize)
        a_t = torch.from_numpy(a_np).to(device=device, dtype=torch.float32)
        return x_t, a_t


def build_model(arm_name: str, act_dim: int, lambda_inv: float = 2.0) -> nn.Module:
    if arm_name == "NFWM_PureNLL":
        return FlatConvNFWM(act_dim=act_dim, use_t0_anchor=False, lambda_inv=0.0)
    if arm_name == "NFWM_Full_InvDyn":
        return FlatConvNFWM(act_dim=act_dim, use_t0_anchor=False, lambda_inv=lambda_inv)
    if arm_name == "Veto1_NFWM_Anchored_NoSplit":
        return FlatConvNFWM(act_dim=act_dim, use_t0_anchor=True, lambda_inv=0.0)
    if arm_name == "LeWM_SIGReg":
        return CompactLatentWM(act_dim=act_dim, latent_dim=64, variant="lewm_sigreg")
    if arm_name == "Veto1e_LeWM_PixRecon":
        return CompactLatentWM(act_dim=act_dim, latent_dim=64, variant="lewm_pixrecon")
    if arm_name == "Veto1_AE_Flow":
        return CompactLatentWM(act_dim=act_dim, latent_dim=64, variant="ae_flow")
    if arm_name == "Ours_MarkovFlow_Strict":
        return MarkovFlowWM(act_dim=act_dim, zd_dim=64, mode="strict")
    if arm_name == "Veto1_StaticPrior_SplitFlow":
        return MarkovFlowWM(act_dim=act_dim, zd_dim=64, mode="static_prior")
    if arm_name == "Abl_WeakCoupled_p_psi":
        return MarkovFlowWM(act_dim=act_dim, zd_dim=64, mode="weak_coupled")
    raise ValueError(f"Unknown arm_name={arm_name}")


def train_model(
    model: nn.Module,
    train_ds: WindowDataset,
    val_ds: WindowDataset,
    device: torch.device,
    seed: int,
    epochs: int = 18,
    batch_size: int = 32,
    lr: float = 5e-4,
    max_steps_per_epoch: int = 240,
) -> dict[str, Any]:
    model.to(device)
    model.train()
    rng = np.random.RandomState(seed)

    # Data-dependent ActNorm initialization pass (1 batch, no grad step)
    init_idx = rng.choice(len(train_ds), size=min(batch_size, len(train_ds)), replace=False)
    x_init, a_init = train_ds.sample_batch(init_idx, device=device, dequantize=True)
    with torch.no_grad():
        _ = model.compute_loss(x_init, a_init)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    total_steps = epochs * min(max_steps_per_epoch, max(1, len(train_ds) // batch_size))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_steps, 1), eta_min=lr * 0.05)

    t0 = time.perf_counter()
    history: list[dict[str, float]] = []
    n_params = sum(p.numel() for p in model.parameters())

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(train_ds))
        n_batches = min(max_steps_per_epoch, max(1, len(train_ds) // batch_size))
        ep_losses = []
        ep_metrics_acc: dict[str, list[float]] = {}

        for bi in range(n_batches):
            b_idx = perm[bi * batch_size : (bi + 1) * batch_size]
            if len(b_idx) < 4:
                continue
            x_seq, a_seq = train_ds.sample_batch(b_idx, device=device, dequantize=True)
            optimizer.zero_grad(set_to_none=True)
            loss, m = model.compute_loss(x_seq, a_seq)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss detected at epoch={ep} batch={bi}: {loss.item()}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            scheduler.step()
            ep_losses.append(float(loss.item()))
            for k, v in m.items():
                ep_metrics_acc.setdefault(k, []).append(v)

        # Validation pass
        model.eval()
        val_losses = []
        with torch.no_grad():
            n_val_b = min(20, max(1, len(val_ds) // batch_size))
            for bi in range(n_val_b):
                b_idx = np.arange(bi * batch_size, min((bi + 1) * batch_size, len(val_ds)))
                if len(b_idx) < 2:
                    continue
                x_v, a_v = val_ds.sample_batch(b_idx, device=device, dequantize=False)
                vl, _ = model.compute_loss(x_v, a_v)
                val_losses.append(float(vl.item()))

        rec = {
            "epoch": ep,
            "train_loss": float(np.mean(ep_losses)),
            "val_loss": float(np.mean(val_losses)),
            **{k: float(np.mean(vs)) for k, vs in ep_metrics_acc.items()},
        }
        history.append(rec)
        if ep == 1 or ep == epochs or ep % max(1, epochs // 4) == 0:
            print(
                f"  [ep {ep:02d}/{epochs}] train={rec['train_loss']:.4f} val={rec['val_loss']:.4f} "
                + " ".join(f"{k}={v:.4f}" for k, v in rec.items() if k not in ("epoch", "train_loss", "val_loss")),
                flush=True,
            )

    train_wall_s = time.perf_counter() - t0
    return {
        "n_params": int(n_params),
        "epochs": int(epochs),
        "train_wall_s": float(train_wall_s),
        "initial_train_loss": history[0]["train_loss"],
        "final_train_loss": history[-1]["train_loss"],
        "initial_val_loss": history[0]["val_loss"],
        "final_val_loss": history[-1]["val_loss"],
        "final_metrics": history[-1],
        "history_tail": history[-3:],
    }


@torch.no_grad()
def cem_plan_action_chunk(
    model: nn.Module,
    z_curr: torch.Tensor,
    z_goal: torch.Tensor,
    act_dim: int,
    action_limit: float,
    horizon: int = 5,
    n_samples: int = 512,
    n_elites: int = 32,
    n_iters: int = 6,
    scoring: str = "l2",  # "l2" | "cond_nll" | "var_weighted_l2"
    gen: torch.Generator | None = None,
    ar_rho: float = 0.6,
) -> tuple[np.ndarray, float]:
    """Fixed-budget macro-step CEM planning (AR-1 smooth noise, all 5 DoFs free) with strict CUDA sync timing."""
    device = z_curr.device
    mean = torch.zeros(horizon, act_dim, device=device, dtype=torch.float32)
    std = torch.full((horizon, act_dim), 0.75, device=device, dtype=torch.float32)

    z_curr_rep = z_curr.expand(n_samples, *z_curr.shape[1:]).contiguous()
    z_goal_flat = z_goal.flatten(1)  # (1, D_plan)
    innov_scale = math.sqrt(max(1.0 - ar_rho * ar_rho, 1e-6))

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for _ in range(n_iters):
        raw = torch.randn((n_samples, horizon, act_dim), device=device, dtype=torch.float32, generator=gen)
        if ar_rho > 0.0 and horizon > 1:
            eps = torch.empty_like(raw)
            eps[:, 0, :] = raw[:, 0, :]
            for h in range(1, horizon):
                eps[:, h, :] = ar_rho * eps[:, h - 1, :] + innov_scale * raw[:, h, :]
        else:
            eps = raw
        acts = (mean.unsqueeze(0) + std.unsqueeze(0) * eps).clamp(-action_limit, action_limit)

        z = z_curr_rep
        mu = z
        log_std = None
        for h in range(horizon):
            mu, log_std = model.rollout_step(z, acts[:, h, :])
            z = mu

        mu_flat = mu.flatten(1)  # (N, D_plan)
        if scoring == "l2":
            costs = ((mu_flat - z_goal_flat) ** 2).sum(dim=1)
        elif scoring == "cond_nll":
            assert log_std is not None
            lp = gaussian_log_prob_sum(z_goal.expand_as(mu), mu, log_std)
            costs = -lp
        elif scoring == "var_weighted_l2":
            # Cross-candidate predicted variance weights: static dims have ~0 variance -> auto-zeroed!
            var_j = mu_flat.var(dim=0, unbiased=False)
            w_j = var_j / (var_j.sum() + 1e-8)
            costs = (w_j.unsqueeze(0) * (mu_flat - z_goal_flat) ** 2).sum(dim=1)
        else:
            raise ValueError(f"Unknown scoring={scoring}")

        elite_idx = torch.topk(costs, k=n_elites, largest=False).indices
        elites = acts[elite_idx]  # (K, H, A)
        mean = 0.25 * mean + 0.75 * elites.mean(dim=0)
        std = (0.25 * std + 0.75 * elites.std(dim=0, unbiased=False)).clamp(min=0.05, max=1.0)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return mean.cpu().numpy(), elapsed_ms


@torch.no_grad()
def evaluate_cem_planning(
    model: nn.Module,
    env: OGBenchVisualCubeEnv,
    eval_bank: list[dict[str, Any]],
    texture_mode: str,
    device: torch.device,
    seed: int,
    scoring: str = "l2",
    horizon: int = 12,
    n_samples: int = 256,
    n_elites: int = 32,
    n_iters: int = 5,
    replan_every: int = 4,
    max_steps: int = 24,
    success_tol_m: float = 0.04,
) -> dict[str, Any]:
    """Paired CRN receding-horizon CEM evaluation on 100% cross-contact cube displacement subgoals."""
    model.eval()
    img_key_goal = "goal_img_clean" if texture_mode == "clean" else "goal_img_textured"

    # Dedicated GPU timing warmup (3 calls) before measuring latency
    w_img = preprocess_images_uint8_to_float(eval_bank[0][img_key_goal], device=device, dequantize=False).unsqueeze(0)
    w_z = model.encode_plan(w_img)
    warm_gen = torch.Generator(device=device).manual_seed(seed + 999)
    for _ in range(3):
        cem_plan_action_chunk(model, w_z, w_z, env.action_dim, env.action_limit, horizon, n_samples, n_elites, n_iters, scoring, warm_gen)

    decision_ms_h5: list[float] = []
    ep_plan_ms_total: list[float] = []
    successes_4cm: list[bool] = []
    successes_35mm: list[bool] = []
    successes_5cm: list[bool] = []
    final_errs_cm: list[float] = []
    init_errs_cm: list[float] = []
    progress_list: list[float] = []

    for ep in eval_bank:
        env.set_qpos_qvel(ep["init_qpos"], ep["init_qvel"])
        goal_img_t = preprocess_images_uint8_to_float(ep[img_key_goal], device=device, dequantize=False).unsqueeze(0)
        z_goal = model.encode_plan(goal_img_t)

        gen = torch.Generator(device=device).manual_seed(seed * 10000 + ep["eval_id"])
        steps_taken = 0
        ep_ms = 0.0
        # Closed-loop receding-horizon MPC over exact max_steps=5 macro-steps (H_rem = max_steps - steps_taken)
        while steps_taken < max_steps:
            curr_img = env.render_mode(texture_mode)
            curr_t = preprocess_images_uint8_to_float(curr_img, device=device, dequantize=False).unsqueeze(0)
            z_curr = model.encode_plan(curr_t)
            h_rem = max(1, min(horizon, max_steps - steps_taken))
            plan, ms = cem_plan_action_chunk(
                model=model,
                z_curr=z_curr,
                z_goal=z_goal,
                act_dim=env.action_dim,
                action_limit=env.action_limit,
                horizon=h_rem,
                n_samples=n_samples,
                n_elites=n_elites,
                n_iters=n_iters,
                scoring=scoring,
                gen=gen,
            )
            ep_ms += ms
            if h_rem == horizon:
                decision_ms_h5.append(ms)
            for s in range(min(replan_every, max_steps - steps_taken)):
                env.step(plan[s], render=False)
                steps_taken += 1

        ep_plan_ms_total.append(ep_ms)
        _, final_cube = env.get_physical_state()
        init_err = float(np.linalg.norm(ep["init_cube_pos"] - ep["goal_cube_pos"]))
        final_err = float(np.linalg.norm(final_cube - ep["goal_cube_pos"]))
        prog = (init_err - final_err) / max(init_err, 1e-6)

        init_errs_cm.append(init_err * 100.0)
        final_errs_cm.append(final_err * 100.0)
        progress_list.append(float(prog))
        successes_4cm.append(bool(final_err < success_tol_m))
        successes_35mm.append(bool(final_err < 0.035))
        successes_5cm.append(bool(final_err < 0.05))

    mean_ms = float(np.mean(decision_ms_h5))
    states_per_decision = float(n_samples * horizon * n_iters)
    return {
        "scoring": scoring,
        "n_eval": len(eval_bank),
        "max_steps": int(max_steps),
        "sr_35mm_pct": float(100.0 * np.mean(successes_35mm)),
        "sr_4cm_pct": float(100.0 * np.mean(successes_4cm)),
        "sr_5cm_pct": float(100.0 * np.mean(successes_5cm)),
        "mean_init_cube_err_cm": float(np.mean(init_errs_cm)),
        "mean_final_cube_err_cm": float(np.mean(final_errs_cm)),
        "mean_cube_progress": float(np.mean(progress_list)),
        "decision_ms_mean": mean_ms,
        "decision_ms_median": float(np.median(decision_ms_h5)),
        "decision_ms_p95": float(np.percentile(decision_ms_h5, 95)),
        "ep_total_plan_ms_mean": float(np.mean(ep_plan_ms_total)),
        "rollout_states_per_sec": float(states_per_decision / max(mean_ms / 1000.0, 1e-9)),
        "per_ep_success_4cm": successes_4cm,
    }


def _fit_eval_ridge(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, y_te: np.ndarray) -> float:
    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_tr)
    x_te_s = scaler.transform(x_te)
    # Use logspace grid suitable for both 64D and 12,224D features
    alphas = np.logspace(-2, 6, 17)
    reg = RidgeCV(alphas=alphas)
    reg.fit(x_tr_s, y_tr)
    pred = reg.predict(x_te_s)
    return float(r2_score(y_te, pred, multioutput="uniform_average"))


@torch.no_grad()
def evaluate_probes_and_invertibility(
    model: nn.Module,
    probe_data: dict[str, np.ndarray],
    texture_mode: str,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate separate Cube vs Arm linear probe R^2 (disjoint train/test episodes) + exact invertibility error."""
    model.eval()
    imgs = probe_data["imgs_clean"] if texture_mode == "clean" else probe_data["imgs_textured"]
    arms = probe_data["arm_states"]   # (N_ep, L+1, D_arm)
    cubes = probe_data["cube_states"] # (N_ep, L+1, 3)

    n_ep, lp1 = imgs.shape[0], imgs.shape[1]
    split_ep = max(2, int(n_ep * 0.65))
    # Subsample every 2nd step for fast, clean RidgeCV on 12,224D z^n without memory blowup
    step_slice = slice(0, lp1, 2)

    def _extract(ep_slice: slice) -> dict[str, np.ndarray]:
        x_np = imgs[ep_slice, step_slice].reshape(-1, imgs.shape[2], imgs.shape[3], 3)
        y_arm = arms[ep_slice, step_slice].reshape(-1, arms.shape[-1])
        y_cube = cubes[ep_slice, step_slice].reshape(-1, cubes.shape[-1])
        zd_list, zn_list, zfull_list = [], [], []
        bs = 64
        for i in range(0, len(x_np), bs):
            xb = preprocess_images_uint8_to_float(x_np[i : i + bs], device=device, dequantize=False)
            if isinstance(model, MarkovFlowWM):
                zd, zng, zns, _ = model.encode_split(xb)
                zn = torch.cat([zng, zns.flatten(1)], dim=1)
                zd_list.append(zd.cpu().numpy())
                zn_list.append(zn.cpu().numpy())
            elif isinstance(model, FlatConvNFWM):
                zf, _ = model.encode(xb)
                zfull_list.append(zf.flatten(1).cpu().numpy())
            else:
                zf = model.encode_plan(xb)
                zfull_list.append(zf.cpu().numpy())
        out = {"y_arm": y_arm, "y_cube": y_cube}
        if zd_list:
            out["zd"] = np.concatenate(zd_list, axis=0)
            out["zn"] = np.concatenate(zn_list, axis=0)
        else:
            out["z_full"] = np.concatenate(zfull_list, axis=0)
        return out

    tr = _extract(slice(0, split_ep))
    te = _extract(slice(split_ep, n_ep))

    res: dict[str, Any] = {
        "n_probe_train": int(len(tr["y_cube"])),
        "n_probe_test": int(len(te["y_cube"])),
    }

    if isinstance(model, MarkovFlowWM):
        r2_cube_zd = _fit_eval_ridge(tr["zd"], tr["y_cube"], te["zd"], te["y_cube"])
        r2_cube_zn = _fit_eval_ridge(tr["zn"], tr["y_cube"], te["zn"], te["y_cube"])
        r2_arm_zd = _fit_eval_ridge(tr["zd"], tr["y_arm"], te["zd"], te["y_arm"])
        r2_arm_zn = _fit_eval_ridge(tr["zn"], tr["y_arm"], te["zn"], te["y_arm"])
        y_all_tr = np.concatenate([tr["y_cube"], tr["y_arm"]], axis=1)
        y_all_te = np.concatenate([te["y_cube"], te["y_arm"]], axis=1)
        r2_all_zd = _fit_eval_ridge(tr["zd"], y_all_tr, te["zd"], y_all_te)
        r2_all_zn = _fit_eval_ridge(tr["zn"], y_all_tr, te["zn"], y_all_te)
        res.update(
            {
                "R2_cube_zd": r2_cube_zd,
                "R2_cube_zn": r2_cube_zn,
                "R2_cube_gap": float(r2_cube_zd - r2_cube_zn),
                "R2_arm_zd": r2_arm_zd,
                "R2_arm_zn": r2_arm_zn,
                "R2_arm_gap": float(r2_arm_zd - r2_arm_zn),
                "R2_overall_zd": r2_all_zd,
                "R2_overall_zn": r2_all_zn,
                "R2_overall_gap": float(r2_all_zd - r2_all_zn),
            }
        )
    else:
        r2_cube_z = _fit_eval_ridge(tr["z_full"], tr["y_cube"], te["z_full"], te["y_cube"])
        r2_arm_z = _fit_eval_ridge(tr["z_full"], tr["y_arm"], te["z_full"], te["y_arm"])
        res.update({"R2_cube_z": r2_cube_z, "R2_arm_z": r2_arm_z})

    # Exact pixel invertibility & counterfactual latent swap diagnostic
    sample_x0 = preprocess_images_uint8_to_float(imgs[split_ep : split_ep + 8, 0], device=device, dequantize=False)
    sample_xk = preprocess_images_uint8_to_float(imgs[split_ep : split_ep + 8, min(20, lp1 - 1)], device=device, dequantize=False)

    if isinstance(model, MarkovFlowWM):
        zd0, zng0, zns0, _ = model.encode_split(sample_x0)
        x0_rec = model.decode_split(zd0, zng0, zns0)
        diff = x0_rec - sample_x0
        res["invertible"] = True
        res["recon_l2_norm_mean"] = float(diff.flatten(1).norm(dim=1).mean().item())
        res["recon_rmse"] = float(torch.sqrt((diff ** 2).mean()).item())
        res["recon_max_abs"] = float(diff.abs().max().item())

        # Counterfactual swap: decode f^{-1}(z_k^d, z_0^n) vs real x_k
        zdk, zngk, znsk, _ = model.encode_split(sample_xk)
        x_swap_zd = model.decode_split(zdk, zng0, zns0)
        x_swap_zn = model.decode_split(zd0, zngk, znsk)
        res["swap_zd_to_xk_mse"] = float(((x_swap_zd - sample_xk) ** 2).mean().item())
        res["swap_zn_to_xk_mse"] = float(((x_swap_zn - sample_xk) ** 2).mean().item())
        res["baseline_x0_to_xk_mse"] = float(((sample_x0 - sample_xk) ** 2).mean().item())
    elif isinstance(model, FlatConvNFWM):
        z0, _ = model.encode(sample_x0)
        x0_rec = model.decode(z0)
        diff = x0_rec - sample_x0
        res["invertible"] = True
        res["recon_l2_norm_mean"] = float(diff.flatten(1).norm(dim=1).mean().item())
        res["recon_rmse"] = float(torch.sqrt((diff ** 2).mean()).item())
        res["recon_max_abs"] = float(diff.abs().max().item())
    else:
        res["invertible"] = False
        if getattr(model, "decoder", None) is not None:
            z0 = model.encode_plan(sample_x0)
            x0_rec = model.decode(z0)
            diff = x0_rec - sample_x0
            res["recon_l2_norm_mean"] = float(diff.flatten(1).norm(dim=1).mean().item())
            res["recon_rmse"] = float(torch.sqrt((diff ** 2).mean()).item())
            res["recon_max_abs"] = float(diff.abs().max().item())
        else:
            res["recon_l2_norm_mean"] = None
            res["recon_rmse"] = None
            res["recon_max_abs"] = None

    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="AR108-02 MarkovFlow-WM Stage-0a/0b Strict-FP32 Runner")
    ap.add_argument("--stage", choices=("stage0a", "stage0b", "both"), default="both")
    ap.add_argument("--seeds", type=int, nargs="+", default=[101])
    ap.add_argument("--textures", choices=("clean", "textured"), nargs="+", default=["clean", "textured"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_steps_per_epoch", type=int, default=220)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lambda_inv", type=float, default=5.0)
    ap.add_argument("--n_train_eps", type=int, default=320)
    ap.add_argument("--n_eval", type=int, default=36)
    ap.add_argument("--cem_horizon", type=int, default=5)
    ap.add_argument("--cem_samples", type=int, default=512)
    ap.add_argument("--cem_iters", type=int, default=6)
    ap.add_argument("--out_dir", type=str, default="results_stage0")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "results.json"

    # Strict FP32 enforcement
    fp32_info = th.enforce_strict_fp32(seed=args.seeds[0], deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_uuid = get_gpu_uuid()
    print(f"[AR108-02] Device={device} GPU={gpu_uuid} FP32={fp32_info}", flush=True)

    # Disjoint probe vs holdout guard
    holdout_seeds = {303, 404, 505, 606, 707}
    if any(s in holdout_seeds for s in args.seeds):
        raise ValueError(f"G5 VIOLATION: Stage-0 cannot use holdout_seeds {holdout_seeds}!")

    stage0a_arms = [
        "LeWM_SIGReg",
        "Veto1e_LeWM_PixRecon",
        "Veto1_AE_Flow",
        "NFWM_PureNLL",
        "NFWM_Full_InvDyn",
        "Veto1_NFWM_Anchored_NoSplit",
    ]
    stage0b_arms = [
        "Ours_MarkovFlow_Strict",
        "Veto1_StaticPrior_SplitFlow",
        "Abl_WeakCoupled_p_psi",
    ]
    if args.stage == "stage0a":
        arms_to_run = stage0a_arms
    elif args.stage == "stage0b":
        arms_to_run = stage0b_arms
    else:
        arms_to_run = stage0a_arms + stage0b_arms

    # Build authentic OGBench Visual Manipulation env (strictly zero navigation!, macro action_repeat=3)
    env = OGBenchVisualCubeEnv(env_id="visual-cube-single-play-v0", img_size=64, action_repeat=3)
    t0_chk = verify_clean_vs_textured_zero_physics_leakage(env, seed=args.seeds[0])
    print(f"[Pre-Launch] t0_leakage_check={t0_chk}", flush=True)
    if t0_chk["clean_vs_textured_mean_pixel_abs_diff_255"] < 5.0:
        raise RuntimeError(f"Textured-Table did not visibly change rendered pixels: diff={t0_chk['clean_vs_textured_mean_pixel_abs_diff_255']}")

    # 5-key arm parity assertion across ALL arms
    max_eval_macro_steps = 5
    arm_configs = {
        a: {
            "action_dim": env.action_dim,
            "obs_dim": IMG_D,
            "max_steps": max_eval_macro_steps,
            "action_limit": env.action_limit,
            "control_hz": env.control_hz,
        }
        for a in (stage0a_arms + stage0b_arms)
    }
    parity_chk = th.assert_arm_parity(arm_configs)
    print(f"[Pre-Launch] arm_parity_check={parity_chk}", flush=True)

    # Collect or load paired play dataset & strictly cross-contact cube eval bank ONCE (shared across all arms!)
    cache_path = out_dir / "dataset_bundle_push_macro3_cache.pt"
    if cache_path.exists():
        print(f"[Data] Loading cached paired dataset bundle from {cache_path}", flush=True)
        bundle = torch.load(cache_path, weights_only=False)
    else:
        print("[Data] Collecting tabletop push macro-step (rep=3) paired OGBench cube-single-play Clean + Textured trajectories & cross-contact subgoals...", flush=True)
        t_data = time.perf_counter()
        bundle = collect_paired_dataset_and_eval_bank(
            env=env,
            n_train_eps=args.n_train_eps,
            n_val_eps=32,
            n_probe_eps=40,
            ep_len=25,
            n_eval_subgoals=args.n_eval,
            subgoal_k_macro=5,
            tau_cube_m=0.055,
            data_seed=2026,
        )
        # Verify oracle reachability & random floor on eval_bank
        gt_ok, rand_ok = [], []
        rng_chk = np.random.RandomState(777)
        for ep in bundle["eval_bank"]:
            env.set_qpos_qvel(ep["init_qpos"], ep["init_qvel"])
            for a in ep["gt_actions"]:
                env.step(a, render=False)
            _, fc = env.get_physical_state()
            gt_ok.append(bool(np.linalg.norm(fc - ep["goal_cube_pos"]) < 0.04))

            env.set_qpos_qvel(ep["init_qpos"], ep["init_qvel"])
            for _ in range(max_eval_macro_steps):
                env.step(rng_chk.uniform(-1.0, 1.0, size=env.action_dim).astype(np.float32), render=False)
            _, rc = env.get_physical_state()
            rand_ok.append(bool(np.linalg.norm(rc - ep["goal_cube_pos"]) < 0.04))
        bundle["meta"]["gt_replay_sr_4cm_pct"] = float(100.0 * np.mean(gt_ok))
        bundle["meta"]["random_action_sr_4cm_pct"] = float(100.0 * np.mean(rand_ok))
        torch.save(bundle, cache_path)
        print(f"[Data] Done in {time.perf_counter()-t_data:.1f}s | meta={bundle['meta']}", flush=True)

    # Load existing results.json if resuming/appending Stage-0b onto Stage-0a
    if out_json.exists():
        results_doc: dict[str, Any] = json.loads(out_json.read_text(encoding="utf-8"))
    else:
        results_doc = {
            "experiment_id": "AR108-02",
            "title": "MarkovFlow-WM Stage-0a/0b Empirical Probe",
            "hardware": {"gpu_uuid": gpu_uuid, "fp32": fp32_info},
            "prelaunch_checks": {
                "zero_t0_leakage": t0_chk,
                "arm_parity": parity_chk,
            },
            "dataset_meta": bundle["meta"],
            "protocol": {
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "max_steps_per_epoch": args.max_steps_per_epoch,
                "lr": args.lr,
                "lambda_inv": args.lambda_inv,
                "cem_horizon": args.cem_horizon,
                "cem_samples": args.cem_samples,
                "cem_iters": args.cem_iters,
                "replan_every": 1,
                "max_steps": max_eval_macro_steps,
                "action_repeat": 3,
                "ar_rho": 0.6,
                "success_tol_m": 0.04,
            },
            "runs": {},
        }

    for seed in args.seeds:
        for tex in args.textures:
            img_key = "imgs_clean" if tex == "clean" else "imgs_textured"
            train_ds = WindowDataset(bundle["train"][img_key], bundle["train"]["actions"], window_t=4)
            val_ds = WindowDataset(bundle["val"][img_key], bundle["val"]["actions"], window_t=4)

            for arm in arms_to_run:
                run_key = f"seed{seed}__{tex}__{arm}"
                print(f"\n================ {run_key} ================", flush=True)
                th.enforce_strict_fp32(seed=seed, deterministic=True)
                model = build_model(arm, act_dim=env.action_dim, lambda_inv=args.lambda_inv)

                train_res = train_model(
                    model=model,
                    train_ds=train_ds,
                    val_ds=val_ds,
                    device=device,
                    seed=seed,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    max_steps_per_epoch=args.max_steps_per_epoch,
                )

                eval_res = evaluate_cem_planning(
                    model=model,
                    env=env,
                    eval_bank=bundle["eval_bank"],
                    texture_mode=tex,
                    device=device,
                    seed=seed,
                    scoring="l2",
                    horizon=args.cem_horizon,
                    n_samples=args.cem_samples,
                    n_elites=32,
                    n_iters=args.cem_iters,
                    replan_every=1,
                    max_steps=max_eval_macro_steps,
                    success_tol_m=0.04,
                )

                probe_res = evaluate_probes_and_invertibility(
                    model=model,
                    probe_data=bundle["probe"],
                    texture_mode=tex,
                    device=device,
                )

                entry: dict[str, Any] = {
                    "seed": seed,
                    "texture": tex,
                    "arm": arm,
                    "gpu_uuid": gpu_uuid,
                    "train": train_res,
                    "cem": eval_res,
                    "probe_and_inv": probe_res,
                }
                results_doc["runs"][run_key] = entry
                probe_summary = {
                    k: (round(v, 4) if isinstance(v, (int, float)) else v)
                    for k, v in probe_res.items()
                    if k.startswith("R2_") or k == "recon_l2_norm_mean"
                }
                print(
                    f"[RESULT] {run_key}: SR@4cm={eval_res['sr_4cm_pct']:.1f}% | "
                    f"SR@5cm={eval_res['sr_5cm_pct']:.1f}% | "
                    f"err={eval_res['mean_final_cube_err_cm']:.2f}cm | "
                    f"prog={eval_res['mean_cube_progress']:.3f} | "
                    f"ms={eval_res['decision_ms_mean']:.2f}ms | "
                    f"probe={probe_summary}",
                    flush=True,
                )

                # Zero-retrain Veto1d scorers directly on NFWM_PureNLL!
                if arm == "NFWM_PureNLL":
                    for v_name, sc in [
                        ("Veto1d_NFWM_PureNLL_CondNLL", "cond_nll"),
                        ("Veto1d_NFWM_PureNLL_VarWeightedL2", "var_weighted_l2"),
                    ]:
                        v_key = f"seed{seed}__{tex}__{v_name}"
                        v_eval = evaluate_cem_planning(
                            model=model,
                            env=env,
                            eval_bank=bundle["eval_bank"],
                            texture_mode=tex,
                            device=device,
                            seed=seed,
                            scoring=sc,
                            horizon=args.cem_horizon,
                            n_samples=args.cem_samples,
                            n_elites=32,
                            n_iters=args.cem_iters,
                            replan_every=1,
                            max_steps=max_eval_macro_steps,
                            success_tol_m=0.04,
                        )
                        results_doc["runs"][v_key] = {
                            "seed": seed,
                            "texture": tex,
                            "arm": v_name,
                            "parent_arm": "NFWM_PureNLL",
                            "zero_retrain": True,
                            "gpu_uuid": gpu_uuid,
                            "cem": v_eval,
                            "probe_and_inv": probe_res,
                        }
                        print(
                            f"[RESULT] {v_key} (0-retrain): SR@4cm={v_eval['sr_4cm_pct']:.1f}% | "
                            f"err={v_eval['mean_final_cube_err_cm']:.2f}cm | ms={v_eval['decision_ms_mean']:.2f}ms",
                            flush=True,
                        )

                # Atomic incremental save after every arm
                th.atomic_write_json_no_bom(out_json, results_doc)

    env.close()
    print(f"\n[AR108-02] All requested runs finished. Saved to {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
