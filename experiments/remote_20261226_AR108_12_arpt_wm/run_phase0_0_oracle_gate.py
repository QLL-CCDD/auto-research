#!/usr/bin/env python3
"""
Phase 0.0: Zero-Training Real-DINOv2 Oracle Hard-Kill Gate for AR108-12 (ARPT-WM).

Strictly zero neural network training, <= 0.05 GPUh (~60-120s), strict FP32 (allow_tf32=False).
Outputs immutable `results/phase0_0_oracle_gate.json` containing:
  (a) Real dinov2_vits14_reg vs dinov2_vits14 artifact norms (p99/p50) & single-object
      pixel-recolor halo leakage Delta_K[B,B] vs global-mean Gram Delta_G[B,B].
  (b) Offline 256-canvas task-agnostic B_pe vs real scene-mean B_pe residual ratio &
      real gamma_PE before/after offline B_pe re-anchoring.
  (c) Exact GPU Nesterov-APGD Oracle Convex-Transport ceiling
      min_{P in Delta_{HP}^P} ||P (Z_hist - B_pe) + B_pe - Z_{t+k}||_F^2
      on real Push-T (stratified by |Delta_theta| < 15 deg vs > 45 deg, disocclusion/newly-revealed
      patches, and matched single-object pixel-recolor OOD) and real OGBench visual-cube-single,
      reporting Persistence Lift (2611.39709) and downstream linear pose probe R^2.
  (d) Strict FP32 (allow_tf32=False) forward+backward & CEM rollout wall-clock, peak VRAM,
      FLOPs, and dispatched PyTorch SDPA backend vs B0_DINOWM_ViT (gate <= 1.05x).
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure local and shared tier1_harness importability
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
for _p in (str(_THIS_DIR), str(_REPO_ROOT / "experiments" / "common")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tier1_harness  # noqa: E402
from arpt_models import (  # noqa: E402
    ARPTWM,
    ARPTWMFastNoSort,
    B0DINOWMViT,
    FrozenDINOv2Encoder,
    build_grid_buffers,
    compute_natural_b_pe,
    compute_offline_b_pe,
    compute_rbf_and_structural_features,
    count_parameters,
    project_simplex_rows,
)
from pusht_env import PushTWorldEnv, collect_pusht_trajectories  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Local Physically-Constrained Sparse-Simplex Oracle Solver (P0-2 Anti-Mirage)
# ---------------------------------------------------------------------------
def build_local_candidate_table(grid_size: int = 16, radius: int = 3, history_len: int = 3) -> torch.Tensor:
    """Return (P, M_loc) flat indices into (H*P,) for all patches within L_inf <= radius across H frames."""
    P = grid_size * grid_size
    cands = []
    for r in range(grid_size):
        for c in range(grid_size):
            nbrs = []
            for h in range(history_len):
                base = h * P
                for dr in range(-radius, radius + 1):
                    for dc in range(-radius, radius + 1):
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < grid_size and 0 <= nc < grid_size:
                            nbrs.append(base + nr * grid_size + nc)
                        else:
                            # Pad with self in same frame (deduplicated implicitly by top-k / simplex)
                            nbrs.append(base + r * grid_size + c)
            cands.append(nbrs)
    return torch.tensor(cands, dtype=torch.long)  # (P, H*(2r+1)^2)


@torch.no_grad()
def solve_local_sparse_oracle_batch(
    z_bank_deb: torch.Tensor,
    y_deb: torch.Tensor,
    local_table: torch.Tensor,
    top_k: int = 16,
    n_iters: int = 120,
    chunk_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    """Solve physically-local, sparse (<= top_k << D=384) convex-simplex Oracle transport.

    Eliminates the P0-2 overcomplete HP=768 > D=384 linear-fitting mirage by restricting
    every target patch i to at most `top_k` candidates inside its physical spatial
    neighborhood across the H history frames, then solving the exact simplex QP.

    Args:
        z_bank_deb: (N, H*P, D) re-anchored history bank
        y_deb: (N, P, D) re-anchored target frame
        local_table: (P, M_loc) flat candidate indices into H*P
        top_k: max active candidates (e.g., 16, 4, 1)
    Returns:
        y_hat_deb: (N, P, D) reconstructed target tokens
        sel_idx: (N, P, K) chosen flat source indices into H*P (reusable for Cross-App OOD transfer!)
        w_star: (N, P, K) optimal simplex weights (sum == 1, >= 0)
        diag: convergence & sparsity diagnostics
    """
    N, M, D = z_bank_deb.shape
    P = y_deb.shape[1]
    dev = z_bank_deb.device
    loc_tbl = local_table.to(dev)  # (P, M_loc)
    M_loc = loc_tbl.shape[1]
    K = min(int(top_k), M_loc)

    preds, idxs_all, ws_all = [], [], []
    fw_gaps, entropies, active_cnts = [], [], []

    for s in range(0, N, chunk_size):
        Z = z_bank_deb[s : s + chunk_size].float()  # (B, HP, D)
        Y = y_deb[s : s + chunk_size].float()       # (B, P, D)
        B = Z.shape[0]

        # Gather local neighborhood candidates: (B, P, M_loc, D)
        flat_loc = loc_tbl.reshape(-1)  # (P*M_loc,)
        Z_loc = Z[:, flat_loc, :].view(B, P, M_loc, D)

        # Squared L2 distance from target Y[:, :, None, :] to each local candidate
        diff = Z_loc - Y.unsqueeze(2)
        d2 = (diff * diff).sum(dim=-1)  # (B, P, M_loc)

        # Deduplicate border-padded repeats by preferring unique indices via tiny tie-break?
        # Even simpler: sort by d2 and select top-K closest candidates in the local window
        _, top_pos = torch.topk(d2, k=K, dim=-1, largest=False)  # (B, P, K)
        # Map top_pos back to flat HP indices
        sel_flat = torch.gather(loc_tbl.unsqueeze(0).expand(B, P, M_loc), dim=-1, index=top_pos)  # (B, P, K)

        if K == 1:
            # Exact hard 1-NN permutation transport (zero numerical diffusion)
            w = torch.ones((B, P, 1), device=dev, dtype=torch.float32)
            Z_sel = torch.gather(Z_loc, dim=2, index=top_pos.unsqueeze(-1).expand(B, P, 1, D))
            yhat = Z_sel.squeeze(2)
            preds.append(yhat)
            idxs_all.append(sel_flat)
            ws_all.append(w)
            fw_gaps.append(0.0)
            entropies.append(0.0)
            active_cnts.append(1.0)
            continue

        Z_sel = torch.gather(Z_loc, dim=2, index=top_pos.unsqueeze(-1).expand(B, P, K, D))  # (B, P, K, D)
        # Flatten (B, P) -> BP for batched small KxK QP (K <= 16 -> ultra fast!)
        BP = B * P
        Zf = Z_sel.reshape(BP, K, D)
        Yf = Y.reshape(BP, 1, D)
        G = torch.bmm(Zf, Zf.transpose(1, 2))               # (BP, K, K)
        C = torch.bmm(Yf, Zf.transpose(1, 2)).squeeze(1)    # (BP, K)

        # Exact spectral norm upper bound via Frobenius/power-iter (K<=16 -> 6 iters exact)
        v = torch.ones((BP, K, 1), device=dev, dtype=torch.float32) / math.sqrt(float(K))
        for _ in range(8):
            v = torch.bmm(G, v)
            v = v / v.norm(dim=1, keepdim=True).clamp(min=1e-8)
        L = torch.bmm(v.transpose(1, 2), torch.bmm(G, v)).squeeze(-1).squeeze(-1).clamp(min=1e-6)  # (BP,)
        step = (1.0 / (L * 1.05)).unsqueeze(-1)  # (BP, 1)

        # Warm-start at closest candidate (index 0 since topk sorted ascending)
        X = torch.zeros((BP, K), device=dev, dtype=torch.float32)
        X[:, 0] = 1.0
        W = X.clone()
        t_nes = 1.0
        for _it in range(n_iters):
            grad = torch.bmm(W.unsqueeze(1), G).squeeze(1) - C  # (BP, K)
            X_next = project_simplex_rows(W - step * grad)
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_nes * t_nes))
            beta = (t_nes - 1.0) / t_next
            W = X_next + beta * (X_next - X)
            X = X_next
            t_nes = t_next

        grad_fin = torch.bmm(X.unsqueeze(1), G).squeeze(1) - C
        fw_gap = (grad_fin * X).sum(dim=-1) - grad_fin.min(dim=-1).values
        y_en = (Yf.squeeze(1) ** 2).sum(dim=-1).clamp(min=1e-6)
        fw_gaps.append((fw_gap / y_en).mean().item())
        ent = -(X * torch.log(X.clamp(min=1e-9))).sum(dim=-1).mean().item()
        entropies.append(ent)
        active_cnts.append((X > 1e-3).float().sum(dim=-1).mean().item())

        yhat = torch.bmm(X.unsqueeze(1), Zf).squeeze(1).view(B, P, D)
        preds.append(yhat)
        idxs_all.append(sel_flat)
        ws_all.append(X.view(B, P, K))

    return (
        torch.cat(preds, dim=0),
        torch.cat(idxs_all, dim=0),
        torch.cat(ws_all, dim=0),
        {
            "top_k": int(K),
            "mean_rel_fw_gap": float(np.mean(fw_gaps)),
            "mean_transport_entropy": float(np.mean(entropies)),
            "mean_active_sources_gt1e3": float(np.mean(active_cnts)),
        },
    )


@torch.no_grad()
def apply_sparse_transport_kernel(
    z_bank_deb: torch.Tensor,
    sel_idx: torch.Tensor,
    w_star: torch.Tensor,
) -> torch.Tensor:
    """Apply pre-solved sparse kernel (sel_idx, w_star) from ID onto any other appearance Z_bank_deb."""
    N, M, D = z_bank_deb.shape
    _, P, K = sel_idx.shape
    flat_idx = sel_idx.reshape(N, P * K).unsqueeze(-1).expand(N, P * K, D)
    gathered = torch.gather(z_bank_deb, dim=1, index=flat_idx).view(N, P, K, D)
    return (w_star.unsqueeze(-1) * gathered).sum(dim=2)


def compute_effective_rank(z_batch: torch.Tensor) -> float:
    """Roy-Vetterli spectral entropy effective rank averaged over samples: exp(H(sigma_norm))."""
    # z_batch: (N, P, D)
    ranks = []
    for i in range(z_batch.shape[0]):
        x = z_batch[i].float()
        x = x - x.mean(dim=0, keepdim=True)
        s = torch.linalg.svdvals(x)
        p = s / s.sum().clamp(min=1e-8)
        ent = -(p * torch.log(p.clamp(min=1e-12))).sum().item()
        ranks.append(math.exp(ent))
    return float(np.mean(ranks))


def compute_zone_lifts(
    y_hat: torch.Tensor,
    y_gt: torch.Tensor,
    y_prev: torch.Tensor,
    obj_dst: torch.Tensor,
    obj_src: torch.Tensor,
    bg_dst: torch.Tensor,
) -> dict[str, float]:
    """Compute strictly disentangled Persistence Lifts:
      - lift_dst: ONLY target-frame object patches obj_dst (zero static-bg dilution!)
      - lift_vacated: patches occupied at t and vacated at t+k (ghost/disocclusion zone)
      - lift_bg_static: pure background patches at both t and t+k
      - lift_all: full-frame average (reference only)
    """
    err_o = ((y_hat - y_gt) ** 2).mean(dim=-1)   # (N, P)
    err_p = ((y_prev - y_gt) ** 2).mean(dim=-1)  # (N, P)

    def _lift(mask: torch.Tensor) -> float:
        if not mask.any():
            return float("nan")
        mo = err_o[mask].mean().item()
        mp = err_p[mask].mean().item()
        return float(1.0 - mo / max(mp, 1e-12))

    vacated = obj_src & (~obj_dst)
    bg_static = bg_dst & (~obj_src)
    return {
        "lift_dst": _lift(obj_dst),
        "lift_vacated": _lift(vacated),
        "lift_bg_static": _lift(bg_static),
        "lift_all": float(1.0 - err_o.mean().item() / max(err_p.mean().item(), 1e-12)),
        "mse_oracle_dst": float(err_o[obj_dst].mean().item()) if obj_dst.any() else float("nan"),
        "mse_persist_dst": float(err_p[obj_dst].mean().item()) if obj_dst.any() else float("nan"),
        "mse_oracle_all": float(err_o.mean().item()),
        "mse_persist_all": float(err_p.mean().item()),
        "dst_patch_frac": float(obj_dst.float().mean().item()),
    }


# ---------------------------------------------------------------------------
# 1. Exact GPU Convex-Transport Oracle Solver (Nesterov APGD on Simplex)
# ---------------------------------------------------------------------------
@torch.no_grad()
def solve_oracle_convex_transport_batch(
    z_bank_deb: torch.Tensor,
    y_deb: torch.Tensor,
    n_iters: int = 250,
    chunk_size: int = 32,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Solve min_{P in Delta_{HP}^P} 0.5 ||P Z_bank - Y||_F^2 exactly on GPU.

    Args:
        z_bank_deb: (N, M, D) candidate source bank (Z_hist - B_pe), M = H*P
        y_deb: (N, P, D) target tokens (Z_{t+k} - B_pe)
    Returns:
        y_hat_deb: (N, P, D) optimal convex reconstruction P* Z_bank
        diag: convergence diagnostics (mean_kkt_gap, mean_entropy, mean_nnz_gt1e3)
    """
    N, M, D = z_bank_deb.shape
    P = y_deb.shape[1]
    dev = z_bank_deb.device
    preds = []
    kkt_gaps = []
    entropies = []
    nnz_counts = []

    for s in range(0, N, chunk_size):
        Z = z_bank_deb[s : s + chunk_size].float()  # (B, M, D)
        Y = y_deb[s : s + chunk_size].float()       # (B, P, D)
        B = Z.shape[0]
        # Gram matrix G = Z Z^T in R^{B x M x M} and cross-term C = Y Z^T in R^{B x P x M}
        G = torch.bmm(Z, Z.transpose(1, 2))
        C = torch.bmm(Y, Z.transpose(1, 2))

        # Power iteration for exact Lipschitz constant L = ||G||_2 per batch item
        v = torch.ones((B, M, 1), device=dev, dtype=torch.float32) / math.sqrt(float(M))
        for _ in range(12):
            v = torch.bmm(G, v)
            v_norm = v.norm(dim=1, keepdim=True).clamp(min=1e-8)
            v = v / v_norm
        L = torch.bmm(v.transpose(1, 2), torch.bmm(G, v)).squeeze(-1).squeeze(-1).clamp(min=1e-6)  # (B,)
        step = (1.0 / (L * 1.05)).view(B, 1, 1)

        # Warm-start from nearest neighbor in bank (already on simplex)
        # ||z_m - y_p||^2 = ||y_p||^2 + ||z_m||^2 - 2 <y_p, z_m>
        z_sq = (Z * Z).sum(dim=-1).unsqueeze(1)  # (B, 1, M)
        nn_idx = torch.argmin(z_sq - 2.0 * C, dim=-1)  # (B, P)
        X = torch.zeros((B, P, M), device=dev, dtype=torch.float32)
        X.scatter_(-1, nn_idx.unsqueeze(-1), 1.0)
        W = X.clone()
        t_nes = 1.0

        for _it in range(n_iters):
            grad = torch.bmm(W, G) - C  # (B, P, M)
            X_next = project_simplex_rows(W - step * grad)
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_nes * t_nes))
            beta = (t_nes - 1.0) / t_next
            # Adaptive restart if momentum opposes descent
            diff_x = X_next - X
            W = X_next + beta * diff_x
            X = X_next
            t_nes = t_next

        # Evaluate final KKT Frank-Wolfe gap: <grad, X> - min_j grad_j >= 0
        grad_fin = torch.bmm(X, G) - C
        fw_gap = (grad_fin * X).sum(dim=-1) - grad_fin.min(dim=-1).values  # (B, P)
        # Normalize gap by ||Y||^2 / P
        y_energy = (Y * Y).sum(dim=-1).clamp(min=1e-6)
        kkt_gaps.append((fw_gap / y_energy).mean().item())
        ent = -(X * torch.log(X.clamp(min=1e-9))).sum(dim=-1).mean().item()
        entropies.append(ent)
        nnz_counts.append((X > 1e-3).float().sum(dim=-1).mean().item())
        preds.append(torch.bmm(X, Z))

    return torch.cat(preds, dim=0), {
        "mean_rel_fw_gap": float(np.mean(kkt_gaps)),
        "mean_transport_entropy": float(np.mean(entropies)),
        "mean_active_sources_gt1e3": float(np.mean(nnz_counts)),
    }


# ---------------------------------------------------------------------------
# 2. Linear Pose Probe (Ridge Regression with Held-Out Split)
# ---------------------------------------------------------------------------
def fit_linear_pose_probe(
    z_train: np.ndarray,
    y_train: np.ndarray,
    alphas: tuple[float, ...] = (1e-1, 1.0, 10.0, 100.0, 1000.0),
) -> tuple[Any, float]:
    """Fit 4x4 spatial-pool linear Ridge pose probe on real DINOv2 patches."""
    from sklearn.linear_model import Ridge

    def _featurize(z: np.ndarray) -> np.ndarray:
        N = z.shape[0]
        g = z.reshape(N, 16, 16, 384)
        return g.reshape(N, 4, 4, 4, 4, 384).mean(axis=(2, 4)).reshape(N, -1).astype(np.float32)

    X_tr = _featurize(z_train)
    n_fit = max(10, int(0.8 * X_tr.shape[0]))
    best_alpha, best_r2 = alphas[0], -1e9
    for a in alphas:
        reg = Ridge(alpha=a)
        reg.fit(X_tr[:n_fit], y_train[:n_fit])
        pv = reg.predict(X_tr[n_fit:])
        ss_res = float(np.sum((y_train[n_fit:] - pv) ** 2))
        ss_tot = float(np.sum((y_train[n_fit:] - y_train[n_fit:].mean(axis=0, keepdims=True)) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-8)
        if r2 > best_r2:
            best_r2, best_alpha = r2, a

    reg_full = Ridge(alpha=best_alpha)
    reg_full.fit(X_tr, y_train)
    return reg_full, float(best_alpha)


def eval_linear_pose_probe(
    reg: Any,
    alpha: float,
    z_eval_dict: dict[str, np.ndarray],
    y_eval: np.ndarray,
    is_pusht_pose: bool = False,
) -> dict[str, Any]:
    """Evaluate R^2 and (for Push-T) physical centroid pixel error (in 512px) and angle error (deg)."""
    def _featurize(z: np.ndarray) -> np.ndarray:
        N = z.shape[0]
        g = z.reshape(N, 16, 16, 384)
        return g.reshape(N, 4, 4, 4, 4, 384).mean(axis=(2, 4)).reshape(N, -1).astype(np.float32)

    out: dict[str, Any] = {"selected_ridge_alpha": float(alpha)}
    ss_tot = float(np.sum((y_eval - y_eval.mean(axis=0, keepdims=True)) ** 2))
    for name, z_ev in z_eval_dict.items():
        if z_ev.shape[0] == 0:
            out[name] = float("nan")
            continue
        pred = reg.predict(_featurize(z_ev))
        ss_res = float(np.sum((y_eval - pred) ** 2))
        r2 = float(1.0 - ss_res / max(ss_tot, 1e-8))
        out[name] = r2
        if is_pusht_pose and y_eval.shape[1] >= 4:
            # y = [bx/512, by/512, cos(theta), sin(theta)]
            c_err = np.hypot((pred[:, 0] - y_eval[:, 0]) * 512.0, (pred[:, 1] - y_eval[:, 1]) * 512.0)
            a_pred = np.arctan2(pred[:, 3], pred[:, 2])
            a_gt = np.arctan2(y_eval[:, 3], y_eval[:, 2])
            a_diff = np.abs(np.degrees((a_pred - a_gt + math.pi) % (2.0 * math.pi) - math.pi))
            out[f"{name}_centroid_err_px"] = float(np.mean(c_err))
            out[f"{name}_angle_err_deg"] = float(np.mean(a_diff))
    return out


# ---------------------------------------------------------------------------
# 3. OGBench visual-cube-single Real MuJoCo Trajectory Collector (Fixed info keys)
# ---------------------------------------------------------------------------
def collect_ogbench_visual_cube_trajectories(
    n_episodes: int = 50,
    episode_len: int = 35,
    frame_skip: int = 3,
    seed: int = 101,
) -> dict[str, Any]:
    """Collect real 3D MuJoCo visual-cube-single-v0 trajectories using verified info keys
    `privileged/block_0_pos` and `proprio/effector_pos` so cube motion is genuinely active.
    """
    os.environ.setdefault("MUJOCO_GL", "egl")
    import gymnasium as gym
    import ogbench  # noqa: F401

    rng = np.random.default_rng(seed)
    env = None
    last_err = None
    for gl_backend in ("egl", "osmesa"):
        os.environ["MUJOCO_GL"] = gl_backend
        try:
            env = gym.make("visual-cube-single-v0")
            obs, info = env.reset(seed=seed)
            break
        except Exception as e:
            last_err = e
            env = None
    if env is None:
        raise RuntimeError(f"Failed to initialize OGBench visual-cube-single-v0: {last_err}")

    u = env.unwrapped
    act_dim = int(env.action_space.shape[0])

    def _render_224(obs_arr: Any) -> np.ndarray:
        img = obs_arr if (isinstance(obs_arr, np.ndarray) and obs_arr.ndim == 3 and obs_arr.shape[-1] == 3) else u.render()
        if img.shape[0] != 224 or img.shape[1] != 224:
            img = np.asarray(
                Image.fromarray(img.astype(np.uint8)).resize((224, 224), resample=Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
        return img

    rgbs_list, cubes_list, ees_list, acts_list = [], [], [], []
    active_moves = 0

    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed * 1000 + ep)
        ep_rgbs = [_render_224(obs)]
        c0 = np.asarray(info["privileged/block_0_pos"], dtype=np.float32).copy()
        e0 = np.asarray(info["proprio/effector_pos"], dtype=np.float32).copy()
        ep_cubes = [c0]
        ep_ees = [e0]
        ep_acts = []

        # Push across XY plane to displace cube cleanly across workspace
        push_ang = float(rng.uniform(-math.pi, math.pi))
        push_dir = np.array([math.cos(push_ang), math.sin(push_ang), 0.0], dtype=np.float32)

        for t in range(episode_len):
            cpos = np.asarray(info["privileged/block_0_pos"], dtype=np.float32)
            epos = np.asarray(info["proprio/effector_pos"], dtype=np.float32)
            phase = t % 18
            if phase == 0 and t > 0:
                push_ang = float(rng.uniform(-math.pi, math.pi))
                push_dir = np.array([math.cos(push_ang), math.sin(push_ang), 0.0], dtype=np.float32)
            if phase < 6:
                target = cpos - 0.065 * push_dir + np.array([0.0, 0.0, 0.025], dtype=np.float32)
            else:
                target = cpos + 0.14 * push_dir + np.array([0.0, 0.0, -0.01], dtype=np.float32)

            diff = target - epos
            act = np.zeros(act_dim, dtype=np.float32)
            act[:3] = np.clip(diff * 10.0 + rng.normal(0.0, 0.08, size=3), -1.0, 1.0)
            if act_dim >= 5:
                act[3] = 0.0
                act[4] = 1.0  # keep gripper closed for clean pushing contact

            for _fs in range(frame_skip):
                obs, _rew, _term, _trunc, info = env.step(act)
            ep_acts.append(act)
            ep_rgbs.append(_render_224(obs))
            ep_cubes.append(np.asarray(info["privileged/block_0_pos"], dtype=np.float32).copy())
            ep_ees.append(np.asarray(info["proprio/effector_pos"], dtype=np.float32).copy())

        ep_c = np.stack(ep_cubes, axis=0)
        if float(np.linalg.norm(ep_c[-1] - ep_c[0])) > 0.015:
            active_moves += 1
        rgbs_list.append(np.stack(ep_rgbs, axis=0))
        cubes_list.append(ep_c)
        ees_list.append(np.stack(ep_ees, axis=0))
        acts_list.append(np.stack(ep_acts, axis=0))

    env.close()
    return {
        "env_id": "visual-cube-single-v0",
        "mujoco_gl": os.environ.get("MUJOCO_GL", "unknown"),
        "n_episodes": n_episodes,
        "episode_len": episode_len,
        "frame_skip": frame_skip,
        "active_cube_moved_episodes": active_moves,
        "rgbs": np.stack(rgbs_list, axis=0),
        "cubes": np.stack(cubes_list, axis=0),
        "ees": np.stack(ees_list, axis=0),
        "actions": np.stack(acts_list, axis=0),
    }


# ---------------------------------------------------------------------------
# 4. Strict FP32 Wall-Clock, Peak VRAM & SDPA Backend Audit (P0-4)
# ---------------------------------------------------------------------------
def benchmark_fp32_wallclock_and_vram(device: torch.device, b_pe: torch.Tensor) -> dict[str, Any]:
    """Benchmark strict FP32 (allow_tf32=False) forward+backward (B=32, H=3) and
    micro-batched CEM rollout (B=300, chunk=64, H=3) for:
      - B0_DINOWM_ViT_official_19M & B0_DINOWM_ViT_d384_11M
      - ARPT_WM_v1_4DBias_3xSort (original 4D bias + median + entmax15)
      - ARPT_WM_v2_FastNoSort_No4DBias (P0-4 sort-free RMS + no 4D SDPA bias + local 7x7)
    """
    H, P, D, A = 3, 256, 384, 2
    arpt_v1 = ARPTWM(
        patch_dim=D, grid_size=16, history_len=H, action_dim=A, proprio_dim=2,
        d_rel=256, depth=4, n_heads=8, mlp_ratio=2.5, sparse_mode="entmax15", b_pe=b_pe
    ).to(device)
    arpt_v2 = ARPTWMFastNoSort(
        patch_dim=D, grid_size=16, history_len=H, action_dim=A, proprio_dim=2,
        d_rel=256, depth=4, n_heads=8, mlp_ratio=2.5, local_radius=3, b_pe=b_pe
    ).to(device)
    b0_official = B0DINOWMViT(
        patch_dim=D, grid_size=16, history_len=H, action_dim=A, proprio_dim=2,
        dim=512, depth=6, n_heads=8, mlp_ratio=4.0
    ).to(device)
    b0_d384 = B0DINOWMViT(
        patch_dim=D, grid_size=16, history_len=H, action_dim=A, proprio_dim=2,
        dim=384, depth=6, n_heads=6, mlp_ratio=4.0
    ).to(device)

    models = {
        "ARPT_WM_v1_4DBias_3xSort": arpt_v1,
        "ARPT_WM_v2_FastNoSort_No4DBias": arpt_v2,
        "B0_DINOWM_ViT_official_19M": b0_official,
        "B0_DINOWM_ViT_d384_11M": b0_d384,
    }

    B_tr = 32
    z_tr = torch.randn(B_tr, H, P, D, device=device, dtype=torch.float32)
    a_tr = torch.randn(B_tr, H, A, device=device, dtype=torch.float32)
    p_tr = torch.randn(B_tr, H, 2, device=device, dtype=torch.float32)
    y_tr = torch.randn(B_tr, P, D, device=device, dtype=torch.float32)

    B_cem = 300
    chunk = 64
    z_cem = torch.randn(B_cem, H, P, D, device=device, dtype=torch.float32)
    a_cem = torch.randn(B_cem, H, A, device=device, dtype=torch.float32)
    p_cem = torch.randn(B_cem, H, 2, device=device, dtype=torch.float32)

    # Audit SDPA backends in strict FP32 for BOTH: (a) 4D requires_grad=True bias, (b) no attn_mask
    sdpa_probe: dict[str, Any] = {}
    for mode_tag, with_bias in [("4d_grad_bias", True), ("no_bias", False)]:
        for bname, flag in [
            ("flash", torch.nn.attention.SDPBackend.FLASH_ATTENTION),
            ("efficient", torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION),
            ("math", torch.nn.attention.SDPBackend.MATH),
        ]:
            q_p = torch.randn(4, 8, 256, 32, device=device, dtype=torch.float32, requires_grad=True)
            k_p = torch.randn(4, 8, 256, 32, device=device, dtype=torch.float32, requires_grad=True)
            v_p = torch.randn(4, 8, 256, 32, device=device, dtype=torch.float32, requires_grad=True)
            bias_p = torch.randn(4, 8, 256, 256, device=device, dtype=torch.float32, requires_grad=True) if with_bias else None
            try:
                with torch.nn.attention.sdpa_kernel(flag):
                    out_p = F.scaled_dot_product_attention(q_p, k_p, v_p, attn_mask=bias_p)
                    out_p.sum().backward()
                sdpa_probe[f"fp32_{mode_tag}_{bname}_fwd_bwd"] = True
            except Exception as exc:
                sdpa_probe[f"fp32_{mode_tag}_{bname}_fwd_bwd"] = False
                sdpa_probe[f"fp32_{mode_tag}_{bname}_reason"] = str(exc)[:100]

    results: dict[str, Any] = {
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        "sdpa_backend_probe": sdpa_probe,
        "arms": {},
    }

    for name, mdl in models.items():
        mdl.train()
        opt = torch.optim.AdamW(mdl.parameters(), lr=1e-4)
        for _ in range(12):
            opt.zero_grad(set_to_none=True)
            out = mdl.forward_step(z_tr, a_tr, p_tr)
            F.mse_loss(out, y_tr).backward()
            opt.step()

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        n_runs = 50
        ev0.record()
        for _ in range(n_runs):
            opt.zero_grad(set_to_none=True)
            out = mdl.forward_step(z_tr, a_tr, p_tr)
            F.mse_loss(out, y_tr).backward()
            opt.step()
        ev1.record()
        torch.cuda.synchronize()
        fwd_bwd_ms = ev0.elapsed_time(ev1) / float(n_runs)
        peak_train_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)

        mdl.eval()
        with torch.no_grad():
            for _ in range(5):
                for c0 in range(0, B_cem, chunk):
                    _ = mdl.forward_step(z_cem[c0 : c0 + chunk], a_cem[c0 : c0 + chunk], p_cem[c0 : c0 + chunk])
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
            ev0.record()
            n_cem_runs = 25
            for _ in range(n_cem_runs):
                for c0 in range(0, B_cem, chunk):
                    _ = mdl.forward_step(z_cem[c0 : c0 + chunk], a_cem[c0 : c0 + chunk], p_cem[c0 : c0 + chunk])
            ev1.record()
            torch.cuda.synchronize()
            cem_step_ms = ev0.elapsed_time(ev1) / float(n_cem_runs)
            peak_cem_mib = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)

        results["arms"][name] = {
            "params": int(count_parameters(mdl)),
            "train_B32_fwd_bwd_ms": float(fwd_bwd_ms),
            "train_B32_peak_vram_mib": float(peak_train_mib),
            "cem_B300_chunk64_step_ms": float(cem_step_ms),
            "cem_B300_peak_vram_mib": float(peak_cem_mib),
        }

    b0_off = results["arms"]["B0_DINOWM_ViT_official_19M"]
    b0_384 = results["arms"]["B0_DINOWM_ViT_d384_11M"]
    for tag in ("ARPT_WM_v1_4DBias_3xSort", "ARPT_WM_v2_FastNoSort_No4DBias"):
        a_m = results["arms"][tag]
        results[f"{tag}_vs_b0_official_train_ratio"] = float(a_m["train_B32_fwd_bwd_ms"] / b0_off["train_B32_fwd_bwd_ms"])
        results[f"{tag}_vs_b0_d384_train_ratio"] = float(a_m["train_B32_fwd_bwd_ms"] / b0_384["train_B32_fwd_bwd_ms"])
        results[f"{tag}_vs_b0_official_cem_ratio"] = float(a_m["cem_B300_chunk64_step_ms"] / b0_off["cem_B300_chunk64_step_ms"])
        results[f"{tag}_vs_b0_d384_cem_ratio"] = float(a_m["cem_B300_chunk64_step_ms"] / b0_384["cem_B300_chunk64_step_ms"])
    return results


# ---------------------------------------------------------------------------
# 5. Full P0-1..P0-5 Backbone Evaluation Routine
# ---------------------------------------------------------------------------
def evaluate_backbone_oracle(
    variant: str,
    pusht_data: dict[str, Any],
    ogbench_data: dict[str, Any],
    device: torch.device,
    coco_zip_path: str = "/root/autodl-pub/COCO2017/val2017.zip",
    run_full_suites: bool = True,
) -> dict[str, Any]:
    """Run full upgraded Phase-0.0 P0-1..P0-5 diagnostic suite for one frozen DINOv2 backbone."""
    t0 = time.perf_counter()
    enc = FrozenDINOv2Encoder(variant=variant, device=device)
    grid_bufs = {k: v.to(device) for k, v in build_grid_buffers(16).items()}
    H = 3
    loc_r3 = build_local_candidate_table(grid_size=16, radius=3, history_len=H).to(device)
    loc_r5 = build_local_candidate_table(grid_size=16, radius=5, history_len=H).to(device)

    # (1) P0-1: Three-way B_pe comparison: blank canvases vs COCO2017 natural crops vs none
    b_pe_blank = compute_offline_b_pe(enc, n_canvases=256, seed=20261226)
    b_pe_nat, nat_meta = compute_natural_b_pe(enc, coco_zip_path=coco_zip_path, n_images=256, seed=20261226)
    b_pe_none = torch.zeros_like(b_pe_blank)

    # (2) Encode Push-T ID and 3 matched pixel-level OOD skins (Red, Stripe, WarmDim)
    E_pt, T1_pt = pusht_data["rgb_id"].shape[:2]
    z_pt_id = enc.encode_rgb_uint8(pusht_data["rgb_id"].reshape(-1, 224, 224, 3)).reshape(E_pt, T1_pt, 256, 384)
    z_pt_ood = {}
    for skin_k in ("ood_color_red", "ood_texture_stripe", "ood_lighting_warm_dim"):
        z_pt_ood[skin_k] = enc.encode_rgb_uint8(pusht_data[skin_k].reshape(-1, 224, 224, 3)).reshape(E_pt, T1_pt, 256, 384)

    # (a) Artifact norm audit (p99/p50, outlier fraction)
    norms_pt = z_pt_id.norm(dim=-1).reshape(-1)
    p50_norm = float(torch.quantile(norms_pt, 0.50).item())
    p99_norm = float(torch.quantile(norms_pt, 0.99).item())
    max_norm = float(norms_pt.max().item())
    outlier_frac = float((norms_pt > 3.0 * p50_norm).float().mean().item())

    # (b) P0-1 Real DINOv2 Halo, sigma_t drift, & 3-way B_pe Calibration Audit
    b_pe_scene_pt = z_pt_id.reshape(-1, 256, 384).mean(dim=0)
    scn_c = b_pe_scene_pt - b_pe_scene_pt.mean(dim=0, keepdim=True)
    bpe_compare: dict[str, Any] = {"nat_source": nat_meta}

    n_halo = min(160, E_pt * T1_pt)
    flat_id = z_pt_id.reshape(-1, 256, 384)[:n_halo]
    flat_red = z_pt_ood["ood_color_red"].reshape(-1, 256, 384)[:n_halo]
    flat_bg = torch.from_numpy(pusht_data["bg_pure"].reshape(-1, 256)[:n_halo]).to(device)
    flat_obj = torch.from_numpy(pusht_data["obj_mask"].reshape(-1, 256)[:n_halo]).to(device)

    for bname, b_vec in [("bpe_blank", b_pe_blank), ("bpe_nat", b_pe_nat), ("bpe_none", b_pe_none), ("bpe_scene_ref", b_pe_scene_pt)]:
        bc = b_vec - b_vec.mean(dim=0, keepdim=True)
        rel_res = float((bc - scn_c).norm().item() / max(scn_c.norm().item(), 1e-6))
        sp_cos = float(F.cosine_similarity(bc.reshape(1, -1), scn_c.reshape(1, -1)).item()) if bc.norm().item() > 1e-6 else 0.0

        gammas, bg_halos, sigma_drifts, dk_means, dk_maxs, dg_means, f_objs = [], [], [], [], [], [], []
        for fi in range(n_halo):
            bg_m = flat_bg[fi]
            ob_m = flat_obj[fi]
            if bg_m.sum() < 30 or ob_m.sum() < 4:
                continue
            zi = flat_id[fi] - b_vec
            zr = flat_red[fi] - b_vec
            f_objs.append(float(ob_m.float().mean().item()))

            bg_f = zi[bg_m]
            ob_f = zi[ob_m]
            bg_pd = torch.cdist(bg_f, bg_f, p=2)
            tri = torch.triu(torch.ones_like(bg_pd, dtype=torch.bool), diagonal=1)
            pe_spread = float(bg_pd[tri].mean().item())
            contrast = float((ob_f.mean(dim=0) - bg_f.mean(dim=0)).norm().item())
            gammas.append(pe_spread / max(contrast, 1e-6))

            bg_drift = float((zr[bg_m] - zi[bg_m]).norm(dim=-1).mean().item())
            bg_halos.append(bg_drift / max(contrast, 1e-6))

            # Sigma_t median drift under local single-object recolor (P0-1)
            dt_i = torch.cdist(zi, zi, p=2)
            dt_r = torch.cdist(zr, zr, p=2)
            off = grid_bufs["offdiag_mask"]
            sig_i = float(dt_i[off].median().item())
            sig_r = float(dt_r[off].median().item())
            sigma_drifts.append(abs(sig_r - sig_i) / max(sig_i, 1e-6))

            _, K_i, _, _ = compute_rbf_and_structural_features(zi.view(1, 1, 256, 384), grid_bufs, use_global_gram=False)
            _, K_r, _, _ = compute_rbf_and_structural_features(zr.view(1, 1, 256, 384), grid_bufs, use_global_gram=False)
            _, G_i, _, _ = compute_rbf_and_structural_features(zi.view(1, 1, 256, 384), grid_bufs, use_global_gram=True)
            _, G_r, _, _ = compute_rbf_and_structural_features(zr.view(1, 1, 256, 384), grid_bufs, use_global_gram=True)
            bb = bg_m.unsqueeze(1) & bg_m.unsqueeze(0)
            dk_bb = (K_r[0] - K_i[0]).abs()[bb]
            dg_bb = (G_r[0] - G_i[0]).abs()[bb]
            dk_means.append(float(dk_bb.mean().item()))
            dk_maxs.append(float(dk_bb.max().item()))
            dg_means.append(float(dg_bb.mean().item()))

        bpe_compare[bname] = {
            "vs_scene_rel_residual": rel_res,
            "vs_scene_spatial_cosine": sp_cos,
            "gamma_pe_mean": float(np.mean(gammas)),
            "bg_halo_rel_l2_mean": float(np.mean(bg_halos)),
            "bg_halo_rel_l2_p95": float(np.percentile(bg_halos, 95)),
            "median_sigma_t_rel_drift_mean": float(np.mean(sigma_drifts)),
            "median_sigma_t_rel_drift_p95": float(np.percentile(sigma_drifts, 95)),
            "mean_f_obj": float(np.mean(f_objs)),
            "rbf_delta_K_bg_bg_mean": float(np.mean(dk_means)),
            "rbf_delta_K_bg_bg_max": float(np.max(dk_maxs)),
            "global_gram_delta_G_bg_bg_mean": float(np.mean(dg_means)),
        }

    # Pick better task-agnostic B_pe between bpe_nat and bpe_blank by lower gamma_pe
    best_bpe_name = (
        "bpe_nat"
        if bpe_compare["bpe_nat"]["gamma_pe_mean"] <= bpe_compare["bpe_blank"]["gamma_pe_mean"]
        else "bpe_blank"
    )
    b_pe_best = b_pe_nat if best_bpe_name == "bpe_nat" else b_pe_blank

    # (c) Fit linear pose probes on train episodes (disjoint from eval episodes!)
    states_pt = pusht_data["states"]
    bg_pt = pusht_data["bg_pure"]
    obj_pt = pusht_data["obj_mask"]
    n_tr_ep = E_pt // 2
    eval_eps = list(range(n_tr_ep, E_pt))

    st_tr = states_pt[:n_tr_ep].reshape(-1, 5)
    y_tr_pt = np.stack(
        [st_tr[:, 2] / 512.0, st_tr[:, 3] / 512.0, np.cos(st_tr[:, 4]), np.sin(st_tr[:, 4])], axis=-1
    ).astype(np.float32)
    probe_id_reg, probe_id_alpha = fit_linear_pose_probe(
        z_pt_id[:n_tr_ep].reshape(-1, 256, 384).cpu().numpy(), y_tr_pt
    )
    # Also fit skin-matched probes on OOD training episodes to cleanly measure pose retention of transported OOD features
    probes_ood: dict[str, tuple[Any, float]] = {}
    if run_full_suites:
        for skin_k, z_sk in z_pt_ood.items():
            probes_ood[skin_k] = fit_linear_pose_probe(
                z_sk[:n_tr_ep].reshape(-1, 256, 384).cpu().numpy(), y_tr_pt
            )

    def _angle_diff_deg(a1: float, a0: float) -> float:
        d = (a1 - a0 + math.pi) % (2.0 * math.pi) - math.pi
        return abs(math.degrees(d))

    # (d) P0-2 Anti-Mirage Push-T Oracle on 200 sampled transition windows (k=1, k=5, k=15, and large-rot >45 deg)
    # First compare ALL 3 B_pe choices (bpe_blank, bpe_nat, bpe_none) on k=1 with local_r3_top16!
    def _sample_windows(k: int, max_windows: int = 200) -> dict[str, Any]:
        rng_w = np.random.default_rng(101 + k)
        pairs = []
        max_t = T1_pt - 1 - k
        for ep in eval_eps:
            for t in range(H - 1, max_t + 1):
                pairs.append((ep, t))
        if len(pairs) > max_windows:
            chosen = rng_w.choice(len(pairs), size=max_windows, replace=False)
            pairs = [pairs[int(i)] for i in sorted(chosen)]
        banks = torch.stack([z_pt_id[ep, t - H + 1 : t + 1].reshape(H * 256, 384) for ep, t in pairs], dim=0)
        tgts = torch.stack([z_pt_id[ep, t + k] for ep, t in pairs], dim=0)
        prevs = torch.stack([z_pt_id[ep, t] for ep, t in pairs], dim=0)
        odst = torch.from_numpy(np.stack([obj_pt[ep, t + k] for ep, t in pairs], axis=0)).to(device)
        osrc = torch.from_numpy(np.stack([obj_pt[ep, t] for ep, t in pairs], axis=0)).to(device)
        bdst = torch.from_numpy(np.stack([bg_pt[ep, t + k] for ep, t in pairs], axis=0)).to(device)
        dths = np.array([_angle_diff_deg(states_pt[ep, t + k, 4], states_pt[ep, t, 4]) for ep, t in pairs], dtype=np.float32)
        poses = np.array(
            [[states_pt[ep, t + k, 2] / 512.0, states_pt[ep, t + k, 3] / 512.0,
              math.cos(states_pt[ep, t + k, 4]), math.sin(states_pt[ep, t + k, 4])] for ep, t in pairs],
            dtype=np.float32,
        )
        ood_banks, ood_tgts, ood_prevs = {}, {}, {}
        for skin_k, z_sk in z_pt_ood.items():
            ood_banks[skin_k] = torch.stack([z_sk[ep, t - H + 1 : t + 1].reshape(H * 256, 384) for ep, t in pairs], dim=0)
            ood_tgts[skin_k] = torch.stack([z_sk[ep, t + k] for ep, t in pairs], dim=0)
            ood_prevs[skin_k] = torch.stack([z_sk[ep, t] for ep, t in pairs], dim=0)
        return {
            "pairs": pairs, "banks": banks, "tgts": tgts, "prevs": prevs,
            "odst": odst, "osrc": osrc, "bdst": bdst, "dths": dths, "poses": poses,
            "ood_banks": ood_banks, "ood_tgts": ood_tgts, "ood_prevs": ood_prevs,
        }

    # 3-way B_pe ablation on k=1 (ID + Cross-App OOD-Red with local_r3_top16)
    win_k1 = _sample_windows(k=1, max_windows=200)
    bpe_oracle_k1_ablation: dict[str, Any] = {}
    for bname, b_vec in [("bpe_blank", b_pe_blank), ("bpe_nat", b_pe_nat), ("bpe_none", b_pe_none)]:
        bh = b_vec.repeat(H, 1).unsqueeze(0)
        b1 = b_vec.unsqueeze(0)
        yh_deb, sidx, wstar, sdiag = solve_local_sparse_oracle_batch(
            win_k1["banks"] - bh, win_k1["tgts"] - b1, loc_r3, top_k=16, n_iters=120
        )
        yh = yh_deb + b1
        z_id = compute_zone_lifts(yh, win_k1["tgts"], win_k1["prevs"], win_k1["odst"], win_k1["osrc"], win_k1["bdst"])
        # Cross-appearance OOD transfer: apply P*_ID directly to OOD-Red WITHOUT re-solving!
        yh_red = apply_sparse_transport_kernel(win_k1["ood_banks"]["ood_color_red"] - bh, sidx, wstar) + b1
        z_xred = compute_zone_lifts(
            yh_red, win_k1["ood_tgts"]["ood_color_red"], win_k1["ood_prevs"]["ood_color_red"],
            win_k1["odst"], win_k1["osrc"], win_k1["bdst"]
        )
        bpe_oracle_k1_ablation[bname] = {
            "id_local_r3_top16": z_id,
            "cross_app_ood_red_from_id_kernel": z_xred,
            "solver_diag": sdiag,
        }

    # Choose best task-agnostic B_pe by highest cross_app_ood_red lift_dst
    best_bpe_name = (
        "bpe_nat"
        if bpe_oracle_k1_ablation["bpe_nat"]["cross_app_ood_red_from_id_kernel"]["lift_dst"]
        >= bpe_oracle_k1_ablation["bpe_blank"]["cross_app_ood_red_from_id_kernel"]["lift_dst"]
        else "bpe_blank"
    )
    b_pe_best = b_pe_nat if best_bpe_name == "bpe_nat" else b_pe_blank
    bh_best = b_pe_best.repeat(H, 1).unsqueeze(0)
    b1_best = b_pe_best.unsqueeze(0)

    # Full horizon & sparsity-ladder comparison on Push-T (k=1, k=5, k=15)
    pusht_oracle: dict[str, Any] = {"selected_best_bpe": best_bpe_name}
    for k in (1, 5, 15):
        win = win_k1 if k == 1 else _sample_windows(k=k, max_windows=160)
        ltbl = loc_r3 if k == 1 else loc_r5
        rad_name = "r3" if k == 1 else "r5"
        k_entry: dict[str, Any] = {
            "n_windows": int(win["banks"].shape[0]),
            "mean_abs_dtheta_deg": float(win["dths"].mean()),
            "max_abs_dtheta_deg": float(win["dths"].max()),
            "oracles": {},
        }
        # Local sparse top-16 (PRIMARY), top-4, top-1
        top16_pack = None
        for tk in (16, 4, 1):
            yh_deb, sidx, wstar, sdiag = solve_local_sparse_oracle_batch(
                win["banks"] - bh_best, win["tgts"] - b1_best, ltbl, top_k=tk, n_iters=120
            )
            yh = yh_deb + b1_best
            zl = compute_zone_lifts(yh, win["tgts"], win["prevs"], win["odst"], win["osrc"], win["bdst"])
            pr = eval_linear_pose_probe(
                probe_id_reg, probe_id_alpha,
                {"gt_r2": win["tgts"].cpu().numpy(), "persistence_r2": win["prevs"].cpu().numpy(), "oracle_r2": yh.cpu().numpy()},
                win["poses"], is_pusht_pose=True,
            )
            k_entry["oracles"][f"local_{rad_name}_top{tk}"] = {
                "zone_lifts": zl,
                "pose_probe": pr,
                "solver_diag": sdiag,
            }
            if tk == 16:
                top16_pack = (sidx, wstar)

        # Unconstrained HP=768 mirage control (explicitly labeled as P0-2 mirage comparison!)
        if k in (1, 15):
            yh_mir_deb, sdiag_m = solve_oracle_convex_transport_batch(
                win["banks"] - bh_best, win["tgts"] - b1_best, n_iters=150
            )
            yh_mir = yh_mir_deb + b1_best
            k_entry["oracles"]["mirage_control_global_HP768"] = {
                "zone_lifts": compute_zone_lifts(yh_mir, win["tgts"], win["prevs"], win["odst"], win["osrc"], win["bdst"]),
                "solver_diag": sdiag_m,
            }

        # P0-2 Cross-Appearance Transfer Oracle: apply P*_ID (local_top16) directly to all 3 OOD skins!
        if run_full_suites and top16_pack is not None:
            sidx_id, wstar_id = top16_pack
            xapp: dict[str, Any] = {}
            for skin_k in ("ood_color_red", "ood_texture_stripe", "ood_lighting_warm_dim"):
                yh_sk = apply_sparse_transport_kernel(win["ood_banks"][skin_k] - bh_best, sidx_id, wstar_id) + b1_best
                zl_sk = compute_zone_lifts(
                    yh_sk, win["ood_tgts"][skin_k], win["ood_prevs"][skin_k],
                    win["odst"], win["osrc"], win["bdst"]
                )
                reg_sk, alp_sk = probes_ood[skin_k]
                pr_sk = eval_linear_pose_probe(
                    reg_sk, alp_sk,
                    {
                        "gt_ood_r2": win["ood_tgts"][skin_k].cpu().numpy(),
                        "persistence_ood_r2": win["ood_prevs"][skin_k].cpu().numpy(),
                        "cross_app_oracle_ood_r2": yh_sk.cpu().numpy(),
                    },
                    win["poses"], is_pusht_pose=True,
                )
                xapp[skin_k] = {"zone_lifts": zl_sk, "pose_probe_ood": pr_sk}
            k_entry["cross_app_transfer_from_id_top16"] = xapp

        pusht_oracle[f"k{k}"] = k_entry

    # (e) Dedicated Large-Rotation (|Delta_theta| > 45 deg) Slice with Local Sparse Oracle + Cross-App
    lr_items = []
    for ep in eval_eps:
        for t in range(H - 1, T1_pt - 1):
            for kt in (1, 2, 3, 5, 8, 12, 15):
                if t + kt >= T1_pt:
                    continue
                dth = _angle_diff_deg(states_pt[ep, t + kt, 4], states_pt[ep, t, 4])
                if dth > 45.0:
                    lr_items.append((ep, t, kt, dth))
                    break
    if len(lr_items) > 160:
        idx_s = np.linspace(0, len(lr_items) - 1, 160, dtype=int)
        lr_items = [lr_items[int(i)] for i in idx_s]

    pusht_large_rot: dict[str, Any] = {"n_windows": len(lr_items)}
    if len(lr_items) >= 8:
        bk = torch.stack([z_pt_id[ep, t - H + 1 : t + 1].reshape(H * 256, 384) for ep, t, kt, _ in lr_items], dim=0)
        tg = torch.stack([z_pt_id[ep, t + kt] for ep, t, kt, _ in lr_items], dim=0)
        pv = torch.stack([z_pt_id[ep, t] for ep, t, kt, _ in lr_items], dim=0)
        od = torch.from_numpy(np.stack([obj_pt[ep, t + kt] for ep, t, kt, _ in lr_items], axis=0)).to(device)
        os_ = torch.from_numpy(np.stack([obj_pt[ep, t] for ep, t, kt, _ in lr_items], axis=0)).to(device)
        bd = torch.from_numpy(np.stack([bg_pt[ep, t + kt] for ep, t, kt, _ in lr_items], axis=0)).to(device)
        ps_lr = np.array(
            [[states_pt[ep, t + kt, 2] / 512.0, states_pt[ep, t + kt, 3] / 512.0,
              math.cos(states_pt[ep, t + kt, 4]), math.sin(states_pt[ep, t + kt, 4])] for ep, t, kt, _ in lr_items],
            dtype=np.float32,
        )
        yh_deb, sidx_lr, wstar_lr, sdiag_lr = solve_local_sparse_oracle_batch(
            bk - bh_best, tg - b1_best, loc_r5, top_k=16, n_iters=120
        )
        yh_lr = yh_deb + b1_best
        zl_lr = compute_zone_lifts(yh_lr, tg, pv, od, os_, bd)
        pr_lr = eval_linear_pose_probe(
            probe_id_reg, probe_id_alpha,
            {"gt_r2": tg.cpu().numpy(), "persistence_r2": pv.cpu().numpy(), "oracle_local_top16_r2": yh_lr.cpu().numpy()},
            ps_lr, is_pusht_pose=True,
        )
        # Cross-app OOD-Red on large rotation
        bk_r = torch.stack([z_pt_ood["ood_color_red"][ep, t - H + 1 : t + 1].reshape(H * 256, 384) for ep, t, kt, _ in lr_items], dim=0)
        tg_r = torch.stack([z_pt_ood["ood_color_red"][ep, t + kt] for ep, t, kt, _ in lr_items], dim=0)
        pv_r = torch.stack([z_pt_ood["ood_color_red"][ep, t] for ep, t, kt, _ in lr_items], dim=0)
        yh_lr_r = apply_sparse_transport_kernel(bk_r - bh_best, sidx_lr, wstar_lr) + b1_best
        zl_lr_r = compute_zone_lifts(yh_lr_r, tg_r, pv_r, od, os_, bd)

        pusht_large_rot.update(
            {
                "mean_abs_dtheta_deg": float(np.mean([x[3] for x in lr_items])),
                "min_abs_dtheta_deg": float(np.min([x[3] for x in lr_items])),
                "max_abs_dtheta_deg": float(np.max([x[3] for x in lr_items])),
                "local_r5_top16_id": zl_lr,
                "local_r5_top16_cross_app_ood_red": zl_lr_r,
                "pose_probe": pr_lr,
                "solver_diag": sdiag_lr,
            }
        )

    # (f) P0-2 Iterative Autoregressive Rollout Oracle (H=1, 5, 15, 30):
    # Tests Godunov 1st-order diffusion collapse (top-16/top-4) vs sub-patch grid-lock (top-1)!
    ar_rollout_audit: dict[str, Any] = {}
    if run_full_suites and T1_pt >= 33:
        n_ar_ep = min(32, len(eval_eps))
        ar_eps = eval_eps[:n_ar_ep]
        ar_steps = 30
        z_seq = z_pt_id[ar_eps, : H + ar_steps]   # (E_ar, 33, 256, 384)
        st_seq = states_pt[ar_eps, : H + ar_steps]
        obj_seq = torch.from_numpy(obj_pt[ar_eps, : H + ar_steps]).to(device)
        bg_seq = torch.from_numpy(bg_pt[ar_eps, : H + ar_steps]).to(device)
        z_start_ref = z_seq[:, H - 1]  # anchor frame t=2 (Persistence baseline for horizon h)
        obj_start_ref = obj_seq[:, H - 1]

        for tk in (16, 4, 1):
            # Maintain autoregressive ring buffer of H=3 frames initialized from true frames [0, 1, 2]
            ar_buf = z_seq[:, :H].clone()  # (E_ar, 3, 256, 384)
            step_metrics: dict[str, Any] = {}
            for step_h in range(1, ar_steps + 1):
                t_cur = H - 1 + step_h - 1  # current true frame index
                t_nxt = t_cur + 1
                # Solve single-step local sparse Oracle kernel P*_t on TRUE (t-2..t -> t+1)
                true_bank = z_seq[:, t_cur - H + 1 : t_cur + 1].reshape(n_ar_ep, H * 256, 384)
                true_nxt = z_seq[:, t_nxt]
                _, sidx_step, w_step, _ = solve_local_sparse_oracle_batch(
                    true_bank - bh_best, true_nxt - b1_best, loc_r3, top_k=tk, n_iters=80, chunk_size=32
                )
                # Apply P*_t AUTOREGRESSIVELY to the self-fed rollout buffer ar_buf!
                ar_bank_deb = ar_buf.reshape(n_ar_ep, H * 256, 384) - bh_best
                z_pred_nxt = apply_sparse_transport_kernel(ar_bank_deb, sidx_step, w_step) + b1_best
                # Advance ring buffer
                ar_buf = torch.cat([ar_buf[:, 1:], z_pred_nxt.unsqueeze(1)], dim=1)

                if step_h in (1, 5, 15, 30):
                    gt_h = true_nxt
                    deb_pred = z_pred_nxt - b1_best
                    deb_gt = gt_h - b1_best
                    var_ret_all = float(deb_pred.var(dim=1).mean().item() / max(deb_gt.var(dim=1).mean().item(), 1e-8))
                    obj_h = obj_seq[:, t_nxt]
                    var_pred_obj = float(deb_pred[obj_h].var().item()) if obj_h.any() else float("nan")
                    var_gt_obj = float(deb_gt[obj_h].var().item()) if obj_h.any() else float("nan")
                    var_ret_obj = float(var_pred_obj / max(var_gt_obj, 1e-8))
                    erank_pred = compute_effective_rank(deb_pred)
                    erank_gt = compute_effective_rank(deb_gt)

                    zl_h = compute_zone_lifts(
                        z_pred_nxt, gt_h, z_start_ref, obj_h, obj_start_ref, bg_seq[:, t_nxt]
                    )
                    poses_h = np.stack(
                        [st_seq[:, t_nxt, 2] / 512.0, st_seq[:, t_nxt, 3] / 512.0,
                         np.cos(st_seq[:, t_nxt, 4]), np.sin(st_seq[:, t_nxt, 4])], axis=-1
                    ).astype(np.float32)
                    pr_h = eval_linear_pose_probe(
                        probe_id_reg, probe_id_alpha,
                        {"gt_r2": gt_h.cpu().numpy(), "persistence_r2": z_start_ref.cpu().numpy(), "ar_oracle_r2": z_pred_nxt.cpu().numpy()},
                        poses_h, is_pusht_pose=True,
                    )
                    step_metrics[f"H{step_h}"] = {
                        "var_retention_all": var_ret_all,
                        "var_retention_obj": var_ret_obj,
                        "eff_rank_pred": erank_pred,
                        "eff_rank_gt": erank_gt,
                        "eff_rank_ratio": float(erank_pred / max(erank_gt, 1e-6)),
                        "zone_lifts": zl_h,
                        "pose_probe": pr_h,
                    }
            ar_rollout_audit[f"local_r3_top{tk}"] = step_metrics

    # (g) P0-5 OGBench visual-cube-single Gate Audit (GT probe R^2 >= 0.80 + arm/shadow saliency check)
    E_og, T1_og = ogbench_data["rgbs"].shape[:2]
    z_og = enc.encode_rgb_uint8(ogbench_data["rgbs"].reshape(-1, 224, 224, 3)).reshape(E_og, T1_og, 256, 384)
    cubes_og = ogbench_data["cubes"]  # (E, T+1, 3)
    ees_og = ogbench_data["ees"]

    n_og_tr = max(15, E_og // 2)
    og_probe_reg, og_probe_alpha = fit_linear_pose_probe(
        z_og[:n_og_tr].reshape(-1, 256, 384).cpu().numpy(),
        cubes_og[:n_og_tr].reshape(-1, 3).astype(np.float32),
    )
    # Also fit EE position probe to check arm-dominance vs cube readability
    og_ee_reg, og_ee_alpha = fit_linear_pose_probe(
        z_og[:n_og_tr].reshape(-1, 256, 384).cpu().numpy(),
        ees_og[:n_og_tr].reshape(-1, 3).astype(np.float32),
    )

    og_oracle: dict[str, Any] = {}
    for k in (1, 5, 15):
        max_t = T1_og - 1 - k
        if max_t < H - 1:
            continue
        pairs_og = [(ep, t) for ep in range(n_og_tr, E_og) for t in range(H - 1, max_t + 1)]
        rng_o = np.random.default_rng(202 + k)
        if len(pairs_og) > 160:
            ch = rng_o.choice(len(pairs_og), size=160, replace=False)
            pairs_og = [pairs_og[int(i)] for i in sorted(ch)]
        bk = torch.stack([z_og[ep, t - H + 1 : t + 1].reshape(H * 256, 384) for ep, t in pairs_og], dim=0)
        tg = torch.stack([z_og[ep, t + k] for ep, t in pairs_og], dim=0)
        pv = torch.stack([z_og[ep, t] for ep, t in pairs_og], dim=0)
        disps = np.array([float(np.linalg.norm(cubes_og[ep, t + k] - cubes_og[ep, t])) for ep, t in pairs_og], dtype=np.float32)
        cposes = np.array([cubes_og[ep, t + k] for ep, t in pairs_og], dtype=np.float32)
        eposes = np.array([ees_og[ep, t + k] for ep, t in pairs_og], dtype=np.float32)

        ltbl = loc_r3 if k == 1 else loc_r5
        yh_deb, _, _, sdiag_o = solve_local_sparse_oracle_batch(
            bk - bh_best, tg - b1_best, ltbl, top_k=16, n_iters=120
        )
        yh = yh_deb + b1_best
        mp_ps = ((pv - tg) ** 2).mean(dim=(1, 2)).cpu().numpy()
        mo_ps = ((yh - tg) ** 2).mean(dim=(1, 2)).cpu().numpy()
        lift_all = float(1.0 - mo_ps.mean() / max(mp_ps.mean(), 1e-12))
        m_act = disps > 0.01
        lift_act = float(1.0 - mo_ps[m_act].mean() / max(mp_ps[m_act].mean(), 1e-12)) if m_act.any() else float("nan")

        pr_cube = eval_linear_pose_probe(
            og_probe_reg, og_probe_alpha,
            {"gt_r2": tg.cpu().numpy(), "persistence_r2": pv.cpu().numpy(), "oracle_local_top16_r2": yh.cpu().numpy()},
            cposes, is_pusht_pose=False,
        )
        pr_ee = eval_linear_pose_probe(
            og_ee_reg, og_ee_alpha,
            {"gt_ee_r2": tg.cpu().numpy(), "oracle_ee_r2": yh.cpu().numpy()},
            eposes, is_pusht_pose=False,
        )
        og_oracle[f"k{k}"] = {
            "n_windows": int(len(pairs_og)),
            "n_cube_moved_gt1cm": int(m_act.sum()),
            "mean_cube_disp_m": float(disps.mean()),
            "max_cube_disp_m": float(disps.max()),
            "persistence_mse": float(mp_ps.mean()),
            "oracle_local_top16_mse": float(mo_ps.mean()),
            "persistence_lift_all": lift_all,
            "persistence_lift_cube_moved_gt1cm": lift_act,
            "cube_pose_probe": pr_cube,
            "ee_pose_probe": pr_ee,
            "solver_diag": sdiag_o,
        }

    elapsed = time.perf_counter() - t0
    return {
        "variant": variant,
        "source": enc.source,
        "elapsed_s": float(elapsed),
        "artifact_norms_pusht": {
            "p50": p50_norm,
            "p99": p99_norm,
            "p99_over_p50": float(p99_norm / max(p50_norm, 1e-6)),
            "max_over_p50": float(max_norm / max(p50_norm, 1e-6)),
            "outlier_frac_gt_3x_p50": outlier_frac,
        },
        "p0_1_bpe_and_halo_calibration": bpe_compare,
        "p0_1_bpe_k1_oracle_ablation": bpe_oracle_k1_ablation,
        "p0_2_pusht_oracle": pusht_oracle,
        "p0_2_pusht_large_rot_gt45": pusht_large_rot,
        "p0_2_pusht_ar_rollout_H15_H30": ar_rollout_audit,
        "p0_5_ogbench_visual_cube_audit": og_oracle,
        "_b_pe_best_tensor": b_pe_best,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="AR108-12 Phase-0.0 Upgraded Zero-Training Real-DINOv2 Hard-Kill Gate (Ext-Review #89 P0-1..P0-5)")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--n-pusht-episodes", type=int, default=120)
    ap.add_argument("--pusht-len", type=int, default=35)
    ap.add_argument("--pusht-frame-skip", type=int, default=5)
    ap.add_argument("--n-ogbench-episodes", type=int, default=50)
    ap.add_argument("--ogbench-len", type=int, default=35)
    ap.add_argument("--ogbench-frame-skip", type=int, default=3)
    ap.add_argument("--coco-zip", type=str, default="/root/autodl-pub/COCO2017/val2017.zip")
    ap.add_argument("--out", type=str, required=True)
    args = ap.parse_args()

    t_start = time.perf_counter()
    fp32_info = tier1_harness.enforce_strict_fp32(seed=args.seed, deterministic=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Phase-0.0 real DINOv2 gate")
    device = torch.device("cuda:0")
    print(f"[Phase-0.0 v2] Strict FP32 locked on {fp32_info['gpu_name']} (torch {fp32_info['torch_version']})", flush=True)

    # 1. Collect real Push-T trajectories + matched pixel-level OOD skins (Red, Stripe, WarmDim)
    print(f"[Phase-0.0 v2] Collecting {args.n_pusht_episodes} real Push-T episodes (len={args.pusht_len}, skip={args.pusht_frame_skip})...", flush=True)
    trajs_pt = collect_pusht_trajectories(
        n_episodes=args.n_pusht_episodes,
        episode_len=args.pusht_len,
        seed=args.seed,
        frame_skip=args.pusht_frame_skip,
        large_rot_ratio=0.5,
    )
    env_ren = PushTWorldEnv(render_size=224, frame_skip=args.pusht_frame_skip)
    E_pt = len(trajs_pt)
    T1_pt = args.pusht_len + 1
    rgb_id = np.zeros((E_pt, T1_pt, 224, 224, 3), dtype=np.uint8)
    rgb_ood_red = np.zeros((E_pt, T1_pt, 224, 224, 3), dtype=np.uint8)
    rgb_ood_stripe = np.zeros((E_pt, T1_pt, 224, 224, 3), dtype=np.uint8)
    rgb_ood_warm = np.zeros((E_pt, T1_pt, 224, 224, 3), dtype=np.uint8)
    bg_pure = np.zeros((E_pt, T1_pt, 256), dtype=bool)
    obj_mask = np.zeros((E_pt, T1_pt, 256), dtype=bool)
    states_pt = np.stack([tr["states"] for tr in trajs_pt], axis=0)

    for ep, tr in enumerate(trajs_pt):
        for t in range(T1_pt):
            st = tr["states"][t]
            img_i, m_i = env_ren.render_rgb_and_masks(skin="id", state=st, return_masks=True)
            rgb_id[ep, t] = img_i
            rgb_ood_red[ep, t] = env_ren.render_rgb_and_masks(skin="ood_color_red", state=st, return_masks=False)
            rgb_ood_stripe[ep, t] = env_ren.render_rgb_and_masks(skin="ood_texture_stripe", state=st, return_masks=False)
            rgb_ood_warm[ep, t] = env_ren.render_rgb_and_masks(skin="ood_lighting_warm_dim", state=st, return_masks=False)
            bg_pure[ep, t] = m_i["bg_pure"]
            obj_mask[ep, t] = m_i["obj_mask"]

    t0_check = tier1_harness.assert_zero_t0_leakage(
        {"id": states_pt[:, 0, :], "ood_color_red": states_pt[:, 0, :], "ood_texture_stripe": states_pt[:, 0, :]},
        atol=1e-6,
        window_name="t=0_pusht_physical_state",
    )
    parity_check = tier1_harness.assert_arm_parity(
        {
            "ARPT_WM_v1": {"action_dim": 2, "obs_dim": 256 * 384, "max_steps": args.pusht_len, "action_limit": 1.0, "control_hz": 10},
            "ARPT_WM_v2_Fast": {"action_dim": 2, "obs_dim": 256 * 384, "max_steps": args.pusht_len, "action_limit": 1.0, "control_hz": 10},
            "B0_DINOWM_ViT": {"action_dim": 2, "obs_dim": 256 * 384, "max_steps": args.pusht_len, "action_limit": 1.0, "control_hz": 10},
        }
    )

    pusht_data = {
        "rgb_id": rgb_id,
        "ood_color_red": rgb_ood_red,
        "ood_texture_stripe": rgb_ood_stripe,
        "ood_lighting_warm_dim": rgb_ood_warm,
        "bg_pure": bg_pure,
        "obj_mask": obj_mask,
        "states": states_pt,
    }

    # 2. Collect real OGBench visual-cube-single trajectories (fixed info keys!)
    print(f"[Phase-0.0 v2] Collecting {args.n_ogbench_episodes} real OGBench visual-cube-single episodes...", flush=True)
    ogbench_data = collect_ogbench_visual_cube_trajectories(
        n_episodes=args.n_ogbench_episodes,
        episode_len=args.ogbench_len,
        frame_skip=args.ogbench_frame_skip,
        seed=args.seed,
    )
    print(
        f"[Phase-0.0 v2] OGBench collected: active_moved_eps={ogbench_data['active_cube_moved_episodes']}/{ogbench_data['n_episodes']} "
        f"(GL={ogbench_data['mujoco_gl']})",
        flush=True,
    )

    # 3. Primary backbone: dinov2_vits14_reg (full suite), plus no-reg control: dinov2_vits14
    print("[Phase-0.0 v2] Evaluating primary backbone: dinov2_vits14_reg (full P0-1..P0-5 suite)...", flush=True)
    res_reg = evaluate_backbone_oracle("dinov2_vits14_reg", pusht_data, ogbench_data, device, coco_zip_path=args.coco_zip, run_full_suites=True)
    b_pe_reg = res_reg.pop("_b_pe_best_tensor")

    print("[Phase-0.0 v2] Evaluating no-register control backbone: dinov2_vits14...", flush=True)
    res_noreg = evaluate_backbone_oracle("dinov2_vits14", pusht_data, ogbench_data, device, coco_zip_path=args.coco_zip, run_full_suites=False)
    _ = res_noreg.pop("_b_pe_best_tensor")

    # 4. Strict FP32 Wall-Clock, Peak VRAM & SDPA Backend Audit (P0-4: v1 vs v2-fast vs B0)
    print("[Phase-0.0 v2] Running strict FP32 wall-clock & SDPA audit (v1 vs v2-fast vs B0)...", flush=True)
    timing_res = benchmark_fp32_wallclock_and_vram(device, b_pe_reg)

    # 5. Evaluate Upgraded Ext-Review #89 Hard-Kill Gate Criteria
    k1_top16 = res_reg["p0_2_pusht_oracle"]["k1"]["oracles"]["local_r3_top16"]
    k1_lift_dst = float(k1_top16["zone_lifts"]["lift_dst"])
    k1_lift_all = float(k1_top16["zone_lifts"]["lift_all"])
    k1_mirage_dst = float(res_reg["p0_2_pusht_oracle"]["k1"]["oracles"]["mirage_control_global_HP768"]["zone_lifts"]["lift_dst"])
    xapp_red_dst = float(res_reg["p0_2_pusht_oracle"]["k1"]["cross_app_transfer_from_id_top16"]["ood_color_red"]["zone_lifts"]["lift_dst"])
    xapp_stripe_dst = float(res_reg["p0_2_pusht_oracle"]["k1"]["cross_app_transfer_from_id_top16"]["ood_texture_stripe"]["zone_lifts"]["lift_dst"])
    xapp_warm_dst = float(res_reg["p0_2_pusht_oracle"]["k1"]["cross_app_transfer_from_id_top16"]["ood_lighting_warm_dim"]["zone_lifts"]["lift_dst"])

    lr_dst = float(res_reg["p0_2_pusht_large_rot_gt45"]["local_r5_top16_id"]["lift_dst"])
    lr_xred_dst = float(res_reg["p0_2_pusht_large_rot_gt45"]["local_r5_top16_cross_app_ood_red"]["lift_dst"])
    lr_probe_r2 = float(res_reg["p0_2_pusht_large_rot_gt45"]["pose_probe"]["oracle_local_top16_r2"])

    ar_h15_top16 = res_reg["p0_2_pusht_ar_rollout_H15_H30"]["local_r3_top16"]["H15"]
    ar_h15_top4 = res_reg["p0_2_pusht_ar_rollout_H15_H30"]["local_r3_top4"]["H15"]
    ar_h15_top1 = res_reg["p0_2_pusht_ar_rollout_H15_H30"]["local_r3_top1"]["H15"]

    best_bpe_k = res_reg["p0_2_pusht_oracle"]["selected_best_bpe"]
    gamma_best = float(res_reg["p0_1_bpe_and_halo_calibration"][best_bpe_k]["gamma_pe_mean"])

    og_gt_r2 = float(res_reg["p0_5_ogbench_visual_cube_audit"]["k1"]["cube_pose_probe"]["gt_r2"])
    og_k1_lift = float(res_reg["p0_5_ogbench_visual_cube_audit"]["k1"]["persistence_lift_all"])

    v1_ratio = float(timing_res["ARPT_WM_v1_4DBias_3xSort_vs_b0_official_train_ratio"])
    v2_ratio = float(timing_res["ARPT_WM_v2_FastNoSort_No4DBias_vs_b0_official_train_ratio"])

    gate_checks = {
        "gate1_pusht_k1_local_top16_lift_dst_ge_0.70": {
            "value_lift_dst": k1_lift_dst,
            "ref_lift_all": k1_lift_all,
            "mirage_HP768_lift_dst": k1_mirage_dst,
            "threshold": 0.70,
            "status": "PASS" if (math.isfinite(k1_lift_dst) and k1_lift_dst >= 0.70) else "FAIL",
        },
        "gate2_cross_app_ood_transfer_lift_dst_ge_0.50": {
            "ood_color_red_lift_dst": xapp_red_dst,
            "ood_texture_stripe_lift_dst": xapp_stripe_dst,
            "ood_lighting_warm_dim_lift_dst": xapp_warm_dst,
            "threshold": 0.50,
            "status": "PASS" if (math.isfinite(xapp_red_dst) and xapp_red_dst >= 0.50) else "FAIL",
        },
        "gate3_large_rot_gt45_local_top16_lift_dst_ge_0.55": {
            "value_lift_dst": lr_dst,
            "cross_app_ood_red_lift_dst": lr_xred_dst,
            "oracle_pose_probe_r2": lr_probe_r2,
            "threshold": 0.55,
            "status": "PASS" if (math.isfinite(lr_dst) and lr_dst >= 0.55) else "FAIL",
        },
        "gate4_ar_rollout_H15_no_collapse_or_gridlock": {
            "top16_H15_var_ret_obj": float(ar_h15_top16["var_retention_obj"]),
            "top16_H15_pose_r2": float(ar_h15_top16["pose_probe"]["ar_oracle_r2"]),
            "top16_H15_centroid_err_px": float(ar_h15_top16["pose_probe"]["ar_oracle_r2_centroid_err_px"]),
            "top4_H15_var_ret_obj": float(ar_h15_top4["var_retention_obj"]),
            "top4_H15_pose_r2": float(ar_h15_top4["pose_probe"]["ar_oracle_r2"]),
            "top1_H15_var_ret_obj": float(ar_h15_top1["var_retention_obj"]),
            "top1_H15_pose_r2": float(ar_h15_top1["pose_probe"]["ar_oracle_r2"]),
            "status": "PASS" if (
                max(float(ar_h15_top16["pose_probe"]["ar_oracle_r2"]), float(ar_h15_top4["pose_probe"]["ar_oracle_r2"]), float(ar_h15_top1["pose_probe"]["ar_oracle_r2"])) >= 0.60
                and max(float(ar_h15_top16["var_retention_obj"]), float(ar_h15_top4["var_retention_obj"]), float(ar_h15_top1["var_retention_obj"])) >= 0.50
            ) else "FAIL",
        },
        "gate5_gamma_pe_after_best_offline_bpe_le_0.60": {
            "selected_bpe": best_bpe_k,
            "gamma_pe_best": gamma_best,
            "gamma_pe_blank": float(res_reg["p0_1_bpe_and_halo_calibration"]["bpe_blank"]["gamma_pe_mean"]),
            "gamma_pe_nat": float(res_reg["p0_1_bpe_and_halo_calibration"]["bpe_nat"]["gamma_pe_mean"]),
            "gamma_pe_none": float(res_reg["p0_1_bpe_and_halo_calibration"]["bpe_none"]["gamma_pe_mean"]),
            "threshold": 0.60,
            "status": "PASS" if (math.isfinite(gamma_best) and gamma_best <= 0.60) else "FAIL",
        },
        "gate6_fp32_wallclock_ratio_le_1.05": {
            "v1_4DBias_3xSort_ratio_vs_b0_19M": v1_ratio,
            "v2_FastNoSort_No4DBias_ratio_vs_b0_19M": v2_ratio,
            "threshold": 1.05,
            "status": "PASS" if (min(v1_ratio, v2_ratio) <= 1.05) else "FAIL",
        },
        "advisory_p0_5_ogbench_cube_enable_gate_gt_r2_ge_0.80": {
            "dinov2_reg_cube_gt_r2": og_gt_r2,
            "ogbench_k1_local_top16_lift_all": og_k1_lift,
            "threshold": 0.80,
            "status": "ENABLE_OGBENCH" if (math.isfinite(og_gt_r2) and og_gt_r2 >= 0.80) else "DROP_OGBENCH_USE_DMC_ONLY",
        },
    }

    hard_gate_keys = [k for k in gate_checks if k.startswith("gate")]
    failed_gates = [k for k in hard_gate_keys if gate_checks[k]["status"] != "PASS"]
    verdict = "PASS_AWAIT_CONTROLLER_FOR_PHASE_0_1" if len(failed_gates) == 0 else "STOP_FALSIFIED_PROPOSAL"

    total_elapsed = time.perf_counter() - t_start
    payload = {
        "idea_id": "AR108-12",
        "stage": "phase_0_0_oracle_gate_v2_ext_review_89",
        "ext_review_89_patches_incorporated": ["P0-1", "P0-2", "P0-4", "P0-5"],
        "verdict": verdict,
        "failed_gates": failed_gates,
        "gate_checks": gate_checks,
        "elapsed_s": float(total_elapsed),
        "gpuh_used": float(total_elapsed / 3600.0),
        "fp32_and_hardware": fp32_info,
        "pre_gpu_assertions": {
            "zero_t0_leakage": t0_check,
            "arm_parity": parity_check,
        },
        "data_summary": {
            "pusht": {
                "n_episodes": E_pt,
                "episode_len": args.pusht_len,
                "frame_skip": args.pusht_frame_skip,
                "render_size": 224,
                "skins": ["id", "ood_color_red", "ood_texture_stripe", "ood_lighting_warm_dim"],
            },
            "ogbench": {
                "env_id": ogbench_data["env_id"],
                "mujoco_gl": ogbench_data["mujoco_gl"],
                "n_episodes": ogbench_data["n_episodes"],
                "episode_len": ogbench_data["episode_len"],
                "frame_skip": ogbench_data["frame_skip"],
                "active_cube_moved_episodes": ogbench_data["active_cube_moved_episodes"],
            },
            "b0_official_ckpt_status": "not_present_on_node_and_hf_404_skipped_zero_training_rule",
        },
        "backbones": {
            "dinov2_vits14_reg": res_reg,
            "dinov2_vits14": res_noreg,
        },
        "fp32_timing_audit": timing_res,
    }

    sha = tier1_harness.atomic_write_json_no_bom(args.out, payload)
    print(f"\n[Phase-0.0 v2] DONE in {total_elapsed:.1f}s ({total_elapsed/3600.0:.4f} GPUh) | VERDICT = {verdict}", flush=True)
    for gk, gv in gate_checks.items():
        print(f"  {gk}: {gv['status']} | {gv}", flush=True)
    print(f"[Phase-0.0 v2] Wrote {args.out} (sha256={sha[:16]}...)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
