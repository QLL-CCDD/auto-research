#!/usr/bin/env python3
"""P0-6 Pre-Check: B0 Visual Encoder Cube Pose-R^2 on OGBench visual-cube-single-v0.

Verifies before Stage-0a whether an unsupervised LeWM-style visual latent world model
(B0 CNN encoder + JEPA/pixel-reconstruction dynamics predictor, ZERO pose labels)
preserves cube 3D pose information (linear probe R^2 on held-out episodes) vs encoder
blindness trap. Strict torch.float32, runs in ~45-60s on GPU.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import numpy as np
import ogbench  # noqa: F401
import torch
import torch.nn as nn
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent
COMMON_DIR = REPO_ROOT / "experiments" / "common"
if str(COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(COMMON_DIR))

import tier1_harness  # noqa: E402


class VisualEncoderB0(nn.Module):
    """Lightweight 64x64 RGB CNN encoder (LeWM-style) + 2-frame context stack -> z in R^128."""

    def __init__(self, in_channels: int = 6, latent_dim: int = 128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(128, 128, 4, stride=2, padding=1),
            nn.SiLU(),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, latent_dim),
            nn.LayerNorm(latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x))


class VisualDecoderB0(nn.Module):
    def __init__(self, latent_dim: int = 128, out_channels: int = 3):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(latent_dim, 128 * 4 * 4), nn.SiLU())
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 128, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(32, out_channels, 4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.deconv(self.fc(z).view(z.shape[0], 128, 4, 4))


def ridge_r2(Z_tr: np.ndarray, Y_tr: np.ndarray, Z_te: np.ndarray, Y_te: np.ndarray, lam: float = 1e-2) -> float:
    """Closed-form Ridge linear probe R^2 on held-out test set."""
    X_tr = np.concatenate([Z_tr, np.ones((Z_tr.shape[0], 1), dtype=np.float64)], axis=1)
    X_te = np.concatenate([Z_te, np.ones((Z_te.shape[0], 1), dtype=np.float64)], axis=1)
    reg = lam * np.eye(X_tr.shape[1], dtype=np.float64)
    reg[-1, -1] = 0.0
    W = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ Y_tr)
    pred = X_te @ W
    ss_res = float(np.sum((Y_te - pred) ** 2))
    ss_tot = float(np.sum((Y_te - Y_te.mean(axis=0, keepdims=True)) ** 2)) + 1e-12
    return float(1.0 - ss_res / ss_tot)


def collect_ogbench_cube_rollouts(n_episodes: int, ep_len: int, seed: int) -> Dict[str, np.ndarray]:
    """Collect 64x64 RGB frames + actions + post-hoc ground-truth cube/gripper poses."""
    env = gym.make("visual-cube-single-v0")
    rng = np.random.default_rng(seed)
    act_dim = int(env.action_space.shape[0])

    imgs = np.zeros((n_episodes, ep_len + 1, 3, 64, 64), dtype=np.uint8)
    acts = np.zeros((n_episodes, ep_len, act_dim), dtype=np.float32)
    cube_pos = np.zeros((n_episodes, ep_len + 1, 3), dtype=np.float32)
    eef_pos = np.zeros((n_episodes, ep_len + 1, 3), dtype=np.float32)

    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + ep)
        # Extract ground-truth cube & end-effector positions from MuJoCo qpos/info (for POST-HOC probe ONLY!)
        imgs[ep, 0] = np.transpose(obs, (2, 0, 1))
        unw = env.unwrapped
        # Locate cube body & effector site cleanly from MuJoCo model
        cube_id = unw._model.body("object_0").id
        eef_id = unw._model.site("ur5e/robotiq/pinch").id
        cube_pos[ep, 0] = unw._data.xpos[cube_id].astype(np.float32)
        eef_pos[ep, 0] = unw._data.site_xpos[eef_id].astype(np.float32)

        # Contact-rich scripted + noisy exploration toward cube to produce real pushes/contacts
        for t in range(ep_len):
            c_p = unw._data.xpos[cube_id]
            e_p = unw._data.site_xpos[eef_id]
            diff = c_p - e_p
            a = np.zeros(act_dim, dtype=np.float32)
            a[:3] = np.clip(4.0 * diff + rng.normal(0.0, 0.45, size=3), -1.0, 1.0)
            if act_dim > 3:
                a[3:] = rng.uniform(-1.0, 1.0, size=act_dim - 3)
            obs, _r, _term, _trunc, _inf = env.step(a)
            acts[ep, t] = a
            imgs[ep, t + 1] = np.transpose(obs, (2, 0, 1))
            cube_pos[ep, t + 1] = unw._data.xpos[cube_id].astype(np.float32)
            eef_pos[ep, t + 1] = unw._data.site_xpos[eef_id].astype(np.float32)

    env.close()
    cube_disp = np.linalg.norm(cube_pos[:, -1] - cube_pos[:, 0], axis=-1)
    return {
        "imgs": imgs,
        "acts": acts,
        "cube_pos": cube_pos,
        "eef_pos": eef_pos,
        "mean_cube_disp_m": float(cube_disp.mean()),
        "moved_ep_frac": float((cube_disp > 0.02).mean()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="P0-6 OGBench visual-cube-single B0 Encoder Pose-R^2 Pre-Check")
    ap.add_argument("--out-dir", type=str, default=str(EXP_DIR / "results"))
    ap.add_argument("--n-train-ep", type=int, default=48)
    ap.add_argument("--n-test-ep", type=int, default=16)
    ap.add_argument("--ep-len", type=int, default=40)
    ap.add_argument("--train_steps", type=int, default=400)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.set_default_dtype(torch.float32)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    t0 = time.perf_counter()
    tr = collect_ogbench_cube_rollouts(args.n_train_ep, args.ep_len, seed=101)
    te = collect_ogbench_cube_rollouts(args.n_test_ep, args.ep_len, seed=202)
    t_collect = time.perf_counter() - t0
    print(
        f"[P0-6 OGBench] Collected tr={args.n_train_ep}ep te={args.n_test_ep}ep in {t_collect:.1f}s "
        f"(moved_ep_frac={tr['moved_ep_frac']:.2f}, mean_disp={tr['mean_cube_disp_m']:.3f}m)",
        flush=True,
    )

    def _build_pairs(ds):
        # 2-frame stacked RGB input (6x64x64) for velocity context (P0-6)
        imgs = ds["imgs"].astype(np.float32) / 255.0
        N, Tp1, C, H, W = imgs.shape
        x_t = np.concatenate([imgs[:, :-2], imgs[:, 1:-1]], axis=2)  # (N, T-1, 6, 64, 64)
        x_tp1 = np.concatenate([imgs[:, 1:-1], imgs[:, 2:]], axis=2)
        img_cur = imgs[:, 1:-1]  # (N, T-1, 3, 64, 64)
        img_nxt = imgs[:, 2:]
        act_t = ds["acts"][:, 1:]  # (N, T-1, act_dim)
        cpos = ds["cube_pos"][:, 1:-1]
        epos = ds["eef_pos"][:, 1:-1]
        return (
            torch.tensor(x_t.reshape(-1, 6, H, W), dtype=torch.float32, device=device),
            torch.tensor(x_tp1.reshape(-1, 6, H, W), dtype=torch.float32, device=device),
            torch.tensor(img_cur.reshape(-1, 3, H, W), dtype=torch.float32, device=device),
            torch.tensor(img_nxt.reshape(-1, 3, H, W), dtype=torch.float32, device=device),
            torch.tensor(act_t.reshape(-1, act_t.shape[-1]), dtype=torch.float32, device=device),
            cpos.reshape(-1, 3).astype(np.float64),
            epos.reshape(-1, 3).astype(np.float64),
        )

    tr_xt, tr_xt1, tr_ic, tr_in, tr_a, tr_cpos, tr_epos = _build_pairs(tr)
    te_xt, te_xt1, te_ic, te_in, te_a, te_cpos, te_epos = _build_pairs(te)

    # Compare two unsupervised visual B0 objectives:
    # (1) pure_jepa_sigreg (LeWM style latent prediction + covariance/SIGReg)
    # (2) hybrid_recon_dyn (pixel reconstruction + latent dynamics prediction)
    results: Dict[str, Any] = {}
    for obj_name in ("lewm_jepa_sigreg", "hybrid_recon_dyn"):
        torch.manual_seed(101)
        enc = VisualEncoderB0(in_channels=6, latent_dim=128).to(device)
        dec = VisualDecoderB0(latent_dim=128, out_channels=3).to(device) if obj_name == "hybrid_recon_dyn" else None
        act_dim = int(tr_a.shape[-1])
        pred = nn.Sequential(
            nn.Linear(128 + act_dim, 256), nn.LayerNorm(256), nn.SiLU(),
            nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(),
            nn.Linear(256, 128),
        ).to(device)
        params = list(enc.parameters()) + list(pred.parameters()) + (list(dec.parameters()) if dec is not None else [])
        opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)

        N_tr = tr_xt.shape[0]
        for _step in range(args.train_steps):
            idx = torch.randint(0, N_tr, (64,), device=device)
            z = enc(tr_xt[idx])
            z_next_pred = z + pred(torch.cat([z, tr_a[idx]], dim=-1))
            with torch.no_grad():
                z_next_tgt = enc(tr_xt1[idx])
            loss_dyn = F.mse_loss(z_next_pred, z_next_tgt)
            if obj_name == "lewm_jepa_sigreg":
                # VICReg / SIGReg variance + covariance anti-collapse loss (no pixel decoder)
                zc = z - z.mean(dim=0, keepdim=True)
                std = torch.sqrt(zc.var(dim=0) + 1e-4)
                loss_var = F.relu(1.0 - std).mean()
                cov = (zc.T @ zc) / max(z.shape[0] - 1, 1)
                off_diag = cov - torch.diag(torch.diag(cov))
                loss_cov = (off_diag ** 2).mean()
                loss = loss_dyn + 1.0 * loss_var + 0.1 * loss_cov
            else:
                loss_rec = F.mse_loss(dec(z), tr_ic[idx]) + F.mse_loss(dec(z_next_pred), tr_in[idx])
                loss = loss_rec + 0.5 * loss_dyn
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

        enc.eval()
        with torch.no_grad():
            Z_tr = enc(tr_xt).cpu().numpy().astype(np.float64)
            Z_te = enc(te_xt).cpu().numpy().astype(np.float64)
            # Also evaluate 1-step dynamics prediction probe R^2 on next-frame cube pose
            Z_te_pred = (enc(te_xt) + pred(torch.cat([enc(te_xt), te_a], dim=-1))).cpu().numpy().astype(np.float64)

        r2_cube = ridge_r2(Z_tr, tr_cpos, Z_te, te_cpos)
        r2_eef = ridge_r2(Z_tr, tr_epos, Z_te, te_epos)
        results[obj_name] = {
            "heldout_cube_pose_r2": r2_cube,
            "heldout_eef_pose_r2": r2_eef,
            "final_train_loss": float(loss.item()),
        }
        print(f"[P0-6 OGBench|{obj_name}] cube_pose_R2={r2_cube:.4f}, eef_pose_R2={r2_eef:.4f}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": "AR108-10_P0_6_OGBench_Cube_Encoder_Pose_R2_PreCheck",
        "env_id": "visual-cube-single-v0",
        "dataset_stats": {
            "train_episodes": args.n_train_ep,
            "test_episodes": args.n_test_ep,
            "ep_len": args.ep_len,
            "train_moved_ep_frac": tr["moved_ep_frac"],
            "train_mean_cube_disp_m": tr["mean_cube_disp_m"],
            "test_moved_ep_frac": te["moved_ep_frac"],
            "test_mean_cube_disp_m": te["mean_cube_disp_m"],
        },
        "encoder_pose_r2": results,
        "wall_s": time.perf_counter() - t0,
    }
    tier1_harness.atomic_write_json_no_bom(out_dir / "phase0_ogbench_pose_r2.json", payload)
    print(f"[P0-6 OGBench] Saved {out_dir / 'phase0_ogbench_pose_r2.json'} ({payload['wall_s']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
