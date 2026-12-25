#!/usr/bin/env python3
"""G20 Root-Cause Diagnostic: Test GaugeFlat-LAM vs B1 on NOISELESS curved Reacher-Hard physics.

Separates:
  - Hypothesis 1: Non-action visual/rendering residual swamping 1-step LAM MSE in DINOv2/pixels
  - Hypothesis 2: Fundamental failure of L_PT + L_Lie even on noiseless Markovian curved control-affine dynamics
"""
from __future__ import annotations

import os
import time

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import tier1_harness as th
from envs_gaugeflat import DMControlPixelEnv
from models_gaugeflat import (
    WorldModelArm,
    evaluate_gauge_identifiability_probes,
    lie_bracket_loss,
    parallel_transport_loss,
)


def run_noiseless_diag(seed: int = 101) -> None:
    th.enforce_strict_fp32(seed=seed, deterministic=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Collect noiseless true Markov state (cos q1, sin q1, cos q2, sin q2, dq1, dq2) from DMControl Reacher-Hard
    env = DMControlPixelEnv("reacher", "hard", img_size=64, action_repeat=2)
    rng = np.random.RandomState(seed)

    def collect(n_ep: int, ep_len: int, rho: float, off: int):
        zs, acts = [], []
        for ep in range(n_ep):
            env.reset(seed=off + ep)
            ep_a = env.sample_action_sequence(ep_len, rho=rho, rng=rng)
            ep_z = []
            for t in range(ep_len + 1):
                q = env._env.physics.data.qpos[:2].copy()
                v = env._env.physics.data.qvel[:2].copy()
                ep_z.append(np.array([np.cos(q[0]), np.sin(q[0]), np.cos(q[1]), np.sin(q[1]), v[0] * 0.2, v[1] * 0.2], dtype=np.float32))
                if t < ep_len:
                    env.step(ep_a[t], render=False)
            zs.append(np.stack(ep_z))
            acts.append(ep_a)
        return np.stack(zs), np.stack(acts)

    # Pass exact Markov state through a fixed smooth curved nonlinear embedding phi: R^6 -> R^32 (simulating noiseless curved VFM!)
    torch.manual_seed(20261225)
    phi = nn.Sequential(
        nn.Linear(6, 64),
        nn.Tanh(),
        nn.Linear(64, 32),
    ).to(device).eval()
    for p in phi.parameters():
        p.requires_grad_(False)

    for regime_name, rho, use_curved_phi in [
        ("noiseless_raw6_iid", 0.0, False),
        ("noiseless_curved32_iid", 0.0, True),
        ("noiseless_curved32_smooth", 0.85, True),
    ]:
        z_tr_raw, a_tr = collect(240, 35, rho, 1000)
        z_te_raw, a_te = collect(50, 35, rho, 5000)
        with torch.no_grad():
            if use_curved_phi:
                z_tr = phi(torch.from_numpy(z_tr_raw).to(device)).cpu().numpy()
                z_te = phi(torch.from_numpy(z_te_raw).to(device)).cpu().numpy()
            else:
                z_tr, z_te = z_tr_raw, z_te_raw
        d = z_tr.shape[-1]
        mu = z_tr.reshape(-1, d).mean(0)
        rms = float(np.sqrt(np.mean((z_tr.reshape(-1, d) - mu) ** 2)) + 1e-4)
        z_tr = (z_tr - mu) / rms
        z_te = (z_te - mu) / rms

        zt_tr = torch.from_numpy(z_tr[:, :-1].reshape(-1, d)).to(device)
        ztp1_tr = torch.from_numpy(z_tr[:, 1:].reshape(-1, d)).to(device)
        at_tr = torch.from_numpy(a_tr.reshape(-1, 2)).to(device)

        zt_te = torch.from_numpy(z_te[:, :-1].reshape(-1, d)).to(device)
        ztp1_te = torch.from_numpy(z_te[:, 1:].reshape(-1, d)).to(device)
        at_te = a_te.reshape(-1, 2)

        print(f"\n=== G20 DIAGNOSTIC: {regime_name} (d={d}, rho={rho}) ===")
        for arm in ["Oracle_ActionSup_AffineWM", "B1_Vanilla_ContLAM", "Veto1a_Additive_LAM", "GaugeFlat-LAM", "Abl_NoLie", "Abl_PT_RotOnly"]:
            th.enforce_strict_fp32(seed=seed, deterministic=True)
            model = WorldModelArm(arm, "A_dinov2", latent_dim=d, action_dim_true=2, frame_stack=1).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            n = zt_tr.shape[0]
            bs = 256
            model.train()
            step = 0
            for _ in range(80):
                perm = torch.randperm(n, device=device)
                for i in range(0, n - bs + 1, bs):
                    idx = perm[i : i + bs]
                    z1, z2 = zt_tr[idx], ztp1_tr[idx]
                    if model.is_oracle:
                        loss = F.mse_loss(model.predict_next(z1, at_tr[idx]), z2)
                    else:
                        u, _ = model.infer_latent_action(z1, z2)
                        j_t = model.fdm.j_net(z1) if model.is_control_affine else None
                        zhat = (model.fdm.drift_only(z1) + torch.matmul(j_t, u.unsqueeze(-1)).squeeze(-1)) if j_t is not None else model.predict_next(z1, u)
                        loss = F.mse_loss(zhat, z2) + 0.05 * model.sigreg(u)
                        if arm in ("GaugeFlat-LAM", "Abl_NoLie", "Abl_PT_RotOnly"):
                            l_pt, _ = parallel_transport_loss(
                                model.fdm.j_net, z1, z2, rot_only=(arm == "Abl_PT_RotOnly"),
                                use_conformal=(arm != "Abl_PT_RotOnly"), j_t_cached=j_t
                            )
                            loss = loss + 0.5 * l_pt
                        if arm == "GaugeFlat-LAM" and (step % 2 == 0):
                            l_lie, _ = lie_bracket_loss(model.fdm.j_net, z1, subsample=64)
                            loss = loss + 0.2 * l_lie
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    step += 1
            model.eval()
            with torch.no_grad():
                if model.is_oracle:
                    mse_te = float(F.mse_loss(model.predict_next(zt_te, torch.from_numpy(at_te).to(device)), ztp1_te).item())
                    print(f"  {arm:26s} | test_mse={mse_te:.6f}")
                    continue
                u_tr_np, _ = model.infer_latent_action(zt_tr, ztp1_tr)
                u_te_np, _ = model.infer_latent_action(zt_te, ztp1_te)
                mse_te = float(F.mse_loss(model.predict_next(zt_te, u_te_np), ztp1_te).item())
            pr = evaluate_gauge_identifiability_probes(
                zt_tr.cpu().numpy(), u_tr_np.cpu().numpy(), at_tr.cpu().numpy(),
                zt_te.cpu().numpy(), u_te_np.cpu().numpy(), at_te,
                device=device, seed=seed,
            )
            print(f"  {arm:26s} | test_mse={mse_te:.6f} | R2_lin={pr['r2_lin']:.3f} R2_cond={pr['r2_cond']:.3f} dR2={pr['delta_r2_gauge']:.3f}")


if __name__ == "__main__":
    run_noiseless_diag()
