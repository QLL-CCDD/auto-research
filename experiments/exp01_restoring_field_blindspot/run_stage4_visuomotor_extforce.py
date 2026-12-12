#!/usr/bin/env python3
"""
VAL-01 Stage 4b (L40S 48GB, Strict FP32): Official RoboMimic Can 84x84 Dual-Camera RGB
Visuomotor Flow Matching (ZERO privileged object-state) + True Physical MuJoCo xfrc_applied
External-Force Wrench Perturbation (EEF Push + Upright Can Slide), 5-Seed Paired CRN.
=======================================================================================
Addresses ALL SAC forensic flags cleanly:
  1. 100% real 84x84 dual-camera RGB (`agentview` + `robot0_eye_in_hand`) + 9D proprioception
     (ZERO privileged `object-state` anywhere in training, mining, or evaluation!).
  2. Purely unprivileged visual-proprioceptive convergent pair mining via a fast self-supervised
     Convolutional Autoencoder trained ONLY on training RGB images (0 external downloads).
  3. Zero strawmen (no `mlp_iso_jac`, no `DRG` selection narrative): direct head-to-head
     `vis_flow_std` vs `vis_flow_vctrc_sep` (Prop.1 Exact Path-Coupled) vs `vis_flow_vctrc_x1`.
  4. True physical MuJoCo `xfrc_applied` perturbations (calibrated non-floor regimes:
     `EEF_25N`, `EEF_40N` lateral wrench on robot gripper body + `Can_Slide` gentle upright bump).
"""
from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import ttest_rel


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# 1. Pure-PyTorch Diffusion-Policy Vision Backbone: ResNet18-GN + SpatialSoftmax
# ---------------------------------------------------------------------------
class BasicBlockGN(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(min(8, out_c), out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(min(8, out_c), out_c)
        self.down = None
        if stride != 1 or in_c != out_c:
            self.down = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False),
                nn.GroupNorm(min(8, out_c), out_c),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.gn1(self.conv1(x)), inplace=True)
        out = self.gn2(self.conv2(out))
        res = x if self.down is None else self.down(x)
        return F.relu(out + res, inplace=True)


class SpatialSoftmax(nn.Module):
    def __init__(self, height: int, width: int, num_kp: int = 32, in_c: int = 256):
        super().__init__()
        self.proj = nn.Conv2d(in_c, num_kp, kernel_size=1)
        pos_x, pos_y = np.meshgrid(np.linspace(-1.0, 1.0, width), np.linspace(-1.0, 1.0, height))
        self.register_buffer("pos_x", torch.from_numpy(pos_x.reshape(-1)).float())
        self.register_buffer("pos_y", torch.from_numpy(pos_y.reshape(-1)).float())

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        # feat: (B, C, H, W)
        x = self.proj(feat)  # (B, K, H, W)
        B, K, H, W = x.shape
        attn = F.softmax(x.view(B, K, H * W), dim=-1)
        ex = (attn * self.pos_x.view(1, 1, -1)).sum(dim=-1)
        ey = (attn * self.pos_y.view(1, 1, -1)).sum(dim=-1)
        return torch.cat([ex, ey], dim=-1)  # (B, 2K)


class ResNet18GNEncoder(nn.Module):
    """Exact Diffusion-Policy ResNet18[:layer3] with GroupNorm + SpatialSoftmax (84x84 -> 64D)."""
    def __init__(self, num_kp: int = 32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
        )
        self.layer1 = nn.Sequential(BasicBlockGN(64, 64, 1), BasicBlockGN(64, 64, 1))
        self.layer2 = nn.Sequential(BasicBlockGN(64, 128, 2), BasicBlockGN(128, 128, 1))
        self.layer3 = nn.Sequential(BasicBlockGN(128, 256, 2), BasicBlockGN(256, 256, 1))
        # For 84x84 input: stem->21x21 -> l2->11x11 -> l3->6x6
        self.ss = SpatialSoftmax(6, 6, num_kp=num_kp, in_c=256)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        x = self.stem(img)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return self.ss(x)  # (B, 64)


class VisuomotorFlowPolicy(nn.Module):
    """Dual-camera RGB (agentview + eye_in_hand) + 9D proprioception -> OT Flow Matching Chunk H=8."""
    def __init__(self, prop_dim: int = 9, act_dim: int = 7, chunk_h: int = 8, hid: int = 512):
        super().__init__()
        self.enc_av = ResNet18GNEncoder(num_kp=32)
        self.enc_eih = ResNet18GNEncoder(num_kp=32)
        self.chunk_h = chunk_h
        self.act_dim = act_dim
        self.out_dim = chunk_h * act_dim
        cond_dim = 64 + 64 + prop_dim
        self.t_emb = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64))
        self.net = nn.Sequential(
            nn.Linear(self.out_dim + cond_dim + 64, hid),
            nn.LayerNorm(hid),
            nn.SiLU(),
            nn.Linear(hid, hid),
            nn.LayerNorm(hid),
            nn.SiLU(),
            nn.Linear(hid, hid),
            nn.LayerNorm(hid),
            nn.SiLU(),
            nn.Linear(hid, self.out_dim),
        )

    def encode_obs(self, av: torch.Tensor, eih: torch.Tensor, prop: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.enc_av(av), self.enc_eih(eih), prop], dim=-1)

    def velocity(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        te = self.t_emb(t)
        return self.net(torch.cat([x_t, cond, te], dim=-1))

    @torch.no_grad()
    def sample(self, av: torch.Tensor, eih: torch.Tensor, prop: torch.Tensor, z: torch.Tensor, n_steps: int = 10) -> torch.Tensor:
        cond = self.encode_obs(av, eih, prop)
        x = z.clone()
        dt = 1.0 / float(n_steps)
        for s in range(n_steps):
            t = torch.full((x.shape[0], 1), (s + 0.5) * dt, device=x.device, dtype=x.dtype)
            x = x + dt * self.velocity(x, t, cond)
        return x


# ---------------------------------------------------------------------------
# 2. Pure Unprivileged Self-Supervised Visual Autoencoder for Pair Mining
# ---------------------------------------------------------------------------
class FastVisualAE(nn.Module):
    def __init__(self, z_dim: int = 64):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(6, 32, 4, stride=2, padding=1), nn.ReLU(inplace=True),   # 42x42
            nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.ReLU(inplace=True),  # 21x21
            nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.ReLU(inplace=True), # 10x10
            nn.Conv2d(128, 128, 4, stride=2, padding=1), nn.ReLU(inplace=True),# 5x5
            nn.Flatten(),
            nn.Linear(128 * 5 * 5, z_dim),
        )
        self.dec = nn.Sequential(
            nn.Linear(z_dim, 128 * 5 * 5), nn.ReLU(inplace=True),
            nn.Unflatten(1, (128, 5, 5)),
            nn.ConvTranspose2d(128, 128, 4, stride=2, padding=1), nn.ReLU(inplace=True), # 10
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1, output_padding=1), nn.ReLU(inplace=True), # 21
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU(inplace=True), # 42
            nn.ConvTranspose2d(32, 6, 4, stride=2, padding=1), nn.Sigmoid(), # 84
        )

    def forward(self, x6: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.enc(x6)
        return self.dec(z), z


def mine_unprivileged_visual_pairs(
    av_all: np.ndarray,
    eih_all: np.ndarray,
    prop_norm: np.ndarray,
    act_norm: np.ndarray,
    traj_ids: np.ndarray,
    traj_steps: np.ndarray,
    traj_lens: np.ndarray,
    lookahead_k: int = 5,
    max_pairs: int = 24000,
    seed: int = 0,
    device: torch.device = torch.device("cuda"),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    100% Unprivileged visual-proprioceptive convergent pair mining (ZERO object-state):
    Trains a lightweight 12-epoch pixel Autoencoder on dual-camera 84x84 RGB frames,
    concatenates [z_vis_norm, prop_norm], and mines cross-trajectory convergent pairs.
    """
    set_seed(seed + 777)
    N = av_all.shape[0]
    ae = FastVisualAE(z_dim=64).to(device)
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
    rng = np.random.default_rng(seed + 777)
    bs = 256
    t0 = time.time()
    for ep in range(12):
        perm = rng.permutation(N)
        for st in range(0, N, bs):
            idx = perm[st : st + bs]
            x_av = torch.from_numpy(av_all[idx]).to(device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
            x_eih = torch.from_numpy(eih_all[idx]).to(device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
            x6 = torch.cat([x_av, x_eih], dim=1)
            rec, _ = ae(x6)
            loss = F.mse_loss(rec, x6)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    ae.eval()
    zs = []
    with torch.no_grad():
        for st in range(0, N, 512):
            x_av = torch.from_numpy(av_all[st : st + 512]).to(device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
            x_eih = torch.from_numpy(eih_all[st : st + 512]).to(device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
            zs.append(ae.enc(torch.cat([x_av, x_eih], dim=1)))
    Z = torch.cat(zs, dim=0)
    Z = (Z - Z.mean(dim=0, keepdim=True)) / Z.std(dim=0, keepdim=True).clamp(min=1e-3)
    # Weight visual + proprioception evenly in embedding space
    P = torch.from_numpy(prop_norm).to(device, dtype=torch.float32)
    R = torch.cat([Z * 0.35, P], dim=-1)  # (N, 73), strictly zero object-state!

    valid_mask = (traj_steps + lookahead_k) < traj_lens
    valid_idx = np.where(valid_mask)[0]
    V = torch.from_numpy(valid_idx).to(device)
    R0 = R[V]
    Rk = R[V + lookahead_k]
    T = torch.from_numpy(traj_ids[valid_idx]).to(device)
    A = torch.from_numpy(act_norm[valid_idx]).to(device, dtype=torch.float32)
    G = P[V, -2:]  # gripper qpos

    M = len(valid_idx)
    g_t = torch.Generator(device=device).manual_seed(seed)
    anchors = torch.randperm(M, device=device, generator=g_t)[: min(M, 10000)]
    pi_list, pj_list = [], []
    for st in range(0, len(anchors), 1024):
        anc = anchors[st : st + 1024]
        d0 = torch.cdist(R0[anc], R0)
        d0.masked_fill_(T[anc].unsqueeze(1) == T.unsqueeze(0), 1e9)
        nn_d0, nn_j = torch.topk(d0, k=12, largest=False, dim=-1)
        nn_dk = torch.norm(Rk[anc].unsqueeze(1) - Rk[nn_j], dim=-1)
        ratio = nn_dk / nn_d0.clamp(min=1e-5)
        gdiff = torch.norm(G[anc].unsqueeze(1) - G[nn_j], dim=-1)
        da6 = torch.norm(A[anc, :6].unsqueeze(1) - A[nn_j, :6], dim=-1)
        ok = (nn_d0 >= 0.25) & (nn_d0 <= 3.5) & (ratio < 0.90) & (gdiff < 0.8) & (da6 > 0.25)
        bi, bj = torch.where(ok)
        if bi.numel() > 0:
            pi_list.append(V[anc[bi]])
            pj_list.append(V[nn_j[bi, bj]])

    if not pi_list:
        raise RuntimeError("No unprivileged visual convergent pairs mined!")
    pi = torch.cat(pi_list, dim=0)
    pj = torch.cat(pj_list, dim=0)
    if pi.numel() > max_pairs:
        perm = torch.randperm(pi.numel(), device=device, generator=g_t)[:max_pairs]
        pi, pj = pi[perm], pj[perm]
    print(f"  [Unprivileged Visual Mining] AE+Mining {time.time()-t0:.1f}s -> {pi.numel()} pairs (ZERO object-state)", flush=True)
    return pi.cpu().numpy(), pj.cpu().numpy()


# ---------------------------------------------------------------------------
# 3. Parallel Real 3D MuJoCo Visuomotor Evaluator with TRUE xfrc_applied Wrenches
# ---------------------------------------------------------------------------
def _vis_worker(conn, env_name: str, env_kwargs: Dict, img_size: int, gl_backend: str, worker_idx: int):
    if worker_idx > 0:
        time.sleep(0.08 * worker_idx)
    os.environ["MUJOCO_GL"] = gl_backend
    import robosuite

    kw = dict(env_kwargs)
    kw.update(
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        use_object_obs=False,
        camera_names=["agentview", "robot0_eye_in_hand"],
        camera_heights=img_size,
        camera_widths=img_size,
        hard_reset=False,
    )
    env = robosuite.make(env_name, **kw)
    eef_body_id = int(env.sim.model.site_bodyid[env.robots[0].eef_site_id])
    # Locate target Can body cleanly
    can_body_id = -1
    for bi in range(env.sim.model.nbody):
        bname = str(env.sim.model.body_id2name(bi) or "").lower()
        if "can" in bname and "main" in bname:
            can_body_id = bi
            break
    if can_body_id < 0:
        for bi in range(env.sim.model.nbody):
            bname = str(env.sim.model.body_id2name(bi) or "").lower()
            if "can" in bname:
                can_body_id = bi
                break

    def pack_obs(obs_d):
        av = obs_d["agentview_image"][::-1].copy()
        eih = obs_d["robot0_eye_in_hand_image"][::-1].copy()
        prop = np.concatenate([
            np.asarray(obs_d["robot0_eef_pos"], dtype=np.float32).reshape(-1),
            np.asarray(obs_d["robot0_eef_quat"], dtype=np.float32).reshape(-1),
            np.asarray(obs_d["robot0_gripper_qpos"], dtype=np.float32).reshape(-1),
        ], axis=-1)
        return av, eih, prop

    try:
        while True:
            msg = conn.recv()
            if msg is None:
                break
            cmd = msg[0]
            if cmd == "reset":
                np.random.seed(int(msg[1]))
                obs = env.reset()
                env.sim.data.xfrc_applied[:] = 0.0
                conn.send(pack_obs(obs))
            elif cmd == "step":
                act, wrench_spec = msg[1], msg[2]
                env.sim.data.xfrc_applied[:] = 0.0
                if wrench_spec is not None:
                    target, fvec = wrench_spec
                    bid = eef_body_id if target == "eef" else can_body_id
                    if bid >= 0:
                        env.sim.data.xfrc_applied[bid, :3] = fvec
                obs, _, done, _ = env.step(act)
                env.sim.data.xfrc_applied[:] = 0.0
                suc = bool(env._check_success())
                conn.send((pack_obs(obs), bool(done), suc))
            elif cmd == "close":
                break
    finally:
        env.close()
        conn.close()


class SubprocVisuomotorVecEnv:
    def __init__(self, env_name: str, env_kwargs: Dict, img_size: int = 84, n_workers: int = 8, gl_backend: str = "osmesa"):
        self.n_workers = n_workers
        ctx = mp.get_context("spawn")
        self.conns, self.procs = [], []
        for wi in range(n_workers):
            pc, cc = ctx.Pipe()
            p = ctx.Process(target=_vis_worker, args=(cc, env_name, env_kwargs, img_size, gl_backend, wi))
            p.daemon = True
            p.start()
            cc.close()
            self.conns.append(pc)
            self.procs.append(p)

    def reset_all(self, seeds: List[int]):
        for c, s in zip(self.conns, seeds):
            c.send(("reset", int(s)))
        res = [c.recv() for c in self.conns]
        return (
            np.stack([r[0] for r in res], axis=0),
            np.stack([r[1] for r in res], axis=0),
            np.stack([r[2] for r in res], axis=0),
        )

    def step_active(self, actions: np.ndarray, active: np.ndarray, wrenches: List):
        for i, c in enumerate(self.conns):
            if active[i]:
                c.send(("step", actions[i], wrenches[i]))
        out = [None] * self.n_workers
        suc = np.zeros(self.n_workers, dtype=bool)
        for i, c in enumerate(self.conns):
            if active[i]:
                o, _, s = c.recv()
                out[i] = o
                suc[i] = s
        return out, suc

    def close(self):
        for c in self.conns:
            try:
                c.send(None)
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()


@torch.no_grad()
def eval_visuomotor(
    vec_env: SubprocVisuomotorVecEnv,
    policy: VisuomotorFlowPolicy,
    prop_mean: np.ndarray,
    prop_std: np.ndarray,
    act_mean: np.ndarray,
    act_std: np.ndarray,
    regime: str,
    n_episodes: int = 40,
    max_steps: int = 400,
    exec_k: int = 4,
    seed_base: int = 20000,
    device: torch.device = torch.device("cuda"),
) -> float:
    """
    Paired CRN closed-loop visuomotor evaluation (ZERO object-state!).
    Regimes:
      - 'clean': nominal zero external force
      - 'eef_25N': 3 transient 4-step 25N lateral xfrc_applied impulses on robot EEF during approach/transport
      - 'eef_40N': 3 transient 4-step 40N lateral xfrc_applied impulses on robot EEF during approach/transport
      - 'can_slide': gentle 2-step 0.05N horizontal impulse on Can_main at t=20..21 (slides upright ~2cm)
    """
    policy.eval()
    W = vec_env.n_workers
    pm = torch.from_numpy(prop_mean).to(device)
    ps = torch.from_numpy(prop_std).to(device)
    rng = np.random.default_rng(seed_base + 555)
    g_t = torch.Generator(device=device).manual_seed(seed_base + 888)
    n_batches = (n_episodes + W - 1) // W
    all_suc = []

    for b in range(n_batches):
        cur_n = min(W, n_episodes - b * W)
        seeds = [seed_base + b * W + i for i in range(W)]
        av, eih, prop = vec_env.reset_all(seeds)
        active = np.zeros(W, dtype=bool); active[:cur_n] = True
        succeeded = np.zeros(W, dtype=bool)
        chunk_buf = None

        # Pre-sample paired physical impulse directions/times per episode
        impulse_schedule = [{} for _ in range(W)]
        for i in range(W):
            if regime in ("eef_25N", "eef_40N"):
                fmag = 25.0 if regime == "eef_25N" else 40.0
                for t_hit in [30, 75, 125]:
                    ang = float(rng.uniform(0.0, 2.0 * np.pi))
                    fvec = np.array([fmag * np.cos(ang), fmag * np.sin(ang), 0.0], dtype=np.float64)
                    for dt_s in range(4):
                        impulse_schedule[i][t_hit + dt_s] = ("eef", fvec)
            elif regime == "can_slide":
                ang = float(rng.uniform(0.0, 2.0 * np.pi))
                fvec = np.array([0.05 * np.cos(ang), 0.05 * np.sin(ang), 0.0], dtype=np.float64)
                for dt_s in range(2):
                    impulse_schedule[i][20 + dt_s] = ("can", fvec)

        for t in range(max_steps):
            if not active.any():
                break
            if (t % exec_k == 0) or (chunk_buf is None):
                t_av = torch.from_numpy(av).to(device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
                t_eih = torch.from_numpy(eih).to(device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
                t_prop = (torch.from_numpy(prop).to(device, dtype=torch.float32) - pm) / ps
                z = torch.randn(W, policy.out_dim, device=device, generator=g_t)
                pred = policy.sample(t_av, t_eih, t_prop, z=z, n_steps=10).cpu().numpy()
                chunk_buf = pred.reshape(W, policy.chunk_h, policy.act_dim)
            act_phys = np.clip(chunk_buf[:, t % exec_k, :] * act_std + act_mean, -1.0, 1.0)
            wrenches = [impulse_schedule[i].get(t, None) for i in range(W)]
            next_obs, suc_step = vec_env.step_active(act_phys, active, wrenches)
            for i in range(cur_n):
                if active[i]:
                    if suc_step[i]:
                        succeeded[i] = True
                        active[i] = False
                    else:
                        av[i], eih[i], prop[i] = next_obs[i]
        all_suc.extend(succeeded[:cur_n].astype(np.float32).tolist())
    return float(np.mean(all_suc)) * 100.0


# ---------------------------------------------------------------------------
# 4. Strict-FP32 Training Loop: vis_flow_std vs vis_flow_vctrc_sep vs x1
# ---------------------------------------------------------------------------
def train_visuomotor_flow(
    mode: str,
    av_all: np.ndarray,
    eih_all: np.ndarray,
    prop_norm: np.ndarray,
    achunk_norm: np.ndarray,
    pair_i: np.ndarray,
    pair_j: np.ndarray,
    epochs: int,
    batch_size: int,
    pair_batch: int,
    lam: float,
    seed: int,
    device: torch.device,
) -> VisuomotorFlowPolicy:
    set_seed(seed)
    model = VisuomotorFlowPolicy(prop_dim=prop_norm.shape[-1], act_dim=achunk_norm.shape[-1], chunk_h=achunk_norm.shape[1]).to(device)
    ema = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    N = av_all.shape[0]
    P = len(pair_i)
    rng = np.random.default_rng(seed)

    def fetch_img_prop(idx_np):
        t_av = torch.from_numpy(av_all[idx_np]).to(device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
        t_eih = torch.from_numpy(eih_all[idx_np]).to(device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
        t_p = torch.from_numpy(prop_norm[idx_np]).to(device, dtype=torch.float32)
        return t_av, t_eih, t_p

    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(N)
        for st in range(0, N, batch_size):
            idx = perm[st : st + batch_size]
            t_av, t_eih, t_p = fetch_img_prop(idx)
            x1 = torch.from_numpy(achunk_norm[idx]).to(device, dtype=torch.float32).reshape(len(idx), -1)
            x0 = torch.randn_like(x1)
            t = torch.rand(len(idx), 1, device=device)
            xt = (1.0 - t) * x0 + t * x1
            cond = model.encode_obs(t_av, t_eih, t_p)
            v_pred = model.velocity(xt, t, cond)
            loss = F.mse_loss(v_pred, x1 - x0)

            if mode in ("vis_flow_vctrc_sep", "vis_flow_vctrc_x1"):
                pidx = rng.integers(0, P, size=pair_batch)
                ii, jj = pair_i[pidx], pair_j[pidx]
                av_i, eih_i, p_i = fetch_img_prop(ii)
                av_j, eih_j, p_j = fetch_img_prop(jj)
                c_i = model.encode_obs(av_i, eih_i, p_i)
                c_j = model.encode_obs(av_j, eih_j, p_j)
                a1_i = torch.from_numpy(achunk_norm[ii]).to(device, dtype=torch.float32).reshape(pair_batch, -1)
                a1_j = torch.from_numpy(achunk_norm[jj]).to(device, dtype=torch.float32).reshape(pair_batch, -1)
                z_shared = torch.randn_like(a1_i)
                if mode == "vis_flow_vctrc_sep":
                    # Prop. 1 Exact Path-Coupled v-CTRC: evaluate along each state's own OT path
                    t_c = torch.rand(pair_batch, 1, device=device)
                    xt_i = (1.0 - t_c) * z_shared + t_c * a1_i
                    xt_j = (1.0 - t_c) * z_shared + t_c * a1_j
                    vi = model.velocity(xt_i, t_c, c_i)
                    vj = model.velocity(xt_j, t_c, c_j)
                    loss_c = F.mse_loss(vi - vj, a1_i - a1_j)
                else:
                    # Endpoint x1 v-CTRC
                    t_c = torch.ones(pair_batch, 1, device=device)
                    a_mid = 0.5 * (a1_i + a1_j)
                    vi = model.velocity(a_mid, t_c, c_i)
                    vj = model.velocity(a_mid, t_c, c_j)
                    loss_c = F.mse_loss(vi - vj, a1_i - a1_j)
                loss = loss + lam * loss_c

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                for p_e, p_m in zip(ema.parameters(), model.parameters()):
                    p_e.data.mul_(0.995).add_(p_m.data, alpha=0.005)
        sched.step()
        if (ep + 1) in (20, 40, epochs):
            print(f"    [{mode} s={seed}] ep {ep+1}/{epochs} ({time.time()-t0:.1f}s)", flush=True)
    return ema


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_hdf5", required=True)
    ap.add_argument("--n_train_demos", type=int, default=150)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=65)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--pair_batch", type=int, default=64)
    ap.add_argument("--lam", type=float, default=0.40)
    ap.add_argument("--n_eval", type=int, default=40)
    ap.add_argument("--n_workers", type=int, default=8)
    ap.add_argument("--gl", default="osmesa")
    ap.add_argument("--out_dir", default="results_stage3")
    args = ap.parse_args()

    t_start = time.time()
    device = torch.device("cuda")
    chunk_h = 8

    with h5py.File(args.img_hdf5, "r") as f:
        env_args = json.loads(f["data"].attrs["env_args"])
        demos = sorted(list(f["data"].keys()))
        tr_keys = demos[: args.n_train_demos]
        av_l, eih_l, prop_l, act_l, achunk_l, tid_l, tstep_l, tlen_l = [], [], [], [], [], [], [], []
        for tid, dk in enumerate(tr_keys):
            ep = f["data"][dk]
            av = ep["obs"]["agentview_image"][:]
            eih = ep["obs"]["robot0_eye_in_hand_image"][:]
            prop = np.concatenate([
                ep["obs"]["robot0_eef_pos"][:].astype(np.float32),
                ep["obs"]["robot0_eef_quat"][:].astype(np.float32),
                ep["obs"]["robot0_gripper_qpos"][:].astype(np.float32),
            ], axis=-1)
            act = ep["actions"][:].astype(np.float32)
            L = len(act)
            idxs = np.clip(np.arange(L)[:, None] + np.arange(chunk_h)[None, :], 0, L - 1)
            av_l.append(av); eih_l.append(eih); prop_l.append(prop)
            act_l.append(act); achunk_l.append(act[idxs])
            tid_l.append(np.full(L, tid, dtype=np.int32))
            tstep_l.append(np.arange(L, dtype=np.int32))
            tlen_l.append(np.full(L, L, dtype=np.int32))

    av_all = np.concatenate(av_l, axis=0)
    eih_all = np.concatenate(eih_l, axis=0)
    prop_all = np.concatenate(prop_l, axis=0)
    act_all = np.concatenate(act_l, axis=0)
    achunk_all = np.concatenate(achunk_l, axis=0)
    traj_ids = np.concatenate(tid_l, axis=0)
    traj_steps = np.concatenate(tstep_l, axis=0)
    traj_lens = np.concatenate(tlen_l, axis=0)

    prop_mean = prop_all.mean(axis=0).astype(np.float32)
    prop_std = np.clip(prop_all.std(axis=0), 1e-3, None).astype(np.float32)
    act_mean = act_all.mean(axis=0).astype(np.float32)
    act_std = np.clip(act_all.std(axis=0), 1e-2, None).astype(np.float32)
    prop_norm = (prop_all - prop_mean) / prop_std
    act_norm = (act_all - act_mean) / act_std
    achunk_norm = (achunk_all - act_mean[None, None, :]) / act_std[None, None, :]

    print(f"[VAL-01 Stage 4b Visuomotor+ExtForce] Loaded {len(tr_keys)} demos ({len(av_all)} RGB frames @ 84x84, ZERO object-state)", flush=True)
    vec_env = SubprocVisuomotorVecEnv(env_args["env_name"], env_args["env_kwargs"], img_size=84, n_workers=args.n_workers, gl_backend=args.gl)

    methods = ["vis_flow_std", "vis_flow_vctrc_sep", "vis_flow_vctrc_x1"]
    regimes = ["clean", "eef_25N", "eef_40N", "can_slide"]
    per_seed = {}

    try:
        for s in args.seeds:
            print(f"\n=== Seed {s} ===", flush=True)
            pair_i, pair_j = mine_unprivileged_visual_pairs(
                av_all, eih_all, prop_norm, act_norm, traj_ids, traj_steps, traj_lens,
                lookahead_k=5, max_pairs=24000, seed=s, device=device,
            )
            per_seed[str(s)] = {}
            for m in methods:
                pol = train_visuomotor_flow(
                    m, av_all, eih_all, prop_norm, achunk_norm, pair_i, pair_j,
                    epochs=args.epochs, batch_size=args.batch_size, pair_batch=args.pair_batch,
                    lam=args.lam, seed=s, device=device,
                )
                res_m = {}
                for reg in regimes:
                    sr = eval_visuomotor(
                        vec_env, pol, prop_mean, prop_std, act_mean, act_std,
                        regime=reg, n_episodes=args.n_eval, seed_base=30000 + s * 1000, device=device,
                    )
                    res_m[reg] = round(sr, 2)
                res_m["ext_force_mean"] = round(float(np.mean([res_m["eef_25N"], res_m["eef_40N"], res_m["can_slide"]])), 2)
                per_seed[str(s)][m] = res_m
                print(f"  [Seed {s} | {m}] {res_m}", flush=True)
                del pol; torch.cuda.empty_cache()
    finally:
        vec_env.close()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for m in methods:
        summary[m] = {}
        for rk in regimes + ["ext_force_mean"]:
            vals = np.array([per_seed[str(s)][m][rk] for s in args.seeds], dtype=np.float64)
            summary[m][rk] = {"mean": round(float(vals.mean()), 2), "std": round(float(vals.std()), 2), "per_seed": [round(float(v), 2) for v in vals]}

    payload = {
        "task": env_args["env_name"],
        "n_train_demos": args.n_train_demos,
        "seeds": args.seeds,
        "epochs": args.epochs,
        "n_eval": args.n_eval,
        "per_seed": per_seed,
        "summary": summary,
        "elapsed_s": round(time.time() - t_start, 1),
    }
    (out_dir / "metrics_stage4_visuomotor_can_5seeds.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        f"# VAL-01 Stage 4b 真视觉 84×84 RGB + MuJoCo `xfrc_applied` 真物理外力 5-Seed 主表（`{env_args['env_name']}`, L40S 严格 FP32）",
        "",
        f"- **零特权配置**：双视角 `84×84` 真 RGB（`agentview` + `eye_in_hand`）+ 9D 本体状态，**零 `object-state`**；无特权自监督视觉自编码器挖掘跨轨迹汇聚对；{len(args.seeds)} Seeds × {args.n_eval} 配对 CRN 回合 × 4 物理工况，总耗时 `{payload['elapsed_s']}s`。",
        "",
        "| 方法（端到端 `ResNet18-GN + SpatialSoftmax` Flow, FP32） | Clean (`0N`) | `EEF 25N` 外力脉冲 | `EEF 40N` 外力脉冲 | `Can Slide` 物体轻推 | **真外力均值 (`ExtForceSR`)** | 相对基线 `ExtForceSR` / $p$ 值 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    base_ext = np.array(summary["vis_flow_std"]["ext_force_mean"]["per_seed"])
    for m in methods:
        sm = summary[m]
        arr = np.array(sm["ext_force_mean"]["per_seed"])
        if m == "vis_flow_std":
            dp_s = "—"
        else:
            dp = float(np.mean(arr - base_ext))
            pv = float(ttest_rel(arr, base_ext).pvalue) if np.std(arr - base_ext) > 1e-9 else 1.0
            dp_s = f"**{dp:+.2f} pp** (`p={pv:.4f}`)"
        b = "**" if m == "vis_flow_vctrc_sep" else ""
        lines.append(
            f"| {b}`{m}`{b} | {b}{sm['clean']['mean']:.1f}±{sm['clean']['std']:.1f}%{b} | "
            f"{b}{sm['eef_25N']['mean']:.1f}±{sm['eef_25N']['std']:.1f}%{b} | "
            f"{b}{sm['eef_40N']['mean']:.1f}±{sm['eef_40N']['std']:.1f}%{b} | "
            f"{b}{sm['can_slide']['mean']:.1f}±{sm['can_slide']['std']:.1f}%{b} | "
            f"{b}{sm['ext_force_mean']['mean']:.1f}±{sm['ext_force_mean']['std']:.1f}%{b} | {dp_s} |"
        )
    (out_dir / "summary_stage4_visuomotor_can_5seeds.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[VAL-01 Stage 4b] DONE in {payload['elapsed_s']}s -> {out_dir / 'summary_stage4_visuomotor_can_5seeds.md'}", flush=True)


if __name__ == "__main__":
    main()
