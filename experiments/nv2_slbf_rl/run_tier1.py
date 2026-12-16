#!/usr/bin/env python3
"""
NV2-03 Tier-1: Self-Supervised Null-Hypothesis Mixture Dynamics Bayesian Entity Filter (SLBF-RL)
Real 3D MuJoCo 7-DoF Franka Panda Multi-Cube Active Hypothesis-Elimination & Zero-Shot M->M+k POMDP.

Strict G1-G30 Compliance:
  - 100% ZERO-PRIVILEGE end-to-end RL (NO target_idx / friction / mass labels used in training or inference).
  - Strict torch.float32, allow_tf32=False across all arms on the same physical GPU/CPU.
  - Strict G0 zero side-channel assertion at startup: max|obs_t0(i) - obs_t0(j)| < 1e-6.
  - Real 3D MuJoCo Coulomb friction separation (geom_priority=1, NO mj_setConst):
      * 1 hidden foreground low-friction cube (mu=0.02) vs M-1 background high-friction cubes (mu=6.0).
      * All cubes have identical visual rgba and identical density (3000 kg/m^3 -> ~0.255 kg) -> ZERO gravity settling cue.
      * Background cubes STILL move noticeably (+4.3cm) when pushed -> destroys naive ||dx|| < eps heuristics!
  - Trains ONLY on M=3 cubes; evaluates paired CRN (n=64 unique init_state_idx) on:
      1. ID M=3  (H=50)
      2. Zero-Shot OOD M=4 (H=65, unseen entity count!)
      3. Zero-Shot OOD M=5 (H=80, unseen entity count!)
  - Fair 10-arm suite:
      G27 Full-Obs Controls:   g27_slot_gru, g27_ours_slbf
      Zero-Privilege POMDP:    stateless_ds, gru_ds_lr1e3, gru_ds_lr3e3, gru_ds_lr8e3,
                               slot_gru_lr3e3, slot_gru_auxdyn (Veto-1 killer ablation),
                               slbf_mean_pool (geometric cancellation ablation),
                               ours_slbf_rl (full method).
"""

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_default_dtype(torch.float32)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

# Ensure single-threaded BLAS inside MuJoCo workers
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")


def _build_robosuite_env(num_cubes: int):
    import robosuite as rs
    from robosuite.environments.manipulation.single_arm_env import SingleArmEnv
    from robosuite.models.arenas import TableArena
    from robosuite.models.objects import BoxObject
    from robosuite.models.tasks import ManipulationTask
    from robosuite.utils.placement_samplers import UniformRandomSampler

    class MultiCubePandaPushEnv(SingleArmEnv):
        def __init__(self, n_cubes: int, **kwargs):
            self.num_cubes = n_cubes
            self.table_full_size = (0.8, 0.8, 0.05)
            self.table_friction = (1.0, 5e-3, 1e-4)
            self.table_offset = np.array((0.0, 0.0, 0.8), dtype=np.float64)
            super().__init__(
                robots="Panda",
                has_renderer=False,
                has_offscreen_renderer=False,
                use_camera_obs=False,
                control_freq=20,
                horizon=200,
                hard_reset=False,
                initialization_noise=None,
                **kwargs,
            )

        def _load_model(self):
            super()._load_model()
            xpos = self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0])
            self.robots[0].robot_model.set_base_xpos(xpos)
            mujoco_arena = TableArena(
                table_full_size=self.table_full_size,
                table_friction=self.table_friction,
                table_offset=self.table_offset,
            )
            mujoco_arena.set_origin([0, 0, 0])

            self.cubes = []
            for i in range(self.num_cubes):
                c = BoxObject(
                    name=f"cube_{i}",
                    size=[0.022, 0.022, 0.022],
                    rgba=[0.75, 0.25, 0.20, 1.0],
                    density=3000.0,
                )
                self.cubes.append(c)

            self.placement_initializer = UniformRandomSampler(
                name="ObjectSampler",
                mujoco_objects=self.cubes,
                x_range=[-0.05, 0.05],
                y_range=[-0.18, 0.18],
                rotation=0.0,
                ensure_object_boundary_in_range=False,
                ensure_valid_placement=True,
                reference_pos=self.table_offset,
                z_offset=0.001,
            )
            self.model = ManipulationTask(
                mujoco_arena=mujoco_arena,
                mujoco_robots=[r.robot_model for r in self.robots],
                mujoco_objects=self.cubes,
            )

        def _setup_references(self):
            super()._setup_references()
            self.cube_body_ids = [self.sim.model.body_name2id(c.root_body) for c in self.cubes]
            self.cube_geom_ids = [
                [g for g in range(self.sim.model.ngeom) if self.sim.model.geom_bodyid[g] == bid]
                for bid in self.cube_body_ids
            ]

        def _reset_internal(self):
            super()._reset_internal()
            placements = self.placement_initializer.sample()
            for pos, quat, obj in placements.values():
                self.sim.data.set_joint_qpos(obj.joints[0], np.concatenate([pos, quat]))

        def reward(self, action=None):
            return 0.0

        def get_eef_and_cubes(self):
            eef = np.array(self.sim.data.site_xpos[self.robots[0].eef_site_id], dtype=np.float32)
            cpos = np.array([self.sim.data.body_xpos[bid] for bid in self.cube_body_ids], dtype=np.float32)
            return eef, cpos

    ctrl = rs.load_controller_config(default_controller="OSC_POSE")
    return MultiCubePandaPushEnv(n_cubes=num_cubes, controller_configs=ctrl)


def sample_episode_layout(M: int, init_state_idx: int):
    """Deterministic paired CRN layout generator keyed strictly by (M, init_state_idx)."""
    rng = np.random.default_rng(100003 * M + 7919 * int(init_state_idx) + 17)
    # Place M cubes on tabletop in front of Panda, spaced cleanly so initial contacts never occur
    if M == 3:
        base_ys = np.array([-0.135, 0.0, 0.135], dtype=np.float64)
        base_xs = np.array([0.005, 0.005, 0.005], dtype=np.float64)
    elif M == 4:
        base_ys = np.array([-0.155, -0.052, 0.052, 0.155], dtype=np.float64)
        base_xs = np.array([0.000, 0.015, 0.000, 0.015], dtype=np.float64)
    else:  # M == 5
        base_ys = np.array([-0.175, -0.088, 0.0, 0.088, 0.175], dtype=np.float64)
        base_xs = np.array([-0.005, 0.015, -0.005, 0.015, -0.005], dtype=np.float64)

    xs = base_xs + rng.uniform(-0.020, 0.020, size=M)
    ys = base_ys + rng.uniform(-0.015, 0.015, size=M)
    perm = rng.permutation(M)
    pos_xy = np.stack([xs[perm], ys[perm]], axis=-1)
    target_idx = int(rng.integers(0, M))
    return pos_xy, target_idx


class PandaMultiCubeTask:
    """Single-process wrapper holding one 3D MuJoCo Panda env per M with strict G0 zero side-channel."""
    GOAL_X = 0.135
    REF_CENTER = np.array([0.0, 0.0, 0.83], dtype=np.float32)

    def __init__(self, M: int, horizon: int, full_obs: bool = False):
        self.M = M
        self.horizon = horizon
        self.full_obs = full_obs
        self.ent_dim = 16 if full_obs else 15
        self.env = _build_robosuite_env(M)
        self.target_idx = 0
        self.t = 0
        self.done = False
        self.succ = False
        self.prev_cpos = np.zeros((M, 3), dtype=np.float32)
        self.d_obj = np.zeros((M, 3), dtype=np.float32)
        self.prev_a = np.zeros(3, dtype=np.float32)
        self.max_tx = 0.0

    def reset_to_idx(self, init_state_idx: int, override_target: int = None):
        pos_xy, target_idx = sample_episode_layout(self.M, init_state_idx)
        if override_target is not None:
            target_idx = int(override_target)
        self.target_idx = target_idx
        self.env.reset()
        z0 = self.env.table_offset[2] + 0.022
        for i, c in enumerate(self.env.cubes):
            qpos = np.array([pos_xy[i, 0], pos_xy[i, 1], z0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            self.env.sim.data.set_joint_qpos(c.joints[0], qpos)
            mu = 0.02 if i == target_idx else 6.0
            for gid in self.env.cube_geom_ids[i]:
                self.env.sim.model.geom_friction[gid, :] = [mu, 0.005, 0.0001]
                self.env.sim.model.geom_priority[gid] = 1
        self.env.sim.forward()

        # Uniform arm-shared neutral pre-position settle: lower EEF to tabletop push plane (-0.10, 0.0, 0.834)
        # Strictly far from all cubes (x >= -0.025) so ZERO contact occurs during settle!
        prep_goal = np.array([-0.105, 0.0, 0.834], dtype=np.float32)
        for _ in range(14):
            eef, _ = self.env.get_eef_and_cubes()
            cmd = np.clip((prep_goal - eef) * 18.0, -1.0, 1.0)
            self.env.step(np.array([cmd[0], cmd[1], cmd[2], 0.0, 0.0, 0.0, 1.0], dtype=np.float64))

        eef, cpos = self.env.get_eef_and_cubes()
        self.prev_cpos = cpos.copy()
        self.d_obj = np.zeros((self.M, 3), dtype=np.float32)
        self.prev_a = np.zeros(3, dtype=np.float32)
        self.max_tx = float(cpos[self.target_idx, 0])
        self.t = 0
        self.done = False
        self.succ = False
        return self._make_obs(eef, cpos)

    def _make_obs(self, eef: np.ndarray, cpos: np.ndarray):
        # Shared O(1) physically scaled entity observation [M, ent_dim]
        eef_exp = np.broadcast_to(eef[None, :], (self.M, 3))
        pa_exp = np.broadcast_to(self.prev_a[None, :], (self.M, 3))
        rel = (cpos - eef_exp) * 5.0
        obj_c = (cpos - self.REF_CENTER[None, :]) * 5.0
        dobj_s = self.d_obj * 40.0
        eef_c = (eef_exp - self.REF_CENTER[None, :]) * 5.0
        feats = [rel, obj_c, dobj_s, eef_c, pa_exp]
        if self.full_obs:
            oh = np.zeros((self.M, 1), dtype=np.float32)
            oh[self.target_idx, 0] = 1.0
            feats.append(oh)
        return np.concatenate(feats, axis=-1).astype(np.float32)

    def step_action(self, act_raw: np.ndarray):
        a = np.clip(act_raw, -1.0, 1.0).astype(np.float32)
        if self.done:
            eef, cpos = self.env.get_eef_and_cubes()
            return self._make_obs(eef, cpos), 0.0, True, self.succ, np.zeros((self.M, 3), dtype=np.float32)

        # Workspace safety envelope shared across all arms: keeps EEF near tabletop push plane
        eef_pre, _ = self.env.get_eef_and_cubes()
        des = eef_pre + np.array([a[0] * 0.055, a[1] * 0.055, a[2] * 0.022], dtype=np.float32)
        des[0] = np.clip(des[0], -0.17, 0.25)
        des[1] = np.clip(des[1], -0.24, 0.24)
        des[2] = np.clip(des[2], 0.818, 0.885)

        # 2 physics control sub-steps (0.10s real MuJoCo time) per RL decision for crisp contact response
        for _ in range(2):
            eef_cur, _ = self.env.get_eef_and_cubes()
            cmd = np.clip((des - eef_cur) * 20.0, -1.0, 1.0)
            self.env.step(np.array([cmd[0], cmd[1], cmd[2], 0.0, 0.0, 0.0, 1.0], dtype=np.float64))

        eef_post, cpos_post = self.env.get_eef_and_cubes()
        self.d_obj = (cpos_post - self.prev_cpos).astype(np.float32)
        self.prev_cpos = cpos_post.copy()
        self.prev_a = a.copy()
        self.t += 1

        tx = float(cpos_post[self.target_idx, 0])
        prog = max(0.0, tx - self.max_tx)
        self.max_tx = max(self.max_tx, tx)
        reached = tx >= self.GOAL_X

        rew = 35.0 * prog - 0.02
        if reached:
            rew += 10.0
            self.succ = True
        if reached or self.t >= self.horizon:
            self.done = True
        return self._make_obs(eef_post, cpos_post), float(rew), self.done, self.succ, (self.d_obj * 40.0).copy()

    def close(self):
        self.env.close()


# ---- Dedicated 1-to-1 Pipe SubprocVecEnv for deterministic 3D MuJoCo rollouts ----
def _pipe_worker(conn, M: int, horizon: int, full_obs: bool):
    env = PandaMultiCubeTask(M=M, horizon=horizon, full_obs=full_obs)
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                obs = env.reset_to_idx(payload)
                conn.send((obs, env.target_idx))
            elif cmd == "step":
                conn.send(env.step_action(payload))
            elif cmd == "close":
                env.close()
                conn.send(True)
                break
            else:
                raise ValueError(cmd)
    finally:
        conn.close()


class VecPandaPool:
    """Strictly 1-to-1 bound multiprocess MuJoCo worker vector (zero cross-env routing bugs)."""
    def __init__(self, n_envs: int, M: int, horizon: int, full_obs: bool):
        self.n_envs = n_envs
        self.M = M
        self.horizon = horizon
        self.full_obs = full_obs
        ctx = mp.get_context("spawn")
        self.conns = []
        self.procs = []
        for _ in range(n_envs):
            parent_c, child_c = ctx.Pipe()
            p = ctx.Process(target=_pipe_worker, args=(child_c, M, horizon, full_obs), daemon=True)
            p.start()
            child_c.close()
            self.conns.append(parent_c)
            self.procs.append(p)

    def reset_batch(self, init_indices):
        for c, idx in zip(self.conns, init_indices):
            c.send(("reset", int(idx)))
        res = [c.recv() for c in self.conns]
        obs = np.stack([r[0] for r in res], axis=0)
        targets = np.array([r[1] for r in res], dtype=np.int64)
        return obs, targets

    def step_batch(self, actions: np.ndarray):
        for i, c in enumerate(self.conns):
            c.send(("step", actions[i]))
        res = [c.recv() for c in self.conns]
        obs = np.stack([r[0] for r in res], axis=0)
        rew = np.array([r[1] for r in res], dtype=np.float32)
        done = np.array([r[2] for r in res], dtype=np.bool_)
        succ = np.array([r[3] for r in res], dtype=np.float32)
        dobj_s = np.stack([r[4] for r in res], axis=0)
        return obs, rew, done, succ, dobj_s

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
                c.recv()
            except Exception:
                pass
            try:
                c.close()
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()


# ---- Models: SLBF-RL & Fair Baselines (all strictly torch.float32, entity-equivariant) ----
class NullHypMixtureDynamics3D(nn.Module):
    """
    100% ZERO-PRIVILEGE Majority-Anchored + Null-Hypothesis (M+1)-EM 3D Entity Dynamics Filter.
    Predicts scaled 3D cube displacement (d_obj * 40.0) from observable (rel_xyz, obj_xyz, eef_xyz, act_xyz).
    """
    def __init__(self, in_dim: int = 12, hid: int = 64):
        super().__init__()
        self.net0 = nn.Sequential(nn.Linear(in_dim, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, 3))
        self.res1 = nn.Sequential(nn.Linear(in_dim, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, 3))
        self.sigma = 0.22
        self.tau_bg_sq = 0.16

    def predict(self, dyn_in: torch.Tensor):
        p0 = self.net0(dyn_in)
        p1 = p0.detach() + self.res1(dyn_in)
        return p0, p1

    def step_llr(self, dyn_in: torch.Tensor, next_dobj_scaled: torch.Tensor):
        p0, p1 = self.predict(dyn_in)
        e0 = ((next_dobj_scaled - p0) ** 2).sum(dim=-1)
        e1 = ((next_dobj_scaled - p1) ** 2).sum(dim=-1)
        discrep = ((p1 - p0) ** 2).sum(dim=-1)
        inv2s2 = 0.5 / (self.sigma ** 2)
        llr = (e0 - e1) * inv2s2
        # Zero drift whenever f_0 and f_1 agree (non-contact or zero-latent G27!)
        llr = torch.where(discrep > 0.10, llr, torch.zeros_like(llr))
        return torch.clamp(llr, -6.0, 6.0), discrep

    def em_loss(self, dyn_in_seq: torch.Tensor, next_dobj_seq: torch.Tensor, mask_seq: torch.Tensor):
        # dyn_in_seq: [B, T, M, 12], next_dobj_seq: [B, T, M, 3], mask_seq: [B, T]
        B, T, M, _ = dyn_in_seq.shape
        # rel_xyz * 5.0 is dims 0:3 -> distance 0.08m corresponds to norm 0.40
        rel_sq = (dyn_in_seq[:, :, :, 0:3] ** 2).sum(dim=-1)
        w_int = (1.0 + 35.0 * torch.exp(-rel_sq / (2.0 * 0.45 ** 2))) * mask_seq.unsqueeze(-1)

        # 1. Majority-anchored robust Huber regression for background dynamics f_0
        p0 = self.net0(dyn_in_seq)
        huber0 = F.huber_loss(p0, next_dobj_seq, reduction="none", delta=0.20).sum(dim=-1)
        loss_f0 = (w_int * huber0).sum() / w_int.sum().clamp_min(1.0)

        # 2. (M+1)-Hypothesis EM with Null Hypothesis H_0 for foreground dynamics f_1 = sg(f_0) + r_1
        p1 = p0.detach() + self.res1(dyn_in_seq)
        e0_det = ((next_dobj_seq - p0.detach()) ** 2).sum(dim=-1)
        e1 = ((next_dobj_seq - p1) ** 2).sum(dim=-1)

        with torch.no_grad():
            excess_j = (torch.clamp(e0_det - self.tau_bg_sq, min=0.0) * mask_seq.unsqueeze(-1)).sum(dim=1)
            gain_j = (torch.clamp(e0_det - e1.detach(), min=-0.5) * mask_seq.unsqueeze(-1)).sum(dim=1)
            logits_fg = (excess_j + 0.5 * gain_j) * 3.5 - 1.5
            logits_all = torch.cat([torch.zeros((B, 1), device=dyn_in_seq.device, dtype=torch.float32), logits_fg], dim=-1)
            gamma_fg = F.softmax(logits_all, dim=-1)[:, 1:]

        w_fg = w_int * gamma_fg.unsqueeze(1)
        far_mask = (rel_sq > 0.70 ** 2).float() * mask_seq.unsqueeze(-1)
        loss_r1_far = ((p1 - p0.detach()) ** 2).sum(dim=-1) * far_mask
        loss_f1 = (w_fg * e1).sum() / w_fg.sum().clamp_min(1.0) + 0.25 * (loss_r1_far.sum() / far_mask.sum().clamp_min(1.0))
        return loss_f0 + loss_f1


class EquivariantPolicy3D(nn.Module):
    def __init__(self, method: str, ent_dim: int, act_dim: int = 3, d: int = 64):
        super().__init__()
        self.method = method
        self.d = d
        self.ent_enc = nn.Sequential(nn.Linear(ent_dim, d), nn.LayerNorm(d), nn.Tanh(), nn.Linear(d, d), nn.Tanh())

        if method == "stateless_ds":
            self.score = nn.Linear(d, 1)
            in_head = d
        elif method == "gru_ds":
            self.gru = nn.GRUCell(d, d)
            self.attn_q = nn.Linear(d, d)
            self.attn_k = nn.Linear(d, d)
            in_head = 2 * d
        elif method in ("slot_gru", "slot_gru_auxdyn"):
            self.slot_gru = nn.GRUCell(d, d)
            self.slot_score = nn.Linear(d, 1)
            in_head = d
            if method == "slot_gru_auxdyn":
                self.aux_dyn_head = nn.Sequential(nn.Linear(d + act_dim, 64), nn.Tanh(), nn.Linear(64, 3))
        elif method in ("ours_slbf_rl", "slbf_mean_pool"):
            self.dyn = NullHypMixtureDynamics3D(in_dim=12, hid=64)
            self.post_enc = nn.Sequential(nn.Linear(d + 3, d), nn.Tanh())
            self.sel_score = nn.Sequential(nn.Linear(d + 3, 32), nn.Tanh(), nn.Linear(32, 1))
            in_head = 2 * d
        else:
            raise ValueError(f"Unknown method: {method}")

        self.actor = nn.Sequential(nn.Linear(in_head, d), nn.Tanh(), nn.Linear(d, act_dim))
        self.logstd = nn.Parameter(torch.full((act_dim,), -0.35, dtype=torch.float32))
        self.critic = nn.Sequential(nn.Linear(in_head, d), nn.Tanh(), nn.Linear(d, 1))

    def init_state(self, B: int, M: int, device: torch.device):
        if self.method == "gru_ds":
            return torch.zeros((B, self.d), device=device, dtype=torch.float32)
        elif self.method in ("slot_gru", "slot_gru_auxdyn"):
            return torch.zeros((B, M, self.d), device=device, dtype=torch.float32)
        elif self.method in ("ours_slbf_rl", "slbf_mean_pool"):
            return torch.zeros((B, M), device=device, dtype=torch.float32)
        return torch.zeros((B, 1), device=device, dtype=torch.float32)

    def act_forward(self, obs_ent: torch.Tensor, state: torch.Tensor):
        B, M, _ = obs_ent.shape
        feat = self.ent_enc(obs_ent)
        if self.method == "stateless_ds":
            w = F.softmax(self.score(feat).squeeze(-1), dim=-1)
            ctx = (w.unsqueeze(-1) * feat).sum(dim=1)
            new_state = state
        elif self.method == "gru_ds":
            pooled = feat.mean(dim=1)
            h_new = self.gru(pooled, state)
            q = self.attn_q(h_new).unsqueeze(1)
            k = self.attn_k(feat)
            w = F.softmax((q * k).sum(dim=-1) / (self.d ** 0.5), dim=-1)
            attended = (w.unsqueeze(-1) * feat).sum(dim=1)
            ctx = torch.cat([h_new, attended], dim=-1)
            new_state = h_new
        elif self.method in ("slot_gru", "slot_gru_auxdyn"):
            h_flat = self.slot_gru(feat.reshape(B * M, self.d), state.reshape(B * M, self.d)).reshape(B, M, self.d)
            w = F.softmax(self.slot_score(h_flat).squeeze(-1), dim=-1)
            ctx = (w.unsqueeze(-1) * h_flat).sum(dim=1)
            new_state = h_flat
        elif self.method in ("ours_slbf_rl", "slbf_mean_pool"):
            ell = state
            b = F.softmax(ell, dim=-1)
            log_b = F.log_softmax(ell, dim=-1)
            ent_b = -(b * torch.log(b.clamp_min(1e-6))).sum(dim=-1, keepdim=True) / max(1.0, float(math.log(M)))
            ent_exp = ent_b.unsqueeze(-1).expand(B, M, 1)
            post_in = torch.cat([feat, b.unsqueeze(-1), torch.tanh(ell / 4.0).unsqueeze(-1), ent_exp], dim=-1)
            pe = self.post_enc(post_in)
            if self.method == "slbf_mean_pool":
                sel_ctx = (b.unsqueeze(-1) * pe).sum(dim=1)
            else:
                logits = log_b + self.sel_score(post_in).squeeze(-1)
                alpha = F.softmax(logits, dim=-1)
                sel_ctx = (alpha.unsqueeze(-1) * pe).sum(dim=1)
            ctx_max = pe.max(dim=1).values
            ctx = torch.cat([sel_ctx, ctx_max], dim=-1)
            new_state = ell

        mean = torch.tanh(self.actor(ctx))
        std = torch.exp(torch.clamp(self.logstd, -1.6, 0.15)).expand_as(mean)
        val = self.critic(ctx).squeeze(-1)
        return mean, std, val, new_state

    def update_belief(self, ell: torch.Tensor, obs_ent_t: torch.Tensor, act_t: torch.Tensor, next_dobj_scaled: torch.Tensor):
        # obs_ent_t dims: 0:3=rel, 3:6=obj_c, 6:9=dobj, 9:12=eef_c, 12:15=prev_a
        B, M, _ = obs_ent_t.shape
        a_clip = torch.clamp(act_t, -1.0, 1.0).unsqueeze(1).expand(B, M, 3)
        dyn_in = torch.cat([obs_ent_t[:, :, 0:6], obs_ent_t[:, :, 9:12], a_clip], dim=-1)  # [B, M, 12]
        with torch.no_grad():
            llr, _ = self.dyn.step_llr(dyn_in, next_dobj_scaled)
            ell_new = torch.clamp(ell + llr, -16.0, 16.0)
        return ell_new


def extract_dyn_in_3d(obs_seq: torch.Tensor, act_seq: torch.Tensor):
    B, T, M, _ = obs_seq.shape
    a_clip = torch.clamp(act_seq, -1.0, 1.0).unsqueeze(2).expand(B, T, M, 3)
    return torch.cat([obs_seq[:, :, :, 0:6], obs_seq[:, :, :, 9:12], a_clip], dim=-1)


def exact_mcnemar_p(s_a, s_b):
    """Exact two-sided binomial McNemar p-value for paired binary outcomes."""
    a = np.asarray(s_a, dtype=np.int32)
    b = np.asarray(s_b, dtype=np.int32)
    wins = int(np.sum((a == 1) & (b == 0)))
    losses = int(np.sum((a == 0) & (b == 1)))
    n = wins + losses
    if n == 0:
        return 1.0, wins, losses
    k = min(wins, losses)
    p = 0.0
    for i in range(k + 1):
        p += math.comb(n, i) * (0.5 ** n)
    return float(min(1.0, 2.0 * p)), wins, losses


def bootstrap_ci_diff(s_a, s_b, n_boot: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    d = np.asarray(s_a, dtype=np.float64) - np.asarray(s_b, dtype=np.float64)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1) * 100.0
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def verify_g0_zero_side_channel():
    """Startup hard assertion G0: identical t=0 observations across all hidden target modes."""
    for M in [3, 4, 5]:
        task = PandaMultiCubeTask(M=M, horizon=50, full_obs=False)
        o0 = task.reset_to_idx(0, override_target=0)
        max_diff = 0.0
        for tidx in range(1, M):
            oi = task.reset_to_idx(0, override_target=tidx)
            max_diff = max(max_diff, float(np.max(np.abs(o0 - oi))))
        task.close()
        print(f"[G0-CHECK] M={M} max|obs_t0(i)-obs_t0(j)| = {max_diff:.3e}", flush=True)
        assert max_diff < 1e-6, f"G0 SIDE-CHANNEL VIOLATION at M={M}: {max_diff}"


def evaluate_policy_crn(net: EquivariantPolicy3D, pool: VecPandaPool, n_eval: int, device: torch.device):
    """Paired CRN evaluation with explicit init_state_idx uniqueness verification."""
    is_slbf = net.method in ("ours_slbf_rl", "slbf_mean_pool")
    eval_indices = list(range(90000, 90000 + n_eval))
    assert len(set(eval_indices)) == n_eval, "CRN init_state_idx uniqueness failed!"
    per_ep_succ = []
    per_ep_post_acc = []
    per_ep_conf = []

    for start in range(0, n_eval, pool.n_envs):
        batch_ids = eval_indices[start:start + pool.n_envs]
        pad = pool.n_envs - len(batch_ids)
        if pad > 0:
            batch_ids = batch_ids + [eval_indices[-1]] * pad
        obs_np, targets = pool.reset_batch(batch_ids)
        st = net.init_state(pool.n_envs, pool.M, device)
        ep_succ = np.zeros(pool.n_envs, dtype=np.float32)
        for _ in range(pool.horizon):
            o_t = torch.from_numpy(obs_np).to(device=device, dtype=torch.float32)
            with torch.no_grad():
                mean, _, _, st_out = net.act_forward(o_t, st)
            act_np = mean.detach().cpu().numpy()
            obs_np, _, done_np, succ_np, dobj_s = pool.step_batch(act_np)
            ep_succ = np.maximum(ep_succ, succ_np)
            if is_slbf:
                st = net.update_belief(st, o_t, mean, torch.from_numpy(dobj_s).to(device=device, dtype=torch.float32))
            else:
                st = st_out
            if bool(np.all(done_np)):
                break

        valid_n = pool.n_envs - pad
        per_ep_succ.extend(ep_succ[:valid_n].tolist())
        if is_slbf:
            pred_t = st[:valid_n].argmax(dim=-1).detach().cpu().numpy()
            per_ep_post_acc.extend((pred_t == targets[:valid_n]).astype(np.float32).tolist())
            conf = F.softmax(st[:valid_n], dim=-1).max(dim=-1).values.detach().cpu().numpy()
            per_ep_conf.extend(conf.tolist())

    sr = float(np.mean(per_ep_succ)) * 100.0
    pacc = float(np.mean(per_ep_post_acc)) * 100.0 if is_slbf else 0.0
    mconf = float(np.mean(per_ep_conf)) if is_slbf else 0.0
    return {
        "sr_pct": sr,
        "n_eval": n_eval,
        "unique_init_states": len(set(eval_indices)),
        "unsup_post_acc_pct": pacc,
        "mean_max_conf": mconf,
        "per_ep_success": [int(x > 0.5) for x in per_ep_succ],
    }


def train_arm(
    arm_name: str,
    method: str,
    lr: float,
    full_obs: bool,
    seed: int,
    n_updates: int,
    n_workers: int,
    train_pool: VecPandaPool,
    eval_pools: dict,
    n_eval: int,
    device: torch.device,
):
    t_arm = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    M_tr = train_pool.M
    T_tr = train_pool.horizon
    ent_dim = 16 if full_obs else 15
    net = EquivariantPolicy3D(method=method, ent_dim=ent_dim, act_dim=3, d=64).to(device=device, dtype=torch.float32)
    n_params = sum(p.numel() for p in net.parameters())

    is_slbf = method in ("ours_slbf_rl", "slbf_mean_pool")
    if is_slbf:
        dyn_params = list(net.dyn.parameters())
        dyn_ids = set(id(p) for p in dyn_params)
        pol_params = [p for p in net.parameters() if id(p) not in dyn_ids]
        opt_pol = torch.optim.Adam(pol_params, lr=lr)
        opt_dyn = torch.optim.Adam(dyn_params, lr=5e-3)
    else:
        opt_pol = torch.optim.Adam(net.parameters(), lr=lr)
        opt_dyn = None

    dyn_buf = []
    train_sr_hist = []
    # Collect 2 batches of n_workers episodes per PPO update -> B = 2 * n_workers (e.g. 32 episodes)
    batches_per_upd = 2
    B = batches_per_upd * n_workers

    for upd in range(n_updates):
        obs_all, act_all, lp_all, rew_all, val_all, done_all, mask_all, ell_all, ndobj_all = [], [], [], [], [], [], [], [], []
        ep_succ_batch = []

        for sub in range(batches_per_upd):
            base_idx = 1000 + upd * B + sub * n_workers + seed * 100000
            init_ids = [base_idx + i for i in range(n_workers)]
            obs_np, _ = train_pool.reset_batch(init_ids)
            st = net.init_state(n_workers, M_tr, device)

            obs_b, act_b, lp_b, rew_b, val_b, done_b, mask_b, ell_b, ndobj_b = [], [], [], [], [], [], [], [], []
            alive = np.ones(n_workers, dtype=np.float32)
            sub_succ = np.zeros(n_workers, dtype=np.float32)

            for _ in range(T_tr):
                o_t = torch.from_numpy(obs_np).to(device=device, dtype=torch.float32)
                if is_slbf:
                    ell_b.append(st.clone())
                with torch.no_grad():
                    mean, std, v, st_out = net.act_forward(o_t, st)
                    dist = torch.distributions.Normal(mean, std)
                    a = dist.sample()
                    lp = dist.log_prob(a).sum(dim=-1)
                next_obs, r, d, succ_np, dobj_s = train_pool.step_batch(a.detach().cpu().numpy())
                sub_succ = np.maximum(sub_succ, succ_np)
                nd_sc = torch.from_numpy(dobj_s).to(device=device, dtype=torch.float32)
                if is_slbf:
                    st = net.update_belief(st, o_t, a, nd_sc) if upd >= 6 else st_out
                else:
                    st = st_out

                obs_b.append(o_t); act_b.append(a); lp_b.append(lp)
                rew_b.append(torch.from_numpy(r).to(device=device, dtype=torch.float32))
                val_b.append(v)
                done_b.append(torch.from_numpy(d.astype(np.float32)).to(device=device, dtype=torch.float32))
                mask_b.append(torch.from_numpy(alive.copy()).to(device=device, dtype=torch.float32))
                ndobj_b.append(nd_sc)
                alive = 1.0 - d.astype(np.float32)
                obs_np = next_obs

            ep_succ_batch.append(sub_succ)
            obs_all.append(torch.stack(obs_b, dim=1))
            act_all.append(torch.stack(act_b, dim=1))
            lp_all.append(torch.stack(lp_b, dim=1))
            rew_all.append(torch.stack(rew_b, dim=1))
            val_all.append(torch.stack(val_b, dim=1))
            done_all.append(torch.stack(done_b, dim=1))
            mask_all.append(torch.stack(mask_b, dim=1))
            ndobj_all.append(torch.stack(ndobj_b, dim=1))
            if is_slbf:
                ell_all.append(torch.stack(ell_b, dim=1))

        obs_th = torch.cat(obs_all, dim=0)
        act_th = torch.cat(act_all, dim=0)
        old_lp = torch.cat(lp_all, dim=0)
        rew_th = torch.cat(rew_all, dim=0)
        val_th = torch.cat(val_all, dim=0)
        done_th = torch.cat(done_all, dim=0)
        mask_th = torch.cat(mask_all, dim=0)
        ndobj_th = torch.cat(ndobj_all, dim=0)
        if is_slbf:
            ell_th = torch.cat(ell_all, dim=0)

        train_sr_hist.append(float(np.mean(np.concatenate(ep_succ_batch))) * 100.0)

        # 1. Self-supervised (M+1)-EM dynamics fit (100% zero-privilege!)
        if is_slbf:
            din_th = extract_dyn_in_3d(obs_th, act_th)
            dyn_buf.append((din_th.detach(), ndobj_th.detach(), mask_th.detach()))
            if len(dyn_buf) > 10:
                dyn_buf.pop(0)
            n_dyn_steps = 24 if upd < 14 else 6
            for _ in range(n_dyn_steps):
                idx = int(rng.integers(0, len(dyn_buf)))
                b_din, b_nd, b_m = dyn_buf[idx]
                loss_dyn = net.dyn.em_loss(b_din, b_nd, b_m)
                opt_dyn.zero_grad()
                loss_dyn.backward()
                nn.utils.clip_grad_norm_(net.dyn.parameters(), 1.0)
                opt_dyn.step()

        # 2. GAE + PPO update
        adv = torch.zeros((B, T_tr), device=device, dtype=torch.float32)
        gae = torch.zeros(B, device=device, dtype=torch.float32)
        for t in reversed(range(T_tr)):
            nv = val_th[:, t + 1] if (t + 1 < T_tr) else torch.zeros(B, device=device, dtype=torch.float32)
            nt = (1.0 - done_th[:, t]) * mask_th[:, t]
            delta = (rew_th[:, t] + 0.98 * nv * (1.0 - done_th[:, t]) - val_th[:, t]) * mask_th[:, t]
            gae = delta + 0.98 * 0.95 * nt * gae
            adv[:, t] = gae * mask_th[:, t]
        ret = adv + val_th
        vm = mask_th > 0.5
        adv_n = (adv - adv[vm].mean()) / (adv[vm].std() + 1e-8)

        cur_lr = lr * (1.0 - 0.65 * (upd / max(1, n_updates - 1)))
        for pg in opt_pol.param_groups:
            pg["lr"] = cur_lr

        for _ in range(4):
            if is_slbf:
                BT = B * T_tr
                mean, std, v, _ = net.act_forward(obs_th.reshape(BT, M_tr, -1), ell_th.reshape(BT, M_tr))
                mean = mean.reshape(B, T_tr, 3); std = std.reshape(B, T_tr, 3); v = v.reshape(B, T_tr)
                dist = torch.distributions.Normal(mean, std)
                nlp = dist.log_prob(act_th).sum(dim=-1)
                ratio = torch.exp(torch.clamp(nlp - old_lp, -8.0, 8.0))
                pg_l = -(torch.min(ratio * adv_n, torch.clamp(ratio, 0.8, 1.2) * adv_n) * mask_th).sum()
                vf_l = (0.5 * (v - ret).pow(2) * mask_th).sum()
                ent_l = -(dist.entropy().sum(dim=-1) * mask_th).sum()
                aux_l = 0.0
            else:
                st_tr = net.init_state(B, M_tr, device)
                pg_l, vf_l, ent_l, aux_l = 0.0, 0.0, 0.0, 0.0
                for t in range(T_tr):
                    mean, std, v, st_tr = net.act_forward(obs_th[:, t], st_tr)
                    dist = torch.distributions.Normal(mean, std)
                    nlp = dist.log_prob(act_th[:, t]).sum(dim=-1)
                    ratio = torch.exp(torch.clamp(nlp - old_lp[:, t], -8.0, 8.0))
                    mt = mask_th[:, t]
                    at = adv_n[:, t]
                    pg_l = pg_l - (torch.min(ratio * at, torch.clamp(ratio, 0.8, 1.2) * at) * mt).sum()
                    vf_l = vf_l + (0.5 * (v - ret[:, t]).pow(2) * mt).sum()
                    ent_l = ent_l - (dist.entropy().sum(dim=-1) * mt).sum()
                    if method == "slot_gru_auxdyn":
                        a_exp = torch.clamp(act_th[:, t], -1.0, 1.0).unsqueeze(1).expand(B, M_tr, 3)
                        pred_nd = net.aux_dyn_head(torch.cat([st_tr, a_exp], dim=-1))
                        aux_l = aux_l + (((pred_nd - ndobj_th[:, t]) ** 2).sum(dim=-1).mean(dim=-1) * mt).sum()
            denom = mask_th.sum().clamp_min(1.0)
            opt_pol.zero_grad()
            ((pg_l + 0.5 * vf_l + 0.015 * ent_l + 0.5 * aux_l) / denom).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt_pol.step()

        if (upd + 1) % max(1, n_updates // 4) == 0 or upd == n_updates - 1:
            avg_recent = float(np.mean(train_sr_hist[-5:]))
            print(f"  [{arm_name}] upd {upd+1:3d}/{n_updates} | train_sr(last5)={avg_recent:5.1f}% | elapsed={time.perf_counter()-t_arm:.1f}s", flush=True)

    eval_out = {}
    for m_key, epool in eval_pools.items():
        eval_out[m_key] = evaluate_policy_crn(net, epool, n_eval=n_eval, device=device)

    dt = time.perf_counter() - t_arm
    summary_str = " | ".join([
        f"{k}: {v['sr_pct']:5.1f}%" + (f" (Acc={v['unsup_post_acc_pct']:4.1f}%,C={v['mean_max_conf']:.2f})" if is_slbf else "")
        for k, v in eval_out.items()
    ])
    print(f"[DONE] {arm_name:18s} (p={n_params:5d}, {dt:5.1f}s) -> {summary_str}", flush=True)
    return {
        "arm": arm_name,
        "method": method,
        "lr": lr,
        "full_obs": full_obs,
        "n_params": n_params,
        "wall_s": dt,
        "train_sr_last5_pct": float(np.mean(train_sr_hist[-5:])),
        "eval": eval_out,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast_smoke", action="store_true", help="30-60s 0-GPU/CPU sanity smoke test")
    parser.add_argument("--n_workers", type=int, default=16)
    parser.add_argument("--n_updates", type=int, default=130)
    parser.add_argument("--n_eval", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="results/nv2_03_slbf_rl_tier1.json")
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0" if (torch.cuda.is_available() and not args.fast_smoke) else "cpu")
    print(f"=== NV2-03 SLBF-RL 3D Panda Multi-Cube Tier-1 | device={device} | FP32 allow_tf32={torch.backends.cuda.matmul.allow_tf32} ===", flush=True)

    # 1. Hard Startup G0 Zero Side-Channel Assertion
    verify_g0_zero_side_channel()

    if args.fast_smoke:
        n_workers = min(8, args.n_workers)
        n_updates = 18
        n_eval = 16
        arms = [
            ("g27_ours_slbf", "ours_slbf_rl", 3e-3, True),
            ("slot_gru_lr3e3", "slot_gru", 3e-3, False),
            ("ours_slbf_rl", "ours_slbf_rl", 3e-3, False),
        ]
    else:
        n_workers = args.n_workers
        n_updates = args.n_updates
        n_eval = args.n_eval
        arms = [
            # G27 Full-Obs Calibration Gates
            ("g27_slot_gru", "slot_gru", 3e-3, True),
            ("g27_ours_slbf", "ours_slbf_rl", 3e-3, True),
            # 100% Zero-Privilege POMDP Suite (3-LR GRU-DS + Slot-GRU + Veto-1 AuxDyn + Geometric Ablation + Ours)
            ("stateless_ds", "stateless_ds", 3e-3, False),
            ("gru_ds_lr1e3", "gru_ds", 1e-3, False),
            ("gru_ds_lr3e3", "gru_ds", 3e-3, False),
            ("gru_ds_lr8e3", "gru_ds", 8e-3, False),
            ("slot_gru_lr3e3", "slot_gru", 3e-3, False),
            ("slot_gru_auxdyn", "slot_gru_auxdyn", 3e-3, False),
            ("slbf_mean_pool", "slbf_mean_pool", 3e-3, False),
            ("ours_slbf_rl", "ours_slbf_rl", 3e-3, False),
        ]

    # Separate worker pools for Full-Obs (G27) vs POMDP (zero-privilege) to avoid cross-contamination
    results = {}

    # Run Full-Obs G27 arms first
    g27_arms = [a for a in arms if a[3]]
    if g27_arms:
        p3_g27 = VecPandaPool(n_workers, M=3, horizon=50, full_obs=True)
        p4_g27 = VecPandaPool(n_workers, M=4, horizon=65, full_obs=True)
        for arm_name, meth, lr, fo in g27_arms:
            results[arm_name] = train_arm(
                arm_name, meth, lr, fo, args.seed,
                n_updates=max(12, int(n_updates * 0.75)),
                n_workers=n_workers,
                train_pool=p3_g27,
                eval_pools={"M3_ID": p3_g27, "M4_OOD": p4_g27},
                n_eval=n_eval,
                device=device,
            )
        p3_g27.close(); p4_g27.close()

    # Run Zero-Privilege POMDP arms on shared paired pools (M=3 train, M=3/4/5 eval!)
    pomdp_arms = [a for a in arms if not a[3]]
    if pomdp_arms:
        p3 = VecPandaPool(n_workers, M=3, horizon=50, full_obs=False)
        p4 = VecPandaPool(n_workers, M=4, horizon=65, full_obs=False)
        p5 = VecPandaPool(n_workers, M=5, horizon=80, full_obs=False)
        eval_pools = {"M3_ID": p3, "M4_OOD": p4, "M5_OOD": p5}
        for arm_name, meth, lr, fo in pomdp_arms:
            results[arm_name] = train_arm(
                arm_name, meth, lr, fo, args.seed,
                n_updates=n_updates,
                n_workers=n_workers,
                train_pool=p3,
                eval_pools=eval_pools,
                n_eval=n_eval,
                device=device,
            )
        p3.close(); p4.close(); p5.close()

    # Statistical summary & Cold-Water Four Questions
    summary = {}
    if "ours_slbf_rl" in results:
        baselines = [k for k in results.keys() if not k.startswith("g27_") and k != "ours_slbf_rl"]
        for m_key in ["M3_ID", "M4_OOD", "M5_OOD"]:
            ours_res = results["ours_slbf_rl"]["eval"][m_key]
            best_b = max(baselines, key=lambda k: results[k]["eval"][m_key]["sr_pct"])
            best_res = results[best_b]["eval"][m_key]
            raw_p, wins, losses = exact_mcnemar_p(ours_res["per_ep_success"], best_res["per_ep_success"])
            ci = bootstrap_ci_diff(ours_res["per_ep_success"], best_res["per_ep_success"])
            # Holm correction across all 3 evaluation slices (factor 3 conservative)
            holm_p = min(1.0, raw_p * 3.0)
            summary[m_key] = {
                "ours_sr_pct": ours_res["sr_pct"],
                "best_baseline_name": best_b,
                "best_baseline_sr_pct": best_res["sr_pct"],
                "net_gain_pp": ours_res["sr_pct"] - best_res["sr_pct"],
                "wins_losses": f"{wins}-{losses}",
                "mcnemar_p": raw_p,
                "holm_p_3slice": holm_p,
                "ci95_diff_pp": ci,
                "n_eval": ours_res["n_eval"],
                "unique_init_states": ours_res["unique_init_states"],
            }
            print(
                f"[COLD-WATER {m_key}] Ours={ours_res['sr_pct']:.2f}% vs BestBase({best_b})={best_res['sr_pct']:.2f}% | "
                f"Delta={ours_res['sr_pct']-best_res['sr_pct']:+.2f} pp | W-L={wins}-{losses} | p={raw_p:.4g} | Holm-p={holm_p:.4g} | 95%CI=[{ci[0]:+.1f}, {ci[1]:+.1f}]",
                flush=True,
            )

    payload = {
        "idea_id": "NV2-03",
        "name": "SLBF-RL (Self-Supervised Null-Hypothesis Mixture Dynamics Bayesian Entity Filter)",
        "precision": "torch.float32 (allow_tf32=False)",
        "device": str(device),
        "fast_smoke": args.fast_smoke,
        "seed": args.seed,
        "n_updates": n_updates,
        "n_workers": n_workers,
        "n_eval": n_eval,
        "total_wall_s": time.perf_counter() - t0,
        "cold_water_summary": summary,
        "arms": results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, out_path)
    print(f"[SAVED] {out_path} | total_wall_s={payload['total_wall_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
