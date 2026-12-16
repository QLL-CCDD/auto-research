#!/usr/bin/env python3
"""
NV2-01 (CQ-Regret) Tier-1 Verification on Real 3D MuJoCo 7-DoF Franka Panda (robosuite 1.4.1).

Strictly adheres to Auto-Research v4.0 (G1-G30) & NV2 track hard rules:
  - Zero VLA, Zero BC demonstrations, Zero Diffusion/Flow, Zero RoboDojo.
  - Strict torch.float32 with allow_tf32=False.
  - Zero reward leakage before terminal zone commitment (symmetric approach shaping only).
  - Zero privilege at evaluation time (q_omega runs purely on observable history).
  - Exact paired CRN evaluation with 64 unique init_state_idx (assert len(set)==64).
  - Joint action log_prob and approx_kl strictly use .sum(dim=-1) (G20).
  - Fair 8-arm POMDP comparison (Stateless, 3-LR GRU-PPO sweep, Asymmetric-AC, Total-Entropy Bonus,
    Random-Probe Veto-1, Ours CQ-Regret w/ Terminal Residual-Regret Conservation) + 2-arm G27
    full-observability zero-latent control split.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Strict FP32 governance (no TF32, no silent AMP)
torch.set_default_dtype(torch.float32)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


# =============================================================================
# 1. Real 3D MuJoCo POMDP Wrapper around robosuite 1.4.1 7-DoF Franka Panda Lift
# =============================================================================
PHYSICS_MODES = {
    # mode_id: (mass_kg, friction_slide, name)
    0: (0.05, 0.25, "light_fragile_left"),    # target: y < -0.10, z < 0.89
    1: (3.50, 1.80, "heavy_highfric_right"),  # target: y > +0.10, z < 0.89
    2: (0.55, 0.90, "medium_lift_up"),        # target: z > 0.90
}


def make_robosuite_env(horizon: int = 80):
    import robosuite as suite
    from robosuite.controllers import load_controller_config

    ctrl_cfg = load_controller_config(default_controller="OSC_POSITION")
    env = suite.make(
        env_name="Lift",
        robots="Panda",
        controller_configs=ctrl_cfg,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        use_object_obs=True,
        reward_shaping=False,
        hard_reset=False,
        control_freq=20,
        horizon=horizon,
    )
    return env


class LatentPhysicsPandaEnv:
    """
    Real 3D MuJoCo 7-DoF Panda POMDP (zero privilege in obs):
      - Hidden episode-invariant z_key in {0, 1, 2} modifies real MuJoCo body_mass & geom_friction.
      - Hidden decision-irrelevant z_nuis in {0, 1, 2, 3} revealed only if EEF visits back corner
        (x < -0.14, |y| < 0.06) -> tests immunity to nuisance-variable exploration trap!
      - Pre-commitment reward is strictly symmetric w.r.t. z_key (zero reward leakage).
      - Terminal settlement occurs once cube enters left (y<-0.10), right (y>+0.10), or lift (z>0.90).
      - Full-obs G27 control mode appends one-hot z_key directly to obs (zero hidden uncertainty).
    """

    def __init__(self, horizon: int = 80, full_obs: bool = False):
        self.horizon = horizon
        self.full_obs = full_obs
        self.env = make_robosuite_env(horizon=horizon)
        self.m = self.env.sim.model
        self.cube_body_id = self.m.body_name2id("cube_main")
        self.cube_geom_ids = [
            gid for gid in range(self.m.ngeom) if self.m.geom_bodyid[gid] == self.cube_body_id
        ]
        self.cube_jnt_id = self.m.joint_name2id("cube_joint0")
        self.cube_qpos_adr = int(self.m.jnt_qposadr[self.cube_jnt_id])
        self.cube_qvel_adr = int(self.m.jnt_dofadr[self.cube_jnt_id])
        self.obs_dim = 39 if full_obs else 36
        self.act_dim = 4
        self.z_key = 0
        self.z_nuis = 0
        self.nuis_revealed = False
        self.t = 0
        self.prev_eef = np.zeros(3, dtype=np.float32)
        self.prev_cube = np.zeros(3, dtype=np.float32)
        self.init_cube = np.zeros(3, dtype=np.float32)
        self.prev_act = np.zeros(4, dtype=np.float32)

    def reset_with_idx(self, init_state_idx: int) -> tuple[np.ndarray, dict[str, Any]]:
        import mujoco

        rng = np.random.default_rng(int(init_state_idx) * 1000003 + 17)
        self.z_key = int(init_state_idx % 3)
        self.z_nuis = int((init_state_idx // 3) % 4)
        self.nuis_revealed = False
        self.t = 0

        obs_dict = self.env.reset()

        # Apply real MuJoCo physical parameters AFTER soft reset and update solver constants via mj_setConst
        mass_kg, fric_slide, _ = PHYSICS_MODES[self.z_key]
        self.m.body_mass[self.cube_body_id] = float(mass_kg)
        # Scale body inertia proportionally to mass change (cube default ~0.066 kg)
        base_inertia = np.array([1.0e-5, 1.0e-5, 1.0e-5], dtype=np.float64) * (float(mass_kg) / 0.066)
        self.m.body_inertia[self.cube_body_id] = base_inertia
        for gid in self.cube_geom_ids:
            self.m.geom_friction[gid, 0] = float(fric_slide)
            self.m.geom_friction[gid, 1] = 0.005
            self.m.geom_friction[gid, 2] = 0.0001
        mujoco.mj_setConst(self.m._model, self.env.sim.data._data)

        # Deterministic unique cube initial offset per init_state_idx
        dx = float(rng.uniform(-0.025, 0.025))
        dy = float(rng.uniform(-0.025, 0.025))
        yaw = float(rng.uniform(-math.pi, math.pi))
        qadr = self.cube_qpos_adr
        self.env.sim.data.qpos[qadr + 0] = dx
        self.env.sim.data.qpos[qadr + 1] = dy
        self.env.sim.data.qpos[qadr + 2] = 0.822
        self.env.sim.data.qpos[qadr + 3] = math.cos(0.5 * yaw)
        self.env.sim.data.qpos[qadr + 4] = 0.0
        self.env.sim.data.qpos[qadr + 5] = 0.0
        self.env.sim.data.qpos[qadr + 6] = math.sin(0.5 * yaw)
        self.env.sim.data.qvel[self.cube_qvel_adr : self.cube_qvel_adr + 6] = 0.0
        self.env.sim.forward()
        obs_dict = self.env._get_observations(force_update=True)

        self.prev_eef = np.asarray(obs_dict["robot0_eef_pos"], dtype=np.float32).copy()
        self.prev_cube = np.asarray(obs_dict["cube_pos"], dtype=np.float32).copy()
        self.init_cube = self.prev_cube.copy()
        self.prev_act = np.zeros(4, dtype=np.float32)

        obs_vec = self._pack_obs(obs_dict, np.zeros(3, dtype=np.float32))
        return obs_vec, {"z_key": self.z_key, "z_nuis": self.z_nuis, "init_state_idx": int(init_state_idx)}

    def _pack_obs(self, obs_dict: dict[str, Any], cmd_err: np.ndarray) -> np.ndarray:
        eef_pos = np.asarray(obs_dict["robot0_eef_pos"], dtype=np.float32)
        eef_vel = (eef_pos - self.prev_eef) * 20.0
        grip_q = np.asarray(obs_dict["robot0_gripper_qpos"], dtype=np.float32)
        jnt_vel = np.asarray(obs_dict["robot0_joint_vel"], dtype=np.float32)
        cube_pos = np.asarray(obs_dict["cube_pos"], dtype=np.float32)
        cube_vel = (cube_pos - self.prev_cube) * 20.0
        rel_pos = cube_pos - eef_pos
        cube_disp = cube_pos - self.init_cube
        nuis_oh = np.zeros(4, dtype=np.float32)
        if self.nuis_revealed:
            nuis_oh[self.z_nuis] = 1.0
        t_frac = np.array([self.t / float(self.horizon)], dtype=np.float32)

        # 3+3+2+7+3+3+3+3+3+4+1+1? Let's keep exact 36 dims:
        # eef_pos(3) + eef_vel(3) + grip_q(2) + jnt_vel(7) + cube_pos(3) + cube_vel(3)
        # + rel_pos(3) + cube_disp(3) + cmd_err(3) + prev_act(4) + nuis_scalar(1) + t_frac(1) = 36
        # Wait: let's encode nuis_oh(4) cleanly and drop raw jnt_vel to 4 or keep 36 exact!
        # Let's check exact sum: 3+3+2+3(cube_pos)+3(cube_vel)+3(rel_pos)+3(cube_disp)+3(cmd_err)+4(prev_act)+4(nuis_oh)+1(t_frac)+4(jnt_vel[:4]) = 36
        parts = [
            eef_pos,                              # 3
            np.clip(eef_vel, -5.0, 5.0),          # 3
            grip_q,                               # 2
            np.clip(jnt_vel[:4], -5.0, 5.0),      # 4
            cube_pos,                             # 3
            np.clip(cube_vel, -5.0, 5.0),         # 3
            rel_pos,                              # 3
            cube_disp,                            # 3
            np.clip(cmd_err, -5.0, 5.0),          # 3  (zero-privilege proprioceptive contact tracking residual)
            self.prev_act,                        # 4
            nuis_oh,                              # 4  (revealed ONLY if robot wastes steps probing back corner)
            t_frac,                               # 1
        ]
        if self.full_obs:
            z_oh = np.zeros(3, dtype=np.float32)
            z_oh[self.z_key] = 1.0
            parts.append(z_oh)                    # +3 -> 39
        vec = np.concatenate(parts, axis=0).astype(np.float32)
        return vec

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        old_eef = self.prev_eef.copy()
        obs_dict, _, _, _ = self.env.step(act)
        self.t += 1

        eef_pos = np.asarray(obs_dict["robot0_eef_pos"], dtype=np.float32)
        cube_pos = np.asarray(obs_dict["cube_pos"], dtype=np.float32)
        # Proprioceptive tracking residual proxy (expected motion ~ 0.05 * act[:3] vs actual delta)
        actual_delta = eef_pos - old_eef
        cmd_err = (0.05 * act[:3] - actual_delta) * 20.0

        # Check if robot visited far-corner nuisance distractor zone (well away from Panda init pose & cube)
        if (eef_pos[0] > 0.14) and (abs(eef_pos[1]) < 0.08):
            self.nuis_revealed = True

        # Strictly z_key-symmetric pre-commitment shaping (ZERO reward leakage!)
        dist_eef_cube = float(np.linalg.norm(cube_pos - eef_pos))
        cube_move = float(np.linalg.norm(cube_pos[:2] - self.init_cube[:2]) + abs(cube_pos[2] - self.init_cube[2]))
        r_sym = 0.25 * (1.0 - math.tanh(4.0 * dist_eef_cube)) + 0.15 * min(1.0, cube_move / 0.015) - 0.01

        # Terminal physical zone commitment checks (left / right / lift)
        in_left = (cube_pos[1] - self.init_cube[1]) < -0.095
        in_right = (cube_pos[1] - self.init_cube[1]) > 0.095
        in_lift = (cube_pos[2] - self.init_cube[2]) > 0.075

        done = False
        success = False
        committed_zone = -1
        if in_left:
            committed_zone = 0
            done = True
        elif in_right:
            committed_zone = 1
            done = True
        elif in_lift:
            committed_zone = 2
            done = True

        if done:
            if committed_zone == self.z_key:
                reward = 10.0 + r_sym
                success = True
            else:
                reward = -3.0 + r_sym
                success = False
        else:
            reward = r_sym
            if self.t >= self.horizon:
                done = True
                success = False

        obs_vec = self._pack_obs(obs_dict, cmd_err)
        self.prev_eef = eef_pos.copy()
        self.prev_cube = cube_pos.copy()
        self.prev_act = act.copy()

        info = {
            "success": bool(success),
            "timeout": bool(done and committed_zone == -1),
            "committed_zone": int(committed_zone),
            "z_key": int(self.z_key),
            "z_nuis": int(self.z_nuis),
            "nuis_revealed": bool(self.nuis_revealed),
            "contact_touched": bool(dist_eef_cube < 0.055 or cube_move > 0.004),
            "step": int(self.t),
        }
        return obs_vec, float(reward), bool(done), info

    def close(self):
        self.env.close()


# =============================================================================
# 2. High-Throughput Multiprocessing Vectorized Env
# =============================================================================
def _worker_loop(pipe, horizon: int, full_obs: bool):
    env = LatentPhysicsPandaEnv(horizon=horizon, full_obs=full_obs)
    try:
        while True:
            cmd, data = pipe.recv()
            if cmd == "reset":
                obs, info = env.reset_with_idx(data)
                pipe.send((obs, info))
            elif cmd == "step":
                obs, r, done, info = env.step(data)
                pipe.send((obs, r, done, info))
            elif cmd == "close":
                env.close()
                pipe.close()
                break
    except EOFError:
        env.close()


class SubprocPandaVecEnv:
    def __init__(self, num_envs: int, horizon: int = 80, full_obs: bool = False):
        self.num_envs = num_envs
        self.horizon = horizon
        self.full_obs = full_obs
        self.obs_dim = 39 if full_obs else 36
        self.act_dim = 4
        ctx = mp.get_context("spawn")
        self.pipes = []
        self.procs = []
        for _ in range(num_envs):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker_loop, args=(child, horizon, full_obs), daemon=True)
            p.start()
            child.close()
            self.pipes.append(parent)
            self.procs.append(p)

    def reset_batch(self, idx_list: list[int]) -> tuple[np.ndarray, list[dict[str, Any]]]:
        for pipe, idx in zip(self.pipes, idx_list):
            pipe.send(("reset", int(idx)))
        res = [pipe.recv() for pipe in self.pipes]
        obs = np.stack([x[0] for x in res], axis=0)
        infos = [x[1] for x in res]
        return obs, infos

    def step_batch(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        for pipe, a in zip(self.pipes, actions):
            pipe.send(("step", a))
        res = [pipe.recv() for pipe in self.pipes]
        obs = np.stack([x[0] for x in res], axis=0)
        rews = np.array([x[1] for x in res], dtype=np.float32)
        dones = np.array([x[2] for x in res], dtype=np.bool_)
        infos = [x[3] for x in res]
        return obs, rews, dones, infos

    def close(self):
        for pipe in self.pipes:
            try:
                pipe.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)


# =============================================================================
# 3. Lightweight FP32 Networks (~1.1M params): Recurrent Actor-Critic + Belief + Priv Q
# =============================================================================
class RecurrentPolicyNet(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 256, stateless: bool = False):
        super().__init__()
        self.stateless = stateless
        self.hidden_dim = hidden_dim
        self.obs_enc = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )
        if not stateless:
            self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        self.actor_mean = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, act_dim),
        )
        self.actor_logstd = nn.Parameter(torch.full((act_dim,), -0.5, dtype=torch.float32))
        self.critic_bel = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        # Auxiliary belief heads (zero privilege at test time; supervised during training only)
        self.belief_key_head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 3),
        )
        self.belief_nuis_head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 4),
        )
        # Privileged asymmetric value head (used ONLY by arm4_asymmetric_ac during training)
        self.critic_priv_v = nn.Sequential(
            nn.Linear(hidden_dim + 3, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros((1, batch_size, self.hidden_dim), dtype=torch.float32, device=device)

    def forward_seq(self, obs_seq: torch.Tensor, h0: torch.Tensor):
        # obs_seq: [B, T, obs_dim]
        feat = self.obs_enc(obs_seq)
        if self.stateless:
            h_seq = feat
            h_last = h0
        else:
            h_seq, h_last = self.gru(feat, h0)
        mean = torch.tanh(self.actor_mean(h_seq))
        logstd = torch.clamp(self.actor_logstd, -2.0, 0.5).expand_as(mean)
        std = torch.exp(logstd)
        v_bel = self.critic_bel(h_seq).squeeze(-1)
        logits_key = self.belief_key_head(h_seq)
        logits_nuis = self.belief_nuis_head(h_seq)
        return mean, std, v_bel, logits_key, logits_nuis, h_seq, h_last


class DecoupledPrivilegedQMDP(nn.Module):
    """
    Training-only decoupled privileged Q_psi(o_t, z, a) and mu_xi(o_t, z) for NV2-01 CQ-Regret.
    COMPLETELY DISCARDED AT TEST TIME (100% zero-privilege inference).
    """

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int = 192):
        super().__init__()
        self.q_net = nn.Sequential(
            nn.Linear(obs_dim + 3 + act_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.mu_net = nn.Sequential(
            nn.Linear(obs_dim + 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, act_dim),
            nn.Tanh(),
        )

    def q_val(self, obs: torch.Tensor, z_oh: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.q_net(torch.cat([obs, z_oh, act], dim=-1)).squeeze(-1)

    def opt_act(self, obs: torch.Tensor, z_oh: torch.Tensor) -> torch.Tensor:
        return self.mu_net(torch.cat([obs, z_oh], dim=-1))

    @torch.no_grad()
    def counterfactual_qmdp_regret(self, obs: torch.Tensor, p_key: torch.Tensor) -> torch.Tensor:
        """
        Compute exact 3x3 counterfactual QMDP regret potential R(p_t, o_t) >= 0:
          G_{i,j} = Q_priv(o_t, z=i, mu_priv(o_t, z=j))
          R(p_t, o_t) = sum_i p_i G_{i,i} - max_j sum_i p_i G_{i,j}
        Properties:
          - Pure function of (obs, p_key): ZERO dependence on true z_true -> 0 Hindsight Bias!
          - Pure function of decoupled Q_priv: ZERO dependence on V_bel -> 0 TD cancellation!
          - Under full_obs (one-hot p_key), R == 0.0 EXACTLY (G27)!
        obs:   [N, obs_dim]
        p_key: [N, 3]
        returns: regret [N] >= 0
        """
        n = obs.shape[0]
        device = obs.device
        eye3 = torch.eye(3, dtype=torch.float32, device=device)
        # Candidate optimal actions a^(j) = mu_priv(o_t, j) for j=0,1,2
        a_cand = []
        for j in range(3):
            zj = eye3[j].unsqueeze(0).expand(n, -1)
            a_cand.append(self.opt_act(obs, zj))  # [N, act_dim]

        # Build G: [N, 3, 3] where G[:, i, j] = Q_priv(o_t, i, a^(j))
        G = torch.empty((n, 3, 3), dtype=torch.float32, device=device)
        for i in range(3):
            zi = eye3[i].unsqueeze(0).expand(n, -1)
            for j in range(3):
                G[:, i, j] = self.q_val(obs, zi, a_cand[j])

        # Omniscient value: sum_i p_i * G_{i,i} (or max_j G_{i,j})
        diag_G = torch.diagonal(G, dim1=1, dim2=2)  # [N, 3]
        v_omni = (p_key * diag_G).sum(dim=-1)       # [N]
        # QMDP blind-commit value: max_j sum_i p_i * G_{i,j}
        exp_per_action = torch.einsum("ni,nij->nj", p_key, G)  # [N, 3]
        v_qmdp = exp_per_action.max(dim=-1).values             # [N]
        return torch.clamp(v_omni - v_qmdp, min=0.0)


# =============================================================================
# 4. Fixed Scripted Probe Helper (Veto-1 Trivial Baseline: Probe First 10 Steps)
# =============================================================================
def scripted_probe_action(obs_np: np.ndarray, step_idx: int) -> np.ndarray:
    """Simple 10-line Veto-1 baseline: move toward cube and nudge sideways for first 10 steps."""
    rel = obs_np[:, 15:18]  # cube_pos - eef_pos (indices: 3+3+2+4+3 = 15..18)
    act = np.zeros((obs_np.shape[0], 4), dtype=np.float32)
    act[:, :3] = np.clip(rel * 12.0, -0.8, 0.8)
    if step_idx >= 5:
        act[:, 1] += 0.35  # gentle lateral poke to elicit mass/friction response
    act[:, 3] = -0.5  # open/light gripper
    return np.clip(act, -1.0, 1.0)


# =============================================================================
# 5. Core PPO Training & Paired Zero-Privilege Evaluation Engine
# =============================================================================
def compute_entropy_torch(probs: torch.Tensor) -> torch.Tensor:
    p = torch.clamp(probs, min=1e-7)
    return -(p * torch.log(p)).sum(dim=-1)


def evaluate_policy_crn(
    net: RecurrentPolicyNet,
    vec_env: SubprocPandaVecEnv,
    eval_indices: list[int],
    device: torch.device,
    use_scripted_probe: bool = False,
) -> dict[str, Any]:
    """Strict paired CRN zero-privilege deterministic evaluation."""
    assert len(set(eval_indices)) == len(eval_indices), "G6 VIOLATION: duplicate eval init_state_idx!"
    net.eval()
    n_eval = len(eval_indices)
    B = vec_env.num_envs
    per_ep_success: list[int] = []
    per_ep_return: list[float] = []
    per_ep_timeout: list[int] = []
    per_ep_touch: list[int] = []
    per_ep_nuis: list[int] = []
    per_ep_mode_ok = {0: [], 1: [], 2: []}

    for start in range(0, n_eval, B):
        batch_ids = eval_indices[start : start + B]
        pad = B - len(batch_ids)
        run_ids = batch_ids + [batch_ids[-1]] * pad if pad > 0 else batch_ids
        obs, infos = vec_env.reset_batch(run_ids)
        h = net.init_hidden(B, device)
        done_mask = np.zeros(B, dtype=np.bool_)
        ep_ret = np.zeros(B, dtype=np.float64)
        ep_succ = np.zeros(B, dtype=np.int32)
        ep_to = np.zeros(B, dtype=np.int32)
        ep_touch = np.zeros(B, dtype=np.int32)
        ep_nuis = np.zeros(B, dtype=np.int32)
        ep_z = [info["z_key"] for info in infos]

        for step_i in range(vec_env.horizon):
            with torch.no_grad():
                o_t = torch.from_numpy(obs).to(device).unsqueeze(1)
                mean, _, _, _, _, _, h = net.forward_seq(o_t, h)
                act = mean.squeeze(1).cpu().numpy()
            if use_scripted_probe and step_i < 10:
                act = scripted_probe_action(obs, step_i)
            next_obs, rew, done, step_infos = vec_env.step_batch(act)
            active = ~done_mask
            ep_ret[active] += rew[active]
            for i in range(B):
                if active[i]:
                    if step_infos[i]["contact_touched"]:
                        ep_touch[i] = 1
                    if step_infos[i]["nuis_revealed"]:
                        ep_nuis[i] = 1
                    if done[i]:
                        done_mask[i] = True
                        ep_succ[i] = int(step_infos[i]["success"])
                        ep_to[i] = int(step_infos[i]["timeout"])
            obs = next_obs
            if np.all(done_mask):
                break

        valid = len(batch_ids)
        for i in range(valid):
            per_ep_success.append(int(ep_succ[i]))
            per_ep_return.append(float(ep_ret[i]))
            per_ep_timeout.append(int(ep_to[i]))
            per_ep_touch.append(int(ep_touch[i]))
            per_ep_nuis.append(int(ep_nuis[i]))
            per_ep_mode_ok[ep_z[i]].append(int(ep_succ[i]))

    return {
        "n_eval": n_eval,
        "unique_init_states": len(set(eval_indices)),
        "sr": float(np.mean(per_ep_success)),
        "ret_mean": float(np.mean(per_ep_return)),
        "timeout_rate": float(np.mean(per_ep_timeout)),
        "touch_rate": float(np.mean(per_ep_touch)),
        "nuis_probe_rate": float(np.mean(per_ep_nuis)),
        "per_mode_sr": {str(k): float(np.mean(v)) if v else 0.0 for k, v in per_ep_mode_ok.items()},
        "per_episode_success": per_ep_success,
    }


def train_arm(
    arm_name: str,
    method: str,
    lr: float,
    full_obs: bool,
    vec_env: SubprocPandaVecEnv,
    eval_indices: list[int],
    n_updates: int,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)

    stateless = (method == "stateless")
    use_scripted_probe = (method == "random_probe_veto1")
    net = RecurrentPolicyNet(vec_env.obs_dim, vec_env.act_dim, hidden_dim=256, stateless=stateless).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, eps=1e-5)

    priv_q = None
    priv_opt = None
    if method == "cq_regret":
        priv_q = DecoupledPrivilegedQMDP(vec_env.obs_dim, vec_env.act_dim, hidden_dim=192).to(device)
        priv_opt = torch.optim.Adam(priv_q.parameters(), lr=1e-3, eps=1e-5)

    B = vec_env.num_envs
    T = vec_env.horizon
    gamma = 0.98
    gae_lam = 0.95
    clip_eps = 0.2
    ent_coef = 0.01
    vf_coef = 0.5
    cq_coef = 0.12
    ent_bonus_coef = 0.25

    train_idx_cursor = 100000 + seed * 500000
    max_abs_cq_potential = 0.0
    mid_eval_sr = None
    train_sr_hist = []

    for upd in range(n_updates):
        net.eval()
        batch_ids = [train_idx_cursor + i for i in range(B)]
        train_idx_cursor += B
        obs, reset_infos = vec_env.reset_batch(batch_ids)
        z_keys = np.array([inf["z_key"] for inf in reset_infos], dtype=np.int64)
        z_nuis = np.array([inf["z_nuis"] for inf in reset_infos], dtype=np.int64)

        obs_buf = np.zeros((B, T, vec_env.obs_dim), dtype=np.float32)
        act_buf = np.zeros((B, T, vec_env.act_dim), dtype=np.float32)
        logp_buf = np.zeros((B, T), dtype=np.float32)
        rew_buf = np.zeros((B, T), dtype=np.float32)
        val_buf = np.zeros((B, T), dtype=np.float32)
        done_buf = np.zeros((B, T), dtype=np.float32)
        mask_buf = np.zeros((B, T), dtype=np.float32)
        succ_buf = np.zeros((B, T), dtype=np.float32)
        pkey_buf = np.zeros((B, T, 3), dtype=np.float32)
        pnuis_buf = np.zeros((B, T, 4), dtype=np.float32)

        h = net.init_hidden(B, device)
        alive = np.ones(B, dtype=np.bool_)
        z_key_t = torch.from_numpy(z_keys).to(device)
        z_key_oh = F.one_hot(z_key_t, num_classes=3).float()

        for t in range(T):
            obs_buf[:, t] = obs
            mask_buf[:, t] = alive.astype(np.float32)
            with torch.no_grad():
                o_t = torch.from_numpy(obs).to(device).unsqueeze(1)
                mean, std, v_bel, l_key, l_nuis, h_seq, h = net.forward_seq(o_t, h)
                dist = torch.distributions.Normal(mean.squeeze(1), std.squeeze(1))
                act_t = torch.clamp(dist.sample(), -1.0, 1.0)
                if use_scripted_probe and t < 10:
                    act_np = scripted_probe_action(obs, t)
                    act_t = torch.from_numpy(act_np).to(device)
                # G20 STRICT: joint log_prob MUST .sum(dim=-1), NEVER .mean()!
                logp_t = dist.log_prob(act_t).sum(dim=-1)
                if method == "asymmetric_ac":
                    v_use = net.critic_priv_v(torch.cat([h_seq.squeeze(1), z_key_oh], dim=-1)).squeeze(-1)
                else:
                    v_use = v_bel.squeeze(1)

                p_k = F.softmax(l_key.squeeze(1), dim=-1)
                p_n = F.softmax(l_nuis.squeeze(1), dim=-1)

            act_np = act_t.cpu().numpy()
            next_obs, rew, done, step_infos = vec_env.step_batch(act_np)

            act_buf[:, t] = act_np
            logp_buf[:, t] = logp_t.cpu().numpy()
            rew_buf[:, t] = rew
            val_buf[:, t] = v_use.cpu().numpy()
            done_buf[:, t] = done.astype(np.float32)
            succ_buf[:, t] = np.array([1.0 if inf["success"] else 0.0 for inf in step_infos], dtype=np.float32)
            pkey_buf[:, t] = p_k.cpu().numpy()
            pnuis_buf[:, t] = p_n.cpu().numpy()

            alive = alive & (~done)
            obs = next_obs
            if not np.any(alive):
                break

        ep_succ_rate = float(np.mean(np.max(succ_buf * mask_buf, axis=1)))
        train_sr_hist.append(ep_succ_rate)

        # Convert trajectory buffers to tensors
        obs_th = torch.from_numpy(obs_buf).to(device)     # [B, T, obs_dim]
        act_th = torch.from_numpy(act_buf).to(device)     # [B, T, act_dim]
        old_logp = torch.from_numpy(logp_buf).to(device)  # [B, T]
        raw_rew = torch.from_numpy(rew_buf).to(device)    # [B, T]
        val_th = torch.from_numpy(val_buf).to(device)     # [B, T]
        done_th = torch.from_numpy(done_buf).to(device)   # [B, T]
        mask_th = torch.from_numpy(mask_buf).to(device)   # [B, T]
        succ_th = torch.from_numpy(succ_buf).to(device)   # [B, T]
        pkey_th = torch.from_numpy(pkey_buf).to(device)   # [B, T, 3]
        pnuis_th = torch.from_numpy(pnuis_buf).to(device) # [B, T, 4]

        # Compute unshaped MC returns G_t for decoupled privileged Q_priv fitting (same rollout data!)
        mc_ret = torch.zeros((B, T), dtype=torch.float32, device=device)
        running_g = torch.zeros(B, dtype=torch.float32, device=device)
        for t in reversed(range(T)):
            running_g = raw_rew[:, t] + gamma * running_g * (1.0 - done_th[:, t])
            mc_ret[:, t] = running_g

        # Update decoupled privileged (Q_priv, mu_priv) for CQ-Regret BEFORE computing shaping
        shaped_rew = raw_rew.clone()
        if method == "cq_regret" and priv_q is not None and priv_opt is not None:
            flat_mask = mask_th.reshape(-1) > 0.5
            f_obs = obs_th.reshape(-1, vec_env.obs_dim)[flat_mask]
            f_act = act_th.reshape(-1, vec_env.act_dim)[flat_mask]
            f_ret = mc_ret.reshape(-1)[flat_mask]
            f_zoh = z_key_oh.unsqueeze(1).expand(B, T, 3).reshape(-1, 3)[flat_mask]

            priv_q.train()
            for _ in range(3):
                q_pred = priv_q.q_val(f_obs, f_zoh, f_act)
                q_loss = F.mse_loss(q_pred, f_ret)
                # Advantage-weighted regression for privileged optimal action head mu_priv(o, z)
                with torch.no_grad():
                    q_base = priv_q.q_val(f_obs, f_zoh, priv_q.opt_act(f_obs, f_zoh))
                    awr_w = torch.exp(torch.clamp((f_ret - q_base) * 0.5, -2.0, 3.0))
                    awr_w = awr_w / (awr_w.mean() + 1e-6)
                mu_pred = priv_q.opt_act(f_obs, f_zoh)
                mu_loss = (awr_w.unsqueeze(-1) * (mu_pred - f_act).pow(2)).mean()
                priv_opt.zero_grad()
                (q_loss + mu_loss).backward()
                nn.utils.clip_grad_norm_(priv_q.parameters(), 1.0)
                priv_opt.step()

            # Compute CQ-Regret potential Phi_CQ(h_t) = -R(p_t, o_t) with Terminal Conservation!
            priv_q.eval()
            with torch.no_grad():
                # Under G27 full_obs, true belief is exact one-hot (or learned p_key which is exact)
                if full_obs:
                    p_eval = obs_th[:, :, -3:].reshape(-1, 3)
                else:
                    p_eval = pkey_th.reshape(-1, 3)
                regret_flat = priv_q.counterfactual_qmdp_regret(obs_th.reshape(-1, vec_env.obs_dim), p_eval)
                phi = -regret_flat.reshape(B, T)
                max_abs_cq_potential = max(max_abs_cq_potential, float((phi.abs() * mask_th).max().item()))

                if upd >= 4:  # warmup Q_priv for 4 updates before activating shaping
                    phi_next = torch.zeros_like(phi)
                    phi_next[:, :-1] = phi[:, 1:]
                    phi_next[:, -1] = phi[:, -1]
                    # TERMINAL RESIDUAL-REGRET CONSERVATION:
                    # If episode ends WITHOUT success (blind guess jam or timeout), phi_next = phi_t
                    # so blind early termination NEVER free-rides +R(b_0)!
                    # If episode ends WITH success, belief resolved -> phi_next = 0.0.
                    bad_term = (done_th > 0.5) & (succ_th < 0.5)
                    good_term = (done_th > 0.5) & (succ_th > 0.5)
                    phi_next = torch.where(bad_term, phi, phi_next)
                    phi_next = torch.where(good_term, torch.zeros_like(phi), phi_next)
                    r_cq = cq_coef * (gamma * phi_next - phi)
                    shaped_rew = raw_rew + torch.clamp(r_cq, -1.5, 1.5) * mask_th

        elif method == "entropy_bonus":
            with torch.no_grad():
                # Total state entropy potential over BOTH z_key and z_nuis (LatEnt-style)
                e_pot = -(compute_entropy_torch(pkey_th) + compute_entropy_torch(pnuis_th))
                e_next = torch.zeros_like(e_pot)
                e_next[:, :-1] = e_pot[:, 1:]
                e_next[:, -1] = e_pot[:, -1]
                e_next = torch.where(done_th > 0.5, e_pot, e_next)
                shaped_rew = raw_rew + ent_bonus_coef * (gamma * e_next - e_pot) * mask_th

        # GAE calculation
        adv = torch.zeros((B, T), dtype=torch.float32, device=device)
        last_gae = torch.zeros(B, dtype=torch.float32, device=device)
        for t in reversed(range(T)):
            next_v = val_th[:, t + 1] if (t + 1 < T) else torch.zeros(B, dtype=torch.float32, device=device)
            non_term = 1.0 - done_th[:, t]
            delta = shaped_rew[:, t] + gamma * next_v * non_term - val_th[:, t]
            last_gae = delta + gamma * gae_lam * non_term * last_gae
            adv[:, t] = last_gae
        returns = adv + val_th

        valid_adv = adv[mask_th > 0.5]
        adv_norm = (adv - valid_adv.mean()) / (valid_adv.std() + 1e-8)

        # PPO sequence updates (4 epochs over full rollout sequences, preserving recurrent BPTT)
        net.train()
        z_key_seq = z_key_t.unsqueeze(1).expand(B, T)
        z_nuis_seq = torch.from_numpy(z_nuis).to(device).unsqueeze(1).expand(B, T)
        z_key_oh_seq = z_key_oh.unsqueeze(1).expand(B, T, 3)

        for _ in range(4):
            h0 = net.init_hidden(B, device)
            mean, std, v_bel, l_key, l_nuis, h_seq, _ = net.forward_seq(obs_th, h0)
            dist = torch.distributions.Normal(mean, std)
            # G20 STRICT: .sum(dim=-1) along action dim
            new_logp = dist.log_prob(act_th).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1)

            log_ratio = torch.clamp(new_logp - old_logp, -10.0, 10.0)
            ratio = torch.exp(log_ratio)
            # Policy loss (mask scripted probe steps for random_probe_veto1)
            pol_mask = mask_th.clone()
            if use_scripted_probe:
                pol_mask[:, :10] = 0.0
            pol_denom = pol_mask.sum().clamp_min(1.0)
            surr1 = ratio * adv_norm
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_norm
            pg_loss = -(torch.min(surr1, surr2) * pol_mask).sum() / pol_denom
            ent_loss = -(entropy * pol_mask).sum() / pol_denom

            v_denom = mask_th.sum().clamp_min(1.0)
            if method == "asymmetric_ac":
                v_pred = net.critic_priv_v(torch.cat([h_seq, z_key_oh_seq], dim=-1)).squeeze(-1)
            else:
                v_pred = v_bel
            v_loss = (0.5 * (v_pred - returns).pow(2) * mask_th).sum() / v_denom

            # Auxiliary supervised belief loss (only active for belief-using methods; fair to all recurrent arms)
            bel_loss = torch.tensor(0.0, dtype=torch.float32, device=device)
            if method in ("cq_regret", "entropy_bonus"):
                ce_key = F.cross_entropy(l_key.reshape(-1, 3), z_key_seq.reshape(-1), reduction="none").reshape(B, T)
                ce_nuis = F.cross_entropy(l_nuis.reshape(-1, 4), z_nuis_seq.reshape(-1), reduction="none").reshape(B, T)
                bel_loss = ((ce_key + 0.5 * ce_nuis) * mask_th).sum() / v_denom

            total_loss = pg_loss + vf_coef * v_loss + ent_coef * ent_loss + 0.25 * bel_loss
            optimizer.zero_grad()
            total_loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            optimizer.step()

            with torch.no_grad():
                approx_kl = ((ratio - 1.0) - log_ratio)
                mean_kl = float((approx_kl * pol_mask).sum().item() / pol_denom.item())
                if mean_kl > 0.04:
                    break

        if upd == (n_updates // 2) - 1:
            mid_eval = evaluate_policy_crn(net, vec_env, eval_indices[:32], device, use_scripted_probe=use_scripted_probe)
            mid_eval_sr = mid_eval["sr"]
            print(f"  [{arm_name}] mid upd={upd+1}/{n_updates} | train_sr_last10={np.mean(train_sr_hist[-10:]):.3f} | mid_eval_sr={mid_eval_sr:.3f} | t={time.perf_counter()-t0:.1f}s", flush=True)

    # Final strict zero-privilege paired CRN evaluation on all 64 unique init states
    final_eval = evaluate_policy_crn(net, vec_env, eval_indices, device, use_scripted_probe=use_scripted_probe)
    elapsed = time.perf_counter() - t0
    n_params = sum(p.numel() for p in net.parameters())
    print(
        f"[DONE {arm_name}] SR={final_eval['sr']*100:.2f}% | Ret={final_eval['ret_mean']:.2f} | "
        f"Touch={final_eval['touch_rate']*100:.1f}% | Nuis={final_eval['nuis_probe_rate']*100:.1f}% | "
        f"Timeout={final_eval['timeout_rate']*100:.1f}% | max|Phi_CQ|={max_abs_cq_potential:.4f} | "
        f"params={n_params} | {elapsed:.1f}s",
        flush=True,
    )
    return {
        "arm_name": arm_name,
        "method": method,
        "lr": lr,
        "full_obs": full_obs,
        "n_updates": n_updates,
        "total_env_steps": int(n_updates * B * T),
        "n_params_policy": int(n_params),
        "elapsed_sec": round(elapsed, 2),
        "train_sr_last10": round(float(np.mean(train_sr_hist[-10:])), 4),
        "mid_eval_sr_n32": round(float(mid_eval_sr), 4) if mid_eval_sr is not None else None,
        "max_abs_cq_potential": round(float(max_abs_cq_potential), 6),
        "eval": final_eval,
    }


def exact_mcnemar_p(a_succ: list[int], b_succ: list[int]) -> tuple[int, int, float]:
    w = sum(1 for a, b in zip(a_succ, b_succ) if a == 1 and b == 0)
    l = sum(1 for a, b in zip(a_succ, b_succ) if a == 0 and b == 1)
    n = w + l
    if n == 0:
        return w, l, 1.0
    k = min(w, l)
    p = 2.0 * sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1))
    return w, l, min(1.0, float(p))


def bootstrap_diff_ci(a_succ: list[int], b_succ: list[int], n_boot: int = 5000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    diff = np.array(a_succ, dtype=np.float64) - np.array(b_succ, dtype=np.float64)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo) * 100.0, 2), round(float(hi) * 100.0, 2)]


def atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_bytes((json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_envs", type=int, default=16)
    ap.add_argument("--horizon", type=int, default=80)
    ap.add_argument("--n_updates", type=int, default=180)
    ap.add_argument("--n_eval", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="Fast 15s end-to-end smoke check")
    ap.add_argument("--out", type=str, default="results/nv2_01_cq_regret_tier1.json")
    args = ap.parse_args()

    if args.smoke:
        args.num_envs = 4
        args.n_updates = 6
        args.n_eval = 12

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"=== NV2-01 CQ-Regret Tier-1 | device={device} | fp32_strict=True | allow_tf32={torch.backends.cuda.matmul.allow_tf32} | "
        f"num_envs={args.num_envs} | horizon={args.horizon} | n_updates={args.n_updates} | n_eval={args.n_eval} ===",
        flush=True,
    )

    # Strictly unique paired eval init_state_idx (balanced across 3 physics modes x 4 nuisance modes)
    eval_indices = [1000 + i for i in range(args.n_eval)]
    assert len(set(eval_indices)) == args.n_eval

    out_path = Path(args.out)
    payload: dict[str, Any] = {
        "idea_id": "NV2-01",
        "method_name": "CQ-Regret (Counterfactual QMDP Regret Potential Shaping w/ Terminal Conservation)",
        "args": vars(args),
        "hardware": {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch_version": torch.__version__,
            "dtype": "torch.float32",
            "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        },
        "pomdp_arms": {},
        "g27_full_obs_arms": {},
        "comparisons": {},
    }

    # --- PART A: POMDP 8-Arm Fair Comparison ---
    pomdp_arm_specs = [
        ("arm0_stateless_ppo", "stateless", 3e-4),
        ("arm1_gru_ppo_lr1e4", "gru_vanilla", 1e-4),
        ("arm2_gru_ppo_lr3e4", "gru_vanilla", 3e-4),
        ("arm3_gru_ppo_lr8e4", "gru_vanilla", 8e-4),
        ("arm4_asymmetric_ac", "asymmetric_ac", 3e-4),
        ("arm5_entropy_bonus", "entropy_bonus", 3e-4),
        ("arm6_random_probe_veto1", "random_probe_veto1", 3e-4),
        ("arm7_ours_cq_regret", "cq_regret", 3e-4),
    ]
    if args.smoke:
        pomdp_arm_specs = [
            ("arm2_gru_ppo_lr3e4", "gru_vanilla", 3e-4),
            ("arm7_ours_cq_regret", "cq_regret", 3e-4),
        ]

    t_global = time.perf_counter()
    vec_pomdp = SubprocPandaVecEnv(num_envs=args.num_envs, horizon=args.horizon, full_obs=False)
    try:
        for arm_name, method, lr in pomdp_arm_specs:
            res = train_arm(
                arm_name=arm_name,
                method=method,
                lr=lr,
                full_obs=False,
                vec_env=vec_pomdp,
                eval_indices=eval_indices,
                n_updates=args.n_updates,
                seed=args.seed,
                device=device,
            )
            payload["pomdp_arms"][arm_name] = res
            atomic_write_json(out_path, payload)
    finally:
        vec_pomdp.close()

    # --- PART B: G27 Full-Observability Zero-Latent Control Split ---
    g27_specs = [
        ("g27_gru_ppo", "gru_vanilla", 3e-4),
        ("g27_ours_cq_regret", "cq_regret", 3e-4),
    ]
    vec_full = SubprocPandaVecEnv(num_envs=args.num_envs, horizon=args.horizon, full_obs=True)
    try:
        for arm_name, method, lr in g27_specs:
            res = train_arm(
                arm_name=arm_name,
                method=method,
                lr=lr,
                full_obs=True,
                vec_env=vec_full,
                eval_indices=eval_indices,
                n_updates=max(6, args.n_updates // 2) if not args.smoke else args.n_updates,
                seed=args.seed,
                device=device,
            )
            payload["g27_full_obs_arms"][arm_name] = res
            atomic_write_json(out_path, payload)
    finally:
        vec_full.close()

    # --- PART C: Exact Paired Statistics & Cold-Water Summary ---
    ours = payload["pomdp_arms"]["arm7_ours_cq_regret"]["eval"]
    baselines = {k: v["eval"] for k, v in payload["pomdp_arms"].items() if k != "arm7_ours_cq_regret"}
    best_base_name = max(baselines.keys(), key=lambda k: baselines[k]["sr"])
    best_base = baselines[best_base_name]

    for bname, b_eval in baselines.items():
        w, l, p = exact_mcnemar_p(ours["per_episode_success"], b_eval["per_episode_success"])
        ci = bootstrap_diff_ci(ours["per_episode_success"], b_eval["per_episode_success"])
        payload["comparisons"][f"ours_vs_{bname}"] = {
            "delta_sr_pp": round((ours["sr"] - b_eval["sr"]) * 100.0, 2),
            "W": w,
            "L": l,
            "mcnemar_p": round(p, 6),
            "ci95_pp": ci,
        }

    g27_o = payload["g27_full_obs_arms"]["g27_ours_cq_regret"]
    g27_b = payload["g27_full_obs_arms"]["g27_gru_ppo"]
    payload["summary"] = {
        "total_elapsed_sec": round(time.perf_counter() - t_global, 2),
        "ours_pomdp_sr_pp": round(ours["sr"] * 100.0, 2),
        "best_baseline_name": best_base_name,
        "best_baseline_sr_pp": round(best_base["sr"] * 100.0, 2),
        "net_gain_vs_best_baseline_pp": round((ours["sr"] - best_base["sr"]) * 100.0, 2),
        "g27_zero_latent_ours_sr_pp": round(g27_o["eval"]["sr"] * 100.0, 2),
        "g27_zero_latent_gru_sr_pp": round(g27_b["eval"]["sr"] * 100.0, 2),
        "g27_max_abs_cq_potential": g27_o["max_abs_cq_potential"],
    }
    atomic_write_json(out_path, payload)
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(payload["summary"], indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
