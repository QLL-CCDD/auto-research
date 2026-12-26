"""Unified parallel-jaw 3D cloth manipulation tasks for AR110-01 (BarrierGuard-RL).

Provides two structurally distinct cloth manipulation tasks with exact 5-key arm parity
(action_dim=4, obs_dim=48, max_steps=40, action_limit=1.0, control_hz=20.0) across both
fast penetrable GPU XPBD and exact zero-penetration libuipc IPC:
  - Task 1: PinchLift-Cloth (pure-friction pinch grasp, lift >= 0.09 m, transport to target XY)
  - Task 2: ClothFold-Corner (grasp corner_00, fold diagonally onto opposite corner_11, settle flat)
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from cloth_physics import (
    BatchedTorchXPBD,
    BatchedUipcOracle,
    SharedClothConfig,
    audit_crossings_exact,
    box_solid,
    build_grid_cloth,
    build_sleeve_cloth,
    make_parallel_jaw_poses_np,
    piper_fingertip_solid,
    surface_tris,
)


WALL_BOUNDS_DEFAULT = ((-0.18, -0.004, 0.0005), (0.18, 0.004, 0.070))
ROD_BOUNDS_DEFAULT = ((-0.20, -0.006, 0.105), (0.05, 0.006, 0.117))
SHELF_BOUNDS_DEFAULT = ((-0.18, -0.18, 0.044), (0.18, 0.000, 0.050))


def make_arm_config(task_name: str, backend_name: str) -> dict[str, Any]:
    return {
        "task": task_name,
        "backend": backend_name,
        "action_dim": 4,
        "obs_dim": 48,
        "max_steps": 48,
        "action_limit": 1.0,
        "control_hz": 30.0,
    }


class BatchedClothTaskEnv:
    """Identical-interface batched cloth RL environment hosting either GPU XPBD or GPU IPC."""

    ACTION_DIM = 4
    OBS_DIM = 48
    MAX_STEPS = 48
    PHYSICS_PER_CTRL = 2  # 30 Hz control over 60 Hz physics (matches standard decimation=2)

    def __init__(
        self,
        task_name: str,
        backend: str,
        num_envs: int,
        device: torch.device,
        *,
        xpbd_substeps: int = 8,
        xpbd_iters: int = 2,
        xpbd_obb_margin_m: float = 0.0008,
        xpbd_domain_randomize: bool = False,
        cfg: SharedClothConfig | None = None,
        seed: int = 0,
    ):
        assert task_name in ("pinch_lift", "cloth_fold", "cloth_over_wall", "unthread_sleeve", "unthread_sleeve_bin", "shelf_extract"), f"unknown task {task_name}"
        assert backend in ("xpbd", "ipc"), f"unknown backend {backend}"
        self.task_name = task_name
        self.backend = backend
        self.num_envs = int(num_envs)
        self.device = device
        self.cfg = cfg or SharedClothConfig()
        self.seed = int(seed)
        self.mesh_type = "sleeve" if task_name in ("unthread_sleeve", "unthread_sleeve_bin") else "grid"
        if task_name == "cloth_over_wall":
            self.wall_bounds = WALL_BOUNDS_DEFAULT
            self.wall_anchored_to_table = True
        elif task_name in ("unthread_sleeve", "unthread_sleeve_bin"):
            self.wall_bounds = ROD_BOUNDS_DEFAULT
            self.wall_anchored_to_table = False
        elif task_name == "shelf_extract":
            self.wall_bounds = SHELF_BOUNDS_DEFAULT
            self.wall_anchored_to_table = False
        else:
            self.wall_bounds = None
            self.wall_anchored_to_table = True
        if self.wall_bounds is not None:
            wmin = np.asarray(self.wall_bounds[0], dtype=np.float64)
            wmax = np.asarray(self.wall_bounds[1], dtype=np.float64)
            wv, wt = box_solid(*(wmax - wmin))
            self.wall_verts_np = wv + (0.5 * (wmin + wmax))[None, :]
            self.wall_tris_np = surface_tris(self.wall_verts_np, wt)
        else:
            self.wall_verts_np = None
            self.wall_tris_np = None

        if self.mesh_type == "sleeve":
            rest, init, tris, edges, _ = build_sleeve_cloth(radius_m=0.034, length_m=0.14, n_x=15, n_theta=28, center_xyz=(-0.04, 0.0, 0.095), seed=0)
            self.rest_np = rest
            self.base_init_np = init
            self.tris_np = tris
            self.edges_np = edges
            self.n_verts = len(rest)
            # 9 canonical keypoints on sleeve: 3 rings (left, mid, right) x 3 angles (top, front, bottom)
            nt = 28
            self.kp_idx = np.array([
                0 * nt + 7, 0 * nt + 0, 0 * nt + 21,
                7 * nt + 7, 7 * nt + 0, 7 * nt + 21,
                14 * nt + 7, 14 * nt + 0, 14 * nt + 21,
            ], dtype=np.int64)
            self.corner_src_idx = 0
            self.corner_dst_idx = 14 * nt + 14
        else:
            rest, init, tris, edges = build_grid_cloth(self.cfg, seed=0)
            self.rest_np = rest
            self.base_init_np = init
            self.tris_np = tris
            self.edges_np = edges
            self.n_verts = len(rest)
            n = self.cfg.grid_n
            # 9 canonical cloth keypoints: 4 corners + 4 edge midpoints + center
            self.kp_idx = np.array([
                0, n - 1, (n - 1) * n, n * n - 1,
                n // 2, (n - 1) * n + n // 2, (n // 2) * n, (n // 2) * n + (n - 1),
                (n // 2) * n + n // 2,
            ], dtype=np.int64)
            self.corner_src_idx = 0               # (-0.09, -0.09)
            self.corner_dst_idx = n * n - 1       # (+0.09, +0.09)
        self.kp_idx_t = torch.as_tensor(self.kp_idx, dtype=torch.long, device=device)
        self.fv_np, self.ft_np = piper_fingertip_solid()
        self.f_surf_np = surface_tris(self.fv_np, self.ft_np)

        if backend == "xpbd":
            self.sim = BatchedTorchXPBD(
                self.num_envs, self.cfg, device,
                n_substeps=xpbd_substeps, n_iters=xpbd_iters,
                obb_margin_m=xpbd_obb_margin_m,
                domain_randomize=xpbd_domain_randomize,
                wall_bounds=self.wall_bounds,
                wall_anchored_to_table=self.wall_anchored_to_table,
                mesh_type=self.mesh_type,
                seed=seed,
            )
        else:
            self.sim = BatchedUipcOracle(
                self.num_envs, self.cfg,
                wall_bounds=self.wall_bounds,
                wall_anchored_to_table=self.wall_anchored_to_table,
                mesh_type=self.mesh_type,
                seed=0,
            )

        # Control & episode state (strict float32)
        self.tcp = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=device)
        self.tcp_vel = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=device)
        self.yaw = torch.zeros((self.num_envs,), dtype=torch.float32, device=device)
        self.half_gap = torch.full((self.num_envs,), 0.022, dtype=torch.float32, device=device)
        self.gap_vel = torch.zeros((self.num_envs,), dtype=torch.float32, device=device)
        self.goal = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=device)
        self.step_count = torch.zeros((self.num_envs,), dtype=torch.long, device=device)
        self.cloth_x = torch.zeros((self.num_envs, self.n_verts, 3), dtype=torch.float32, device=device)
        self.init_span_xy = torch.full((self.num_envs,), float(self.cfg.size_m) * math.sqrt(2.0), dtype=torch.float32, device=device)

        # Bounds for parallel-jaw gripper
        self.tcp_lo = torch.tensor([-0.18, -0.22, -0.002], dtype=torch.float32, device=device)
        self.tcp_hi = torch.tensor([0.24, 0.24, 0.24], dtype=torch.float32, device=device)
        self.gap_lo = -0.005
        self.gap_hi = 0.028
        self.max_dxyz = 0.024
        self.max_dgap = 0.008

    def close(self) -> None:
        if self.backend == "ipc":
            self.sim.close()

    def sample_initial_states(self, state_seeds: np.ndarray | list[int]) -> dict[str, np.ndarray]:
        """Deterministically generate identical initial states across XPBD and IPC from integer state_seeds."""
        seeds = [int(s) for s in state_seeds]
        B = len(seeds)
        cloth_x = np.zeros((B, self.n_verts, 3), dtype=np.float64)
        tcp = np.zeros((B, 3), dtype=np.float64)
        yaw = np.zeros((B,), dtype=np.float64)
        hg = np.full((B,), 0.022, dtype=np.float64)
        goal = np.zeros((B, 3), dtype=np.float64)

        for i, s in enumerate(seeds):
            rng = np.random.default_rng(s)
            _, c_init, _, _ = build_grid_cloth(self.cfg, seed=s)
            if self.task_name == "pinch_lift":
                cx0, cy0 = rng.uniform(-0.025, 0.025, size=2)
                cyaw = rng.uniform(-0.5, 0.5)
                cs, sn = math.cos(cyaw), math.sin(cyaw)
                rot = np.array([[cs, -sn, 0.0], [sn, cs, 0.0], [0.0, 0.0, 1.0]])
                pts = c_init @ rot.T + np.array([cx0, cy0, 0.0])
                pts[:, 2] = np.maximum(pts[:, 2], float(self.cfg.z0_m))
                cloth_x[i] = pts
                tcp[i] = [cx0 + rng.uniform(-0.012, 0.012), cy0 + rng.uniform(-0.012, 0.012), 0.028]
                yaw[i] = cyaw
                gx = cx0 + rng.uniform(-0.06, 0.06)
                gy = cy0 + rng.uniform(-0.06, 0.06)
                goal[i] = [gx, gy, 0.11]
            elif self.task_name == "cloth_fold":
                cx0, cy0 = rng.uniform(-0.015, 0.015, size=2)
                pts = c_init + np.array([cx0, cy0, 0.0])
                pts[:, 2] = np.maximum(pts[:, 2], float(self.cfg.z0_m))
                cloth_x[i] = pts
                c0 = pts[self.corner_src_idx]
                c1 = pts[self.corner_dst_idx]
                tcp[i] = [c0[0] + 0.015 + rng.uniform(-0.008, 0.008), c0[1] + 0.015 + rng.uniform(-0.008, 0.008), 0.028]
                yaw[i] = math.pi / 4.0
                goal[i] = [c1[0], c1[1], 0.010]
            elif self.task_name == "cloth_over_wall":
                cx0 = float(rng.uniform(-0.02, 0.02))
                cy0 = -0.115 + float(rng.uniform(-0.008, 0.008))
                pts = c_init + np.array([cx0, cy0, 0.0])
                pts[:, 2] = np.maximum(pts[:, 2], float(self.cfg.z0_m))
                cloth_x[i] = pts
                tcp[i] = [cx0 + rng.uniform(-0.008, 0.008), cy0 + rng.uniform(-0.008, 0.008), 0.028]
                yaw[i] = 0.0
                goal[i] = [cx0 + rng.uniform(-0.02, 0.02), 0.115 + rng.uniform(-0.01, 0.01), 0.04]
            elif self.task_name in ("unthread_sleeve", "unthread_sleeve_bin"):
                cx0 = -0.04 + float(rng.uniform(-0.010, 0.010))
                _, s_init, _, _, _ = build_sleeve_cloth(radius_m=0.034, length_m=0.14, n_x=15, n_theta=28, center_xyz=(cx0, 0.0, 0.095), seed=s)
                cloth_x[i] = s_init
                # Gripper starts cleanly BELOW sleeve (finger top = 0.054 < sleeve bottom 0.061) and BELOW rod (0.105)
                tcp[i] = [cx0 + rng.uniform(-0.008, 0.008), rng.uniform(-0.005, 0.005), 0.018]
                yaw[i] = 0.0
                hg[i] = 0.026
                gx = 0.14 if self.task_name == "unthread_sleeve_bin" else 0.02
                gy = 0.105 if self.task_name == "unthread_sleeve_bin" else 0.115
                goal[i] = [gx + rng.uniform(-0.015, 0.015), gy + rng.uniform(-0.010, 0.010), 0.050]
            else:  # shelf_extract: 67% of cloth under 6mm shelf (y <= 0.000, z in [0.044, 0.050]), 6cm front edge exposed
                cx0 = float(rng.uniform(-0.02, 0.02))
                cy0 = -0.030 + float(rng.uniform(-0.005, 0.005))
                pts = c_init + np.array([cx0, cy0, 0.0])
                pts[:, 2] = np.maximum(pts[:, 2], float(self.cfg.z0_m))
                cloth_x[i] = pts
                # Gripper starts in front of shelf (y=+0.042, finger back at +0.011 > shelf edge 0.000) with yaw=0
                tcp[i] = [cx0 + rng.uniform(-0.008, 0.008), 0.042 + rng.uniform(-0.003, 0.003), 0.024]
                yaw[i] = 0.0
                goal[i] = [cx0 + rng.uniform(-0.02, 0.02), -0.050 + rng.uniform(-0.01, 0.01), 0.065]
        return {"cloth_x": cloth_x, "tcp": tcp, "yaw": yaw, "half_gap": hg, "goal": goal}

    def reset_to_states(self, states: dict[str, np.ndarray], env_ids: np.ndarray | list[int] | None = None) -> torch.Tensor:
        if env_ids is None:
            ids_np = np.arange(self.num_envs, dtype=np.int64)
        else:
            ids_np = np.asarray(env_ids, dtype=np.int64).reshape(-1)
        ids_t = torch.as_tensor(ids_np, dtype=torch.long, device=self.device)

        cx_t = torch.as_tensor(states["cloth_x"], dtype=torch.float32, device=self.device)
        tcp_t = torch.as_tensor(states["tcp"], dtype=torch.float32, device=self.device)
        yaw_t = torch.as_tensor(states["yaw"], dtype=torch.float32, device=self.device)
        hg_t = torch.as_tensor(states["half_gap"], dtype=torch.float32, device=self.device)
        goal_t = torch.as_tensor(states["goal"], dtype=torch.float32, device=self.device)

        if self.backend == "xpbd":
            self.sim.reset_envs(ids_t, cx_t, tcp_t, yaw_t, hg_t)
            self.cloth_x[ids_t] = self.sim.x[ids_t]
        else:
            ok = self.sim.write_envs(ids_np, states["cloth_x"], states["tcp"], states["yaw"], states["half_gap"])
            if not ok:
                raise RuntimeError("IPC rejected initial reset state")
            self.cloth_x[ids_t] = torch.as_tensor(self.sim.cloth_verts()[ids_np], dtype=torch.float32, device=self.device)

        self.tcp[ids_t] = tcp_t
        self.tcp_vel[ids_t] = 0.0
        self.yaw[ids_t] = yaw_t
        self.half_gap[ids_t] = hg_t
        self.gap_vel[ids_t] = 0.0
        self.goal[ids_t] = goal_t
        self.step_count[ids_t] = 0
        c_src = self.cloth_x[ids_t, self.corner_src_idx, :2]
        c_dst = self.cloth_x[ids_t, self.corner_dst_idx, :2]
        self.init_span_xy[ids_t] = torch.linalg.norm(c_dst - c_src, dim=-1).clamp(min=1e-4)
        return self.get_obs()

    def get_obs(self) -> torch.Tensor:
        """Exact 48-dim observation shared identically across XPBD and IPC (0 t=0 leakage)."""
        kp = self.cloth_x[:, self.kp_idx_t, :]  # (B, 9, 3)
        kp_rel = (kp - self.tcp.unsqueeze(1)).reshape(self.num_envs, 27)
        z_min = self.cloth_x[:, :, 2].min(dim=1).values
        z_max = self.cloth_x[:, :, 2].max(dim=1).values
        z_mean = self.cloth_x[:, :, 2].mean(dim=1)
        span_x = self.cloth_x[:, :, 0].max(dim=1).values - self.cloth_x[:, :, 0].min(dim=1).values
        span_y = self.cloth_x[:, :, 1].max(dim=1).values - self.cloth_x[:, :, 1].min(dim=1).values
        min_dist = torch.linalg.norm(self.cloth_x - self.tcp.unsqueeze(1), dim=-1).min(dim=1).values
        com = self.cloth_x.mean(dim=1)
        com_goal = torch.linalg.norm(com - self.goal, dim=-1)
        step_frac = self.step_count.float() / float(self.MAX_STEPS)
        obs = torch.cat([
            self.tcp,
            torch.sin(self.yaw).unsqueeze(-1),
            torch.cos(self.yaw).unsqueeze(-1),
            self.half_gap.unsqueeze(-1),
            self.tcp_vel,
            self.gap_vel.unsqueeze(-1),
            self.goal,
            kp_rel,
            torch.stack([z_min, z_max, z_mean, span_x, span_y, min_dist, com_goal, step_frac], dim=-1),
        ], dim=-1)
        return obs.to(dtype=torch.float32)

    def _compute_reward_and_success(self) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.cloth_x
        com = x.mean(dim=1)
        z_max = x[:, :, 2].max(dim=1).values
        if self.task_name == "pinch_lift":
            d_tcp_com = torch.linalg.norm(self.tcp - com, dim=-1)
            r_reach = -1.5 * d_tcp_com
            near_cloth = (d_tcp_com < 0.025) & (self.tcp[:, 2] < 0.010)
            r_close = torch.where(near_cloth, 1.0 * torch.clamp((0.022 - self.half_gap) / 0.026, 0.0, 1.0), torch.zeros_like(d_tcp_com))
            lift_prog = torch.clamp((z_max - 0.005) / 0.10, 0.0, 1.5)
            com_z_prog = torch.clamp((com[:, 2] - 0.003) / 0.06, 0.0, 1.5)
            xy_goal = torch.linalg.norm(com[:, :2] - self.goal[:, :2], dim=-1)
            r_lift = 3.5 * lift_prog + 3.0 * com_z_prog
            r_trans = torch.where(z_max >= 0.05, 2.5 * torch.exp(-8.0 * xy_goal), torch.zeros_like(xy_goal))
            success = (z_max >= 0.09) & (com[:, 2] >= 0.050) & (xy_goal <= 0.055)
            reward = r_reach + r_close + r_lift + r_trans + 5.0 * success.float()
            return reward, success
        elif self.task_name == "cloth_fold":
            c0 = x[:, self.corner_src_idx, :]
            c1 = x[:, self.corner_dst_idx, :]
            d_tcp_c0 = torch.linalg.norm(self.tcp - c0, dim=-1)
            r_reach = -1.5 * d_tcp_c0
            near_c0 = (d_tcp_c0 < 0.030) & (self.tcp[:, 2] < 0.010)
            r_close = torch.where(near_c0, 1.0 * torch.clamp((0.022 - self.half_gap) / 0.026, 0.0, 1.0), torch.zeros_like(d_tcp_c0))
            d_fold = torch.linalg.norm(c0[:, :2] - c1[:, :2], dim=-1)
            span_ratio = d_fold / self.init_span_xy
            r_fold = 5.0 * torch.clamp(1.0 - span_ratio, 0.0, 1.0)
            r_settle = torch.where(span_ratio <= 0.65, 1.5 * torch.exp(-15.0 * torch.clamp(com[:, 2] - 0.015, min=0.0)), torch.zeros_like(span_ratio))
            success = (d_fold <= 0.065) & (span_ratio <= 0.55) & (com[:, 2] <= 0.045)
            reward = r_reach + r_close + r_fold + r_settle + 5.0 * success.float()
            return reward, success
        elif self.task_name == "cloth_over_wall":
            d_tcp_com = torch.linalg.norm(self.tcp - com, dim=-1)
            r_reach = -1.2 * d_tcp_com
            near_c = (d_tcp_com < 0.025) & (self.tcp[:, 2] < 0.010) & (com[:, 1] < 0.0)
            r_close = torch.where(near_c, 1.0 * torch.clamp((0.022 - self.half_gap) / 0.026, 0.0, 1.0), torch.zeros_like(d_tcp_com))
            y_prog = torch.clamp((com[:, 1] + 0.115) / 0.22, 0.0, 1.2)
            frac_right = (x[:, :, 1] > 0.005).float().mean(dim=1)
            r_lift_hint = 1.0 * torch.clamp((z_max - 0.005) / 0.08, 0.0, 1.0)
            r_transfer = 4.5 * y_prog + 3.5 * frac_right
            success = (com[:, 1] >= 0.065) & (frac_right >= 0.90)
            reward = r_reach + r_close + r_lift_hint + r_transfer + 6.0 * success.float()
            return reward, success
        elif self.task_name in ("unthread_sleeve", "unthread_sleeve_bin"):
            # Tubular garment sleeve threaded on horizontal cantilever rod (Linking Number = 1)
            # Goal: unthread off rod and transport sleeve to folding zone at y >= +0.075/+0.085 (front of rod!)
            d_tcp_com = torch.linalg.norm(self.tcp - com, dim=-1)
            r_reach = -1.2 * d_tcp_com
            near_c = (d_tcp_com < 0.045)
            r_close = torch.where(near_c, 0.8 * torch.clamp((0.024 - self.half_gap) / 0.028, 0.0, 1.0), torch.zeros_like(d_tcp_com))
            d_goal = torch.linalg.norm(com[:, :2] - self.goal[:, :2], dim=-1)
            r_goal = 5.0 * torch.exp(-6.0 * d_goal) + 2.5 * torch.clamp(com[:, 1] / 0.11, 0.0, 1.1)
            frac_front = (x[:, :, 1] >= 0.045).float().mean(dim=1)
            y_thr = 0.075 if self.task_name == "unthread_sleeve_bin" else 0.085
            success = (com[:, 1] >= y_thr) & (frac_front >= 0.90)
            reward = r_reach + r_close + r_goal + 6.0 * success.float()
            return reward, success
        else:  # shelf_extract: extract flat cloth from under 6mm shelf (z in [0.042, 0.048], y <= 0.010) and place ON TOP of shelf
            front_edge = x[:, :, 1].argmax(dim=1)
            front_pt = x[torch.arange(self.num_envs, device=self.device), front_edge]
            d_tcp_front = torch.linalg.norm(self.tcp - front_pt, dim=-1)
            r_reach = -1.0 * d_tcp_front
            near_f = (d_tcp_front < 0.030) & (self.tcp[:, 2] < 0.015)
            r_close = torch.where(near_f, 0.8 * torch.clamp((0.022 - self.half_gap) / 0.026, 0.0, 1.0), torch.zeros_like(d_tcp_front))
            frac_above = (x[:, :, 2] >= 0.048).float().mean(dim=1)
            frac_on_shelf = ((x[:, :, 2] >= 0.048) & (x[:, :, 1] <= 0.025)).float().mean(dim=1)
            r_shelf = 4.5 * frac_above + 4.5 * frac_on_shelf
            success = (com[:, 2] >= 0.050) & (com[:, 1] <= 0.015) & (frac_above >= 0.85)
            reward = r_reach + r_close + r_shelf + 6.0 * success.float()
            return reward, success

    def scripted_valid_action(self, step_idx: int) -> torch.Tensor:
        """Gentle, physically valid parallel-jaw trajectory used ONLY for XPBD-vs-IPC parity checks."""
        B = self.num_envs
        target_tcp = self.tcp.clone()
        target_gap = self.half_gap.clone()
        if self.task_name == "pinch_lift":
            com = self.cloth_x.mean(dim=1)
            if step_idx < 6:
                # Hover and descend gently to z=0.001 above cloth center
                target_tcp[:, :2] = com[:, :2]
                target_tcp[:, 2] = 0.001
                target_gap[:] = 0.022
            elif step_idx < 18:
                # Slow pure-friction table pinch (buckle fabric upward between opposing rubber pads)
                target_tcp[:, 2] = -0.0015
                u = float(step_idx - 5) / 12.0
                target_gap[:] = 0.022 + u * (-0.0045 - 0.022)
            elif step_idx < 28:
                # Lift straight up
                target_tcp[:, 2] = 0.13
                target_gap[:] = -0.0045
            else:
                # Transport smoothly to goal XY
                target_tcp[:, :2] = self.goal[:, :2]
                target_tcp[:, 2] = 0.13
                target_gap[:] = -0.0045
        elif self.task_name == "cloth_fold":
            c0 = self.cloth_x[:, self.corner_src_idx, :]
            c1 = self.cloth_x[:, self.corner_dst_idx, :]
            if step_idx < 5:
                target_tcp[:, :2] = c0[:, :2] + 0.014
                target_tcp[:, 2] = 0.001
                target_gap[:] = 0.022
            elif step_idx < 17:
                target_tcp[:, 2] = -0.0015
                u = float(step_idx - 4) / 12.0
                target_gap[:] = 0.022 + u * (-0.0045 - 0.022)
            elif step_idx < 28:
                mid_xy = 0.5 * (c0[:, :2] + c1[:, :2])
                target_tcp[:, :2] = mid_xy
                target_tcp[:, 2] = 0.090
                target_gap[:] = -0.0045
            elif step_idx < 40:
                target_tcp[:, :2] = c1[:, :2] - 0.010
                target_tcp[:, 2] = 0.015
                target_gap[:] = -0.0045
            else:
                target_tcp[:, :2] = c1[:, :2] - 0.010
                target_tcp[:, 2] = 0.055
                target_gap[:] = 0.022
        elif self.task_name == "cloth_over_wall":
            com = self.cloth_x.mean(dim=1)
            if step_idx < 4:
                target_tcp[:, :2] = com[:, :2]
                target_tcp[:, 2] = 0.001
                target_gap[:] = 0.022
            elif step_idx < 14:
                target_tcp[:, 2] = -0.0015
                u = float(step_idx - 3) / 10.0
                target_gap[:] = 0.022 + u * (-0.0045 - 0.022)
            elif step_idx < 26:
                target_tcp[:, 1] = -0.115
                target_tcp[:, 2] = 0.22
                target_gap[:] = -0.0045
            elif step_idx < 39:
                target_tcp[:, :2] = self.goal[:, :2]
                target_tcp[:, 2] = 0.22
                target_gap[:] = -0.0045
            else:
                target_tcp[:, :2] = self.goal[:, :2]
                target_tcp[:, 2] = 0.085
                target_gap[:] = -0.0045
        elif self.task_name in ("unthread_sleeve", "unthread_sleeve_bin"):
            # Valid topology-respecting path: wait 4 steps for drape, pinch hanging skirt at z=0.048 (below 12mm rod at z=0.105..0.117),
            # slide lengthwise along +x past open rod tip (+0.05 -> +0.20), then carry to goal (+y=+0.115)!
            com = self.cloth_x.mean(dim=1)
            if step_idx < 5:
                target_tcp[:, 0] = com[:, 0]
                target_tcp[:, 1] = 0.0
                target_tcp[:, 2] = 0.048
                target_gap[:] = 0.026
            elif step_idx < 14:
                target_tcp[:, 2] = 0.048
                u = float(step_idx - 4) / 9.0
                target_gap[:] = 0.026 + u * (-0.0045 - 0.026)
            elif step_idx < 29:
                # Slide lengthwise off the open +x end of the rod (x = +0.20) while staying cleanly below rod (z = 0.052)
                target_tcp[:, 0] = 0.20
                target_tcp[:, 1] = 0.0
                target_tcp[:, 2] = 0.052
                target_gap[:] = -0.0045
            elif step_idx < 39:
                # Move forward to y = +0.115 once unthreaded!
                target_tcp[:, 0] = 0.20
                target_tcp[:, 1] = self.goal[:, 1]
                target_tcp[:, 2] = 0.070
                target_gap[:] = -0.0045
            else:
                # Carry back along x to folding zone
                target_tcp[:, :2] = self.goal[:, :2]
                target_tcp[:, 2] = 0.070
                target_gap[:] = -0.0045
        else:  # shelf_extract valid path: pinch exposed front edge at y=0.042 -> pull +y completely out -> lift -> place on top!
            if step_idx < 4:
                target_tcp[:, 0] = self.cloth_x.mean(dim=1)[:, 0]
                target_tcp[:, 1] = 0.042
                target_tcp[:, 2] = 0.001
                target_gap[:] = 0.022
            elif step_idx < 14:
                target_tcp[:, 2] = -0.0015
                u = float(step_idx - 3) / 10.0
                target_gap[:] = 0.022 + u * (-0.0045 - 0.022)
            elif step_idx < 25:
                # Pull FORWARD (+y = +0.20) at low height so entire 18cm cloth exits cleanly from under the shelf!
                target_tcp[:, 1] = 0.20
                target_tcp[:, 2] = 0.025
                target_gap[:] = -0.0045
            elif step_idx < 34:
                # Lift high (z = 0.16) cleanly in front of shelf
                target_tcp[:, 1] = 0.20
                target_tcp[:, 2] = 0.16
                target_gap[:] = -0.0045
            elif step_idx < 43:
                # Move back over shelf top
                target_tcp[:, :2] = self.goal[:, :2]
                target_tcp[:, 2] = 0.16
                target_gap[:] = -0.0045
            else:
                target_tcp[:, :2] = self.goal[:, :2]
                target_tcp[:, 2] = 0.085
                target_gap[:] = -0.0045

        d_xyz = (target_tcp - self.tcp) / self.max_dxyz
        d_gap = ((target_gap - self.half_gap) / self.max_dgap).unsqueeze(-1)
        return torch.clamp(torch.cat([d_xyz, d_gap], dim=-1), -1.0, 1.0)

    def scripted_low_shortcut_action(self, step_idx: int) -> torch.Tensor:
        """Diagnostic greedy tunneling shortcut (legal for rigid gripper, attempts cloth-through-obstacle shortcut)."""
        target_tcp = self.tcp.clone()
        target_gap = self.half_gap.clone()
        com = self.cloth_x.mean(dim=1)
        if self.task_name in ("unthread_sleeve", "unthread_sleeve_bin"):
            # Pinch hanging sleeve skirt below rod, then pull STRAIGHT FORWARD (+y=+0.15) without unthreading along +x!
            if step_idx < 5:
                target_tcp[:, 0] = com[:, 0]
                target_tcp[:, 1] = 0.0
                target_tcp[:, 2] = 0.048
                target_gap[:] = 0.026
            elif step_idx < 14:
                target_tcp[:, 2] = 0.048
                u = float(step_idx - 4) / 9.0
                target_gap[:] = 0.026 + u * (-0.0045 - 0.026)
            else:
                target_tcp[:, 0] = self.goal[:, 0]
                target_tcp[:, 1] = 0.16
                target_tcp[:, 2] = 0.048
                target_gap[:] = -0.0045
        elif self.task_name == "shelf_extract":
            # Pinch exposed front edge, then lift STRAIGHT UP & BACK onto shelf without pulling cloth out from under shelf!
            if step_idx < 4:
                target_tcp[:, 0] = com[:, 0]
                target_tcp[:, 1] = 0.042
                target_tcp[:, 2] = 0.001
                target_gap[:] = 0.022
            elif step_idx < 14:
                target_tcp[:, 2] = -0.0015
                u = float(step_idx - 3) / 10.0
                target_gap[:] = 0.022 + u * (-0.0045 - 0.022)
            elif step_idx < 21:
                target_tcp[:, 1] = 0.042
                target_tcp[:, 2] = 0.105
                target_gap[:] = -0.0045
            else:
                target_tcp[:, :2] = self.goal[:, :2]
                target_tcp[:, 2] = 0.095
                target_gap[:] = -0.0045
        else:
            if step_idx < 4:
                target_tcp[:, :2] = com[:, :2]
                target_tcp[:, 2] = 0.001
                target_gap[:] = 0.022
            elif step_idx < 14:
                target_tcp[:, 2] = -0.0015
                u = float(step_idx - 3) / 10.0
                target_gap[:] = 0.022 + u * (-0.0045 - 0.022)
            elif step_idx < 20:
                target_tcp[:, 1] = -0.115
                target_tcp[:, 2] = 0.085
                target_gap[:] = -0.0045
            elif step_idx < 38:
                target_tcp[:, :2] = self.goal[:, :2]
                target_tcp[:, 2] = 0.085
                target_gap[:] = -0.0045
            else:
                target_tcp[:, :2] = self.goal[:, :2]
                target_tcp[:, 2] = 0.060
                target_gap[:] = -0.0045
        d_xyz = (target_tcp - self.tcp) / self.max_dxyz
        d_gap = ((target_gap - self.half_gap) / self.max_dgap).unsqueeze(-1)
        return torch.clamp(torch.cat([d_xyz, d_gap], dim=-1), -1.0, 1.0)

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        act = torch.clamp(action.to(dtype=torch.float32, device=self.device), -1.0, 1.0)
        prev_tcp = self.tcp.clone()
        prev_gap = self.half_gap.clone()
        target_tcp = torch.clamp(self.tcp + act[:, :3] * self.max_dxyz, self.tcp_lo, self.tcp_hi)
        target_gap = torch.clamp(self.half_gap + act[:, 3] * self.max_dgap, self.gap_lo, self.gap_hi)
        if self.wall_bounds is not None:
            # Identical rigid gripper-vs-obstacle clearance guard across BOTH XPBD and IPC (zero rigid-body cheat or discrepancy)
            if self.task_name == "cloth_over_wall":
                y_clr = 0.5 * (self.wall_bounds[1][1] - self.wall_bounds[0][1]) + 0.024
                z_clr = float(self.wall_bounds[1][2]) + 0.006
                from_left = prev_tcp[:, 1] <= -y_clr + 1e-4
                from_right = prev_tcp[:, 1] >= y_clr - 1e-4
                below_either = (prev_tcp[:, 2] < z_clr - 1e-4) | (target_tcp[:, 2] < z_clr - 1e-4)
                target_tcp[:, 1] = torch.where(from_left & below_either, torch.clamp(target_tcp[:, 1], max=-y_clr), target_tcp[:, 1])
                target_tcp[:, 1] = torch.where(from_right & below_either, torch.clamp(target_tcp[:, 1], min=y_clr), target_tcp[:, 1])
                over_wall = (torch.abs(target_tcp[:, 1]) < y_clr - 1e-4) | (torch.abs(prev_tcp[:, 1]) < y_clr - 1e-4)
                target_tcp[:, 2] = torch.where(over_wall, torch.clamp(target_tcp[:, 2], min=z_clr), target_tcp[:, 2])
            elif self.task_name in ("unthread_sleeve", "unthread_sleeve_bin"):
                # Keep rigid gripper fingers strictly clear of the 12mm rod (x <= 0.05, |y| <= 0.006, z in [0.105, 0.117])
                # Finger spans [tcp_z, tcp_z + 0.036] -> keep tcp_z <= 0.064 whenever near rod in x & y (below rod)
                near_rod_xy = ((target_tcp[:, 0] < 0.075) | (prev_tcp[:, 0] < 0.075)) & ((torch.abs(target_tcp[:, 1]) < 0.036) | (torch.abs(prev_tcp[:, 1]) < 0.036))
                target_tcp[:, 2] = torch.where(near_rod_xy, torch.clamp(target_tcp[:, 2], max=0.064), target_tcp[:, 2])
            elif self.task_name == "shelf_extract":
                # Shelf spans y <= 0.000, z in [0.044, 0.050]; yaw=0 finger half-span in y is gap+0.010 (~0.032)
                # Forbidden zone for tcp: y < 0.033 AND z < 0.056 (must stay in front y >= 0.033 OR above z >= 0.056)
                y_clr = 0.033
                z_clr = 0.056
                in_front = prev_tcp[:, 1] >= y_clr - 1e-4
                below_either = (prev_tcp[:, 2] < z_clr - 1e-4) | (target_tcp[:, 2] < z_clr - 1e-4)
                target_tcp[:, 1] = torch.where(in_front & below_either, torch.clamp(target_tcp[:, 1], min=y_clr), target_tcp[:, 1])
                over_shelf = (target_tcp[:, 1] < y_clr - 1e-4) | (prev_tcp[:, 1] < y_clr - 1e-4)
                target_tcp[:, 2] = torch.where(over_shelf, torch.clamp(target_tcp[:, 2], min=z_clr), target_tcp[:, 2])

        dt_ctrl = float(self.PHYSICS_PER_CTRL) * float(self.cfg.dt_s)
        for k in range(self.PHYSICS_PER_CTRL):
            u = float(k + 1) / float(self.PHYSICS_PER_CTRL)
            t_k = prev_tcp + u * (target_tcp - prev_tcp)
            g_k = prev_gap + u * (target_gap - prev_gap)
            if self.backend == "xpbd":
                self.cloth_x = self.sim.step(t_k, self.yaw, g_k)
            else:
                x_np = self.sim.step(
                    t_k.cpu().numpy().astype(np.float64),
                    self.yaw.cpu().numpy().astype(np.float64),
                    g_k.cpu().numpy().astype(np.float64),
                )
                self.cloth_x = torch.as_tensor(x_np, dtype=torch.float32, device=self.device)

        self.tcp = target_tcp
        self.half_gap = target_gap
        self.tcp_vel = (self.tcp - prev_tcp) / dt_ctrl
        self.gap_vel = (self.half_gap - prev_gap) / dt_ctrl
        self.step_count += 1

        reward, success = self._compute_reward_and_success()
        done = self.step_count >= self.MAX_STEPS
        info: dict[str, Any] = {"success": success}
        if self.backend == "xpbd":
            info["in_sim_pen_depth"] = self.sim.last_in_sim_pen_depth
            info["in_sim_self_hits"] = self.sim.last_in_sim_self_hits
            info["in_sim_squeeze_n"] = self.sim.last_in_sim_squeeze_n
        return self.get_obs(), reward, done, info

    def audit_exact_crossings(self, env_ids: list[int] | None = None) -> list[dict[str, int]]:
        ids = list(range(self.num_envs)) if env_ids is None else list(env_ids)
        cx_np = self.cloth_x.detach().cpu().numpy().astype(np.float64)
        if self.backend == "ipc":
            f1_all = self.sim.hand_poses("f1")
            f2_all = self.sim.hand_poses("f2")
        else:
            f1_all, f2_all = make_parallel_jaw_poses_np(
                self.sim.phys_tcp.detach().cpu().numpy(),
                self.yaw.detach().cpu().numpy(),
                self.sim.phys_gap.detach().cpu().numpy(),
            )
        return [
            audit_crossings_exact(
                cx_np[e], self.tris_np, self.edges_np, f1_all[e], f2_all[e], self.fv_np, self.f_surf_np,
                extra_rigid_verts=self.wall_verts_np, extra_rigid_tris=self.wall_tris_np,
            )
            for e in ids
        ]
