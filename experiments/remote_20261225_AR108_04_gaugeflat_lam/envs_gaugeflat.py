#!/usr/bin/env python3
"""Authentic non-navigation visual environments and frozen DINOv2-S/14 encoder for AR108-04 GaugeFlat-LAM.

Strictly ZERO navigation/maze environments (pointmaze/antmaze/TwoRoom permanently blocked).
Supports:
  1. Suite 1 (Curved Continuous Physics): DMControl Pixels (Reacher-Hard m=2, CartPole-Swingup m=1,
     Walker-Walk m=6, Cheetah-Run m=6) in BOTH smooth play (rho=0.9) and i.i.d. random (rho=0.0) regimes.
  2. Suite 2 (Contact-Rich Visual Manipulation):
     - OGBench Visual Manipulation (visual-cube-single-play-v0 m=5, cube-double-play-v0, scene-play-v0)
     - Push-T (gym_pusht/PushT-v0 m=2, delta-displacement relative continuous control)
  3. Frozen DINOv2-S/14 (d=384) feature extractor (Regime A), strictly float32 + allow_tf32=False.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


FORBIDDEN_ENV_KEYWORDS = ("maze", "nav", "room", "antmaze", "pointmaze", "tworoom", "robodojo")


def assert_non_navigation_env(env_name: str) -> None:
    low = env_name.lower()
    for kw in FORBIDDEN_ENV_KEYWORDS:
        if kw in low:
            raise ValueError(f"HARD RED-LINE VIOLATION: forbidden navigation/maze env {env_name!r} (matched {kw!r})")


def fingerprint_state(arr: np.ndarray) -> str:
    data = np.ascontiguousarray(np.asarray(arr, dtype=np.float64)).tobytes()
    return hashlib.sha256(data).hexdigest()[:24]


# ---------------------------------------------------------------------------
# Frozen DINOv2-S/14 Visual Encoder (Regime A, d=384)
# ---------------------------------------------------------------------------

class FrozenDINOv2Encoder(nn.Module):
    """Strictly frozen DINOv2-S/14 (d=384) visual encoder in pure torch.float32."""

    def __init__(
        self,
        weights_path: str = "/root/qll/ar-exp/AR108-04/cache/dinov2_vits14_pretrain.pth",
        img_size: int = 224,
        feature_mode: str = "cls",
        device: str = "cuda",
    ) -> None:
        super().__init__()
        import timm

        self.img_size = int(img_size)
        self.feature_mode = str(feature_mode)
        self.device_str = device
        # DINOv2-S/14 official architecture matches timm vit_small_patch14_dinov2.lvd142m
        self.backbone = timm.create_model(
            "vit_small_patch14_dinov2.lvd142m",
            pretrained=False,
            num_classes=0,
            img_size=self.img_size,
        )
        sd = torch.load(weights_path, map_location="cpu", weights_only=True)
        # Handle pos_embed interpolation if img_size != 518 (official checkpoint has 518/14 = 37x37 grid)
        if "pos_embed" in sd and sd["pos_embed"].shape != self.backbone.pos_embed.shape:
            pe = sd["pos_embed"]  # (1, 1 + N_old, C)
            cls_pe = pe[:, :1, :]
            patch_pe = pe[:, 1:, :]
            n_old = patch_pe.shape[1]
            g_old = int(round(n_old ** 0.5))
            g_new = self.img_size // 14
            dim = patch_pe.shape[2]
            patch_pe = patch_pe.reshape(1, g_old, g_old, dim).permute(0, 3, 1, 2).float()
            patch_pe = F.interpolate(patch_pe, size=(g_new, g_new), mode="bicubic", align_corners=False)
            patch_pe = patch_pe.permute(0, 2, 3, 1).reshape(1, g_new * g_new, dim)
            sd["pos_embed"] = torch.cat([cls_pe.float(), patch_pe], dim=1)
        # Map official DINOv2 key names to timm key names if needed
        missing, unexpected = self.backbone.load_state_dict(sd, strict=False)
        # Verify official DINOv2 weights actually loaded cleanly
        if len(missing) > 0 or len(unexpected) > 0:
            # Official Facebook dinov2 uses blocks.X.ls1.gamma while timm uses blocks.X.ls1.gamma (same),
            # check if mask_token is the only unexpected key
            real_unexpected = [k for k in unexpected if "mask_token" not in k]
            if len(missing) > 0 or len(real_unexpected) > 0:
                raise RuntimeError(
                    f"DINOv2-S/14 state_dict mismatch! missing={missing[:10]}, unexpected={real_unexpected[:10]}"
                )
        self.backbone.float().eval().to(device)
        for p in self.backbone.parameters():
            p.requires_grad_(False)

        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self.register_buffer("img_mean", mean)
        self.register_buffer("img_std", std)
        self.latent_dim = 384

        # Fixed deterministic orthonormal Johnson-Lindenstrauss projection for 4x4 spatial pooled patches (16*384 -> 384)
        # Zero trainable parameters, identical across all arms!
        if self.feature_mode == "spatial4x4_jl":
            rng_jl = np.random.RandomState(20261225)
            raw = rng_jl.randn(16 * 384, 384).astype(np.float32)
            # Orthonormalize columns via QR and scale by sqrt(D_in / D_out) for norm preservation
            q_mat, _ = np.linalg.qr(raw, mode="reduced")
            proj = torch.from_numpy((q_mat * np.sqrt(16.0)).astype(np.float32)).to(device)
            self.register_buffer("jl_proj", proj)
        else:
            self.jl_proj = None
        # Optional pretraining-only unsupervised PCA projection for spatial4x4_pca mode
        self.pca_mean: torch.Tensor | None = None
        self.pca_proj: torch.Tensor | None = None

    def set_spatial4x4_pca(self, mean_6144: np.ndarray, proj_6144x384: np.ndarray) -> None:
        """Install strictly pretraining-fitted unsupervised PCA basis for 4x4 spatial DINOv2 patches."""
        self.pca_mean = torch.from_numpy(mean_6144.astype(np.float32)).to(self.device_str)
        self.pca_proj = torch.from_numpy(proj_6144x384.astype(np.float32)).to(self.device_str)

    def _pool_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.feature_mode == "cls":
            return tokens[:, 0, :]
        elif self.feature_mode == "cls_patch_mean":
            return 0.5 * tokens[:, 0, :] + 0.5 * tokens[:, 1:, :].mean(dim=1)
        elif self.feature_mode == "patch_mean":
            return tokens[:, 1:, :].mean(dim=1)
        elif self.feature_mode in ("spatial4x4_jl", "spatial4x4_pca"):
            patches = tokens[:, 1:, :]  # (B, G*G, 384)
            b, n_p, c = patches.shape
            g = int(round(n_p ** 0.5))
            grid = patches.reshape(b, g, g, c).permute(0, 3, 1, 2)  # (B, 384, G, G)
            pooled = F.adaptive_avg_pool2d(grid, (4, 4)).permute(0, 2, 3, 1).reshape(b, 16 * c)
            if self.feature_mode == "spatial4x4_jl":
                assert self.jl_proj is not None
                return pooled @ self.jl_proj
            if self.pca_proj is None or self.pca_mean is None:
                return pooled  # Raw 6144-d before PCA fitting on pretraining split
            return (pooled - self.pca_mean.unsqueeze(0)) @ self.pca_proj
        else:
            raise ValueError(f"Unknown feature_mode={self.feature_mode!r}")

    @torch.no_grad()
    def encode_spatial4x4_raw(self, imgs_hwc: np.ndarray, batch_size: int = 128) -> np.ndarray:
        """Encode (N, H, W, 3) uint8 RGB into raw (N, 6144) 4x4 spatial-pooled DINOv2 patches."""
        n = imgs_hwc.shape[0]
        feats = np.empty((n, 16 * 384), dtype=np.float32)
        for i in range(0, n, batch_size):
            chunk = imgs_hwc[i : i + batch_size]
            x = torch.from_numpy(chunk).to(device=self.device_str, dtype=torch.float32)
            x = x.permute(0, 3, 1, 2) / 255.0
            if x.shape[-2] != self.img_size or x.shape[-1] != self.img_size:
                x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
            x = (x - self.img_mean) / self.img_std
            tokens = self.backbone.forward_features(x)
            patches = tokens[:, 1:, :]
            b, n_p, c = patches.shape
            g = int(round(n_p ** 0.5))
            grid = patches.reshape(b, g, g, c).permute(0, 3, 1, 2)
            pooled = F.adaptive_avg_pool2d(grid, (4, 4)).permute(0, 2, 3, 1).reshape(b, 16 * c)
            feats[i : i + batch_size] = pooled.cpu().numpy()
        return feats

    @torch.no_grad()
    def encode_uint8_batch(self, imgs_hwc: np.ndarray, batch_size: int = 128) -> np.ndarray:
        """Encode (N, H, W, 3) uint8 RGB array into (N, 384) float32 features."""
        n = imgs_hwc.shape[0]
        feats = np.empty((n, self.latent_dim), dtype=np.float32)
        for i in range(0, n, batch_size):
            chunk = imgs_hwc[i : i + batch_size]
            x = torch.from_numpy(chunk).to(device=self.device_str, dtype=torch.float32)
            x = x.permute(0, 3, 1, 2) / 255.0
            if x.shape[-2] != self.img_size or x.shape[-1] != self.img_size:
                x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
            x = (x - self.img_mean) / self.img_std
            tokens = self.backbone.forward_features(x)  # (B, 1 + P, 384)
            z = self._pool_tokens(tokens)
            feats[i : i + batch_size] = z.cpu().numpy()
        return feats

    @torch.no_grad()
    def encode_single(self, img_hwc: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(img_hwc[None, ...]).to(device=self.device_str, dtype=torch.float32)
        x = x.permute(0, 3, 1, 2) / 255.0
        if x.shape[-2] != self.img_size or x.shape[-1] != self.img_size:
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        x = (x - self.img_mean) / self.img_std
        tokens = self.backbone.forward_features(x)
        return self._pool_tokens(tokens).squeeze(0)


# ---------------------------------------------------------------------------
# Suite 1: DMControl Pixel Environment (Reacher-Hard, CartPole, Walker, Cheetah)
# ---------------------------------------------------------------------------

class DMControlPixelEnv:
    """Authentic DMControl pixel environment with deterministic state save/restore."""

    def __init__(
        self,
        domain: str = "reacher",
        task: str = "hard",
        img_size: int = 224,
        action_repeat: int = 2,
        camera_id: int = 0,
        max_steps: int = 50,
    ) -> None:
        env_label = f"dmc_{domain}_{task}"
        assert_non_navigation_env(env_label)
        from dm_control import suite

        self.domain = domain
        self.task = task
        self.env_label = env_label
        self.img_size = int(img_size)
        self.action_repeat = int(action_repeat)
        self.camera_id = int(camera_id)
        self.max_steps = int(max_steps)

        self._env = suite.load(domain_name=domain, task_name=task, task_kwargs={"random": 101})
        aspec = self._env.action_spec()
        self.action_dim = int(aspec.shape[0])
        self.action_limit = float(np.max(np.abs(aspec.maximum)))
        dt = float(self._env.physics.timestep())
        # DMControl control_timestep already includes n_sub_steps
        ctrl_dt = float(self._env.control_timestep())
        self.control_hz = round(1.0 / max(ctrl_dt * self.action_repeat, 1e-6), 2)
        self._dt = dt

    def reset(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        from dm_control import suite

        self._env = suite.load(domain_name=self.domain, task_name=self.task, task_kwargs={"random": int(seed)})
        self._env.reset()
        return self.render(), self.get_state()

    def get_state(self) -> np.ndarray:
        return self._env.physics.get_state().astype(np.float64).copy()

    def set_state(self, state: np.ndarray, target_xy: np.ndarray | None = None) -> np.ndarray:
        with self._env.physics.reset_context():
            self._env.physics.set_state(np.asarray(state, dtype=np.float64))
            if target_xy is not None and self.domain == "reacher":
                self._env.physics.named.model.geom_pos["target", "x"] = float(target_xy[0])
                self._env.physics.named.model.geom_pos["target", "y"] = float(target_xy[1])
        return self.render()

    def set_reacher_target(self, target_xy: np.ndarray) -> None:
        if self.domain == "reacher":
            self._env.physics.named.model.geom_pos["target", "x"] = float(target_xy[0])
            self._env.physics.named.model.geom_pos["target", "y"] = float(target_xy[1])
            self._env.physics.forward()

    def get_task_metric_state(self) -> np.ndarray:
        """Return physically meaningful low-dim task state for goal-distance measurement."""
        if self.domain == "reacher":
            # Fingertip (x, y) + joint angles (theta1, theta2)
            finger = np.asarray(self._env.physics.named.data.geom_xpos["finger", :2], dtype=np.float32)
            qpos = np.asarray(self._env.physics.data.qpos[:2], dtype=np.float32)
            return np.concatenate([finger, qpos], axis=0)
        elif self.domain == "cartpole":
            x = float(self._env.physics.named.data.qpos["slider"])
            theta = float(self._env.physics.named.data.qpos["hinge_1"])
            return np.array([x, np.cos(theta), np.sin(theta)], dtype=np.float32)
        else:
            qpos = np.asarray(self._env.physics.data.qpos, dtype=np.float32).copy()
            return qpos

    def get_spatial_domain_flag(self) -> int:
        """Spatial OOD domain split: 0 = calibration domain, 1 = OOD eval domain."""
        if self.domain == "reacher":
            theta1 = float(self._env.physics.data.qpos[0]) % (2.0 * np.pi)
            return 0 if theta1 < np.pi else 1
        elif self.domain == "cartpole":
            x = float(self._env.physics.named.data.qpos["slider"])
            return 0 if x < 0.0 else 1
        return 0 if float(self._env.physics.data.qpos[0]) < 0.0 else 1

    def render(self) -> np.ndarray:
        return self._env.physics.render(height=self.img_size, width=self.img_size, camera_id=self.camera_id).copy()

    def step(self, action: np.ndarray, render: bool = True) -> tuple[np.ndarray | None, float]:
        act = np.clip(np.asarray(action, dtype=np.float32), -self.action_limit, self.action_limit)
        total_r = 0.0
        for _ in range(self.action_repeat):
            ts = self._env.step(act)
            total_r += float(ts.reward or 0.0)
        img = self.render() if render else None
        return img, total_r

    def goal_distance(self, metric_state: np.ndarray, goal_metric_state: np.ndarray) -> float:
        if self.domain == "reacher":
            # Euclidean fingertip distance in meters (arm total reach = 0.22m)
            return float(np.linalg.norm(metric_state[:2] - goal_metric_state[:2]))
        elif self.domain == "cartpole":
            return float(np.linalg.norm(metric_state - goal_metric_state))
        else:
            return float(np.linalg.norm(metric_state - goal_metric_state))

    def success_threshold(self) -> float:
        if self.domain == "reacher":
            return 0.035  # 3.5 cm fingertip tolerance on 22 cm reach arm
        elif self.domain == "cartpole":
            return 0.30
        return 0.50

    def sample_action_sequence(self, length: int, rho: float, rng: np.random.RandomState) -> np.ndarray:
        """Generate either i.i.d. random (rho=0.0) or temporally smooth AR(1) (rho>0) actions in [-1, 1]^m."""
        acts = np.zeros((length, self.action_dim), dtype=np.float32)
        if rho <= 1e-6:
            # Strictly i.i.d. isotropic actions clipped to [-1, 1]
            acts = rng.uniform(-1.0, 1.0, size=(length, self.action_dim)).astype(np.float32)
        else:
            a = rng.uniform(-0.8, 0.8, size=(self.action_dim,)).astype(np.float32)
            scale = float(np.sqrt(max(1.0 - rho * rho, 1e-4)))
            for t in range(length):
                a = rho * a + scale * rng.randn(self.action_dim).astype(np.float32) * 0.75
                a = np.clip(a, -1.0, 1.0)
                acts[t] = a
        return acts * self.action_limit


# ---------------------------------------------------------------------------
# Suite 2a: OGBench Visual Manipulation (cube-single-play-v0, ZERO Navigation!)
# ---------------------------------------------------------------------------

class OGBenchCubeVisualEnv:
    """Authentic OGBench MuJoCo UR5e + cube manipulation environment (STRICTLY NO NAVIGATION)."""

    def __init__(
        self,
        env_id: str = "visual-cube-single-play-v0",
        img_size: int = 224,
        action_repeat: int = 3,
        max_steps: int = 45,
    ) -> None:
        assert_non_navigation_env(env_id)
        import mujoco
        import ogbench

        self._mujoco = mujoco
        self.env_id = env_id
        self.img_size = int(img_size)
        self.action_repeat = int(action_repeat)
        self.max_steps = int(max_steps)

        try:
            self.env = ogbench.make_env_and_datasets(env_id, env_only=True)
        except Exception:
            self.env_id = "cube-single-play-v0"
            assert_non_navigation_env(self.env_id)
            self.env = ogbench.make_env_and_datasets(self.env_id, env_only=True)

        uw = self.env.unwrapped
        self.model = getattr(uw, "_model", getattr(uw, "model"))
        self.data = getattr(uw, "_data", getattr(uw, "data"))
        self.action_dim = int(self.env.action_space.shape[0])
        self.action_limit = float(np.max(np.abs(self.env.action_space.high)))
        dt = float(self.model.opt.timestep)
        frame_skip = int(getattr(uw, "_frame_skip", getattr(uw, "frame_skip", 10)))
        self.control_hz = round(1.0 / max(dt * frame_skip * self.action_repeat, 1e-6), 2)

        self.camera_name = self._detect_camera_name()
        # Expand offscreen framebuffer dimensions ONLY (zero physics change) so MuJoCo can render native 224x224
        if int(self.model.vis.global_.offwidth) < self.img_size:
            self.model.vis.global_.offwidth = self.img_size
        if int(self.model.vis.global_.offheight) < self.img_size:
            self.model.vis.global_.offheight = self.img_size
        self.renderer = mujoco.Renderer(self.model, height=self.img_size, width=self.img_size)
        self.ee_site_id = self._find_site(("pinch", "eef", "ee", "gripper", "tcp", "hand"))
        self.cube_body_id = self._find_body(("object_0", "cube_0", "object", "cube", "block"))

    def _detect_camera_name(self) -> str | int:
        uw = self.env.unwrapped
        for attr in ("_camera_name", "camera_name", "_render_camera"):
            val = getattr(uw, attr, None)
            if val is not None:
                return val
        for i in range(self.model.ncam):
            nm = self.model.cam(i).name or ""
            if any(k in nm.lower() for k in ("front", "agent", "main", "top", "fixed")):
                return nm
        return 0 if self.model.ncam > 0 else -1

    def _find_site(self, keywords: tuple[str, ...]) -> int:
        for kw in keywords:
            for i in range(self.model.nsite):
                nm = (self.model.site(i).name or "").lower()
                if kw in nm:
                    return i
        return 0 if self.model.nsite > 0 else -1

    def _find_body(self, keywords: tuple[str, ...]) -> int:
        for kw in keywords:
            for i in range(self.model.nbody):
                nm = (self.model.body(i).name or "").lower()
                if kw in nm and "target" not in nm and "goal" not in nm:
                    return i
        raise RuntimeError("Could not locate cube body in OGBench model")

    def get_physical_state(self) -> tuple[np.ndarray, np.ndarray]:
        uw = self.env.unwrapped
        if hasattr(uw, "compute_ob_info"):
            ob_info = uw.compute_ob_info()
            ee_pos = np.asarray(ob_info["proprio/effector_pos"], dtype=np.float32).reshape(-1)
            ee_yaw = np.asarray(ob_info["proprio/effector_yaw"], dtype=np.float32).reshape(-1)
            grip = np.asarray(ob_info["proprio/gripper_opening"], dtype=np.float32).reshape(-1)
            arm_state = np.concatenate([ee_pos, ee_yaw, grip], axis=0)
            cube_pos = np.asarray(ob_info["privileged/block_0_pos"], dtype=np.float32).reshape(-1)
            return arm_state, cube_pos
        ee_pos = self.data.site_xpos[self.ee_site_id].astype(np.float32).copy()
        cube_pos = self.data.xpos[self.cube_body_id].astype(np.float32).copy()
        return ee_pos, cube_pos

    def get_task_metric_state(self) -> np.ndarray:
        arm_s, cube_s = self.get_physical_state()
        return np.concatenate([cube_s[:3], arm_s[:3]], axis=0).astype(np.float32)

    def get_spatial_domain_flag(self) -> int:
        """Spatial OOD domain split: 0 = left half-workspace (x < 0.425 or cube/ee median), 1 = right half."""
        arm_s, cube_s = self.get_physical_state()
        # OGBench cube workspace center in X is ~0.425 (or Y around 0.0); use Y < 0.0 (exact left/right split of table!)
        return 0 if float(arm_s[1]) < 0.0 else 1

    def get_state(self) -> np.ndarray:
        return np.concatenate([self.data.qpos.copy(), self.data.qvel.copy()], axis=0).astype(np.float64)

    def set_state(self, state: np.ndarray) -> np.ndarray:
        nq = self.data.qpos.shape[0]
        self.data.qpos[:] = state[:nq]
        self.data.qvel[:] = state[nq:]
        self._mujoco.mj_forward(self.model, self.data)
        return self.render()

    def render(self) -> np.ndarray:
        self.renderer.update_scene(self.data, camera=self.camera_name)
        return self.renderer.render().copy()

    def reset(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        self.env.reset(seed=int(seed))
        return self.render(), self.get_state()

    def step(self, action: np.ndarray, render: bool = True) -> tuple[np.ndarray | None, float]:
        act = np.clip(np.asarray(action, dtype=np.float32), -self.action_limit, self.action_limit)
        for _ in range(self.action_repeat):
            self.env.unwrapped.step(act)
        img = self.render() if render else None
        return img, 0.0

    def goal_distance(self, metric_state: np.ndarray, goal_metric_state: np.ndarray) -> float:
        # Cube XY distance (meters; cube width is 0.04m)
        return float(np.linalg.norm(metric_state[:2] - goal_metric_state[:2]))

    def success_threshold(self) -> float:
        return 0.045  # 4.5 cm cube placement accuracy

    def scripted_play_action(
        self,
        target_xy: np.ndarray,
        phase: int,
        rng: np.random.RandomState,
        noise_scale: float = 0.25,
    ) -> tuple[np.ndarray, int]:
        """Rich contact-rich play action mixing free-space reaching and cube pushing/sliding."""
        arm_s, cube_s = self.get_physical_state()
        ee = arm_s[:3]
        cube = cube_s[:3]
        act = np.zeros(self.action_dim, dtype=np.float32)

        push_dir = target_xy - cube[:2]
        dist_target = float(np.linalg.norm(push_dir))
        if dist_target > 1e-5:
            push_dir = push_dir / dist_target
        else:
            push_dir = np.array([1.0, 0.0], dtype=np.float32)

        if phase == 0:
            # Approach behind cube along push direction
            desired = np.array(
                [cube[0] - 0.045 * push_dir[0], cube[1] - 0.045 * push_dir[1], cube[2] + 0.03],
                dtype=np.float32,
            )
            act[:3] = np.clip((desired - ee) * 7.0, -1.0, 1.0)
            if self.action_dim >= 5:
                act[3] = float(rng.uniform(-0.4, 0.4))
                act[4] = -0.8
            if np.linalg.norm(desired - ee) < 0.035:
                phase = 1
        elif phase == 1:
            # Descend to cube height behind cube
            desired = np.array(
                [cube[0] - 0.035 * push_dir[0], cube[1] - 0.035 * push_dir[1], cube[2] + 0.005],
                dtype=np.float32,
            )
            act[:3] = np.clip((desired - ee) * 7.5, -1.0, 1.0)
            if self.action_dim >= 5:
                act[3] = float(rng.uniform(-0.4, 0.4))
                act[4] = 0.8  # close gripper for solid pushing/grasping
            if abs(ee[2] - desired[2]) < 0.025:
                phase = 2
        else:
            # Push / drag cube toward target_xy
            desired = np.array(
                [cube[0] + 0.06 * push_dir[0], cube[1] + 0.06 * push_dir[1], cube[2] + 0.005],
                dtype=np.float32,
            )
            act[:3] = np.clip((desired - ee) * 8.0, -1.0, 1.0)
            if self.action_dim >= 5:
                act[3] = float(rng.uniform(-0.5, 0.5))
                act[4] = 0.8
            if dist_target < 0.035:
                phase = 0

        if noise_scale > 0.0:
            act = act + rng.randn(self.action_dim).astype(np.float32) * noise_scale
        return np.clip(act, -1.0, 1.0) * self.action_limit, phase

    def close(self) -> None:
        self.renderer.close()
        self.env.close()


# ---------------------------------------------------------------------------
# Suite 2b: Push-T Visual Manipulation (Regime B From-Scratch Pixels, m=2)
# ---------------------------------------------------------------------------

class PushTVisualEnv:
    """Authentic Push-T contact-rich 2D visual manipulation with relative continuous control a in [-1, 1]^2."""

    def __init__(
        self,
        img_size: int = 64,
        action_repeat: int = 2,
        step_scale: float = 42.0,
        max_steps: int = 45,
    ) -> None:
        assert_non_navigation_env("pusht_manipulation")
        import cv2
        import gymnasium as gym
        import gym_pusht  # noqa: F401

        self._cv2 = cv2
        self.env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
        self.img_size = int(img_size)
        self.action_repeat = int(action_repeat)
        self.step_scale = float(step_scale)
        self.max_steps = int(max_steps)
        self.action_dim = 2
        self.action_limit = 1.0
        self.relative = True  # Hard requirement (Patch 4b): relative continuous displacement control!
        # PushT control_hz = 10 Hz / action_repeat
        self.control_hz = round(10.0 / max(self.action_repeat, 1), 2)
        self._last_info: dict[str, Any] = {}
        self._last_obs: dict[str, Any] = {}
        # Initialize PyMunk bodies (agent/block) immediately so set_state() works before an explicit reset()
        self.reset(seed=0)

    def _resize(self, img: np.ndarray) -> np.ndarray:
        if img.shape[0] == self.img_size and img.shape[1] == self.img_size:
            return img.copy()
        return self._cv2.resize(img, (self.img_size, self.img_size), interpolation=self._cv2.INTER_AREA)

    def reset(self, seed: int) -> tuple[np.ndarray, np.ndarray]:
        obs, info = self.env.reset(seed=int(seed))
        self._last_obs = obs
        self._last_info = info
        return self._resize(obs["pixels"]), self.get_state()

    def get_spatial_domain_flag(self) -> int:
        """Spatial OOD domain split: 0 = left half-workspace (x < 256), 1 = right half (x >= 256)."""
        uw = self.env.unwrapped
        return 0 if float(uw.agent.position[0]) < 256.0 else 1

    def get_state(self) -> np.ndarray:
        uw = self.env.unwrapped
        pos_a = np.asarray(uw.agent.position, dtype=np.float64)
        pos_b = np.asarray(uw.block.position, dtype=np.float64)
        ang_b = float(uw.block.angle)
        return np.array([pos_a[0], pos_a[1], pos_b[0], pos_b[1], ang_b], dtype=np.float64)

    def set_state(self, state: np.ndarray) -> np.ndarray:
        uw = self.env.unwrapped
        uw.agent.velocity = (0.0, 0.0)
        uw.block.velocity = (0.0, 0.0)
        uw.block.angular_velocity = 0.0
        if hasattr(uw, "latest_action"):
            uw.latest_action = None
        if hasattr(uw, "n_contact_points"):
            uw.n_contact_points = 0
        uw._set_state(list(map(float, state)))
        uw.agent.velocity = (0.0, 0.0)
        uw.block.velocity = (0.0, 0.0)
        uw.block.angular_velocity = 0.0
        obs = uw.get_obs()
        img = obs["pixels"]
        self._last_obs = obs
        self._last_info = {
            "pos_agent": np.array([state[0], state[1]], dtype=np.float32),
            "block_pose": np.array([state[2], state[3], state[4]], dtype=np.float32),
        }
        return self._resize(img)

    def get_task_metric_state(self) -> np.ndarray:
        s = self.get_state()
        # Block (x, y, cos(theta), sin(theta)) normalized to [0, 1] + agent (x, y)
        return np.array(
            [s[2] / 512.0, s[3] / 512.0, np.cos(s[4]), np.sin(s[4]), s[0] / 512.0, s[1] / 512.0],
            dtype=np.float32,
        )

    def render(self) -> np.ndarray:
        img = self.env.unwrapped.get_obs()["pixels"]
        return self._resize(img)

    def step(self, action: np.ndarray, render: bool = True) -> tuple[np.ndarray | None, float]:
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        total_r = 0.0
        uw = self.env.unwrapped
        for _ in range(self.action_repeat):
            cur_pos = np.asarray(uw.agent.position, dtype=np.float32)
            target_pos = np.clip(cur_pos + act * self.step_scale, 15.0, 497.0)
            obs, r, _, _, info = self.env.step(target_pos)
            self._last_obs = obs
            self._last_info = info
            total_r += float(r)
        img = self._resize(self._last_obs["pixels"]) if render else None
        return img, total_r

    def goal_distance(self, metric_state: np.ndarray, goal_metric_state: np.ndarray) -> float:
        # Block position + orientation distance (normalized; 0.08 ~ 41 px or ~20 deg)
        pos_d = float(np.linalg.norm(metric_state[:2] - goal_metric_state[:2]))
        ang_d = 0.12 * float(np.linalg.norm(metric_state[2:4] - goal_metric_state[2:4]))
        return pos_d + ang_d

    def success_threshold(self) -> float:
        return 0.11  # ~50px / ~25deg combined T-block pose tolerance

    def scripted_play_action(
        self,
        target_xy: np.ndarray,
        phase: int,
        rng: np.random.RandomState,
        noise_scale: float = 0.25,
    ) -> tuple[np.ndarray, int]:
        """Rich Push-T play action mixing free-space approach and T-block contact pushing."""
        s = self.get_state()
        agent = s[:2]
        block = s[2:4]
        push_dir = target_xy - block
        dist = float(np.linalg.norm(push_dir))
        push_dir = push_dir / (dist + 1e-5)

        if phase == 0:
            # Approach behind T-block
            desired = np.clip(block - 65.0 * push_dir, 30.0, 482.0)
            delta = (desired - agent) / 60.0
            if np.linalg.norm(desired - agent) < 35.0:
                phase = 1
        else:
            # Push through T-block toward target
            desired = np.clip(block + 55.0 * push_dir, 30.0, 482.0)
            delta = (desired - agent) / 50.0
            if dist < 35.0:
                phase = 0

        act = np.clip(delta, -1.0, 1.0).astype(np.float32)
        if noise_scale > 0.0:
            act = act + rng.randn(2).astype(np.float32) * noise_scale
        return np.clip(act, -1.0, 1.0), phase

    def close(self) -> None:
        self.env.close()
