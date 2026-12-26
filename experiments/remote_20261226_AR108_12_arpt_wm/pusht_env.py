#!/usr/bin/env python3
"""
Headless faithful Push-T rigid-body environment (Diffusion Policy / DINO-WM physics)
with matched pixel-level OOD appearance skins and exact 16x16 patch-level entity masks.

Strictly zero X11 / pygame display dependency (uses pymunk rigid-body dynamics + PIL
512x512 -> 224x224 anti-aliased rendering + shapely exact polygon IoU).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pymunk
from PIL import Image, ImageDraw
from shapely.affinity import rotate as shp_rotate
from shapely.affinity import translate as shp_translate
from shapely.geometry import Polygon


def _tee_local_polys(scale: float = 30.0) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Two convex boxes forming the standard Push-T T-block (centered at local origin)."""
    # Horizontal bar: width 4*scale=120, height scale=30; centered vertically around CoM
    # Match official PushTEnv geometry: total width 120, total height 120
    # Center of mass of uniform T (areas: 120*30=3600 at y=-45.. -15, 30*90=2700 at y=-15..75)
    # Using standard PushTEnv vertices shifted to CoM:
    length = 4.0
    v1 = [
        (-length * scale / 2.0, scale / 2.0),
        (length * scale / 2.0, scale / 2.0),
        (length * scale / 2.0, -scale / 2.0),
        (-length * scale / 2.0, -scale / 2.0),
    ]
    v2 = [
        (-scale / 2.0, scale / 2.0),
        (-scale / 2.0, length * scale),
        (scale / 2.0, length * scale),
        (scale / 2.0, scale / 2.0),
    ]
    # Shift so geometric centroid is near (0, 0)
    # Area1 = 120*30=3600, cy1 = 0; Area2 = 30*105=3150, cy2 = 67.5 => cy = 31.5
    cy = 31.5
    v1 = [(x, y - cy) for (x, y) in v1]
    v2 = [(x, y - cy) for (x, y) in v2]
    return v1, v2


def _transform_poly(verts: list[tuple[float, float]], x: float, y: float, angle: float) -> list[tuple[float, float]]:
    c, s = math.cos(angle), math.sin(angle)
    return [(x + vx * c - vy * s, y + vx * s + vy * c) for (vx, vy) in verts]


def tee_shapely_polygon(x: float, y: float, angle: float, scale: float = 30.0) -> Polygon:
    v1, v2 = _tee_local_polys(scale)
    p1 = Polygon(v1)
    p2 = Polygon(v2)
    union = p1.union(p2)
    rot = shp_rotate(union, math.degrees(angle), origin=(0.0, 0.0))
    return shp_translate(rot, xoff=x, yoff=y)


def tee_coverage_iou(state_pose: tuple[float, float, float], goal_pose: tuple[float, float, float]) -> float:
    p_cur = tee_shapely_polygon(*state_pose)
    p_goal = tee_shapely_polygon(*goal_pose)
    inter = p_cur.intersection(p_goal).area
    return float(inter / max(p_goal.area, 1e-8))


class PushTWorldEnv:
    """Standard 512x512 Push-T rigid-body simulator with DINO-WM-style visual rendering.

    Skins supported (identical physics, strictly pixel-level appearance variation):
      - "id": white table, slate-gray/blue-gray T-block, royal-blue pusher
      - "ood_color_red": identical bg/pusher, crimson-red T-block
      - "ood_color_green": identical bg/pusher, emerald-green T-block
      - "ood_color_yellow": identical bg/pusher, bright-gold T-block
      - "ood_texture_stripe": identical bg/pusher, high-contrast diagonal-striped T-block
      - "ood_texture_checker": identical bg/pusher, checkerboard-textured T-block
      - "ood_lighting_warm_dim": directional warm-tinted dim illumination gradient
      - "ood_lighting_cool_spot": cool spotlight + vignette illumination shift
      - "ood_bg_wood": wood-grain table skin, standard ID T-block
      - "ood_bg_grid": architectural blueprint grid table skin, standard ID T-block
    """

    WINDOW_SIZE = 512
    AGENT_RADIUS = 15.0
    CONTROL_HZ = 10
    SIM_HZ = 100
    ACTION_SCALE = 50.0  # per control step max displacement in pixels (512 space)

    def __init__(
        self,
        render_size: int = 224,
        frame_skip: int = 1,
        action_mode: str = "delta",
        k_p: float = 100.0,
        k_v: float = 20.0,
        block_friction_force: float = 200.0,
        block_rot_friction: float = 5000.0,
        goal_pose: tuple[float, float, float] = (256.0, 256.0, math.pi / 4.0),
    ):
        self.render_size = int(render_size)
        self.frame_skip = int(frame_skip)
        self.action_mode = action_mode
        self.k_p = float(k_p)
        self.k_v = float(k_v)
        self.block_friction_force = float(block_friction_force)
        self.block_rot_friction = float(block_rot_friction)
        self.goal_pose = tuple(float(v) for v in goal_pose)

        self.space: pymunk.Space | None = None
        self.agent: pymunk.Body | None = None
        self.block: pymunk.Body | None = None
        self._v1, self._v2 = _tee_local_polys(30.0)
        self._texture_cache: dict[str, np.ndarray] = {}
        self._build_static_textures()

    def _build_static_textures(self) -> None:
        S = self.WINDOW_SIZE
        yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)

        # Wood background (512x512x3 uint8)
        grain = 0.5 + 0.5 * np.sin(0.08 * yy + 3.0 * np.sin(0.015 * xx) + 0.4 * np.sin(0.25 * yy))
        wood = np.zeros((S, S, 3), dtype=np.float32)
        wood[..., 0] = 178.0 + 38.0 * grain
        wood[..., 1] = 132.0 + 32.0 * grain
        wood[..., 2] = 88.0 + 22.0 * grain
        self._texture_cache["bg_wood"] = np.clip(wood, 0, 255).astype(np.uint8)

        # Grid background (512x512x3 uint8)
        grid = np.full((S, S, 3), [226, 236, 246], dtype=np.uint8)
        minor = ((xx.astype(np.int32) % 32) < 2) | ((yy.astype(np.int32) % 32) < 2)
        major = ((xx.astype(np.int32) % 128) < 3) | ((yy.astype(np.int32) % 128) < 3)
        grid[minor] = [185, 206, 228]
        grid[major] = [120, 155, 195]
        self._texture_cache["bg_grid"] = grid

        # Lighting gain maps (512x512x3 float32)
        nx = xx / float(S)
        ny = yy / float(S)
        warm = np.stack(
            [
                0.55 + 0.55 * (1.0 - 0.65 * nx - 0.35 * ny),
                0.48 + 0.44 * (1.0 - 0.65 * nx - 0.35 * ny),
                0.35 + 0.32 * (1.0 - 0.65 * nx - 0.35 * ny),
            ],
            axis=-1,
        )
        self._texture_cache["light_warm_dim"] = np.clip(warm, 0.25, 1.15).astype(np.float32)

        dist2 = (nx - 0.35) ** 2 + (ny - 0.35) ** 2
        spot = np.exp(-2.8 * dist2)
        cool = np.stack(
            [
                0.38 + 0.58 * spot,
                0.48 + 0.58 * spot,
                0.62 + 0.52 * spot,
            ],
            axis=-1,
        )
        self._texture_cache["light_cool_spot"] = np.clip(cool, 0.25, 1.20).astype(np.float32)

    def _setup_space(self) -> None:
        self.space = pymunk.Space()
        self.space.gravity = (0.0, 0.0)
        self.space.damping = 0.0

        # Boundary walls (5 px margin inside 512x512)
        w = float(self.WINDOW_SIZE)
        m = 5.0
        corners = [(m, m), (w - m, m), (w - m, w - m), (m, w - m)]
        for i in range(4):
            seg = pymunk.Segment(self.space.static_body, corners[i], corners[(i + 1) % 4], 2.0)
            seg.friction = 0.5
            seg.elasticity = 0.2
            self.space.add(seg)

        # Agent body (circle pusher)
        mass_a = 1.0
        inertia_a = pymunk.moment_for_circle(mass_a, 0.0, self.AGENT_RADIUS)
        self.agent = pymunk.Body(mass_a, inertia_a)
        shape_a = pymunk.Circle(self.agent, self.AGENT_RADIUS)
        shape_a.friction = 0.5
        shape_a.elasticity = 0.0
        self.space.add(self.agent, shape_a)

        # T-block body (two convex polygons)
        mass_b = 1.0
        i1 = pymunk.moment_for_poly(mass_b * 0.53, self._v1)
        i2 = pymunk.moment_for_poly(mass_b * 0.47, self._v2)
        self.block = pymunk.Body(mass_b, i1 + i2)
        s1 = pymunk.Poly(self.block, self._v1)
        s2 = pymunk.Poly(self.block, self._v2)
        s1.friction = 0.5
        s2.friction = 0.5
        s1.elasticity = 0.0
        s2.elasticity = 0.0
        self.space.add(self.block, s1, s2)

        # Planar Coulomb dry friction via PivotJoint + GearJoint (matches official PushTEnv)
        pivot = pymunk.PivotJoint(self.space.static_body, self.block, (0, 0), (0, 0))
        pivot.max_bias = 0.0
        pivot.max_force = self.block_friction_force
        self.space.add(pivot)

        gear = pymunk.GearJoint(self.space.static_body, self.block, 0.0, 1.0)
        gear.max_bias = 0.0
        gear.max_force = self.block_rot_friction
        self.space.add(gear)

    def reset(
        self,
        seed: int | None = None,
        state: tuple[float, float, float, float, float] | None = None,
    ) -> np.ndarray:
        """Reset physics. state = (agent_x, agent_y, block_x, block_y, block_angle)."""
        self._setup_space()
        rng = np.random.default_rng(seed)
        if state is None:
            # Sample non-overlapping valid initial configuration inside [110, 400]
            bx = float(rng.uniform(140.0, 372.0))
            by = float(rng.uniform(140.0, 372.0))
            bang = float(rng.uniform(-math.pi, math.pi))
            for _ in range(50):
                ax = float(rng.uniform(70.0, 442.0))
                ay = float(rng.uniform(70.0, 442.0))
                if math.hypot(ax - bx, ay - by) > 95.0:
                    break
            state = (ax, ay, bx, by, bang)
        self.set_state(state)
        return self.get_state()

    def set_state(self, state: tuple[float, float, float, float, float]) -> None:
        assert self.agent is not None and self.block is not None
        ax, ay, bx, by, bang = [float(v) for v in state]
        self.agent.position = (ax, ay)
        self.agent.velocity = (0.0, 0.0)
        self.agent.angular_velocity = 0.0
        self.block.position = (bx, by)
        self.block.angle = bang
        self.block.velocity = (0.0, 0.0)
        self.block.angular_velocity = 0.0

    def get_state(self) -> np.ndarray:
        assert self.agent is not None and self.block is not None
        ang = ((self.block.angle + math.pi) % (2.0 * math.pi)) - math.pi
        return np.array(
            [
                float(self.agent.position.x),
                float(self.agent.position.y),
                float(self.block.position.x),
                float(self.block.position.y),
                float(ang),
            ],
            dtype=np.float32,
        )

    def get_proprio(self) -> np.ndarray:
        """Normalized agent position in [-1, 1]^2 (no privileged block pose)."""
        assert self.agent is not None
        return np.array(
            [
                (float(self.agent.position.x) - 256.0) / 256.0,
                (float(self.agent.position.y) - 256.0) / 256.0,
            ],
            dtype=np.float32,
        )

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, dict[str, Any]]:
        """Step physics by `frame_skip` control steps.

        action in [-1, 1]^2:
          - action_mode == "delta": target = clip(agent_pos + action * ACTION_SCALE, 20, 492)
          - action_mode == "abs": target = (action * 0.5 + 0.5) * 472 + 20
        """
        assert self.space is not None and self.agent is not None and self.block is not None
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        dt = 1.0 / float(self.SIM_HZ)
        substeps = self.SIM_HZ // self.CONTROL_HZ

        for _ in range(self.frame_skip):
            if self.action_mode == "delta":
                tx = float(np.clip(self.agent.position.x + act[0] * self.ACTION_SCALE, 22.0, 490.0))
                ty = float(np.clip(self.agent.position.y + act[1] * self.ACTION_SCALE, 22.0, 490.0))
            else:
                tx = float(np.clip((act[0] * 0.5 + 0.5) * 468.0 + 22.0, 22.0, 490.0))
                ty = float(np.clip((act[1] * 0.5 + 0.5) * 468.0 + 22.0, 22.0, 490.0))
            for _s in range(substeps):
                acc_x = self.k_p * (tx - self.agent.position.x) - self.k_v * self.agent.velocity.x
                acc_y = self.k_p * (ty - self.agent.position.y) - self.k_v * self.agent.velocity.y
                self.agent.velocity = (
                    self.agent.velocity.x + acc_x * dt,
                    self.agent.velocity.y + acc_y * dt,
                )
                self.space.step(dt)

        st = self.get_state()
        cov = tee_coverage_iou((st[2], st[3], st[4]), self.goal_pose)
        return st, cov, {"coverage": cov, "state": st}

    def render_rgb_and_masks(
        self,
        skin: str = "id",
        state: tuple[float, float, float, float, float] | np.ndarray | None = None,
        draw_goal: bool = False,
        return_masks: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
        """Render RGB (H, W, 3) uint8 at self.render_size and optionally exact 16x16 patch masks."""
        if state is not None:
            ax, ay, bx, by, bang = [float(v) for v in state]
        else:
            st = self.get_state()
            ax, ay, bx, by, bang = [float(v) for v in st]

        S = self.WINDOW_SIZE
        # 1. Background layer
        if skin == "ood_bg_wood":
            img = Image.fromarray(self._texture_cache["bg_wood"].copy(), mode="RGB")
        elif skin == "ood_bg_grid":
            img = Image.fromarray(self._texture_cache["bg_grid"].copy(), mode="RGB")
        else:
            img = Image.new("RGB", (S, S), (255, 255, 255))

        draw = ImageDraw.Draw(img)

        # Optional goal outline (disabled by default to match DINO-WM)
        if draw_goal:
            gv1 = _transform_poly(self._v1, *self.goal_pose)
            gv2 = _transform_poly(self._v2, *self.goal_pose)
            draw.polygon(gv1, fill=(196, 232, 196))
            draw.polygon(gv2, fill=(196, 232, 196))

        # 2. T-block polygons
        p1 = _transform_poly(self._v1, bx, by, bang)
        p2 = _transform_poly(self._v2, bx, by, bang)

        # Build exact T-block pixel mask (needed both for textures and for exact patch masks)
        mask_block_img = Image.new("L", (S, S), 0)
        md_b = ImageDraw.Draw(mask_block_img)
        md_b.polygon(p1, fill=255)
        md_b.polygon(p2, fill=255)

        if skin in ("ood_texture_stripe", "ood_texture_checker"):
            arr = np.asarray(img, dtype=np.uint8).copy()
            bmask = np.asarray(mask_block_img, dtype=np.uint8) > 127
            ys, xs = np.nonzero(bmask)
            if ys.size > 0:
                # Object-local coordinates so texture moves rigidly with the T-block!
                c, s = math.cos(-bang), math.sin(-bang)
                dx = xs.astype(np.float32) - bx
                dy = ys.astype(np.float32) - by
                lx = dx * c - dy * s
                ly = dx * s + dy * c
                if skin == "ood_texture_stripe":
                    pat = ((np.floor((lx + ly) / 14.0).astype(np.int32)) & 1) == 0
                    col_a = np.array([210, 65, 45], dtype=np.uint8)
                    col_b = np.array([245, 215, 70], dtype=np.uint8)
                else:
                    pat = (((np.floor(lx / 16.0).astype(np.int32)) + (np.floor(ly / 16.0).astype(np.int32))) & 1) == 0
                    col_a = np.array([35, 145, 130], dtype=np.uint8)
                    col_b = np.array([235, 240, 225], dtype=np.uint8)
                cols = np.where(pat[:, None], col_a[None, :], col_b[None, :])
                arr[ys, xs] = cols
            img = Image.fromarray(arr, mode="RGB")
            draw = ImageDraw.Draw(img)
        else:
            if skin == "ood_color_red":
                bcol = (210, 48, 48)
            elif skin == "ood_color_green":
                bcol = (42, 168, 78)
            elif skin == "ood_color_yellow":
                bcol = (224, 178, 28)
            else:
                # Standard Push-T ID gray-slate T-block
                bcol = (128, 138, 152)
            draw.polygon(p1, fill=bcol)
            draw.polygon(p2, fill=bcol)

        # 3. Agent circle pusher (Royal blue)
        r = self.AGENT_RADIUS
        draw.ellipse((ax - r, ay - r, ax + r, ay + r), fill=(48, 118, 228), outline=(25, 65, 145), width=2)

        # 4. Lighting shifts (applied to full RGB image)
        arr = np.asarray(img, dtype=np.uint8)
        if skin == "ood_lighting_warm_dim":
            arr = np.clip(arr.astype(np.float32) * self._texture_cache["light_warm_dim"], 0, 255).astype(np.uint8)
        elif skin == "ood_lighting_cool_spot":
            arr = np.clip(arr.astype(np.float32) * self._texture_cache["light_cool_spot"], 0, 255).astype(np.uint8)

        # Resize to render_size (224x224)
        out_img = Image.fromarray(arr, mode="RGB").resize(
            (self.render_size, self.render_size), resample=Image.Resampling.BILINEAR
        )
        rgb = np.asarray(out_img, dtype=np.uint8)
        if not return_masks:
            return rgb

        # Exact 16x16 patch-level masks (patch_size = render_size // 16 = 14)
        mask_agent_img = Image.new("L", (S, S), 0)
        md_a = ImageDraw.Draw(mask_agent_img)
        md_a.ellipse((ax - r - 2, ay - r - 2, ax + r + 2, ay + r + 2), fill=255)

        bm_224 = np.asarray(
            mask_block_img.resize((self.render_size, self.render_size), resample=Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        am_224 = np.asarray(
            mask_agent_img.resize((self.render_size, self.render_size), resample=Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0

        grid = 16
        ps = self.render_size // grid
        b_patch = bm_224.reshape(grid, ps, grid, ps).mean(axis=(1, 3)).reshape(grid * grid)
        a_patch = am_224.reshape(grid, ps, grid, ps).mean(axis=(1, 3)).reshape(grid * grid)
        # Strict pure-background patches have zero block and zero agent overlap
        bg_pure = (b_patch < 1e-4) & (a_patch < 1e-4)
        obj_mask = b_patch > 0.05
        agent_mask = a_patch > 0.05
        return rgb, {
            "block_frac": b_patch.astype(np.float32),
            "agent_frac": a_patch.astype(np.float32),
            "bg_pure": bg_pure,
            "obj_mask": obj_mask,
            "agent_mask": agent_mask,
        }


def collect_pusht_trajectories(
    n_episodes: int,
    episode_len: int,
    seed: int,
    frame_skip: int = 2,
    large_rot_ratio: float = 0.4,
) -> list[dict[str, Any]]:
    """Collect diverse physical Push-T trajectories (mix of purposeful block-pushing/rotating
    and exploratory contacts) so both small-rotation (<15 deg) and large-rotation (>45 deg)
    physical transitions are abundantly represented.
    """
    rng = np.random.default_rng(seed)
    env = PushTWorldEnv(render_size=224, frame_skip=frame_skip)
    trajs: list[dict[str, Any]] = []

    for ep in range(n_episodes):
        st0 = env.reset(seed=seed * 10000 + ep)
        states = [st0.copy()]
        proprios = [env.get_proprio().copy()]
        actions = []

        # Choose a purposeful contact strategy per episode to induce genuine sliding + rotation
        mode = "rotate_push" if (ep % 10) < int(round(large_rot_ratio * 10)) else "translate_push"
        spin_dir = 1.0 if (ep % 2 == 0) else -1.0
        target_offset_angle = float(rng.uniform(-math.pi, math.pi))
        waypoint_timer = 0
        aim_side = float(rng.choice([-1.0, 1.0]))

        for t in range(episode_len):
            st = states[-1]
            ax, ay, bx, by, bang = st
            if mode == "rotate_push":
                # Push the outer arm of the T-block tangentially to induce strong real rotation (>45 deg)
                arm_angle = bang + (0.0 if aim_side > 0 else math.pi)
                arm_tip_x = bx + 55.0 * math.cos(arm_angle)
                arm_tip_y = by + 55.0 * math.sin(arm_angle)
                # Approach from behind the arm tip, then sweep tangentially
                tang_x = -spin_dir * math.sin(arm_angle)
                tang_y = spin_dir * math.cos(arm_angle)
                dist_tip = math.hypot(ax - arm_tip_x, ay - arm_tip_y)
                if dist_tip > 45.0:
                    gx = arm_tip_x - 32.0 * tang_x
                    gy = arm_tip_y - 32.0 * tang_y
                else:
                    gx = arm_tip_x + 70.0 * tang_x
                    gy = arm_tip_y + 70.0 * tang_y
            else:
                # Approach a point behind block relative to target_offset_angle and push through
                if waypoint_timer <= 0:
                    target_offset_angle = float(rng.uniform(-math.pi, math.pi))
                    waypoint_timer = int(rng.integers(10, 22))
                waypoint_timer -= 1
                dx_dir = math.cos(target_offset_angle)
                dy_dir = math.sin(target_offset_angle)
                behind_x = bx - 55.0 * dx_dir
                behind_y = by - 55.0 * dy_dir
                if math.hypot(ax - behind_x, ay - behind_y) > 45.0:
                    gx, gy = behind_x, behind_y
                else:
                    gx = bx + 65.0 * dx_dir
                    gy = by + 65.0 * dy_dir

            # Convert desired direction into normalized action + mild exploration noise
            vx = (gx - ax) / env.ACTION_SCALE
            vy = (gy - ay) / env.ACTION_SCALE
            norm = max(1.0, math.hypot(vx, vy))
            act = np.array([vx / norm, vy / norm], dtype=np.float32)
            act = np.clip(act + rng.normal(0.0, 0.18, size=2).astype(np.float32), -1.0, 1.0)

            st_next, _, _ = env.step(act)
            actions.append(act)
            states.append(st_next.copy())
            proprios.append(env.get_proprio().copy())

        trajs.append(
            {
                "episode_id": ep,
                "states": np.stack(states, axis=0),      # (T+1, 5)
                "proprios": np.stack(proprios, axis=0),  # (T+1, 2)
                "actions": np.stack(actions, axis=0),    # (T, 2)
            }
        )
    return trajs
