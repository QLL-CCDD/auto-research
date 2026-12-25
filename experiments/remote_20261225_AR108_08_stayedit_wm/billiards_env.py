"""Stochastic-Fork Multi-Ball Billiards (64x64 RGB) for AR108-08 StayEdit-WM.

Strictly non-navigation 2D physics environment with:
  - Controlled dynamic sparsity rho in [0.05, 0.25] (static dark arena + walls + moving colored balls)
  - Stochastic contact-fork bifurcation: when Ball 0 enters the central splitter bumper,
    it stochastically deflects UP (hitting Target A) or DOWN (hitting Target B) with p=0.5,
    testing contingent dynamic-support activation (fatal to TwoStage CopyMask MDM)
  - Exact analytical ball detector (mass conservation: double-ball / vanished-ball / centroid error)
  - Strict assert_zero_t0_leakage support (t=0 observation identical across latent fork outcomes).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class BilliardsConfig:
    img_size: int = 64
    ball_radius: float = 3.0
    n_balls: int = 2
    speed: float = 2.2
    antialiased: bool = False
    fork_prob_up: float = 0.5
    max_steps: int = 40
    n_actions: int = 5  # 0: noop, 1: up, 2: down, 3: left, 4: right


class StochasticForkBilliards:
    """2D Multi-Ball Billiards with stochastic contact fork and exact object detection."""

    # Distinct high-contrast RGB colors in [0, 1]
    BG_COLOR = np.array([0.08, 0.10, 0.14], dtype=np.float32)
    WALL_COLOR = np.array([0.35, 0.38, 0.44], dtype=np.float32)
    SPLITTER_COLOR = np.array([0.85, 0.78, 0.20], dtype=np.float32)  # yellow central diamond
    BALL_COLORS = [
        np.array([0.95, 0.22, 0.22], dtype=np.float32),  # Ball 0: red
        np.array([0.18, 0.85, 0.95], dtype=np.float32),  # Ball 1: cyan
        np.array([0.28, 0.92, 0.35], dtype=np.float32),  # Ball 2 (optional): green
    ]
    TARGET_OFF_COLOR = np.array([0.30, 0.22, 0.38], dtype=np.float32)
    TARGET_ON_COLOR = np.array([0.95, 0.35, 0.90], dtype=np.float32)  # magenta lit target

    def __init__(self, cfg: BilliardsConfig | None = None, seed: int = 101) -> None:
        self.cfg = cfg or BilliardsConfig()
        self.rng = np.random.default_rng(seed)
        self.wall = 4
        # Precompute static arena canvas
        S = self.cfg.img_size
        self._yy, self._xx = np.mgrid[0:S, 0:S].astype(np.float32)
        self._static_bg = np.zeros((S, S, 3), dtype=np.float32)
        self._static_bg[:, :] = self.BG_COLOR
        w = self.wall
        self._static_bg[:w, :] = self.WALL_COLOR
        self._static_bg[-w:, :] = self.WALL_COLOR
        self._static_bg[:, :w] = self.WALL_COLOR
        self._static_bg[:, -w:] = self.WALL_COLOR
        # Central splitter bumper at (x=32, y=32), diamond radius 3.5
        self.splitter_pos = np.array([32.0, 32.0], dtype=np.float32)
        self.splitter_r = 3.2
        split_mask = (
            np.abs(self._xx - self.splitter_pos[0]) + np.abs(self._yy - self.splitter_pos[1])
            <= self.splitter_r
        )
        self._static_bg[split_mask] = self.SPLITTER_COLOR

        # Two contingent target pads (lit when a ball enters proximity)
        self.target_centers = [
            np.array([48.0, 16.0], dtype=np.float32),  # Target A (upper-right)
            np.array([48.0, 48.0], dtype=np.float32),  # Target B (lower-right)
        ]
        self.target_half = 3.0

        self.pos = np.zeros((self.cfg.n_balls, 2), dtype=np.float32)
        self.vel = np.zeros((self.cfg.n_balls, 2), dtype=np.float32)
        self.target_lit = [False, False]
        self.step_count = 0
        self.fork_triggered = 0  # 0: none, +1: up, -1: down
        self.forced_fork_dir: int | None = None

    def reset(self, seed: int | None = None, forced_fork_dir: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.forced_fork_dir = forced_fork_dir
        self.step_count = 0
        self.fork_triggered = 0
        self.target_lit = [False, False]

        # Ball 0 starts left of splitter heading right with slight random offset
        self.pos[0] = np.array(
            [self.rng.uniform(12.0, 22.0), self.rng.uniform(25.0, 39.0)],
            dtype=np.float32,
        )
        ang0 = self.rng.uniform(-0.35, 0.35)
        self.vel[0] = np.array(
            [self.cfg.speed * np.cos(ang0), self.cfg.speed * np.sin(ang0)],
            dtype=np.float32,
        )

        # Remaining balls start in non-overlapping regions
        for b in range(1, self.cfg.n_balls):
            for _ in range(50):
                px = self.rng.uniform(10.0, 54.0)
                py = self.rng.uniform(10.0, 54.0)
                cand = np.array([px, py], dtype=np.float32)
                if np.linalg.norm(cand - self.splitter_pos) < self.splitter_r + self.cfg.ball_radius + 4.0:
                    continue
                if all(np.linalg.norm(cand - self.pos[j]) > 2.5 * self.cfg.ball_radius + 2.0 for j in range(b)):
                    self.pos[b] = cand
                    break
            ang = self.rng.uniform(0.0, 2.0 * np.pi)
            spd = self.cfg.speed * self.rng.uniform(0.75, 1.15)
            self.vel[b] = np.array([spd * np.cos(ang), spd * np.sin(ang)], dtype=np.float32)

        return self.render()

    def step(self, action: int) -> tuple[np.ndarray, dict[str, Any]]:
        self.step_count += 1
        # Action applies small velocity nudge to Ball 0
        dv = 0.55
        if action == 1:
            self.vel[0, 1] -= dv
        elif action == 2:
            self.vel[0, 1] += dv
        elif action == 3:
            self.vel[0, 0] -= dv
        elif action == 4:
            self.vel[0, 0] += dv

        # Keep speed bounded
        for b in range(self.cfg.n_balls):
            spd = float(np.linalg.norm(self.vel[b]))
            if spd > 3.2:
                self.vel[b] *= 3.2 / spd
            elif spd < 1.2:
                self.vel[b] *= 1.2 / max(spd, 1e-5)

        self.pos += self.vel

        # Wall reflections
        lo = self.wall + self.cfg.ball_radius
        hi = self.cfg.img_size - self.wall - self.cfg.ball_radius
        for b in range(self.cfg.n_balls):
            for axis in (0, 1):
                if self.pos[b, axis] < lo:
                    self.pos[b, axis] = 2.0 * lo - self.pos[b, axis]
                    self.vel[b, axis] = abs(self.vel[b, axis])
                elif self.pos[b, axis] > hi:
                    self.pos[b, axis] = 2.0 * hi - self.pos[b, axis]
                    self.vel[b, axis] = -abs(self.vel[b, axis])

        # Central splitter stochastic fork collision
        for b in range(self.cfg.n_balls):
            dvec = self.pos[b] - self.splitter_pos
            dist = float(np.linalg.norm(dvec))
            min_d = self.splitter_r + self.cfg.ball_radius
            if dist < min_d:
                if self.forced_fork_dir is not None:
                    fork_sign = int(self.forced_fork_dir)
                else:
                    fork_sign = 1 if self.rng.random() < self.cfg.fork_prob_up else -1
                if b == 0:
                    self.fork_triggered = fork_sign
                spd = max(float(np.linalg.norm(self.vel[b])), self.cfg.speed)
                # Deflect diagonally toward Target A (y-) or Target B (y+)
                vx = abs(spd * 0.72)
                vy = -fork_sign * abs(spd * 0.72)
                self.vel[b] = np.array([vx, vy], dtype=np.float32)
                # Push outside splitter along deflected direction
                nrm = np.linalg.norm(self.vel[b])
                self.pos[b] = self.splitter_pos + (min_d + 0.5) * (self.vel[b] / max(nrm, 1e-5))

        # Elastic ball-ball collisions
        min_bb = 2.0 * self.cfg.ball_radius
        for i in range(self.cfg.n_balls):
            for j in range(i + 1, self.cfg.n_balls):
                diff = self.pos[i] - self.pos[j]
                dist = float(np.linalg.norm(diff))
                if 1e-5 < dist < min_bb:
                    normal = diff / dist
                    rel_v = self.vel[i] - self.vel[j]
                    vn = float(np.dot(rel_v, normal))
                    if vn < 0.0:
                        self.vel[i] -= vn * normal
                        self.vel[j] += vn * normal
                    overlap = 0.5 * (min_bb - dist + 0.1)
                    self.pos[i] += overlap * normal
                    self.pos[j] -= overlap * normal

        # Contingent targets light up when any ball passes within 8 px
        for tidx, tc in enumerate(self.target_centers):
            hit = any(float(np.linalg.norm(self.pos[b] - tc)) < 8.5 for b in range(self.cfg.n_balls))
            self.target_lit[tidx] = hit

        frame = self.render()
        info = {
            "positions": self.pos.copy(),
            "velocities": self.vel.copy(),
            "fork_triggered": self.fork_triggered,
            "target_lit": list(self.target_lit),
        }
        return frame, info

    def render(self) -> np.ndarray:
        img = self._static_bg.copy()
        # Draw target pads
        for tidx, tc in enumerate(self.target_centers):
            m = (np.abs(self._xx - tc[0]) <= self.target_half) & (np.abs(self._yy - tc[1]) <= self.target_half)
            img[m] = self.TARGET_ON_COLOR if self.target_lit[tidx] else self.TARGET_OFF_COLOR

        # Draw balls
        r = self.cfg.ball_radius
        for b in range(self.cfg.n_balls):
            dist = np.sqrt((self._xx - self.pos[b, 0]) ** 2 + (self._yy - self.pos[b, 1]) ** 2)
            col = self.BALL_COLORS[b % len(self.BALL_COLORS)]
            if self.cfg.antialiased:
                alpha = np.clip(r + 0.5 - dist, 0.0, 1.0)[..., None]
                img = img * (1.0 - alpha) + col[None, None, :] * alpha
            else:
                img[dist <= r] = col

        return np.clip(img, 0.0, 1.0).astype(np.float32)


def detect_billiards_balls(
    img: np.ndarray,
    n_balls: int = 2,
    min_pixels: int = 4,
) -> dict[str, Any]:
    """Exact connected-component detector for colored balls in 64x64 RGB Billiards frame.

    Returns per-ball component count (0 = vanished, 1 = valid, >=2 = double/ghost-cloned)
    and primary centroid coordinates.
    """
    from scipy import ndimage

    # Color channel masks:
    # Ball 0 (red): R > 0.65, G < 0.45, B < 0.45
    # Ball 1 (cyan): B > 0.65, G > 0.55, R < 0.45
    # Ball 2 (green): G > 0.65, R < 0.50, B < 0.55
    masks = [
        (img[:, :, 0] > 0.60) & (img[:, :, 1] < 0.45) & (img[:, :, 2] < 0.45),
        (img[:, :, 2] > 0.60) & (img[:, :, 1] > 0.50) & (img[:, :, 0] < 0.45),
        (img[:, :, 1] > 0.60) & (img[:, :, 0] < 0.50) & (img[:, :, 2] < 0.55),
    ]

    counts: list[int] = []
    centroids: list[tuple[float, float] | None] = []
    areas: list[int] = []

    for b in range(n_balls):
        m = masks[b]
        labeled, n_comp = ndimage.label(m)
        valid_comps: list[tuple[int, float, float]] = []
        for cid in range(1, n_comp + 1):
            ys, xs = np.where(labeled == cid)
            if len(ys) >= min_pixels:
                valid_comps.append((len(ys), float(xs.mean()), float(ys.mean())))
        counts.append(len(valid_comps))
        areas.append(sum(c[0] for c in valid_comps))
        if valid_comps:
            # Largest component centroid (no outcome key)
            best = max(valid_comps, key=lambda t: t[0])
            centroids.append((best[1], best[2]))
        else:
            centroids.append(None)

    vanished = any(c == 0 for c in counts)
    doubled = any(c >= 2 for c in counts)
    mass_violation = vanished or doubled
    return {
        "counts": counts,
        "centroids": centroids,
        "areas": areas,
        "vanished": vanished,
        "doubled": doubled,
        "mass_violation": mass_violation,
    }


def collect_billiards_dataset(
    n_episodes: int,
    steps_per_ep: int,
    seed: int,
    cfg: BilliardsConfig | None = None,
) -> dict[str, np.ndarray]:
    """Collect disjoint episodes of (frames [E, T+1, 64, 64, 3], actions [E, T], positions [E, T+1, B, 2])."""
    cfg = cfg or BilliardsConfig()
    rng = np.random.default_rng(seed)
    frames = np.zeros((n_episodes, steps_per_ep + 1, cfg.img_size, cfg.img_size, 3), dtype=np.float32)
    actions = np.zeros((n_episodes, steps_per_ep), dtype=np.int64)
    positions = np.zeros((n_episodes, steps_per_ep + 1, cfg.n_balls, 2), dtype=np.float32)

    for ep in range(n_episodes):
        ep_seed = int(rng.integers(0, 2**31 - 1))
        env = StochasticForkBilliards(cfg=cfg, seed=ep_seed)
        frames[ep, 0] = env.reset(seed=ep_seed)
        positions[ep, 0] = env.pos.copy()
        for t in range(steps_per_ep):
            act = int(rng.integers(0, cfg.n_actions))
            actions[ep, t] = act
            fr, info = env.step(act)
            frames[ep, t + 1] = fr
            positions[ep, t + 1] = info["positions"]

    return {"frames": frames, "actions": actions, "positions": positions}
