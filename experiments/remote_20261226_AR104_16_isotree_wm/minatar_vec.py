#!/usr/bin/env python3
"""
Exact bit-for-bit GPU/CPU vectorized MinAtar simulator (Breakout & SpaceInvaders)
for AR104-16 IsoTree-WM (strict FP32 / int32, verified 0-mismatch against official `minatar.Environment`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


BREAKOUT_MINIMAL_ACTIONS = (0, 1, 3)  # n, l, r
SPACE_INVADERS_MINIMAL_ACTIONS = (0, 1, 3, 5)  # n, l, r, f


def get_minimal_actions(game: str) -> tuple[int, ...]:
    if game == "breakout":
        return BREAKOUT_MINIMAL_ACTIONS
    if game == "space_invaders":
        return SPACE_INVADERS_MINIMAL_ACTIONS
    raise ValueError(f"Unsupported game: {game}")


def get_obs_channels(game: str) -> int:
    if game == "breakout":
        return 4
    if game == "space_invaders":
        return 6
    raise ValueError(f"Unsupported game: {game}")


@dataclass
class BreakoutState:
    pos: torch.Tensor        # (B,) int32
    ball_x: torch.Tensor     # (B,) int32
    ball_y: torch.Tensor     # (B,) int32
    ball_dir: torch.Tensor   # (B,) int32
    last_x: torch.Tensor     # (B,) int32
    last_y: torch.Tensor     # (B,) int32
    strike: torch.Tensor     # (B,) bool
    brick_map: torch.Tensor  # (B, 10, 10) uint8
    terminal: torch.Tensor   # (B,) bool
    last_action: torch.Tensor  # (B,) int32 (raw MinAtar action id in 0..5)

    def clone(self) -> "BreakoutState":
        return BreakoutState(
            pos=self.pos.clone(),
            ball_x=self.ball_x.clone(),
            ball_y=self.ball_y.clone(),
            ball_dir=self.ball_dir.clone(),
            last_x=self.last_x.clone(),
            last_y=self.last_y.clone(),
            strike=self.strike.clone(),
            brick_map=self.brick_map.clone(),
            terminal=self.terminal.clone(),
            last_action=self.last_action.clone(),
        )

    def index_select(self, idx: torch.Tensor) -> "BreakoutState":
        return BreakoutState(
            pos=self.pos[idx].clone(),
            ball_x=self.ball_x[idx].clone(),
            ball_y=self.ball_y[idx].clone(),
            ball_dir=self.ball_dir[idx].clone(),
            last_x=self.last_x[idx].clone(),
            last_y=self.last_y[idx].clone(),
            strike=self.strike[idx].clone(),
            brick_map=self.brick_map[idx].clone(),
            terminal=self.terminal[idx].clone(),
            last_action=self.last_action[idx].clone(),
        )


@dataclass
class SpaceInvadersState:
    pos: torch.Tensor                  # (B,) int32
    f_bullet_map: torch.Tensor         # (B, 10, 10) uint8
    e_bullet_map: torch.Tensor         # (B, 10, 10) uint8
    alien_map: torch.Tensor            # (B, 10, 10) uint8
    alien_dir: torch.Tensor            # (B,) int32 (-1 or +1)
    enemy_move_interval: torch.Tensor  # (B,) int32
    alien_move_timer: torch.Tensor     # (B,) int32
    alien_shot_timer: torch.Tensor     # (B,) int32
    ramp_index: torch.Tensor           # (B,) int32
    shot_timer: torch.Tensor           # (B,) int32
    terminal: torch.Tensor             # (B,) bool
    last_action: torch.Tensor          # (B,) int32
    ramping: bool = True

    def clone(self) -> "SpaceInvadersState":
        return SpaceInvadersState(
            pos=self.pos.clone(),
            f_bullet_map=self.f_bullet_map.clone(),
            e_bullet_map=self.e_bullet_map.clone(),
            alien_map=self.alien_map.clone(),
            alien_dir=self.alien_dir.clone(),
            enemy_move_interval=self.enemy_move_interval.clone(),
            alien_move_timer=self.alien_move_timer.clone(),
            alien_shot_timer=self.alien_shot_timer.clone(),
            ramp_index=self.ramp_index.clone(),
            shot_timer=self.shot_timer.clone(),
            terminal=self.terminal.clone(),
            last_action=self.last_action.clone(),
            ramping=self.ramping,
        )

    def index_select(self, idx: torch.Tensor) -> "SpaceInvadersState":
        return SpaceInvadersState(
            pos=self.pos[idx].clone(),
            f_bullet_map=self.f_bullet_map[idx].clone(),
            e_bullet_map=self.e_bullet_map[idx].clone(),
            alien_map=self.alien_map[idx].clone(),
            alien_dir=self.alien_dir[idx].clone(),
            enemy_move_interval=self.enemy_move_interval[idx].clone(),
            alien_move_timer=self.alien_move_timer[idx].clone(),
            alien_shot_timer=self.alien_shot_timer[idx].clone(),
            ramp_index=self.ramp_index[idx].clone(),
            shot_timer=self.shot_timer[idx].clone(),
            terminal=self.terminal[idx].clone(),
            last_action=self.last_action[idx].clone(),
            ramping=self.ramping,
        )


class VecMinAtar:
    """Bit-for-bit exact vectorized MinAtar simulator on CPU or CUDA."""

    def __init__(self, game: str, device: torch.device, sticky_action_prob: float = 0.1, ramping: bool = True):
        if game not in ("breakout", "space_invaders"):
            raise ValueError(f"Unsupported game: {game}")
        self.game = game
        self.device = device
        self.sticky_action_prob = float(sticky_action_prob)
        self.ramping = bool(ramping)
        self.minimal_actions = get_minimal_actions(game)
        self.action_dim = len(self.minimal_actions)
        self.min_to_raw = torch.tensor(self.minimal_actions, dtype=torch.int32, device=device)

        # Precomputed reflection tables for Breakout
        self._flip_x = torch.tensor([1, 0, 3, 2], dtype=torch.int32, device=device)
        self._flip_y = torch.tensor([3, 2, 1, 0], dtype=torch.int32, device=device)
        self._flip_xy = torch.tensor([2, 3, 0, 1], dtype=torch.int32, device=device)
        self._dx = torch.tensor([-1, 1, 1, -1], dtype=torch.int32, device=device)
        self._dy = torch.tensor([-1, -1, 1, 1], dtype=torch.int32, device=device)

        # Precomputed column search order for SpaceInvaders _nearest_alien(pos): (10, 10)
        # Python's list.sort(key=lambda x: abs(x - pos)) is stable (Timsort), breaking ties by smaller column index.
        orders = []
        for p in range(10):
            ord_p = sorted(range(10), key=lambda x: abs(x - p))
            orders.append(ord_p)
        self._si_col_order = torch.tensor(orders, dtype=torch.long, device=device)
        self._rows_0_9 = torch.arange(10, dtype=torch.int32, device=device)

    def reset_batch(self, batch_size: int, generator: torch.Generator | None = None) -> BreakoutState | SpaceInvadersState:
        dev = self.device
        if self.game == "breakout":
            ball_start = torch.randint(0, 2, (batch_size,), generator=generator, device=dev, dtype=torch.int32)
            ball_x = torch.where(ball_start == 0, torch.zeros_like(ball_start), torch.full_like(ball_start, 9))
            ball_dir = torch.where(ball_start == 0, torch.full_like(ball_start, 2), torch.full_like(ball_start, 3))
            ball_y = torch.full((batch_size,), 3, dtype=torch.int32, device=dev)
            pos = torch.full((batch_size,), 4, dtype=torch.int32, device=dev)
            brick_map = torch.zeros((batch_size, 10, 10), dtype=torch.uint8, device=dev)
            brick_map[:, 1:4, :] = 1
            return BreakoutState(
                pos=pos,
                ball_x=ball_x,
                ball_y=ball_y,
                ball_dir=ball_dir,
                last_x=ball_x.clone(),
                last_y=ball_y.clone(),
                strike=torch.zeros((batch_size,), dtype=torch.bool, device=dev),
                brick_map=brick_map,
                terminal=torch.zeros((batch_size,), dtype=torch.bool, device=dev),
                last_action=torch.zeros((batch_size,), dtype=torch.int32, device=dev),
            )
        else:
            alien_map = torch.zeros((batch_size, 10, 10), dtype=torch.uint8, device=dev)
            alien_map[:, 0:4, 2:8] = 1
            return SpaceInvadersState(
                pos=torch.full((batch_size,), 5, dtype=torch.int32, device=dev),
                f_bullet_map=torch.zeros((batch_size, 10, 10), dtype=torch.uint8, device=dev),
                e_bullet_map=torch.zeros((batch_size, 10, 10), dtype=torch.uint8, device=dev),
                alien_map=alien_map,
                alien_dir=torch.full((batch_size,), -1, dtype=torch.int32, device=dev),
                enemy_move_interval=torch.full((batch_size,), 12, dtype=torch.int32, device=dev),
                alien_move_timer=torch.full((batch_size,), 12, dtype=torch.int32, device=dev),
                alien_shot_timer=torch.full((batch_size,), 10, dtype=torch.int32, device=dev),
                ramp_index=torch.zeros((batch_size,), dtype=torch.int32, device=dev),
                shot_timer=torch.zeros((batch_size,), dtype=torch.int32, device=dev),
                terminal=torch.zeros((batch_size,), dtype=torch.bool, device=dev),
                last_action=torch.zeros((batch_size,), dtype=torch.int32, device=dev),
                ramping=self.ramping,
            )

    def from_official_envs(self, envs: list[Any]) -> BreakoutState | SpaceInvadersState:
        """Pack a list of official `minatar.Environment` instances into a batched tensor state."""
        dev = self.device
        if self.game == "breakout":
            return BreakoutState(
                pos=torch.tensor([int(e.env.pos) for e in envs], dtype=torch.int32, device=dev),
                ball_x=torch.tensor([int(e.env.ball_x) for e in envs], dtype=torch.int32, device=dev),
                ball_y=torch.tensor([int(e.env.ball_y) for e in envs], dtype=torch.int32, device=dev),
                ball_dir=torch.tensor([int(e.env.ball_dir) for e in envs], dtype=torch.int32, device=dev),
                last_x=torch.tensor([int(e.env.last_x) for e in envs], dtype=torch.int32, device=dev),
                last_y=torch.tensor([int(e.env.last_y) for e in envs], dtype=torch.int32, device=dev),
                strike=torch.tensor([bool(e.env.strike) for e in envs], dtype=torch.bool, device=dev),
                brick_map=torch.tensor(np.stack([e.env.brick_map.astype(np.uint8) for e in envs], axis=0), dtype=torch.uint8, device=dev),
                terminal=torch.tensor([bool(e.env.terminal) for e in envs], dtype=torch.bool, device=dev),
                last_action=torch.tensor([int(e.last_action) for e in envs], dtype=torch.int32, device=dev),
            )
        else:
            return SpaceInvadersState(
                pos=torch.tensor([int(e.env.pos) for e in envs], dtype=torch.int32, device=dev),
                f_bullet_map=torch.tensor(np.stack([e.env.f_bullet_map.astype(np.uint8) for e in envs], axis=0), dtype=torch.uint8, device=dev),
                e_bullet_map=torch.tensor(np.stack([e.env.e_bullet_map.astype(np.uint8) for e in envs], axis=0), dtype=torch.uint8, device=dev),
                alien_map=torch.tensor(np.stack([e.env.alien_map.astype(np.uint8) for e in envs], axis=0), dtype=torch.uint8, device=dev),
                alien_dir=torch.tensor([int(e.env.alien_dir) for e in envs], dtype=torch.int32, device=dev),
                enemy_move_interval=torch.tensor([int(e.env.enemy_move_interval) for e in envs], dtype=torch.int32, device=dev),
                alien_move_timer=torch.tensor([int(e.env.alien_move_timer) for e in envs], dtype=torch.int32, device=dev),
                alien_shot_timer=torch.tensor([int(e.env.alien_shot_timer) for e in envs], dtype=torch.int32, device=dev),
                ramp_index=torch.tensor([int(e.env.ramp_index) for e in envs], dtype=torch.int32, device=dev),
                shot_timer=torch.tensor([int(e.env.shot_timer) for e in envs], dtype=torch.int32, device=dev),
                terminal=torch.tensor([bool(e.env.terminal) for e in envs], dtype=torch.bool, device=dev),
                last_action=torch.tensor([int(e.last_action) for e in envs], dtype=torch.int32, device=dev),
                ramping=self.ramping,
            )

    def state_obs(self, st: BreakoutState | SpaceInvadersState) -> torch.Tensor:
        """Return (B, C, 10, 10) float32 tensor matching official MinAtar channel order."""
        dev = self.device
        B = st.pos.shape[0]
        b_idx = torch.arange(B, dtype=torch.long, device=dev)
        if self.game == "breakout":
            assert isinstance(st, BreakoutState)
            obs = torch.zeros((B, 4, 10, 10), dtype=torch.float32, device=dev)
            obs[b_idx, 0, 9, st.pos.long()] = 1.0
            obs[b_idx, 1, st.ball_y.long(), st.ball_x.long()] = 1.0
            obs[b_idx, 2, st.last_y.long(), st.last_x.long()] = 1.0
            obs[:, 3, :, :] = st.brick_map.float()
            return obs
        else:
            assert isinstance(st, SpaceInvadersState)
            obs = torch.zeros((B, 6, 10, 10), dtype=torch.float32, device=dev)
            obs[b_idx, 0, 9, st.pos.long()] = 1.0
            am = st.alien_map.float()
            obs[:, 1, :, :] = am
            left_m = (st.alien_dir < 0).float().view(B, 1, 1)
            obs[:, 2, :, :] = am * left_m
            obs[:, 3, :, :] = am * (1.0 - left_m)
            obs[:, 4, :, :] = st.f_bullet_map.float()
            obs[:, 5, :, :] = st.e_bullet_map.float()
            return obs

    def step_raw(
        self,
        st: BreakoutState | SpaceInvadersState,
        raw_actions: torch.Tensor,
        generator: torch.Generator | None = None,
        sticky_override: torch.Tensor | None = None,
    ) -> tuple[BreakoutState | SpaceInvadersState, torch.Tensor, torch.Tensor]:
        """Step state in-place on a cloned copy with raw MinAtar action IDs in 0..5."""
        nxt = st.clone()
        B = raw_actions.shape[0]
        dev = self.device
        if sticky_override is not None:
            sticky_mask = sticky_override.to(device=dev, dtype=torch.bool)
        elif self.sticky_action_prob > 0.0:
            u = torch.rand((B,), generator=generator, device=dev, dtype=torch.float32)
            sticky_mask = u < self.sticky_action_prob
        else:
            sticky_mask = torch.zeros((B,), dtype=torch.bool, device=dev)

        eff_a = torch.where(sticky_mask, nxt.last_action, raw_actions.to(dtype=torch.int32, device=dev))
        nxt.last_action = eff_a

        if self.game == "breakout":
            return self._step_breakout_inplace(nxt, eff_a)
        else:
            return self._step_space_invaders_inplace(nxt, eff_a)

    def step_minimal(
        self,
        st: BreakoutState | SpaceInvadersState,
        min_actions: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> tuple[BreakoutState | SpaceInvadersState, torch.Tensor, torch.Tensor]:
        raw_a = self.min_to_raw[min_actions.long()]
        return self.step_raw(st, raw_a, generator=generator)

    def _step_breakout_inplace(
        self, st: BreakoutState, a: torch.Tensor
    ) -> tuple[BreakoutState, torch.Tensor, torch.Tensor]:
        B = a.shape[0]
        dev = self.device
        active = ~st.terminal
        r = torch.zeros((B,), dtype=torch.float32, device=dev)

        # Player move: l=1, r=3
        pos_new = st.pos
        pos_new = torch.where(active & (a == 1), torch.clamp(pos_new - 1, min=0), pos_new)
        pos_new = torch.where(active & (a == 3), torch.clamp(pos_new + 1, max=9), pos_new)
        st.pos = pos_new

        old_bx = st.ball_x
        old_by = st.ball_y
        last_x = torch.where(active, old_bx, st.last_x)
        last_y = torch.where(active, old_by, st.last_y)

        bdir = st.ball_dir
        new_x = old_bx + self._dx[bdir.long()]
        new_y = old_by + self._dy[bdir.long()]

        # Wall bounce X
        oob_x = (new_x < 0) | (new_x > 9)
        new_x = torch.clamp(new_x, 0, 9)
        bdir = torch.where(active & oob_x, self._flip_x[bdir.long()], bdir)

        b_idx = torch.arange(B, dtype=torch.long, device=dev)
        new_y_clamped = torch.clamp(new_y, 0, 9)
        nx_l = new_x.long()
        ny_l = new_y_clamped.long()
        cur_brick = st.brick_map[b_idx, ny_l, nx_l]
        hit_brick = active & (new_y >= 0) & (cur_brick == 1)
        hit_top = active & (new_y < 0)
        hit_bottom = active & (~hit_top) & (~hit_brick) & (new_y == 9)

        # Case 1: top wall
        new_y = torch.where(hit_top, torch.zeros_like(new_y), new_y)
        bdir = torch.where(hit_top, self._flip_y[bdir.long()], bdir)

        # Case 2: brick (branchless)
        strike_toggle = hit_brick
        score_brick = hit_brick & (~st.strike)
        r = torch.where(score_brick, r + 1.0, r)
        st.brick_map[b_idx, ny_l, nx_l] = torch.where(score_brick, torch.zeros_like(cur_brick), cur_brick)
        st.strike = torch.where(score_brick, torch.ones_like(st.strike), st.strike)
        new_y = torch.where(score_brick, last_y, new_y)
        bdir = torch.where(score_brick, self._flip_y[bdir.long()], bdir)

        # Case 3: bottom row (y == 9, branchless)
        empty_bricks = hit_bottom & (st.brick_map.view(B, -1).sum(dim=1) == 0)
        st.brick_map[:, 1:4, :] = torch.where(
            empty_bricks.view(B, 1, 1),
            torch.ones_like(st.brick_map[:, 1:4, :]),
            st.brick_map[:, 1:4, :],
        )
        hit_direct = hit_bottom & (old_bx == st.pos)
        hit_corner = hit_bottom & (~hit_direct) & (new_x == st.pos)
        missed = hit_bottom & (~hit_direct) & (~hit_corner)

        bdir = torch.where(hit_direct, self._flip_y[bdir.long()], bdir)
        new_y = torch.where(hit_direct, last_y, new_y)

        bdir = torch.where(hit_corner, self._flip_xy[bdir.long()], bdir)
        new_y = torch.where(hit_corner, last_y, new_y)

        st.terminal = st.terminal | missed

        st.strike = torch.where(active & (~strike_toggle), torch.zeros_like(st.strike), st.strike)
        st.last_x = last_x
        st.last_y = last_y
        st.ball_x = torch.where(active, new_x, st.ball_x)
        st.ball_y = torch.where(active, new_y, st.ball_y)
        st.ball_dir = bdir
        return st, r, st.terminal

    def _step_space_invaders_inplace(
        self, st: SpaceInvadersState, a: torch.Tensor
    ) -> tuple[SpaceInvadersState, torch.Tensor, torch.Tensor]:
        B = a.shape[0]
        dev = self.device
        active = ~st.terminal
        b_idx = torch.arange(B, dtype=torch.long, device=dev)

        # Resolve player action: f=5, l=1, r=3 (branchless)
        fire_ok = active & (a == 5) & (st.shot_timer == 0)
        pos_l = st.pos.long()
        cur_fb = st.f_bullet_map[b_idx, 9, pos_l]
        st.f_bullet_map[b_idx, 9, pos_l] = torch.where(fire_ok, torch.ones_like(cur_fb), cur_fb)
        st.shot_timer = torch.where(fire_ok, torch.full_like(st.shot_timer, 5), st.shot_timer)
        st.pos = torch.where(active & (a == 1), torch.clamp(st.pos - 1, min=0), st.pos)
        st.pos = torch.where(active & (a == 3), torch.clamp(st.pos + 1, max=9), st.pos)
        pos_l = st.pos.long()

        # Friendly bullets roll up (-1 on row axis), row 9 cleared
        fb_next = torch.roll(st.f_bullet_map, shifts=-1, dims=1)
        fb_next[:, 9, :] = 0
        st.f_bullet_map = torch.where(active.view(B, 1, 1), fb_next, st.f_bullet_map)

        # Enemy bullets roll down (+1 on row axis), row 0 cleared
        eb_next = torch.roll(st.e_bullet_map, shifts=1, dims=1)
        eb_next[:, 0, :] = 0
        st.e_bullet_map = torch.where(active.view(B, 1, 1), eb_next, st.e_bullet_map)

        hit_eb = active & (st.e_bullet_map[b_idx, 9, pos_l] > 0)
        st.terminal = st.terminal | hit_eb

        # Aliens check before move
        hit_al1 = active & (st.alien_map[b_idx, 9, pos_l] > 0)
        st.terminal = st.terminal | hit_al1

        # Aliens move when alien_move_timer == 0 (branchless)
        move_now = active & (st.alien_move_timer == 0)
        n_aliens = st.alien_map.view(B, -1).sum(dim=1).to(torch.int32)
        st.alien_move_timer = torch.where(move_now, torch.minimum(n_aliens, st.enemy_move_interval), st.alien_move_timer)
        hit_left = (st.alien_map[:, :, 0].sum(dim=1) > 0) & (st.alien_dir < 0)
        hit_right = (st.alien_map[:, :, 9].sum(dim=1) > 0) & (st.alien_dir > 0)
        drop_down = move_now & (hit_left | hit_right)
        shift_side = move_now & (~drop_down)

        st.alien_dir = torch.where(drop_down, -st.alien_dir, st.alien_dir)
        reach_bottom = drop_down & (st.alien_map[:, 9, :].sum(dim=1) > 0)
        st.terminal = st.terminal | reach_bottom

        am_down = torch.roll(st.alien_map, shifts=1, dims=1)
        am_left = torch.roll(st.alien_map, shifts=-1, dims=2)
        am_right = torch.roll(st.alien_map, shifts=1, dims=2)
        am_side = torch.where((st.alien_dir < 0).view(B, 1, 1), am_left, am_right)

        am_new = torch.where(drop_down.view(B, 1, 1), am_down, st.alien_map)
        am_new = torch.where(shift_side.view(B, 1, 1), am_side, am_new)
        st.alien_map = am_new

        hit_al2 = move_now & (st.alien_map[b_idx, 9, pos_l] > 0)
        st.terminal = st.terminal | hit_al2

        # Alien shot when alien_shot_timer == 0 (branchless)
        shoot_now = active & (st.alien_shot_timer == 0)
        st.alien_shot_timer = torch.where(shoot_now, torch.full_like(st.alien_shot_timer, 10), st.alien_shot_timer)
        col_ord = self._si_col_order[pos_l]  # (B, 10)
        am_ord = torch.gather(st.alien_map, dim=2, index=col_ord.unsqueeze(1).expand(-1, 10, -1))
        col_has = am_ord.sum(dim=1) > 0  # (B, 10)
        any_alien = col_has.any(dim=1)
        first_ord = col_has.float().argmax(dim=1)  # (B,)
        chosen_col = col_ord[b_idx, first_ord]  # (B,)
        chosen_col_vec = st.alien_map[b_idx, :, chosen_col]  # (B, 10)
        row_scores = chosen_col_vec.to(torch.int32) * (self._rows_0_9.unsqueeze(0) + 1)
        chosen_row = row_scores.argmax(dim=1)
        cur_eb = st.e_bullet_map[b_idx, chosen_row, chosen_col]
        st.e_bullet_map[b_idx, chosen_row, chosen_col] = torch.where(
            shoot_now & any_alien, torch.ones_like(cur_eb), cur_eb
        )

        # Kills
        kills = active.view(B, 1, 1) & (st.alien_map > 0) & (st.f_bullet_map > 0)
        r = kills.view(B, -1).sum(dim=1).float()
        st.alien_map = torch.where(kills, torch.zeros_like(st.alien_map), st.alien_map)
        st.f_bullet_map = torch.where(kills, torch.zeros_like(st.f_bullet_map), st.f_bullet_map)

        # Update timers
        st.shot_timer = torch.where(active & (st.shot_timer > 0), st.shot_timer - 1, st.shot_timer)
        st.alien_move_timer = torch.where(active, st.alien_move_timer - 1, st.alien_move_timer)
        st.alien_shot_timer = torch.where(active, st.alien_shot_timer - 1, st.alien_shot_timer)

        # Respawn wave if empty (branchless)
        empty_wave = active & (st.alien_map.view(B, -1).sum(dim=1) == 0)
        if st.ramping:
            ramp_ok = empty_wave & (st.enemy_move_interval > 6)
            st.enemy_move_interval = torch.where(ramp_ok, st.enemy_move_interval - 1, st.enemy_move_interval)
            st.ramp_index = torch.where(ramp_ok, st.ramp_index + 1, st.ramp_index)
        st.alien_map[:, 0:4, 2:8] = torch.where(
            empty_wave.view(B, 1, 1),
            torch.ones_like(st.alien_map[:, 0:4, 2:8]),
            st.alien_map[:, 0:4, 2:8],
        )

        return st, r, st.terminal


def verify_exact_parity_with_official_minatar(
    game: str, device: torch.device, n_steps: int = 2000, seed: int = 2027
) -> dict[str, Any]:
    """Bit-for-bit verification of VecMinAtar against official `minatar.Environment`."""
    import minatar

    rng = np.random.default_rng(seed)
    env = minatar.Environment(game, sticky_action_prob=0.0)
    env.seed(seed)
    env.reset()
    vec = VecMinAtar(game, device=device, sticky_action_prob=0.0)
    st = vec.from_official_envs([env])

    mismatches = 0
    episodes = 0
    min_acts = env.minimal_action_set()

    for _ in range(n_steps):
        # Verify obs equality before step
        obs_ref = env.state().astype(np.float32).transpose(2, 0, 1)
        obs_vec = vec.state_obs(st)[0].detach().cpu().numpy()
        if not np.array_equal(obs_ref, obs_vec):
            mismatches += 1
            break

        a_idx = int(rng.integers(0, len(min_acts)))
        raw_a = int(min_acts[a_idx])
        r_ref, term_ref = env.act(raw_a)
        st, r_vec, term_vec = vec.step_raw(st, torch.tensor([raw_a], dtype=torch.int32, device=device))

        if float(r_ref) != float(r_vec[0].item()) or bool(term_ref) != bool(term_vec[0].item()):
            mismatches += 1
            break

        if term_ref:
            episodes += 1
            env.reset()
            st = vec.from_official_envs([env])

    if mismatches != 0:
        raise AssertionError(f"VecMinAtar parity FAILED on {game}: mismatches={mismatches}")

    return {
        "game": game,
        "steps_verified": int(n_steps),
        "episodes_completed": int(episodes),
        "mismatches": int(mismatches),
        "bit_exact_verified": True,
    }
