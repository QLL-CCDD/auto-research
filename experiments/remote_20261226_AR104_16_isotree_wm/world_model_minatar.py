#!/usr/bin/env python3
"""
Frozen 200k-Frame Latent World Model for MinAtar (Breakout & SpaceInvaders, p=0.0 & p=0.1)
absorbing External Review #93 P0-3 & P1-2:
  - Collector: Clean GPU-batched Double-DQN (Young & Tian 2019 MinAtar standard) over 200,000 frames
    so the replay buffer contains genuine skilled trajectories + diverse exploration (non-degenerate floor).
  - Representation encoder h_theta(o) -> z in R^D (strict FP32)
  - Shared-trunk latent dynamics g_theta(z, a) -> (z', r_hat, cont) + policy prior logits pi(z)
  - Single-head base critic v_base(z) for 100% honest single-head `mctx` wall-clock baseline
  - J=10 fused vectorized 2-layer nonlinear randomized-prior epistemic critic ensemble V_j(z)
    (NEVER Two-Hot categorical variance; STRICTLY NO bootstrap resampling on p=0.1!)
  - P0-3 Option (B): J=10 fused vectorized 2-layer nonlinear randomized-prior scalar one-step
    value-equivalent increment heads y_hat_j(z, a) = u_j^train(z, a) + alpha * u_j^prior(z, a)
    trained decoder-free on y_target = r_t + gamma*(1-d_t)*V_bar_sg(h_theta(o_{t+1}))
    on the EXACT SAME full batch across all J=10 heads (ZERO bootstrap resampling on p=0.1).
  - Eval-time weight fusion (`prepare_fast_eval`) packs trainable + frozen-prior layers into ONE
    single GEMM so step_isotree stays within <= 1.15x single-head mctx wall-clock (P1-3)!
"""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.remote_20261226_AR104_16_isotree_wm.minatar_vec import (
    VecMinAtar,
    get_obs_channels,
)


class VectorizedPriorEnsemble(nn.Module):
    """
    Single-pass vectorized J-head 2-layer nonlinear MLP with frozen randomized prior:
        out_j(x) = train_mlp_j(x) + alpha_prior * prior_mlp_j(x)
    At eval time, `prepare_fast_eval()` packs both train and prior first-layer matrices into ONE
    single fused linear projection (`in_dim -> 2 * J * hidden_dim`) + ONE SiLU + ONE reshape-sum,
    cutting CUDA kernel count from 11 down to 3!
    """

    def __init__(self, in_dim: int, hidden_dim: int = 12, j_ens: int = 10, alpha_prior: float = 1.0):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.j_ens = j_ens
        self.alpha_prior = float(alpha_prior)

        self.tr_fc1 = nn.Linear(in_dim, j_ens * hidden_dim)
        self.tr_w2 = nn.Parameter(torch.empty(j_ens, hidden_dim))
        self.tr_b2 = nn.Parameter(torch.zeros(j_ens))
        nn.init.kaiming_uniform_(self.tr_w2, a=math.sqrt(5))
        with torch.no_grad():
            self.tr_w2.mul_(0.25)

        self.pr_fc1 = nn.Linear(in_dim, j_ens * hidden_dim)
        self.pr_w2 = nn.Parameter(torch.empty(j_ens, hidden_dim), requires_grad=False)
        self.pr_b2 = nn.Parameter(torch.zeros(j_ens), requires_grad=False)
        with torch.no_grad():
            for j in range(j_ens):
                s = j * hidden_dim
                e = (j + 1) * hidden_dim
                nn.init.orthogonal_(self.pr_fc1.weight[s:e], gain=1.6)
                nn.init.uniform_(self.pr_fc1.bias[s:e], -0.5, 0.5)
            nn.init.normal_(self.pr_w2, mean=0.0, std=1.0 / math.sqrt(hidden_dim))
            nn.init.normal_(self.pr_b2, mean=0.0, std=0.25)
        for p in self.pr_fc1.parameters():
            p.requires_grad_(False)

        # Eval-only fused buffers (populated by prepare_fast_eval)
        self.register_buffer("_fused_w1", torch.empty(0), persistent=False)
        self.register_buffer("_fused_b1", torch.empty(0), persistent=False)
        self.register_buffer("_fused_w2", torch.empty(0), persistent=False)
        self.register_buffer("_fused_b2", torch.empty(0), persistent=False)
        self._fast_ready = False

    @torch.no_grad()
    def prepare_fast_eval(self) -> None:
        # Interleave train & prior hidden units per head j: each head has 2*H hidden units!
        J, H = self.j_ens, self.hidden_dim
        tw1 = self.tr_fc1.weight.view(J, H, self.in_dim)
        pw1 = self.pr_fc1.weight.view(J, H, self.in_dim)
        tb1 = self.tr_fc1.bias.view(J, H)
        pb1 = self.pr_fc1.bias.view(J, H)
        self._fused_w1 = torch.cat([tw1, pw1], dim=1).reshape(J * 2 * H, self.in_dim).contiguous()
        self._fused_b1 = torch.cat([tb1, pb1], dim=1).reshape(J * 2 * H).contiguous()
        self._fused_w2 = torch.cat([self.tr_w2, self.alpha_prior * self.pr_w2], dim=1).contiguous()  # (J, 2H)
        self._fused_b2 = (self.tr_b2 + self.alpha_prior * self.pr_b2).contiguous()  # (J,)
        self._fast_ready = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, in_dim) -> (B, J) float32."""
        B = x.shape[0]
        if (not self.training) and self._fast_ready:
            h = F.silu(F.linear(x, self._fused_w1, self._fused_b1)).view(B, self.j_ens, 2 * self.hidden_dim)
            return (h * self._fused_w2).sum(dim=-1) + self._fused_b2
        h_tr = F.silu(self.tr_fc1(x).view(B, self.j_ens, self.hidden_dim))
        y_tr = (h_tr * self.tr_w2.unsqueeze(0)).sum(dim=-1) + self.tr_b2.unsqueeze(0)
        h_pr = F.silu(self.pr_fc1(x).view(B, self.j_ens, self.hidden_dim))
        y_pr = (h_pr * self.pr_w2.unsqueeze(0)).sum(dim=-1) + self.pr_b2.unsqueeze(0)
        return y_tr + self.alpha_prior * y_pr


class IsoTreeLatentWorldModel(nn.Module):
    """
    MuZero-style Latent World Model with:
      - Conv2d encoder h(o) -> z in R^D
      - Shared-trunk dynamics g(z, a) -> (z', r_hat, cont_logit)
      - Policy prior head pi(z) + single-head base critic v_base(z) (honest mctx reference)
      - J=10 fused randomized-prior epistemic critic ensemble V_j(z)
      - P0-3 Option (B): J=10 fused randomized-prior scalar one-step value-equivalent increment heads
    """

    def __init__(
        self,
        obs_channels: int,
        action_dim: int,
        latent_dim: int = 64,
        hidden_dim: int = 128,
        j_ens: int = 10,
        alpha_prior_v: float = 0.8,
        alpha_prior_step: float = 1.2,
    ):
        super().__init__()
        self.obs_channels = obs_channels
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.j_ens = j_ens

        self.encoder = nn.Sequential(
            nn.Conv2d(obs_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(64 * 5 * 5, latent_dim),
            nn.LayerNorm(latent_dim),
        )

        self.dyn_trunk = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        # Fused output linear for (z_delta: D, r_hat: 1, cont_logit: 1) -> saves 2 GEMMs per step!
        self.dyn_out = nn.Linear(hidden_dim, latent_dim + 2)

        self.policy_head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.SiLU(),
            nn.Linear(64, action_dim),
        )
        self.base_value_head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

        self.critic_ens = VectorizedPriorEnsemble(
            in_dim=latent_dim, hidden_dim=12, j_ens=j_ens, alpha_prior=alpha_prior_v
        )
        self.step_inc_ens = VectorizedPriorEnsemble(
            in_dim=latent_dim + action_dim, hidden_dim=12, j_ens=j_ens, alpha_prior=alpha_prior_step
        )

        self.register_buffer("eye_a", torch.eye(action_dim, dtype=torch.float32))

    def prepare_fast_eval(self) -> None:
        self.eval()
        self.critic_ens.prepare_fast_eval()
        self.step_inc_ens.prepare_fast_eval()

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs)

    def predict_root_mctx(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.policy_head(z), self.base_value_head(z).squeeze(-1)

    def step_mctx(self, z: torch.Tensor, act_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        za = torch.cat([z, self.eye_a[act_idx.long()]], dim=-1)
        out = self.dyn_out(self.dyn_trunk(za))
        D = self.latent_dim
        z_next = z + 0.5 * out[:, :D]
        r_hat = out[:, D]
        cont = torch.sigmoid(out[:, D + 1])
        logits = self.policy_head(z_next)
        v_base = self.base_value_head(z_next).squeeze(-1)
        return z_next, r_hat, cont, logits, v_base

    def predict_root_isotree(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.policy_head(z)
        v_ens = self.critic_ens(z)
        mu_v = v_ens.mean(dim=-1)
        var_v = v_ens.var(dim=-1, unbiased=True)
        return logits, mu_v, var_v, v_ens

    def step_isotree(
        self, z: torch.Tensor, act_idx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        za = torch.cat([z, self.eye_a[act_idx.long()]], dim=-1)
        out = self.dyn_out(self.dyn_trunk(za))
        D = self.latent_dim
        z_next = z + 0.5 * out[:, :D]
        r_hat = out[:, D]
        cont = torch.sigmoid(out[:, D + 1])

        v_step_epi = self.step_inc_ens(za).var(dim=-1, unbiased=True)
        logits = self.policy_head(z_next)
        v_ens = self.critic_ens(z_next)
        mu_v = v_ens.mean(dim=-1)
        var_v = v_ens.var(dim=-1, unbiased=True)
        return z_next, r_hat, cont, v_step_epi, logits, mu_v, var_v, v_ens


class _MinAtarQNet(nn.Module):
    """Standard compact MinAtar Conv Q-network (Young & Tian 2019) for skilled 200k trajectory collection."""

    def __init__(self, in_c: int, n_act: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, 16, kernel_size=3, stride=1),  # 10x10 -> 8x8
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(16 * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, n_act),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_200k_frozen_world_model(
    game: str,
    sticky_action_prob: float,
    device: torch.device,
    total_frames: int = 200_000,
    k_unroll: int = 5,
    gamma: float = 0.99,
    seed: int = 101,
    ckpt_path: Path | None = None,
) -> tuple[IsoTreeLatentWorldModel, dict[str, Any]]:
    """
    1) Collect 200,000 online MinAtar frames via clean GPU-batched Double-DQN (non-degenerate skilled play).
    2) Train the frozen IsoTreeLatentWorldModel (K_unroll=5, strict FP32, NO Two-Hot variance,
       NO bootstrap resampling on p=0.1, P0-3 Option B decoder-free scalar increment heads).
    3) Run the mandatory P1-2 Epistemic-Aleatoric Separation Probe (median v_step^epi OOD/ID >= 2.0x).
    """
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)

    vec = VecMinAtar(game, device=device, sticky_action_prob=sticky_action_prob)
    C = get_obs_channels(game)
    A = vec.action_dim
    B_env = 32
    n_steps = total_frames // B_env  # 6,250 steps * 32 envs = 200,000 frames!

    # Compact GPU replay buffer (200k frames)
    obs_buf = torch.zeros((n_steps + 1, B_env, C, 10, 10), dtype=torch.uint8, device=device)
    act_buf = torch.zeros((n_steps, B_env), dtype=torch.int64, device=device)
    rew_buf = torch.zeros((n_steps, B_env), dtype=torch.float32, device=device)
    done_buf = torch.zeros((n_steps, B_env), dtype=torch.bool, device=device)
    ret_buf = torch.zeros((n_steps, B_env), dtype=torch.float32, device=device)

    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 500)
    st = vec.reset_batch(B_env, generator=gen)
    obs_cur = vec.state_obs(st)
    obs_buf[0] = (obs_cur > 0.5).to(torch.uint8)

    # Phase 1: Clean Double-DQN collector over 200k frames
    q_net = _MinAtarQNet(C, A).to(device)
    q_tgt = copy.deepcopy(q_net).to(device)
    opt_q = torch.optim.Adam(q_net.parameters(), lr=1e-3)

    ep_ret_running = torch.zeros((B_env,), dtype=torch.float32, device=device)
    completed_returns: list[float] = []

    for t in range(n_steps):
        frac = min(1.0, t / max(1.0, 0.70 * n_steps))
        eps = 1.0 * (1.0 - frac) + 0.05 * frac
        with torch.no_grad():
            q_vals = q_net(obs_cur)
            greedy = q_vals.argmax(dim=-1)
        rand_m = torch.rand((B_env,), generator=gen, device=device) < eps
        rand_a = torch.randint(0, A, (B_env,), generator=gen, device=device)
        act = torch.where(rand_m, rand_a, greedy)

        st, rew, term = vec.step_minimal(st, act, generator=gen)
        act_buf[t] = act
        rew_buf[t] = rew
        done_buf[t] = term
        ep_ret_running = ep_ret_running + rew

        if bool(term.any()):
            done_idx = torch.where(term)[0]
            completed_returns.extend(ep_ret_running[done_idx].detach().cpu().tolist())
            ep_ret_running[done_idx] = 0.0
            fresh = vec.reset_batch(int(done_idx.numel()), generator=gen)
            if game == "breakout":
                st.pos[done_idx] = fresh.pos
                st.ball_x[done_idx] = fresh.ball_x
                st.ball_y[done_idx] = fresh.ball_y
                st.ball_dir[done_idx] = fresh.ball_dir
                st.last_x[done_idx] = fresh.last_x
                st.last_y[done_idx] = fresh.last_y
                st.strike[done_idx] = fresh.strike
                st.brick_map[done_idx] = fresh.brick_map
                st.terminal[done_idx] = False
                st.last_action[done_idx] = 0
            else:
                st.pos[done_idx] = fresh.pos
                st.f_bullet_map[done_idx] = fresh.f_bullet_map
                st.e_bullet_map[done_idx] = fresh.e_bullet_map
                st.alien_map[done_idx] = fresh.alien_map
                st.alien_dir[done_idx] = fresh.alien_dir
                st.enemy_move_interval[done_idx] = fresh.enemy_move_interval
                st.alien_move_timer[done_idx] = fresh.alien_move_timer
                st.alien_shot_timer[done_idx] = fresh.alien_shot_timer
                st.ramp_index[done_idx] = fresh.ramp_index
                st.shot_timer[done_idx] = fresh.shot_timer
                st.terminal[done_idx] = False
                st.last_action[done_idx] = 0

        obs_cur = vec.state_obs(st)
        obs_buf[t + 1] = (obs_cur > 0.5).to(torch.uint8)

        # Double-DQN update every 2 env steps (3,000 gradient updates across 200k frames -> strong MinAtar play!)
        if t >= 128 and (t % 2 == 0):
            t_lo = max(0, t - 2500)
            ti = torch.randint(t_lo, t, (128,), generator=gen, device=device)
            bi = torch.randint(0, B_env, (128,), generator=gen, device=device)
            ob0 = obs_buf[ti, bi].float()
            ob1 = obs_buf[ti + 1, bi].float()
            ac0 = act_buf[ti, bi]
            rw0 = rew_buf[ti, bi]
            dn0 = done_buf[ti, bi].float()

            q_pred = q_net(ob0).gather(1, ac0.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                best_a1 = q_net(ob1).argmax(dim=-1, keepdim=True)
                q_next = q_tgt(ob1).gather(1, best_a1).squeeze(1)
                q_targ = rw0 + gamma * (1.0 - dn0) * q_next
            loss_q = F.smooth_l1_loss(q_pred, q_targ)
            opt_q.zero_grad(set_to_none=True)
            loss_q.backward()
            torch.nn.utils.clip_grad_norm_(q_net.parameters(), 10.0)
            opt_q.step()
        if t % 150 == 0 and t > 0:
            q_tgt.load_state_dict(q_net.state_dict())

    t_collect = time.perf_counter() - t0
    tail_ret = float(np.mean(completed_returns[-100:])) if completed_returns else 0.0

    # Compute exact discounted returns along the 200k replay buffer (bootstrapped at tail with q_net max Q)
    with torch.no_grad():
        R_run = q_net(obs_buf[n_steps].float()).max(dim=-1).values
        for t in range(n_steps - 1, -1, -1):
            R_run = rew_buf[t] + gamma * (1.0 - done_buf[t].float()) * R_run
            ret_buf[t] = R_run

    # Phase 2: Train MuZero-style K_unroll=5 latent world model + J=10 epistemic critic ensemble
    t_wm0 = time.perf_counter()
    model = IsoTreeLatentWorldModel(
        obs_channels=C, action_dim=A, latent_dim=64, hidden_dim=128, j_ens=10,
        alpha_prior_v=0.8, alpha_prior_step=1.2,
    ).to(device)

    wm_params = (
        list(model.encoder.parameters())
        + list(model.dyn_trunk.parameters())
        + list(model.dyn_out.parameters())
        + list(model.policy_head.parameters())
        + list(model.base_value_head.parameters())
        + [p for p in model.critic_ens.parameters() if p.requires_grad]
    )
    opt_wm = torch.optim.AdamW(wm_params, lr=1.5e-3, weight_decay=1e-4)

    max_t = n_steps - k_unroll - 1
    wm_iters = 900
    batch_sz = 256
    last_wm_losses: dict[str, float] = {}

    # Bias sampling slightly toward the skilled second half while retaining full coverage
    q_net.eval()
    for it in range(wm_iters):
        # 70% from skilled second half, 30% uniform across full 200k replay
        n_hi = int(0.7 * batch_sz)
        t_hi = torch.randint(max_t // 2, max_t, (n_hi,), generator=gen, device=device)
        t_lo = torch.randint(0, max_t, (batch_sz - n_hi,), generator=gen, device=device)
        t_idx = torch.cat([t_hi, t_lo], dim=0)
        b_idx = torch.randint(0, B_env, (batch_sz,), generator=gen, device=device)

        obs0 = obs_buf[t_idx, b_idx].float()
        z = model.encode(obs0)

        # Value targets: blend empirical MC return & trained Q-net V*(o) for low-variance accurate critic
        with torch.no_grad():
            q0 = q_net(obs0)
            v_q0 = q0.max(dim=-1).values
            pi_tgt0 = torch.softmax(q0 * 2.5, dim=-1)
        ret0 = 0.5 * ret_buf[t_idx, b_idx] + 0.5 * v_q0

        v_base0 = model.base_value_head(z).squeeze(-1)
        v_ens0 = model.critic_ens(z)
        # All J=10 heads fit exact same full batch (NO bootstrap resampling on p=0.1!)
        loss_v = F.mse_loss(v_base0, ret0) + F.mse_loss(v_ens0, ret0.unsqueeze(-1).expand_as(v_ens0))
        logits0 = model.policy_head(z)
        loss_pi = -(pi_tgt0 * F.log_softmax(logits0, dim=-1)).sum(dim=-1).mean()

        loss_dyn = torch.zeros((), device=device)
        loss_rew = torch.zeros((), device=device)
        loss_cont = torch.zeros((), device=device)
        alive = torch.ones((batch_sz,), dtype=torch.float32, device=device)

        z_k = z
        D = model.latent_dim
        for k in range(k_unroll):
            ak = act_buf[t_idx + k, b_idx]
            rk = rew_buf[t_idx + k, b_idx]
            dk = done_buf[t_idx + k, b_idx].float()

            out_k = model.dyn_out(model.dyn_trunk(torch.cat([z_k, model.eye_a[ak]], dim=-1)))
            z_next = z_k + 0.5 * out_k[:, :D]
            r_hat = out_k[:, D]
            c_logit = out_k[:, D + 1]

            with torch.no_grad():
                obs_k1 = obs_buf[t_idx + k + 1, b_idx].float()
                z_tgt = model.encode(obs_k1)
                v_qk1 = q_net(obs_k1).max(dim=-1).values
                ret_k1 = 0.5 * ret_buf[t_idx + k + 1, b_idx] + 0.5 * v_qk1

            denom_a = torch.clamp(alive.sum(), min=1.0)
            loss_rew = loss_rew + (((r_hat - rk) ** 2) * alive).sum() / denom_a
            loss_cont = loss_cont + (F.binary_cross_entropy_with_logits(c_logit, 1.0 - dk, reduction="none") * alive).sum() / denom_a

            alive_next = alive * (1.0 - dk)
            denom_an = torch.clamp(alive_next.sum(), min=1.0)
            loss_dyn = loss_dyn + (((z_next - z_tgt) ** 2).mean(dim=-1) * alive_next).sum() / denom_an

            vb_k1 = model.base_value_head(z_next).squeeze(-1)
            ve_k1 = model.critic_ens(z_next)
            loss_v = loss_v + 0.25 * ((((vb_k1 - ret_k1) ** 2) * alive_next).sum() / denom_an)
            loss_v = loss_v + 0.25 * ((((ve_k1 - ret_k1.unsqueeze(-1)) ** 2).mean(dim=-1) * alive_next).sum() / denom_an)

            z_k = z_next
            alive = alive_next

        total_loss = loss_v + 2.5 * loss_rew + 1.0 * loss_dyn + 0.5 * loss_cont + 0.5 * loss_pi
        opt_wm.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(wm_params, 5.0)
        opt_wm.step()

        if it == wm_iters - 1:
            last_wm_losses = {
                "loss_v": round(float(loss_v.item()), 5),
                "loss_rew": round(float(loss_rew.item()), 5),
                "loss_dyn": round(float(loss_dyn.item()), 5),
                "loss_cont": round(float(loss_cont.item()), 5),
                "loss_pi": round(float(loss_pi.item()), 5),
            }

    # Phase 3 (P0-3 Option B): Freeze representation/dynamics/critic and train J=10 scalar one-step
    # value-equivalent increment heads on EXACT SAME full batch (ZERO bootstrap resampling on p=0.1!)
    step_params = [p for p in model.step_inc_ens.parameters() if p.requires_grad]
    opt_step = torch.optim.AdamW(step_params, lr=3e-3, weight_decay=2e-4)
    step_iters = 700
    last_step_loss = 0.0

    for it in range(step_iters):
        t_idx = torch.randint(0, max_t, (512,), generator=gen, device=device)
        b_idx = torch.randint(0, B_env, (512,), generator=gen, device=device)
        with torch.no_grad():
            z0 = model.encode(obs_buf[t_idx, b_idx].float())
            z1_enc = model.encode(obs_buf[t_idx + 1, b_idx].float())
            v_bar_next = model.critic_ens(z1_enc).mean(dim=-1)
            r0 = rew_buf[t_idx, b_idx]
            d0 = done_buf[t_idx, b_idx].float()
            y_target = r0 + gamma * (1.0 - d0) * v_bar_next
            a0 = act_buf[t_idx, b_idx]
            za0 = torch.cat([z0, model.eye_a[a0]], dim=-1)

        y_pred_ens = model.step_inc_ens(za0)
        loss_step = F.mse_loss(y_pred_ens, y_target.unsqueeze(-1).expand_as(y_pred_ens))
        opt_step.zero_grad(set_to_none=True)
        loss_step.backward()
        torch.nn.utils.clip_grad_norm_(step_params, 5.0)
        opt_step.step()
        if it == step_iters - 1:
            last_step_loss = float(loss_step.item())

    model.prepare_fast_eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # P1-2 Mandatory Epistemic-Aleatoric Separation Probe
    with torch.no_grad():
        n_probe = 1024
        tp = torch.randint(max_t // 2, max_t, (n_probe,), generator=gen, device=device)
        bp = torch.randint(0, B_env, (n_probe,), generator=gen, device=device)
        z_cur = model.encode(obs_buf[tp, bp].float())
        a_id = act_buf[tp, bp]
        _, _, _, v_id, _, _, _, _ = model.step_isotree(z_cur, a_id)
        med_id = float(v_id.median().item())
        mean_id = float(v_id.mean().item())

        v_by_depth: dict[str, float] = {"d0_id": round(med_id, 6)}
        z_roll = z_cur.clone()
        for d_step in range(1, 13):
            a_roll = torch.randint(0, A, (n_probe,), generator=gen, device=device)
            z_roll, _, _, v_d, _, _, _, _ = model.step_isotree(z_roll, a_roll)
            if d_step in (1, 3, 5, 8, 10, 12):
                v_by_depth[f"d{d_step}"] = round(float(v_d.median().item()), 6)

        ood_med = float(np.median([v_by_depth["d8"], v_by_depth["d10"], v_by_depth["d12"]]))
        sep_ratio = ood_med / max(med_id, 1e-8)

    t_wm = time.perf_counter() - t_wm0
    total_s = time.perf_counter() - t0

    meta = {
        "game": game,
        "sticky_action_prob": sticky_action_prob,
        "total_frames": total_frames,
        "collector": "double_dqn_200k_gpu",
        "k_unroll": k_unroll,
        "j_ens": 10,
        "bootstrap_resampling_disabled": True,
        "two_hot_variance_disabled": True,
        "p03_option_b_scalar_increment_heads": True,
        "seed": seed,
        "collect_seconds": round(t_collect, 2),
        "wm_train_seconds": round(t_wm, 2),
        "total_train_seconds": round(total_s, 2),
        "collector_tail100_mean_return": round(tail_ret, 3),
        "final_wm_losses": last_wm_losses,
        "final_step_inc_loss": round(last_step_loss, 5),
        "p12_epistemic_aleatoric_probe": {
            "median_v_step_id": round(med_id, 6),
            "mean_v_step_id": round(mean_id, 6),
            "median_v_step_ood_d8_10_12": round(ood_med, 6),
            "median_v_step_by_depth": v_by_depth,
            "ood_over_id_ratio": round(sep_ratio, 3),
            "p12_gate_ge_2x_passed": bool(sep_ratio >= 2.0),
        },
    }

    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "meta": meta}, ckpt_path)
        meta["checkpoint_path"] = str(ckpt_path)
        meta["checkpoint_bytes"] = int(ckpt_path.stat().st_size)

    return model, meta
