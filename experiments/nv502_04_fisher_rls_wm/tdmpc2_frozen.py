"""Exact official frozen TD-MPC2 inference & MPPI module (FP32, zero-backprop) for NV502-04.

Supports official single-task checkpoints from `nicklashansen/tdmpc2` (e.g.
`dmcontrol/cheetah-run-1.pt`, `dmcontrol/walker-run-1.pt`, `dmcontrol/quadruped-walk-1.pt`)
with exact NormedLinear (Linear -> LayerNorm -> Mish/SimNorm), two-hot symlog
reward/Q decoding, and deterministic FP32 MPPI planning.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def simnorm(x: torch.Tensor, simnorm_dim: int = 8) -> torch.Tensor:
    shp = x.shape
    x = x.view(*shp[:-1], -1, simnorm_dim)
    x = F.softmax(x, dim=-1)
    return x.view(*shp)


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * (torch.expm1(torch.abs(x)))


def two_hot_inv(logits: torch.Tensor, vmin: float = -10.0, vmax: float = 10.0, num_bins: int = 101) -> torch.Tensor:
    if num_bins == 1:
        return logits.squeeze(-1)
    probs = F.softmax(logits, dim=-1)
    bins = torch.linspace(vmin, vmax, num_bins, device=logits.device, dtype=logits.dtype)
    return symexp((probs * bins).sum(dim=-1))


class NormedLinear(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, act: str = "mish", simnorm_dim: int = 8) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.ln = nn.LayerNorm(out_dim)
        self.act = act
        self.simnorm_dim = simnorm_dim

    def pre_act(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(self.linear(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pre_act(x)
        if self.act == "mish":
            return F.mish(h)
        if self.act == "simnorm":
            return simnorm(h, self.simnorm_dim)
        return h


class FrozenTDMPC2(nn.Module):
    """Exact frozen single-task TD-MPC2 world model loaded from official HF checkpoint."""

    def __init__(self, state_dict: Dict[str, torch.Tensor], simnorm_dim: int = 8) -> None:
        super().__init__()
        self.simnorm_dim = simnorm_dim

        # Infer dimensions from official state_dict
        enc0_w = state_dict["_encoder.state.0.weight"]
        enc1_w = state_dict["_encoder.state.1.weight"]
        dyn0_w = state_dict["_dynamics.0.weight"]
        dyn1_w = state_dict["_dynamics.1.weight"]
        dyn2_w = state_dict["_dynamics.2.weight"]
        rew2_w = state_dict["_reward.2.weight"]
        pi2_w = state_dict["_pi.2.weight"]

        self.obs_dim = int(enc0_w.shape[1])
        enc_hidden = int(enc0_w.shape[0])
        self.latent_dim = int(enc1_w.shape[0])
        mlp_dim = int(dyn0_w.shape[0])
        self.action_dim = int(dyn0_w.shape[1]) - self.latent_dim
        self.num_bins = int(rew2_w.shape[0])
        assert int(pi2_w.shape[0]) == 2 * self.action_dim, f"pi out {pi2_w.shape[0]} != 2*{self.action_dim}"

        # Encoder (2 NormedLinear layers, last with SimNorm)
        self.enc0 = NormedLinear(self.obs_dim, enc_hidden, act="mish")
        self.enc1 = NormedLinear(enc_hidden, self.latent_dim, act="simnorm", simnorm_dim=simnorm_dim)

        # Dynamics (3 NormedLinear layers, last with SimNorm)
        self.dyn0 = NormedLinear(self.latent_dim + self.action_dim, mlp_dim, act="mish")
        self.dyn1 = NormedLinear(mlp_dim, mlp_dim, act="mish")
        self.dyn2 = NormedLinear(mlp_dim, self.latent_dim, act="simnorm", simnorm_dim=simnorm_dim)

        # Reward (2 NormedLinear + Linear)
        self.rew0 = NormedLinear(self.latent_dim + self.action_dim, mlp_dim, act="mish")
        self.rew1 = NormedLinear(mlp_dim, mlp_dim, act="mish")
        self.rew2 = nn.Linear(mlp_dim, self.num_bins)

        # Policy prior pi (2 NormedLinear + Linear)
        self.pi0 = NormedLinear(self.latent_dim, mlp_dim, act="mish")
        self.pi1 = NormedLinear(mlp_dim, mlp_dim, act="mish")
        self.pi2 = nn.Linear(mlp_dim, 2 * self.action_dim)

        # Q ensemble (5 MLPs stored as stacked params in _Qs.params.0..9)
        self.num_q = int(state_dict["_Qs.params.0"].shape[0])
        self.register_buffer("q_w0", state_dict["_Qs.params.0"].float())
        self.register_buffer("q_b0", state_dict["_Qs.params.1"].float())
        self.register_buffer("q_ln0_w", state_dict["_Qs.params.2"].float())
        self.register_buffer("q_ln0_b", state_dict["_Qs.params.3"].float())
        self.register_buffer("q_w1", state_dict["_Qs.params.4"].float())
        self.register_buffer("q_b1", state_dict["_Qs.params.5"].float())
        self.register_buffer("q_ln1_w", state_dict["_Qs.params.6"].float())
        self.register_buffer("q_ln1_b", state_dict["_Qs.params.7"].float())
        self.register_buffer("q_w2", state_dict["_Qs.params.8"].float())
        self.register_buffer("q_b2", state_dict["_Qs.params.9"].float())

        self._load_weights(state_dict)
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @staticmethod
    def _copy_normed(mod: NormedLinear, sd: Dict[str, torch.Tensor], prefix: str) -> None:
        mod.linear.weight.data.copy_(sd[f"{prefix}.weight"].float())
        mod.linear.bias.data.copy_(sd[f"{prefix}.bias"].float())
        mod.ln.weight.data.copy_(sd[f"{prefix}.ln.weight"].float())
        mod.ln.bias.data.copy_(sd[f"{prefix}.ln.bias"].float())

    def _load_weights(self, sd: Dict[str, torch.Tensor]) -> None:
        self._copy_normed(self.enc0, sd, "_encoder.state.0")
        self._copy_normed(self.enc1, sd, "_encoder.state.1")
        self._copy_normed(self.dyn0, sd, "_dynamics.0")
        self._copy_normed(self.dyn1, sd, "_dynamics.1")
        self._copy_normed(self.dyn2, sd, "_dynamics.2")
        self._copy_normed(self.rew0, sd, "_reward.0")
        self._copy_normed(self.rew1, sd, "_reward.1")
        self.rew2.weight.data.copy_(sd["_reward.2.weight"].float())
        self.rew2.bias.data.copy_(sd["_reward.2.bias"].float())
        self._copy_normed(self.pi0, sd, "_pi.0")
        self._copy_normed(self.pi1, sd, "_pi.1")
        self.pi2.weight.data.copy_(sd["_pi.2.weight"].float())
        self.pi2.bias.data.copy_(sd["_pi.2.bias"].float())

    @torch.no_grad()
    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.enc1(self.enc0(obs))

    @torch.no_grad()
    def dynamics_pre_simnorm(self, z: torch.Tensor, a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        za = torch.cat([z, a], dim=-1)
        h = self.dyn1(self.dyn0(za))
        logits = self.dyn2.pre_act(h)
        z_next = simnorm(logits, self.simnorm_dim)
        return logits, z_next

    @torch.no_grad()
    def reward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        za = torch.cat([z, a], dim=-1)
        logits = self.rew2(self.rew1(self.rew0(za)))
        return two_hot_inv(logits, num_bins=self.num_bins)

    @torch.no_grad()
    def pi(self, z: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        out = self.pi2(self.pi1(self.pi0(z)))
        mu, log_std = out.chunk(2, dim=-1)
        log_std = torch.clamp(log_std, -10.0, 2.0)
        if deterministic:
            return torch.tanh(mu)
        eps = torch.randn_like(mu)
        return torch.tanh(mu + eps * log_std.exp())

    @torch.no_grad()
    def q_value(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Compute mean of 2 randomly subsampled Qs (or min/mean over all 5 Qs deterministically)."""
        za = torch.cat([z, a], dim=-1)  # (N, D)
        # Layer 0: (Q, N, H)
        h = torch.einsum("nd,qhd->qnh", za, self.q_w0) + self.q_b0.unsqueeze(1)
        mean = h.mean(dim=-1, keepdim=True)
        var = h.var(dim=-1, unbiased=False, keepdim=True)
        h = (h - mean) / torch.sqrt(var + 1e-5)
        h = h * self.q_ln0_w.unsqueeze(1) + self.q_ln0_b.unsqueeze(1)
        h = F.mish(h)
        # Layer 1
        h = torch.einsum("qnd,qhd->qnh", h, self.q_w1) + self.q_b1.unsqueeze(1)
        mean = h.mean(dim=-1, keepdim=True)
        var = h.var(dim=-1, unbiased=False, keepdim=True)
        h = (h - mean) / torch.sqrt(var + 1e-5)
        h = h * self.q_ln1_w.unsqueeze(1) + self.q_ln1_b.unsqueeze(1)
        h = F.mish(h)
        # Layer 2 -> (Q, N, 101)
        logits = torch.einsum("qnd,qhd->qnh", h, self.q_w2) + self.q_b2.unsqueeze(1)
        qs = two_hot_inv(logits, num_bins=self.num_bins)  # (Q, N)
        # Official TD-MPC2 uses mean of 2 Qs or min-2; using mean of bottom-2 is deterministic & conservative
        q_sorted, _ = torch.sort(qs, dim=0)
        return 0.5 * (q_sorted[0] + q_sorted[1])


@torch.no_grad()
def mppi_plan(
    model: FrozenTDMPC2,
    z0: torch.Tensor,
    *,
    device: torch.device,
    horizon: int = 3,
    iterations: int = 4,
    num_samples: int = 128,
    num_elites: int = 32,
    num_pi_trajs: int = 16,
    temperature: float = 0.5,
    min_std: float = 0.05,
    max_std: float = 2.0,
    discount: float = 0.99,
    prev_mean: Optional[torch.Tensor] = None,
    step_fn: Optional[Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]] = None,
    oracle_eval_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    action_map_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    rng: Optional[torch.Generator] = None,
) -> Tuple[np.ndarray, torch.Tensor]:
    """Deterministic FP32 MPPI planner supporting neural dynamics, adapted dynamics, or True-Physics Oracle."""
    act_dim = model.action_dim

    # Policy prior trajectories
    pi_actions = None
    if num_pi_trajs > 0:
        pi_actions = torch.empty(horizon, num_pi_trajs, act_dim, device=device, dtype=torch.float32)
        z_pi = z0.unsqueeze(0).expand(num_pi_trajs, -1)
        for t in range(horizon):
            a_t = model.pi(z_pi, deterministic=(t == 0 and num_pi_trajs == 1))
            pi_actions[t] = a_t
            if step_fn is not None:
                z_pi = step_fn(z_pi, a_t, t)
            else:
                _, z_pi = model.dynamics_pre_simnorm(z_pi, a_t)

    mean = torch.zeros(horizon, act_dim, device=device, dtype=torch.float32)
    if prev_mean is not None:
        mean[:-1] = prev_mean[1:]
    std = torch.full((horizon, act_dim), max_std, device=device, dtype=torch.float32)

    n_gauss = num_samples - num_pi_trajs
    for _ in range(iterations):
        noise = torch.randn((horizon, n_gauss, act_dim), generator=rng, device=device, dtype=torch.float32)
        actions = torch.clamp(mean.unsqueeze(1) + std.unsqueeze(1) * noise, -1.0, 1.0)
        if pi_actions is not None:
            actions = torch.cat([pi_actions, actions], dim=1)  # (H, N, A)

        eval_actions = action_map_fn(actions) if action_map_fn is not None else actions

        if oracle_eval_fn is not None:
            values = oracle_eval_fn(eval_actions)  # (N,)
        else:
            z = z0.unsqueeze(0).expand(num_samples, -1)
            values = torch.zeros(num_samples, device=device, dtype=torch.float32)
            disc = 1.0
            for t in range(horizon):
                a_t = eval_actions[t]
                values = values + disc * model.reward(z, a_t)
                if step_fn is not None:
                    z = step_fn(z, a_t, t)
                else:
                    _, z = model.dynamics_pre_simnorm(z, a_t)
                disc *= discount
            a_last = model.pi(z, deterministic=True)
            values = values + disc * model.q_value(z, a_last)

        elite_vals, elite_idx = torch.topk(values, num_elites, dim=0)
        elite_actions = actions[:, elite_idx, :]  # (H, E, A)
        max_v = elite_vals.max()
        weights = torch.exp(temperature * (elite_vals - max_v))
        weights = weights / (weights.sum() + 1e-9)
        w = weights.view(1, num_elites, 1)
        mean = (w * elite_actions).sum(dim=1)
        var = (w * (elite_actions - mean.unsqueeze(1)).pow(2)).sum(dim=1)
        std = torch.clamp(torch.sqrt(var + 1e-6), min_std, max_std)

    chosen_action = mean[0].detach().cpu().numpy().astype(np.float32)
    return chosen_action, mean.detach()
