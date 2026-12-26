#!/usr/bin/env python3
"""Pure-PyTorch exact TD-MPC2 WorldModel, MPPI Planner, and Online Trainer (strict FP32).

Loads official single-task `nicklashansen/tdmpc2` Hugging Face checkpoints
(both legacy `_Qs.params.0..9` format and modern dict format) with zero
`tensordict` or `torch.compile` dependency, under strict IEEE-754 float32
(`allow_tf32=False`, `set_float32_matmul_precision("highest")`).
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def enforce_strict_fp32_env(seed: int = 42) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_default_dtype(torch.float32)
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return {
        "seed": int(seed),
        "dtype": "torch.float32",
        "allow_tf32": False,
        "float32_matmul_precision": "highest",
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    }


@dataclass
class TDMPC2Config:
    obs_dim: int
    action_dim: int
    episode_length: int
    num_enc_layers: int = 2
    enc_dim: int = 256
    mlp_dim: int = 512
    latent_dim: int = 512
    num_q: int = 5
    dropout: float = 0.01
    simnorm_dim: int = 8
    num_bins: int = 101
    vmin: float = -10.0
    vmax: float = 10.0
    log_std_min: float = -10.0
    log_std_max: float = 2.0
    # Planning defaults (official TD-MPC2)
    horizon: int = 3
    iterations: int = 6
    num_samples: int = 512
    num_elites: int = 64
    num_pi_trajs: int = 24
    min_std: float = 0.05
    max_std: float = 2.0
    temperature: float = 0.5
    # Training defaults (official TD-MPC2)
    lr: float = 3e-4
    enc_lr_scale: float = 0.3
    grad_clip_norm: float = 20.0
    tau: float = 0.01
    rho: float = 0.5
    consistency_coef: float = 20.0
    reward_coef: float = 0.1
    value_coef: float = 0.1
    entropy_coef: float = 1e-4
    discount_denom: float = 5.0
    discount_min: float = 0.95
    discount_max: float = 0.995
    batch_size: int = 256

    @property
    def bin_size(self) -> float:
        return (self.vmax - self.vmin) / (self.num_bins - 1)

    @property
    def discount(self) -> float:
        frac = float(self.episode_length) / float(self.discount_denom)
        return float(min(max((frac - 1.0) / frac, self.discount_min), self.discount_max))


# ---- Math helpers (exact official TD-MPC2 math.py) ----

def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log(1.0 + torch.abs(x))


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1.0)


def two_hot(x: torch.Tensor, cfg: TDMPC2Config) -> torch.Tensor:
    if cfg.num_bins == 0:
        return x
    if cfg.num_bins == 1:
        return symlog(x)
    x_clamped = torch.clamp(symlog(x), cfg.vmin, cfg.vmax).squeeze(-1)
    bin_idx = torch.floor((x_clamped - cfg.vmin) / cfg.bin_size)
    bin_offset = ((x_clamped - cfg.vmin) / cfg.bin_size - bin_idx).unsqueeze(-1)
    soft_two_hot = torch.zeros(x_clamped.shape[0], cfg.num_bins, device=x.device, dtype=x.dtype)
    idx = bin_idx.long()
    soft_two_hot = soft_two_hot.scatter(1, idx.unsqueeze(1), 1.0 - bin_offset)
    soft_two_hot = soft_two_hot.scatter(1, (idx.unsqueeze(1) + 1) % cfg.num_bins, bin_offset)
    return soft_two_hot


def two_hot_inv(x: torch.Tensor, cfg: TDMPC2Config) -> torch.Tensor:
    if cfg.num_bins == 0:
        return x
    if cfg.num_bins == 1:
        return symexp(x)
    dreg_bins = torch.linspace(cfg.vmin, cfg.vmax, cfg.num_bins, device=x.device, dtype=x.dtype)
    probs = F.softmax(x, dim=-1)
    val = torch.sum(probs * dreg_bins, dim=-1, keepdim=True)
    return symexp(val)


def soft_ce(pred: torch.Tensor, target: torch.Tensor, cfg: TDMPC2Config) -> torch.Tensor:
    log_p = F.log_softmax(pred, dim=-1)
    t_two_hot = two_hot(target, cfg)
    return -(t_two_hot * log_p).sum(-1, keepdim=True)


def compute_log_std(x: torch.Tensor, low: torch.Tensor, dif: torch.Tensor) -> torch.Tensor:
    return low + 0.5 * dif * (torch.tanh(x) + 1.0)


def gaussian_logprob(eps: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
    residual = -0.5 * eps.pow(2) - log_std
    log_prob = residual - 0.9189385175704956
    return log_prob.sum(-1, keepdim=True)


def squash(mu: torch.Tensor, pi: torch.Tensor, log_pi: torch.Tensor):
    mu = torch.tanh(mu)
    pi = torch.tanh(pi)
    squashed_pi = torch.log(F.relu(1.0 - pi.pow(2)) + 1e-6)
    log_pi = log_pi - squashed_pi.sum(-1, keepdim=True)
    return mu, pi, log_pi


def gumbel_softmax_sample(p: torch.Tensor, temperature: float = 1.0, dim: int = 0) -> torch.Tensor:
    logits = p.clamp_min(1e-12).log()
    gumbels = -torch.empty_like(logits).exponential_().log()
    y_soft = ((logits + gumbels) / temperature).softmax(dim)
    return y_soft.argmax(-1)


# ---- Layers ----

class SimNorm(nn.Module):
    def __init__(self, simnorm_dim: int = 8):
        super().__init__()
        self.dim = int(simnorm_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shp = x.shape
        x = x.view(*shp[:-1], -1, self.dim)
        x = F.softmax(x, dim=-1)
        return x.view(*shp)


class NormedLinear(nn.Linear):
    def __init__(self, in_features: int, out_features: int, dropout: float = 0.0, act: nn.Module | None = None):
        super().__init__(in_features, out_features)
        self.ln = nn.LayerNorm(out_features)
        self.act = act if act is not None else nn.Mish(inplace=False)
        self.dropout = nn.Dropout(dropout, inplace=False) if dropout else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = super().forward(x)
        if self.dropout is not None:
            x = self.dropout(x)
        return self.act(self.ln(x))


def build_mlp(in_dim: int, mlp_dims: list[int], out_dim: int, act: nn.Module | None = None, dropout: float = 0.0) -> nn.Sequential:
    dims = [in_dim] + list(mlp_dims) + [out_dim]
    mods: list[nn.Module] = []
    for i in range(len(dims) - 2):
        mods.append(NormedLinear(dims[i], dims[i + 1], dropout=dropout * (i == 0)))
    if act is not None:
        mods.append(NormedLinear(dims[-2], dims[-1], act=act))
    else:
        mods.append(nn.Linear(dims[-2], dims[-1]))
    return nn.Sequential(*mods)


def weight_init(m: nn.Module) -> None:
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)


class QEnsemble(nn.Module):
    """Exact pure-PyTorch 5-member Q-ensemble matching official TD-MPC2 (vectorized FP32)."""

    def __init__(self, num_q: int, in_dim: int, mlp_dim: int, out_dim: int, dropout: float = 0.01):
        super().__init__()
        self.num_q = int(num_q)
        self.dropout_p = float(dropout)
        self.qs = nn.ModuleList([
            build_mlp(in_dim, [mlp_dim, mlp_dim], out_dim, act=None, dropout=dropout)
            for _ in range(self.num_q)
        ])

    def forward(self, za: torch.Tensor) -> torch.Tensor:
        # Vectorized batched FP32 execution across all Q heads -> (num_q, ..., out_dim)
        orig_shape = za.shape[:-1]
        x_flat = za.reshape(-1, za.shape[-1])  # (N, D_in)
        w0 = torch.stack([q[0].weight for q in self.qs], dim=0)  # (Q, H, D_in)
        b0 = torch.stack([q[0].bias for q in self.qs], dim=0).unsqueeze(1)  # (Q, 1, H)
        ln0_w = torch.stack([q[0].ln.weight for q in self.qs], dim=0).unsqueeze(1)
        ln0_b = torch.stack([q[0].ln.bias for q in self.qs], dim=0).unsqueeze(1)

        # (Q, N, H)
        h = torch.matmul(x_flat.unsqueeze(0), w0.transpose(-1, -2)) + b0
        if self.training and self.dropout_p > 0.0:
            h = F.dropout(h, p=self.dropout_p, training=True)
        h = F.layer_norm(h, (h.shape[-1],)) * ln0_w + ln0_b
        h = F.mish(h)

        w1 = torch.stack([q[1].weight for q in self.qs], dim=0)
        b1 = torch.stack([q[1].bias for q in self.qs], dim=0).unsqueeze(1)
        ln1_w = torch.stack([q[1].ln.weight for q in self.qs], dim=0).unsqueeze(1)
        ln1_b = torch.stack([q[1].ln.bias for q in self.qs], dim=0).unsqueeze(1)
        h = torch.bmm(h, w1.transpose(-1, -2)) + b1
        h = F.layer_norm(h, (h.shape[-1],)) * ln1_w + ln1_b
        h = F.mish(h)

        w2 = torch.stack([q[2].weight for q in self.qs], dim=0)
        b2 = torch.stack([q[2].bias for q in self.qs], dim=0).unsqueeze(1)
        out = torch.bmm(h, w2.transpose(-1, -2)) + b2
        return out.reshape(self.num_q, *orig_shape, out.shape[-1])


class RunningScale:
    def __init__(self, tau: float = 0.01, device: torch.device | str = "cuda"):
        self.tau = float(tau)
        self._value = torch.ones(1, dtype=torch.float32, device=device)
        self._percentiles = torch.tensor([5.0, 95.0], dtype=torch.float32, device=device)

    @property
    def value(self) -> float:
        return float(self._value.item())

    def _positions(self, x_shape: int) -> torch.Tensor:
        positions = self._percentiles * (x_shape - 1) / 100.0
        floored = torch.floor(positions)
        ceiled = floored + 1.0
        ceiled = torch.where(ceiled > x_shape - 1, x_shape - 1, ceiled)
        weight_ceiled = positions - floored
        weight_floored = 1.0 - weight_ceiled
        return floored.long(), ceiled.long(), weight_floored.unsqueeze(1), weight_ceiled.unsqueeze(1)

    def _percentile(self, x: torch.Tensor) -> torch.Tensor:
        x_dtype, x_shape = x.dtype, x.shape
        x = x.view(x.shape[0], -1)
        in_sorted, _ = torch.sort(x, dim=0)
        floored, ceiled, weight_floored, weight_ceiled = self._positions(x.shape[0])
        d0 = in_sorted[floored] * weight_floored
        d1 = in_sorted[ceiled] * weight_ceiled
        return (d0 + d1).view(-1, *x_shape[1:]).to(x_dtype)

    def update(self, x: torch.Tensor) -> None:
        percentiles = self._percentile(x.detach())
        value = torch.clamp(percentiles[1] - percentiles[0], min=1.0)
        self._value.data.lerp_(value.reshape_as(self._value), self.tau)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x / self._value


class TDMPC2WorldModel(nn.Module):
    def __init__(self, cfg: TDMPC2Config):
        super().__init__()
        self.cfg = cfg
        enc_hidden = max(cfg.num_enc_layers - 1, 1) * [cfg.enc_dim]
        self._encoder = nn.ModuleDict({
            "state": build_mlp(cfg.obs_dim, enc_hidden, cfg.latent_dim, act=SimNorm(cfg.simnorm_dim))
        })
        self._dynamics = build_mlp(
            cfg.latent_dim + cfg.action_dim, [cfg.mlp_dim, cfg.mlp_dim], cfg.latent_dim, act=SimNorm(cfg.simnorm_dim)
        )
        self._reward = build_mlp(
            cfg.latent_dim + cfg.action_dim, [cfg.mlp_dim, cfg.mlp_dim], max(cfg.num_bins, 1), act=None
        )
        self._pi = build_mlp(
            cfg.latent_dim, [cfg.mlp_dim, cfg.mlp_dim], 2 * cfg.action_dim, act=None
        )
        self._Qs = QEnsemble(cfg.num_q, cfg.latent_dim + cfg.action_dim, cfg.mlp_dim, max(cfg.num_bins, 1), dropout=cfg.dropout)
        self.apply(weight_init)
        nn.init.zeros_(self._reward[-1].weight)
        for q in self._Qs.qs:
            nn.init.zeros_(q[-1].weight)

        self._target_Qs = copy.deepcopy(self._Qs)
        for p in self._target_Qs.parameters():
            p.requires_grad_(False)
        self._target_Qs.eval()

        self.register_buffer("log_std_min", torch.tensor(float(cfg.log_std_min), dtype=torch.float32))
        self.register_buffer("log_std_dif", torch.tensor(float(cfg.log_std_max - cfg.log_std_min), dtype=torch.float32))

    def train(self, mode: bool = True):
        super().train(mode)
        self._target_Qs.eval()
        return self

    def soft_update_target_Q(self) -> None:
        with torch.no_grad():
            for p_t, p in zip(self._target_Qs.parameters(), self._Qs.parameters()):
                p_t.data.lerp_(p.data, self.cfg.tau)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self._encoder["state"](obs)

    def next(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self._dynamics(torch.cat([z, a], dim=-1))

    def reward_logits(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self._reward(torch.cat([z, a], dim=-1))

    def reward_scalar(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return two_hot_inv(self.reward_logits(z, a), self.cfg)

    def pi(self, z: torch.Tensor, deterministic: bool = False):
        mean, log_std = self._pi(z).chunk(2, dim=-1)
        log_std = compute_log_std(log_std, self.log_std_min, self.log_std_dif)
        eps = torch.zeros_like(mean) if deterministic else torch.randn_like(mean)
        log_prob = gaussian_logprob(eps, log_std)
        scaled_log_prob = log_prob * float(eps.shape[-1])
        action = mean + eps * log_std.exp()
        mean_sq, action_sq, log_prob_sq = squash(mean, action, log_prob)
        entropy_scale = scaled_log_prob / (log_prob_sq + 1e-8)
        info = {
            "mean": mean_sq,
            "log_std": log_std,
            "entropy": -log_prob_sq,
            "scaled_entropy": -log_prob_sq * entropy_scale,
        }
        return (mean_sq if deterministic else action_sq), info

    def Q(self, z: torch.Tensor, a: torch.Tensor, return_type: str = "avg", target: bool = False) -> torch.Tensor:
        za = torch.cat([z, a], dim=-1)
        qnet = self._target_Qs if target else self._Qs
        out = qnet(za)  # (num_q, ..., num_bins)
        if return_type == "all":
            return out
        if return_type == "all_scalars":
            return two_hot_inv(out, self.cfg)
        if return_type == "mean_all":
            return two_hot_inv(out, self.cfg).mean(dim=0)
        qidx = torch.randperm(self.cfg.num_q, device=out.device)[:2]
        q_vals = two_hot_inv(out[qidx], self.cfg)
        if return_type == "min":
            return q_vals.min(dim=0).values
        return q_vals.mean(dim=0)

    def load_official_checkpoint(self, path: str | Path, device: torch.device | str = "cpu") -> dict[str, Any]:
        ckpt = torch.load(str(path), map_location=device, weights_only=False)
        sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        meta = ckpt.get("metadata", {}) if isinstance(ckpt, dict) else {}

        # If saved by this pure-PyTorch class directly:
        if "_Qs.qs.0.0.weight" in sd:
            self.load_state_dict(sd, strict=True)
            return meta

        # Map official TD-MPC2 keys
        mapped: dict[str, torch.Tensor] = {}
        for k, v in sd.items():
            if k.startswith(("_encoder.", "_dynamics.", "_reward.", "_pi.")):
                mapped[k] = v.float()

        # Legacy format: _Qs.params.0..9 and _target_Qs.params.0..9
        # New format: _Qs.params.0.weight etc.
        def _load_q_ensemble(prefix_src: str, prefix_dst: str):
            if f"{prefix_src}0" in sd:
                # 0: 0.weight, 1: 0.bias, 2: 0.ln.weight, 3: 0.ln.bias
                # 4: 1.weight, 5: 1.bias, 6: 1.ln.weight, 7: 1.ln.bias
                # 8: 2.weight, 9: 2.bias
                suffixes = [
                    "0.weight", "0.bias", "0.ln.weight", "0.ln.bias",
                    "1.weight", "1.bias", "1.ln.weight", "1.ln.bias",
                    "2.weight", "2.bias",
                ]
                for idx, suf in enumerate(suffixes):
                    t = sd[f"{prefix_src}{idx}"].float()
                    assert t.shape[0] == self.cfg.num_q, f"Expected {self.cfg.num_q} Qs, got {t.shape}"
                    for q_i in range(self.cfg.num_q):
                        mapped[f"{prefix_dst}.qs.{q_i}.{suf}"] = t[q_i].clone()
            elif f"{prefix_src}0.weight" in sd:
                suffixes = [
                    "0.weight", "0.bias", "0.ln.weight", "0.ln.bias",
                    "1.weight", "1.bias", "1.ln.weight", "1.ln.bias",
                    "2.weight", "2.bias",
                ]
                for suf in suffixes:
                    t = sd[f"{prefix_src}{suf}"].float()
                    for q_i in range(self.cfg.num_q):
                        mapped[f"{prefix_dst}.qs.{q_i}.{suf}"] = t[q_i].clone()
            else:
                raise KeyError(f"Unrecognized Q checkpoint keys for prefix {prefix_src}")

        _load_q_ensemble("_Qs.params.", "_Qs")
        if "_target_Qs.params.0" in sd or "_target_Qs.params.0.weight" in sd:
            _load_q_ensemble("_target_Qs.params.", "_target_Qs")
        elif "_target_Qs_params.0.weight" in sd:
            _load_q_ensemble("_target_Qs_params.", "_target_Qs")
        else:
            _load_q_ensemble("_Qs.params.", "_target_Qs")

        mapped["log_std_min"] = self.log_std_min.clone()
        mapped["log_std_dif"] = self.log_std_dif.clone()
        missing, unexpected = self.load_state_dict(mapped, strict=True)
        assert not missing and not unexpected, f"missing={missing}, unexpected={unexpected}"
        self.eval()
        return meta


class TDMPC2Agent:
    """Strict FP32 TD-MPC2 agent for planning and online training."""

    def __init__(self, cfg: TDMPC2Config, device: torch.device | str = "cuda"):
        self.cfg = cfg
        self.device = torch.device(device)
        self.model = TDMPC2WorldModel(cfg).to(self.device)
        self.model.eval()
        self.discount = cfg.discount
        self._prev_mean = torch.zeros(cfg.horizon, cfg.action_dim, dtype=torch.float32, device=self.device)
        self.scale = RunningScale(tau=cfg.tau, device=self.device)
        self._init_optimizers()

    def _init_optimizers(self) -> None:
        self.optim = torch.optim.Adam([
            {"params": self.model._encoder.parameters(), "lr": self.cfg.lr * self.cfg.enc_lr_scale},
            {"params": self.model._dynamics.parameters()},
            {"params": self.model._reward.parameters()},
            {"params": self.model._Qs.parameters()},
        ], lr=self.cfg.lr)
        self.pi_optim = torch.optim.Adam(self.model._pi.parameters(), lr=self.cfg.lr, eps=1e-5)

    def load(self, path: str | Path) -> dict[str, Any]:
        meta = self.model.load_official_checkpoint(path, device=self.device)
        self.model.to(self.device).eval()
        self._init_optimizers()
        return meta

    def save(self, path: str | Path, metadata: dict[str, Any] | None = None) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": self.model.state_dict(), "metadata": metadata or {}}, str(path))

    @torch.no_grad()
    def _estimate_value(self, z: torch.Tensor, actions: torch.Tensor, use_terminal_q: bool = True) -> torch.Tensor:
        G = torch.zeros(actions.shape[1], 1, dtype=torch.float32, device=z.device)
        discount = 1.0
        for t in range(actions.shape[0]):
            reward = self.model.reward_scalar(z, actions[t])
            z = self.model.next(z, actions[t])
            G = G + discount * reward
            discount *= self.discount
        if use_terminal_q:
            a_term, _ = self.model.pi(z)
            q_term = self.model.Q(z, a_term, return_type="avg")
            G = G + discount * q_term
        return G

    @torch.no_grad()
    def act(
        self,
        obs: np.ndarray | torch.Tensor,
        t0: bool = False,
        eval_mode: bool = True,
        mpc: bool = True,
        horizon: int | None = None,
        use_terminal_q: bool = True,
        num_samples: int | None = None,
        iterations: int | None = None,
        num_elites: int | None = None,
        num_pi_trajs: int | None = None,
    ) -> np.ndarray:
        self.model.eval()
        H = int(horizon if horizon is not None else self.cfg.horizon)
        if not isinstance(obs, torch.Tensor):
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        else:
            obs_t = obs.to(self.device, dtype=torch.float32).unsqueeze(0)
        z0 = self.model.encode(obs_t)

        if not mpc:
            a, info = self.model.pi(z0, deterministic=eval_mode)
            return a[0].clamp(-1.0, 1.0).cpu().numpy()

        # Policy prior proposals
        num_samples = int(num_samples if num_samples is not None else self.cfg.num_samples)
        iterations = int(iterations if iterations is not None else self.cfg.iterations)
        num_elites = int(num_elites if num_elites is not None else min(self.cfg.num_elites, max(4, num_samples // 4)))
        num_pi = int(num_pi_trajs if num_pi_trajs is not None else min(self.cfg.num_pi_trajs, num_samples // 4))
        if num_pi > 0:
            pi_actions = torch.empty(H, num_pi, self.cfg.action_dim, dtype=torch.float32, device=self.device)
            _z = z0.repeat(num_pi, 1)
            for t in range(H - 1):
                pi_actions[t], _ = self.model.pi(_z)
                _z = self.model.next(_z, pi_actions[t])
            pi_actions[-1], _ = self.model.pi(_z)

        z = z0.repeat(num_samples, 1)
        mean = torch.zeros(H, self.cfg.action_dim, dtype=torch.float32, device=self.device)
        std = torch.full((H, self.cfg.action_dim), self.cfg.max_std, dtype=torch.float32, device=self.device)
        if not t0 and self._prev_mean.shape[0] == H:
            mean[:-1] = self._prev_mean[1:]
        actions = torch.empty(H, num_samples, self.cfg.action_dim, dtype=torch.float32, device=self.device)
        if num_pi > 0:
            actions[:, :num_pi] = pi_actions

        for _ in range(iterations):
            r = torch.randn(H, num_samples - num_pi, self.cfg.action_dim, dtype=torch.float32, device=self.device)
            actions_sample = (mean.unsqueeze(1) + std.unsqueeze(1) * r).clamp(-1.0, 1.0)
            actions[:, num_pi:] = actions_sample

            value = self._estimate_value(z, actions, use_terminal_q=use_terminal_q).nan_to_num(0.0)
            elite_idxs = torch.topk(value.squeeze(1), num_elites, dim=0).indices
            elite_value = value[elite_idxs]
            elite_actions = actions[:, elite_idxs]

            max_val = elite_value.max(dim=0).values
            score = torch.exp(self.cfg.temperature * (elite_value - max_val))
            score = score / (score.sum(dim=0) + 1e-9)
            mean = (score.unsqueeze(0) * elite_actions).sum(dim=1) / (score.sum(dim=0) + 1e-9)
            std = ((score.unsqueeze(0) * (elite_actions - mean.unsqueeze(1)).pow(2)).sum(dim=1) / (score.sum(dim=0) + 1e-9)).sqrt()
            std = std.clamp(self.cfg.min_std, self.cfg.max_std)

        rand_idx = gumbel_softmax_sample(score.squeeze(1))
        chosen = elite_actions[:, rand_idx]
        a = chosen[0]
        if not eval_mode:
            a = a + std[0] * torch.randn(self.cfg.action_dim, dtype=torch.float32, device=self.device)
        if self._prev_mean.shape[0] != H:
            self._prev_mean = mean.detach().clone()
        else:
            self._prev_mean.copy_(mean)
        return a.clamp(-1.0, 1.0).cpu().numpy()

    def update(self, obs: torch.Tensor, action: torch.Tensor, reward: torch.Tensor) -> dict[str, float]:
        """One TD-MPC2 update on sequence batch: obs (H+1, B, D), action (H, B, A), reward (H, B, 1)."""
        self.model.train()
        H = action.shape[0]
        with torch.no_grad():
            next_z = self.model.encode(obs[1:])
            next_a, _ = self.model.pi(next_z)
            next_q = self.model.Q(next_z, next_a, return_type="min", target=True)
            td_targets = reward + self.discount * next_q

        zs = torch.empty(H + 1, obs.shape[1], self.cfg.latent_dim, dtype=torch.float32, device=self.device)
        z = self.model.encode(obs[0])
        zs[0] = z
        consistency_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        for t in range(H):
            z = self.model.next(z, action[t])
            consistency_loss = consistency_loss + F.mse_loss(z, next_z[t]) * (self.cfg.rho ** t)
            zs[t + 1] = z

        _zs = zs[:-1]
        qs = self.model.Q(_zs, action, return_type="all")  # (num_q, H, B, num_bins)
        rew_preds = self.model.reward_logits(_zs, action)  # (H, B, num_bins)

        reward_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        value_loss = torch.zeros((), dtype=torch.float32, device=self.device)
        for t in range(H):
            w_t = self.cfg.rho ** t
            reward_loss = reward_loss + soft_ce(rew_preds[t], reward[t], self.cfg).mean() * w_t
            for q_i in range(self.cfg.num_q):
                value_loss = value_loss + soft_ce(qs[q_i, t], td_targets[t], self.cfg).mean() * w_t

        consistency_loss = consistency_loss / H
        reward_loss = reward_loss / H
        value_loss = value_loss / (H * self.cfg.num_q)
        total_loss = (
            self.cfg.consistency_coef * consistency_loss
            + self.cfg.reward_coef * reward_loss
            + self.cfg.value_coef * value_loss
        )

        self.optim.zero_grad(set_to_none=True)
        total_loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip_norm)
        self.optim.step()

        # Policy update (freeze Q grads while computing pi loss)
        for p in self.model._Qs.parameters():
            p.requires_grad_(False)
        zs_det = zs.detach()
        pi_act, pi_info = self.model.pi(zs_det)
        q_pi = self.model.Q(zs_det, pi_act, return_type="avg")
        self.scale.update(q_pi[0])
        q_pi_scaled = self.scale(q_pi)
        rho_pow = torch.pow(
            torch.tensor(self.cfg.rho, dtype=torch.float32, device=self.device),
            torch.arange(H + 1, dtype=torch.float32, device=self.device),
        )
        pi_loss = (-(self.cfg.entropy_coef * pi_info["scaled_entropy"] + q_pi_scaled).mean(dim=(1, 2)) * rho_pow).mean()
        self.pi_optim.zero_grad(set_to_none=True)
        pi_loss.backward()
        pi_grad_norm = torch.nn.utils.clip_grad_norm_(self.model._pi.parameters(), self.cfg.grad_clip_norm)
        self.pi_optim.step()
        for p in self.model._Qs.parameters():
            p.requires_grad_(True)

        self.model.soft_update_target_Q()
        self.model.eval()
        return {
            "consistency_loss": float(consistency_loss.item()),
            "reward_loss": float(reward_loss.item()),
            "value_loss": float(value_loss.item()),
            "total_loss": float(total_loss.item()),
            "pi_loss": float(pi_loss.item()),
            "grad_norm": float(grad_norm.item()),
            "pi_grad_norm": float(pi_grad_norm.item()),
        }


class SequenceReplayBuffer:
    """Episode-aware ring buffer sampling contiguous H-step subsequences without cross-episode bleed."""

    def __init__(self, capacity_episodes: int, episode_length: int, obs_dim: int, action_dim: int):
        self.capacity = int(capacity_episodes)
        self.ep_len = int(episode_length)
        self.obs = np.zeros((self.capacity, self.ep_len + 1, obs_dim), dtype=np.float32)
        self.act = np.zeros((self.capacity, self.ep_len, action_dim), dtype=np.float32)
        self.rew = np.zeros((self.capacity, self.ep_len, 1), dtype=np.float32)
        self.lengths = np.zeros(self.capacity, dtype=np.int32)
        self.ptr = 0
        self.size = 0

    def add_episode(self, obs_seq: np.ndarray, act_seq: np.ndarray, rew_seq: np.ndarray) -> None:
        T = int(len(act_seq))
        assert T > 0 and len(obs_seq) == T + 1
        T = min(T, self.ep_len)
        self.obs[self.ptr, : T + 1] = obs_seq[: T + 1]
        self.act[self.ptr, :T] = act_seq[:T]
        self.rew[self.ptr, :T, 0] = rew_seq[:T]
        self.lengths[self.ptr] = T
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, horizon: int, device: torch.device, rng: np.random.Generator):
        valid = np.where(self.lengths[: self.size] >= horizon)[0]
        ep_idxs = rng.choice(valid, size=batch_size, replace=True)
        max_starts = self.lengths[ep_idxs] - horizon + 1
        starts = (rng.random(batch_size) * max_starts).astype(np.int32)

        t_obs = starts[:, None] + np.arange(horizon + 1, dtype=np.int32)[None, :]
        t_act = starts[:, None] + np.arange(horizon, dtype=np.int32)[None, :]
        obs_b = np.transpose(self.obs[ep_idxs[:, None], t_obs], (1, 0, 2))
        act_b = np.transpose(self.act[ep_idxs[:, None], t_act], (1, 0, 2))
        rew_b = np.transpose(self.rew[ep_idxs[:, None], t_act], (1, 0, 2))

        return (
            torch.from_numpy(np.ascontiguousarray(obs_b)).to(device),
            torch.from_numpy(np.ascontiguousarray(act_b)).to(device),
            torch.from_numpy(np.ascontiguousarray(rew_b)).to(device),
        )
