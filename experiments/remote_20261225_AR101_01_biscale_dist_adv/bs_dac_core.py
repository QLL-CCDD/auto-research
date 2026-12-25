"""Core mathematical primitives and distributional critic modules for AR101-01 (BS-DAC, v3 fast FP32).

Exact same mathematics as v2 with GPU-friendly scatter_add_ & _foreach_lerp_ acceleration
(strictly torch.float32, allow_tf32=False, G12 compliant).
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def enforce_strict_fp32() -> dict[str, Any]:
    """Enforce strict float32 without TF32 acceleration (G12)."""
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    assert torch.backends.cuda.matmul.allow_tf32 is False
    assert torch.backends.cudnn.allow_tf32 is False
    return {
        "dtype": "torch.float32",
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
    }


def atomic_write_json(path: str | Path, payload: Any) -> None:
    """Atomically write UTF-8 (no BOM) JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=p.name + ".", suffix=".tmp", dir=str(p.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
            f.write("\n")
        os.replace(tmp_name, p)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def soft_update_params(target_params: list[torch.Tensor], online_params: list[torch.Tensor], tau: float) -> None:
    """Fused EMA update using torch._foreach_lerp_ (zero numerical difference vs per-tensor lerp)."""
    with torch.no_grad():
        torch._foreach_lerp_(target_params, online_params, tau)


def assert_zero_t0_leakage(
    obs_by_regime: dict[str, Any],
    atol: float = 1e-6,
    window_name: str = "t=0",
) -> dict[str, Any]:
    if len(obs_by_regime) < 2:
        raise ValueError("assert_zero_t0_leakage requires >= 2 regimes")
    names = list(obs_by_regime.keys())
    ref = np.asarray(obs_by_regime[names[0]], dtype=np.float64)
    max_diff = 0.0
    worst_pair = (names[0], names[0])
    for other in names[1:]:
        arr = np.asarray(obs_by_regime[other], dtype=np.float64)
        if arr.shape != ref.shape:
            raise AssertionError(f"[t0_leakage] shape mismatch: {names[0]}={ref.shape} vs {other}={arr.shape}")
        diff = float(np.max(np.abs(arr - ref))) if arr.size else 0.0
        if diff > max_diff:
            max_diff = diff
            worst_pair = (names[0], other)
    if max_diff > atol:
        raise AssertionError(
            f"[t0_leakage BLOCKED] {window_name} {worst_pair[0]} vs {worst_pair[1]} max_diff={max_diff:.3e} > {atol:.1e}"
        )
    return {
        "zero_t0_leakage_verified": True,
        "window": window_name,
        "max_abs_diff": max_diff,
        "atol": atol,
        "regimes": names,
    }


def assert_arm_parity(
    arm_configs: dict[str, dict[str, Any]],
    required_equal_keys: tuple[str, ...] = ("action_dim", "obs_dim", "max_steps", "action_limit", "control_hz"),
) -> dict[str, Any]:
    if len(arm_configs) < 2:
        raise ValueError("assert_arm_parity requires >= 2 arms")
    arms = list(arm_configs.keys())
    ref_name = arms[0]
    ref_cfg = arm_configs[ref_name]
    checked: dict[str, Any] = {}
    for k in required_equal_keys:
        present = [a for a in arms if k in arm_configs[a]]
        if not present:
            continue
        if len(present) != len(arms):
            raise AssertionError(f"[arm_parity BLOCKED] key '{k}' missing in some arms: {present} vs {arms}")
        ref_val = ref_cfg[k]
        for a in arms[1:]:
            v = arm_configs[a][k]
            if isinstance(ref_val, (int, float, list, tuple, np.ndarray)) and not isinstance(ref_val, bool):
                eq = bool(np.allclose(v, ref_val, atol=1e-7))
            else:
                eq = (v == ref_val)
            if not eq:
                raise AssertionError(f"[arm_parity BLOCKED] mismatch on '{k}': {ref_name}={ref_val!r} vs {a}={v!r}")
        checked[k] = ref_val
    if not checked:
        raise ValueError(f"[arm_parity BLOCKED] none of {required_equal_keys} present")
    return {"arm_parity_verified": True, "arms_checked": arms, "matched_fields": checked}


def symexp_np(u: np.ndarray) -> np.ndarray:
    return np.sign(u) * np.expm1(np.abs(u))


def make_symlog_knots(num_bins: int = 101, u_max: float = 3.5, tau_a: float = 1.0) -> np.ndarray:
    u = np.linspace(-u_max, u_max, num_bins, dtype=np.float64)
    return tau_a * symexp_np(u)


class UniformHLGaussSupport(nn.Module):
    """Standard single-support uniform HL-Gauss (Farebrother et al., ICML 2024)."""

    def __init__(self, v_min: float, v_max: float, num_bins: int = 101, sigma_ratio: float = 0.75):
        super().__init__()
        self.num_bins = int(num_bins)
        self.sigma_ratio = float(sigma_ratio)
        self.register_buffer("v_min", torch.tensor(float(v_min), dtype=torch.float32))
        self.register_buffer("v_max", torch.tensor(float(v_max), dtype=torch.float32))
        self.register_buffer("grid_unit", torch.linspace(0.0, 1.0, self.num_bins, dtype=torch.float32))
        self.register_buffer(
            "edge_unit",
            torch.linspace(
                -0.5 / (self.num_bins - 1),
                1.0 + 0.5 / (self.num_bins - 1),
                self.num_bins + 1,
                dtype=torch.float32,
            ),
        )

    @property
    def centers(self) -> torch.Tensor:
        return self.v_min + self.grid_unit * (self.v_max - self.v_min)

    @property
    def sigma(self) -> torch.Tensor:
        dz = (self.v_max - self.v_min) / float(self.num_bins - 1)
        return self.sigma_ratio * dz

    @torch.no_grad()
    def project(self, y: torch.Tensor) -> torch.Tensor:
        span = (self.v_max - self.v_min).clamp(min=1e-2)
        edges = self.v_min + self.edge_unit * span
        sigma = (self.sigma_ratio * span / float(self.num_bins - 1)).clamp(min=1e-6)
        y_clamped = y.clamp(min=self.v_min, max=self.v_max).unsqueeze(-1)
        cdf = 0.5 * (1.0 + torch.erf((edges.unsqueeze(0) - y_clamped) / (math.sqrt(2.0) * sigma)))
        probs = (cdf[:, 1:] - cdf[:, :-1]).clamp(min=0.0)
        return probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    def decode(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        return torch.sum(probs * self.centers.unsqueeze(0), dim=-1)

    def loss_from_probs(self, logits: torch.Tensor, probs_t: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(logits, dim=-1)
        return -(probs_t * log_p).sum(dim=-1).mean()

    def loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.loss_from_probs(logits, self.project(target))


class TwoHotSupport(nn.Module):
    """Exact Two-Hot barycentric projection (sigma=0) on uniform single support."""

    def __init__(self, v_min: float, v_max: float, num_bins: int = 501):
        super().__init__()
        self.num_bins = int(num_bins)
        self.register_buffer("v_min", torch.tensor(float(v_min), dtype=torch.float32))
        self.register_buffer("v_max", torch.tensor(float(v_max), dtype=torch.float32))
        self.register_buffer("centers", torch.linspace(float(v_min), float(v_max), self.num_bins, dtype=torch.float32))
        self.dz = (float(v_max) - float(v_min)) / float(self.num_bins - 1)

    @property
    def sigma(self) -> torch.Tensor:
        return torch.tensor(0.0, dtype=torch.float32, device=self.centers.device)

    @torch.no_grad()
    def project(self, y: torch.Tensor) -> torch.Tensor:
        y_c = y.clamp(min=self.v_min, max=self.v_max)
        pos = (y_c - self.v_min) / self.dz
        lo = torch.floor(pos).long().clamp(0, self.num_bins - 2)
        hi = lo + 1
        w_hi = (pos - lo.to(torch.float32)).clamp(0.0, 1.0)
        w_lo = 1.0 - w_hi
        probs = torch.zeros((y.shape[0], self.num_bins), dtype=torch.float32, device=y.device)
        probs.scatter_(1, lo.unsqueeze(1), w_lo.unsqueeze(1))
        probs.scatter_(1, hi.unsqueeze(1), w_hi.unsqueeze(1))
        return probs

    def decode(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        return torch.sum(probs * self.centers.unsqueeze(0), dim=-1)

    def loss_from_probs(self, logits: torch.Tensor, probs_t: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(logits, dim=-1)
        return -(probs_t * log_p).sum(dim=-1).mean()

    def loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.loss_from_probs(logits, self.project(target))


class DySELHLGaussSupport(UniformHLGaussSupport):
    """Dynamic Single-Support HL-Gauss (DySEL, arXiv:2607.01880)."""

    def __init__(
        self,
        v_min: float,
        v_max: float,
        num_bins: int = 101,
        sigma_ratio: float = 0.75,
        ema_rate: float = 0.02,
        margin_frac: float = 0.10,
        min_span: float = 0.5,
    ):
        super().__init__(v_min=v_min, v_max=v_max, num_bins=num_bins, sigma_ratio=sigma_ratio)
        self.ema_rate = float(ema_rate)
        self.margin_frac = float(margin_frac)
        self.min_span = float(min_span)
        self._initialized = False

    @torch.no_grad()
    def adapt_bounds(self, targets: torch.Tensor) -> None:
        if targets.numel() < 8:
            return
        t_flat = targets.detach().reshape(-1)
        lo = torch.quantile(t_flat, 0.005)
        hi = torch.quantile(t_flat, 0.995)
        span = (hi - lo).clamp(min=self.min_span)
        target_min = lo - self.margin_frac * span
        target_max = hi + self.margin_frac * span
        if not self._initialized:
            self.v_min.copy_(target_min)
            self.v_max.copy_(target_max)
            self._initialized = True
        else:
            alpha = self.ema_rate
            self.v_min.mul_(1.0 - alpha).add_(target_min, alpha=alpha)
            self.v_max.mul_(1.0 - alpha).add_(target_max, alpha=alpha)
            if (self.v_max - self.v_min).item() < self.min_span:
                mid = 0.5 * (self.v_min + self.v_max)
                self.v_min.copy_(mid - 0.5 * self.min_span)
                self.v_max.copy_(mid + 0.5 * self.min_span)


class SymlogGaussHermiteSupport(nn.Module):
    """Zero-centered symlog-knot support with boundary-contracted 5-pt GH exact mean projection."""

    def __init__(
        self,
        num_bins: int = 101,
        u_max: float = 3.5,
        tau_a: float = 1.0,
        sigma_ratio: float = 0.75,
        gh_order: int = 5,
    ):
        super().__init__()
        self.num_bins = int(num_bins)
        self.u_max = float(u_max)
        self.tau_a = float(tau_a)
        self.sigma_ratio = float(sigma_ratio)
        knots_64 = make_symlog_knots(num_bins=num_bins, u_max=u_max, tau_a=tau_a)
        x_phys, w_phys = np.polynomial.hermite.hermgauss(gh_order)
        xi_64 = math.sqrt(2.0) * x_phys
        w_64 = w_phys / math.sqrt(math.pi)
        w_64 = w_64 / np.sum(w_64)

        self.register_buffer("knots_64", torch.tensor(knots_64, dtype=torch.float64))
        self.register_buffer("centers", torch.tensor(knots_64, dtype=torch.float32))
        self.register_buffer("gh_xi_64", torch.tensor(xi_64, dtype=torch.float64))
        self.register_buffer("gh_w_64", torch.tensor(w_64, dtype=torch.float64))
        self.register_buffer("gh_xi_32", torch.tensor(xi_64, dtype=torch.float32))
        self.register_buffer("gh_w_32", torch.tensor(w_64, dtype=torch.float32))
        self.max_abs_xi = float(np.max(np.abs(xi_64)))

    @property
    def core_sigma(self) -> float:
        mid = self.num_bins // 2
        dz = float((self.centers[mid + 1] - self.centers[mid]).item())
        return self.sigma_ratio * dz

    @torch.no_grad()
    def project_64(self, y_64: torch.Tensor) -> torch.Tensor:
        z = self.knots_64
        B = z.shape[0]
        y_c = y_64.clamp(min=z[0], max=z[-1])
        idx_hi = torch.searchsorted(z, y_c, right=True).clamp(min=1, max=B - 1)
        idx_lo = idx_hi - 1
        local_dz = z[idx_hi] - z[idx_lo]
        margin = torch.minimum(y_c - z[0], z[-1] - y_c).clamp(min=0.0)
        sigma = torch.minimum(self.sigma_ratio * local_dz, margin / self.max_abs_xi)

        pts = (y_c.unsqueeze(-1) + sigma.unsqueeze(-1) * self.gh_xi_64.unsqueeze(0)).clamp(min=z[0], max=z[-1])
        N, M = pts.shape
        hi = torch.searchsorted(z, pts, right=True).clamp(min=1, max=B - 1)
        lo = hi - 1
        z_lo = z[lo]
        z_hi = z[hi]
        w_hi = ((pts - z_lo) / (z_hi - z_lo).clamp(min=1e-12)).clamp(0.0, 1.0)
        w_lo = 1.0 - w_hi
        gh_w = self.gh_w_64.unsqueeze(0).expand(N, M)
        probs = torch.zeros((N, B), dtype=torch.float64, device=z.device)
        probs.scatter_add_(1, lo, gh_w * w_lo)
        probs.scatter_add_(1, hi, gh_w * w_hi)
        return probs

    @torch.no_grad()
    def project(self, y: torch.Tensor) -> torch.Tensor:
        """Fast GPU float32 scatter_add_ with exact symmetric boundary contraction."""
        z = self.centers
        B = z.shape[0]
        y_c = y.clamp(min=z[0], max=z[-1])
        idx_hi = torch.searchsorted(z, y_c, right=True).clamp(min=1, max=B - 1)
        idx_lo = idx_hi - 1
        local_dz = z[idx_hi] - z[idx_lo]
        margin = torch.minimum(y_c - z[0], z[-1] - y_c).clamp(min=0.0)
        sigma = torch.minimum(self.sigma_ratio * local_dz, margin / self.max_abs_xi)

        pts = (y_c.unsqueeze(-1) + sigma.unsqueeze(-1) * self.gh_xi_32.unsqueeze(0)).clamp(min=z[0], max=z[-1])
        N, M = pts.shape
        hi = torch.searchsorted(z, pts, right=True).clamp(min=1, max=B - 1)
        lo = hi - 1
        z_lo = z[lo]
        z_hi = z[hi]
        w_hi = ((pts - z_lo) / (z_hi - z_lo).clamp(min=1e-12)).clamp(0.0, 1.0)
        w_lo = 1.0 - w_hi
        gh_w = self.gh_w_32.unsqueeze(0).expand(N, M)
        probs = torch.zeros((N, B), dtype=torch.float32, device=z.device)
        probs.scatter_add_(1, lo, gh_w * w_lo)
        probs.scatter_add_(1, hi, gh_w * w_hi)
        return probs

    def decode(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        return torch.sum(probs * self.centers.unsqueeze(0), dim=-1)

    def loss_from_probs(self, logits: torch.Tensor, probs_t: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(logits, dim=-1)
        return -(probs_t * log_p).sum(dim=-1).mean()

    def loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.loss_from_probs(logits, self.project(target))

    @torch.no_grad()
    def tail_gradient_probe(self, logits: torch.Tensor, tail_thresh: float = 20.0) -> dict[str, float]:
        probs = F.softmax(logits, dim=-1)
        z = self.centers.unsqueeze(0)
        a_hat = torch.sum(probs * z, dim=-1, keepdim=True)
        contrib = probs * torch.abs(z - a_hat)
        tail_mask = (torch.abs(self.centers) > tail_thresh).to(torch.float32).unsqueeze(0)
        tail_abs = (contrib * tail_mask).sum(dim=-1)
        total_abs = contrib.sum(dim=-1).clamp(min=1e-12)
        return {
            "tail_grad_weight_abs": float(tail_abs.mean().item()),
            "tail_grad_share": float((tail_abs / total_abs).mean().item()),
            "tail_prob_mass": float((probs * tail_mask).sum(dim=-1).mean().item()),
        }


def assert_mean_preservation(
    support: SymlogGaussHermiteSupport | None = None,
    y_min: float | None = None,
    y_max: float | None = None,
    n_points: int = 10001,
    atol: float = 1e-5,
) -> dict[str, Any]:
    if support is None:
        support = SymlogGaussHermiteSupport(num_bins=101, u_max=3.5, tau_a=1.0)
    z_lo = float(support.knots_64[0].item())
    z_hi = float(support.knots_64[-1].item())
    lo = z_lo * 0.999 if y_min is None else max(float(y_min), z_lo)
    hi = z_hi * 0.999 if y_max is None else min(float(y_max), z_hi)
    device = support.knots_64.device
    ys_64 = torch.linspace(lo, hi, n_points, dtype=torch.float64, device=device)
    q_64 = support.project_64(ys_64)
    mean_64 = torch.sum(q_64 * support.knots_64.unsqueeze(0), dim=-1)
    max_err_64 = float(torch.max(torch.abs(mean_64 - ys_64)).item())
    max_prob_sum_err = float(torch.max(torch.abs(q_64.sum(dim=-1) - 1.0)).item())

    ys_32 = ys_64.to(torch.float32)
    q_32 = support.project(ys_32)
    mean_32 = torch.sum(q_32 * support.centers.unsqueeze(0), dim=-1)
    max_abs_err_32 = float(torch.max(torch.abs(mean_32 - ys_32)).item())
    max_rel_err_32 = float(torch.max(torch.abs(mean_32 - ys_32) / ys_32.abs().clamp(min=1.0)).item())

    if max_err_64 > atol or max_rel_err_32 > atol or max_prob_sum_err > 1e-10:
        raise AssertionError(
            f"[mean_preservation BLOCKED] max_err_64={max_err_64:.3e}, max_rel_32={max_rel_err_32:.3e} > {atol:.1e}"
        )
    return {
        "mean_preservation_verified": True,
        "u_max": support.u_max,
        "support_bounds": [z_lo, z_hi],
        "tested_range": [lo, hi],
        "n_points": n_points,
        "max_abs_error_float64": max_err_64,
        "max_prob_sum_error": max_prob_sum_err,
        "max_abs_error_float32": max_abs_err_32,
        "max_rel_error_float32": max_rel_err_32,
        "atol": atol,
    }


def build_mlp(in_dim: int, hidden_dims: tuple[int, ...], out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(d, h))
        layers.append(nn.LayerNorm(h))
        layers.append(nn.SiLU())
        d = h
    layers.append(nn.Linear(d, out_dim))
    net = nn.Sequential(*layers)
    for m in net.modules():
        if isinstance(m, nn.Linear):
            nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
            nn.init.zeros_(m.bias)
    nn.init.orthogonal_(net[-1].weight, gain=0.01)
    nn.init.zeros_(net[-1].bias)
    return net
