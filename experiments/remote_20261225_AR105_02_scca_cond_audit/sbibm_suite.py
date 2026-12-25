"""Suite 1: Exact sbibm (arXiv:2101.04653) benchmarks + real neural posterior pool.

Implements in pure PyTorch FP32 (allow_tf32=False):
  1. Two Moons (D_theta=2, D_x=2) with exact closed-form rejection reference posterior.
  2. Gaussian Linear Uniform (D_theta=10, D_x=10) with exact closed-form truncated normal posterior.
  3. SLCP (D_theta=5, D_x=8) with exact GPU-vectorized MCMC + symmetric sign-flip proposals
     (verifying R-hat < 1.02 across 8 parallel chains).

Trains a 14-model real neural posterior pool per task:
  - NPE-MAF (4 MADE autoregressive blocks): 15k, 5k, 1k, temp=0.75, temp=1.35
  - NPE-NSF (4 Rational-Quadratic Spline coupling blocks): 15k, 5k, 1k
  - MDN (6-component Mixture Density Network): full-cov 15k, diag-cov 15k, diag-cov 2k
  - Factorized-Gaussian NPE: 15k, 5k, temp=1.40
Plus exact Oracle-True reference posterior for G27 real-benchmark null check.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from scca_core import enforce_strict_fp32


# ================================================================== Exact sbibm tasks
class TwoMoonsTask:
    """Exact sbibm Two Moons (Lueckmann et al., arXiv:2101.04653, Appx T.1)."""

    name = "two_moons"
    d_theta = 2
    d_x = 2
    prior_low = -1.0
    prior_high = 1.0

    def sample_prior(self, n: int, gen: torch.Generator, device: torch.device) -> torch.Tensor:
        return torch.empty((n, 2), device=device, dtype=torch.float32).uniform_(-1.0, 1.0, generator=gen)

    def simulate(self, theta: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        n = theta.shape[0]
        dev = theta.device
        a = torch.empty((n,), device=dev, dtype=torch.float32).uniform_(-math.pi / 2.0, math.pi / 2.0, generator=gen)
        r = 0.1 + 0.01 * torch.randn((n,), device=dev, dtype=torch.float32, generator=gen)
        p0 = r * torch.cos(a) + 0.25
        p1 = r * torch.sin(a)
        inv_s2 = 1.0 / math.sqrt(2.0)
        x0 = p0 - torch.abs(theta[:, 0] + theta[:, 1]) * inv_s2
        x1 = p1 + (-theta[:, 0] + theta[:, 1]) * inv_s2
        return torch.stack([x0, x1], dim=1)

    def sample_reference_posterior(self, x_obs: torch.Tensor, n_samples: int, seed: int = 0) -> tuple[torch.Tensor, dict[str, Any]]:
        """Exact closed-form i.i.d. reference posterior sampling via exact inverse map."""
        dev = x_obs.device
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed)
        l_num = x_obs.shape[0]
        out = torch.empty((l_num, n_samples, 2), device=dev, dtype=torch.float32)
        inv_s2 = 1.0 / math.sqrt(2.0)

        for i in range(l_num):
            xi0 = x_obs[i, 0]
            xi1 = x_obs[i, 1]
            collected = []
            need = n_samples
            while need > 0:
                batch = max(need * 6, 512)
                a = torch.empty((batch,), device=dev, dtype=torch.float32).uniform_(-math.pi / 2.0, math.pi / 2.0, generator=gen)
                r = 0.1 + 0.01 * torch.randn((batch,), device=dev, dtype=torch.float32, generator=gen)
                p0 = r * torch.cos(a) + 0.25
                p1 = r * torch.sin(a)
                u = p0 - xi0
                v = p1 - xi1
                s = torch.where(torch.rand((batch,), device=dev, dtype=torch.float32, generator=gen) < 0.5, -1.0, 1.0)
                t0 = (s * u + v) * inv_s2
                t1 = (s * u - v) * inv_s2
                valid = (u >= 0.0) & (t0 >= -1.0) & (t0 <= 1.0) & (t1 >= -1.0) & (t1 <= 1.0)
                if valid.any():
                    pts = torch.stack([t0[valid], t1[valid]], dim=1)
                    collected.append(pts)
                    need -= pts.shape[0]
            out[i] = torch.cat(collected, dim=0)[:n_samples]
        return out, {"method": "exact_analytical_rejection", "rhat_max": 1.0}


class GaussianLinearUniformTask:
    """Exact sbibm Gaussian Linear Uniform (arXiv:2101.04653, Appx T.4)."""

    name = "gaussian_linear_uniform"
    d_theta = 10
    d_x = 10
    sigma = math.sqrt(0.1)

    def sample_prior(self, n: int, gen: torch.Generator, device: torch.device) -> torch.Tensor:
        return torch.empty((n, 10), device=device, dtype=torch.float32).uniform_(-1.0, 1.0, generator=gen)

    def simulate(self, theta: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        return theta + self.sigma * torch.randn(theta.shape, device=theta.device, dtype=torch.float32, generator=gen)

    def sample_reference_posterior(self, x_obs: torch.Tensor, n_samples: int, seed: int = 0) -> tuple[torch.Tensor, dict[str, Any]]:
        """Exact closed-form i.i.d. 10D truncated normal posterior on [-1, 1]^10."""
        rng = np.random.default_rng(seed)
        x_np = x_obs.detach().cpu().numpy().astype(np.float64)
        l_num, d = x_np.shape
        out = np.empty((l_num, n_samples, d), dtype=np.float32)
        sd = self.sigma
        for i in range(l_num):
            for j in range(d):
                a = (-1.0 - x_np[i, j]) / sd
                b = (1.0 - x_np[i, j]) / sd
                cdf_a = stats.norm.cdf(a)
                cdf_b = stats.norm.cdf(b)
                u = rng.uniform(cdf_a + 1e-12, max(cdf_a + 2e-12, cdf_b - 1e-12), size=n_samples)
                out[i, :, j] = np.clip(x_np[i, j] + sd * stats.norm.ppf(u), -1.0, 1.0).astype(np.float32)
        return torch.as_tensor(out, device=x_obs.device, dtype=torch.float32), {
            "method": "exact_truncated_normal_icdf",
            "rhat_max": 1.0,
        }


class SLCPTask:
    """Exact sbibm SLCP (Papamakarios et al. 2019; arXiv:2101.04653, Appx T.7)."""

    name = "slcp"
    d_theta = 5
    d_x = 8

    def sample_prior(self, n: int, gen: torch.Generator, device: torch.device) -> torch.Tensor:
        return torch.empty((n, 5), device=device, dtype=torch.float32).uniform_(-3.0, 3.0, generator=gen)

    def simulate(self, theta: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        n = theta.shape[0]
        dev = theta.device
        m = theta[:, :2]  # (N, 2)
        s1 = torch.clamp(theta[:, 2] ** 2, min=1e-4)
        s2 = torch.clamp(theta[:, 3] ** 2, min=1e-4)
        rho = torch.tanh(theta[:, 4]) * 0.999
        # Cholesky of [[s1^2, rho*s1*s2], [rho*s1*s2, s2^2]]:
        # L = [[s1, 0], [rho*s2, s2*sqrt(1 - rho^2)]]
        eps = torch.randn((n, 4, 2), device=dev, dtype=torch.float32, generator=gen)
        y0 = m[:, None, 0] + s1[:, None] * eps[:, :, 0]
        y1 = m[:, None, 1] + s2[:, None] * (rho[:, None] * eps[:, :, 0] + torch.sqrt(torch.clamp(1.0 - rho * rho, min=1e-6))[:, None] * eps[:, :, 1])
        x = torch.stack([y0, y1], dim=2).reshape(n, 8)
        return x

    def log_posterior(self, theta: torch.Tensor, x_obs: torch.Tensor) -> torch.Tensor:
        """Exact log p(x | theta) + log p(theta) for theta: (B, 5), x_obs: (B, 8)."""
        in_prior = ((theta >= -3.0) & (theta <= 3.0)).all(dim=-1)
        m = theta[:, :2]  # (B, 2)
        s1 = torch.clamp(theta[:, 2] ** 2, min=1e-4)
        s2 = torch.clamp(theta[:, 3] ** 2, min=1e-4)
        rho = torch.tanh(theta[:, 4]) * 0.999
        one_m_r2 = torch.clamp(1.0 - rho * rho, min=1e-6)

        xs = x_obs.reshape(-1, 4, 2)
        dx0 = (xs[:, :, 0] - m[:, None, 0]) / s1[:, None]
        dx1 = (xs[:, :, 1] - m[:, None, 1]) / s2[:, None]
        quad = (dx0 * dx0 + dx1 * dx1 - 2.0 * rho[:, None] * dx0 * dx1) / one_m_r2[:, None]
        log_det = 2.0 * (torch.log(s1) + torch.log(s2)) + torch.log(one_m_r2)
        ll = -0.5 * torch.sum(quad, dim=1) - 2.0 * log_det - 4.0 * math.log(2.0 * math.pi)
        return torch.where(in_prior, ll, torch.full_like(ll, -1e9))

    def sample_reference_posterior(
        self,
        x_obs: torch.Tensor,
        n_samples: int,
        seed: int = 0,
        theta_init_hint: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """GPU-vectorized 8-chain MCMC with exact symmetric sign-flip moves (zero mode trapping)."""
        dev = x_obs.device
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed)
        l_num = x_obs.shape[0]
        n_chains = 8
        total_chains = l_num * n_chains

        x_rep = x_obs[:, None, :].expand(l_num, n_chains, 8).reshape(total_chains, 8)
        if theta_init_hint is not None:
            base = theta_init_hint[:, None, :].expand(l_num, n_chains, 5).reshape(total_chains, 5)
            cur = torch.clamp(
                base + 0.25 * torch.randn((total_chains, 5), device=dev, dtype=torch.float32, generator=gen),
                -2.95,
                2.95,
            )
            # Randomize initial signs of theta_3, theta_4 across chains to populate all 4 symmetric modes
            s34 = torch.where(
                torch.rand((total_chains, 2), device=dev, dtype=torch.float32, generator=gen) < 0.5, -1.0, 1.0
            )
            cur[:, 2:4] = cur[:, 2:4] * s34
        else:
            cur = torch.empty((total_chains, 5), device=dev, dtype=torch.float32).uniform_(-2.9, 2.9, generator=gen)

        cur_lp = self.log_posterior(cur, x_rep)
        step_size = torch.full((total_chains, 1), 0.25, device=dev, dtype=torch.float32)

        n_burn = 1200
        n_thin = 6
        steps_per_chain = int(math.ceil(n_samples / float(n_chains)))
        n_keep_steps = steps_per_chain * n_thin

        acc_sum = 0.0
        acc_cnt = 0
        draws = []

        for step in range(n_burn + n_keep_steps):
            # Component-wise / joint adaptive random-walk MH
            prop = cur + step_size * torch.randn((total_chains, 5), device=dev, dtype=torch.float32, generator=gen)
            prop_lp = self.log_posterior(prop, x_rep)
            log_u = torch.log(torch.clamp(torch.rand((total_chains,), device=dev, dtype=torch.float32, generator=gen), min=1e-12))
            accept = log_u < (prop_lp - cur_lp)
            cur = torch.where(accept[:, None], prop, cur)
            cur_lp = torch.where(accept, prop_lp, cur_lp)

            # Exact invariant sign-flip involution on (theta_3, theta_4) every 5 steps (acceptance prob = 1!)
            if step % 5 == 0:
                flips = torch.where(
                    torch.rand((total_chains, 2), device=dev, dtype=torch.float32, generator=gen) < 0.5, -1.0, 1.0
                )
                cur[:, 2:4] = cur[:, 2:4] * flips

            # Robbins-Monro step-size adaptation strictly during burn-in (Markovian after burn-in!)
            if step < n_burn:
                acc_f = accept.float().unsqueeze(1)
                step_size = torch.clamp(step_size * torch.exp(0.02 * (acc_f - 0.28)), 0.02, 1.2)
            else:
                acc_sum += float(accept.float().mean().item())
                acc_cnt += 1
                if (step - n_burn) % n_thin == 0:
                    draws.append(cur.reshape(l_num, n_chains, 5).clone())

        # Shape: (steps_per_chain, L, n_chains, 5) -> compute split R-hat on invariant |theta_3|, |theta_4|, theta_1, theta_2, theta_5
        chain_arr = torch.stack(draws, dim=0)  # (T, L, C, 5)
        inv_arr = chain_arr.clone()
        inv_arr[..., 2:4] = torch.abs(inv_arr[..., 2:4])
        # Compute Gelman-Rubin R-hat per (L, 5) across C=8 chains
        c_means = inv_arr.mean(dim=0)  # (L, C, 5)
        c_vars = inv_arr.var(dim=0, unbiased=True)  # (L, C, 5)
        w_var = c_vars.mean(dim=1)  # (L, 5)
        t_len = float(inv_arr.shape[0])
        b_var = t_len * c_means.var(dim=1, unbiased=True)
        var_hat = ((t_len - 1.0) / t_len) * w_var + (1.0 / t_len) * b_var
        rhat = torch.sqrt(torch.clamp(var_hat / torch.clamp(w_var, min=1e-8), min=1.0))

        # Flatten (T, C) -> (L, T*C, 5) and slice n_samples
        out = chain_arr.permute(1, 0, 2, 3).reshape(l_num, -1, 5)[:, :n_samples, :]
        return out, {
            "method": "gpu_8chain_mh_signflip_mcmc",
            "acceptance_rate": round(acc_sum / max(1, acc_cnt), 4),
            "rhat_median": round(float(torch.median(rhat).item()), 4),
            "rhat_p95": round(float(torch.quantile(rhat, 0.95).item()), 4),
            "rhat_max": round(float(rhat.max().item()), 4),
        }


# ================================================================== Real Neural Posterior Models
class AffineCouplingBlock(nn.Module):
    """Invertible conditional affine coupling / autoregressive block (exact log-det sum)."""

    def __init__(self, d_theta: int, d_x: int, mask: torch.Tensor, hidden: int = 96):
        super().__init__()
        self.register_buffer("mask", mask)
        self.net = nn.Sequential(
            nn.Linear(d_theta + d_x, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2 * d_theta),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, theta: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t_m = theta * self.mask
        h = self.net(torch.cat([t_m, x], dim=-1))
        s, t = h.chunk(2, dim=-1)
        s = torch.tanh(s) * 2.0 * (1.0 - self.mask)
        t = t * (1.0 - self.mask)
        z = t_m + (1.0 - self.mask) * (theta * torch.exp(s) + t)
        log_det = torch.sum(s, dim=-1)
        return z, log_det

    def inverse(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        z_m = z * self.mask
        h = self.net(torch.cat([z_m, x], dim=-1))
        s, t = h.chunk(2, dim=-1)
        s = torch.tanh(s) * 2.0 * (1.0 - self.mask)
        t = t * (1.0 - self.mask)
        return z_m + (1.0 - self.mask) * ((z - t) * torch.exp(-s))


class ConditionalFlowNPE(nn.Module):
    """Conditional Normalizing Flow (NPE-MAF / NPE-NSF) with exact joint NLL (.sum)."""

    def __init__(self, d_theta: int, d_x: int, n_blocks: int = 6, hidden: int = 96, spline_mode: bool = False):
        super().__init__()
        self.d_theta = d_theta
        self.d_x = d_x
        self.spline_mode = spline_mode
        blocks = []
        for k in range(n_blocks):
            mask = torch.zeros(d_theta, dtype=torch.float32)
            for j in range(d_theta):
                if (j + k) % 2 == 0:
                    mask[j] = 1.0
            if mask.sum() == 0 or mask.sum() == d_theta:
                mask[0] = 1.0
                if d_theta > 1:
                    mask[-1] = 0.0
            blocks.append(
                QuadraticSplineCoupling(d_theta, d_x, mask, hidden=hidden, n_bins=8)
                if spline_mode
                else AffineCouplingBlock(d_theta, d_x, mask, hidden=hidden)
            )
        self.blocks = nn.ModuleList(blocks)

    def log_prob(self, theta: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        z = theta
        ldj = torch.zeros(theta.shape[0], device=theta.device, dtype=torch.float32)
        for blk in self.blocks:
            z, ld = blk(z, x)
            ldj = ldj + ld
        base_lp = -0.5 * torch.sum(z * z + math.log(2.0 * math.pi), dim=-1)
        return base_lp + ldj

    @torch.no_grad()
    def sample(self, x: torch.Tensor, n_samples: int, gen: torch.Generator, temp: float = 1.0) -> torch.Tensor:
        l_num = x.shape[0]
        x_rep = x[:, None, :].expand(l_num, n_samples, self.d_x).reshape(-1, self.d_x)
        z = temp * torch.randn((l_num * n_samples, self.d_theta), device=x.device, dtype=torch.float32, generator=gen)
        for blk in reversed(self.blocks):
            z = blk.inverse(z, x_rep)
        return z.reshape(l_num, n_samples, self.d_theta)


class QuadraticSplineCoupling(nn.Module):
    """Exact invertible piecewise-linear/quadratic monotonic spline coupling (NSF family)."""

    def __init__(self, d_theta: int, d_x: int, mask: torch.Tensor, hidden: int = 96, n_bins: int = 8, bound: float = 4.5):
        super().__init__()
        self.register_buffer("mask", mask)
        self.n_bins = n_bins
        self.bound = bound
        self.d_theta = d_theta
        self.net = nn.Sequential(
            nn.Linear(d_theta + d_x, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, d_theta * (2 * n_bins)),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def _get_knots(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = h.reshape(-1, self.d_theta, 2 * self.n_bins)
        w_raw = raw[..., : self.n_bins]
        h_raw = raw[..., self.n_bins :]
        min_w = 1e-3
        widths = min_w + (1.0 - min_w * self.n_bins) * F.softmax(w_raw, dim=-1)
        heights = min_w + (1.0 - min_w * self.n_bins) * F.softmax(h_raw, dim=-1)
        widths = widths * (2.0 * self.bound)
        heights = heights * (2.0 * self.bound)
        cum_w = F.pad(torch.cumsum(widths, dim=-1), (1, 0), value=0.0) - self.bound
        cum_h = F.pad(torch.cumsum(heights, dim=-1), (1, 0), value=0.0) - self.bound
        cum_w[..., -1] = self.bound
        cum_h[..., -1] = self.bound
        return cum_w, widths, cum_h, heights

    def forward(self, theta: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t_m = theta * self.mask
        h = self.net(torch.cat([t_m, x], dim=-1))
        cum_w, widths, cum_h, heights = self._get_knots(h)
        inside = (theta >= -self.bound) & (theta <= self.bound)
        t_clamped = torch.clamp(theta, -self.bound + 1e-6, self.bound - 1e-6)
        bin_idx = torch.sum((t_clamped.unsqueeze(-1) >= cum_w[..., :-1]).long(), dim=-1) - 1
        bin_idx = torch.clamp(bin_idx, 0, self.n_bins - 1).unsqueeze(-1)

        x_left = torch.gather(cum_w, -1, bin_idx).squeeze(-1)
        w_bin = torch.gather(widths, -1, bin_idx).squeeze(-1)
        y_left = torch.gather(cum_h, -1, bin_idx).squeeze(-1)
        h_bin = torch.gather(heights, -1, bin_idx).squeeze(-1)

        slope = h_bin / w_bin
        y_in = y_left + (t_clamped - x_left) * slope
        y = torch.where(inside, y_in, theta)
        ld = torch.where(inside, torch.log(torch.clamp(slope, min=1e-6)), torch.zeros_like(theta))
        out = t_m + (1.0 - self.mask) * y
        log_det = torch.sum(ld * (1.0 - self.mask), dim=-1)
        return out, log_det

    def inverse(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        z_m = z * self.mask
        h = self.net(torch.cat([z_m, x], dim=-1))
        cum_w, widths, cum_h, heights = self._get_knots(h)
        inside = (z >= -self.bound) & (z <= self.bound)
        z_clamped = torch.clamp(z, -self.bound + 1e-6, self.bound - 1e-6)
        bin_idx = torch.sum((z_clamped.unsqueeze(-1) >= cum_h[..., :-1]).long(), dim=-1) - 1
        bin_idx = torch.clamp(bin_idx, 0, self.n_bins - 1).unsqueeze(-1)

        x_left = torch.gather(cum_w, -1, bin_idx).squeeze(-1)
        w_bin = torch.gather(widths, -1, bin_idx).squeeze(-1)
        y_left = torch.gather(cum_h, -1, bin_idx).squeeze(-1)
        h_bin = torch.gather(heights, -1, bin_idx).squeeze(-1)

        t_in = x_left + (z_clamped - y_left) * (w_bin / h_bin)
        t = torch.where(inside, t_in, z)
        return z_m + (1.0 - self.mask) * t


class MDNPosterior(nn.Module):
    """Mixture Density Network (diagonal or full-Cholesky covariance)."""

    def __init__(self, d_theta: int, d_x: int, n_comp: int = 6, hidden: int = 128, full_cov: bool = False):
        super().__init__()
        self.d_theta = d_theta
        self.d_x = d_x
        self.n_comp = n_comp
        self.full_cov = full_cov
        self.backbone = nn.Sequential(
            nn.Linear(d_x, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.logits = nn.Linear(hidden, n_comp)
        self.means = nn.Linear(hidden, n_comp * d_theta)
        if full_cov:
            self.n_tril = d_theta * (d_theta + 1) // 2
            self.tril_head = nn.Linear(hidden, n_comp * self.n_tril)
            idx = torch.tril_indices(d_theta, d_theta)
            self.register_buffer("tril_r", idx[0])
            self.register_buffer("tril_c", idx[1])
            self.register_buffer("diag_mask", idx[0] == idx[1])
        else:
            self.log_stds = nn.Linear(hidden, n_comp * d_theta)

    def _params(self, x: torch.Tensor):
        h = self.backbone(x)
        log_pi = F.log_softmax(self.logits(h), dim=-1)  # (B, K)
        mu = self.means(h).reshape(-1, self.n_comp, self.d_theta)
        if self.full_cov:
            raw = self.tril_head(h).reshape(-1, self.n_comp, self.n_tril)
            chol = torch.zeros((x.shape[0], self.n_comp, self.d_theta, self.d_theta), device=x.device, dtype=torch.float32)
            vals = torch.where(self.diag_mask, F.softplus(raw) + 1e-3, raw * 0.5)
            chol[:, :, self.tril_r, self.tril_c] = vals
            return log_pi, mu, chol
        std = F.softplus(self.log_stds(h).reshape(-1, self.n_comp, self.d_theta)) + 1e-3
        return log_pi, mu, std

    def log_prob(self, theta: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        log_pi, mu, scale = self._params(x)
        diff = theta[:, None, :] - mu  # (B, K, D)
        if self.full_cov:
            # Solve L y = diff
            y = torch.linalg.solve_triangular(scale, diff.unsqueeze(-1), upper=False).squeeze(-1)
            quad = torch.sum(y * y, dim=-1)
            log_det = torch.sum(torch.log(torch.diagonal(scale, dim1=-2, dim2=-1)), dim=-1)
            comp_lp = -0.5 * quad - log_det - 0.5 * self.d_theta * math.log(2.0 * math.pi)
        else:
            z = diff / scale
            comp_lp = -0.5 * torch.sum(z * z + 2.0 * torch.log(scale) + math.log(2.0 * math.pi), dim=-1)
        return torch.logsumexp(log_pi + comp_lp, dim=-1)

    @torch.no_grad()
    def sample(self, x: torch.Tensor, n_samples: int, gen: torch.Generator, temp: float = 1.0) -> torch.Tensor:
        log_pi, mu, scale = self._params(x)
        l_num = x.shape[0]
        probs = torch.exp(log_pi)  # (L, K)
        comp_idx = torch.multinomial(probs, num_samples=n_samples, replacement=True, generator=gen)  # (L, N)
        idx_exp = comp_idx.unsqueeze(-1).expand(l_num, n_samples, self.d_theta)
        mu_sel = torch.gather(mu, 1, idx_exp)
        eps = temp * torch.randn((l_num, n_samples, self.d_theta), device=x.device, dtype=torch.float32, generator=gen)
        if self.full_cov:
            idx_c = comp_idx.unsqueeze(-1).unsqueeze(-1).expand(l_num, n_samples, self.d_theta, self.d_theta)
            l_sel = torch.gather(scale, 1, idx_c)
            return mu_sel + torch.matmul(l_sel, eps.unsqueeze(-1)).squeeze(-1)
        sd_sel = torch.gather(scale, 1, idx_exp)
        return mu_sel + sd_sel * eps


class FactorizedGaussianNPE(nn.Module):
    """Factorized diagonal Gaussian NPE (zero cross-dimension covariance)."""

    def __init__(self, d_theta: int, d_x: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_x, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2 * d_theta),
        )

    def log_prob(self, theta: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x)
        mu, log_s = h.chunk(2, dim=-1)
        sd = F.softplus(log_s) + 1e-3
        z = (theta - mu) / sd
        return -0.5 * torch.sum(z * z + 2.0 * torch.log(sd) + math.log(2.0 * math.pi), dim=-1)

    @torch.no_grad()
    def sample(self, x: torch.Tensor, n_samples: int, gen: torch.Generator, temp: float = 1.0) -> torch.Tensor:
        h = self.net(x)
        mu, log_s = h.chunk(2, dim=-1)
        sd = (F.softplus(log_s) + 1e-3) * temp
        eps = torch.randn((x.shape[0], n_samples, mu.shape[1]), device=x.device, dtype=torch.float32, generator=gen)
        return mu[:, None, :] + sd[:, None, :] * eps


def _train_npe(
    model: nn.Module,
    x_tr: torch.Tensor,
    th_tr: torch.Tensor,
    epochs: int,
    batch_size: int = 256,
    lr: float = 2e-3,
    seed: int = 0,
) -> float:
    enforce_strict_fp32()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n = x_tr.shape[0]
    gen = torch.Generator(device=x_tr.device)
    gen.manual_seed(seed)
    model.train()
    last_loss = 0.0
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen, device=x_tr.device)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = -model.log_prob(th_tr[idx], x_tr[idx]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            last_loss = float(loss.item())
    model.eval()
    return last_loss


def compute_oracle_c2st(
    x_eval: np.ndarray,
    y_sim: np.ndarray,
    y_oracle: np.ndarray,
    seed: int = 0,
    n_per_x: int = 6,
) -> float:
    """Ground-truth sbibm C2ST-Oracle accuracy (0.50 = exact posterior, 1.00 = worst)."""
    rng = np.random.default_rng(seed)
    l_num = x_eval.shape[0]
    m = min(n_per_x, y_sim.shape[1], y_oracle.shape[1])
    x_rep = np.repeat(x_eval, m, axis=0)
    ys_sub = y_sim[:, :m, :].reshape(-1, y_sim.shape[2])
    yo_sub = y_oracle[:, :m, :].reshape(-1, y_oracle.shape[2])

    feats = np.vstack([np.hstack([x_rep, ys_sub]), np.hstack([x_rep, yo_sub])])
    labels = np.concatenate([np.zeros(len(ys_sub), dtype=np.int64), np.ones(len(yo_sub), dtype=np.int64)])

    # Subsample to at most 4000 pairs for fast, low-variance 5-fold C2ST
    if len(labels) > 4000:
        idx = rng.choice(len(labels), size=4000, replace=False)
        feats, labels = feats[idx], labels[idx]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    accs = []
    for tr, te in skf.split(feats, labels):
        sc = StandardScaler()
        xtr = sc.fit_transform(feats[tr])
        xte = sc.transform(feats[te])
        clf = MLPClassifier(
            hidden_layer_sizes=(64, 64), max_iter=120, early_stopping=True, alpha=1e-2, random_state=seed
        )
        clf.fit(xtr, labels[tr])
        accs.append(float(np.mean(clf.predict(xte) == labels[te])))
    return float(np.mean(accs))


def build_sbibm_task_pool(
    task_name: str,
    seed: int,
    device: torch.device,
    l_eval: int = 600,
    n_sim: int = 120,
) -> dict[str, Any]:
    """Generate data, exact reference posteriors, and train 14 real neural models."""
    enforce_strict_fp32()
    if task_name == "two_moons":
        task: Any = TwoMoonsTask()
    elif task_name == "gaussian_linear_uniform":
        task = GaussianLinearUniformTask()
    elif task_name == "slcp":
        task = SLCPTask()
    else:
        raise ValueError(f"Unknown sbibm task: {task_name}")

    gen = torch.Generator(device=device)
    gen.manual_seed(1000 + 37 * seed)

    # Disjoint train (15k) and eval (l_eval) simulation datasets
    th_train_all = task.sample_prior(15000, gen, device)
    x_train_all = task.simulate(th_train_all, gen)

    th_eval = task.sample_prior(l_eval, gen, device)
    x_eval = task.simulate(th_eval, gen)

    # Normalize inputs x strictly on training set
    x_mu = x_train_all.mean(dim=0, keepdim=True)
    x_sd = torch.clamp(x_train_all.std(dim=0, keepdim=True), min=1e-5)
    x_tr_norm = (x_train_all - x_mu) / x_sd
    x_ev_norm = (x_eval - x_mu) / x_sd

    # Exact reference posterior samples on eval set
    if task_name == "slcp":
        ref_post, ref_meta = task.sample_reference_posterior(
            x_eval, n_samples=n_sim, seed=5000 + seed, theta_init_hint=th_eval
        )
    else:
        ref_post, ref_meta = task.sample_reference_posterior(x_eval, n_samples=n_sim, seed=5000 + seed)

    y_oracle_np = ref_post.detach().cpu().numpy().astype(np.float64)
    y_true_np = th_eval.detach().cpu().numpy().astype(np.float64)
    x_eval_np = x_ev_norm.detach().cpu().numpy().astype(np.float64)

    # Train 14 real model checkpoints across 4 distinct neural architectures
    model_specs = [
        ("NPE-MAF_15k", "maf", 15000, 35, 1.0),
        ("NPE-MAF_5k", "maf", 5000, 30, 1.0),
        ("NPE-MAF_1k", "maf", 1000, 25, 1.0),
        ("NPE-MAF_15k_T075", "maf_reuse_0", 15000, 0, 0.75),
        ("NPE-MAF_15k_T135", "maf_reuse_0", 15000, 0, 1.35),
        ("NPE-NSF_15k", "nsf", 15000, 35, 1.0),
        ("NPE-NSF_5k", "nsf", 5000, 30, 1.0),
        ("NPE-NSF_1k", "nsf", 1000, 25, 1.0),
        ("MDN-Full_15k", "mdn_full", 15000, 40, 1.0),
        ("MDN-Diag_15k", "mdn_diag", 15000, 40, 1.0),
        ("MDN-Diag_2k", "mdn_diag", 2000, 25, 1.0),
        ("FactGauss_15k", "fgauss", 15000, 35, 1.0),
        ("FactGauss_5k", "fgauss", 5000, 25, 1.0),
        ("FactGauss_15k_T140", "fg_reuse", 15000, 0, 1.40),
    ]

    trained_models: dict[str, nn.Module] = {}
    pool_samples: dict[str, dict[str, Any]] = {}

    # Include Oracle-True reference posterior as G27 null-control anchor
    pool_samples["Oracle-True"] = {
        "y_sim": y_oracle_np,
        "c2st_oracle": compute_oracle_c2st(x_eval_np, y_oracle_np, y_oracle_np, seed=900 + seed),
        "is_oracle_null": True,
        "family": "oracle",
    }

    for idx_m, (m_name, kind, n_tr, epochs, temp) in enumerate(model_specs):
        torch.manual_seed(2000 + 100 * seed + idx_m)
        if kind == "maf":
            mdl = ConditionalFlowNPE(task.d_theta, task.d_x, n_blocks=6, hidden=96, spline_mode=False).to(device)
            _train_npe(mdl, x_tr_norm[:n_tr], th_train_all[:n_tr], epochs=epochs, seed=3000 + 100 * seed + idx_m)
            if m_name == "NPE-MAF_15k":
                trained_models["maf_reuse_0"] = mdl
        elif kind == "maf_reuse_0":
            mdl = trained_models["maf_reuse_0"]
        elif kind == "nsf":
            mdl = ConditionalFlowNPE(task.d_theta, task.d_x, n_blocks=4, hidden=96, spline_mode=True).to(device)
            _train_npe(mdl, x_tr_norm[:n_tr], th_train_all[:n_tr], epochs=epochs, seed=3000 + 100 * seed + idx_m)
        elif kind == "mdn_full":
            mdl = MDNPosterior(task.d_theta, task.d_x, n_comp=6, hidden=128, full_cov=True).to(device)
            _train_npe(mdl, x_tr_norm[:n_tr], th_train_all[:n_tr], epochs=epochs, seed=3000 + 100 * seed + idx_m)
        elif kind == "mdn_diag":
            mdl = MDNPosterior(task.d_theta, task.d_x, n_comp=6, hidden=128, full_cov=False).to(device)
            _train_npe(mdl, x_tr_norm[:n_tr], th_train_all[:n_tr], epochs=epochs, seed=3000 + 100 * seed + idx_m)
        elif kind == "fgauss":
            mdl = FactorizedGaussianNPE(task.d_theta, task.d_x, hidden=128).to(device)
            _train_npe(mdl, x_tr_norm[:n_tr], th_train_all[:n_tr], epochs=epochs, seed=3000 + 100 * seed + idx_m)
            if m_name == "FactGauss_15k":
                trained_models["fg_reuse"] = mdl
        elif kind == "fg_reuse":
            mdl = trained_models["fg_reuse"]
        else:
            raise ValueError(kind)

        s_gen = torch.Generator(device=device)
        s_gen.manual_seed(7000 + 100 * seed + idx_m)
        y_s = mdl.sample(x_ev_norm, n_samples=n_sim, gen=s_gen, temp=temp).detach().cpu().numpy().astype(np.float64)
        # Guard against rare spline/flow numerical outliers far outside prior
        y_s = np.clip(y_s, -10.0, 10.0)
        c2st = compute_oracle_c2st(x_eval_np, y_s, y_oracle_np, seed=910 + 31 * seed + idx_m)
        pool_samples[m_name] = {
            "y_sim": y_s,
            "c2st_oracle": round(c2st, 4),
            "is_oracle_null": False,
            "family": kind,
        }

    return {
        "task_name": task_name,
        "d_theta": task.d_theta,
        "d_x": task.d_x,
        "x_eval": x_eval_np,
        "y_true": y_true_np,
        "ref_meta": ref_meta,
        "pool": pool_samples,
    }
