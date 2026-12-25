"""
Frozen approximate posterior proposal families for AR105-07 Stage-0a:
  1. ADVI-MF    : Mean-Field Gaussian VI (x = mu + exp(log_s) * z)
  2. ADVI-FR    : Full-Rank Cholesky Gaussian VI (x = mu + L @ z)
  3. Pathfinder : Quasi-Newton L-BFGS path Gaussian approximation (Zhang et al. JMLR 2022)
  4. RealNVP    : 2-layer affine coupling normalizing flow (x = T_phi(z))

Every frozen proposal exposes a uniform differentiable pullback interface:
  - transform(z) -> (x, log_abs_det_jac)
  - log_p_z(z) = target.log_prob_fn(x) + log_abs_det_jac
so all post-hoc diagnostics & repair methods operate strictly in standard base space z ~ N(0, I_d).
"""

from __future__ import annotations

import math
from typing import Callable, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.hs_repair import log_std_normal


class FrozenProposal:
    """Base interface for any frozen approximate posterior x = T(z), z ~ N(0, I_d)."""

    name: str
    d: int

    def transform(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def make_pullback(self, target_log_prob_fn: Callable[[torch.Tensor], torch.Tensor]) -> Callable[[torch.Tensor], torch.Tensor]:
        def log_p_z(z: torch.Tensor) -> torch.Tensor:
            x, ladj = self.transform(z)
            return target_log_prob_fn(x) + ladj
        return log_p_z


class GaussianMFProposal(FrozenProposal):
    def __init__(self, mu: torch.Tensor, std: torch.Tensor, name: str = "ADVI-MF"):
        self.name = name
        self.mu = mu.detach().clone()
        self.std = std.detach().clone().clamp_min(1e-5)
        self.d = mu.numel()
        self.ladj_scalar = float(torch.log(self.std).sum().item())

    def transform(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.mu.unsqueeze(0) + z * self.std.unsqueeze(0)
        ladj = torch.full((z.shape[0],), self.ladj_scalar, device=z.device, dtype=z.dtype)
        return x, ladj


class GaussianFRProposal(FrozenProposal):
    def __init__(self, mu: torch.Tensor, L: torch.Tensor, name: str = "ADVI-FR"):
        self.name = name
        self.mu = mu.detach().clone()
        self.L = L.detach().clone()
        self.d = mu.numel()
        sign, logdet = torch.linalg.slogdet(self.L.to(torch.float64))
        self.ladj_scalar = float(logdet.item())

    def transform(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.mu.unsqueeze(0) + z @ self.L.T
        ladj = torch.full((z.shape[0],), self.ladj_scalar, device=z.device, dtype=z.dtype)
        return x, ladj


class _AffineCouplingLayer(nn.Module):
    def __init__(self, d: int, mask: torch.Tensor, hidden: int = 32):
        super().__init__()
        self.register_buffer("mask", mask)
        self.net = nn.Sequential(
            nn.Linear(d, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 2 * d),
        )
        # Initialize close to identity map for stable ELBO training
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z_m = z * self.mask
        st = self.net(z_m)
        s_raw, t = st.chunk(2, dim=-1)
        s = 2.0 * torch.tanh(s_raw / 2.0) * (1.0 - self.mask)
        t = t * (1.0 - self.mask)
        x = z_m + (1.0 - self.mask) * (z * torch.exp(s) + t)
        ladj = s.sum(dim=-1)
        return x, ladj


class RealNVPProposal(FrozenProposal):
    """Frozen 2-layer RealNVP coupling flow composed with affine scale/shift layer."""

    def __init__(
        self,
        mu: torch.Tensor,
        std: torch.Tensor,
        layers: nn.ModuleList,
        name: str = "RealNVP",
    ):
        self.name = name
        self.mu = mu.detach().clone()
        self.std = std.detach().clone().clamp_min(1e-5)
        self.layers = layers.eval()
        for p in self.layers.parameters():
            p.requires_grad_(False)
        self.d = mu.numel()
        self.affine_ladj = float(torch.log(self.std).sum().item())

    def transform(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = z
        ladj = torch.zeros(z.shape[0], device=z.device, dtype=z.dtype)
        for layer in self.layers:
            h, ld = layer(h)
            ladj = ladj + ld
        x = self.mu.unsqueeze(0) + h * self.std.unsqueeze(0)
        ladj = ladj + self.affine_ladj
        return x, ladj


# ---------------------------------------------------------------------------
# Fitting Frozen Proposals (Deterministic Seeded, Strict FP32)
# ---------------------------------------------------------------------------

def _find_safe_init(
    log_prob_fn: Callable[[torch.Tensor], torch.Tensor],
    d: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 0,
) -> torch.Tensor:
    """Short L-BFGS / Adam warmstart to locate finite high-density basin."""
    g = torch.Generator(device=device).manual_seed(seed)
    x = (0.05 * torch.randn((1, d), device=device, dtype=dtype, generator=g)).detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=0.05)
    best_x = x.detach().clone()
    best_lp = -1e30
    for _ in range(150):
        opt.zero_grad()
        lp = log_prob_fn(x)[0]
        if not torch.isfinite(lp):
            break
        val = float(lp.item())
        if val > best_lp:
            best_lp = val
            best_x = x.detach().clone()
        loss = -lp
        loss.backward()
        if x.grad is None or not torch.isfinite(x.grad).all():
            break
        torch.nn.utils.clip_grad_norm_([x], 10.0)
        opt.step()
    return best_x.squeeze(0)


def fit_advi_mf(
    log_prob_fn: Callable[[torch.Tensor], torch.Tensor],
    d: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    steps: int = 1200,
    batch_size: int = 32,
    lr: float = 0.05,
    seed: int = 0,
) -> GaussianMFProposal:
    """Converged Mean-Field ADVI with cosine LR decay (no MAP funnel-pole trap)."""
    g = torch.Generator(device=device).manual_seed(seed + 1000)
    mu = (0.05 * torch.randn((d,), device=device, dtype=dtype, generator=g)).detach().clone().requires_grad_(True)
    log_s = torch.full((d,), -0.5, device=device, dtype=dtype, requires_grad=True)
    opt = torch.optim.Adam([mu, log_s], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    best_elbo = -1e30
    best_state = (mu.detach().clone(), torch.exp(log_s.detach()).clone())
    for step in range(steps):
        opt.zero_grad()
        eps = torch.randn((batch_size, d), device=device, dtype=dtype, generator=g)
        ls_c = log_s.clamp(-7.0, 3.0)
        std = torch.exp(ls_c)
        x = mu.unsqueeze(0) + eps * std.unsqueeze(0)
        lp = log_prob_fn(x)
        if not torch.isfinite(lp).all():
            sched.step()
            continue
        elbo = lp.mean() + ls_c.sum()
        (-elbo).backward()
        if mu.grad is None or not torch.isfinite(mu.grad).all() or not torch.isfinite(log_s.grad).all():
            sched.step()
            continue
        torch.nn.utils.clip_grad_norm_([mu, log_s], 50.0)
        opt.step()
        sched.step()
        if step >= (3 * steps) // 4:
            ev = float(elbo.item())
            if ev > best_elbo:
                best_elbo = ev
                best_state = (mu.detach().clone(), torch.exp(log_s.detach().clamp(-7.0, 3.0)).clone())
    return GaussianMFProposal(best_state[0], best_state[1], name="ADVI-MF")


def fit_advi_fr(
    log_prob_fn: Callable[[torch.Tensor], torch.Tensor],
    d: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    steps: int = 1000,
    batch_size: int = 32,
    lr: float = 0.02,
    seed: int = 0,
) -> GaussianFRProposal:
    mf = fit_advi_mf(log_prob_fn, d, device, dtype, steps=600, batch_size=batch_size, lr=0.05, seed=seed)
    mu = mf.mu.clone().detach().requires_grad_(True)
    L_raw = torch.zeros((d, d), device=device, dtype=dtype)
    L_raw.diagonal().copy_(torch.log(mf.std.clamp_min(1e-5)))
    L_raw.requires_grad_(True)
    tril_mask = torch.tril(torch.ones((d, d), device=device, dtype=dtype), diagonal=-1)
    opt = torch.optim.Adam([mu, L_raw], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    g = torch.Generator(device=device).manual_seed(seed + 2000)

    best_elbo = -1e30
    best_mu = mu.detach().clone()
    best_L = torch.diag(mf.std)

    for step in range(steps):
        opt.zero_grad()
        diag_log = L_raw.diagonal().clamp(-7.0, 3.0)
        L = L_raw * tril_mask + torch.diag(torch.exp(diag_log))
        eps = torch.randn((batch_size, d), device=device, dtype=dtype, generator=g)
        x = mu.unsqueeze(0) + eps @ L.T
        lp = log_prob_fn(x)
        if not torch.isfinite(lp).all():
            sched.step()
            continue
        elbo = lp.mean() + diag_log.sum()
        (-elbo).backward()
        if mu.grad is None or not torch.isfinite(mu.grad).all() or not torch.isfinite(L_raw.grad).all():
            sched.step()
            continue
        torch.nn.utils.clip_grad_norm_([mu, L_raw], 50.0)
        opt.step()
        sched.step()
        if step >= (3 * steps) // 4:
            ev = float(elbo.item())
            if ev > best_elbo:
                best_elbo = ev
                best_mu = mu.detach().clone()
                best_L = L.detach().clone()
    return GaussianFRProposal(best_mu, best_L, name="ADVI-FR")


def fit_pathfinder(
    log_prob_fn: Callable[[torch.Tensor], torch.Tensor],
    d: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    max_iters: int = 80,
    history_size: int = 6,
    n_elbo: int = 64,
    seed: int = 0,
) -> GaussianFRProposal:
    """
    Quasi-Newton Pathfinder (Zhang et al. JMLR 2022):
    Runs L-BFGS optimization path on -log_p(x), constructs inverse-Hessian approximation
    H_l = diag + low-rank along the path (exact two-loop L-BFGS inverse Hessian matrix),
    evaluates Gaussian ELBO at each path iterate, and returns the highest-ELBO Gaussian N(mu_l, H_l).
    """
    g = torch.Generator(device=device).manual_seed(seed + 3000)
    x = (0.1 * torch.randn((d,), device=device, dtype=dtype, generator=g)).detach().clone()

    def val_and_grad(xv: torch.Tensor) -> Tuple[float, torch.Tensor]:
        try:
            xt = xv.unsqueeze(0).detach().requires_grad_(True)
            lp = log_prob_fn(xt)[0]
            gr = torch.autograd.grad(-lp, xt)[0].squeeze(0).detach()
            return float((-lp).item()), gr
        except Exception:
            return float("inf"), torch.full_like(xv, float("nan"))

    f_cur, g_cur = val_and_grad(x)
    s_hist, y_hist = [], []
    best_elbo = -1e30
    best_mu = x.clone()
    best_L = torch.eye(d, device=device, dtype=dtype) * 0.5
    eye = torch.eye(d, device=device, dtype=dtype)

    for it in range(max_iters):
        if not math.isfinite(f_cur) or not torch.isfinite(g_cur).all():
            break
        # Build explicit inverse Hessian approximation H_k from L-BFGS history (d <= 128)
        if len(s_hist) == 0:
            H = eye * 0.25
        else:
            s_last, y_last = s_hist[-1], y_hist[-1]
            sy = float(torch.dot(s_last, y_last).item())
            yy = float(torch.dot(y_last, y_last).item())
            gamma = max(min(sy / max(yy, 1e-12), 10.0), 1e-4)
            H = eye * gamma
            for sk, yk in zip(s_hist, y_hist):
                rho = 1.0 / max(float(torch.dot(yk, sk).item()), 1e-12)
                V = eye - rho * torch.outer(sk, yk)
                H = V @ H @ V.T + rho * torch.outer(sk, sk)
            H = 0.5 * (H + H.T)
        # Ensure SPD
        evals, evecs = torch.linalg.eigh(H.to(torch.float64))
        evals_c = evals.clamp(1e-6, 1e4)
        L_cur = ((evecs * torch.sqrt(evals_c).unsqueeze(0)) @ evecs.T).to(dtype)
        # Pathfinder center: mu_l = x_l - H_l g_l (damped Newton step)
        step_mu = -(H @ g_cur)
        sn = float(torch.linalg.norm(step_mu).item())
        if sn > 5.0 * math.sqrt(d):
            step_mu = step_mu * (5.0 * math.sqrt(d) / sn)
        mu_l = x + step_mu

        # Evaluate ELBO at (mu_l, L_cur)
        if it % 2 == 0 or it == max_iters - 1:
            eps = torch.randn((n_elbo, d), device=device, dtype=dtype, generator=g)
            xs = mu_l.unsqueeze(0) + eps @ L_cur.T
            lps = log_prob_fn(xs)
            if torch.isfinite(lps).all():
                ladj = 0.5 * float(torch.log(evals_c).sum().item())
                elbo = float(lps.mean().item()) + ladj
                if elbo > best_elbo:
                    best_elbo = elbo
                    best_mu = mu_l.detach().clone()
                    best_L = L_cur.detach().clone()

        # L-BFGS line search step
        p_dir = -(H @ g_cur)
        pn = float(torch.linalg.norm(p_dir).item())
        if pn < 1e-6:
            break
        if pn > 5.0 * math.sqrt(d):
            p_dir = p_dir * (5.0 * math.sqrt(d) / pn)
        alpha = 1.0
        accepted = False
        for _ in range(10):
            x_new = x + alpha * p_dir
            f_new, g_new = val_and_grad(x_new)
            if math.isfinite(f_new) and torch.isfinite(g_new).all() and f_new <= f_cur + 1e-4 * alpha * float(torch.dot(g_cur, p_dir).item()):
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
        sk = x_new - x
        yk = g_new - g_cur
        if float(torch.dot(sk, yk).item()) > 1e-10:
            s_hist.append(sk)
            y_hist.append(yk)
            if len(s_hist) > history_size:
                s_hist.pop(0)
                y_hist.pop(0)
        x, f_cur, g_cur = x_new, f_new, g_new

    return GaussianFRProposal(best_mu, best_L, name="Pathfinder")


def fit_realnvp(
    log_prob_fn: Callable[[torch.Tensor], torch.Tensor],
    d: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    steps: int = 350,
    batch_size: int = 32,
    lr: float = 0.005,
    seed: int = 0,
) -> RealNVPProposal:
    """Fit a frozen 2-layer RealNVP coupling flow initialized from ADVI-MF."""
    mf = fit_advi_mf(log_prob_fn, d, device, dtype, steps=200, batch_size=batch_size, lr=0.03, seed=seed)
    torch.manual_seed(seed + 4000)
    m1 = torch.zeros(d, device=device, dtype=dtype)
    m1[::2] = 1.0
    m2 = 1.0 - m1
    hidden = max(min(2 * d, 64), 16)
    layers = nn.ModuleList([
        _AffineCouplingLayer(d, m1, hidden=hidden),
        _AffineCouplingLayer(d, m2, hidden=hidden),
    ]).to(device=device, dtype=dtype)
    mu = mf.mu.clone().detach().requires_grad_(True)
    log_s = torch.log(mf.std.clamp_min(1e-4)).clone().detach().requires_grad_(True)
    opt = torch.optim.Adam(list(layers.parameters()) + [mu, log_s], lr=lr)
    g = torch.Generator(device=device).manual_seed(seed + 4001)

    best_elbo = -1e30
    best_state = (
        mu.detach().clone(),
        torch.exp(log_s.detach()).clone(),
        [ {k: v.detach().clone() for k, v in l.state_dict().items()} for l in layers ],
    )

    for step in range(steps):
        opt.zero_grad()
        z = torch.randn((batch_size, d), device=device, dtype=dtype, generator=g)
        h = z
        ladj = torch.zeros(batch_size, device=device, dtype=dtype)
        for layer in layers:
            h, ld = layer(h)
            ladj = ladj + ld
        ls_c = log_s.clamp(-6.0, 3.0)
        std = torch.exp(ls_c)
        x = mu.unsqueeze(0) + h * std.unsqueeze(0)
        ladj = ladj + ls_c.sum()
        lp = log_prob_fn(x)
        if not torch.isfinite(lp).all():
            continue
        elbo = (lp + ladj).mean()
        (-elbo).backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in list(layers.parameters()) + [mu, log_s]):
            continue
        torch.nn.utils.clip_grad_norm_(list(layers.parameters()) + [mu, log_s], 10.0)
        opt.step()
        if step >= steps // 2:
            ev = float(elbo.item())
            if ev > best_elbo:
                best_elbo = ev
                best_state = (
                    mu.detach().clone(),
                    torch.exp(log_s.detach().clamp(-6.0, 3.0)).clone(),
                    [ {k: v.detach().clone() for k, v in l.state_dict().items()} for l in layers ],
                )

    for layer, sd in zip(layers, best_state[2]):
        layer.load_state_dict(sd)
    return RealNVPProposal(best_state[0], best_state[1], layers, name="RealNVP")
