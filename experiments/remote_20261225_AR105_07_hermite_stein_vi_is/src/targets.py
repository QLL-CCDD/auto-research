"""
Exact PyTorch unconstrained target log-densities for AR105-07 Stage-0a:
  1. 12 official stan-dev/posteriordb models with exact Stan transforms & log-Jacobians
     + official held-out reference_posteriors loader (strictly held-out for evaluation only, G29).
  2. 4 real UCI/ADBench Bayesian Logistic Regression posteriors (29_Pima, 4_breastw, 18_Ionosphere, 12_fault).
  3. Canonical analytical targets with exact known logZ=0:
     - G27_Clean_N0I20 (d=20)
     - Correlated_Gauss_d20 (d=20, rho=0.75)
     - StudentT_df{3,5,10}_d20 & StudentT_df5_d100
     - NealFunnel_d10 (exact logZ=0)
     - HeavyFunnel_t5_d10 (Student-t5 Neal Funnel, exact logZ=0)
     - SpikedGauss_d500 (r=5 spikes up to k*=0.90, exact logZ=0)
     - RotatedFunnel_d10 (non-axis-aligned orthogonal rotation of NealFunnel, exact logZ=0)
"""

from __future__ import annotations

import json
import math
import os
import zipfile
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Stan transform helpers (exact Stan manual unconstrained -> constrained)
# ---------------------------------------------------------------------------

@torch.jit.script
def _garch11_ll_jit(y: torch.Tensor, mu: torch.Tensor, alpha0: torch.Tensor, alpha1: torch.Tensor, beta1: torch.Tensor, sigma1: float) -> torch.Tensor:
    B = mu.shape[0]
    T = y.shape[0]
    sig2 = torch.full((B,), sigma1 * sigma1, device=mu.device, dtype=mu.dtype)
    c0 = -0.5 * math.log(2.0 * math.pi)
    z0 = (y[0] - mu) / torch.sqrt(sig2)
    ll = c0 - 0.5 * torch.log(sig2) - 0.5 * z0 * z0
    for t in range(1, T):
        err = y[t - 1] - mu
        sig2 = (alpha0 + alpha1 * err * err + beta1 * sig2).clamp_min(1e-10)
        zt = (y[t] - mu) / torch.sqrt(sig2)
        ll = ll + (c0 - 0.5 * torch.log(sig2) - 0.5 * zt * zt)
    return ll


def _pos_transform(u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """<lower=0>: x = exp(u), log|dx/du| = u."""
    u_c = u.clamp(-25.0, 25.0)
    return torch.exp(u_c), u_c


def _bounded_transform(u: torch.Tensor, lo: float, hi: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """<lower=lo, upper=hi>: x = lo + (hi - lo) * sigmoid(u), log|dx/du| = log(hi-lo) + log_sig(u) + log_sig(-u)."""
    u_c = u.clamp(-25.0, 25.0)
    s = torch.sigmoid(u_c)
    x = lo + (hi - lo) * s
    ladj = math.log(hi - lo) + F.logsigmoid(u_c) + F.logsigmoid(-u_c)
    return x, ladj


def _normal_lpdf(x: torch.Tensor, mu: torch.Tensor | float, sigma: torch.Tensor | float) -> torch.Tensor:
    if isinstance(sigma, (int, float)):
        log_s = math.log(sigma)
        inv_s = 1.0 / sigma
    else:
        log_s = torch.log(sigma.clamp_min(1e-12))
        inv_s = 1.0 / sigma.clamp_min(1e-12)
    z = (x - mu) * inv_s
    return -0.5 * math.log(2.0 * math.pi) - log_s - 0.5 * z * z


def _cauchy_lpdf(x: torch.Tensor, loc: float, scale: float) -> torch.Tensor:
    z = (x - loc) / scale
    return -math.log(math.pi * scale) - torch.log1p(z * z)


def _student_t_lpdf(x: torch.Tensor, nu: float, mu: float, sigma: float) -> torch.Tensor:
    z = (x - mu) / sigma
    c = (
        math.lgamma(0.5 * (nu + 1.0))
        - math.lgamma(0.5 * nu)
        - 0.5 * math.log(nu * math.pi)
        - math.log(sigma)
    )
    return c - 0.5 * (nu + 1.0) * torch.log1p((z * z) / nu)


def _gamma_lpdf(x: torch.Tensor, alpha: float, beta: float) -> torch.Tensor:
    # Stan gamma(alpha, beta): rate parameterization
    return alpha * math.log(beta) - math.lgamma(alpha) + (alpha - 1.0) * torch.log(x.clamp_min(1e-12)) - beta * x


def _inv_gamma_lpdf(x: torch.Tensor, alpha: float, beta: float) -> torch.Tensor:
    # Stan inv_gamma(alpha, beta): p(x) = beta^alpha / Gamma(alpha) * x^(-alpha-1) * exp(-beta/x)
    x_c = x.clamp_min(1e-12)
    return alpha * math.log(beta) - math.lgamma(alpha) - (alpha + 1.0) * torch.log(x_c) - beta / x_c


def _beta_lpdf(x: torch.Tensor, a: float, b: float) -> torch.Tensor:
    x_c = x.clamp(1e-7, 1.0 - 1e-7)
    log_B = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    return (a - 1.0) * torch.log(x_c) + (b - 1.0) * torch.log1p(-x_c) - log_B


def _poisson_log_lpmf(k: torch.Tensor, log_lam: torch.Tensor) -> torch.Tensor:
    # k * log_lam - exp(log_lam) - lgamma(k+1)
    log_lam_c = log_lam.clamp(-30.0, 20.0)
    return k * log_lam_c - torch.exp(log_lam_c) - torch.lgamma(k + 1.0)


def _binomial_logit_lpmf(k: torch.Tensor, n: torch.Tensor, logit_p: torch.Tensor) -> torch.Tensor:
    # lchoose(n, k) + k * log_sigmoid(logit_p) + (n - k) * log_sigmoid(-logit_p)
    lchoose = torch.lgamma(n + 1.0) - torch.lgamma(k + 1.0) - torch.lgamma(n - k + 1.0)
    return lchoose + k * F.logsigmoid(logit_p) + (n - k) * F.logsigmoid(-logit_p)


def _bernoulli_logit_lpmf(y: torch.Tensor, logit_p: torch.Tensor) -> torch.Tensor:
    return y * F.logsigmoid(logit_p) + (1.0 - y) * F.logsigmoid(-logit_p)


@dataclass
class TargetPosterior:
    name: str
    family: str  # 'posteriordb' | 'uci_blr' | 'canonical'
    d: int
    log_prob_fn: Callable[[torch.Tensor], torch.Tensor]
    param_names: List[str]
    to_constrained_fn: Optional[Callable[[torch.Tensor], Dict[str, torch.Tensor]]] = None
    exact_logz: Optional[float] = None
    ref_draws_constrained: Optional[Dict[str, np.ndarray]] = None
    has_official_ref: bool = False
    is_non_gaussian: bool = False
    is_clean_g27: bool = False


def _load_pdb_data(pdb_dir: str, data_name: str) -> dict:
    zp = os.path.join(pdb_dir, "data", f"{data_name}.json.zip")
    with zipfile.ZipFile(zp) as zf:
        return json.loads(zf.read(zf.namelist()[0]))


def _load_pdb_ref(pdb_dir: str, ref_name: Optional[str]) -> Optional[Dict[str, np.ndarray]]:
    if not ref_name:
        return None
    zp = os.path.join(pdb_dir, "ref", f"{ref_name}.json.zip")
    if not os.path.exists(zp):
        return None
    with zipfile.ZipFile(zp) as zf:
        chains = json.loads(zf.read(zf.namelist()[0]))
    keys = list(chains[0].keys())
    out = {}
    for k in keys:
        arr = np.concatenate([np.asarray(ch[k], dtype=np.float64) for ch in chains], axis=0)
        out[k] = arr
    return out


# ---------------------------------------------------------------------------
# 12 Official stan-dev/posteriordb Models (1-to-1 Stan PyTorch Translations)
# ---------------------------------------------------------------------------

def build_posteriordb_target(
    posterior_name: str,
    pdb_dir: str,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.float32,
) -> TargetPosterior:
    device = torch.device(device)
    meta = json.load(open(os.path.join(pdb_dir, "posteriors", f"{posterior_name}.json")))
    mname = meta["model_name"]
    dname = meta["data_name"]
    rname = meta.get("reference_posterior_name")
    data = _load_pdb_data(pdb_dir, dname)
    ref_draws = _load_pdb_ref(pdb_dir, rname)

    if posterior_name == "eight_schools-eight_schools_centered":
        J = int(data["J"])
        y = torch.tensor(data["y"], device=device, dtype=dtype)
        sigma = torch.tensor(data["sigma"], device=device, dtype=dtype)
        # u = [theta[0..7], mu, log_tau] -> d=10
        def log_prob(u: torch.Tensor) -> torch.Tensor:
            theta = u[:, :J]
            mu = u[:, J]
            tau, ladj_tau = _pos_transform(u[:, J + 1])
            lp = _cauchy_lpdf(tau, 0.0, 5.0) + math.log(2.0)  # half-cauchy
            lp = lp + _normal_lpdf(mu, 0.0, 5.0)
            lp = lp + _normal_lpdf(theta, mu.unsqueeze(-1), tau.unsqueeze(-1)).sum(dim=-1)
            lp = lp + _normal_lpdf(y.unsqueeze(0), theta, sigma.unsqueeze(0)).sum(dim=-1)
            return lp + ladj_tau

        def to_con(u: torch.Tensor) -> Dict[str, torch.Tensor]:
            out = {f"theta[{j+1}]": u[:, j] for j in range(J)}
            out["mu"] = u[:, J]
            out["tau"] = _pos_transform(u[:, J + 1])[0]
            return out

        pnames = [f"theta[{j+1}]" for j in range(J)] + ["mu", "tau"]
        return TargetPosterior(posterior_name, "posteriordb", J + 2, log_prob, pnames, to_con, None, ref_draws, ref_draws is not None, is_non_gaussian=True)

    elif posterior_name == "eight_schools-eight_schools_noncentered":
        J = int(data["J"])
        y = torch.tensor(data["y"], device=device, dtype=dtype)
        sigma = torch.tensor(data["sigma"], device=device, dtype=dtype)

        def log_prob(u: torch.Tensor) -> torch.Tensor:
            theta_trans = u[:, :J]
            mu = u[:, J]
            tau, ladj_tau = _pos_transform(u[:, J + 1])
            theta = theta_trans * tau.unsqueeze(-1) + mu.unsqueeze(-1)
            lp = _normal_lpdf(theta_trans, 0.0, 1.0).sum(dim=-1)
            lp = lp + _normal_lpdf(mu, 0.0, 5.0)
            lp = lp + _cauchy_lpdf(tau, 0.0, 5.0) + math.log(2.0)
            lp = lp + _normal_lpdf(y.unsqueeze(0), theta, sigma.unsqueeze(0)).sum(dim=-1)
            return lp + ladj_tau

        def to_con(u: torch.Tensor) -> Dict[str, torch.Tensor]:
            theta_trans = u[:, :J]
            mu = u[:, J]
            tau = _pos_transform(u[:, J + 1])[0]
            theta = theta_trans * tau.unsqueeze(-1) + mu.unsqueeze(-1)
            out = {f"theta[{j+1}]": theta[:, j] for j in range(J)}
            out["mu"] = mu
            out["tau"] = tau
            return out

        pnames = [f"theta_trans[{j+1}]" for j in range(J)] + ["mu", "tau"]
        return TargetPosterior(posterior_name, "posteriordb", J + 2, log_prob, pnames, to_con, None, ref_draws, ref_draws is not None, is_non_gaussian=False)

    elif posterior_name == "GLMM_Poisson_data-GLMM_Poisson_model":
        n = int(data["n"])
        C = torch.tensor(data["C"], device=device, dtype=dtype)
        year = torch.tensor(data["year"], device=device, dtype=dtype)
        year2 = year * year
        year3 = year2 * year
        # u = [u_alpha, u_b1, u_b2, u_b3, eps[0..n-1], u_sigma] -> d = n + 5 = 45
        def log_prob(u: torch.Tensor) -> torch.Tensor:
            alpha, la = _bounded_transform(u[:, 0], -20.0, 20.0)
            b1, lb1 = _bounded_transform(u[:, 1], -10.0, 10.0)
            b2, lb2 = _bounded_transform(u[:, 2], -10.0, 10.0)
            b3, lb3 = _bounded_transform(u[:, 3], -10.0, 10.0)
            eps = u[:, 4 : 4 + n]
            sigma, ls = _bounded_transform(u[:, 4 + n], 0.0, 5.0)
            log_lam = (
                alpha.unsqueeze(-1)
                + b1.unsqueeze(-1) * year.unsqueeze(0)
                + b2.unsqueeze(-1) * year2.unsqueeze(0)
                + b3.unsqueeze(-1) * year3.unsqueeze(0)
                + eps
            )
            # Uniform priors on bounded intervals contribute constant log(1/(hi-lo))
            lp = -math.log(40.0) - 3.0 * math.log(20.0) - math.log(5.0)
            lp = lp + _poisson_log_lpmf(C.unsqueeze(0), log_lam).sum(dim=-1)
            lp = lp + _normal_lpdf(eps, 0.0, sigma.unsqueeze(-1)).sum(dim=-1)
            return lp + la + lb1 + lb2 + lb3 + ls

        pnames = ["alpha", "beta1", "beta2", "beta3"] + [f"eps[{i+1}]" for i in range(n)] + ["sigma"]
        return TargetPosterior(posterior_name, "posteriordb", n + 5, log_prob, pnames, None, None, ref_draws, False, is_non_gaussian=True)

    elif posterior_name == "GLM_Binomial_data-GLM_Binomial_model":
        C = torch.tensor(data["C"], device=device, dtype=dtype)
        N = torch.tensor(data["N"], device=device, dtype=dtype)
        year = torch.tensor(data["year"], device=device, dtype=dtype)
        year2 = year * year

        def log_prob(u: torch.Tensor) -> torch.Tensor:
            alpha, b1, b2 = u[:, 0], u[:, 1], u[:, 2]
            logit_p = alpha.unsqueeze(-1) + b1.unsqueeze(-1) * year.unsqueeze(0) + b2.unsqueeze(-1) * year2.unsqueeze(0)
            lp = _normal_lpdf(u, 0.0, 100.0).sum(dim=-1)
            lp = lp + _binomial_logit_lpmf(C.unsqueeze(0), N.unsqueeze(0), logit_p).sum(dim=-1)
            return lp

        return TargetPosterior(posterior_name, "posteriordb", 3, log_prob, ["alpha", "beta1", "beta2"], None, None, ref_draws, False, is_non_gaussian=False)

    elif posterior_name == "dogs-dogs_hierarchical":
        y_np = np.asarray(data["y"], dtype=np.float64)
        J, T = y_np.shape
        prev_shock = np.zeros((J, T), dtype=np.float64)
        prev_avoid = np.zeros((J, T), dtype=np.float64)
        for t in range(1, T):
            prev_shock[:, t] = prev_shock[:, t - 1] + y_np[:, t - 1]
            prev_avoid[:, t] = prev_avoid[:, t - 1] + (1.0 - y_np[:, t - 1])
        y_t = torch.tensor(y_np.reshape(-1), device=device, dtype=dtype)
        ps_t = torch.tensor(prev_shock.reshape(-1), device=device, dtype=dtype)
        pa_t = torch.tensor(prev_avoid.reshape(-1), device=device, dtype=dtype)

        def log_prob(u: torch.Tensor) -> torch.Tensor:
            # a, b in (0, 1)
            u0 = u[:, 0].clamp(-20.0, 20.0)
            u1 = u[:, 1].clamp(-20.0, 20.0)
            log_a = F.logsigmoid(u0)
            log_b = F.logsigmoid(u1)
            ladj = (F.logsigmoid(u0) + F.logsigmoid(-u0)) + (F.logsigmoid(u1) + F.logsigmoid(-u1))
            log_p = (log_a.unsqueeze(-1) * ps_t.unsqueeze(0) + log_b.unsqueeze(-1) * pa_t.unsqueeze(0)).clamp(-40.0, -1e-7)
            log_1mp = torch.log1p(-torch.exp(log_p).clamp_max(1.0 - 1e-7))
            ll = (y_t.unsqueeze(0) * log_p + (1.0 - y_t.unsqueeze(0)) * log_1mp).sum(dim=-1)
            return ll + ladj

        def to_con(u: torch.Tensor) -> Dict[str, torch.Tensor]:
            return {"a": torch.sigmoid(u[:, 0]), "b": torch.sigmoid(u[:, 1])}

        return TargetPosterior(posterior_name, "posteriordb", 2, log_prob, ["a", "b"], to_con, None, ref_draws, ref_draws is not None, is_non_gaussian=False)

    elif posterior_name == "dogs-dogs_log":
        y_np = np.asarray(data["y"], dtype=np.float64)
        J, T = y_np.shape
        n_avoid = np.zeros((J, T), dtype=np.float64)
        n_shock = np.zeros((J, T), dtype=np.float64)
        for t in range(1, T):
            n_avoid[:, t] = n_avoid[:, t - 1] + (1.0 - y_np[:, t - 1])
            n_shock[:, t] = n_shock[:, t - 1] + y_np[:, t - 1]
        y_t = torch.tensor(y_np.reshape(-1), device=device, dtype=dtype)
        na_t = torch.tensor(n_avoid.reshape(-1), device=device, dtype=dtype)
        ns_t = torch.tensor(n_shock.reshape(-1), device=device, dtype=dtype)

        def log_prob(u: torch.Tensor) -> torch.Tensor:
            b1, l1 = _bounded_transform(u[:, 0], -100.0, 0.0)
            b2, l2 = _bounded_transform(u[:, 1], 0.0, 100.0)
            logit_p = b1.unsqueeze(-1) * na_t.unsqueeze(0) + b2.unsqueeze(-1) * ns_t.unsqueeze(0)
            ll = _bernoulli_logit_lpmf(y_t.unsqueeze(0), logit_p).sum(dim=-1)
            return ll - 2.0 * math.log(100.0) + l1 + l2

        return TargetPosterior(posterior_name, "posteriordb", 2, log_prob, ["beta[1]", "beta[2]"], None, None, ref_draws, False, is_non_gaussian=False)

    elif posterior_name == "earnings-logearn_interaction":
        log_earn = torch.tensor(np.log(np.asarray(data["earn"], dtype=np.float64)), device=device, dtype=dtype)
        height = torch.tensor(data["height"], device=device, dtype=dtype)
        male = torch.tensor(data["male"], device=device, dtype=dtype)
        inter = height * male
        X = torch.stack([torch.ones_like(height), height, male, inter], dim=-1)  # (N, 4)

        def log_prob(u: torch.Tensor) -> torch.Tensor:
            beta = u[:, :4]
            sigma, ls = _pos_transform(u[:, 4])
            mu = beta @ X.T  # (B, N)
            ll = _normal_lpdf(log_earn.unsqueeze(0), mu, sigma.unsqueeze(-1)).sum(dim=-1)
            return ll + ls

        def to_con(u: torch.Tensor) -> Dict[str, torch.Tensor]:
            out = {f"beta[{i+1}]": u[:, i] for i in range(4)}
            out["sigma"] = _pos_transform(u[:, 4])[0]
            return out

        return TargetPosterior(posterior_name, "posteriordb", 5, log_prob, ["beta[1]", "beta[2]", "beta[3]", "beta[4]", "sigma"], to_con, None, ref_draws, ref_draws is not None, is_non_gaussian=False)

    elif posterior_name == "garch-garch11":
        y = torch.tensor(data["y"], device=device, dtype=dtype)
        T = int(data["T"])
        sigma1 = float(data["sigma1"])

        def log_prob(u: torch.Tensor) -> torch.Tensor:
            mu = u[:, 0]
            alpha0, l_a0 = _pos_transform(u[:, 1])
            alpha1, l_a1 = _bounded_transform(u[:, 2], 0.0, 1.0)
            # beta1 in (0, 1 - alpha1)
            u3 = u[:, 3].clamp(-25.0, 25.0)
            s3 = torch.sigmoid(u3)
            one_m_a1 = (1.0 - alpha1).clamp_min(1e-8)
            beta1 = one_m_a1 * s3
            l_b1 = torch.log(one_m_a1) + F.logsigmoid(u3) + F.logsigmoid(-u3)

            ll = _garch11_ll_jit(y, mu, alpha0, alpha1, beta1, sigma1)
            return ll + l_a0 + l_a1 + l_b1

        def to_con(u: torch.Tensor) -> Dict[str, torch.Tensor]:
            alpha0 = _pos_transform(u[:, 1])[0]
            alpha1 = _bounded_transform(u[:, 2], 0.0, 1.0)[0]
            beta1 = (1.0 - alpha1) * torch.sigmoid(u[:, 3].clamp(-25.0, 25.0))
            return {"mu": u[:, 0], "alpha0": alpha0, "alpha1": alpha1, "beta1": beta1}

        return TargetPosterior(posterior_name, "posteriordb", 4, log_prob, ["mu", "alpha0", "alpha1", "beta1"], to_con, None, ref_draws, ref_draws is not None, is_non_gaussian=True)

    elif posterior_name == "gp_pois_regr-gp_pois_regr":
        N = int(data["N"])
        x = torch.tensor(data["x"], device=device, dtype=dtype)
        k = torch.tensor(data["k"], device=device, dtype=dtype)
        dx2 = (x[:, None] - x[None, :]) ** 2  # (N, N)
        eye = torch.eye(N, device=device, dtype=dtype)

        def log_prob(u: torch.Tensor) -> torch.Tensor:
            rho, l_rho = _pos_transform(u[:, 0].clamp(-10.0, 10.0))
            alpha, l_alpha = _pos_transform(u[:, 1].clamp(-10.0, 10.0))
            f_tilde = u[:, 2 : 2 + N]
            rho2 = (rho * rho).clamp_min(1e-8)[:, None, None]
            alpha2 = (alpha * alpha).clamp_min(1e-8)[:, None, None]
            # Relative + absolute jitter guarantees SPD Cholesky even under extreme FP32 proposals
            jitter_rel = 1e-4 if dtype == torch.float32 else 1e-9
            jitter_abs = 1e-5 if dtype == torch.float32 else 1e-10
            cov = alpha2 * torch.exp(-0.5 * dx2.unsqueeze(0) / rho2) + (jitter_rel * alpha2 + jitter_abs) * eye.unsqueeze(0)
            L_cov = torch.linalg.cholesky(cov)
            f = torch.bmm(L_cov, f_tilde.unsqueeze(-1)).squeeze(-1)
            lp = _gamma_lpdf(rho, 25.0, 4.0)
            lp = lp + _normal_lpdf(alpha, 0.0, 2.0) + math.log(2.0)  # half-normal
            lp = lp + _normal_lpdf(f_tilde, 0.0, 1.0).sum(dim=-1)
            lp = lp + _poisson_log_lpmf(k.unsqueeze(0), f).sum(dim=-1)
            return lp + l_rho + l_alpha

        def to_con(u: torch.Tensor) -> Dict[str, torch.Tensor]:
            rho = _pos_transform(u[:, 0].clamp(-10.0, 10.0))[0]
            alpha = _pos_transform(u[:, 1].clamp(-10.0, 10.0))[0]
            f_tilde = u[:, 2 : 2 + N]
            rho2 = (rho * rho).clamp_min(1e-8)[:, None, None]
            alpha2 = (alpha * alpha).clamp_min(1e-8)[:, None, None]
            jitter_rel = 1e-4 if u.dtype == torch.float32 else 1e-9
            jitter_abs = 1e-5 if u.dtype == torch.float32 else 1e-10
            cov = alpha2 * torch.exp(-0.5 * dx2.unsqueeze(0) / rho2) + (jitter_rel * alpha2 + jitter_abs) * eye.unsqueeze(0)
            L_cov = torch.linalg.cholesky(cov)
            f = torch.bmm(L_cov, f_tilde.unsqueeze(-1)).squeeze(-1)
            out = {"rho": rho, "alpha": alpha}
            for i in range(N):
                out[f"f[{i+1}]"] = f[:, i]
            return out

        pnames = ["rho", "alpha"] + [f"f_tilde[{i+1}]" for i in range(N)]
        return TargetPosterior(posterior_name, "posteriordb", N + 2, log_prob, pnames, to_con, None, ref_draws, ref_draws is not None, is_non_gaussian=True)

    elif posterior_name == "arK-arK":
        K = int(data["K"])
        T = int(data["T"])
        y_np = np.asarray(data["y"], dtype=np.float64)
        # Design matrix for t = K..T-1: [1, y[t-1], ..., y[t-K]]
        Y_lag = np.zeros((T - K, K + 1), dtype=np.float64)
        Y_lag[:, 0] = 1.0
        for k_i in range(1, K + 1):
            Y_lag[:, k_i] = y_np[K - k_i : T - k_i]
        y_tgt = torch.tensor(y_np[K:], device=device, dtype=dtype)
        X_lag = torch.tensor(Y_lag, device=device, dtype=dtype)

        def log_prob(u: torch.Tensor) -> torch.Tensor:
            coef = u[:, : K + 1]  # [alpha, beta[1..K]]
            sigma, ls = _pos_transform(u[:, K + 1])
            mu = coef @ X_lag.T
            lp = _normal_lpdf(coef, 0.0, 10.0).sum(dim=-1)
            lp = lp + _cauchy_lpdf(sigma, 0.0, 2.5) + math.log(2.0)
            lp = lp + _normal_lpdf(y_tgt.unsqueeze(0), mu, sigma.unsqueeze(-1)).sum(dim=-1)
            return lp + ls

        def to_con(u: torch.Tensor) -> Dict[str, torch.Tensor]:
            out = {"alpha": u[:, 0]}
            for k_i in range(K):
                out[f"beta[{k_i+1}]"] = u[:, 1 + k_i]
            out["sigma"] = _pos_transform(u[:, K + 1])[0]
            return out

        pnames = ["alpha"] + [f"beta[{k_i+1}]" for k_i in range(K)] + ["sigma"]
        return TargetPosterior(posterior_name, "posteriordb", K + 2, log_prob, pnames, to_con, None, ref_draws, ref_draws is not None, is_non_gaussian=False)

    elif posterior_name == "diamonds-diamonds":
        Y = torch.tensor(data["Y"], device=device, dtype=dtype)
        X_raw = np.asarray(data["X"], dtype=np.float64)  # (N, K)
        Kc = X_raw.shape[1] - 1
        X_sub = X_raw[:, 1:]
        means_X = X_sub.mean(axis=0)
        Xc_np = X_sub - means_X
        Xc = torch.tensor(Xc_np, device=device, dtype=dtype)
        # u = [b[0..Kc-1], Intercept, log_sigma] -> d = Kc + 2 = 26
        def log_prob(u: torch.Tensor) -> torch.Tensor:
            b = u[:, :Kc]
            intercept = u[:, Kc]
            sigma, ls = _pos_transform(u[:, Kc + 1])
            lp = _normal_lpdf(b, 0.0, 1.0).sum(dim=-1)
            lp = lp + _student_t_lpdf(intercept, 3.0, 8.0, 10.0)
            lp = lp + _student_t_lpdf(sigma, 3.0, 0.0, 10.0) + math.log(2.0)
            mu = intercept.unsqueeze(-1) + b @ Xc.T
            lp = lp + _normal_lpdf(Y.unsqueeze(0), mu, sigma.unsqueeze(-1)).sum(dim=-1)
            return lp + ls

        def to_con(u: torch.Tensor) -> Dict[str, torch.Tensor]:
            out = {f"b[{i+1}]": u[:, i] for i in range(Kc)}
            out["Intercept"] = u[:, Kc]
            out["sigma"] = _pos_transform(u[:, Kc + 1])[0]
            return out

        pnames = [f"b[{i+1}]" for i in range(Kc)] + ["Intercept", "sigma"]
        return TargetPosterior(posterior_name, "posteriordb", Kc + 2, log_prob, pnames, to_con, None, ref_draws, ref_draws is not None, is_non_gaussian=False)

    elif posterior_name == "election88-election88_full":
        n_age = int(data["n_age"])
        n_edu = int(data["n_edu"])
        n_age_edu = int(data["n_age_edu"])
        n_state = int(data["n_state"])
        n_reg = int(data["n_region_full"])
        # 1-indexed in Stan -> 0-indexed in PyTorch
        age_idx = torch.tensor(np.asarray(data["age"], dtype=np.int64) - 1, device=device)
        edu_idx = torch.tensor(np.asarray(data["edu"], dtype=np.int64) - 1, device=device)
        ae_idx = torch.tensor(np.asarray(data["age_edu"], dtype=np.int64) - 1, device=device)
        st_idx = torch.tensor(np.asarray(data["state"], dtype=np.int64) - 1, device=device)
        reg_idx = torch.tensor(np.asarray(data["region_full"], dtype=np.int64) - 1, device=device)
        black = torch.tensor(data["black"], device=device, dtype=dtype)
        female = torch.tensor(data["female"], device=device, dtype=dtype)
        v_prev = torch.tensor(data["v_prev_full"], device=device, dtype=dtype)
        y = torch.tensor(data["y"], device=device, dtype=dtype)
        X_fix = torch.stack([torch.ones_like(black), black, female, v_prev, female * black], dim=-1)  # (N, 5)

        o_a = 0
        o_b = o_a + n_age
        o_c = o_b + n_edu
        o_d = o_c + n_age_edu
        o_e = o_d + n_state
        o_beta = o_e + n_reg
        o_sig = o_beta + 5
        d_tot = o_sig + 5  # 4+4+16+51+5+5+5 = 90

        def log_prob(u: torch.Tensor) -> torch.Tensor:
            a = u[:, o_a:o_b]
            b = u[:, o_b:o_c]
            c = u[:, o_c:o_d]
            d_eff = u[:, o_d:o_e]
            e = u[:, o_e:o_beta]
            beta = u[:, o_beta:o_sig]
            sigs, l_sigs = _bounded_transform(u[:, o_sig:d_tot], 0.0, 100.0)
            sa, sb, sc, sd, se = sigs[:, 0:1], sigs[:, 1:2], sigs[:, 2:3], sigs[:, 3:4], sigs[:, 4:5]

            y_hat = (
                beta @ X_fix.T
                + a[:, age_idx]
                + b[:, edu_idx]
                + c[:, ae_idx]
                + d_eff[:, st_idx]
                + e[:, reg_idx]
            )
            lp = (
                _normal_lpdf(a, 0.0, sa).sum(dim=-1)
                + _normal_lpdf(b, 0.0, sb).sum(dim=-1)
                + _normal_lpdf(c, 0.0, sc).sum(dim=-1)
                + _normal_lpdf(d_eff, 0.0, sd).sum(dim=-1)
                + _normal_lpdf(e, 0.0, se).sum(dim=-1)
                + _normal_lpdf(beta, 0.0, 100.0).sum(dim=-1)
                - 5.0 * math.log(100.0)
                + l_sigs.sum(dim=-1)
            )
            lp = lp + _bernoulli_logit_lpmf(y.unsqueeze(0), y_hat).sum(dim=-1)
            return lp

        pnames = (
            [f"a[{i+1}]" for i in range(n_age)]
            + [f"b[{i+1}]" for i in range(n_edu)]
            + [f"c[{i+1}]" for i in range(n_age_edu)]
            + [f"d[{i+1}]" for i in range(n_state)]
            + [f"e[{i+1}]" for i in range(n_reg)]
            + [f"beta[{i+1}]" for i in range(5)]
            + ["sigma_a", "sigma_b", "sigma_c", "sigma_d", "sigma_e"]
        )
        return TargetPosterior(posterior_name, "posteriordb", d_tot, log_prob, pnames, None, None, ref_draws, False, is_non_gaussian=True)

    elif posterior_name == "sblrc-blr":
        X = torch.tensor(data["X"], device=device, dtype=dtype)  # (N, D)
        y = torch.tensor(data["y"], device=device, dtype=dtype)
        D = int(data["D"])

        def log_prob(u: torch.Tensor) -> torch.Tensor:
            beta = u[:, :D]
            sigma, ls = _pos_transform(u[:, D])
            mu = beta @ X.T
            lp = _normal_lpdf(beta, 0.0, 10.0).sum(dim=-1)
            lp = lp + _normal_lpdf(sigma, 0.0, 10.0) + math.log(2.0)  # half-normal
            lp = lp + _normal_lpdf(y.unsqueeze(0), mu, sigma.unsqueeze(-1)).sum(dim=-1)
            return lp + ls

        def to_con(u: torch.Tensor) -> Dict[str, torch.Tensor]:
            out = {f"beta[{i+1}]": u[:, i] for i in range(D)}
            out["sigma"] = _pos_transform(u[:, D])[0]
            return out

        pnames = [f"beta[{i+1}]" for i in range(D)] + ["sigma"]
        return TargetPosterior(posterior_name, "posteriordb", D + 1, log_prob, pnames, to_con, None, ref_draws, ref_draws is not None, is_non_gaussian=False)

    elif posterior_name == "nes2000-nes":
        partyid7 = torch.tensor(data["partyid7"], device=device, dtype=dtype)
        real_ideo = torch.tensor(data["real_ideo"], device=device, dtype=dtype)
        race_adj = torch.tensor(data["race_adj"], device=device, dtype=dtype)
        educ1 = torch.tensor(data["educ1"], device=device, dtype=dtype)
        gender = torch.tensor(data["gender"], device=device, dtype=dtype)
        income = torch.tensor(data["income"], device=device, dtype=dtype)
        age_d = np.asarray(data["age_discrete"], dtype=np.int64)
        age30 = torch.tensor((age_d == 2).astype(np.float64), device=device, dtype=dtype)
        age45 = torch.tensor((age_d == 3).astype(np.float64), device=device, dtype=dtype)
        age65 = torch.tensor((age_d == 4).astype(np.float64), device=device, dtype=dtype)
        X = torch.stack([torch.ones_like(real_ideo), real_ideo, race_adj, age30, age45, age65, educ1, gender, income], dim=-1)  # (N, 9)

        def log_prob(u: torch.Tensor) -> torch.Tensor:
            beta = u[:, :9]
            sigma, ls = _pos_transform(u[:, 9])
            mu = beta @ X.T
            ll = _normal_lpdf(partyid7.unsqueeze(0), mu, sigma.unsqueeze(-1)).sum(dim=-1)
            return ll + ls

        def to_con(u: torch.Tensor) -> Dict[str, torch.Tensor]:
            out = {f"beta[{i+1}]": u[:, i] for i in range(9)}
            out["sigma"] = _pos_transform(u[:, 9])[0]
            return out

        pnames = [f"beta[{i+1}]" for i in range(9)] + ["sigma"]
        return TargetPosterior(posterior_name, "posteriordb", 10, log_prob, pnames, to_con, None, ref_draws, ref_draws is not None, is_non_gaussian=False)

    elif posterior_name == "low_dim_gauss_mix-low_dim_gauss_mix":
        y = torch.tensor(data["y"], device=device, dtype=dtype)  # (N,)
        # Stan ordered[2] mu: mu[1] = u0, mu[2] = u0 + exp(u1), Jacobian = u1
        # sigma[1], sigma[2] > 0: exp(u2), exp(u3), Jacobian = u2 + u3
        # theta in (0, 1): sigmoid(u4), Jacobian = log_sig(u4) + log_sig(-u4)
        def log_prob(u: torch.Tensor) -> torch.Tensor:
            mu1 = u[:, 0]
            delta, l_delta = _pos_transform(u[:, 1])
            mu2 = mu1 + delta
            s1, l_s1 = _pos_transform(u[:, 2])
            s2, l_s2 = _pos_transform(u[:, 3])
            theta, l_th = _bounded_transform(u[:, 4], 0.0, 1.0)
            lp = _normal_lpdf(mu1, 0.0, 2.0) + _normal_lpdf(mu2, 0.0, 2.0)
            lp = lp + _normal_lpdf(s1, 0.0, 2.0) + math.log(2.0) + _normal_lpdf(s2, 0.0, 2.0) + math.log(2.0)
            lp = lp + _beta_lpdf(theta, 5.0, 5.0)
            # log_mix(theta, N(y|mu1,s1), N(y|mu2,s2))
            log_th = F.logsigmoid(u[:, 4].clamp(-25.0, 25.0)).unsqueeze(-1)
            log_1mth = F.logsigmoid(-u[:, 4].clamp(-25.0, 25.0)).unsqueeze(-1)
            lp1 = log_th + _normal_lpdf(y.unsqueeze(0), mu1.unsqueeze(-1), s1.unsqueeze(-1))
            lp2 = log_1mth + _normal_lpdf(y.unsqueeze(0), mu2.unsqueeze(-1), s2.unsqueeze(-1))
            ll = torch.logaddexp(lp1, lp2).sum(dim=-1)
            return lp + ll + l_delta + l_s1 + l_s2 + l_th

        def to_con(u: torch.Tensor) -> Dict[str, torch.Tensor]:
            mu1 = u[:, 0]
            mu2 = mu1 + _pos_transform(u[:, 1])[0]
            s1 = _pos_transform(u[:, 2])[0]
            s2 = _pos_transform(u[:, 3])[0]
            theta = _bounded_transform(u[:, 4], 0.0, 1.0)[0]
            return {"mu[1]": mu1, "mu[2]": mu2, "sigma[1]": s1, "sigma[2]": s2, "theta": theta}

        return TargetPosterior(posterior_name, "posteriordb", 5, log_prob, ["mu[1]", "mu[2]", "sigma[1]", "sigma[2]", "theta"], to_con, None, ref_draws, ref_draws is not None, is_non_gaussian=True)

    elif posterior_name == "mcycle_gp-accel_gp":
        Y = torch.tensor(data["Y"], device=device, dtype=dtype)
        Xgp_1 = torch.tensor(data["Xgp_1"], device=device, dtype=dtype)  # (N, NB1)
        sl1 = torch.tensor(np.asarray(data["slambda_1"], dtype=np.float64).reshape(-1), device=device, dtype=dtype)  # (NB1,)
        Xgp_s = torch.tensor(data["Xgp_sigma_1"], device=device, dtype=dtype)
        sls = torch.tensor(np.asarray(data["slambda_sigma_1"], dtype=np.float64).reshape(-1), device=device, dtype=dtype)
        nb1 = int(data["NBgp_1"])
        nbs = int(data["NBgp_sigma_1"])
        sl1_sq = sl1 * sl1
        sls_sq = sls * sls
        # Parameters: [Intercept, log_sdgp_1, log_lscale_1, zgp_1[nb1], Intercept_sigma, log_sdgp_sigma_1, log_lscale_sigma_1, zgp_sigma_1[nbs]]
        d_tot = 3 + nb1 + 3 + nbs
        sqrt2pi = math.sqrt(2.0 * math.pi)

        def log_prob(u: torch.Tensor) -> torch.Tensor:
            intercept = u[:, 0]
            sdgp1, l_sd1 = _pos_transform(u[:, 1])
            lsc1, l_ls1 = _pos_transform(u[:, 2])
            zgp1 = u[:, 3 : 3 + nb1]
            o2 = 3 + nb1
            intercept_s = u[:, o2]
            sdgps, l_sds = _pos_transform(u[:, o2 + 1])
            lscs, l_lss = _pos_transform(u[:, o2 + 2])
            zgps = u[:, o2 + 3 : d_tot]

            # spd_cov_exp_quad (D=1): sdgp^2 * sqrt(2*pi) * lscale * exp(-0.5 * lscale^2 * slambda^2)
            # sqrt(spd) = sdgp * sqrt(sqrt(2*pi) * lscale) * exp(-0.25 * lscale^2 * slambda^2)
            diag_spd1 = sdgp1.unsqueeze(-1) * torch.sqrt((sqrt2pi * lsc1).clamp_min(1e-12)).unsqueeze(-1) * torch.exp((-0.25 * (lsc1 * lsc1).unsqueeze(-1) * sl1_sq.unsqueeze(0)).clamp(-40.0, 0.0))
            mu = intercept.unsqueeze(-1) + (diag_spd1 * zgp1) @ Xgp_1.T

            diag_spds = sdgps.unsqueeze(-1) * torch.sqrt((sqrt2pi * lscs).clamp_min(1e-12)).unsqueeze(-1) * torch.exp((-0.25 * (lscs * lscs).unsqueeze(-1) * sls_sq.unsqueeze(0)).clamp(-40.0, 0.0))
            log_sig = (intercept_s.unsqueeze(-1) + (diag_spds * zgps) @ Xgp_s.T).clamp(-15.0, 15.0)
            sig = torch.exp(log_sig)

            lp = _student_t_lpdf(intercept, 3.0, -13.0, 36.0)
            lp = lp + _student_t_lpdf(sdgp1, 3.0, 0.0, 36.0) + math.log(2.0)
            lp = lp + _normal_lpdf(zgp1, 0.0, 1.0).sum(dim=-1)
            lp = lp + _inv_gamma_lpdf(lsc1, 1.124909, 0.0177)
            lp = lp + _student_t_lpdf(intercept_s, 3.0, 0.0, 10.0)
            lp = lp + _student_t_lpdf(sdgps, 3.0, 0.0, 36.0) + math.log(2.0)
            lp = lp + _normal_lpdf(zgps, 0.0, 1.0).sum(dim=-1)
            lp = lp + _inv_gamma_lpdf(lscs, 1.124909, 0.0177)
            lp = lp + _normal_lpdf(Y.unsqueeze(0), mu, sig).sum(dim=-1)
            return lp + l_sd1 + l_ls1 + l_sds + l_lss

        def to_con(u: torch.Tensor) -> Dict[str, torch.Tensor]:
            o2 = 3 + nb1
            out = {
                "Intercept": u[:, 0],
                "sdgp_1": _pos_transform(u[:, 1])[0],
                "lscale_1": _pos_transform(u[:, 2])[0],
                "Intercept_sigma": u[:, o2],
                "sdgp_sigma_1": _pos_transform(u[:, o2 + 1])[0],
                "lscale_sigma_1": _pos_transform(u[:, o2 + 2])[0],
            }
            for i in range(nb1):
                out[f"zgp_1[{i+1}]"] = u[:, 3 + i]
            for i in range(nbs):
                out[f"zgp_sigma_1[{i+1}]"] = u[:, o2 + 3 + i]
            return out

        pnames = ["Intercept", "sdgp_1", "lscale_1"] + [f"zgp_1[{i+1}]" for i in range(nb1)] + ["Intercept_sigma", "sdgp_sigma_1", "lscale_sigma_1"] + [f"zgp_sigma_1[{i+1}]" for i in range(nbs)]
        return TargetPosterior(posterior_name, "posteriordb", d_tot, log_prob, pnames, to_con, None, ref_draws, ref_draws is not None, is_non_gaussian=True)

    else:
        raise ValueError(f"Unknown posteriordb target: {posterior_name}")


# ---------------------------------------------------------------------------
# 4 Real UCI / ADBench Bayesian Logistic Regression Posteriors
# ---------------------------------------------------------------------------

def build_uci_blr_target(
    npz_name: str,
    adbench_dir: str,
    prior_sd: float = 5.0,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.float32,
) -> TargetPosterior:
    device = torch.device(device)
    path = os.path.join(adbench_dir, f"{npz_name}.npz")
    raw = np.load(path, allow_pickle=True)
    X_np = np.asarray(raw["X"], dtype=np.float64)
    y_np = np.asarray(raw["y"], dtype=np.float64).reshape(-1)
    # Standardize features (zero mean, unit std with safe floor for constant cols) + intercept
    mu = X_np.mean(axis=0, keepdims=True)
    sd = X_np.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    X_std = (X_np - mu) / sd
    X_design = np.concatenate([np.ones((X_std.shape[0], 1)), X_std], axis=1)
    d = X_design.shape[1]
    X_t = torch.tensor(X_design, device=device, dtype=dtype)
    y_t = torch.tensor(y_np, device=device, dtype=dtype)

    def log_prob(u: torch.Tensor) -> torch.Tensor:
        logits = u @ X_t.T  # (B, N)
        ll = _bernoulli_logit_lpmf(y_t.unsqueeze(0), logits).sum(dim=-1)
        lp = _normal_lpdf(u, 0.0, prior_sd).sum(dim=-1)
        return ll + lp

    pnames = ["intercept"] + [f"w[{i+1}]" for i in range(d - 1)]
    return TargetPosterior(f"BLR_{npz_name}", "uci_blr", d, log_prob, pnames, None, None, None, False, is_non_gaussian=False)


# ---------------------------------------------------------------------------
# Canonical Analytical Targets (Exact Known logZ = 0)
# ---------------------------------------------------------------------------

def build_canonical_target(
    name: str,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.float32,
) -> TargetPosterior:
    device = torch.device(device)

    if name == "G27_Clean_N0I20":
        d = 20
        def log_prob(u: torch.Tensor) -> torch.Tensor:
            return -0.5 * (d * math.log(2.0 * math.pi) + (u * u).sum(dim=-1))
        return TargetPosterior(name, "canonical", d, log_prob, [f"x{i}" for i in range(d)], exact_logz=0.0, is_clean_g27=True)

    elif name == "Correlated_Gauss_d20_rho75":
        d = 20
        rho = 0.75
        cov = np.full((d, d), rho, dtype=np.float64)
        np.fill_diagonal(cov, 1.0)
        prec = np.linalg.inv(cov)
        sign, logdet = np.linalg.slogdet(cov)
        prec_t = torch.tensor(prec, device=device, dtype=dtype)
        log_c = -0.5 * (d * math.log(2.0 * math.pi) + float(logdet))
        def log_prob(u: torch.Tensor) -> torch.Tensor:
            quad = ((u @ prec_t) * u).sum(dim=-1)
            return log_c - 0.5 * quad
        return TargetPosterior(name, "canonical", d, log_prob, [f"x{i}" for i in range(d)], exact_logz=0.0)

    elif name.startswith("StudentT_"):
        # e.g., StudentT_df5_d20, StudentT_df3_d20, StudentT_df10_d20, StudentT_df5_d100
        parts = name.split("_")
        df = float(parts[1].replace("df", ""))
        d = int(parts[2].replace("d", ""))
        log_c = math.lgamma(0.5 * (df + d)) - math.lgamma(0.5 * df) - 0.5 * d * math.log(df * math.pi)
        def log_prob(u: torch.Tensor) -> torch.Tensor:
            r2 = (u * u).sum(dim=-1)
            return log_c - 0.5 * (df + d) * torch.log1p(r2 / df)
        return TargetPosterior(name, "canonical", d, log_prob, [f"x{i}" for i in range(d)], exact_logz=0.0, is_non_gaussian=True)

    elif name == "NealFunnel_d10":
        # Exact normalized Neal's Funnel: v ~ N(0, 3^2), x_k | v ~ N(0, exp(v)) for k=1..9
        d = 10
        def log_prob(u: torch.Tensor) -> torch.Tensor:
            v = u[:, 0].clamp(-20.0, 20.0)
            x = u[:, 1:]
            lp_v = _normal_lpdf(v, 0.0, 3.0)
            # x_k ~ N(0, exp(v)) => log_sd = 0.5 * v, inv_var = exp(-v)
            lp_x = (-0.5 * math.log(2.0 * math.pi) - 0.5 * v.unsqueeze(-1) - 0.5 * (x * x) * torch.exp(-v).unsqueeze(-1)).sum(dim=-1)
            return lp_v + lp_x
        return TargetPosterior(name, "canonical", d, log_prob, ["v"] + [f"x{i}" for i in range(1, d)], exact_logz=0.0, is_non_gaussian=True)

    elif name == "HeavyFunnel_t5_d10":
        # Exact normalized Heavy-Tailed Funnel:
        # v ~ N(0, 1.5^2), x_1..9 | v ~ Multivariate Student-t_5(0, exp(v) * I_9)
        d = 10
        df = 5.0
        dm1 = d - 1
        log_c_t = math.lgamma(0.5 * (df + dm1)) - math.lgamma(0.5 * df) - 0.5 * dm1 * math.log(df * math.pi)
        def log_prob(u: torch.Tensor) -> torch.Tensor:
            v = u[:, 0].clamp(-20.0, 20.0)
            x = u[:, 1:]
            lp_v = _normal_lpdf(v, 0.0, 1.5)
            r2_scaled = (x * x).sum(dim=-1) * torch.exp(-v)
            lp_x = log_c_t - 0.5 * dm1 * v - 0.5 * (df + dm1) * torch.log1p(r2_scaled / df)
            return lp_v + lp_x
        return TargetPosterior(name, "canonical", d, log_prob, ["v"] + [f"x{i}" for i in range(1, d)], exact_logz=0.0, is_non_gaussian=True)

    elif name == "RotatedFunnel_d10":
        # Non-axis-aligned orthogonal rotation of NealFunnel_d10 (exact logZ = 0)
        d = 10
        rng = np.random.default_rng(20261225)
        Q_np, _ = np.linalg.qr(rng.standard_normal((d, d)))
        Q_t = torch.tensor(Q_np, device=device, dtype=dtype)
        def log_prob(u: torch.Tensor) -> torch.Tensor:
            w = u @ Q_t  # orthogonal transform, |det Q| = 1
            v = w[:, 0].clamp(-20.0, 20.0)
            x = w[:, 1:]
            lp_v = _normal_lpdf(v, 0.0, 3.0)
            lp_x = (-0.5 * math.log(2.0 * math.pi) - 0.5 * v.unsqueeze(-1) - 0.5 * (x * x) * torch.exp(-v).unsqueeze(-1)).sum(dim=-1)
            return lp_v + lp_x
        return TargetPosterior(name, "canonical", d, log_prob, [f"r{i}" for i in range(d)], exact_logz=0.0, is_non_gaussian=True)

    elif name == "SpikedGauss_d500":
        # High-d d=500 Gaussian with r=5 random orthonormal spikes of variance 1/(1 - k*_j)
        # where k* = [0.90, 0.85, 0.80, 0.75, 0.70] (exact logZ = 0)
        d = 500
        r = 5
        k_stars = np.array([0.90, 0.85, 0.80, 0.75, 0.70], dtype=np.float64)
        vars_r = 1.0 / (1.0 - k_stars)
        rng = np.random.default_rng(42)
        V_np, _ = np.linalg.qr(rng.standard_normal((d, r)))
        V_t = torch.tensor(V_np, device=device, dtype=dtype)
        k_t = torch.tensor(k_stars, device=device, dtype=dtype)
        logdet = float(np.sum(np.log(vars_r)))
        log_c = -0.5 * (d * math.log(2.0 * math.pi) + logdet)
        def log_prob(u: torch.Tensor) -> torch.Tensor:
            uv = u @ V_t
            quad = (u * u).sum(dim=-1) - ((uv * uv) * k_t.unsqueeze(0)).sum(dim=-1)
            return log_c - 0.5 * quad
        return TargetPosterior(name, "canonical", d, log_prob, [f"x{i}" for i in range(d)], exact_logz=0.0)

    elif name == "Iso13_d500":
        # P0-3: Non-sparse isotropic bulk target N(0, 1.3 * I_500) (exact logZ = 0)
        d = 500
        v_bulk = 1.3
        log_c = -0.5 * d * math.log(2.0 * math.pi * v_bulk)
        def log_prob(u: torch.Tensor) -> torch.Tensor:
            return log_c - 0.5 * (u * u).sum(dim=-1) / v_bulk
        return TargetPosterior(name, "canonical", d, log_prob, [f"x{i}" for i in range(d)], exact_logz=0.0)

    elif name == "Bulk5Spikes_d500":
        # P0-3: Non-sparse bulk (var=1.3) + 5 spikes (vars = 1/(1-k*)) in d=500 (exact logZ = 0)
        d = 500
        r = 5
        v_bulk = 1.3
        k_stars = np.array([0.90, 0.85, 0.80, 0.75, 0.70], dtype=np.float64)
        vars_r = 1.0 / (1.0 - k_stars)
        rng = np.random.default_rng(105)
        V_np, _ = np.linalg.qr(rng.standard_normal((d, r)))
        V_t = torch.tensor(V_np, device=device, dtype=dtype)
        # Precision = (1/v_bulk) I + V diag(1/vars_r - 1/v_bulk) V^T
        delta_p = torch.tensor(1.0 / vars_r - 1.0 / v_bulk, device=device, dtype=dtype)
        logdet = (d - r) * math.log(v_bulk) + float(np.sum(np.log(vars_r)))
        log_c = -0.5 * (d * math.log(2.0 * math.pi) + logdet)
        def log_prob(u: torch.Tensor) -> torch.Tensor:
            uv = u @ V_t
            quad = (u * u).sum(dim=-1) / v_bulk + ((uv * uv) * delta_p.unsqueeze(0)).sum(dim=-1)
            return log_c - 0.5 * quad
        return TargetPosterior(name, "canonical", d, log_prob, [f"x{i}" for i in range(d)], exact_logz=0.0)

    elif name == "Gauss_d100_rho95":
        # P0-2: Pure Gaussian d=100, rho=0.95 (exact logZ = 0; verifies OLS residual tau_tail ~ 0)
        d = 100
        rho = 0.95
        cov = np.full((d, d), rho, dtype=np.float64)
        np.fill_diagonal(cov, 1.0)
        prec = np.linalg.inv(cov)
        _, logdet = np.linalg.slogdet(cov)
        prec_t = torch.tensor(prec, device=device, dtype=dtype)
        log_c = -0.5 * (d * math.log(2.0 * math.pi) + float(logdet))
        def log_prob(u: torch.Tensor) -> torch.Tensor:
            quad = ((u @ prec_t) * u).sum(dim=-1)
            return log_c - 0.5 * quad
        return TargetPosterior(name, "canonical", d, log_prob, [f"x{i}" for i in range(d)], exact_logz=0.0)

    elif name == "Corr_StudentT_df5_d20":
        # P0-2: Correlated Student-t(df=5, d=20, rho=0.75) (exact logZ = 0)
        d = 20
        df = 5.0
        rho = 0.75
        cov = np.full((d, d), rho, dtype=np.float64)
        np.fill_diagonal(cov, 1.0)
        prec = np.linalg.inv(cov)
        _, logdet = np.linalg.slogdet(cov)
        prec_t = torch.tensor(prec, device=device, dtype=dtype)
        log_c = math.lgamma(0.5 * (df + d)) - math.lgamma(0.5 * df) - 0.5 * d * math.log(df * math.pi) - 0.5 * float(logdet)
        def log_prob(u: torch.Tensor) -> torch.Tensor:
            q = ((u @ prec_t) * u).sum(dim=-1)
            return log_c - 0.5 * (df + d) * torch.log1p(q / df)
        return TargetPosterior(name, "canonical", d, log_prob, [f"x{i}" for i in range(d)], exact_logz=0.0, is_non_gaussian=True)

    elif name == "Banana_d10":
        # P0-1: Haario/Rosenbrock Banana (exact logZ = 0) — tests Clairaut false-positive funnel guard!
        # x0 ~ N(0, 2^2), x1 | x0 ~ N(0.15 * (x0^2 - 4), 1), x2..9 ~ N(0, I_8)
        d = 10
        def log_prob(u: torch.Tensor) -> torch.Tensor:
            x0 = u[:, 0]
            x1 = u[:, 1]
            xr = u[:, 2:]
            lp0 = _normal_lpdf(x0, 0.0, 2.0)
            lp1 = _normal_lpdf(x1, 0.15 * (x0 * x0 - 4.0), 1.0)
            lpr = _normal_lpdf(xr, 0.0, 1.0).sum(dim=-1)
            return lp0 + lp1 + lpr
        return TargetPosterior(name, "canonical", d, log_prob, [f"x{i}" for i in range(d)], exact_logz=0.0, is_non_gaussian=True)

    elif name == "Bimodal_delta55_d10":
        # P0-3: Medium-separation bimodal mixture 0.5 N(0, I) + 0.5 N(5.5 e1, I) (exact logZ = 0)
        d = 10
        shift = torch.zeros(d, device=device, dtype=dtype)
        shift[0] = 5.5
        def log_prob(u: torch.Tensor) -> torch.Tensor:
            lp1 = _normal_lpdf(u, 0.0, 1.0).sum(dim=-1)
            lp2 = _normal_lpdf(u - shift.unsqueeze(0), 0.0, 1.0).sum(dim=-1)
            return torch.logaddexp(lp1, lp2) - math.log(2.0)
        return TargetPosterior(name, "canonical", d, log_prob, [f"x{i}" for i in range(d)], exact_logz=0.0, is_non_gaussian=True)

    else:
        raise ValueError(f"Unknown canonical target: {name}")


# P1-5: All 12 Stage-0a posteriordb models have 100% official 10,000-draw reference_posteriors zips!
STAGE0A_POSTERIORDB_MODELS = [
    "eight_schools-eight_schools_centered",
    "eight_schools-eight_schools_noncentered",
    "dogs-dogs_hierarchical",
    "earnings-logearn_interaction",
    "garch-garch11",
    "gp_pois_regr-gp_pois_regr",
    "arK-arK",
    "diamonds-diamonds",
    "sblrc-blr",
    "mcycle_gp-accel_gp",
    "nes2000-nes",
    "low_dim_gauss_mix-low_dim_gauss_mix",
]

STAGE0A_UCI_BLR_MODELS = [
    "29_Pima",
    "4_breastw",
    "18_Ionosphere",
    "12_fault",
]
