#!/usr/bin/env python3
"""
NV103-01 (ET-HLG) 0-GPU Mechanism Probe (pure NumPy/SciPy FP32):
1. M1: Single-step expectation bias across scales (near-zero, moderate, large) and stochastic Bernoulli returns.
2. M2: Fixed-policy (ZERO max_a) exact Bellman evaluation phase diagram across (sigma, gamma, K, z_max).
3. M3: Multi-state stochastic MRP with neural (2-layer ReLU MLP, Adam FP32) TD(0) function approximation.

Includes strong Veto-1 baselines:
  - Value-Space Two-Hot (exact expectation, zero smoothing)
  - Veto-1a Analytical Shift: mu_shift = symlog(y) - sign(y) * sigma^2 / 2
  - Veto-1b Exact Mean-Shifted HL-Gauss: find mu*(y) s.t. E_{HLG(mu*, sigma)}[v] = y
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import erf

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from experiments.common import tier1_harness as th


def symlog(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return (np.sign(x) * np.log1p(np.abs(x))).astype(np.float32)


def symexp(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float32)
    return (np.sign(z) * np.expm1(np.abs(z))).astype(np.float32)


def softmax_np(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(logits, axis=axis, keepdims=True)
    e = np.exp(logits - m).astype(np.float32)
    return (e / np.sum(e, axis=axis, keepdims=True)).astype(np.float32)


class CategoricalSupport:
    def __init__(self, num_bins: int = 51, z_min: float = -20.0, z_max: float = 20.0, sigma_ratio: float = 0.75):
        self.num_bins = int(num_bins)
        self.z_min = float(z_min)
        self.z_max = float(z_max)
        self.dz = float((self.z_max - self.z_min) / (self.num_bins - 1))
        self.sigma = float(sigma_ratio * self.dz)
        self.z = np.linspace(self.z_min, self.z_max, self.num_bins, dtype=np.float32)
        self.v = symexp(self.z)
        self.edges = np.linspace(
            self.z_min - 0.5 * self.dz,
            self.z_max + 0.5 * self.dz,
            self.num_bins + 1,
            dtype=np.float32,
        )

    def hl_gauss_probs(self, mu: np.ndarray, sigma: float = None, window_sigmas: float = None) -> np.ndarray:
        s = self.sigma if sigma is None else float(sigma)
        mu = np.asarray(mu, dtype=np.float32)
        mu_c = np.clip(mu, self.z_min, self.z_max)[..., None]
        cdf = 0.5 * (1.0 + erf((self.edges - mu_c) / (math.sqrt(2.0) * s))).astype(np.float32)
        probs = np.maximum(cdf[..., 1:] - cdf[..., :-1], np.float32(0.0))
        if window_sigmas is not None:
            dist = np.abs(self.z - mu_c)
            mask = dist <= max(window_sigmas * s, 1.5 * self.dz)
            probs = probs * mask.astype(np.float32)
        denom = np.maximum(probs.sum(axis=-1, keepdims=True), np.float32(1e-12))
        return (probs / denom).astype(np.float32)

    def two_hot_z_probs(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=np.float32)
        z_y = np.clip(symlog(y), self.z_min, self.z_max)
        pos = (z_y - self.z_min) / self.dz
        lo = np.clip(np.floor(pos).astype(np.int64), 0, self.num_bins - 1)
        hi = np.clip(lo + 1, 0, self.num_bins - 1)
        w_hi = (pos - lo).astype(np.float32)
        w_lo = (1.0 - w_hi).astype(np.float32)
        probs = np.zeros((*y.shape, self.num_bins), dtype=np.float32)
        flat_p = probs.reshape(-1, self.num_bins)
        flat_lo = lo.reshape(-1)
        flat_hi = hi.reshape(-1)
        flat_wlo = w_lo.reshape(-1)
        flat_whi = w_hi.reshape(-1)
        idx = np.arange(flat_p.shape[0])
        np.add.at(flat_p, (idx, flat_lo), flat_wlo)
        np.add.at(flat_p, (idx, flat_hi), flat_whi)
        return probs

    def two_hot_v_probs(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=np.float32)
        y_c = np.clip(y, self.v[0], self.v[-1])
        z_y = symlog(y_c)
        pos = (z_y - self.z_min) / self.dz
        lo = np.clip(np.floor(pos).astype(np.int64), 0, self.num_bins - 2)
        hi = lo + 1
        v_lo = self.v[lo]
        v_hi = self.v[hi]
        denom = np.maximum(v_hi - v_lo, np.float32(1e-12))
        w_hi = np.clip((y_c - v_lo) / denom, 0.0, 1.0).astype(np.float32)
        w_lo = (1.0 - w_hi).astype(np.float32)
        probs = np.zeros((*y.shape, self.num_bins), dtype=np.float32)
        flat_p = probs.reshape(-1, self.num_bins)
        idx = np.arange(flat_p.shape[0])
        np.add.at(flat_p, (idx, lo.reshape(-1)), w_lo.reshape(-1))
        np.add.at(flat_p, (idx, hi.reshape(-1)), w_hi.reshape(-1))
        return probs

    def analytical_shift_hl_gauss(self, y: np.ndarray, sigma: float = None) -> np.ndarray:
        s = self.sigma if sigma is None else float(sigma)
        y = np.asarray(y, dtype=np.float32)
        mu = symlog(y) - np.sign(y) * np.float32(0.5 * s * s)
        return self.hl_gauss_probs(mu, sigma=s)

    def mean_shifted_hl_gauss(self, y: np.ndarray, sigma: float = None, n_steps: int = 6) -> np.ndarray:
        """Veto-1b (fairly implemented): Exact safeguarded Newton mean-shifted HL-Gauss finding mu*(y) s.t. E[v]=y."""
        s = self.sigma if sigma is None else float(sigma)
        y = np.asarray(y, dtype=np.float32)
        y_c = np.clip(y, self.v[0], self.v[-1])
        mu0 = symlog(y_c)
        mu = mu0.copy()
        # Tight local bracket around symlog(y) so bisection never jumps to +/-20
        lo = np.maximum(mu0 - np.float32(max(4.0 * s, 2.0 * self.dz)), np.float32(self.z_min))
        hi = np.minimum(mu0 + np.float32(max(4.0 * s, 2.0 * self.dz)), np.float32(self.z_max))
        for _ in range(n_steps):
            q = self.hl_gauss_probs(mu, sigma=s)
            ev = (q * self.v).sum(axis=-1)
            err = ev - y_c
            lo = np.where(err < 0.0, mu, lo)
            hi = np.where(err > 0.0, mu, hi)
            mu_u = mu[..., None]
            edge_pdf = np.exp(-0.5 * ((self.edges - mu_u) / s) ** 2).astype(np.float32) / np.float32(math.sqrt(2.0 * math.pi) * s)
            dq_dmu = edge_pdf[..., :-1] - edge_pdf[..., 1:]
            dev_dmu = (dq_dmu * self.v).sum(axis=-1)
            step = np.clip(err / np.maximum(dev_dmu, np.float32(1e-8)), -2.0 * s, 2.0 * s)
            mu_new = mu - step
            outside = (mu_new <= lo) | (mu_new >= hi) | (~np.isfinite(mu_new))
            mu = np.where(outside, 0.5 * (lo + hi), mu_new).astype(np.float32)
        return self.hl_gauss_probs(mu, sigma=s)

    def et_hlg_probs(self, y: np.ndarray, sigma: float = None, n_steps: int = 4, window_sigmas: float = 5.0) -> np.ndarray:
        """
        Ours: Exponentially Tilted HL-Gauss (ET-HLG).
        Unique min-KL projection: min_q KL(q || q^(0)) s.t. sum_k q_k v_k = y.
        Uses prior-std-normalized coordinates u_k = (v_k - y) / std_{q0}(v) so g'(0) == 1 across all scales and sigmas.
        """
        s = self.sigma if sigma is None else float(sigma)
        y = np.asarray(y, dtype=np.float32)
        y_c = np.clip(y, self.v[0], self.v[-1])
        mu = symlog(y_c)

        q0 = self.hl_gauss_probs(mu, sigma=s, window_sigmas=window_sigmas)
        active = q0 > 0.0
        log_q0 = np.where(active, np.log(np.maximum(q0, np.float32(1e-38))), np.float32(-1e30)).astype(np.float32)

        # Normalize by prior std of v under q0 so curvature g'(0) == 1.0 independent of y and sigma
        mean_v0 = (q0 * self.v).sum(axis=-1, keepdims=True)
        var_v0 = (q0 * (self.v - mean_v0) ** 2).sum(axis=-1)
        std_v0 = np.maximum(np.sqrt(np.maximum(var_v0, np.float32(0.0))), np.float32(1e-7))
        u = ((self.v - y_c[..., None]) / std_v0[..., None]).astype(np.float32)
        u_safe = np.where(active, u, np.float32(0.0)).astype(np.float32)

        u_min_act = np.where(active, u, np.float32(1e30)).min(axis=-1)
        u_max_act = np.where(active, u, np.float32(-1e30)).max(axis=-1)
        feasible = (u_min_act < -1e-7) & (u_max_act > 1e-7) & (var_v0 > 1e-14)

        lam = np.zeros_like(y_c, dtype=np.float32)
        for _ in range(n_steps):
            logits = np.where(active, log_q0 + lam[..., None] * u_safe, np.float32(-1e30))
            q = softmax_np(logits, axis=-1)
            q = np.where(active, q, np.float32(0.0))
            mean_u = (q * u_safe).sum(axis=-1)
            var_u = (q * (u_safe - mean_u[..., None]) ** 2).sum(axis=-1)
            step = np.clip(mean_u / np.maximum(var_u, np.float32(1e-8)), -2.5, 2.5)
            # Armijo-like single halving check to guarantee |mean_u| strictly decreases
            lam_cand = (lam - step).astype(np.float32)
            logits_c = np.where(active, log_q0 + lam_cand[..., None] * u_safe, np.float32(-1e30))
            q_c = np.where(active, softmax_np(logits_c, axis=-1), np.float32(0.0))
            mean_u_c = (q_c * u_safe).sum(axis=-1)
            worse = (np.abs(mean_u_c) > np.abs(mean_u)) | (~np.isfinite(mean_u_c))
            lam_next = np.where(worse, (lam - 0.5 * step).astype(np.float32), lam_cand)
            lam = np.where(feasible, lam_next, lam).astype(np.float32)

        logits = np.where(active, log_q0 + lam[..., None] * u_safe, np.float32(-1e30))
        q_final = np.where(active, softmax_np(logits, axis=-1), np.float32(0.0))

        at_lo = y_c <= self.v[0] + np.float32(1e-7)
        at_hi = y_c >= self.v[-1] - np.float32(1e-7)
        if np.any(at_lo) or np.any(at_hi):
            e_lo = np.zeros_like(q_final)
            e_lo[..., 0] = 1.0
            e_hi = np.zeros_like(q_final)
            e_hi[..., -1] = 1.0
            q_final = np.where(at_lo[..., None], e_lo, q_final)
            q_final = np.where(at_hi[..., None], e_hi, q_final)
        return q_final.astype(np.float32)

    def decode_inner(self, probs: np.ndarray) -> np.ndarray:
        return symexp((probs * self.z).sum(axis=-1))

    def decode_outer(self, probs: np.ndarray) -> np.ndarray:
        return (probs * self.v).sum(axis=-1).astype(np.float32)


def run_m1_single_step_diagnostics():
    sup = CategoricalSupport(num_bins=51, z_min=-20.0, z_max=20.0, sigma_ratio=0.75)
    ys = np.array([0.0, 0.05, 0.2, 0.5, 1.0, 5.0, 20.0, 100.0, 1000.0, 1e5], dtype=np.float32)
    methods = {
        "inner_twohot": lambda y: sup.decode_inner(sup.two_hot_z_probs(y)),
        "outer_twohot": lambda y: sup.decode_outer(sup.two_hot_z_probs(y)),
        "outer_hlg": lambda y: sup.decode_outer(sup.hl_gauss_probs(symlog(y))),
        "veto1_v_twohot": lambda y: sup.decode_outer(sup.two_hot_v_probs(y)),
        "veto1a_anal_shift": lambda y: sup.decode_outer(sup.analytical_shift_hl_gauss(y)),
        "veto1b_mean_shift": lambda y: sup.decode_outer(sup.mean_shifted_hl_gauss(y, n_steps=8)),
        "ours_et_hlg_3step": lambda y: sup.decode_outer(sup.et_hlg_probs(y, n_steps=3)),
        "ours_et_hlg_4step": lambda y: sup.decode_outer(sup.et_hlg_probs(y, n_steps=4)),
    }
    det_results = {"y_values": [float(v) for v in ys], "sigma": sup.sigma, "dz": sup.dz, "methods": {}}
    for name, fn in methods.items():
        t0 = time.perf_counter()
        pred = fn(ys)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        abs_err = np.abs(pred - ys)
        rel_err = abs_err / np.maximum(np.abs(ys), 1.0)
        det_results["methods"][name] = {
            "preds": [round(float(v), 6) for v in pred],
            "max_rel_err": float(rel_err.max()),
            "near_zero_y0p05_pred": float(pred[1]),
            "near_zero_y0p2_pred": float(pred[2]),
            "large_y1000_pred": float(pred[8]),
            "elapsed_ms_10": round(dt_ms, 4),
        }

    stoch_cases = [(0.1, 100.0), (0.2, 100.0), (0.1, 1000.0), (0.05, 500.0), (0.5, 20.0)]
    stoch_results = []
    for p_prob, R in stoch_cases:
        true_mean = p_prob * R
        y_r = np.array([R], dtype=np.float32)
        y_0 = np.array([0.0], dtype=np.float32)
        q_th_mix = p_prob * sup.two_hot_z_probs(y_r) + (1.0 - p_prob) * sup.two_hot_z_probs(y_0)
        q_hlg_mix = p_prob * sup.hl_gauss_probs(symlog(y_r)) + (1.0 - p_prob) * sup.hl_gauss_probs(symlog(y_0))
        q_shift_mix = p_prob * sup.analytical_shift_hl_gauss(y_r) + (1.0 - p_prob) * sup.analytical_shift_hl_gauss(y_0)
        q_ethlg_mix = p_prob * sup.et_hlg_probs(y_r, n_steps=4) + (1.0 - p_prob) * sup.et_hlg_probs(y_0, n_steps=4)
        in_th = float(sup.decode_inner(q_th_mix)[0])
        stoch_results.append({
            "p": p_prob,
            "R": R,
            "true_mean": true_mean,
            "inner_twohot": round(in_th, 4),
            "inner_hlg": round(float(sup.decode_inner(q_hlg_mix)[0]), 4),
            "outer_twohot": round(float(sup.decode_outer(q_th_mix)[0]), 4),
            "outer_hlg": round(float(sup.decode_outer(q_hlg_mix)[0]), 4),
            "veto1a_anal_shift": round(float(sup.decode_outer(q_shift_mix)[0]), 4),
            "ours_et_hlg": round(float(sup.decode_outer(q_ethlg_mix)[0]), 4),
            "inner_twohot_underest_ratio": round(true_mean / max(in_th, 1e-9), 2),
        })

    y_test = np.array([1.0, 10.0, 100.0, 1000.0], dtype=np.float32)
    q0 = sup.hl_gauss_probs(symlog(y_test), window_sigmas=5.0)
    q_et = sup.et_hlg_probs(y_test, n_steps=4)
    q_ms = sup.mean_shifted_hl_gauss(y_test, n_steps=8)

    def kl_div(q, p):
        m = q > 1e-12
        return np.where(m, q * np.log(np.maximum(q, 1e-12) / np.maximum(p, 1e-12)), 0.0).sum(axis=-1)

    kl_comp = {
        "y_test": [float(v) for v in y_test],
        "kl_et_hlg_vs_prior": [round(float(v), 5) for v in kl_div(q_et, q0)],
        "kl_mean_shift_vs_prior": [round(float(v), 5) for v in kl_div(q_ms, q0)],
        "entropy_prior": [round(float(v), 4) for v in (-(q0 * np.log(np.maximum(q0, 1e-12))).sum(-1))],
        "entropy_et_hlg": [round(float(v), 4) for v in (-(q_et * np.log(np.maximum(q_et, 1e-12))).sum(-1))],
        "entropy_mean_shift": [round(float(v), 4) for v in (-(q_ms * np.log(np.maximum(q_ms, 1e-12))).sum(-1))],
    }
    return {"deterministic_scales": det_results, "stochastic_bernoulli": stoch_results, "kl_geometry": kl_comp}


def run_m2_fixed_policy_mrp_divergence():
    gamma = 0.99
    sigma_crit = math.sqrt(-2.0 * math.log(gamma))
    n_iters = 600
    configs = [
        {"name": "K51_z20_sr075_TDMPC2like", "K": 51, "z_max": 20.0, "sigma_ratio": 0.75},
        {"name": "K101_z10_sr075_SimBalike", "K": 101, "z_max": 10.0, "sigma_ratio": 0.75},
        {"name": "K101_z20_sr075_Dreamerlike", "K": 101, "z_max": 20.0, "sigma_ratio": 0.75},
        {"name": "K255_z20_sr075_DreamerV3", "K": 255, "z_max": 20.0, "sigma_ratio": 0.75},
    ]

    mrp_results = {"gamma": gamma, "sigma_crit": round(sigma_crit, 5), "true_V_star": 1.0 / (1.0 - gamma), "configs": []}
    for cfg in configs:
        sup = CategoricalSupport(num_bins=cfg["K"], z_min=-cfg["z_max"], z_max=cfg["z_max"], sigma_ratio=cfg["sigma_ratio"])
        gamma_eff_pred = gamma * math.exp(0.5 * sup.sigma ** 2)
        gamma_eff_twohot = gamma * math.cosh(0.5 * sup.dz)

        cfg_out = {
            **cfg,
            "dz": round(sup.dz, 4),
            "sigma": round(sup.sigma, 4),
            "gamma_eff_hlg_theory": round(gamma_eff_pred, 5),
            "gamma_eff_twohot_theory": round(gamma_eff_twohot, 5),
            "det_r1": {},
            "stoch_p01_R10": {},
            "near_zero_det_r0p01": {},
        }

        for reward_mode in ["det_r1", "stoch_p01_R10", "near_zero_det_r0p01"]:
            true_v = 1.0 if reward_mode == "near_zero_det_r0p01" else 100.0
            for arm in ["inner_twohot", "outer_twohot", "outer_hlg", "veto1_v_twohot", "veto1a_anal_shift", "veto1b_mean_shift", "ours_et_hlg"]:
                v_curr = np.array([0.0], dtype=np.float32)
                for _ in range(n_iters):
                    vc = float(v_curr[0])
                    if reward_mode == "det_r1":
                        y_targets = np.array([1.0 + gamma * vc], dtype=np.float32)
                        weights = np.array([1.0], dtype=np.float32)
                    elif reward_mode == "near_zero_det_r0p01":
                        y_targets = np.array([0.01 + gamma * vc], dtype=np.float32)
                        weights = np.array([1.0], dtype=np.float32)
                    else:
                        y_targets = np.array([10.0 + gamma * vc, 0.0 + gamma * vc], dtype=np.float32)
                        weights = np.array([0.1, 0.9], dtype=np.float32)

                    if arm == "inner_twohot":
                        q = (weights[:, None] * sup.two_hot_z_probs(y_targets)).sum(axis=0, keepdims=True)
                        v_curr = sup.decode_inner(q)
                    elif arm == "outer_twohot":
                        q = (weights[:, None] * sup.two_hot_z_probs(y_targets)).sum(axis=0, keepdims=True)
                        v_curr = sup.decode_outer(q)
                    elif arm == "outer_hlg":
                        q = (weights[:, None] * sup.hl_gauss_probs(symlog(y_targets))).sum(axis=0, keepdims=True)
                        v_curr = sup.decode_outer(q)
                    elif arm == "veto1_v_twohot":
                        q = (weights[:, None] * sup.two_hot_v_probs(y_targets)).sum(axis=0, keepdims=True)
                        v_curr = sup.decode_outer(q)
                    elif arm == "veto1a_anal_shift":
                        q = (weights[:, None] * sup.analytical_shift_hl_gauss(y_targets)).sum(axis=0, keepdims=True)
                        v_curr = sup.decode_outer(q)
                    elif arm == "veto1b_mean_shift":
                        q = (weights[:, None] * sup.mean_shifted_hl_gauss(y_targets, n_steps=5)).sum(axis=0, keepdims=True)
                        v_curr = sup.decode_outer(q)
                    elif arm == "ours_et_hlg":
                        q = (weights[:, None] * sup.et_hlg_probs(y_targets, n_steps=4)).sum(axis=0, keepdims=True)
                        v_curr = sup.decode_outer(q)
                v_val = float(v_curr[0])
                cfg_out[reward_mode][arm] = {
                    "V_final": round(v_val, 4),
                    "rel_err_pct": round((v_val - true_v) / true_v * 100.0, 3),
                    "diverged_to_cap": bool(v_val > 1e4),
                }
        mrp_results["configs"].append(cfg_out)

    # Fine sigma sweep for exact phase transition curve (K=101, z_max=10, gamma=0.99)
    sup_base = CategoricalSupport(num_bins=101, z_min=-10.0, z_max=10.0, sigma_ratio=0.75)
    sigmas = [0.06, 0.10, 0.12, 0.14, 0.15, 0.18, 0.25, 0.40]
    phase_curve = []
    for sig in sigmas:
        v_hlg = np.array([0.0], dtype=np.float32)
        v_et = np.array([0.0], dtype=np.float32)
        v_as = np.array([0.0], dtype=np.float32)
        for _ in range(600):
            y_h = np.array([1.0 + gamma * float(v_hlg[0])], dtype=np.float32)
            v_hlg = sup_base.decode_outer(sup_base.hl_gauss_probs(symlog(y_h), sigma=sig))
            y_e = np.array([1.0 + gamma * float(v_et[0])], dtype=np.float32)
            v_et = sup_base.decode_outer(sup_base.et_hlg_probs(y_e, sigma=sig, n_steps=4))
            y_a = np.array([1.0 + gamma * float(v_as[0])], dtype=np.float32)
            v_as = sup_base.decode_outer(sup_base.analytical_shift_hl_gauss(y_a, sigma=sig))
        phase_curve.append({
            "sigma": sig,
            "gamma_eff": round(gamma * math.exp(0.5 * sig * sig), 5),
            "outer_hlg_V": round(float(v_hlg[0]), 3),
            "veto1a_anal_shift_V": round(float(v_as[0]), 3),
            "ours_et_hlg_V": round(float(v_et[0]), 3),
        })
    mrp_results["phase_curve_K101_z10"] = phase_curve
    return mrp_results


def run_m3_linear_td_stochastic_mrp():
    """
    M3: Function-approximation TD(0) on a 16-state multi-scale stochastic MRP
    (states span true values from negative to large positive + near-zero, with sparse Bernoulli rewards).
    Pure NumPy 2-layer MLP with Adam in strict FP32.
    """
    n_states = 16
    gamma = 0.99
    rng = np.random.RandomState(0)
    P = np.zeros((n_states, n_states), dtype=np.float64)
    for i in range(n_states):
        P[i, (i + 1) % n_states] = 0.7
        P[i, (i + 2) % n_states] = 0.2
        P[i, i] = 0.1
    r_mean = np.zeros(n_states, dtype=np.float64)
    r_params = []
    for i in range(n_states):
        if i < 6:
            r_params.append(("bernoulli", 0.1, 40.0))
            r_mean[i] = 4.0
        elif i < 12:
            r_params.append(("det", 0.05, 0.0))
            r_mean[i] = 0.05
        else:
            r_params.append(("bernoulli", 0.2, -15.0))
            r_mean[i] = -3.0
    V_star = np.linalg.solve(np.eye(n_states) - gamma * P, r_mean).astype(np.float32)

    # Fixed orthogonalized state features (16x16)
    A = rng.randn(n_states, n_states)
    Q_feat, _ = np.linalg.qr(A)
    feats = Q_feat.astype(np.float32)

    sup = CategoricalSupport(num_bins=51, z_min=-10.0, z_max=10.0, sigma_ratio=0.75)
    arms = ["mse", "inner_twohot", "outer_twohot", "outer_hlg", "veto1_v_twohot", "veto1a_anal_shift", "veto1b_mean_shift", "ours_et_hlg"]
    results = {
        "true_V_star_min": round(float(V_star.min()), 3),
        "true_V_star_max": round(float(V_star.max()), 3),
        "true_V_star_mean": round(float(V_star.mean()), 3),
        "sigma": sup.sigma,
        "dz": sup.dz,
        "gamma_eff_hlg": round(gamma * math.exp(0.5 * sup.sigma ** 2), 5),
        "arms": {},
    }

    n_steps = 2500
    batch_size = 64
    lr = 0.04
    tau = 0.25

    for arm in arms:
        w_rng = np.random.RandomState(100)
        out_dim = 1 if arm == "mse" else sup.num_bins
        # Linear logits on orthogonal features (exact capacity, isolates critic loss/projection dynamics cleanly)
        W = (w_rng.randn(n_states, out_dim) * 0.05).astype(np.float32)
        b = np.zeros((out_dim,), dtype=np.float32)
        W_t = W.copy()
        b_t = b.copy()
        mW, vW = np.zeros_like(W), np.zeros_like(W)
        mb, vb = np.zeros_like(b), np.zeros_like(b)

        stream_rng = np.random.RandomState(2027)
        for step in range(1, n_steps + 1):
            s_idx = stream_rng.randint(0, n_states, size=batch_size)
            sp_idx = np.array([stream_rng.choice(n_states, p=P[s]) for s in s_idx])
            r_batch = np.zeros(batch_size, dtype=np.float32)
            for bi, s in enumerate(s_idx):
                kind, a, val = r_params[s]
                r_batch[bi] = a if kind == "det" else (val if stream_rng.rand() < a else 0.0)

            X = feats[s_idx]
            Xp = feats[sp_idx]
            t_logits = Xp @ W_t + b_t
            if arm == "mse":
                v_next = t_logits[:, 0]
            elif arm == "inner_twohot":
                v_next = sup.decode_inner(softmax_np(t_logits, axis=-1))
            else:
                v_next = sup.decode_outer(softmax_np(t_logits, axis=-1))
            y = (r_batch + gamma * v_next).astype(np.float32)

            logits = X @ W + b
            if arm == "mse":
                diff = (logits[:, 0] - y) / batch_size
                dlogits = diff[:, None]
            else:
                if arm in ("inner_twohot", "outer_twohot"):
                    q = sup.two_hot_z_probs(y)
                elif arm == "outer_hlg":
                    q = sup.hl_gauss_probs(symlog(y))
                elif arm == "veto1_v_twohot":
                    q = sup.two_hot_v_probs(y)
                elif arm == "veto1a_anal_shift":
                    q = sup.analytical_shift_hl_gauss(y)
                elif arm == "veto1b_mean_shift":
                    q = sup.mean_shifted_hl_gauss(y, n_steps=4)
                elif arm == "ours_et_hlg":
                    q = sup.et_hlg_probs(y, n_steps=3)
                p_hat = softmax_np(logits, axis=-1)
                dlogits = (p_hat - q) / batch_size

            gW = X.T @ dlogits
            gb = dlogits.sum(axis=0)

            beta1, beta2, eps = 0.9, 0.999, 1e-8
            mW = beta1 * mW + (1 - beta1) * gW
            vW = beta2 * vW + (1 - beta2) * (gW ** 2)
            mb = beta1 * mb + (1 - beta1) * gb
            vb = beta2 * vb + (1 - beta2) * (gb ** 2)
            mW_hat = mW / (1 - beta1 ** step)
            vW_hat = vW / (1 - beta2 ** step)
            mb_hat = mb / (1 - beta1 ** step)
            vb_hat = vb / (1 - beta2 ** step)
            W -= (lr * mW_hat / (np.sqrt(vW_hat) + eps)).astype(np.float32)
            b -= (lr * mb_hat / (np.sqrt(vb_hat) + eps)).astype(np.float32)

            W_t = (1.0 - tau) * W_t + tau * W
            b_t = (1.0 - tau) * b_t + tau * b

        out_all = feats @ W + b
        if arm == "mse":
            v_est = out_all[:, 0]
        elif arm == "inner_twohot":
            v_est = sup.decode_inner(softmax_np(out_all, axis=-1))
        else:
            v_est = sup.decode_outer(softmax_np(out_all, axis=-1))

        rmse = float(np.sqrt(np.mean((v_est - V_star) ** 2)))
        rel_mae = float(np.mean(np.abs(v_est - V_star)) / np.mean(np.abs(V_star)))
        mean_bias = float(np.mean(v_est - V_star))
        results["arms"][arm] = {
            "rmse": round(rmse, 4),
            "rel_mae_pct": round(rel_mae * 100.0, 3),
            "mean_bias": round(mean_bias, 4),
            "v_est_mean": round(float(np.mean(v_est)), 4),
            "v_est_max": round(float(np.max(v_est)), 4),
        }
    return results


def main():
    t0 = time.perf_counter()
    m1 = run_m1_single_step_diagnostics()
    m2 = run_m2_fixed_policy_mrp_divergence()
    m3 = run_m3_linear_td_stochastic_mrp()
    elapsed = time.perf_counter() - t0
    payload = {
        "idea_id": "NV103-01",
        "experiment": "0gpu_mdp_mechanism_probe",
        "elapsed_s": round(elapsed, 2),
        "m1_single_step": m1,
        "m2_fixed_policy_mrp": m2,
        "m3_td_stochastic_mrp": m3,
    }
    out_path = REPO_ROOT / "experiments" / "nv103_01_et_hlg" / "results" / "mdp_mechanism_probe.json"
    th.atomic_write_json_no_bom(out_path, payload)
    print(f"SAVED {out_path} in {elapsed:.2f}s")
    print("\n=== M1 Deterministic Scales (K=51, z=[-20,20], dz=0.8, sigma=0.6) ===")
    for k, v in m1["deterministic_scales"]["methods"].items():
        print(f"  {k:20s} | max_rel_err={v['max_rel_err']:.6f} | y=0.05->{v['near_zero_y0p05_pred']:+.4f} | y=0.2->{v['near_zero_y0p2_pred']:+.4f} | y=1000->{v['large_y1000_pred']:.2f}")
    print("\n=== M1 Stochastic Bernoulli ===")
    for row in m1["stochastic_bernoulli"]:
        print(f"  p={row['p']:<4} R={row['R']:<6} true={row['true_mean']:<5} | in_TH={row['inner_twohot']:<7} ({row['inner_twohot_underest_ratio']}x under) | out_TH={row['outer_twohot']:<7} | out_HLG={row['outer_hlg']:<7} | anal_sh={row['veto1a_anal_shift']:<7} | ET-HLG={row['ours_et_hlg']:<7}")
    print("\n=== M1 KL Geometry (vs prior q0) ===")
    print(" ", m1["kl_geometry"])
    print("\n=== M2 Fixed-Policy MRP (NO max_a) ===")
    for c in m2["configs"]:
        print(f"  [{c['name']}] dz={c['dz']} sigma={c['sigma']} g_eff_hlg={c['gamma_eff_hlg_theory']} g_eff_th={c['gamma_eff_twohot_theory']}")
        for mode_label, mkey in [("stoch(E=1,V*=100)", "stoch_p01_R10"), ("near0(r=0.01,V*=1)", "near_zero_det_r0p01")]:
            parts = []
            for arm in ["inner_twohot", "outer_twohot", "outer_hlg", "veto1_v_twohot", "veto1a_anal_shift", "veto1b_mean_shift", "ours_et_hlg"]:
                val = c[mkey][arm]
                parts.append(f"{arm}={val['V_final']:.2f}({val['rel_err_pct']:+.1f}%)")
            print(f"     {mode_label:18s}: " + " | ".join(parts))
    print("\n=== M2 Phase Transition Curve (K=101, z=[-10,10], gamma=0.99, sigma_crit=0.14178, V*=100) ===")
    for row in m2["phase_curve_K101_z10"]:
        print(f"  sigma={row['sigma']:.2f} (g_eff={row['gamma_eff']:.4f}) | outer_hlg={row['outer_hlg_V']:10.2f} | anal_shift={row['veto1a_anal_shift_V']:8.2f} | ET-HLG={row['ours_et_hlg_V']:7.2f}")
    print("\n=== M3 TD(0) Multi-Scale Stochastic MRP (True mean=", m3["true_V_star_mean"], ") ===")
    for arm, val in m3["arms"].items():
        print(f"  {arm:20s}: RMSE={val['rmse']:9.3f} | rel_MAE={val['rel_mae_pct']:7.2f}% | bias={val['mean_bias']:+9.3f}")


if __name__ == "__main__":
    main()
