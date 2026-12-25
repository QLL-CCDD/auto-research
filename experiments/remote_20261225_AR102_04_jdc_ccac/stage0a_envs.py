#!/usr/bin/env python3
"""Analytical martingale MDP and controllable multi-constraint stochastic budget MDPs for AR102-04 Phase 0 & Stage-0a.

All environments enforce:
- Strictly non-negative physical step costs c_{k,t} >= 0 and positive budgets B_k > 0
- Strictly non-terminating fixed horizon T (terminated=False, truncated=(t==T)) -> zero early-termination suicide hacking
- Zero t=0 side-channel leakage across hidden disturbance regimes (assert_zero_t0_leakage compatible)
- Exact augmented state bar_s_t = (s_t, clip(z_t / B, -1, 1), (T - t) / T)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# 1. Exact Finite-Horizon Discrete Analytical MDP (Phase 0 Theorem 1 Proof)
# ---------------------------------------------------------------------------
class AnalyticalMartingaleMDP:
    """Small exact discrete-cost stochastic MDP (T=6, m=3) permitting exact DP & convolution verification."""

    def __init__(self, horizon: int = 6, copula_mode: str = "neg_corr") -> None:
        self.T = int(horizon)
        self.m = 3
        self.budgets = np.array([3.0, 3.0, 3.0], dtype=np.float64)
        self.copula_mode = copula_mode
        # 4 discrete stochastic outcomes per (state in {0,1}, action in {0,1}) with integer half-unit costs
        # Costs are integer multiples of 0.5 so exact DP state space over z_t is finite and exact!
        if copula_mode == "pos_corr":
            # All 3 channels surge together
            self.cost_outcomes = {
                (0, 0): [(0.70, (0.0, 0.0, 0.0), 0), (0.30, (1.0, 1.0, 1.0), 1)],
                (0, 1): [(0.50, (0.5, 0.5, 0.5), 0), (0.50, (1.0, 1.0, 1.0), 1)],
                (1, 0): [(0.60, (0.0, 0.0, 0.0), 0), (0.40, (1.0, 1.0, 1.0), 1)],
                (1, 1): [(0.35, (0.5, 0.5, 0.5), 0), (0.65, (1.5, 1.5, 1.5), 1)],
            }
        elif copula_mode == "neg_corr":
            # Mutually exclusive / anti-correlated channel spikes
            self.cost_outcomes = {
                (0, 0): [
                    (0.40, (0.0, 0.0, 0.0), 0),
                    (0.20, (1.5, 0.0, 0.0), 1),
                    (0.20, (0.0, 1.5, 0.0), 0),
                    (0.20, (0.0, 0.0, 1.5), 1),
                ],
                (0, 1): [
                    (0.25, (1.5, 0.0, 0.0), 1),
                    (0.25, (0.0, 1.5, 0.0), 1),
                    (0.25, (0.0, 0.0, 1.5), 0),
                    (0.25, (0.5, 0.5, 0.5), 0),
                ],
                (1, 0): [
                    (0.35, (0.0, 0.0, 0.0), 0),
                    (0.25, (1.5, 0.0, 0.0), 0),
                    (0.20, (0.0, 1.5, 0.0), 1),
                    (0.20, (0.0, 0.0, 1.5), 1),
                ],
                (1, 1): [
                    (0.35, (1.5, 0.0, 0.0), 1),
                    (0.35, (0.0, 1.5, 0.0), 0),
                    (0.30, (0.0, 0.0, 1.5), 1),
                ],
            }
        else:
            raise ValueError(f"Unknown copula_mode: {copula_mode}")

    def verify_martingale_identity_exact(self) -> dict[str, Any]:
        """Exact backward DP comparing first-crossing indicator Q vs A_t * P(Z_C > z_t) across all (t, s, z, a).

        Includes BOTH feasible (A_t=1), already-violated (A_t=0), and mixed marginal feasibility
        (A_{1,t}=0, A_{2,t}=1) states to prove exact separation of A_t and A_{k,t}.
        """
        # Use a non-trivial budget-dependent deterministic policy pi(t, s, z):
        # play action 1 if min_k z_k >= 1.5 else action 0 (time- and budget-dependent!)
        def policy(t: int, s: int, z: tuple[float, float, float]) -> int:
            return 1 if min(z) >= 1.5 and (t % 2 == 0 or s == 0) else 0

        # Memoized exact DP for first-crossing expected value (joint & each marginal k)
        dp_v_memo: dict[tuple[int, int, tuple[float, float, float]], tuple[float, tuple[float, ...]]] = {}

        def dp_q(t: int, s: int, z: tuple[float, float, float], a: int) -> tuple[float, tuple[float, ...]]:
            alive_j = 1.0 if min(z) >= 0.0 else 0.0
            alive_m = tuple(1.0 if zk >= 0.0 else 0.0 for zk in z)
            q_j = 0.0
            q_m = [0.0] * self.m
            for prob, c, ns in self.cost_outcomes[(s, a)]:
                nz = (round(z[0] - c[0], 6), round(z[1] - c[1], 6), round(z[2] - c[2], 6))
                fc_j = 1.0 if (alive_j > 0.5 and min(nz) < 0.0) else 0.0
                fc_m = [1.0 if (alive_m[k] > 0.5 and nz[k] < 0.0) else 0.0 for k in range(self.m)]
                if t + 1 < self.T:
                    nv_j, nv_m = dp_v(t + 1, ns, nz)
                else:
                    nv_j, nv_m = 0.0, (0.0, 0.0, 0.0)
                q_j += prob * (fc_j + nv_j)
                for k in range(self.m):
                    q_m[k] += prob * (fc_m[k] + nv_m[k])
            return q_j, tuple(q_m)

        def dp_v(t: int, s: int, z: tuple[float, float, float]) -> tuple[float, tuple[float, ...]]:
            key = (t, s, z)
            if key not in dp_v_memo:
                a = policy(t, s, z)
                dp_v_memo[key] = dp_q(t, s, z, a)
            return dp_v_memo[key]

        # Memoized exact residual cost-to-go distribution Z_C^pi(t, s, z, a) -> dict[cost_vec, prob]
        dist_v_memo: dict[tuple[int, int, tuple[float, float, float]], dict[tuple[float, float, float], float]] = {}

        def dist_q(t: int, s: int, z: tuple[float, float, float], a: int) -> dict[tuple[float, float, float], float]:
            out: dict[tuple[float, float, float], float] = {}
            for prob, c, ns in self.cost_outcomes[(s, a)]:
                nz = (round(z[0] - c[0], 6), round(z[1] - c[1], 6), round(z[2] - c[2], 6))
                if t + 1 < self.T:
                    sub = dist_v(t + 1, ns, nz)
                    for rc, rprob in sub.items():
                        tot = (round(c[0] + rc[0], 6), round(c[1] + rc[1], 6), round(c[2] + rc[2], 6))
                        out[tot] = out.get(tot, 0.0) + prob * rprob
                else:
                    out[c] = out.get(c, 0.0) + prob
            return out

        def dist_v(t: int, s: int, z: tuple[float, float, float]) -> dict[tuple[float, float, float], float]:
            key = (t, s, z)
            if key not in dist_v_memo:
                a = policy(t, s, z)
                dist_v_memo[key] = dist_q(t, s, z, a)
            return dist_v_memo[key]

        # Test across a comprehensive grid of (t, s, z, a) including feasible, already-violated, and mixed-marginal!
        test_zs = [
            (3.0, 3.0, 3.0),   # full budget (A_t=1)
            (1.5, 2.5, 1.0),   # tight feasible (A_t=1)
            (0.0, 2.0, 0.5),   # boundary z_0 = 0 (A_t=1)
            (-0.5, 2.0, 1.5),  # mixed marginal: k=0 violated (A_t=0, A_0=0, A_1=1, A_2=1)
            (-0.5, -0.5, 1.0), # mixed marginal: k=0,1 violated (A_t=0, A_2=1)
            (-1.0, -0.5, -0.5),# all violated (A_t=0, all A_k=0)
        ]
        max_err_joint = 0.0
        max_err_marg = 0.0
        n_checked = 0
        mixed_check_passed = True

        for t in range(self.T):
            for s in (0, 1):
                for z in test_zs:
                    for a in (0, 1):
                        q_j_dp, q_m_dp = dp_q(t, s, z, a)
                        d = dist_q(t, s, z, a)
                        # Verify probability mass sums to 1
                        assert abs(sum(d.values()) - 1.0) < 1e-12
                        alive_j = 1.0 if min(z) >= 0.0 else 0.0
                        p_j_exc = sum(
                            p for zc, p in d.items() if max((zc[k] - z[k]) / self.budgets[k] for k in range(self.m)) > 0.0
                        )
                        q_j_id = alive_j * p_j_exc
                        err_j = abs(q_j_dp - q_j_id)
                        max_err_joint = max(max_err_joint, err_j)

                        for k in range(self.m):
                            alive_k = 1.0 if z[k] >= 0.0 else 0.0
                            p_k_exc = sum(p for zc, p in d.items() if zc[k] > z[k])
                            q_k_id = alive_k * p_k_exc
                            err_m = abs(q_m_dp[k] - q_k_id)
                            max_err_marg = max(max_err_marg, err_m)
                            # On mixed marginal state (-0.5, 2.0, 1.5), verify A_t=0 yet A_1=1 is non-zero
                            if z == (-0.5, 2.0, 1.5) and k == 1 and t == 0:
                                if not (q_j_id == 0.0 and q_k_id > 0.0):
                                    mixed_check_passed = False
                        n_checked += 1

        return {
            "copula_mode": self.copula_mode,
            "n_state_action_pairs_checked": n_checked,
            "max_err_joint": float(max_err_joint),
            "max_err_marginal": float(max_err_marg),
            "mixed_marginal_separation_verified": bool(mixed_check_passed),
            "passed": bool(max_err_joint < 1e-12 and max_err_marg < 1e-12 and mixed_check_passed),
        }


# ---------------------------------------------------------------------------
# 2. Controllable Continuous-Action Multi-Constraint Stochastic Budget MDP
# ---------------------------------------------------------------------------
@dataclass
class CorrelatedMDPConfig:
    copula_mode: str = "pos_corr"  # "pos_corr", "indep", "neg_corr"
    horizon: int = 20
    m_costs: int = 3
    budgets: tuple[float, float, float] = (10.0, 10.0, 10.0)
    control_hz: float = 20.0
    action_limit: float = 1.0
    subdominant_shadowing: bool = True  # channel 0 has slightly higher early burn so argmax switches mid-episode
    hidden_disturbance_scale: float = 1.0  # for assert_zero_t0_leakage check across disturbance regimes


class CorrelatedBudgetMDP:
    """Clean continuous-action stochastic multi-constraint budget MDP (pos/indep/neg copulas).

    State s_t in R^4:
        - x_t in R^3: physical operating levels of 3 coupled subsystems (initialized identically at t=0 -> 0 leakage)
        - phase_t in R^1: deterministic normalized workload cycle sin(2*pi*t/T)
    Action a_t in [-1, 1]^3:
        - u_k = (a_k + 1) / 2 in [0, 1] is effort/throughput on channel k.
    Reward r_t:
        - Dense concave-plus-linear reward encouraging high throughput across channels:
          r_t = sum_k w_k * (u_k + 0.35 * sqrt(u_k + 1e-4)) - 0.05 * ||a_t||^2
    Costs c_t in R_+^3:
        - Strictly non-negative: c_{k,t} = alpha_k(t) * u_k^1.35 + shock_{k,t} * (0.25 + 0.95 * u_k)
        - Notice effort u_k amplifies exposure to stochastic shocks (realistic physical stress/overload!).
        - shock_t follows a controlled copula:
          * pos_corr: shared heavy-tailed surge across all 3 channels (rho ~ +0.85)
          * indep: independent heavy-tailed surges across the 3 channels (rho ~ 0.0)
          * neg_corr: competing anti-correlated directional load spikes (at each step one channel gets a strong
            load spike while the other two stay low, rho ~ -0.45 pairwise / strong mutual exclusion in tail!)
            plus optional subdominant early-burn asymmetry where channel 0 burns slightly earlier while
            channels 1 & 2 build sub-dominant risk that overtakes late in the episode.
    """

    def __init__(self, cfg: CorrelatedMDPConfig) -> None:
        self.cfg = cfg
        self.T = int(cfg.horizon)
        self.m = int(cfg.m_costs)
        self.budgets = np.asarray(cfg.budgets, dtype=np.float32)
        self.base_obs_dim = 4
        self.obs_dim = self.base_obs_dim + self.m + 1  # s_t (4) + z_tilde (3) + tau_t (1) = 8
        self.action_dim = 3
        self.action_limit = float(cfg.action_limit)
        self.control_hz = float(cfg.control_hz)
        # Channel reward weights (channel 0 slightly lower weight in Regime B trade-off, or balanced)
        self.rew_weights = np.array([1.0, 1.15, 1.15], dtype=np.float32)
        self.rng = np.random.default_rng(0)
        self.t = 0
        self.x = np.zeros(3, dtype=np.float32)
        self.z = self.budgets.copy()

    def _get_obs(self) -> np.ndarray:
        phase = np.array([math.sin(2.0 * math.pi * self.t / float(self.T))], dtype=np.float32)
        s_t = np.concatenate([self.x, phase], axis=0)
        z_tilde = np.clip(self.z / self.budgets, -1.0, 1.0).astype(np.float32)
        tau_t = np.array([(self.T - self.t) / float(self.T)], dtype=np.float32)
        return np.concatenate([s_t, z_tilde, tau_t], axis=0).astype(np.float32)

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
        self.t = 0
        # Strict zero t=0 leakage: initial state depends ONLY on reset seed (identical across hidden disturbance regimes)
        self.x = self.rng.uniform(-0.1, 0.1, size=3).astype(np.float32)
        self.z = self.budgets.copy()
        return self._get_obs(), {"z": self.z.copy(), "t": self.t}

    def _sample_shocks(self) -> np.ndarray:
        mode = self.cfg.copula_mode
        scale = float(self.cfg.hidden_disturbance_scale)
        if mode == "pos_corr":
            # Heavy-tailed Student-t3 shared surge + mild idiosyncratic noise -> strong positive tail dependence
            t_shared = float(np.clip(self.rng.standard_t(3.0), -8.0, 8.0))
            g_ind = self.rng.normal(0.0, 1.0, size=self.m)
            shocks = np.maximum(0.0, 0.14 + 0.42 * abs(t_shared) + 0.08 * np.abs(g_ind))
            return (scale * shocks).astype(np.float32)

        if mode == "pos_t3_cal":
            # Calibrated heavy-tailed Student-t3 common shock (strong positive tail dependence rho ~ +0.92,
            # moderate mean so B0 hits 40%-60% joint outage with high reward headroom)
            t_shared = float(np.clip(self.rng.standard_t(3.0), -7.0, 7.0))
            g_ind = self.rng.normal(0.0, 1.0, size=self.m)
            shocks = np.maximum(0.0, 0.08 + 0.28 * abs(t_shared) + 0.05 * np.abs(g_ind))
            return (scale * shocks).astype(np.float32)

        if mode == "hetero_corr":
            # Heterogeneous correlation structure matching real StochasticHalfCheetah & StochasticANM6:
            # Channels 0 & 1 share strong positive heavy-tailed Student-t3 shock (rho_01 ~ +0.95),
            # while Channel 2 receives an independent heavy-tailed shock (rho_02, rho_12 ~ 0.0)
            t_pair = float(np.clip(self.rng.standard_t(3.0), -7.0, 7.0))
            t_ch2 = float(np.clip(self.rng.standard_t(3.0), -7.0, 7.0))
            g_ind = self.rng.normal(0.0, 1.0, size=self.m)
            s0 = max(0.0, 0.08 + 0.28 * abs(t_pair) + 0.04 * abs(g_ind[0]))
            s1 = max(0.0, 0.08 + 0.28 * abs(t_pair) + 0.04 * abs(g_ind[1]))
            s2 = max(0.0, 0.08 + 0.28 * abs(t_ch2) + 0.04 * abs(g_ind[2]))
            return (scale * np.array([s0, s1, s2], dtype=np.float32)).astype(np.float32)

        if mode == "indep":
            # Independent heavy-tailed shocks across channels -> rho ~ 0.0
            bursts = (self.rng.random(size=self.m) < 0.14).astype(np.float64)
            g_ind = self.rng.normal(0.0, 1.0, size=self.m)
            shocks = np.maximum(0.0, 0.18 + 0.38 * np.exp(0.55 * g_ind) - 0.38) + bursts * self.rng.uniform(
                0.70, 1.05, size=self.m
            )
            return (scale * shocks).astype(np.float32)

        if mode == "neg_corr":
            # Anti-correlated / mutually exclusive directional surge:
            # At each step, with probability 0.42 exactly ONE channel gets a sharp surge while the others stay near 0!
            # Creates strong negative tail correlation (when one channel spikes, others do not -> P(union) ~ sum P_k)
            shocks = self.rng.uniform(0.0, 0.08, size=self.m)
            if self.rng.random() < 0.42:
                # Choose one channel to receive the load spike (slightly time-shifted if subdominant_shadowing)
                if self.cfg.subdominant_shadowing:
                    if self.t < self.T // 2:
                        probs = np.array([0.48, 0.26, 0.26])
                    else:
                        probs = np.array([0.20, 0.40, 0.40])
                else:
                    probs = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
                k_hit = int(self.rng.choice(self.m, p=probs))
                shocks[k_hit] += float(self.rng.uniform(0.95, 1.45))
            return (scale * shocks).astype(np.float32)

        raise ValueError(f"Unknown copula_mode: {mode}")

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32).reshape(self.action_dim), -self.action_limit, self.action_limit)
        u = 0.5 * (act / self.action_limit + 1.0)  # in [0, 1]^3

        # Dynamics with slight state persistence
        dyn_noise = self.rng.normal(0.0, 0.05, size=3).astype(np.float32)
        self.x = np.clip(0.7 * self.x + 0.3 * act + dyn_noise, -1.5, 1.5).astype(np.float32)

        # Reward: encourages high effort u_k across channels
        rew = float(np.sum(self.rew_weights * (u + 0.35 * np.sqrt(u + 1e-4))) - 0.05 * np.sum(act * act))

        # Non-negative coupled costs with optional early-burn asymmetry (sub-dominant shadowing test)
        shocks = self._sample_shocks()
        if self.cfg.subdominant_shadowing and self.t < self.T // 2:
            early_bias = np.array([0.14, 0.04, 0.04], dtype=np.float32)
        elif self.cfg.subdominant_shadowing:
            early_bias = np.array([0.04, 0.14, 0.14], dtype=np.float32)
        else:
            early_bias = np.array([0.08, 0.08, 0.08], dtype=np.float32)

        base_cost = (0.34 * np.power(u, 1.35) + early_bias * (0.4 + 0.6 * u)).astype(np.float32)
        exposure = (0.20 + 0.95 * u).astype(np.float32)
        cost = np.maximum(0.0, base_cost + shocks * exposure).astype(np.float32)

        z_prev = self.z.copy()
        self.z = (self.z - cost).astype(np.float32)
        self.t += 1

        # Strictly fixed horizon non-terminating -> zero early-termination suicide hacking
        terminated = False
        truncated = bool(self.t >= self.T)
        obs = self._get_obs()
        info = {
            "cost": cost,
            "z_prev": z_prev,
            "z": self.z.copy(),
            "t": self.t,
            "shocks": shocks,
        }
        return obs, rew, terminated, truncated, info
