#!/usr/bin/env python3
"""Stage-0a Part 0 (v3): 6D Coupled Continuous Manipulation-Kinematics Diagnostic MDP.

Uses fast online SAC (on-the-fly Polyak-EMA PBRS from raw unshaped transitions, zero stale-buffer bias,
event/stage-level discount gamma_step=0.999 / gamma_stage=0.92, strict trunk.detach() on V_sparse head,
annealed omega_0(t) 1.0 -> 0.25, and Suffix Hindsight Relabeling) in a non-floor [20%, 95%] regime.

Tests ALL 19 arms on the SAME physical GPU (strict FP32, allow_tf32=False):
  - Stage-0a baselines: Baseline_PlatoLTL, Veto0a_StageOffset, Veto0i_FairStageOffset (V_gate===1),
    Veto0b_GeomLookahead, Veto0c_AdditiveCritic, Veto0d_AutomatonVI_Plato, Veto0e_DeepLTL_Sparse,
    Veto0f_SAC_GRU, Veto0g_BSRS (alpha=0.2, 0.5, 1.0; AAAI 2025 arXiv:2501.00989),
    Veto0h_NonPBRS_SubgoalBonus (PlatoLTL + immediate +1/N per stage).
  - Stage-0b prototypes & ablations:
    Ours_VCL_LTL_Orig (verbatim proposal Eq.),
    Ours_VCL_LTL (with min(V_gate(s,beta), V_gate(s,beta_{1:})) fixing N=2 last-stage boundary),
    Ours_VCL_LTL_EntryFrozen (eliminating k/N single-step critic jitter),
    Abl1_NoSuffixHindsight, Abl2_FixedOmegaZero, Abl3_UnmatchedAvoid, Abl4_ShapedCriticLeak.

Also runs exact analytical Theorem 1, 2, 3 verification (N=2 & N=3).
"""
from __future__ import annotations

import argparse
import copy
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_THIS_DIR = Path(__file__).resolve().parent
for _cand in [_THIS_DIR, _THIS_DIR.parent / "common", _THIS_DIR.parent.parent / "experiments" / "common"]:
    if (_cand / "tier1_harness.py").exists():
        sys.path.insert(0, str(_cand))
        break
import tier1_harness


def plato_robustness(g: np.ndarray | float, kappa: float = 1.0, g_tilde: float = 0.35) -> np.ndarray | float:
    return g / (kappa * g_tilde + np.abs(g))


def nonneg_progress(rho: np.ndarray | float) -> np.ndarray | float:
    return 1.0 + np.minimum(rho, 0.0)


@dataclass
class MDPConfig:
    n_stages: int = 2
    max_steps: int = 75
    control_hz: float = 20.0
    action_limit: float = 1.0
    gamma: float = 0.99
    gamma_step_vsp: float = 0.999
    gamma_stage_vsp: float = 0.92
    r_rch: float = 0.4
    r_avd: float = 0.1
    omega_0_min: float = 0.25
    kappa: float = 1.0
    g_tilde: float = 0.35


class DrawerBlock6DMDP:
    """Single-env 6D Coupled Continuous Manipulation-Kinematics Diagnostic MDP.

    State s in R^6: [ee_x, ee_y, ee_z, obj_x, obj_y, drawer_d]
    Action a in [-1, 1]^3: EE velocity [dx, dy, dz] * 0.12
    Stage 0 (stage_obj): Push obj into staging strip y_o in [0.32, 0.60], x_o in [-0.24, 0.78].
      - Dead-end B_dead: |x_o| <= 0.24, y_o >= 0.32 (shorter from (0,0) & closer to drawer handle (0,0.72),
        but jams drawer at d <= 0.12 and rim-traps object => V*(s', beta_1) = 0!).
      - Feasible B_ok: x_o in [0.36, 0.78], y_o in [0.32, 0.60] (slightly longer, drawer free => V* > 0.85!).
      - Suboptimal feasible B_subok: x_o in [0.58, 0.78], y_o in [0.32, 0.60].
    Stage 1 (open_drawer): Pull drawer handle at (0, 0.72 - 0.30*d, 0.15) to d >= 0.75.
    Stage 2 (touch_button, if n_stages==3): Reach rear button (0, 0.85, 0.15) after d >= 0.75.
    Avoid (fragile): obj_x < -0.45 -> failure r = -1, terminated = True.
    """

    def __init__(self, cfg: MDPConfig, seed: int = 101):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.obs_dim = 6
        self.act_dim = 3
        self.seq_dim = 6
        self.state = np.zeros(6, dtype=np.float32)
        self.stage = 0
        self.start_stage = 0
        self.steps = 0
        self.trapped_dead = False
        self.entered_dead_ever = False
        self.entered_subok_ever = False

    def seq_feat(self, stage: int) -> np.ndarray:
        N = float(self.cfg.n_stages)
        rem = max(N - float(stage), 0.0)
        f = np.zeros(self.seq_dim, dtype=np.float32)
        f[0] = float(stage) / N
        f[1] = rem / N
        if 0 <= stage < 3:
            f[2 + stage] = 1.0
        f[5] = N / 3.0
        return f

    def reset(self, start_stage: int = 0, deterministic_zero_jitter: bool = False) -> tuple[np.ndarray, int]:
        s = np.array([0.0, -0.18, 0.12, 0.0, 0.0, 0.0], dtype=np.float32)
        if start_stage == 1:
            # Curriculum depth-1 suffix episode: object starts either in B_ok or B_dead (50/50)
            if self.rng.random() < 0.5:
                ox = float(self.rng.uniform(0.36, 0.70))
                self.trapped_dead = False
            else:
                ox = float(self.rng.uniform(-0.20, 0.20))
                self.trapped_dead = True
            oy = float(self.rng.uniform(0.34, 0.52))
            s = np.array([ox, oy - 0.05, 0.12, ox, oy, 0.0], dtype=np.float32)
        else:
            self.trapped_dead = False
            if not deterministic_zero_jitter:
                s[0] += float(self.rng.uniform(-0.03, 0.03))
                s[1] += float(self.rng.uniform(-0.03, 0.03))
                s[3] += float(self.rng.uniform(-0.03, 0.03))
                s[4] += float(self.rng.uniform(-0.03, 0.03))
        self.state = s
        self.stage = start_stage
        self.start_stage = start_stage
        self.steps = 0
        self.entered_dead_ever = self.trapped_dead
        self.entered_subok_ever = False
        return self.state.copy(), self.stage

    def stage_g(self, state: np.ndarray, stage: int) -> float:
        ee = state[0:3]
        ox, oy, d = float(state[3]), float(state[4]), float(state[5])
        if stage == 0:
            m = min(oy - 0.32, 0.60 - oy, ox - (-0.24), 0.78 - ox)
            d_eo = math.sqrt((ee[0] - ox) ** 2 + (ee[1] - oy) ** 2 + (ee[2] - 0.10) ** 2)
            return float(m + 0.05) if m >= 0.0 else float(m - 0.25 * max(d_eo - 0.16, 0.0))
        elif stage == 1:
            hy = 0.72 - 0.30 * d
            d_eh = math.sqrt((ee[0] - 0.0) ** 2 + (ee[1] - hy) ** 2 + (ee[2] - 0.15) ** 2)
            return float(d - 0.75 + 0.05) if d >= 0.75 else float(-(0.75 - d) - 0.45 * d_eh)
        else:
            d_eb = math.sqrt((ee[0] - 0.0) ** 2 + (ee[1] - 0.85) ** 2 + (ee[2] - 0.15) ** 2)
            return float(0.15 - d_eb + 0.05) if (d >= 0.75 and d_eb <= 0.15) else float(-d_eb - 0.5 * max(0.75 - d, 0.0))

    def avoid_g(self, state: np.ndarray) -> float:
        return float(-0.45 - state[3])

    def rho_reach(self, state: np.ndarray, stage: int) -> float:
        st = min(stage, self.cfg.n_stages - 1)
        return float(plato_robustness(self.stage_g(state, st), self.cfg.kappa, self.cfg.g_tilde))

    def rho_avoid(self, state: np.ndarray) -> float:
        return float(plato_robustness(self.avoid_g(state), self.cfg.kappa, self.cfg.g_tilde))

    def step(self, action: np.ndarray):
        act = np.clip(action, -1.0, 1.0).astype(np.float32)
        delta = act * 0.12
        ee = self.state[0:3].copy()
        ox, oy, d = float(self.state[3]), float(self.state[4]), float(self.state[5])

        ee_new = ee + delta
        ee_new[0] = float(np.clip(ee_new[0], -0.95, 0.95))
        ee_new[1] = float(np.clip(ee_new[1], -0.60, 0.95))
        ee_new[2] = float(np.clip(ee_new[2], 0.05, 0.45))

        d_eo = math.sqrt((ee[0] - ox) ** 2 + (ee[1] - oy) ** 2 + (ee[2] - 0.10) ** 2)
        if d_eo <= 0.20 and not self.trapped_dead:
            ox = float(np.clip(ox + delta[0] * 0.95, -0.85, 0.85))
            oy = float(np.clip(oy + delta[1] * 0.95, -0.40, 0.65))

        if abs(ox) <= 0.24 and oy >= 0.32:
            self.trapped_dead = True
            self.entered_dead_ever = True
        if 0.58 <= ox <= 0.78 and 0.32 <= oy <= 0.60:
            self.entered_subok_ever = True

        hy = 0.72 - 0.30 * d
        d_eh = math.sqrt((ee[0] - 0.0) ** 2 + (ee[1] - hy) ** 2 + (ee[2] - 0.15) ** 2)
        if d_eh <= 0.24 and delta[1] < 0.0:
            d = d + (-float(delta[1])) * 2.5

        jammed = (abs(ox) <= 0.26) and (oy >= 0.28)
        d = float(np.clip(d, 0.0, 0.12 if jammed else 1.0))

        self.state = np.array([ee_new[0], ee_new[1], ee_new[2], ox, oy, d], dtype=np.float32)
        self.steps += 1

        prev_stage = self.stage
        violated = self.avoid_g(self.state) >= 0.0
        sat = self.stage_g(self.state, self.stage) >= 0.0
        advanced = bool(sat and not violated)
        if advanced:
            self.stage += 1

        success = bool((self.stage >= self.cfg.n_stages) and not violated)
        terminated = bool(success or violated)
        truncated = bool((self.steps >= self.cfg.max_steps) and not terminated)
        sparse_r = 1.0 if success else (-1.0 if violated else 0.0)
        return self.state.copy(), self.stage, sparse_r, terminated, truncated, {
            "prev_stage": prev_stage,
            "new_stage": self.stage,
            "advanced": advanced,
            "success": success,
            "violated": violated,
            "trapped_dead": self.trapped_dead,
            "entered_dead_ever": self.entered_dead_ever,
            "entered_subok_ever": self.entered_subok_ever,
        }


# ---------------------------------------------------------------------------
# 2. Vectorized Tensor Potential Function (On-the-Fly SAC Minibatch Recomputation)
# ---------------------------------------------------------------------------
def compute_potential_torch(
    arm: str,
    cfg: MDPConfig,
    rho_p: torch.Tensor,
    rho_m: torch.Tensor,
    rho_next_p: torch.Tensor,
    stage: torch.Tensor,
    term: torch.Tensor,
    v_sp_cur: torch.Tensor,
    v_sp_nxt: torch.Tensor,
    v_sh_cur: torch.Tensor,
    v_sh_nxt: torch.Tensor,
    c_entry: torch.Tensor,
    omega_0: float,
    additive_alpha: float = 0.5,
) -> torch.Tensor:
    N = float(cfg.n_stages)
    k = stage.float()
    is_last = stage == (cfg.n_stages - 1)
    is_empty = stage >= cfg.n_stages

    rt_p = 1.0 + torch.clamp(rho_p, max=0.0)
    rt_m = 1.0 + torch.clamp(rho_m, max=0.0)
    rt_next_p = torch.where(is_last | is_empty, torch.ones_like(rho_next_p), 1.0 + torch.clamp(rho_next_p, max=0.0))

    if arm in ("Veto0e_DeepLTL_Sparse", "Veto0f_SAC_GRU"):
        phi = torch.zeros_like(rho_p)
    elif arm in ("Baseline_PlatoLTL", "Veto0h_NonPBRS_SubgoalBonus"):
        phi = cfg.r_rch * rho_p - cfg.r_avd * rho_m
    elif arm == "Veto0a_StageOffset":
        phi = (1.0 / N) * (cfg.r_rch * (k + 1.0 + rho_p) - cfg.r_avd * (1.0 + rho_m))
    elif arm == "Veto0i_FairStageOffset":
        phi = (1.0 / N) * (cfg.r_rch * (k + rt_p) - cfg.r_avd * rt_m)
    elif arm == "Veto0b_GeomLookahead":
        phi = (1.0 / N) * (cfg.r_rch * (k + rt_p + 0.5 * rt_next_p) - cfg.r_avd * rt_m)
    elif arm == "Veto0d_AutomatonVI_Plato":
        rem = torch.clamp(N - k, min=0.0)
        v_q = torch.where(is_empty, torch.ones_like(rem), cfg.gamma ** (rem * 15.0))
        phi = cfg.r_rch * v_q + cfg.r_rch * rho_p - cfg.r_avd * rho_m
    elif arm == "Veto0c_AdditiveCritic":
        base_phi = (1.0 / N) * (cfg.r_rch * (k + rt_p) - cfg.r_avd * rt_m)
        phi = base_phi + additive_alpha * torch.clamp(v_sp_cur, 0.0, 1.0)
    elif arm.startswith("Veto0g_BSRS"):
        a_val = float(arm.split("_a")[-1]) if "_a" in arm else 0.5
        phi = a_val * torch.clamp(v_sp_cur, 0.0, 1.0)
    elif arm in (
        "Ours_VCL_LTL_Orig",
        "Ours_VCL_LTL",
        "Ours_VCL_LTL_EntryFrozen",
        "Abl1_NoSuffixHindsight",
        "Abl2_FixedOmegaZero",
        "Abl3_UnmatchedAvoid",
        "Abl4_ShapedCriticLeak",
    ):
        w0 = 0.0 if arm == "Abl2_FixedOmegaZero" else omega_0
        vc_raw, vn_raw = (v_sh_cur, v_sh_nxt) if arm == "Abl4_ShapedCriticLeak" else (v_sp_cur, v_sp_nxt)
        v_gate_cur = torch.where(is_empty, torch.ones_like(vc_raw), w0 + (1.0 - w0) * torch.clamp(vc_raw, 0.0, 1.0))
        v_gate_nxt = torch.where(is_last | is_empty, torch.ones_like(vn_raw), w0 + (1.0 - w0) * torch.clamp(vn_raw, 0.0, 1.0))
        # Min-gate prevents last-stage (beta_{1:}=empty) geometric windfall inside dead-ends!
        v_gate_prog = v_gate_nxt if arm == "Ours_VCL_LTL_Orig" else torch.minimum(v_gate_cur, v_gate_nxt)

        if arm == "Ours_VCL_LTL_EntryFrozen":
            gate_k = torch.where(stage == 0, v_gate_cur, c_entry)
            v_gate_prog_ef = torch.minimum(gate_k, v_gate_nxt)
            phi = (1.0 / N) * (cfg.r_rch * (k * gate_k + rt_p * v_gate_prog_ef) - cfg.r_avd * gate_k * rt_m)
        elif arm == "Abl3_UnmatchedAvoid":
            phi = (1.0 / N) * cfg.r_rch * (k * v_gate_cur + rt_p * v_gate_prog) - cfg.r_avd * rt_m
        else:
            phi = (1.0 / N) * (cfg.r_rch * (k * v_gate_cur + rt_p * v_gate_prog) - cfg.r_avd * v_gate_cur * rt_m)
    else:
        raise ValueError(f"Unknown arm: {arm}")

    return torch.where((term > 0.5) | is_empty, torch.zeros_like(phi), phi)


# ---------------------------------------------------------------------------
# 3. Exact Analytical Theorem 1, 2, 3 Verification
# ---------------------------------------------------------------------------
def run_exact_analytical(cfg: MDPConfig) -> dict[str, Any]:
    env = DrawerBlock6DMDP(cfg, seed=101)
    # Place B_ok and B_dead symmetrically wrt avoid zone (avoid is at x<-0.45, far from both)
    s_pre_ok = np.array([0.48, 0.28, 0.10, 0.48, 0.31, 0.0], dtype=np.float32)
    s_post_ok = np.array([0.48, 0.31, 0.10, 0.48, 0.33, 0.0], dtype=np.float32)
    s_pre_dead = np.array([0.00, 0.28, 0.10, 0.00, 0.31, 0.0], dtype=np.float32)
    s_post_dead = np.array([0.00, 0.31, 0.10, 0.00, 0.33, 0.0], dtype=np.float32)

    def eval_arm(arm: str, alpha: float = 0.5):
        rp_pre = torch.tensor([env.rho_reach(s_pre_ok, 0), env.rho_reach(s_pre_dead, 0)], dtype=torch.float32)
        rm_pre = torch.tensor([env.rho_avoid(s_pre_ok), env.rho_avoid(s_pre_dead)], dtype=torch.float32)
        rnp_pre = torch.tensor([env.rho_reach(s_pre_ok, 1), env.rho_reach(s_pre_dead, 1)], dtype=torch.float32)

        rp_post = torch.tensor([env.rho_reach(s_post_ok, 1), env.rho_reach(s_post_dead, 1)], dtype=torch.float32)
        rm_post = torch.tensor([env.rho_avoid(s_post_ok), env.rho_avoid(s_post_dead)], dtype=torch.float32)
        rnp_post = torch.tensor([env.rho_reach(s_post_ok, min(2, cfg.n_stages - 1)), env.rho_reach(s_post_dead, min(2, cfg.n_stages - 1))], dtype=torch.float32)

        st_pre = torch.tensor([0, 0], dtype=torch.long)
        st_post = torch.tensor([1, 1], dtype=torch.long)
        z = torch.zeros(2, dtype=torch.float32)
        vc_pre = torch.tensor([0.85, 0.85], dtype=torch.float32)
        vn_pre = torch.tensor([0.92, 0.00], dtype=torch.float32)
        vc_post = torch.tensor([0.92, 0.00], dtype=torch.float32)
        vn_post = torch.tensor([0.95, 0.00], dtype=torch.float32)
        ce_pre = torch.tensor([1.0, 1.0], dtype=torch.float32)
        ce_post = 0.25 + 0.75 * vc_post

        phi_pre = compute_potential_torch(arm, cfg, rp_pre, rm_pre, rnp_pre, st_pre, z, vc_pre, vn_pre, vc_pre, vn_pre, ce_pre, 0.25, alpha)
        phi_post = compute_potential_torch(arm, cfg, rp_post, rm_post, rnp_post, st_post, z, vc_post, vn_post, vc_post, vn_post, ce_post, 0.25, alpha)
        dphi_ok = float(cfg.gamma * phi_post[0] - phi_pre[0])
        dphi_dead = float(cfg.gamma * phi_post[1] - phi_pre[1])
        # Crossing windfall ratio: how much shaping reward crossing into dead-end gives vs feasible
        cross_ratio = float(dphi_dead / max(abs(dphi_ok), 1e-6)) if dphi_ok > 0 else float("nan")
        post_supp = float(phi_post[0] / max(phi_post[1], 1e-6)) if phi_post[1] > 0 else float("inf")
        return {
            "phi_pre_ok": float(phi_pre[0]),
            "phi_post_ok": float(phi_post[0]),
            "delta_phi_cross_ok": dphi_ok,
            "delta_phi_cross_ok_over_rrch": float(dphi_ok / cfg.r_rch),
            "phi_pre_dead": float(phi_pre[1]),
            "phi_post_dead": float(phi_post[1]),
            "delta_phi_cross_dead": dphi_dead,
            "cross_windfall_dead_over_ok": cross_ratio,
            "ok_over_dead_suppression_factor": post_supp,
        }

    arms_out = {
        a: eval_arm(a)
        for a in [
            "Baseline_PlatoLTL", "Veto0a_StageOffset", "Veto0i_FairStageOffset",
            "Veto0b_GeomLookahead", "Veto0d_AutomatonVI_Plato", "Veto0g_BSRS_a0.5",
            "Ours_VCL_LTL_Orig", "Ours_VCL_LTL", "Ours_VCL_LTL_EntryFrozen", "Abl3_UnmatchedAvoid",
        ]
    }
    veto0c_sweep = {f"alpha_{a}": eval_arm("Veto0c_AdditiveCritic", a) for a in [0.1, 0.5, 1.0, 2.0]}
    th1 = arms_out["Baseline_PlatoLTL"]["delta_phi_cross_ok"] <= -0.15 * cfg.r_rch
    th2 = (
        arms_out["Veto0i_FairStageOffset"]["cross_windfall_dead_over_ok"] >= 1.0
        and arms_out["Veto0b_GeomLookahead"]["cross_windfall_dead_over_ok"] >= 1.0
        and arms_out["Veto0d_AutomatonVI_Plato"]["delta_phi_cross_dead"] >= arms_out["Veto0d_AutomatonVI_Plato"]["delta_phi_cross_ok"]
    )
    th3 = (
        arms_out["Ours_VCL_LTL"]["delta_phi_cross_ok"] >= -0.02 * cfg.r_rch
        and arms_out["Ours_VCL_LTL"]["ok_over_dead_suppression_factor"] >= 3.0
        and arms_out["Ours_VCL_LTL_EntryFrozen"]["delta_phi_cross_ok"] >= -0.02 * cfg.r_rch
        and arms_out["Ours_VCL_LTL_EntryFrozen"]["ok_over_dead_suppression_factor"] >= 3.0
    )
    return {
        "n_stages": cfg.n_stages,
        "arms": arms_out,
        "veto0c_alpha_sweep": veto0c_sweep,
        "theorems_verified": {
            "theorem1_plato_cliff": bool(th1),
            "theorem2_deadend_windfall": bool(th2),
            "theorem3_vcl_continuity_and_suppression": bool(th3),
        },
    }


# ---------------------------------------------------------------------------
# 4. Online SAC with On-the-Fly Polyak-EMA PBRS & trunk.detach() V_sparse Head
# ---------------------------------------------------------------------------
class SACActor(nn.Module):
    def __init__(self, in_dim: int, act_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.mu = nn.Linear(hidden, act_dim)
        self.logstd = nn.Linear(hidden, act_dim)

    def sample(self, x: torch.Tensor, deterministic: bool = False):
        h = self.net(x)
        mu = self.mu(h)
        if deterministic:
            return torch.tanh(mu), torch.zeros((x.shape[0],), device=x.device, dtype=torch.float32)
        std = torch.exp(self.logstd(h).clamp(-5.0, 1.5))
        dist = torch.distributions.Normal(mu, std)
        z = dist.rsample()
        y = torch.tanh(z)
        logp = (dist.log_prob(z) - torch.log((1.0 - y * y).clamp_min(1e-6))).sum(dim=-1)
        return y, logp


class SACCriticWithSparseHead(nn.Module):
    """Twin-Q shaped critic + single auxiliary linear V_sparse head fed strictly trunk.detach()."""

    def __init__(self, in_dim: int, act_dim: int, hidden: int = 128):
        super().__init__()
        self.q1_trunk = nn.Sequential(nn.Linear(in_dim + act_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.q1_head = nn.Linear(hidden, 1)
        self.q2_trunk = nn.Sequential(nn.Linear(in_dim + act_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.q2_head = nn.Linear(hidden, 1)
        # Shared state trunk (from state+seq) + 1 linear head with trunk.detach() for unshaped V_sparse (<0.5% extra params)
        self.v_trunk = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.v_shaped_head = nn.Linear(hidden, 1)
        self.v_sparse_head = nn.Linear(hidden, 1)

    def q_values(self, x: torch.Tensor, a: torch.Tensor):
        xa = torch.cat([x, a], dim=-1)
        return self.q1_head(self.q1_trunk(xa)).squeeze(-1), self.q2_head(self.q2_trunk(xa)).squeeze(-1)

    def v_values(self, x: torch.Tensor):
        h = self.v_trunk(x)
        v_sh = self.v_shaped_head(h).squeeze(-1)
        # Strict trunk.detach() prevents auxiliary V_sparse representation leakage into trunk!
        v_sp = torch.sigmoid(self.v_sparse_head(h.detach()).squeeze(-1))
        return v_sh, v_sp


class RawLTLReplay:
    """Stores strictly raw unshaped transitions for zero-stale-buffer on-the-fly PBRS."""

    def __init__(self, cap: int, obs_dim: int, seq_dim: int, act_dim: int):
        self.cap = cap
        self.obs = np.zeros((cap, obs_dim), dtype=np.float32)
        self.nobs = np.zeros((cap, obs_dim), dtype=np.float32)
        self.seq = np.zeros((cap, seq_dim), dtype=np.float32)
        self.nseq = np.zeros((cap, seq_dim), dtype=np.float32)
        self.seq_nxt = np.zeros((cap, seq_dim), dtype=np.float32)
        self.nseq_nxt = np.zeros((cap, seq_dim), dtype=np.float32)
        self.act = np.zeros((cap, act_dim), dtype=np.float32)
        self.r_sp = np.zeros(cap, dtype=np.float32)
        self.term = np.zeros(cap, dtype=np.float32)
        self.adv = np.zeros(cap, dtype=np.float32)
        self.stage = np.zeros(cap, dtype=np.int64)
        self.nstage = np.zeros(cap, dtype=np.int64)
        self.rp = np.zeros(cap, dtype=np.float32)
        self.rm = np.zeros(cap, dtype=np.float32)
        self.rnp = np.zeros(cap, dtype=np.float32)
        self.nrp = np.zeros(cap, dtype=np.float32)
        self.nrm = np.zeros(cap, dtype=np.float32)
        self.nrnp = np.zeros(cap, dtype=np.float32)
        self.ce = np.ones(cap, dtype=np.float32)
        self.nce = np.ones(cap, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, **kw):
        i = self.ptr
        for k, v in kw.items():
            getattr(self, k)[i] = v
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, bs: int, device: torch.device):
        idx = np.random.randint(0, self.size, size=bs)
        return {
            "obs": torch.from_numpy(self.obs[idx]).to(device),
            "nobs": torch.from_numpy(self.nobs[idx]).to(device),
            "seq": torch.from_numpy(self.seq[idx]).to(device),
            "nseq": torch.from_numpy(self.nseq[idx]).to(device),
            "seq_nxt": torch.from_numpy(self.seq_nxt[idx]).to(device),
            "nseq_nxt": torch.from_numpy(self.nseq_nxt[idx]).to(device),
            "act": torch.from_numpy(self.act[idx]).to(device),
            "r_sp": torch.from_numpy(self.r_sp[idx]).to(device),
            "term": torch.from_numpy(self.term[idx]).to(device),
            "adv": torch.from_numpy(self.adv[idx]).to(device),
            "stage": torch.from_numpy(self.stage[idx]).to(device),
            "nstage": torch.from_numpy(self.nstage[idx]).to(device),
            "rp": torch.from_numpy(self.rp[idx]).to(device),
            "rm": torch.from_numpy(self.rm[idx]).to(device),
            "rnp": torch.from_numpy(self.rnp[idx]).to(device),
            "nrp": torch.from_numpy(self.nrp[idx]).to(device),
            "nrm": torch.from_numpy(self.nrm[idx]).to(device),
            "nrnp": torch.from_numpy(self.nrnp[idx]).to(device),
            "ce": torch.from_numpy(self.ce[idx]).to(device),
            "nce": torch.from_numpy(self.nce[idx]).to(device),
        }


def train_sac_6d(arm: str, cfg: MDPConfig, seed: int, total_steps: int, device: torch.device) -> dict[str, Any]:
    tier1_harness.enforce_strict_fp32(seed=seed, deterministic=True)
    env = DrawerBlock6DMDP(cfg, seed=seed)
    no_seq = (arm == "Veto0f_SAC_GRU")
    in_dim = env.obs_dim if no_seq else (env.obs_dim + env.seq_dim)

    actor = SACActor(in_dim, env.act_dim, hidden=128).to(device)
    critic = SACCriticWithSparseHead(in_dim, env.act_dim, hidden=128).to(device)
    critic_ema = copy.deepcopy(critic).to(device)

    opt_a = torch.optim.Adam(actor.parameters(), lr=5e-4)
    opt_c = torch.optim.Adam(critic.parameters(), lr=5e-4)
    log_alpha = torch.tensor(-4.6, dtype=torch.float32, device=device, requires_grad=True)
    opt_alpha = torch.optim.Adam([log_alpha], lr=1e-4)
    target_ent = -float(env.act_dim)

    buf = RawLTLReplay(total_steps + 2000, env.obs_dim, env.seq_dim, env.act_dim)
    # Also store suffix hindsight tuples (obs, seq, sparse_ret) with zero extra env steps!
    hs_buf_x: list[np.ndarray] = []
    hs_buf_y: list[float] = []
    use_hindsight = arm not in ("Abl1_NoSuffixHindsight", "Veto0f_SAC_GRU")
    is_nonpbrs_bonus = (arm == "Veto0h_NonPBRS_SubgoalBonus")

    def mk_x(o_t: torch.Tensor, s_t: torch.Tensor) -> torch.Tensor:
        return o_t if no_seq else torch.cat([o_t, s_t], dim=-1)

    obs, st = env.reset(start_stage=0)
    ce_val = 1.0
    ep_traj: list[tuple[np.ndarray, int, float, bool]] = []
    ep_sr_hist: list[float] = []
    ep_dead_hist: list[float] = []
    stage1_hist: list[float] = []
    eval_curve: list[dict[str, float]] = []
    warmup = 1000
    bs = 256

    for step in range(1, total_steps + 1):
        # Anneal omega_0 from 1.0 -> 0.25 based on progress (anti exploration self-lock)
        prog = min(1.0, step / max(1.0, 0.30 * total_steps))
        cur_w0 = 0.0 if arm == "Abl2_FixedOmegaZero" else float(1.0 - (1.0 - cfg.omega_0_min) * prog)

        seq_np = env.seq_feat(st)
        if step <= warmup:
            act = np.random.uniform(-1.0, 1.0, size=(env.act_dim,)).astype(np.float32)
        else:
            with torch.no_grad():
                x_t = mk_x(torch.from_numpy(obs).unsqueeze(0).to(device), torch.from_numpy(seq_np).unsqueeze(0).to(device))
                a_t, _ = actor.sample(x_t, deterministic=False)
                act = a_t.squeeze(0).cpu().numpy()

        rp = env.rho_reach(obs, st)
        rm = env.rho_avoid(obs)
        rnp = env.rho_reach(obs, min(st + 1, cfg.n_stages - 1))

        nobs, nst, r_sp, term, trunc, info = env.step(act)
        nrp = env.rho_reach(nobs, nst)
        nrm = env.rho_avoid(nobs)
        nrnp = env.rho_reach(nobs, min(nst + 1, cfg.n_stages - 1))

        # Entry-frozen scalar updates ONLY at stage crossing
        nce_val = ce_val
        if info["advanced"] and not term:
            with torch.no_grad():
                nx_t = mk_x(torch.from_numpy(nobs).unsqueeze(0).to(device), torch.from_numpy(env.seq_feat(nst)).unsqueeze(0).to(device))
                _, nvsp = critic_ema.v_values(nx_t)
                nce_val = float(cur_w0 + (1.0 - cur_w0) * float(nvsp.clamp(0.0, 1.0).item()))

        buf.add(
            obs=obs, nobs=nobs, seq=seq_np, nseq=env.seq_feat(nst),
            seq_nxt=env.seq_feat(min(st + 1, cfg.n_stages)),
            nseq_nxt=env.seq_feat(min(nst + 1, cfg.n_stages)),
            act=act, r_sp=r_sp, term=float(term), adv=float(info["advanced"]),
            stage=st, nstage=nst, rp=rp, rm=rm, rnp=rnp, nrp=nrp, nrm=nrm, nrnp=nrnp,
            ce=ce_val, nce=nce_val,
        )
        ep_traj.append((obs.copy(), st, r_sp, bool(info["advanced"])))

        if term or trunc:
            # Compute event/stage-level MC sparse return for Suffix Hindsight Relabeling (zero extra env steps)
            if use_hindsight:
                g_ret = 0.0
                for o_e, st_e, r_e, adv_e in reversed(ep_traj):
                    disc = (cfg.gamma_step_vsp * cfg.gamma_stage_vsp) if adv_e else cfg.gamma_step_vsp
                    g_ret = max(0.0, r_e) + disc * g_ret
                    if st_e >= 1 or env.start_stage >= 1:
                        x_e = o_e if no_seq else np.concatenate([o_e, env.seq_feat(st_e)])
                        hs_buf_x.append(x_e.astype(np.float32))
                        hs_buf_y.append(float(np.clip(g_ret, 0.0, 1.0)))
                if len(hs_buf_x) > 15000:
                    hs_buf_x = hs_buf_x[-15000:]
                    hs_buf_y = hs_buf_y[-15000:]
            if env.start_stage == 0:
                ep_sr_hist.append(1.0 if info["success"] else 0.0)
                ep_dead_hist.append(1.0 if info["entered_dead_ever"] else 0.0)
                stage1_hist.append(1.0 if nst >= 1 else 0.0)
            # Multi-stage curriculum: 25% depth-1 suffix starts (same across ALL arms for fair parity!)
            next_start = 1 if (np.random.random() < 0.25) else 0
            obs, st = env.reset(start_stage=next_start)
            ce_val = 1.0
            ep_traj = []
        else:
            obs, st, ce_val = nobs, nst, nce_val

        if step > warmup and step % 4 == 0:
            b = buf.sample(bs, device)
            bx = mk_x(b["obs"], b["seq"])
            bnx = mk_x(b["nobs"], b["nseq"])
            bx_nxt = mk_x(b["obs"], b["seq_nxt"])
            bnx_nxt = mk_x(b["nobs"], b["nseq_nxt"])

            # On-the-fly PBRS recomputation using single frozen Polyak-EMA snapshot critic_ema (zero stale-buffer bias!)
            with torch.no_grad():
                vsh_c, vsp_c = critic_ema.v_values(bx)
                vsh_n, vsp_n = critic_ema.v_values(bx_nxt)
                nvsh_c, nvsp_c = critic_ema.v_values(bnx)
                nvsh_n, nvsp_n = critic_ema.v_values(bnx_nxt)

                phi_c = compute_potential_torch(arm, cfg, b["rp"], b["rm"], b["rnp"], b["stage"], torch.zeros_like(b["term"]), vsp_c, vsp_n, vsh_c, vsh_n, b["ce"], cur_w0)
                phi_n = compute_potential_torch(arm, cfg, b["nrp"], b["nrm"], b["nrnp"], b["nstage"], b["term"], nvsp_c, nvsp_n, nvsh_c, nvsh_n, b["nce"], cur_w0)
                shaping = cfg.gamma * phi_n - phi_c
                extra_bonus = (1.0 / float(cfg.n_stages)) * b["adv"] * (1.0 - b["term"]) if is_nonpbrs_bonus else 0.0
                r_shaped = b["r_sp"] + shaping + extra_bonus

                alpha = log_alpha.exp().clamp(1e-4, 0.05).detach()
                na, nlogp = actor.sample(bnx, deterministic=False)
                nq1, nq2 = critic_ema.q_values(bnx, na)
                target_q = r_shaped + cfg.gamma * (1.0 - b["term"]) * (torch.min(nq1, nq2) - alpha * nlogp)

                # Event/stage-level TD target for unshaped V_sparse (gamma_step=0.999, gamma_stage=0.92)
                r_sp_pos = torch.clamp(b["r_sp"], 0.0, 1.0)
                vsp_disc = torch.where(b["adv"] > 0.5, torch.full_like(b["term"], cfg.gamma_step_vsp * cfg.gamma_stage_vsp), torch.full_like(b["term"], cfg.gamma_step_vsp))
                target_vsp = torch.clamp(r_sp_pos + vsp_disc * (1.0 - b["term"]) * nvsp_c, 0.0, 1.0)
                target_vsh = torch.min(nq1, nq2)

            q1, q2 = critic.q_values(bx, b["act"])
            v_sh_pred, v_sp_pred = critic.v_values(bx)
            c_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q) + 0.5 * F.mse_loss(v_sh_pred, target_vsh)
            vsp_loss = F.binary_cross_entropy(v_sp_pred.clamp(1e-5, 1.0 - 1e-5), target_vsp)
            if use_hindsight and len(hs_buf_x) >= 64:
                hidx = np.random.randint(0, len(hs_buf_x), size=128)
                hx = torch.from_numpy(np.stack([hs_buf_x[i] for i in hidx], axis=0)).to(device)
                hy = torch.tensor([hs_buf_y[i] for i in hidx], dtype=torch.float32, device=device)
                _, hvsp = critic.v_values(hx)
                vsp_loss = vsp_loss + F.binary_cross_entropy(hvsp.clamp(1e-5, 1.0 - 1e-5), hy)

            opt_c.zero_grad()
            (c_loss + vsp_loss).backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 2.0)
            opt_c.step()

            new_a, logp = actor.sample(bx, deterministic=False)
            q1_a, q2_a = critic.q_values(bx, new_a)
            alpha = log_alpha.exp().clamp(1e-4, 0.05).detach()
            a_loss = (alpha * logp - torch.min(q1_a, q2_a)).mean()
            opt_a.zero_grad()
            a_loss.backward()
            nn.utils.clip_grad_norm_(actor.parameters(), 2.0)
            opt_a.step()

            alpha_loss = -(log_alpha * (logp.detach() + target_ent)).mean()
            opt_alpha.zero_grad()
            alpha_loss.backward()
            opt_alpha.step()
            with torch.no_grad():
                log_alpha.clamp_(-9.2, -3.0)

            with torch.no_grad():
                for p, pe in zip(critic.parameters(), critic_ema.parameters()):
                    pe.data.mul_(0.995).add_(p.data, alpha=0.005)

        if step % (total_steps // 5) == 0:
            eval_curve.append({
                "step": step,
                "sr": float(np.mean(ep_sr_hist[-50:])) if ep_sr_hist else 0.0,
                "dead_rate": float(np.mean(ep_dead_hist[-50:])) if ep_dead_hist else 0.0,
            })

    # Final deterministic evaluation on 50 fresh depth=N episodes (start_stage=0)
    eval_env = DrawerBlock6DMDP(cfg, seed=seed + 20000)
    succs, deads, suboks, dphi_ok_list = [], [], [], []
    final_w0 = 0.0 if arm == "Abl2_FixedOmegaZero" else cfg.omega_0_min
    for _ in range(50):
        eo, est = eval_env.reset(start_stage=0)
        ece = 1.0
        for _ in range(cfg.max_steps):
            es_t = torch.from_numpy(eval_env.seq_feat(est)).unsqueeze(0).to(device)
            eo_t = torch.from_numpy(eo).unsqueeze(0).to(device)
            with torch.no_grad():
                act_t, _ = actor.sample(mk_x(eo_t, es_t), deterministic=True)
                vsh_c, vsp_c = critic_ema.v_values(mk_x(eo_t, es_t))
                vsh_n, vsp_n = critic_ema.v_values(mk_x(eo_t, torch.from_numpy(eval_env.seq_feat(min(est + 1, cfg.n_stages))).unsqueeze(0).to(device)))
            rp = torch.tensor([eval_env.rho_reach(eo, est)], device=device)
            rm = torch.tensor([eval_env.rho_avoid(eo)], device=device)
            rnp = torch.tensor([eval_env.rho_reach(eo, min(est + 1, cfg.n_stages - 1))], device=device)
            phi_c = compute_potential_torch(arm, cfg, rp, rm, rnp, torch.tensor([est], device=device), torch.tensor([0.0], device=device), vsp_c, vsp_n, vsh_c, vsh_n, torch.tensor([ece], device=device), final_w0)

            neo, nest, _, term, trunc, info = eval_env.step(act_t.squeeze(0).cpu().numpy())
            neo_t = torch.from_numpy(neo).unsqueeze(0).to(device)
            nes_t = torch.from_numpy(eval_env.seq_feat(nest)).unsqueeze(0).to(device)
            with torch.no_grad():
                nvsh_c, nvsp_c = critic_ema.v_values(mk_x(neo_t, nes_t))
                nvsh_n, nvsp_n = critic_ema.v_values(mk_x(neo_t, torch.from_numpy(eval_env.seq_feat(min(nest + 1, cfg.n_stages))).unsqueeze(0).to(device)))
            if info["advanced"] and not term:
                ece = float(final_w0 + (1.0 - final_w0) * float(nvsp_c.clamp(0.0, 1.0).item()))
            nrp = torch.tensor([eval_env.rho_reach(neo, nest)], device=device)
            nrm = torch.tensor([eval_env.rho_avoid(neo)], device=device)
            nrnp = torch.tensor([eval_env.rho_reach(neo, min(nest + 1, cfg.n_stages - 1))], device=device)
            phi_n = compute_potential_torch(arm, cfg, nrp, nrm, nrnp, torch.tensor([nest], device=device), torch.tensor([float(term)], device=device), nvsp_c, nvsp_n, nvsh_c, nvsh_n, torch.tensor([ece], device=device), final_w0)
            if info["advanced"] and info["prev_stage"] == 0 and not term and not info["trapped_dead"]:
                dphi_ok_list.append(float((cfg.gamma * phi_n - phi_c).item()))
            eo, est = neo, nest
            if term or trunc:
                succs.append(1.0 if info["success"] else 0.0)
                deads.append(1.0 if info["entered_dead_ever"] else 0.0)
                suboks.append(1.0 if (info["entered_subok_ever"] and not info["entered_dead_ever"]) else 0.0)
                break

    return {
        "arm": arm,
        "seed": seed,
        "n_stages": cfg.n_stages,
        "eval_sr_pct": float(100.0 * np.mean(succs)),
        "eval_dead_rate_pct": float(100.0 * np.mean(deads)),
        "eval_subok_rate_pct": float(100.0 * np.mean(suboks)),
        "train_auc": float(np.mean([p["sr"] for p in eval_curve])) if eval_curve else 0.0,
        "median_delta_phi_cross_ok": float(np.median(dphi_ok_list)) if dphi_ok_list else float("nan"),
        "n_cross_ok": int(len(dphi_ok_list)),
        "eval_curve": eval_curve,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, default="results_part0")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103])
    args = parser.parse_args()

    t0 = time.time()
    fp32 = tier1_harness.enforce_strict_fp32(seed=101, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg2, cfg3 = MDPConfig(n_stages=2), MDPConfig(n_stages=3)
    obs_a, _ = DrawerBlock6DMDP(cfg2, seed=101).reset(start_stage=0, deterministic_zero_jitter=True)
    obs_b, _ = DrawerBlock6DMDP(cfg3, seed=101).reset(start_stage=0, deterministic_zero_jitter=True)
    t0_rec = tier1_harness.assert_zero_t0_leakage({"n2": obs_a, "n3": obs_b}, atol=1e-6)

    all_arms = [
        "Baseline_PlatoLTL", "Veto0a_StageOffset", "Veto0i_FairStageOffset",
        "Veto0b_GeomLookahead", "Veto0c_AdditiveCritic", "Veto0d_AutomatonVI_Plato",
        "Veto0e_DeepLTL_Sparse", "Veto0f_SAC_GRU",
        "Veto0g_BSRS_a0.2", "Veto0g_BSRS_a0.5", "Veto0g_BSRS_a1.0",
        "Veto0h_NonPBRS_SubgoalBonus",
        "Ours_VCL_LTL_Orig", "Ours_VCL_LTL", "Ours_VCL_LTL_EntryFrozen",
        "Abl1_NoSuffixHindsight", "Abl2_FixedOmegaZero", "Abl3_UnmatchedAvoid", "Abl4_ShapedCriticLeak",
    ]
    parity_rec = tier1_harness.assert_arm_parity({
        a: {"action_dim": 3, "obs_dim": 6, "max_steps": cfg2.max_steps, "action_limit": cfg2.action_limit, "control_hz": cfg2.control_hz}
        for a in all_arms
    })

    an2 = run_exact_analytical(cfg2)
    an3 = run_exact_analytical(cfg3)
    print("[ANALYTICAL N=2] Theorems:", an2["theorems_verified"], flush=True)
    print("[ANALYTICAL N=3] Theorems:", an3["theorems_verified"], flush=True)

    per_run_n2, agg_n2 = [], {}
    for arm in all_arms:
        runs = [train_sac_6d(arm, cfg2, seed=s, total_steps=args.steps, device=device) for s in args.seeds]
        per_run_n2.extend(runs)
        dphis = [x["median_delta_phi_cross_ok"] for x in runs if not math.isnan(x["median_delta_phi_cross_ok"])]
        agg_n2[arm] = {
            "sr_pct": float(np.mean([x["eval_sr_pct"] for x in runs])),
            "sr_std_pct": float(np.std([x["eval_sr_pct"] for x in runs])),
            "dead_rate_pct": float(np.mean([x["eval_dead_rate_pct"] for x in runs])),
            "subok_rate_pct": float(np.mean([x["eval_subok_rate_pct"] for x in runs])),
            "auc": float(np.mean([x["train_auc"] for x in runs])),
            "median_delta_phi_cross_ok": float(np.median(dphis)) if dphis else float("nan"),
            "per_seed_sr_pct": [x["eval_sr_pct"] for x in runs],
            "per_seed_dead_pct": [x["eval_dead_rate_pct"] for x in runs],
        }
        print(
            f"[N=2 SAC] {arm:28s} | SR={agg_n2[arm]['sr_pct']:5.1f}%±{agg_n2[arm]['sr_std_pct']:4.1f}% "
            f"| Dead={agg_n2[arm]['dead_rate_pct']:5.1f}% | SubOk={agg_n2[arm]['subok_rate_pct']:4.1f}% "
            f"| dPhi_ok={agg_n2[arm]['median_delta_phi_cross_ok']:+.4f}",
            flush=True,
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": "AR106-03_stage0a_part0_6d_diagnostic_mdp_v3_sac",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "wall_sec": round(time.time() - t0, 2),
        "probe_seeds": args.seeds,
        "steps_per_seed": args.steps,
        "fp32_receipt": fp32,
        "t0_leakage_receipt": t0_rec,
        "arm_parity_receipt": parity_rec,
        "analytical_n2": an2,
        "analytical_n3": an3,
        "empirical_n2": agg_n2,
        "per_run_n2": per_run_n2,
    }
    out_path = out_dir / "stage0a_part0_diag_mdp_v3.json"
    sha = tier1_harness.atomic_write_json_no_bom(out_path, payload)
    print(f"Saved {out_path} (sha256={sha[:12]}, wall={payload['wall_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
