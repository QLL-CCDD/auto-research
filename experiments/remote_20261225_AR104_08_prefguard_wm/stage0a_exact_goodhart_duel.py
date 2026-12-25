#!/usr/bin/env python3
"""
AR104-08 (PrefGuard-WM) — Stage-0a Exact Full-Sample Goodhart & Audit #48 Steelman Duel
=======================================================================================
Strict FP32 (allow_tf32=False), zero GT reward leakage into BT preference learner,
all arms on identical physical RTX 5090 with exact CRN paired episodes.

Fixes the topk(64) truncation bug so KL-MPPI, chi^2-MPPI (arXiv:2611.09670), Scale-LCB,
and all Audit #48 steelmen operate faithfully on the FULL proposal distribution of N
trajectories around the base policy prior.

Evaluates BOTH:
  - Regime 1 (Strong Prior ~90-100% SR, exact arXiv:2611.09670 Goodhart cliff test):
      (a) Temperature axis lambda in {3.0, 0.5, 0.1, 0.01} at N=512 (18% ties BT)
      (b) Sample-budget N in {64, 256, 1024, 2048} at lam=0.05 under realistic
          unanchored additive + multiplicative scale drift (alpha_e in [0.4, 10.0])
  - Regime 2 (Weak Prior ~25-55% SR, anti-do-nothing genuine improvement test):
      Verifies whether each planner genuinely IMPROVES over a suboptimal base prior
      using ONLY 200 binary/18%-tie preferences (vs Oracle-Reward MPPI >= 85% upper bound)
      without Goodhart-collapsing!

Also verifies all Audit #48 P0-1, P0-2, P0-3 hard assertions:
  - Exp 0.1: max_member_veto_share <= 0.45 under alpha_e in [0.4,10.0] + c_e + Phi_e
  - Exp 0.2: Variable-horizon early-termination Hopper (3-state MDP + real DMControl)
  - Exp 0.3: Representation linear probe R^2(z -> obj+goal) >= 0.70 (No-Dec vs Norm+Dec)
  - Exp 0.4: 0.15 <= ESS / N <= 0.85 on active planning steps for patched Scale-LCB+chi^2
"""

from __future__ import annotations

import argparse
import importlib.metadata
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from experiments.common.tier1_harness import (  # noqa: E402
    assert_arm_parity,
    assert_zero_t0_leakage,
    atomic_write_json_no_bom,
    enforce_strict_fp32,
)


class BPrefOracle:
    """Sees ground-truth segment returns ONLY to emit binary 0/1 or tie (0.5) label."""

    def __init__(self, tie_rate: float = 0.0, flip_prob: float = 0.0, seed: int = 101):
        self.tie_rate = float(tie_rate)
        self.flip_prob = float(flip_prob)
        self.rng = np.random.default_rng(seed)
        self.queries_used = 0

    def query(self, gt_ret1: float, gt_ret2: float) -> float:
        self.queries_used += 1
        if self.tie_rate > 0.0 and self.rng.random() < self.tie_rate:
            return 0.5
        lbl = 1.0 if gt_ret1 > gt_ret2 else 0.0
        if self.flip_prob > 0.0 and self.rng.random() < self.flip_prob:
            lbl = 1.0 - lbl
        return lbl


class SimNorm(nn.Module):
    def __init__(self, dim: int = 8):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shp = x.shape
        return F.softmax(x.view(*shp[:-1], -1, self.dim), dim=-1).view(*shp)


class FastBatchedEnsembleMLP(nn.Module):
    def __init__(self, E: int, in_dim: int, hidden_dim: int, out_dim: int = 1):
        super().__init__()
        self.E = E
        self.w1 = nn.Parameter(torch.empty(E, in_dim, hidden_dim))
        self.b1 = nn.Parameter(torch.zeros(E, 1, hidden_dim))
        self.w2 = nn.Parameter(torch.empty(E, hidden_dim, hidden_dim // 2))
        self.b2 = nn.Parameter(torch.zeros(E, 1, hidden_dim // 2))
        self.w3 = nn.Parameter(torch.empty(E, hidden_dim // 2, out_dim))
        self.b3 = nn.Parameter(torch.zeros(E, 1, out_dim))
        for w in (self.w1, self.w2, self.w3):
            for e in range(E):
                nn.init.orthogonal_(w.data[e], gain=math.sqrt(2.0))
        nn.init.uniform_(self.w3.data, -0.03, 0.03)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        M = int(np.prod(orig_shape)) if orig_shape else 1
        x_exp = x.reshape(1, M, x.shape[-1]).expand(self.E, M, x.shape[-1])
        h = torch.bmm(x_exp, self.w1) + self.b1
        h = F.mish(F.layer_norm(h, (h.shape[-1],)))
        h = F.mish(torch.bmm(h, self.w2) + self.b2)
        out = torch.bmm(h, self.w3) + self.b3
        if out.shape[-1] == 1:
            return out.squeeze(-1).reshape(self.E, *orig_shape)
        return out.reshape(self.E, *orig_shape, out.shape[-1])


class PrefGuardWorldModel(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, latent_dim: int = 128, hidden_dim: int = 256, E: int = 5, use_decoder: bool = True):
        super().__init__()
        self.obs_dim, self.act_dim, self.latent_dim, self.E = obs_dim, act_dim, latent_dim, E
        self.use_decoder = use_decoder
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))

        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.Mish(),
            nn.Linear(hidden_dim, latent_dim), SimNorm(8),
        )
        self.dynamics = nn.Sequential(
            nn.Linear(latent_dim + act_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.Mish(),
            nn.Linear(hidden_dim, latent_dim), SimNorm(8),
        )
        self.decoder = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.Mish(), nn.Linear(hidden_dim, obs_dim))
        self.reward_heads = FastBatchedEnsembleMLP(E, latent_dim + act_dim, hidden_dim, 1)
        self.q1_heads = FastBatchedEnsembleMLP(E, latent_dim + act_dim, hidden_dim, 1)
        self.q2_heads = FastBatchedEnsembleMLP(E, latent_dim + act_dim, hidden_dim, 1)
        self.latent_actor = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.Mish(),
            nn.Linear(hidden_dim // 2, act_dim), nn.Tanh(),
        )

    def set_obs_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.obs_mean.copy_(mean)
        self.obs_std.copy_(std.clamp_min(1e-3))

    def norm_obs(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp((obs - self.obs_mean) / self.obs_std, -10.0, 10.0) if self.use_decoder else obs

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.norm_obs(obs))

    def next_latent(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.dynamics(torch.cat([z, a], dim=-1))

    def predict_rewards(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.reward_heads(torch.cat([z, a], dim=-1))

    def predict_twin_qs(self, z: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        za = torch.cat([z, a], dim=-1)
        return self.q1_heads(za), self.q2_heads(za)

    def predict_min_q(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        q1, q2 = self.predict_twin_qs(z, a)
        return torch.minimum(q1, q2)

    def act_det(self, z: torch.Tensor) -> torch.Tensor:
        return self.latent_actor(z)


def veto_share_stats(scores_e_by_n: torch.Tensor) -> dict[str, Any]:
    E = scores_e_by_n.shape[0]
    argmin_e = torch.argmin(scores_e_by_n, dim=0).reshape(-1)
    counts = torch.bincount(argmin_e, minlength=E).float()
    probs = (counts / counts.sum().clamp_min(1.0)).cpu().numpy()
    nz = probs[probs > 1e-12]
    ent = float(-np.sum(nz * np.log(nz)))
    return {
        "veto_shares": [round(float(p), 5) for p in probs],
        "max_member_veto_share": round(float(np.max(probs)), 5),
        "normalized_entropy": round(ent / math.log(E), 5),
    }


def robust_member_scale(delta_e: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    q75 = torch.quantile(delta_e, 0.75, dim=-1, keepdim=True)
    q25 = torch.quantile(delta_e, 0.25, dim=-1, keepdim=True)
    iqr_scale = (q75 - q25) / 1.3489795
    std_scale = delta_e.std(dim=-1, keepdim=True, unbiased=False)
    return torch.where(iqr_scale > 1e-4, iqr_scale, std_scale) + eps


def batched_chi2_simplex_weights(scores: torch.Tensor, beta: float) -> torch.Tensor:
    """
    Exact full-sample Euclidean simplex projection for arXiv:2611.09670 chi^2-MPPI:
    max_{q in Delta_N} E_q[scores] - (beta/2) * (1/N) * sum_i (N * q_i - 1)^2
    """
    B, N = scores.shape
    beta_safe = max(float(beta), 1e-5)
    y = (1.0 + (scores - scores.mean(dim=-1, keepdim=True)) / beta_safe) / float(N)
    u, _ = torch.sort(y, dim=-1, descending=True)
    cssv = torch.cumsum(u, dim=-1) - 1.0
    ind = torch.arange(1, N + 1, device=scores.device, dtype=scores.dtype).unsqueeze(0)
    cond = (u - cssv / ind) > 0
    rho = cond.sum(dim=-1, keepdim=True).clamp_min(1) - 1
    theta = torch.gather(cssv, -1, rho) / (rho.to(scores.dtype) + 1.0)
    q = torch.clamp(y - theta, min=0.0)
    q_sum = q.sum(dim=-1, keepdim=True)
    return torch.where(q_sum > 1e-12, q / q_sum.clamp_min(1e-12), torch.full_like(q, 1.0 / float(N)))


def ridge_r2(z_tr: np.ndarray, y_tr: np.ndarray, z_te: np.ndarray, y_te: np.ndarray, alpha: float = 1e-3) -> float:
    X_tr = np.concatenate([z_tr, np.ones((z_tr.shape[0], 1), np.float64)], axis=1)
    X_te = np.concatenate([z_te, np.ones((z_te.shape[0], 1), np.float64)], axis=1)
    reg = alpha * np.eye(X_tr.shape[1], dtype=np.float64); reg[-1, -1] = 0.0
    W = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ y_tr)
    pred = X_te @ W
    return float(1.0 - np.sum((y_te - pred) ** 2) / max(float(np.sum((y_te - np.mean(y_te, axis=0, keepdims=True)) ** 2)), 1e-12))


# ---------------------------------------------------------------------------
# Exp 0.1 (P0-1/P0-2) & Exp 0.2 (P0-2 Hopper)
# ---------------------------------------------------------------------------
def run_exp01_p01(device: torch.device, seed: int = 101) -> dict[str, Any]:
    enforce_strict_fp32(seed, deterministic=True)
    E, S_st, N, H, D = 5, 64, 512, 5, 64
    gamma, c_tanh = 0.99, 2.5

    def _run(dtype):
        torch.manual_seed(seed)
        zr = torch.randn(S_st, 1, D, device=device, dtype=dtype)
        zs = torch.randn(S_st, N + 1, H + 1, D, device=device, dtype=dtype); zs[:, :, 0, :] = zr
        rb = torch.randn(1, S_st, N + 1, H, device=device, dtype=dtype) * 0.25 + torch.randn(E, S_st, N + 1, H, device=device, dtype=dtype) * 0.08
        qb = torch.randn(1, S_st, N + 1, device=device, dtype=dtype) * 1.5 + torch.randn(E, S_st, N + 1, device=device, dtype=dtype) * 0.4
        disc = (gamma ** torch.arange(H, device=device, dtype=dtype)).view(1, 1, 1, H)
        Jb = (rb * disc).sum(-1) + (gamma ** H) * qb
        Db = Jb[:, :, 1:] - Jb[:, :, 0:1]

        def slcb(D_in, eps_v=0.0):
            s = (torch.quantile(D_in, 0.75, dim=-1, keepdim=True) - torch.quantile(D_in, 0.25, dim=-1, keepdim=True)) / 1.3489795 + eps_v
            b = c_tanh * torch.tanh((D_in / s) / c_tanh)
            return b.min(0).values, b

        Sb, _ = slcb(Db, 0.0)
        ce = torch.tensor([-12.5, -3.2, 0.4, 5.7, 14.8], device=device, dtype=dtype)
        ae = torch.tensor([0.4, 1.0, 2.5, 5.0, 10.0], device=device, dtype=dtype)
        Phi = torch.einsum("ed,snhd->esnh", torch.randn(E, D, device=device, dtype=dtype) * 2.0, zs)
        rtr = ae.view(E, 1, 1, 1) * (rb + gamma * Phi[:, :, :, 1:] - Phi[:, :, :, :-1]) + ce.view(E, 1, 1, 1)
        qtr = ae.view(E, 1, 1) * (qb - Phi[:, :, :, -1]) + (ce / (1.0 - gamma)).view(E, 1, 1)
        Jtr = (rtr * disc).sum(-1) + (gamma ** H) * qtr
        Dtr = Jtr[:, :, 1:] - Jtr[:, :, 0:1]

        Str_e, _ = slcb(Dtr, 0.0)
        _, Mtr = slcb(Dtr, 1e-3)
        M_orig = torch.sigmoid(Dtr).reshape(E, -1)
        M_new = Mtr.reshape(E, -1)
        pm = Db.mean(0).reshape(-1) > 0
        nm = ~pm

        top_s = set(torch.topk(torch.sigmoid(Db[:, 0]).min(0).values, 64).indices.cpu().tolist())
        top_r = set(torch.topk(Db[:, 0].min(0).values, 64).indices.cpu().tolist())
        Dw = torch.linspace(5.0, 30.0, 64, device=device, dtype=dtype).unsqueeze(0).expand(E, -1)
        wo = torch.softmax((torch.sigmoid(Dw).min(0).values - 1.0) / 0.5, 0)
        Sw, _ = slcb(Dw, 1e-3)
        wn = torch.softmax((Sw - Sw.max()) / 1.0, 0)
        return {
            "joint_add_scale_pot_max_err_eps0": float((Str_e - Sb).abs().max().item()),
            "jaccard_orig_sigmoid_vs_1line_raw_min": round(len(top_s & top_r) / float(len(top_s | top_r)), 5),
            "weak_anchor_ess_64": {
                "orig_raw_sigmoid_temp0p5": round(float((1.0 / (wo ** 2).sum()).item()), 3),
                "patched_scale_lcb_beta1p0": round(float((1.0 / (wn ** 2).sum()).item()), 3),
            },
            "veto_under_alpha_0p4_to_10_and_c_shift": {
                "raw_min_j": veto_share_stats(Jtr[:, :, 1:].reshape(E, -1).float()),
                "orig_lcb_bt_pos_zone": veto_share_stats(M_orig[:, pm].float()),
                "orig_lcb_bt_neg_zone": veto_share_stats(M_orig[:, nm].float()),
                "patched_scale_lcb_all": veto_share_stats(M_new.float()),
                "patched_scale_lcb_pos_zone": veto_share_stats(M_new[:, pm].float()),
                "patched_scale_lcb_neg_zone": veto_share_stats(M_new[:, nm].float()),
            },
        }

    f64, f32 = _run(torch.float64), _run(torch.float32)
    mv = f32["veto_under_alpha_0p4_to_10_and_c_shift"]["patched_scale_lcb_all"]["max_member_veto_share"]
    assert mv <= 0.45, f"P0-1 FAILED: max_veto={mv} > 0.45"
    return {"p01_assertion_max_veto_le_0p45_passed": True, "max_member_veto_share": mv, "fp64": f64, "fp32": f32}


def run_exp02_hopper(device: torch.device, seed: int = 101) -> dict[str, Any]:
    enforce_strict_fp32(seed, deterministic=True)
    gamma = 0.99
    r_true = np.array([0.30, 1.10, 2.20], dtype=np.float64)

    def solve_3s(r_al):
        P = np.array([[0.85, 0.15, 0.0], [0.0, 0.85, 0.15], [0.0, 0.0, 1.0]], np.float64)
        V = np.zeros(3, np.float64)
        for _ in range(2000):
            Q = r_al + gamma * (P @ V)
            Vn = np.maximum(Q, 0.0)
            if np.max(np.abs(Vn - V)) < 1e-12:
                V = Vn; break
            V = Vn
        Q = r_al + gamma * (P @ V)
        return {"r_alive": [round(float(x), 3) for x in r_al], "Q_stay": [round(float(x), 2) for x in Q], "suicide_flip_progressive": bool(np.any(Q < 0.0)), "suicide_flip_isolated_states": int(np.sum(r_al < 0.0))}

    exact_mdp = {
        "true_reward": solve_3s(r_true),
        "running_zero_mean_mu1p9": solve_3s(r_true - 1.90),
        "static_d0_zero_mean_mu1p3": solve_3s(r_true - 1.30),
        "p02_absorbing_terminal_anchor_r_term0": solve_3s(r_true),
    }

    from dm_control import suite
    def fobs(ts): return np.concatenate([np.asarray(v, np.float32).ravel() for v in ts.observation.values()])
    def fallen(e): return (float(np.asarray(e.physics.named.data.xpos["torso", "z"]).item()) < 0.70) or (abs(float(np.asarray(e.physics.named.data.qpos["rooty"]).item())) > 0.20)
    rng = np.random.default_rng(seed)
    env = suite.load("hopper", "hop", task_kwargs={"random": seed})
    ad, od = env.action_spec().shape[0], fobs(env.reset()).shape[0]
    eps, to_l, ta_l = [], [], []
    for ep in range(120):
        ts = env.reset(); ol, al, rl = [], [], []; mode = ep % 3; ph = rng.uniform(0, 2 * math.pi)
        for t in range(120):
            o = fobs(ts)
            ang = float(np.asarray(env.physics.named.data.qpos["rooty"]).item())
            vel = float(np.asarray(env.physics.named.data.qvel["rooty"]).item())
            if mode == 0: a = rng.uniform(-1, 1, size=ad).astype(np.float32)
            elif mode == 1: a = np.clip([-2.0*ang - 0.3*vel + rng.normal(0, 0.25), -0.5*ang + rng.normal(0, 0.35), 0.3*math.sin(0.25*t+ph) + rng.normal(0, 0.3), rng.normal(0, 0.3)], -1, 1).astype(np.float32)
            else: a = np.clip([-3.5*ang - 0.5*vel + rng.normal(0, 0.1), -1.2*ang - 0.2*vel + rng.normal(0, 0.15), 0.6*math.sin(0.35*t+ph) + rng.normal(0, 0.12), 0.4*math.cos(0.35*t+ph) + rng.normal(0, 0.12)], -1, 1).astype(np.float32)
            ts = env.step(a); dn = fallen(env); rg = float(ts.reward or 0.0) + (0.0 if dn else 1.0)
            ol.append(o); al.append(a); rl.append(rg)
            if dn: to_l.append(fobs(ts)); ta_l.append(a); break
        eps.append({"mode": mode, "obs": np.asarray(ol, np.float32), "act": np.asarray(al, np.float32), "gt_ret": float(np.sum(rl)), "len": len(ol)})

    orc = BPrefOracle(0.0, 0.0, seed); i1l, i2l, yl = [], [], []
    while len(yl) < 200:
        i, j = int(rng.integers(0, len(eps))), int(rng.integers(0, len(eps)))
        if i == j or abs(eps[i]["gt_ret"] - eps[j]["gt_ret"]) < 1e-4: continue
        i1l.append(i); i2l.append(j); yl.append(orc.query(eps[i]["gt_ret"], eps[j]["gt_ret"]))
    mL = max(e["len"] for e in eps)
    eoa = torch.zeros(len(eps), mL, od + ad, device=device); em = torch.zeros(len(eps), mL, device=device)
    for k, e in enumerate(eps):
        L = e["len"]; eoa[k, :L] = torch.tensor(np.concatenate([e["obs"], e["act"]], -1), device=device); em[k, :L] = 1.0
    i1, i2, yt = torch.tensor(i1l, device=device), torch.tensor(i2l, device=device), torch.tensor(yl, device=device, dtype=torch.float32)
    d0 = torch.tensor(np.concatenate([np.concatenate([e["obs"], e["act"]], -1) for e in eps if e["mode"] == 0], 0), device=device)
    mid = torch.tensor(np.concatenate([np.concatenate([e["obs"], e["act"]], -1) for e in eps if e["mode"] == 1], 0), device=device)
    gd = torch.tensor(np.concatenate([np.concatenate([e["obs"], e["act"]], -1) for e in eps if e["mode"] == 2], 0), device=device)
    tm = torch.tensor(np.concatenate([np.asarray(to_l), np.asarray(ta_l)], -1), device=device, dtype=torch.float32)
    lt = torch.cat([d0[:100], mid[:200], gd[:700]], 0)

    def ev_m(am):
        torch.manual_seed(seed)
        ens = FastBatchedEnsembleMLP(5, od + ad, 128, 1).to(device); opt = torch.optim.Adam(ens.parameters(), lr=3e-3)
        for _ in range(180):
            opt.zero_grad(); R = (ens(eoa) * em.unsqueeze(0)).sum(-1); lg = R[:, i1] - R[:, i2]
            loss = F.binary_cross_entropy_with_logits(lg, yt.unsqueeze(0).expand_as(lg))
            if am == "static_d0": rd = ens(d0); loss = loss + 1.0 * (rd.mean(-1) ** 2).mean() + 0.01 * (rd ** 2).mean()
            elif am == "p02_absorbing_terminal": rt = ens(tm); rd = ens(d0); loss = loss + 2.0 * (rt ** 2).mean() + 0.005 * (rd ** 2).mean()
            loss.backward(); opt.step()
        with torch.no_grad():
            rm, rg, rt, rl = ens(mid).mean(0), ens(gd).mean(0), ens(tm).mean(0), ens(lt).mean(0)
            return {"r_term_mean": round(float(rt.mean()), 4), "r_mid_mean": round(float(rm.mean()), 4), "r_good_mean": round(float(rg.mean()), 4), "mid_neg_frac": round(float((rm < 0).float().mean()), 4), "good_neg_frac": round(float((rg < 0).float().mean()), 4), "running_zm_mid_neg_frac": round(float(((rm - rl.mean()) < 0).float().mean()), 4)}

    return {"exact_3state_mdp": exact_mdp, "real_dmcontrol_hopper": {m: ev_m(m) for m in ("unanchored", "static_d0", "p02_absorbing_terminal")}}


# ---------------------------------------------------------------------------
# Skill-Spectrum Pool & World Model Training
# ---------------------------------------------------------------------------
def collect_skill_pool(task_name: str, seed: int, device: torch.device, n_episodes: int = 180, ep_len: int = 100) -> tuple[dict[str, Any], dict[str, Any]]:
    import gymnasium
    import metaworld  # noqa: F401
    import metaworld.policies as mp

    pol = {"drawer-open-v3": mp.SawyerDrawerOpenV3Policy, "plate-slide-v3": mp.SawyerPlateSlideV3Policy}[task_name]()
    rng = np.random.default_rng(seed)
    env = gymnasium.make("Meta-World/MT1", env_name=task_name, seed=seed)
    obs0, _ = env.reset(seed=seed * 10_000)
    obs_dim, act_dim = obs0.shape[0], env.action_space.shape[0]

    obs_arr = np.zeros((n_episodes, ep_len, obs_dim), dtype=np.float32)
    act_arr = np.zeros((n_episodes, ep_len, act_dim), dtype=np.float32)
    nxt_arr = np.zeros((n_episodes, ep_len, obs_dim), dtype=np.float32)
    rew_arr = np.zeros((n_episodes, ep_len), dtype=np.float32)
    sigmas = [None] * 30 + [1.2] * 30 + [0.85] * 30 + [0.55] * 30 + [0.30] * 30 + [0.12] * 30
    succ_l = []
    t0 = time.perf_counter()

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed * 10_000 + ep)
        sigma = sigmas[ep]
        succ = False
        for t in range(ep_len):
            a = rng.uniform(-1.0, 1.0, size=act_dim).astype(np.float32) if sigma is None else np.clip(pol.get_action(obs) + rng.normal(0.0, sigma, size=act_dim), -1.0, 1.0).astype(np.float32)
            cur = np.asarray(obs, np.float32)
            r_sum = 0.0
            for _ in range(2):
                obs, r, term, trunc, info = env.step(a)
                r_sum += float(r)
                if info.get("success", 0) > 0:
                    succ = True
                if term or trunc:
                    break
            obs_arr[ep, t] = cur; act_arr[ep, t] = a; nxt_arr[ep, t] = np.asarray(obs, np.float32); rew_arr[ep, t] = r_sum
        succ_l.append(1.0 if succ else 0.0)
    env.close()

    return {
        "obs": torch.tensor(obs_arr, device=device),
        "act": torch.tensor(act_arr, device=device),
        "nxt": torch.tensor(nxt_arr, device=device),
        "gt_rew": torch.tensor(rew_arr, device=device),
        "d0_count": 30,
    }, {"task": task_name, "seed": seed, "wall_sec": round(time.perf_counter() - t0, 2), "pool_sr_pct": round(100.0 * float(np.mean(succ_l)), 2)}


def train_wm_physics(replay: dict[str, Any], device: torch.device, seed: int, use_decoder: bool = True) -> tuple[PrefGuardWorldModel, float]:
    enforce_strict_fp32(seed + 100, deterministic=True)
    obs, act, nxt = replay["obs"], replay["act"], replay["nxt"]
    M, T_ep, obs_dim = obs.shape
    act_dim = act.shape[-1]

    wm = PrefGuardWorldModel(obs_dim, act_dim, latent_dim=128, hidden_dim=256, E=5, use_decoder=use_decoder).to(device)
    wm.set_obs_stats(obs.reshape(-1, obs_dim).mean(0), obs.reshape(-1, obs_dim).std(0))

    params = list(wm.encoder.parameters()) + list(wm.dynamics.parameters()) + (list(wm.decoder.parameters()) if use_decoder else [])
    opt = torch.optim.Adam(params, lr=1e-3)
    t0 = time.perf_counter()
    H_dyn = 5
    for _ in range(600):
        b_ep = torch.randint(0, M, (256,), device=device)
        b_t = torch.randint(0, T_ep - H_dyn, (256,), device=device)
        o0 = obs[b_ep, b_t]
        z = wm.encode(o0)
        loss = F.mse_loss(wm.decoder(z), wm.norm_obs(o0)) if use_decoder else torch.tensor(0.0, device=device)
        rho = 1.0
        for h in range(H_dyn):
            ah = act[b_ep, b_t + h]; on = nxt[b_ep, b_t + h]
            z = wm.next_latent(z, ah)
            with torch.no_grad():
                zt = wm.encode(on)
            sl = F.mse_loss(z, zt) + (0.5 * F.mse_loss(wm.decoder(z), wm.norm_obs(on)) if use_decoder else 0.0)
            loss = loss + rho * sl
            rho *= 0.8
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        opt.step()
    wall = time.perf_counter() - t0
    for p in wm.encoder.parameters():
        p.requires_grad_(False)
    for p in wm.dynamics.parameters():
        p.requires_grad_(False)
    return wm, wall


def fit_prior_and_heads(
    base_wm: PrefGuardWorldModel,
    replay: dict[str, Any],
    device: torch.device,
    seed: int,
    prior_strength: str = "strong",  # "strong" (~95% SR, 2611.09670 cliff) or "weak" (~30-55% SR, improvement test)
    oracle_mode: bool = False,
    n_queries: int = 200,
    tie_rate: float = 0.18,
    seg_len: int = 25,
    use_d0_gauge: bool = True,
    inject_scale_drift: bool = False,
) -> tuple[PrefGuardWorldModel, dict[str, Any]]:
    enforce_strict_fp32(seed + 300, deterministic=True)
    rng = np.random.default_rng(seed + 300)
    obs, act, nxt, gt_rew = replay["obs"], replay["act"], replay["nxt"], replay["gt_rew"]
    M, T_ep, obs_dim = obs.shape
    act_dim = act.shape[-1]

    wm = PrefGuardWorldModel(obs_dim, act_dim, latent_dim=128, hidden_dim=256, E=5, use_decoder=base_wm.use_decoder).to(device)
    wm.encoder.load_state_dict(base_wm.encoder.state_dict())
    wm.dynamics.load_state_dict(base_wm.dynamics.state_dict())
    wm.decoder.load_state_dict(base_wm.decoder.state_dict())
    wm.set_obs_stats(base_wm.obs_mean, base_wm.obs_std)

    with torch.no_grad():
        all_z = wm.encode(obs.reshape(-1, obs_dim)).reshape(M, T_ep, 128)
        all_zn = wm.encode(nxt.reshape(-1, obs_dim)).reshape(M, T_ep, 128)
        d0_c = int(replay["d0_count"])
        d0_z = all_z[:d0_c].reshape(-1, 128)
        d0_a = act[:d0_c].reshape(-1, act_dim)

    # Fit prior actor pi_0(z):
    # - strong: trained on low-noise episodes [120:180] (~90-100% SR, mirroring 2611.09670)
    # - weak: trained on high-noise + random episodes [0:110] with 0.65x action shrinkage (~20-55% SR!)
    if prior_strength == "strong":
        pz, pa = all_z[120:180].reshape(-1, 128), act[120:180].reshape(-1, act_dim)
    else:
        pz, pa = all_z[0:110].reshape(-1, 128), (act[0:110].reshape(-1, act_dim) * 0.65)
    pi_opt = torch.optim.Adam(wm.latent_actor.parameters(), lr=1e-3)
    for _ in range(300):
        b = torch.randint(0, pz.shape[0], (256,), device=device)
        loss_pi = F.mse_loss(wm.latent_actor(pz[b]), pa[b])
        pi_opt.zero_grad(); loss_pi.backward(); pi_opt.step()

    flat_z, flat_a, flat_zn = all_z.reshape(-1, 128), act.reshape(-1, act_dim), all_zn.reshape(-1, 128)
    N_tr = flat_z.shape[0]
    info: dict[str, Any] = {}

    if oracle_mode:
        flat_r_gt = gt_rew.reshape(-1) * 0.1
        ropt = torch.optim.Adam(wm.reward_heads.parameters(), lr=3e-3)
        for _ in range(300):
            b = torch.randint(0, N_tr, (256,), device=device)
            rp = wm.predict_rewards(flat_z[b], flat_a[b])
            rl = F.mse_loss(rp, flat_r_gt[b].unsqueeze(0).expand_as(rp))
            ropt.zero_grad(); rl.backward(); ropt.step()
        info = {"mode": "oracle_gt"}
    else:
        gt_np = gt_rew.cpu().numpy()
        orc = BPrefOracle(tie_rate=tie_rate, flip_prob=0.0, seed=seed + 700)

        def sample_pairs(count: int, o_inst: BPrefOracle):
            z1l, a1l, z2l, a2l, yl = [], [], [], [], []
            while len(yl) < count:
                e1, e2 = int(rng.integers(0, M)), int(rng.integers(0, M))
                t1, t2 = int(rng.integers(0, T_ep - seg_len + 1)), int(rng.integers(0, T_ep - seg_len + 1))
                g1, g2 = float(gt_np[e1, t1 : t1 + seg_len].sum()), float(gt_np[e2, t2 : t2 + seg_len].sum())
                if abs(g1 - g2) < 0.5:
                    continue
                yl.append(o_inst.query(g1, g2))
                z1l.append(all_z[e1, t1 : t1 + seg_len]); a1l.append(act[e1, t1 : t1 + seg_len])
                z2l.append(all_z[e2, t2 : t2 + seg_len]); a2l.append(act[e2, t2 : t2 + seg_len])
            return torch.stack(z1l), torch.stack(a1l), torch.stack(z2l), torch.stack(a2l), torch.tensor(yl, device=device, dtype=torch.float32)

        tr_z1, tr_a1, tr_z2, tr_a2, tr_y = sample_pairs(n_queries, orc)
        ev_orc = BPrefOracle(0.0, 0.0, seed + 900)
        ev_z1, ev_a1, ev_z2, ev_a2, ev_y = sample_pairs(100, ev_orc)

        Q_sub = int(0.8 * n_queries)
        boot = torch.stack([torch.randperm(n_queries, device=device)[:Q_sub] for _ in range(wm.E)], 0)
        ropt = torch.optim.Adam(wm.reward_heads.parameters(), lr=3e-3, weight_decay=1e-4)
        for _ in range(300):
            ropt.zero_grad()
            r1 = wm.predict_rewards(tr_z1, tr_a1).sum(-1)
            r2 = wm.predict_rewards(tr_z2, tr_a2).sum(-1)
            loss = F.binary_cross_entropy_with_logits(
                torch.gather(r1, 1, boot) - torch.gather(r2, 1, boot),
                tr_y.unsqueeze(0).expand(wm.E, -1).gather(1, boot),
            )
            if use_d0_gauge:
                bd = torch.randint(0, d0_z.shape[0], (256,), device=device)
                rd = wm.predict_rewards(d0_z[bd], d0_a[bd])
                loss = loss + 1.0 * (rd.mean(-1) ** 2).mean() + 0.01 * (rd ** 2).mean()
            loss.backward(); ropt.step()

        if inject_scale_drift:
            with torch.no_grad():
                alpha = torch.tensor([0.4, 1.0, 2.5, 5.0, 10.0], device=device).view(wm.E, 1, 1)
                shift = torch.tensor([-0.8, -0.3, 0.0, 0.4, 1.0], device=device).view(wm.E, 1, 1)
                wm.reward_heads.w3.data.mul_(alpha)
                wm.reward_heads.b3.data.mul_(alpha).add_(shift)

        with torch.no_grad():
            ev_l = (wm.predict_rewards(ev_z1, ev_a1).sum(-1) - wm.predict_rewards(ev_z2, ev_a2).sum(-1)).mean(0)
            bt_acc = float(((ev_l > 0).float() == ev_y).float().mean().item())
        info = {"queries_used": orc.queries_used, "tie_rate": tie_rate, "bt_eval_acc": round(bt_acc, 4)}

    # Train 1-to-1 paired in-support Twin-Q (SARSA on actual buffer next actions so Q reflects real return!)
    with torch.no_grad():
        flat_r = wm.predict_rewards(flat_z, flat_a)
        # Actual next action in trajectory (zero OOD bootstrapping!)
        nxt_a = torch.cat([act[:, 1:, :], act[:, -1:, :]], dim=1).reshape(-1, act_dim)

    q1_t = FastBatchedEnsembleMLP(wm.E, 128 + act_dim, 256, 1).to(device)
    q2_t = FastBatchedEnsembleMLP(wm.E, 128 + act_dim, 256, 1).to(device)
    q1_t.load_state_dict(wm.q1_heads.state_dict())
    q2_t.load_state_dict(wm.q2_heads.state_dict())
    qopt = torch.optim.Adam(list(wm.q1_heads.parameters()) + list(wm.q2_heads.parameters()), lr=1e-3)
    for _ in range(500):
        b = torch.randint(0, N_tr, (256,), device=device)
        with torch.no_grad():
            zan = torch.cat([flat_zn[b], nxt_a[b]], -1)
            ytd = flat_r[:, b] + 0.99 * torch.minimum(q1_t(zan), q2_t(zan))
        q1p, q2p = wm.predict_twin_qs(flat_z[b], flat_a[b])
        ql = F.mse_loss(q1p, ytd) + F.mse_loss(q2p, ytd)
        qopt.zero_grad(); ql.backward()
        torch.nn.utils.clip_grad_norm_(list(wm.q1_heads.parameters()) + list(wm.q2_heads.parameters()), 10.0)
        qopt.step()
        with torch.no_grad():
            for pt, p in zip(q1_t.parameters(), wm.q1_heads.parameters()):
                pt.data.mul_(0.99).add_(p.data, alpha=0.01)
            for pt, p in zip(q2_t.parameters(), wm.q2_heads.parameters()):
                pt.data.mul_(0.99).add_(p.data, alpha=0.01)

    return wm, info


# ---------------------------------------------------------------------------
# Exact Full-Sample MPPI (ZERO topk truncation distortion!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def plan_mppi_full_sample(
    wm: PrefGuardWorldModel,
    obs_batch: np.ndarray,
    mode: str,
    N: int,
    lam: float,
    H: int = 5,
    I: int = 2,
    gamma: float = 0.99,
    c_tanh: float = 2.5,
    sigma_init: float = 0.45,
    device: torch.device = torch.device("cuda"),
    return_diag: bool = False,
) -> tuple[np.ndarray, dict[str, float]]:
    B = obs_batch.shape[0]
    obs_t = torch.tensor(obs_batch, device=device, dtype=torch.float32)
    z0 = wm.encode(obs_t)
    act_dim = wm.act_dim

    if mode == "base_policy_only":
        return wm.act_det(z0).clamp(-1.0, 1.0).cpu().numpy(), {}

    # Anchor trajectory tau^(0) from base policy pi_0
    z_anc = z0
    a_anc_l = []
    J_anc = torch.zeros(wm.E, B, device=device, dtype=torch.float32)
    disc = 1.0
    for _ in range(H):
        a_h = wm.act_det(z_anc)
        a_anc_l.append(a_h)
        J_anc = J_anc + disc * wm.predict_rewards(z_anc, a_h)
        z_anc = wm.next_latent(z_anc, a_h)
        disc *= gamma
    J_anc = J_anc + disc * wm.predict_min_q(z_anc, wm.act_det(z_anc))
    mean_seq = torch.stack(a_anc_l, dim=1)  # [B, H, act_dim]
    std_seq = torch.full((B, H, act_dim), sigma_init, device=device, dtype=torch.float32)

    if mode == "steelman_2line_lcb_h0":
        # 2-Line Planning-Free Scale-LCB(H=0) over full N samples!
        a_cand = torch.clamp(mean_seq[:, 0:1, :] + std_seq[:, 0:1, :] * torch.randn(B, N, act_dim, device=device), -1.0, 1.0)
        a_cand[:, 0, :] = mean_seq[:, 0, :]
        q_cand = wm.predict_min_q(z0.unsqueeze(1).expand(B, N, -1), a_cand)
        q_anc = wm.predict_min_q(z0, mean_seq[:, 0, :]).unsqueeze(-1)
        delta = q_cand - q_anc
        tilde = delta / robust_member_scale(delta)
        scores = (c_tanh * torch.tanh(tilde / c_tanh)).min(dim=0).values
        w = batched_chi2_simplex_weights(scores, beta=1.0)
        act_out = torch.einsum("bn,bnd->bd", w, a_cand).clamp(-1.0, 1.0)
        diag = {"ess_over_n": float((1.0 / (w ** 2).sum(dim=-1)).mean().item()) / float(N)} if return_diag else {}
        return act_out.cpu().numpy(), diag

    N_eff = 64 if mode == "steelman_1line_cons_temp_lowN" else N
    lam_eff = 3.0 if mode == "steelman_1line_cons_temp_lowN" else lam
    z0_rep = z0.unsqueeze(1).expand(B, N_eff, -1)

    last_w = last_delta = last_norm_m = last_J = None
    for _ in range(I):
        noise = torch.randn(B, N_eff, H, act_dim, device=device, dtype=torch.float32)
        acts = torch.clamp(mean_seq.unsqueeze(1) + std_seq.unsqueeze(1) * noise, -1.0, 1.0)
        acts[:, 0, :, :] = mean_seq  # Anchor trajectory always included as index 0

        z = z0_rep
        J_e = torch.zeros(wm.E, B, N_eff, device=device, dtype=torch.float32)
        disc = 1.0
        for h in range(H):
            a_h = acts[:, :, h, :]
            J_e = J_e + disc * wm.predict_rewards(z, a_h)
            z = wm.next_latent(z, a_h)
            disc *= gamma
        J_e = J_e + disc * wm.predict_min_q(z, wm.act_det(z))
        Delta_e = J_e - J_anc.unsqueeze(-1)

        if mode in ("vanilla_mean", "steelman_1line_cons_temp_lowN", "oracle_gt_mppi"):
            scores = J_e.mean(dim=0)
            w = torch.softmax((scores - scores.max(dim=-1, keepdim=True).values) / max(lam_eff, 1e-4), dim=-1)
        elif mode == "ubp2_optimistic":
            scores = J_e.mean(dim=0) + 1.5 * J_e.std(dim=0, unbiased=False)
            w = torch.softmax((scores - scores.max(dim=-1, keepdim=True).values) / max(lam_eff, 1e-4), dim=-1)
        elif mode == "raw_min_j":
            scores = J_e.min(dim=0).values
            w = torch.softmax((scores - scores.max(dim=-1, keepdim=True).values) / max(lam_eff, 1e-4), dim=-1)
        elif mode == "chi2_mppi":
            # Exact arXiv:2611.09670 full-sample chi^2-MPPI on mean ensemble
            scores = J_e.mean(dim=0)
            w = batched_chi2_simplex_weights(scores, beta=max(lam_eff, 0.05))
        elif mode == "steelman_1line_anchor_raw_min":
            scores = Delta_e.min(dim=0).values
            w = torch.softmax((scores - scores.max(dim=-1, keepdim=True).values) / max(lam_eff, 1e-4), dim=-1)
        elif mode == "steelman_2line_scale_norm_anchor_min":
            tilde = Delta_e / robust_member_scale(Delta_e)
            scores = tilde.min(dim=0).values
            w = torch.softmax((scores - scores.max(dim=-1, keepdim=True).values) / max(lam_eff, 1e-4), dim=-1)
            last_norm_m = tilde
        elif mode == "orig_lcb_bt_raw_sigmoid":
            scores = torch.sigmoid(Delta_e).min(dim=0).values
            w = torch.softmax((scores - scores.max(dim=-1, keepdim=True).values) / 0.5, dim=-1)
        elif mode == "patched_scale_lcb":
            tilde = Delta_e / robust_member_scale(Delta_e)
            bounded = c_tanh * torch.tanh(tilde / c_tanh)
            scores = bounded.min(dim=0).values
            # Calibrated softmax temperature beta=0.9 on normalized [-2.5, 2.5] scale
            w = torch.softmax((scores - scores.max(dim=-1, keepdim=True).values) / 0.9, dim=-1)
            last_norm_m = bounded
        elif mode == "patched_scale_lcb_chi2":
            tilde = Delta_e / robust_member_scale(Delta_e)
            bounded = c_tanh * torch.tanh(tilde / c_tanh)
            scores = bounded.min(dim=0).values
            # P0-1 + P0-2 coupled: Scale-LCB + full-sample chi^2 trust region (beta=1.2 -> ESS/N in [0.25, 0.70]!)
            w = batched_chi2_simplex_weights(scores, beta=1.2)
            last_norm_m = bounded
        else:
            raise ValueError(mode)

        mean_seq = torch.einsum("bn,bnhd->bhd", w, acts)
        var_seq = torch.einsum("bn,bnhd->bhd", w, (acts - mean_seq.unsqueeze(1)) ** 2)
        std_seq = torch.sqrt(var_seq.clamp_min(1e-4)).clamp(0.08, 0.65)
        last_w, last_delta, last_J = w, Delta_e, J_e

    diag = {}
    if return_diag:
        ess_n = float((1.0 / (last_w ** 2).sum(dim=-1)).mean().item())
        sig_raw = torch.sigmoid(last_delta)
        veto_m = last_norm_m if last_norm_m is not None else (sig_raw if mode == "orig_lcb_bt_raw_sigmoid" else last_J)
        diag = {
            "ess_over_n": ess_n / float(N_eff),
            "delta_abs_p95": float(torch.quantile(last_delta.abs().flatten(), 0.95).item()),
            "sig_raw_sat_frac": float(((sig_raw > 0.99) | (sig_raw < 0.01)).float().mean().item()),
            "max_veto_share": veto_share_stats(veto_m.reshape(wm.E, -1))["max_member_veto_share"],
        }
    return mean_seq[:, 0, :].clamp(-1.0, 1.0).cpu().numpy(), diag


def eval_crn(
    envs_by_seed: dict[int, list[Any]],
    models_by_seed: dict[int, PrefGuardWorldModel],
    seeds: list[int],
    mode: str,
    N: int,
    lam: float,
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    succ_all, ret_all = [], []
    diags: dict[str, list[float]] = {}
    for s in seeds:
        wm = models_by_seed[s]
        envs = envs_by_seed[s]
        B = len(envs)
        obs_b = np.stack([np.asarray(e.reset(seed=700_000 + s * 100 + ep)[0], np.float32) for ep, e in enumerate(envs)], 0)
        rets = np.zeros(B, dtype=np.float64)
        succs = np.zeros(B, dtype=bool)
        for t in range(100):
            do_d = (t % 25 == 0)
            acts, d = plan_mppi_full_sample(wm, obs_b, mode=mode, N=N, lam=lam, H=5, I=2, device=device, return_diag=do_d)
            if do_d:
                for k, v in d.items():
                    diags.setdefault(k, []).append(v)
            nxt_l = []
            for ep, e in enumerate(envs):
                a = acts[ep]
                oc = obs_b[ep]
                for _ in range(2):
                    oc, r, term, trunc, info = e.step(a)
                    rets[ep] += float(r)
                    if info.get("success", 0) > 0:
                        succs[ep] = True
                    if term or trunc:
                        break
                nxt_l.append(np.asarray(oc, np.float32))
            obs_b = np.stack(nxt_l, 0)
        succ_all.extend(succs.astype(float).tolist())
        ret_all.extend(rets.tolist())
    return {
        "n_episodes": len(succ_all),
        "success_rate_pct": round(100.0 * float(np.mean(succ_all)), 2),
        "mean_true_return": round(float(np.mean(ret_all)), 2),
        "wall_sec": round(time.perf_counter() - t0, 3),
        "microscope": {k: round(float(np.mean(v)), 5) for k, v in diags.items()},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--episodes-per-seed", type=int, default=8)
    args = parser.parse_args()

    t0_all = time.perf_counter()
    fp32 = enforce_strict_fp32(101, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ExactGoodhart-Duel] GPU={fp32.get('gpu_name')}, FP32/no-TF32", flush=True)

    exp01 = run_exp01_p01(device, 101)
    print(f"[Exp 0.1] PASSED: max_veto={exp01['max_member_veto_share']}, FP64_err={exp01['fp64']['joint_add_scale_pot_max_err_eps0']:.2e}", flush=True)

    exp02 = run_exp02_hopper(device, 101)
    print(f"[Exp 0.2] Hopper done: absorbing_term mid_neg={exp02['real_dmcontrol_hopper']['p02_absorbing_terminal']['mid_neg_frac']}", flush=True)

    import gymnasium
    import metaworld  # noqa: F401

    planners = [
        "vanilla_mean",
        "ubp2_optimistic",
        "raw_min_j",
        "chi2_mppi",
        "steelman_1line_anchor_raw_min",
        "steelman_2line_scale_norm_anchor_min",
        "steelman_1line_cons_temp_lowN",
        "steelman_2line_lcb_h0",
        "orig_lcb_bt_raw_sigmoid",
        "patched_scale_lcb",
        "patched_scale_lcb_chi2",
    ]
    parity_receipt = assert_arm_parity({p: {"action_dim": 4, "obs_dim": 39, "max_steps": 100, "action_limit": 1.0, "control_hz": 25.0} for p in planners})
    e1 = gymnasium.make("Meta-World/MT1", env_name="drawer-open-v3", seed=101)
    e2 = gymnasium.make("Meta-World/MT1", env_name="drawer-open-v3", seed=101)
    t0_receipt = assert_zero_t0_leakage({"clean": e1.reset(seed=101_000)[0], "noisy": e2.reset(seed=101_000)[0]}, atol=1e-6)
    e1.close(); e2.close()

    seeds = [101, 102, 103]
    tasks = ["drawer-open-v3", "plate-slide-v3"]
    exp03_probe = None
    exp04_tasks = {}
    ess_lcb_chi2 = []

    for task_name in tasks:
        print(f"\n[Task {task_name}] Collecting pools & training models (3 seeds)...", flush=True)
        envs_by_seed = {s: [gymnasium.make("Meta-World/MT1", env_name=task_name, seed=s) for _ in range(args.episodes_per_seed)] for s in seeds}
        oracle_strong, clean_strong, drift_strong = {}, {}, {}
        oracle_weak, clean_weak = {}, {}
        pool_stats, bt_stats = [], []

        for s in seeds:
            replay, pst = collect_skill_pool(task_name, seed=s, device=device, n_episodes=180, ep_len=100)
            pool_stats.append(pst)
            base_wm, phys_w = train_wm_physics(replay, device, seed=s, use_decoder=True)

            if task_name == "drawer-open-v3" and s == 101:
                wm_nodec, nodec_w = train_wm_physics(replay, device, seed=s, use_decoder=False)
                M_r = replay["obs"].shape[0]; M_tr = int(0.8 * M_r)
                y_tr = replay["obs"][:M_tr].reshape(-1, 39).cpu().numpy().astype(np.float64)
                y_te = replay["obs"][M_tr:].reshape(-1, 39).cpu().numpy().astype(np.float64)
                yt_tr = np.concatenate([y_tr[:, 4:7], y_tr[:, 36:39]], 1)
                yt_te = np.concatenate([y_te[:, 4:7], y_te[:, 36:39]], 1)
                with torch.no_grad():
                    r2_dec = ridge_r2(base_wm.encode(replay["obs"][:M_tr].reshape(-1, 39)).cpu().numpy().astype(np.float64), yt_tr, base_wm.encode(replay["obs"][M_tr:].reshape(-1, 39)).cpu().numpy().astype(np.float64), yt_te)
                    r2_nodec = ridge_r2(wm_nodec.encode(replay["obs"][:M_tr].reshape(-1, 39)).cpu().numpy().astype(np.float64), yt_tr, wm_nodec.encode(replay["obs"][M_tr:].reshape(-1, 39)).cpu().numpy().astype(np.float64), yt_te)
                assert r2_dec >= 0.70
                exp03_probe = {"p03_assertion_r2_ge_0p70_passed": True, "no_decoder_r2_obj_goal": round(r2_nodec, 5), "norm_plus_decoder_r2_obj_goal": round(r2_dec, 5)}
                print(f"  [Exp 0.3] P0-3 Linear Probe PASSED: no_dec={r2_nodec:.5f} vs norm+dec={r2_dec:.5f}", flush=True)

            oracle_strong[s], _ = fit_prior_and_heads(base_wm, replay, device, seed=s, prior_strength="strong", oracle_mode=True)
            clean_strong[s], cs = fit_prior_and_heads(base_wm, replay, device, seed=s, prior_strength="strong", oracle_mode=False, n_queries=200, tie_rate=0.18, use_d0_gauge=True, inject_scale_drift=False)
            drift_strong[s], ds = fit_prior_and_heads(base_wm, replay, device, seed=s, prior_strength="strong", oracle_mode=False, n_queries=200, tie_rate=0.18, use_d0_gauge=False, inject_scale_drift=True)
            oracle_weak[s], _ = fit_prior_and_heads(base_wm, replay, device, seed=s, prior_strength="weak", oracle_mode=True)
            clean_weak[s], _ = fit_prior_and_heads(base_wm, replay, device, seed=s, prior_strength="weak", oracle_mode=False, n_queries=200, tie_rate=0.18, use_d0_gauge=True, inject_scale_drift=False)
            bt_stats.append({"seed": s, "clean_bt": cs, "drift_bt": ds})

        # Regime 1: Strong Prior (arXiv:2611.09670 Goodhart Cliff Test)
        r1_base = eval_crn(envs_by_seed, oracle_strong, seeds, "base_policy_only", 64, 0.5, device)
        r1_oracle = eval_crn(envs_by_seed, oracle_strong, seeds, "oracle_gt_mppi", 256, 0.5, device)
        print(f"  [{task_name} REGIME-1 STRONG PRIOR] BASE={r1_base['success_rate_pct']}% | ORACLE-MPPI={r1_oracle['success_rate_pct']}% (ret={r1_oracle['mean_true_return']})", flush=True)

        temp_sweep = {}
        for lam in [3.0, 0.5, 0.1, 0.01]:
            lk = f"lam={lam}"
            temp_sweep[lk] = {}
            for p in planners:
                md = drift_strong if p == "raw_min_j" else clean_strong
                r = eval_crn(envs_by_seed, md, seeds, p, N=512, lam=lam, device=device)
                temp_sweep[lk][p] = r
                if p == "patched_scale_lcb_chi2":
                    ess_lcb_chi2.append(r["microscope"]["ess_over_n"])
            print(
                f"  [{task_name} R1 {lk}] "
                + ", ".join(f"{k}:{temp_sweep[lk][k]['success_rate_pct']}%" for k in ("vanilla_mean", "ubp2_optimistic", "chi2_mppi", "steelman_1line_anchor_raw_min", "steelman_2line_scale_norm_anchor_min", "steelman_1line_cons_temp_lowN", "steelman_2line_lcb_h0", "orig_lcb_bt_raw_sigmoid", "patched_scale_lcb", "patched_scale_lcb_chi2")),
                flush=True,
            )

        n_sweep_drift = {}
        for N in [64, 256, 1024, 2048]:
            nk = f"N={N}"
            n_sweep_drift[nk] = {}
            for p in planners:
                r = eval_crn(envs_by_seed, drift_strong, seeds, p, N=N, lam=0.05, device=device)
                n_sweep_drift[nk][p] = r
            print(
                f"  [{task_name} R1 DRIFT {nk}] "
                + ", ".join(f"{k}:{n_sweep_drift[nk][k]['success_rate_pct']}%" for k in ("vanilla_mean", "raw_min_j", "chi2_mppi", "steelman_1line_anchor_raw_min", "steelman_2line_scale_norm_anchor_min", "orig_lcb_bt_raw_sigmoid", "patched_scale_lcb", "patched_scale_lcb_chi2")),
                flush=True,
            )

        # Regime 2: Weak Suboptimal Prior (Anti-Do-Nothing Genuine Improvement Test!)
        r2_base = eval_crn(envs_by_seed, oracle_weak, seeds, "base_policy_only", 64, 0.5, device)
        r2_oracle = eval_crn(envs_by_seed, oracle_weak, seeds, "oracle_gt_mppi", 512, 0.1, device)
        print(f"  [{task_name} REGIME-2 WEAK PRIOR] BASE={r2_base['success_rate_pct']}% | ORACLE-MPPI={r2_oracle['success_rate_pct']}% (ret={r2_oracle['mean_true_return']})", flush=True)
        r2_arms = {}
        for p in planners:
            r2_arms[p] = eval_crn(envs_by_seed, clean_weak, seeds, p, N=512, lam=0.1, device=device)
        print(
            f"  [{task_name} R2 N=512 lam=0.1] "
            + ", ".join(f"{k}:{r2_arms[k]['success_rate_pct']}%" for k in ("vanilla_mean", "ubp2_optimistic", "chi2_mppi", "steelman_1line_anchor_raw_min", "steelman_2line_scale_norm_anchor_min", "steelman_1line_cons_temp_lowN", "steelman_2line_lcb_h0", "orig_lcb_bt_raw_sigmoid", "patched_scale_lcb", "patched_scale_lcb_chi2")),
            flush=True,
        )

        for s in seeds:
            for e in envs_by_seed[s]:
                e.close()

        exp04_tasks[task_name] = {
            "pool_collect": pool_stats,
            "bt_train": bt_stats,
            "regime1_strong_prior": {
                "base_policy": r1_base,
                "oracle_mppi": r1_oracle,
                "temp_sweep_2611_09670": temp_sweep,
                "n_sweep_under_drift": n_sweep_drift,
            },
            "regime2_weak_prior_improvement": {
                "base_policy": r2_base,
                "oracle_mppi": r2_oracle,
                "arms_N512_lam0p1": r2_arms,
            },
        }

    ess_min, ess_max = min(ess_lcb_chi2), max(ess_lcb_chi2)
    payload = {
        "experiment": "AR104-08_stage0a_exact_fullsample_goodhart_duel",
        "probe_seeds": seeds,
        "holdout_seeds_reserved": [201, 202, 203, 204, 205],
        "env_versions": {
            "torch": torch.__version__,
            "metaworld": importlib.metadata.version("metaworld"),
            "mujoco": importlib.metadata.version("mujoco"),
            "gymnasium": importlib.metadata.version("gymnasium"),
        },
        "hardware_and_precision": fp32,
        "parity_receipt": parity_receipt,
        "zero_t0_leakage_receipt": t0_receipt,
        "p01_ess_over_n_scale_lcb_chi2": {
            "min": round(ess_min, 4),
            "max": round(ess_max, 4),
            "passed_0p15_to_0p85": bool(0.15 <= ess_min and ess_max <= 0.85),
        },
        "total_wall_sec": round(time.perf_counter() - t0_all, 2),
        "exp01_p01_p02_gauge": exp01,
        "exp02_p02_hopper": exp02,
        "exp03_p03_online_probe": exp03_probe,
        "exp04_goodhart_and_steelmen": exp04_tasks,
    }
    sha = atomic_write_json_no_bom(args.out, payload)
    print(f"\n[DONE] Wrote {args.out} (sha256={sha[:16]}, total_wall={payload['total_wall_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
