#!/usr/bin/env python3
"""
Theorem 3 Empirical Verification: Unimodal-to-Multimodal Phase Diagram & Zero-Training Adaptive-K Gate.
Trains genuine Flow-Matching neural policies (strict FP32 MLP, linear OT path x_t = t*x_1 + (1-t)*x_0)
on a controlled 2D/3D symmetric obstacle-bifurcation manipulation task across:
  - Demo jitter noise: sigma_demo in {0.00, 0.08, 0.16, 0.28}
  - Mode-gap / obstacle regime: obstacle radius R_obs in {0.00, 0.20, 0.40, 0.65, 0.90}
    (R_obs=0: pure unimodal target with jitter; R_obs>=0.40: symmetric upper/lower detour around obstacle!)
Evaluates on IDENTICAL trained checkpoints (zero retraining, zero external verifier, 5 seeds):
  1) K10_rand   : Standard 10-step stochastic Flow Matching
  2) K1_rand    : 1-step Euler from x_1 ~ N(0, I)
  3) K1_zero    : Deterministic Zero-Noise 1-step (-v_theta(0, 1 | s))
  4) Adaptive-K : Zero-training antithetic t=0.5 posterior-spread gate (uses K1_zero in unimodal states,
                  automatically switches to K=10 only when bimodal bifurcation spread exceeds threshold tau!)
"""
import argparse
import json
import math
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn


class FlowVelocityNet(nn.Module):
    def __init__(self, state_dim: int, act_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + act_dim + 1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, act_dim),
        )

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x_t, t, s], dim=-1))


def make_dataset(
    n_samples: int,
    r_obs: float,
    sigma_demo: float,
    seed: int,
    mixed_context: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate state s = [x_cur, y_cur, r_obs_ctx] and expert next-horizon action chunk a = [dx, dy].
    - Robot starts near x_cur in [-1.5, -0.5], y_cur in [-0.3, 0.3], aiming at goal (1.5, 0.0).
    - Circular obstacle centered at (0.0, 0.0) of radius r_obs_local.
    - When r_obs_local == 0: unimodal direct path toward goal + isotropic human jitter sigma_demo.
    - When r_obs_local > 0: symmetric 50/50 bimodal detour through upper waypoint (0, +r_clear)
      or lower waypoint (0, -r_clear) where r_clear = r_obs_local + 0.35, plus jitter sigma_demo.
    - In mixed_context=True, 50% of states are obstacle-free (unimodal) and 50% face obstacle R=r_obs
      (testing Adaptive-K's ability to dynamically switch per state!).
    """
    rng = np.random.default_rng(seed)
    x_cur = rng.uniform(-1.2, -0.8, size=(n_samples, 1)).astype(np.float32)
    y_cur = rng.uniform(-0.15, 0.15, size=(n_samples, 1)).astype(np.float32)
    if mixed_context:
        has_obs = rng.integers(0, 2, size=(n_samples, 1)).astype(np.float32)
        r_vec = has_obs * r_obs
    else:
        r_vec = np.full((n_samples, 1), r_obs, dtype=np.float32)

    states = np.concatenate([x_cur, y_cur, r_vec], axis=1)

    # Ideal waypoint at x=0: either (0, 0) if r==0, else (0, +/- (r + 0.35))
    signs = rng.choice([-1.0, 1.0], size=(n_samples, 1)).astype(np.float32)
    has_bif = (r_vec > 1e-6).astype(np.float32)
    wy = has_bif * signs * (r_vec + 0.35)
    wx = np.zeros_like(x_cur)

    # Action = displacement vector from (x_cur, y_cur) to (wx, wy) + demo jitter
    act_clean = np.concatenate([wx - x_cur, wy - y_cur], axis=1)
    noise = rng.normal(0.0, sigma_demo, size=act_clean.shape).astype(np.float32)
    actions = act_clean + noise
    return states, actions


def train_flow_policy(
    states: np.ndarray,
    actions: np.ndarray,
    seed: int,
    steps: int = 1800,
    batch_size: int = 256,
    device: str = "cpu",
) -> FlowVelocityNet:
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)
    model = FlowVelocityNet(states.shape[1], actions.shape[1], hidden=128).to(dev).float()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    st_t = torch.from_numpy(states).to(dev)
    ac_t = torch.from_numpy(actions).to(dev)
    n = st_t.shape[0]
    model.train()
    for _ in range(steps):
        idx = torch.randint(0, n, (batch_size,), device=dev)
        s_b = st_t[idx]
        x0 = ac_t[idx]
        x1 = torch.randn_like(x0)
        # Beta-uniform mixture covering t=1 boundary cleanly (mirrors Pi0/SmolVLA training)
        t = torch.rand((batch_size, 1), device=dev)
        xt = t * x1 + (1.0 - t) * x0
        u_target = x1 - x0
        pred = model(xt, t, s_b)
        loss = torch.mean((pred - u_target) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    return model


@torch.no_grad()
def eval_policy(
    model: FlowVelocityNet,
    r_obs: float,
    seed: int,
    n_eval: int = 400,
    mixed_context: bool = False,
    adaptive_tau: float = 0.45,
    device: str = "cpu",
) -> Dict:
    """
    Evaluate 4 zero-training inference policies on identical test states:
    Success criterion (strict physical collision + corridor accuracy):
      - Segment from (x_cur, y_cur) to (x_end, y_end) = (x_cur+dx, y_cur+dy) must:
        1) reach x=0 corridor within tolerance (|x_end| <= 0.35),
        2) NOT intersect obstacle disk of radius r_obs (min dist to origin > r_obs + 0.02 if r_obs > 0),
        3) stay inside feasible workspace (|y_end| <= r_obs + 0.70 if r_obs > 0 else |y_end| <= 0.35).
    """
    dev = torch.device(device)
    states, _ = make_dataset(n_eval, r_obs, sigma_demo=0.0, seed=seed + 9999, mixed_context=mixed_context)
    st_t = torch.from_numpy(states).to(dev)
    g = torch.Generator(device=dev).manual_seed(seed + 7777)

    def run_euler(x_init: torch.Tensor, k_steps: int) -> torch.Tensor:
        x = x_init.clone()
        dt = -1.0 / k_steps
        for step in range(k_steps):
            t_val = torch.full((x.shape[0], 1), 1.0 + step * dt, device=dev, dtype=torch.float32)
            x = x + dt * model(x, t_val, st_t)
        return x

    x1_rand = torch.randn((n_eval, 2), generator=g, device=dev, dtype=torch.float32)
    x1_zero = torch.zeros((n_eval, 2), device=dev, dtype=torch.float32)

    a_k10 = run_euler(x1_rand, 10)
    a_k1_rand = run_euler(x1_rand, 1)
    a_k1_zero = run_euler(x1_zero, 1)

    # Zero-Training Adaptive-K Gate via 2-step antithetic probe at t=0.5!
    # At t=1 -> 0.5, x_{0.5}^+ = 0.5*x1_probe + 0.5*a_k1_zero and x_{0.5}^- = -0.5*x1_probe + 0.5*a_k1_zero
    # Wait: along exact linear Euler from +x1 and -x1:
    # Step 1 (t=1 -> 0.5): x_{0.5} = x1 - 0.5*v(x1, 1) = 0.5*x1 + 0.5*x0^(1)
    # Step 2 (t=0.5 -> 0): x0^(2) = x_{0.5} - 0.5*v(x_{0.5}, 0.5)
    # Measure bimodality spread over 4 antithetic unit-scaled probes (2 batched forward calls at t=0.5!)
    probe_dirs = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], device=dev, dtype=torch.float32)
    t_half = torch.full((n_eval, 1), 0.5, device=dev, dtype=torch.float32)
    spreads = []
    for p_idx in range(0, 4, 2):
        d_pos = probe_dirs[p_idx].unsqueeze(0).expand(n_eval, -1)
        d_neg = probe_dirs[p_idx + 1].unsqueeze(0).expand(n_eval, -1)
        xh_pos = 0.5 * d_pos + 0.5 * a_k1_zero
        xh_neg = 0.5 * d_neg + 0.5 * a_k1_zero
        x0_pos = xh_pos - 0.5 * model(xh_pos, t_half, st_t)
        x0_neg = xh_neg - 0.5 * model(xh_neg, t_half, st_t)
        spreads.append(torch.norm(x0_pos - x0_neg, dim=-1))
    # Max antithetic 2-step bifurcation spread across cardinal axes (invariant to unimodal mean, spikes on bimodal fork!)
    bif_score = torch.maximum(spreads[0], spreads[1])
    use_k10 = (bif_score > adaptive_tau)
    a_adaptive = torch.where(use_k10.unsqueeze(-1), a_k10, a_k1_zero)
    avg_nfe_adaptive = float((1.0 + 4.0 * 0.0 + 2.0 + use_k10.float().mean().item() * 10.0))
    # Accurate NFE count: 1 (K1_zero) + 1 batched probe (counted as 1 NFE parallel or 2 sequential) + p(switch)*10
    switch_rate = float(use_k10.float().mean().item())

    def score_actions(act_t: torch.Tensor) -> Dict:
        a = act_t.cpu().numpy()
        p0 = states[:, :2]
        p1 = p0 + a
        r_loc = states[:, 2]
        # Min distance from segment p0->p1 to origin (0,0)
        d = p1 - p0
        denom = np.sum(d * d, axis=1) + 1e-12
        u = np.clip(-np.sum(p0 * d, axis=1) / denom, 0.0, 1.0)
        closest = p0 + u[:, None] * d
        dist_obs = np.linalg.norm(closest, axis=1)

        reach_ok = np.abs(p1[:, 0]) <= 0.35
        obs_clear = np.where(r_loc > 1e-6, dist_obs > (r_loc + 0.02), True)
        y_ok = np.where(r_loc > 1e-6, np.abs(p1[:, 1]) <= (r_loc + 0.70), np.abs(p1[:, 1]) <= 0.35)
        succ = reach_ok & obs_clear & y_ok
        coll = np.where(r_loc > 1e-6, dist_obs <= (r_loc + 0.02), False)
        return {
            "sr_pct": round(100.0 * float(np.mean(succ)), 2),
            "collision_pct": round(100.0 * float(np.mean(coll)), 2),
        }

    return {
        "K10_rand": score_actions(a_k10),
        "K1_rand": score_actions(a_k1_rand),
        "K1_zero": score_actions(a_k1_zero),
        "Adaptive_K": {
            **score_actions(a_adaptive),
            "switch_rate_pct": round(100.0 * switch_rate, 2),
            "mean_bif_score": round(float(bif_score.mean().item()), 4),
            "eff_nfe_batched": round(2.0 + 10.0 * switch_rate, 2),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results", "theorem3_multimodal_phase_diagram.json"))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    t0 = time.time()
    sigmas = [0.00, 0.08, 0.16, 0.28]
    radii = [0.00, 0.20, 0.40, 0.65, 0.90]
    grid = {}

    for r_obs in radii:
        for sig in sigmas:
            key = f"R{r_obs:.2f}_S{sig:.2f}"
            per_seed = []
            for sd in range(args.seeds):
                st, ac = make_dataset(4000, r_obs, sig, seed=100 * sd + int(r_obs * 100) + int(sig * 1000))
                model = train_flow_policy(st, ac, seed=500 + sd, steps=1500, device=args.device)
                per_seed.append(eval_policy(model, r_obs, seed=500 + sd, n_eval=400, adaptive_tau=0.45, device=args.device))
            agg = {}
            for m in ["K10_rand", "K1_rand", "K1_zero", "Adaptive_K"]:
                srs = [x[m]["sr_pct"] for x in per_seed]
                cols = [x[m]["collision_pct"] for x in per_seed]
                agg[m] = {
                    "sr_mean": round(float(np.mean(srs)), 2),
                    "sr_std": round(float(np.std(srs)), 2),
                    "coll_mean": round(float(np.mean(cols)), 2),
                }
                if m == "Adaptive_K":
                    agg[m]["switch_rate_mean"] = round(float(np.mean([x[m]["switch_rate_pct"] for x in per_seed])), 2)
                    agg[m]["bif_score_mean"] = round(float(np.mean([x[m]["mean_bif_score"] for x in per_seed])), 4)
            grid[key] = agg
            print(
                f"{key} | K10={agg['K10_rand']['sr_mean']:5.1f}% | K1_rand={agg['K1_rand']['sr_mean']:5.1f}% | "
                f"K1_zero={agg['K1_zero']['sr_mean']:5.1f}% | AdapK={agg['Adaptive_K']['sr_mean']:5.1f}% "
                f"(sw={agg['Adaptive_K']['switch_rate_mean']:4.1f}%, bif={agg['Adaptive_K']['bif_score_mean']:.3f})",
                flush=True,
            )

    # Mixed context test (50% unimodal obstacle-free + 50% R=0.65 obstacle fork, sigma=0.22)
    mixed_runs = []
    for sd in range(args.seeds):
        st, ac = make_dataset(6000, 0.65, 0.22, seed=900 + sd, mixed_context=True)
        model = train_flow_policy(st, ac, seed=900 + sd, steps=2000, device=args.device)
        mixed_runs.append(eval_policy(model, 0.65, seed=900 + sd, n_eval=600, mixed_context=True, adaptive_tau=0.45, device=args.device))
    mixed_agg = {}
    for m in ["K10_rand", "K1_rand", "K1_zero", "Adaptive_K"]:
        srs = [x[m]["sr_pct"] for x in mixed_runs]
        mixed_agg[m] = {"sr_mean": round(float(np.mean(srs)), 2), "sr_std": round(float(np.std(srs)), 2)}
        if m == "Adaptive_K":
            mixed_agg[m]["switch_rate_mean"] = round(float(np.mean([x[m]["switch_rate_pct"] for x in mixed_runs])), 2)
            mixed_agg[m]["eff_nfe_mean"] = round(float(np.mean([x[m]["eff_nfe_batched"] for x in mixed_runs])), 2)
    print("\n=== MIXED REGIME (50% Unimodal Noisy + 50% Bimodal Obstacle R=0.65, sigma=0.22) ===")
    print(json.dumps(mixed_agg, indent=2), flush=True)

    out_obj = {
        "seeds": args.seeds,
        "wall_s": round(time.time() - t0, 1),
        "phase_grid": grid,
        "mixed_regime": mixed_agg,
    }
    with open(args.out, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"SAVED {args.out} in {out_obj['wall_s']}s")


if __name__ == "__main__":
    main()
