"""
AR108-06 G20 Surgical Diagnostic:
Tests whether AutoDelta_v2's T1a loss against DeltaProduct2 & SF_ResMLP_Norm was caused by:
  (a) 3-ball chaos / insufficient steps, OR
  (b) P0-1 damped feedback gradient (lam_grad=0.0/0.1) & bias=-4.0 severing closed-loop BPTT, OR
  (c) A genuine fundamental Catch-22 of closed-loop Householder state feedback!

Evaluates 7 targeted arms (including lam_grad=1.0 full BPTT for both AutoDelta_v2 and SF_ResMLP_Norm) on:
  1. Clean 1-Ball Elastic Wall-Bounce Pure Blind Imagination (H_burnin=8 -> H_blind=20, 45, 80)
  2. Clean 2-Ball Elastic Wall-Bounce + Collision Pure Blind Imagination (H_burnin=8 -> H_blind=20, 45, 80)
  3. Endpoint-Only S_5 Shell Game check on AutoDelta_v2_Lam10_BiasM15 (to verify S_5 doesn't regress!)
Strict FP32 (allow_tf32=False), pro6000-gpu0, equal-steps AND equal-wall-clock!
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
for cand in [HERE, HERE.parent / "common", HERE.parent.parent / "experiments" / "common"]:
    if (cand / "tier1_harness.py").is_file():
        sys.path.insert(0, str(cand))
        break
sys.path.insert(0, str(HERE))

import tier1_harness as th
from models_autodelta_v2 import (
    AutoDeltaWMv2Core,
    ChunkParallelDeltaProduct2Core,
    GRUFullBPTTCore,
    SFResMLPNormCore,
    SlotDLinOSSCore,
    count_parameters,
)
from stage0a_v2_funnel import S5_ACT_DIM, generate_s5_endpoint_batch


def simulate_nball_bounce(
    n_episodes: int,
    horizon: int,
    n_balls: int,
    seed: int,
    speed_range: tuple[float, float] = (0.065, 0.105),
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    r = 0.14
    lim = 1.0 - r
    pos = np.zeros((n_episodes, n_balls, 2), dtype=np.float32)
    vel = np.zeros((n_episodes, n_balls, 2), dtype=np.float32)
    for ep in range(n_episodes):
        pts = []
        for b in range(n_balls):
            for _ in range(200):
                p = rng.uniform(-lim + 0.04, lim - 0.04, size=2).astype(np.float32)
                if all(np.linalg.norm(p - q) > 2.3 * r for q in pts):
                    pts.append(p)
                    break
            else:
                pts.append(np.array([-0.4 + 0.8 * b, 0.0], dtype=np.float32))
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            spd = float(rng.uniform(speed_range[0], speed_range[1]))
            vel[ep, b] = [spd * math.cos(ang), spd * math.sin(ang)]
        pos[ep] = np.stack(pts, axis=0)

    hist = np.zeros((n_episodes, horizon, n_balls, 2), dtype=np.float32)
    dt = 0.25
    for t in range(horizon):
        hist[:, t] = pos
        for _ in range(4):
            pos = pos + vel * dt
            lo = pos < -lim
            pos = np.where(lo, -2.0 * lim - pos, pos)
            vel = np.where(lo, -vel, vel)
            hi = pos > lim
            pos = np.where(hi, 2.0 * lim - pos, pos)
            vel = np.where(hi, -vel, vel)
            for i in range(n_balls):
                for j in range(i + 1, n_balls):
                    diff = pos[:, i] - pos[:, j]
                    d2 = (diff * diff).sum(axis=-1)
                    coll = d2 < (2.0 * r) ** 2
                    if np.any(coll):
                        d = np.sqrt(np.maximum(d2[coll], 1e-8))[:, None]
                        nrm = diff[coll] / d
                        vn = ((vel[coll, i] - vel[coll, j]) * nrm).sum(axis=-1, keepdims=True)
                        imp = np.where(vn < 0.0, -vn * nrm, 0.0)
                        vel[coll, i] += imp
                        vel[coll, j] -= imp
                        ov = (2.0 * r - d) * 0.501
                        pos[coll, i] += ov * nrm
                        pos[coll, j] -= ov * nrm
    return hist


def build_diag_core(arm: str, obs_dim: int, act_dim: int, out_dim: int) -> nn.Module:
    if arm == "AutoDelta_v2_Lam00_B4":
        return AutoDeltaWMv2Core(obs_dim, act_dim, out_dim, num_heads=8, d_k=32, d_v=32, d_ctrl=112, lam_grad=0.0)
    if arm == "AutoDelta_v2_Lam10_B0":
        c = AutoDeltaWMv2Core(obs_dim, act_dim, out_dim, num_heads=8, d_k=32, d_v=32, d_ctrl=112, lam_grad=1.0)
        with torch.no_grad():
            c.fb_head.bias[64:66] = 0.0  # active feedback reflections from step 0!
            c.fb_head.bias[-1] = -1.5
        return c
    if arm == "AutoDelta_v2_Lam10_BM15":
        c = AutoDeltaWMv2Core(obs_dim, act_dim, out_dim, num_heads=8, d_k=32, d_v=32, d_ctrl=112, lam_grad=1.0)
        with torch.no_grad():
            c.fb_head.bias[64:66] = -1.5
            c.fb_head.bias[-1] = -2.0
        return c
    if arm == "Veto1b_DeltaProduct2_ChunkParallel":
        return ChunkParallelDeltaProduct2Core(obs_dim, act_dim, out_dim, num_heads=8, d_k=32, d_v=32, d_hidden=112, n_factors=2, decoupled_action=False, chunk_size=8)
    if arm == "Steelman_SF_ResMLP_Norm_Lam00":
        return SFResMLPNormCore(obs_dim, act_dim, out_dim, num_heads=8, d_k=32, d_v=32, d_ctrl=120, lam_grad=0.0)
    if arm == "Steelman_SF_ResMLP_Norm_Lam10":
        return SFResMLPNormCore(obs_dim, act_dim, out_dim, num_heads=8, d_k=32, d_v=32, d_ctrl=120, lam_grad=1.0)
    if arm == "Veto1c_Slot_DLinOSS":
        return SlotDLinOSSCore(obs_dim, act_dim, out_dim, num_slots=8, d_complex=52, d_ctrl=128)
    if arm == "Veto1e_GRU_FullBPTT":
        return GRUFullBPTTCore(obs_dim, act_dim, out_dim, d_hidden=172)
    raise ValueError(arm)


class DiagWrapper(nn.Module):
    def __init__(self, arm: str, in_dim: int, out_dim: int, act_dim: int = 2):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, 128), nn.SiLU(), nn.Linear(128, 128))
        self.core = build_diag_core(arm, 128, act_dim, 128)
        self.out_head = nn.Sequential(nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, out_dim))

    def forward(self, x: torch.Tensor, a: torch.Tensor, obs_mask: torch.Tensor | None = None):
        y, _, d = self.core.forward_sequence(self.in_proj(x), a, obs_mask=obs_mask, return_diagnostics=True)
        return self.out_head(y), d


def run_bounce_diag(n_balls: int, device: torch.device, steps: int = 1200, seed: int = 101) -> dict[str, Any]:
    name = f"Diag_{n_balls}Ball_Elastic_BlindImag"
    print(f"\n================ {name} (burn-in=8 -> blind=20, 45, 80) ================", flush=True)
    tr = torch.from_numpy(simulate_nball_bounce(2400, 34, n_balls, seed + 100 * n_balls).reshape(2400, 34, 2 * n_balls)).to(device)
    te = torch.from_numpy(simulate_nball_bounce(256, 92, n_balls, seed + 90000 + 100 * n_balls).reshape(256, 92, 2 * n_balls)).to(device)
    burn_in = 8
    arms = [
        "AutoDelta_v2_Lam00_B4",
        "AutoDelta_v2_Lam10_B0",
        "AutoDelta_v2_Lam10_BM15",
        "Veto1b_DeltaProduct2_ChunkParallel",
        "Steelman_SF_ResMLP_Norm_Lam00",
        "Steelman_SF_ResMLP_Norm_Lam10",
        "Veto1c_Slot_DLinOSS",
        "Veto1e_GRU_FullBPTT",
    ]
    res: dict[str, Any] = {}
    for arm in arms:
        th.enforce_strict_fp32(seed=seed, deterministic=True)
        rng = np.random.default_rng(seed + 555)
        m = DiagWrapper(arm, 2 * n_balls, 2 * n_balls, act_dim=2).to(device)
        np_cnt = count_parameters(m)
        opt = torch.optim.AdamW(m.parameters(), lr=2.0e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

        def eval_m() -> dict[str, Any]:
            m.eval()
            N_e, T_e = te.shape[0], te.shape[1] - 1
            a = torch.zeros(N_e, T_e, 2, device=device)
            om = torch.zeros(N_e, T_e, device=device); om[:, :burn_in] = 1.0
            with torch.no_grad():
                p, d = m(te[:, :-1], a, obs_mask=om)
            gt = te[:, 1:]
            sq = (p - gt).pow(2)
            dist_px = torch.linalg.vector_norm(p.view(N_e, T_e, n_balls, 2) - gt.view(N_e, T_e, n_balls, 2), dim=-1) * 32.0
            out = {"max_frob": round(float(d["max_frob_ratio_per_step"].max().item()), 4) if "max_frob_ratio_per_step" in d else 0.0}
            for Hb in (20, 45, 80):
                sl = slice(burn_in, burn_in + Hb)
                out[f"H{Hb}"] = {
                    "mse": round(float(sq[:, sl].mean().item()), 5),
                    "err_px": round(float(dist_px[:, sl].mean().item()), 2),
                    "rec5_pct": round(float((dist_px[:, sl] < 5.0).float().mean().item() * 100.0), 1),
                }
            m.train()
            return out

        t0 = time.perf_counter()
        eq_wall = None
        m.train()
        for step in range(1, steps + 1):
            idx = rng.integers(0, tr.shape[0], size=128)
            x_in, y_t = tr[idx, :-1], tr[idx, 1:]
            a = torch.zeros(128, x_in.shape[1], 2, device=device)
            om = torch.zeros(128, x_in.shape[1], device=device); om[:, :burn_in] = 1.0
            opt.zero_grad(set_to_none=True)
            p, _ = m(x_in, a, obs_mask=om)
            loss = F.mse_loss(p[:, burn_in:], y_t[:, burn_in:]) + 0.1 * F.mse_loss(p[:, :burn_in], y_t[:, :burn_in])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
            el = time.perf_counter() - t0
            if eq_wall is None and el >= 15.0:
                eq_wall = eval_m(); eq_wall["step"] = step; eq_wall["wall_s"] = round(el, 2)
        wall = time.perf_counter() - t0
        ev = eval_m()
        if eq_wall is None:
            eq_wall = dict(ev); eq_wall["step"] = steps; eq_wall["wall_s"] = round(wall, 2)
        res[arm] = {"params": np_cnt, "wall_s": round(wall, 2), "equal_step": ev, "equal_wall_15s": eq_wall}
        print(
            f"  [{name}] {arm:34s} | p={np_cnt:6d} | w={wall:5.1f}s | "
            f"MSE H20={ev['H20']['mse']:.4f} H45={ev['H45']['mse']:.4f} H80={ev['H80']['mse']:.4f} | "
            f"Rec45={ev['H45']['rec5_pct']:5.1f}% | eqWall15s H45={eq_wall['H45']['mse']:.4f}",
            flush=True,
        )
    return res


def run_s5_check(device: torch.device, seed: int = 101) -> dict[str, Any]:
    print("\n================ S_5 ENDPOINT CHECK ON LAM10 ARMS ================", flush=True)
    test_rng = np.random.default_rng(seed + 91000)
    tsets = {N: generate_s5_endpoint_batch(256, N, test_rng, device) for N in (8, 30, 50)}
    out = {}
    for arm in ["AutoDelta_v2_Lam10_B0", "AutoDelta_v2_Lam10_BM15", "Steelman_SF_ResMLP_Norm_Lam10"]:
        th.enforce_strict_fp32(seed=seed, deterministic=True)
        tr_rng = np.random.default_rng(seed + 1100)
        m = DiagWrapper(arm, 25, 25, act_dim=S5_ACT_DIM).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=2.0e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=1200, eta_min=1e-4)
        t0 = time.perf_counter()
        m.train()
        for step in range(1, 1201):
            N_c = int(tr_rng.integers(3, 9))
            obs, acts, gold = generate_s5_endpoint_batch(256, N_c, tr_rng, device)
            opt.zero_grad(set_to_none=True)
            logits, _ = m(obs, acts)
            loss = F.cross_entropy(logits[:, -1].reshape(-1, 5), gold.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
        m.eval()
        ev = {"wall_s": round(time.perf_counter() - t0, 1)}
        with torch.no_grad():
            for N, (o, a, g) in tsets.items():
                pr = m(o, a)[0][:, -1].reshape(-1, 5, 5).argmax(dim=-1)
                ev[f"N{N}_exact_pct"] = round(float((pr == g).all(dim=-1).float().mean().item() * 100.0), 2)
        out[arm] = ev
        print(f"  [S5-Diag] {arm:34s} | w={ev['wall_s']:5.1f}s | N8={ev['N8_exact_pct']:6.2f}% N30={ev['N30_exact_pct']:6.2f}% N50={ev['N50_exact_pct']:6.2f}%", flush=True)
    return out


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--s5_only", action="store_true")
    args = parser.parse_args()

    fp32 = th.enforce_strict_fp32(seed=101, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    if args.s5_only:
        s5 = run_s5_check(device, seed=101)
        payload = {
            "experiment": "AR108-06_g20_s5_lam10_check",
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "fp32_env": fp32,
            "diag_s5_lam10": s5,
        }
        sha = th.atomic_write_json_no_bom(HERE / "g20_s5_lam10_results.json", payload)
        print(f"\n[G20 S5-only] DONE in {payload['elapsed_seconds']}s | sha={sha[:16]}...", flush=True)
        return
    d1 = run_bounce_diag(1, device, steps=1200, seed=101)
    d2 = run_bounce_diag(2, device, steps=1200, seed=101)
    s5 = run_s5_check(device, seed=101)
    payload = {
        "experiment": "AR108-06_g20_blind_bounce_diag",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "fp32_env": fp32,
        "diag_1ball_blind": d1,
        "diag_2ball_blind": d2,
        "diag_s5_lam10": s5,
    }
    sha = th.atomic_write_json_no_bom(HERE / "g20_blind_bounce_diag.json", payload)
    print(f"\n[G20 Diag] DONE in {payload['elapsed_seconds']}s | sha={sha[:16]}...", flush=True)


if __name__ == "__main__":
    main()
