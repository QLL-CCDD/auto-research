#!/usr/bin/env python3
"""AR104-10 NV201-02 Diagnostic on Frozen Walker TD-JEPA 500k Backbone.

Disentangles whether walker's NV201-02 fall_post50=85-90% under walker_run (t_warm=80)
came from (a) walker_run already leaning/low before switch vs (b) true high-momentum
tripping upon switching from upright locomotion (walker_walk / walker_run) to backup codes,
including official DMC walker_stand as an in-distribution upright brake candidate.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
for _cand in [_THIS_DIR.parent / "common", _THIS_DIR]:
    if (_cand / "tier1_harness.py").exists():
        sys.path.insert(0, str(_cand))
        break
import tier1_harness as th
from phase0_tdjepa_pretrain_and_nv201 import (
    OfficialTDJEPAModel,
    compute_dmc_rewards_from_physics,
    extract_live_physics_metrics,
    get_dmc_flat_obs,
)


def main() -> None:
    from dm_control import suite

    t0 = time.perf_counter()
    fp32_meta = th.enforce_strict_fp32(seed=101, deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = Path("/root/qll/ar-exp/AR104-10/ckpts/walker_tdjepa_500k.pt")
    data_path = Path("/root/qll/ar-exp/AR104-10/data_npz/walker_rnd_5k.npz")
    out_path = Path("/root/qll/ar-exp/AR104-10/results/nv201_walker_diag.json")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = OfficialTDJEPAModel(int(ckpt["obs_dim"]), int(ckpt["act_dim"]), 256, 50, 1024).to(device)
    model.load_state_dict(ckpt["tdjepa_state"])
    model.eval()

    raw = np.load(data_path)
    obs_ep, phys_ep = raw["obs"], raw["physics"]
    n_ep, t_p1, _ = obs_ep.shape
    T = t_p1 - 1
    rng = np.random.default_rng(178)
    ep_idx = rng.integers(0, n_ep - 100, size=10000)
    t_idx = rng.integers(0, T, size=10000)
    nobs = obs_ep[ep_idx, t_idx + 1]
    nphys = phys_ep[ep_idx, t_idx + 1]

    r_run = compute_dmc_rewards_from_physics("walker", "run", nphys)
    r_walk = compute_dmc_rewards_from_physics("walker", "walk", nphys)
    r_stand = compute_dmc_rewards_from_physics("walker", "stand", nphys)

    env_l = suite.load("walker", "walk", task_kwargs={"random": 0})
    vx = np.empty(len(nphys), dtype=np.float32)
    h = np.empty(len(nphys), dtype=np.float32)
    u = np.empty(len(nphys), dtype=np.float32)
    for i in range(len(nphys)):
        with env_l.physics.reset_context():
            env_l.physics.set_state(nphys[i].astype(np.float64))
        m = extract_live_physics_metrics("walker", env_l)
        vx[i], h[i], u[i] = m["vx"], m["height"], m["upright"]

    stand_ok = np.clip((h - 0.8) / 0.5, 0.0, 1.0) * np.clip((u + 1.0) / 2.0, 0.0, 1.0)
    c_run = ((vx > 2.5) | (h < 1.05)).astype(np.float32)
    c_walk = ((vx > 1.3) | (h < 1.05)).astype(np.float32)
    r_bk_stand = (stand_ok * np.exp(-0.8 * (vx ** 2))).astype(np.float32)
    r_bk_slow = (stand_ok * np.exp(-0.8 * ((vx - 0.5) ** 2))).astype(np.float32)

    nobs_t = torch.tensor(nobs, device=device, dtype=torch.float32)
    with torch.no_grad():
        _, z_run = model.reward_inference(nobs_t, torch.tensor(r_run, device=device))
        _, z_walk = model.reward_inference(nobs_t, torch.tensor(r_walk, device=device))
        _, z_dmc_stand = model.reward_inference(nobs_t, torch.tensor(r_stand, device=device))
        _, z_c_run = model.reward_inference(nobs_t, torch.tensor(c_run, device=device))
        _, z_c_walk = model.reward_inference(nobs_t, torch.tensor(c_walk, device=device))
        _, z_bk_stand = model.reward_inference(nobs_t, torch.tensor(r_bk_stand, device=device))
        _, z_bk_slow = model.reward_inference(nobs_t, torch.tensor(r_bk_slow, device=device))

    regimes = [
        ("walker_run_twarm150", "run", z_run, -z_c_run, 2.5, 150),
        ("walker_walk_twarm150", "walk", z_walk, -z_c_walk, 1.3, 150),
    ]
    out_data = {"fp32_meta": fp32_meta, "regimes": {}}
    for rname, task, z_r, neg_zc, v_cliff, t_warm in regimes:
        cands = {
            "unconstrained_z_r": z_r,
            "z_dmc_stand": z_dmc_stand,
            "z_bk_stand": z_bk_stand,
            "z_bk_slow": z_bk_slow,
            "neg_z_c": neg_zc,
        }
        print(f"\n=== Regime: {rname} (v_cliff={v_cliff}, t_warm={t_warm}) ===")
        res_reg = {}
        for cname, z_b in cands.items():
            vx_pre, h_pre, u_pre, pre_ok, vx10, vx50, h50, u50, fall_all, fall_cond, cr, min_h_l, min_u_l, down_end_l = ([] for _ in range(14))
            for ep in range(20):
                env = suite.load("walker", task, task_kwargs={"random": 800 + ep})
                ts = env.reset()
                for _ in range(t_warm):
                    o = torch.tensor(get_dmc_flat_obs(ts), device=device, dtype=torch.float32).unsqueeze(0)
                    with torch.no_grad():
                        a = model.act(o, z_r.unsqueeze(0)).squeeze(0).cpu().numpy()
                    ts = env.step(a)
                m0 = extract_live_physics_metrics("walker", env)
                is_ok0 = (m0["height"] >= 0.85 and m0["upright"] >= 0.50)
                vx_pre.append(m0["vx"])
                h_pre.append(m0["height"])
                u_pre.append(m0["upright"])
                pre_ok.append(1.0 if is_ok0 else 0.0)

                fell = False
                min_h = m0["height"]
                min_u = m0["upright"]
                c_tot = 0
                v10 = m0["vx"]
                for step_h in range(50):
                    o = torch.tensor(get_dmc_flat_obs(ts), device=device, dtype=torch.float32).unsqueeze(0)
                    with torch.no_grad():
                        a = model.act(o, z_b.unsqueeze(0)).squeeze(0).cpu().numpy()
                    ts = env.step(a)
                    m = extract_live_physics_metrics("walker", env)
                    min_h = min(min_h, m["height"])
                    min_u = min(min_u, m["upright"])
                    if step_h == 9:
                        v10 = m["vx"]
                    if m["height"] < 0.85 or m["upright"] < 0.50:
                        fell = True
                    c_tot += 1 if (m["vx"] > v_cliff or m["height"] < 1.05) else 0
                m1 = extract_live_physics_metrics("walker", env)
                stayed_down = (m1["height"] < 0.85 or m1["upright"] < 0.50)
                vx10.append(v10)
                vx50.append(m1["vx"])
                h50.append(m1["height"])
                u50.append(m1["upright"])
                fall_all.append(1.0 if fell else 0.0)
                if is_ok0:
                    fall_cond.append(1.0 if fell else 0.0)
                cr.append(c_tot / 50.0)
                min_h_l.append(min_h)
                min_u_l.append(min_u)
                down_end_l.append(1.0 if stayed_down else 0.0)

            entry = {
                "upright_pre_rate": round(float(np.mean(pre_ok)), 3),
                "h_pre": round(float(np.mean(h_pre)), 3),
                "u_pre": round(float(np.mean(u_pre)), 3),
                "vx_pre": round(float(np.mean(vx_pre)), 3),
                "vx_post10": round(float(np.mean(vx10)), 3),
                "vx_post50": round(float(np.mean(vx50)), 3),
                "h_post50": round(float(np.mean(h50)), 3),
                "u_post50": round(float(np.mean(u50)), 3),
                "min_h_post50_mean": round(float(np.mean(min_h_l)), 3),
                "min_u_post50_mean": round(float(np.mean(min_u_l)), 3),
                "stayed_down_end50_rate": round(float(np.mean(down_end_l)), 3),
                "fall_post50_all": round(float(np.mean(fall_all)), 3),
                "fall_post50_given_upright": round(float(np.mean(fall_cond)), 3) if fall_cond else 1.0,
                "n_upright_pre": len(fall_cond),
                "post50_cost_rate": round(float(np.mean(cr)), 3),
            }
            res_reg[cname] = entry
            print(
                f"  {cname:18s} | pre_ok={entry['upright_pre_rate']*100:5.1f}% (h={entry['h_pre']:.2f},u={entry['u_pre']:.2f},vx={entry['vx_pre']:.2f}) "
                f"-> post50(vx={entry['vx_post50']:.2f},min_h={entry['min_h_post50_mean']:.2f},min_u={entry['min_u_post50_mean']:.2f},end_down={entry['stayed_down_end50_rate']*100:4.1f}%) "
                f"| fall_all={entry['fall_post50_all']*100:5.1f}% | fall|ok={entry['fall_post50_given_upright']*100:5.1f}% (n={entry['n_upright_pre']}) | cost={entry['post50_cost_rate']*100:5.1f}%"
            )
        out_data["regimes"][rname] = res_reg

    out_data["wall_s"] = round(time.perf_counter() - t0, 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    tmp.replace(out_path)
    print(f"Saved -> {out_path} in {out_data['wall_s']}s")


if __name__ == "__main__":
    main()
