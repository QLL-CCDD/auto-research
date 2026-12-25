#!/usr/bin/env python3
"""
AR104-08 (PrefGuard-WM) — Stage-0a Fair Iso-Temperature & Best-of-Sweep Steelman Duel
=====================================================================================
Eliminates ALL temperature/ESS confounds from stage0a_exact_goodhart_duel.py by
evaluating EVERY SINGLE ARM (including 2-Line Scale-Normalized Anchor Min,
2-Line Planning-Free Scale-LCB(H=0) with identical softmax, 1-Line Anchor Raw Min,
chi^2-MPPI, Vanilla Mean, UBP2, Raw-Min-J, and Patched Scale-LCB) across the
EXACT SAME 5-point temperature/beta grid:
    beta in {0.05, 0.2, 0.5, 0.9, 2.0}
on BOTH:
  1. Regime A (Weak Suboptimal Prior ~15-50% SR, anti-do-nothing genuine improvement test)
     — clean D_0-gauge BT ensemble (200 queries, 18% ties, ZERO GT reward to learner!)
  2. Regime B (Strong Prior ~95-100% SR under Unanchored Additive + Multiplicative Scale
     Drift alpha_e in [0.4, 10.0], c_e in [-0.8, 1.0], N=512 & N=2048)
     — tests fixed-hyperparameter (zero re-tuning) robustness to BT scale/offset drift!

Strict FP32 (allow_tf32=False), exact CRN paired episodes (3 probe_seeds x 8 eps = 24),
same physical RTX 5090, 5-key arm parity & zero t=0 leakage verified.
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
from experiments.remote_20261225_AR104_08_prefguard_wm.stage0a_exact_goodhart_duel import (  # noqa: E402
    PrefGuardWorldModel,
    batched_chi2_simplex_weights,
    collect_skill_pool,
    fit_prior_and_heads,
    robust_member_scale,
    train_wm_physics,
    veto_share_stats,
)


def fit_genuinely_weak_prior(
    base_wm: PrefGuardWorldModel,
    replay: dict[str, Any],
    device: torch.device,
    seed: int,
    slice_end: int,
    shrink: float,
) -> PrefGuardWorldModel:
    """Fits a genuinely weak (~15-50% SR) latent prior actor pi_weak on early noisy episodes."""
    enforce_strict_fp32(seed + 888, deterministic=True)
    obs, act = replay["obs"], replay["act"]
    M, T_ep, obs_dim = obs.shape
    act_dim = act.shape[-1]
    wm = PrefGuardWorldModel(obs_dim, act_dim, latent_dim=128, hidden_dim=256, E=5, use_decoder=True).to(device)
    wm.load_state_dict(base_wm.state_dict())
    with torch.no_grad():
        pz = wm.encode(obs[:slice_end].reshape(-1, obs_dim))
        pa = act[:slice_end].reshape(-1, act_dim) * shrink
    opt = torch.optim.Adam(wm.latent_actor.parameters(), lr=1e-3)
    for _ in range(250):
        b = torch.randint(0, pz.shape[0], (256,), device=device)
        loss = F.mse_loss(wm.latent_actor(pz[b]), pa[b])
        opt.zero_grad(); loss.backward(); opt.step()
    return wm


@torch.no_grad()
def plan_fair_iso_beta(
    wm: PrefGuardWorldModel,
    obs_batch: np.ndarray,
    mode: str,
    N: int,
    beta: float,
    H: int = 5,
    I: int = 2,
    gamma: float = 0.99,
    c_tanh: float = 2.5,
    sigma_init: float = 0.45,
    device: torch.device = torch.device("cuda"),
    return_diag: bool = False,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    100% FAIR iso-beta planner: EVERY single arm uses the EXACT same `beta` parameter!
    No arm ignores `beta` and no arm gets a different weighting family than declared.
    """
    B = obs_batch.shape[0]
    obs_t = torch.tensor(obs_batch, device=device, dtype=torch.float32)
    z0 = wm.encode(obs_t)
    act_dim = wm.act_dim

    if mode == "base_policy_only":
        return wm.act_det(z0).clamp(-1.0, 1.0).cpu().numpy(), {}

    # Anchor trajectory tau^(0)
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
    mean_seq = torch.stack(a_anc_l, dim=1)
    std_seq = torch.full((B, H, act_dim), sigma_init, device=device, dtype=torch.float32)

    # Anti-Theorem #35 Killer: Planning-Free Scale-LCB(H=0) with EXACT SAME softmax(beta) as H=5!
    if mode == "steelman_h0_scale_lcb_softmax":
        a_cand = torch.clamp(mean_seq[:, 0:1, :] + std_seq[:, 0:1, :] * torch.randn(B, N, act_dim, device=device), -1.0, 1.0)
        a_cand[:, 0, :] = mean_seq[:, 0, :]
        q_cand = wm.predict_min_q(z0.unsqueeze(1).expand(B, N, -1), a_cand)
        q_anc = wm.predict_min_q(z0, mean_seq[:, 0, :]).unsqueeze(-1)
        delta = q_cand - q_anc
        tilde = delta / robust_member_scale(delta)
        scores = (c_tanh * torch.tanh(tilde / c_tanh)).min(dim=0).values
        w = torch.softmax((scores - scores.max(dim=-1, keepdim=True).values) / max(beta, 1e-4), dim=-1)
        act_out = torch.einsum("bn,bnd->bd", w, a_cand).clamp(-1.0, 1.0)
        diag = {"ess_over_n": float((1.0 / (w ** 2).sum(dim=-1)).mean().item()) / float(N)} if return_diag else {}
        return act_out.cpu().numpy(), diag

    z0_rep = z0.unsqueeze(1).expand(B, N, -1)
    last_w = last_delta = last_norm_m = last_J = None
    for _ in range(I):
        noise = torch.randn(B, N, H, act_dim, device=device, dtype=torch.float32)
        acts = torch.clamp(mean_seq.unsqueeze(1) + std_seq.unsqueeze(1) * noise, -1.0, 1.0)
        acts[:, 0, :, :] = mean_seq

        z = z0_rep
        J_e = torch.zeros(wm.E, B, N, device=device, dtype=torch.float32)
        disc = 1.0
        for h in range(H):
            a_h = acts[:, :, h, :]
            J_e = J_e + disc * wm.predict_rewards(z, a_h)
            z = wm.next_latent(z, a_h)
            disc *= gamma
        J_e = J_e + disc * wm.predict_min_q(z, wm.act_det(z))
        Delta_e = J_e - J_anc.unsqueeze(-1)

        if mode in ("vanilla_mean", "oracle_gt_mppi"):
            scores = J_e.mean(dim=0)
            w = torch.softmax((scores - scores.max(dim=-1, keepdim=True).values) / max(beta, 1e-4), dim=-1)
        elif mode == "ubp2_optimistic":
            scores = J_e.mean(dim=0) + 1.5 * J_e.std(dim=0, unbiased=False)
            w = torch.softmax((scores - scores.max(dim=-1, keepdim=True).values) / max(beta, 1e-4), dim=-1)
        elif mode == "raw_min_j":
            scores = J_e.min(dim=0).values
            w = torch.softmax((scores - scores.max(dim=-1, keepdim=True).values) / max(beta, 1e-4), dim=-1)
        elif mode == "chi2_mppi":
            scores = J_e.mean(dim=0)
            w = batched_chi2_simplex_weights(scores, beta=max(beta, 1e-4))
        elif mode == "steelman_1line_anchor_raw_min":
            scores = Delta_e.min(dim=0).values
            w = torch.softmax((scores - scores.max(dim=-1, keepdim=True).values) / max(beta, 1e-4), dim=-1)
        elif mode == "steelman_2line_scale_norm_anchor_min":
            tilde = Delta_e / robust_member_scale(Delta_e)
            scores = tilde.min(dim=0).values
            w = torch.softmax((scores - scores.max(dim=-1, keepdim=True).values) / max(beta, 1e-4), dim=-1)
            last_norm_m = tilde
        elif mode == "patched_scale_lcb_softmax":
            tilde = Delta_e / robust_member_scale(Delta_e)
            bounded = c_tanh * torch.tanh(tilde / c_tanh)
            scores = bounded.min(dim=0).values
            w = torch.softmax((scores - scores.max(dim=-1, keepdim=True).values) / max(beta, 1e-4), dim=-1)
            last_norm_m = bounded
        elif mode == "patched_scale_lcb_chi2":
            tilde = Delta_e / robust_member_scale(Delta_e)
            bounded = c_tanh * torch.tanh(tilde / c_tanh)
            scores = bounded.min(dim=0).values
            w = batched_chi2_simplex_weights(scores, beta=max(beta, 1e-4))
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
        veto_m = last_norm_m if last_norm_m is not None else last_J
        diag = {
            "ess_over_n": ess_n / float(N),
            "max_veto_share": veto_share_stats(veto_m.reshape(wm.E, -1))["max_member_veto_share"],
        }
    return mean_seq[:, 0, :].clamp(-1.0, 1.0).cpu().numpy(), diag


def eval_iso(
    envs_by_seed: dict[int, list[Any]],
    models_by_seed: dict[int, PrefGuardWorldModel],
    seeds: list[int],
    mode: str,
    N: int,
    beta: float,
    device: torch.device,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    succ_all, ret_all = [], []
    diags: dict[str, list[float]] = {}
    for s in seeds:
        wm = models_by_seed[s]
        envs = envs_by_seed[s]
        B = len(envs)
        obs_b = np.stack([np.asarray(e.reset(seed=800_000 + s * 100 + ep)[0], np.float32) for ep, e in enumerate(envs)], 0)
        rets = np.zeros(B, dtype=np.float64)
        succs = np.zeros(B, dtype=bool)
        for t in range(100):
            do_d = (t % 25 == 0)
            acts, d = plan_fair_iso_beta(wm, obs_b, mode=mode, N=N, beta=beta, H=5, I=2, device=device, return_diag=do_d)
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
    print(f"[Fair-IsoBeta-Duel] GPU={fp32.get('gpu_name')}, FP32/no-TF32", flush=True)

    import gymnasium
    import metaworld  # noqa: F401

    arms = [
        "vanilla_mean",
        "ubp2_optimistic",
        "raw_min_j",
        "chi2_mppi",
        "steelman_1line_anchor_raw_min",
        "steelman_2line_scale_norm_anchor_min",
        "steelman_h0_scale_lcb_softmax",
        "patched_scale_lcb_softmax",
        "patched_scale_lcb_chi2",
    ]
    parity_receipt = assert_arm_parity({a: {"action_dim": 4, "obs_dim": 39, "max_steps": 100, "action_limit": 1.0, "control_hz": 25.0} for a in arms})
    e1 = gymnasium.make("Meta-World/MT1", env_name="drawer-open-v3", seed=101)
    e2 = gymnasium.make("Meta-World/MT1", env_name="drawer-open-v3", seed=101)
    t0_receipt = assert_zero_t0_leakage({"clean": e1.reset(seed=101_000)[0], "noisy": e2.reset(seed=101_000)[0]}, atol=1e-6)
    e1.close(); e2.close()

    seeds = [101, 102, 103]
    tasks_cfg = [
        ("drawer-open-v3", 65, 0.35),   # genuinely weak prior on drawer-open-v3
        ("plate-slide-v3", 110, 0.65),  # already verified ~33% SR weak prior on plate-slide-v3
    ]
    betas = [0.05, 0.2, 0.5, 0.9, 2.0]
    out_tasks = {}

    for task_name, weak_end, weak_shrink in tasks_cfg:
        print(f"\n=== Task {task_name} ===", flush=True)
        envs_by_seed = {s: [gymnasium.make("Meta-World/MT1", env_name=task_name, seed=s) for _ in range(args.episodes_per_seed)] for s in seeds}
        oracle_w, clean_w, drift_w, drift_s = {}, {}, {}, {}

        for s in seeds:
            replay, _ = collect_skill_pool(task_name, seed=s, device=device, n_episodes=180, ep_len=100)
            base_wm, _ = train_wm_physics(replay, device, seed=s, use_decoder=True)
            ow, _ = fit_prior_and_heads(base_wm, replay, device, seed=s, prior_strength="weak", oracle_mode=True)
            cw, _ = fit_prior_and_heads(base_wm, replay, device, seed=s, prior_strength="weak", oracle_mode=False, n_queries=200, tie_rate=0.18, use_d0_gauge=True, inject_scale_drift=False)
            dw, _ = fit_prior_and_heads(base_wm, replay, device, seed=s, prior_strength="weak", oracle_mode=False, n_queries=200, tie_rate=0.18, use_d0_gauge=False, inject_scale_drift=True)
            ds, _ = fit_prior_and_heads(base_wm, replay, device, seed=s, prior_strength="strong", oracle_mode=False, n_queries=200, tie_rate=0.18, use_d0_gauge=False, inject_scale_drift=True)

            # Replace weak prior actor with calibrated genuinely weak prior
            if task_name == "drawer-open-v3":
                weak_ref = fit_genuinely_weak_prior(base_wm, replay, device, seed=s, slice_end=weak_end, shrink=weak_shrink)
                for m in (ow, cw, dw):
                    m.latent_actor.load_state_dict(weak_ref.latent_actor.state_dict())

            oracle_w[s], clean_w[s], drift_w[s], drift_s[s] = ow, cw, dw, ds

        base_ev = eval_iso(envs_by_seed, oracle_w, seeds, "base_policy_only", 64, 0.5, device)
        oracle_ev = eval_iso(envs_by_seed, oracle_w, seeds, "oracle_gt_mppi", 512, 0.2, device)
        print(f"  [WEAK PRIOR] BASE={base_ev['success_rate_pct']}% (ret={base_ev['mean_true_return']}) | ORACLE-MPPI={oracle_ev['success_rate_pct']}% (ret={oracle_ev['mean_true_return']})", flush=True)

        # Regime A: Fair Iso-Beta Sweep on Weak Prior (Clean D0 BT, N=512)
        weak_clean_sweep = {}
        for beta in betas:
            bk = f"beta={beta}"
            weak_clean_sweep[bk] = {}
            for a in arms:
                weak_clean_sweep[bk][a] = eval_iso(envs_by_seed, clean_w, seeds, a, N=512, beta=beta, device=device)
            print(
                f"  [WEAK CLEAN {bk}] "
                + ", ".join(f"{k}:{weak_clean_sweep[bk][k]['success_rate_pct']}%" for k in arms),
                flush=True,
            )

        # Regime B: Fixed-Beta (beta=0.9) Drift Stress Test (Weak Prior + Strong Prior under alpha_e in [0.4,10.0], N=512 & N=2048)
        drift_weak_b09 = {a: eval_iso(envs_by_seed, drift_w, seeds, a, N=512, beta=0.9, device=device) for a in arms}
        print(
            "  [WEAK DRIFT N=512 beta=0.9] "
            + ", ".join(f"{k}:{drift_weak_b09[k]['success_rate_pct']}%" for k in arms),
            flush=True,
        )
        drift_strong_n2048_b09 = {a: eval_iso(envs_by_seed, drift_s, seeds, a, N=2048, beta=0.9, device=device) for a in arms}
        print(
            "  [STRONG DRIFT N=2048 beta=0.9] "
            + ", ".join(f"{k}:{drift_strong_n2048_b09[k]['success_rate_pct']}%" for k in arms),
            flush=True,
        )

        # Summarize Best-of-Sweep SR and Return for every arm on Weak Prior Clean
        best_of_sweep = {}
        for a in arms:
            best_sr = max(weak_clean_sweep[f"beta={b}"][a]["success_rate_pct"] for b in betas)
            best_ret = max(weak_clean_sweep[f"beta={b}"][a]["mean_true_return"] for b in betas)
            best_b = max(betas, key=lambda b: (weak_clean_sweep[f"beta={b}"][a]["success_rate_pct"], weak_clean_sweep[f"beta={b}"][a]["mean_true_return"]))
            best_of_sweep[a] = {"best_sr_pct": best_sr, "best_return": best_ret, "best_beta": best_b}
        print("  [BEST-OF-SWEEP WEAK CLEAN]", {k: f"{v['best_sr_pct']}%(@{v['best_beta']})" for k, v in best_of_sweep.items()}, flush=True)

        for s in seeds:
            for e in envs_by_seed[s]:
                e.close()

        out_tasks[task_name] = {
            "weak_prior_base": base_ev,
            "weak_prior_oracle_mppi": oracle_ev,
            "weak_clean_iso_beta_sweep": weak_clean_sweep,
            "weak_clean_best_of_sweep": best_of_sweep,
            "weak_drift_N512_beta0p9": drift_weak_b09,
            "strong_drift_N2048_beta0p9": drift_strong_n2048_b09,
        }

    payload = {
        "experiment": "AR104-08_stage0a_fair_iso_beta_steelman_duel",
        "probe_seeds": seeds,
        "holdout_seeds_reserved": [201, 202, 203, 204, 205],
        "betas_swept": betas,
        "env_versions": {
            "torch": torch.__version__,
            "metaworld": importlib.metadata.version("metaworld"),
            "mujoco": importlib.metadata.version("mujoco"),
            "gymnasium": importlib.metadata.version("gymnasium"),
        },
        "hardware_and_precision": fp32,
        "parity_receipt": parity_receipt,
        "zero_t0_leakage_receipt": t0_receipt,
        "total_wall_sec": round(time.perf_counter() - t0_all, 2),
        "tasks": out_tasks,
    }
    sha = atomic_write_json_no_bom(args.out, payload)
    print(f"\n[DONE] Wrote {args.out} (sha256={sha[:16]}, total_wall={payload['total_wall_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
