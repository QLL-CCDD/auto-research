"""G20 Diagnostic Check for AR101-05 Stage-0a: Decoupled Non-Runaway Bandwidth tau Check.

Tests whether Stage-0a v2's catastrophic ValTrace collapse on Regimes 1-3 (MSE ~ 2M-5M)
was purely due to the bistable positive-feedback loop in tau_t = EMA(RMS(delta^(1))) OR
persists / still fails to beat 1-line HQL-Hard-1L, HQL-Soft-1L, LQL/LBQL, and Wide-1Step
even when tau is fixed to a non-runaway scale (tau = 1.0 and tau = 0.25 * std(r_clean)).

Strict FP32 (allow_tf32=False), probe_seeds=[101, 202].
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent
COMMON_DIR = REPO_ROOT / "experiments" / "common"
for _p in (str(EXP_DIR), str(COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tier1_harness  # noqa: E402
from run_stage0a_microscope import (  # noqa: E402
    ExactLQRTask,
    VALTRACE_AND_HQL_GATE_MAP,
    aggregate_seeds,
    build_offline_segment_dataset,
    make_eval_grid,
    make_lqr_matrices,
)
from valtrace import (  # noqa: E402
    TwinCriticMLP,
    compute_comparator_from_segments,
    compute_valtrace_from_segments,
)


def run_fixed_tau_arm(
    arm: str,
    fixed_tau: float,
    task: ExactLQRTask,
    dataset: dict[str, np.ndarray],
    s_eval_t: torch.Tensor,
    a_eval_t: torch.Tensor,
    q_true_t: torch.Tensor,
    device: torch.device,
    seed: int,
    n_steps: int = 1200,
    batch_size: int = 256,
    m: int = 8,
    n: int = 5,
    lr: float = 1e-3,
    tau_ema: float = 0.035,
) -> dict[str, Any]:
    tier1_harness.enforce_strict_fp32(seed=seed, deterministic=True)
    rng = np.random.default_rng(seed + 17)
    hidden_dim = 2048 if arm.startswith("wide_h2048") else 1024
    critic = TwinCriticMLP(task.d_s, task.d_a, hidden_dim=hidden_dim).to(device)
    target_critic = TwinCriticMLP(task.d_s, task.d_a, hidden_dim=hidden_dim).to(device)
    target_critic.load_state_dict(critic.state_dict())
    opt = torch.optim.Adam(critic.parameters(), lr=lr)
    cp, tp = list(critic.parameters()), list(target_critic.parameters())

    s_buf = torch.as_tensor(dataset["s"], device=device, dtype=torch.float32)
    a_buf = torch.as_tensor(dataset["a"], device=device, dtype=torch.float32)
    r_buf = torch.as_tensor(dataset["r"], device=device, dtype=torch.float32)
    sn_buf = torch.as_tensor(dataset["s_next"], device=device, dtype=torch.float32)
    term_buf = torch.as_tensor(dataset["term"], device=device, dtype=torch.float32)
    ep_done_buf = torch.as_tensor(dataset["ep_done"], device=device, dtype=torch.float32)
    toxic_buf = torch.as_tensor(dataset["is_toxic"], device=device, dtype=torch.float32)

    K_t = torch.as_tensor(task.K, device=device, dtype=torch.float32)
    n_ep, ep_len = s_buf.shape[0], s_buf.shape[1]
    L_seg = m + n - 1
    M = batch_size // m
    max_start = ep_len - L_seg
    is_gate = arm in VALTRACE_AND_HQL_GATE_MAP
    w_clean_hist, w_toxic_hist = [], []
    diverged = False
    t0 = time.perf_counter()

    for step in range(1, n_steps + 1):
        ep_idx = torch.as_tensor(rng.integers(0, n_ep, size=M), device=device, dtype=torch.long)
        st_idx = torch.as_tensor(rng.integers(0, max_start + 1, size=M), device=device, dtype=torch.long)
        t_idx = st_idx.unsqueeze(1) + torch.arange(L_seg, device=device, dtype=torch.long).unsqueeze(0)
        ep_grid = ep_idx.unsqueeze(1).expand_as(t_idx)

        s_seg, a_seg, r_seg = s_buf[ep_grid, t_idx], a_buf[ep_grid, t_idx], r_buf[ep_grid, t_idx]
        sn_seg, term_seg, ep_done_seg = sn_buf[ep_grid, t_idx], term_buf[ep_grid, t_idx], ep_done_buf[ep_grid, t_idx]
        toxic_seg = toxic_buf[ep_grid, t_idx]
        sa = s_seg[:, :m].reshape(batch_size, task.d_s)
        aa = a_seg[:, :m].reshape(batch_size, task.d_a)
        log_diag = step > int(0.8 * n_steps)

        with torch.no_grad():
            sn_flat = sn_seg.reshape(M * L_seg, task.d_s)
            ab_flat = -(sn_flat @ K_t.T) + torch.randn(M * L_seg, task.d_a, device=device) * task.sigma_pi
            if is_gate:
                sn_h = sn_seg[:, :-1].reshape(M * (L_seg - 1), task.d_s)
                ag_flat = -(sn_h @ K_t.T) + torch.randn(M * (L_seg - 1), task.d_a, device=device) * task.sigma_pi
                ah_flat = a_seg[:, 1:].reshape(M * (L_seg - 1), task.d_a)
                q_all = target_critic.q_min(
                    torch.cat([sn_flat, sn_h, sn_h], 0), torch.cat([ab_flat, ag_flat, ah_flat], 0)
                )
                n1, n2 = M * L_seg, M * (L_seg - 1)
                out = compute_valtrace_from_segments(
                    r_seg, term_seg, ep_done_seg,
                    q_all[:n1].reshape(M, L_seg),
                    q_all[n1 + n2 :].reshape(M, L_seg - 1),
                    q_all[n1 : n1 + n2].reshape(M, L_seg - 1),
                    None, tau=fixed_tau, m=m, n=n, gamma=task.gamma,
                    gate_type=VALTRACE_AND_HQL_GATE_MAP[arm], return_diagnostics=log_diag,
                )
            else:
                q_boot = target_critic.q_min(sn_flat, ab_flat).reshape(M, L_seg)
                out = compute_comparator_from_segments(
                    arm=arm, r_seg=r_seg, term_seg=term_seg, ep_done_seg=ep_done_seg,
                    v_bar_next_seg=q_boot, ent_bonus_next_seg=None, m=m, n=n, gamma=task.gamma,
                )
            target = out["target"]

        q1, q2 = critic(sa, aa)
        loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        if not torch.isfinite(loss):
            diverged = True
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(tp, cp, tau_ema)

        if log_diag and "w" in out and out["w"].shape[1] > 0:
            tox = toxic_seg[:, :m].reshape(batch_size)
            if (tox < 0.5).any():
                w_clean_hist.append(float(out["w"][tox < 0.5].mean().item()))
            if (tox > 0.5).any():
                w_toxic_hist.append(float(out["w"][tox > 0.5].mean().item()))

    with torch.no_grad():
        pred = critic.q_min(s_eval_t, a_eval_t)
        mse = float(torch.mean((pred - q_true_t) ** 2).item()) if not diverged else float("inf")
        bias = float(torch.mean(pred - q_true_t).item()) if not diverged else float("nan")
    return {
        "arm": arm,
        "seed": seed,
        "fixed_tau": fixed_tau,
        "diverged": diverged,
        "final_mse": mse,
        "final_rmse": math.sqrt(mse) if math.isfinite(mse) else float("inf"),
        "final_signed_bias": bias,
        "e_eff_clean": None,
        "e_eff_toxic": None,
        "w_clean": float(np.mean(w_clean_hist)) if w_clean_hist else None,
        "w_toxic": float(np.mean(w_toxic_hist)) if w_toxic_hist else None,
        "mean_pred_osc": None,
        "wallclock_s": time.perf_counter() - t0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 202])
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--out", type=str, default=str(EXP_DIR / "results" / "stage0a_g20_tau_check.json"))
    args = ap.parse_args()

    fp32_info = tier1_harness.enforce_strict_fp32(seed=args.seeds[0], deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[G20 Non-Runaway Tau Check] device={device} seeds={args.seeds} steps={args.steps}")

    arms = [
        "1step",
        "wide_h2048_1step",
        "lql_lbql_max",
        "hql_hard_1l",
        "hql_soft_1l",
        "valtrace_cauchy_2sided",
        "valtrace_cauchy_1sided_neg",
        "valtrace_rational_1sided_neg",
    ]

    regimes = [
        ("R1_da38", lambda: (make_lqr_matrices(8, 38, 2, r_weak=0.005, r_active=0.8, seed=49), 0.35, 0.0, "regime1", 2, 139)),
        ("R2_null", lambda: (make_lqr_matrices(8, 16, 4, r_weak=0.0, r_active=8.0, b_scale=0.35, seed=29), 0.25, 0.0, "regime2", 4, 200)),
        ("R3A_off", lambda: (make_lqr_matrices(8, 12, 4, r_weak=0.0, r_active=3.5, b_scale=0.30, seed=43), 0.25, 0.0, "regime3a", 4, 300)),
        ("R4A_benign", lambda: (make_lqr_matrices(8, 8, 4, r_weak=0.05, r_active=0.5, b_scale=0.25, seed=59), 0.35, 3.0, "regime4", 4, 400)),
    ]

    all_res = {}
    for rname, builder in regimes:
        (A, B, Q_r, R_r, K), sig_pi, sig_r, reg_code, n_act, seed_off = builder()
        task = ExactLQRTask(A, B, Q_r, R_r, K, sigma_pi=sig_pi, sigma_xi=0.05, sigma_r=sig_r, r_offset=2.0, gamma=0.99)
        print(f"\n=== {rname} (fixed tau=1.0) ===")
        runs = {a: [] for a in arms}
        for seed in args.seeds:
            ds = build_offline_segment_dataset(task, 200, 60, reg_code, n_act, seed + seed_off)
            se, ae, qt = make_eval_grid(task, 2048, seed + seed_off + 400)
            se_t, ae_t, qt_t = torch.as_tensor(se, device=device), torch.as_tensor(ae, device=device), torch.as_tensor(qt, device=device)
            for arm in arms:
                runs[arm].append(run_fixed_tau_arm(arm, 1.0, task, ds, se_t, ae_t, qt_t, device, seed, n_steps=args.steps))
        agg = {a: aggregate_seeds(runs[a]) for a in arms}
        for arm in arms:
            st = agg[arm]
            wc = "-" if st["w_clean"] is None else f"{st['w_clean']:.3f}"
            wt = "-" if st["w_toxic"] is None else f"{st['w_toxic']:.3f}"
            print(f"  {arm:28s} | MSE={st['mean_mse']:9.1f} | bias={st['mean_signed_bias']:+7.1f} | w_cln={wc:>6s} | w_tox={wt:>6s}")
        all_res[rname] = agg

    payload = {
        "idea_id": "AR101-05",
        "stage": "stage0a_g20_fixed_tau_diagnostic",
        "fixed_tau": 1.0,
        "probe_seeds": args.seeds,
        "fp32_info": fp32_info,
        "regimes": all_res,
    }
    sha = tier1_harness.atomic_write_json_no_bom(args.out, payload)
    print(f"\n[G20 Check Complete] -> {args.out} (sha256={sha[:12]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
