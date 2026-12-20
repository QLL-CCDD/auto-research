"""NV101-05 (CohEMA) P0-Hardened 0-GPU Analytical & Stochastic Valley Probe (Pure NumPy FP32).

Fixes all P0-1 audit items:
  1. True lag autocorrelation & strictly disjoint half-window correlation (NO overlapping window bug!).
  2. Renames c0(t) to `white-noise reference` (explicitly noting Jensen gap E[m^2/(v+eps)] != E[m^2]/E[v]
     and truncated chi^2_1 right-tail mean ~0.0269 -> effective mean alpha ~0.0274 at alpha_max=1).
  3. Four zero-drift negative controls: (a) IID Gaussian white noise, (b) AR(1) positively correlated noise,
     (c) period-2 EoS alternating oscillation, (d) heteroscedastic variance-jump zero-drift noise.
  4. Mean-matched scalar EMA (exact same step-wise mean alpha as CohEMA) & global gradient scale test.
  5. Unified regime matching CIFAR-100 Stage-0: alpha_max=1.0, bias-corrected smooth_r with matched
     smooth c0_bar_t, fixed-permutation (static across run) & lagged-coherence controls.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def compute_smooth_c0_bar(beta1: float, rho_r: float, steps: int) -> np.ndarray:
    """Exact bias-corrected EMA of the finite-t white-noise reference c0(t) under decay rho_r."""
    s = 0.0
    out = np.zeros(steps + 1, dtype=np.float32)
    for t in range(1, steps + 1):
        b1t = beta1 ** t
        c0_t = ((1.0 - beta1) / (1.0 + beta1)) * ((1.0 + b1t) / max(1.0 - b1t, 1e-8))
        s = rho_r * s + (1.0 - rho_r) * c0_t
        out[t] = np.float32(s / (1.0 - (rho_r ** t)))
    return out


def run_negative_controls(steps: int = 2000, dim: int = 512, seed: int = 0) -> dict:
    """4 zero-drift negative controls testing white-noise reference calibration & gradient-scale sensitivity."""
    b1, b2, eps = np.float32(0.9), np.float32(0.999), np.float32(1e-8)
    rho_r = np.float32(0.99)
    c0_bar = compute_smooth_c0_bar(float(b1), float(rho_r), steps)
    results = {}

    for mode in ("iid_white", "ar1_pos_0.5", "period2_eos", "heteroscedastic_jump", "iid_scale_1e-4"):
        rng = np.random.RandomState(seed + abs(hash(mode)) % 10000)
        m = np.zeros(dim, dtype=np.float32)
        v = np.zeros(dim, dtype=np.float32)
        s_r = np.zeros(dim, dtype=np.float32)
        prev_g = np.zeros(dim, dtype=np.float32)

        r_vals, c_inst_vals, c_sm_vals = [], [], []
        for t in range(1, steps + 1):
            z = rng.randn(dim).astype(np.float32)
            if mode == "iid_white":
                g = z
            elif mode == "ar1_pos_0.5":
                g = np.float32(0.5) * prev_g + np.float32(np.sqrt(0.75)) * z
                prev_g = g
            elif mode == "period2_eos":
                sign = np.float32(1.0 if (t % 2 == 0) else -1.0)
                g = sign * np.float32(2.0) + np.float32(0.2) * z
            elif mode == "heteroscedastic_jump":
                scale = np.float32(10.0 if (t % 400) < 200 else 0.5)
                g = scale * z
            elif mode == "iid_scale_1e-4":
                g = np.float32(1e-4) * z

            m = b1 * m + (1.0 - b1) * g
            v = b2 * v + (1.0 - b2) * (g * g)
            m_hat = m / np.float32(1.0 - float(b1) ** t)
            v_hat = v / np.float32(1.0 - float(b2) ** t)
            r = np.clip((m_hat * m_hat) / (v_hat + eps), 0.0, 1.0)
            s_r = rho_r * s_r + (1.0 - rho_r) * r
            r_bar = s_r / np.float32(1.0 - float(rho_r) ** t)

            b1t = float(b1) ** t
            c0_t = np.float32(((1.0 - float(b1)) / (1.0 + float(b1))) * ((1.0 + b1t) / max(1.0 - b1t, 1e-8)))
            c_inst = np.clip((r - c0_t) / max(1.0 - float(c0_t), 1e-6), 0.0, 1.0)
            c_sm = np.clip((r_bar - c0_bar[t]) / max(1.0 - float(c0_bar[t]), 1e-6), 0.0, 1.0)

            if t >= steps // 2:
                r_vals.append(float(r.mean()))
                c_inst_vals.append(float(c_inst.mean()))
                c_sm_vals.append(float(c_sm.mean()))

        results[mode] = {
            "mean_r": float(np.mean(r_vals)),
            "mean_c_inst": float(np.mean(c_inst_vals)),
            "mean_c_smooth": float(np.mean(c_sm_vals)),
            "eff_alpha_0mem_p1_amax1": float(5e-4 + (1.0 - 5e-4) * np.mean(c_inst_vals)),
            "eff_alpha_smooth_p1_amax1": float(5e-4 + (1.0 - 5e-4) * np.mean(c_sm_vals)),
        }
    return results


def run_valley_regime(
    name: str,
    theta_star_fn,
    curv_vals: list[float],
    noise_vals: list[float],
    steps: int = 2000,
    lr: float = 0.05,
    dim_per_group: int = 128,
    seed: int = 0,
) -> dict:
    rng = np.random.RandomState(seed)
    d = dim_per_group
    D = 3 * d
    curv = np.concatenate([np.full(d, c, dtype=np.float32) for c in curv_vals])
    noise_std = np.concatenate([np.full(d, s, dtype=np.float32) for s in noise_vals])
    theta0 = np.zeros(D, dtype=np.float32)
    theta = theta0.copy()
    m = np.zeros(D, dtype=np.float32)
    v = np.zeros(D, dtype=np.float32)
    s_r = np.zeros(D, dtype=np.float32)

    b1, b2, eps = np.float32(0.9), np.float32(0.999), np.float32(1e-8)
    rho_r = np.float32(0.99)
    c0_bar = compute_smooth_c0_bar(float(b1), float(rho_r), steps)

    scalar_alphas = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
    emas = {f"scalar_{a:g}": theta0.copy() for a in scalar_alphas}
    extra_keys = [
        "pema_edm2_0.10",
        "bema_paper",
        "bema_ema",
        "cohema_0mem_p1",
        "cohema_0mem_p2",
        "cohema_smooth_p1",
        "cohema_smooth_p2",
        "cohema_smooth_lagged_p1",
        "veto1_fixed_shuf_0mem_p1",
        "veto1_fixed_shuf_smooth_p1",
        "veto1_mean_matched_0mem_p1",
        "veto1_mean_matched_smooth_p1",
        "veto1_noc0_smooth_p1",
        "veto1_reversed_smooth_p1",
    ]
    for k in extra_keys:
        emas[k] = theta0.copy()

    # Fixed intra-vector permutation (preserves temporal persistence of each alpha channel!)
    perm_rng = np.random.RandomState(seed + 10007)
    fixed_perm = perm_rng.permutation(D)
    a_min, a_max = np.float32(5e-4), np.float32(1.0)
    prev_a_sm = np.full(D, a_min, dtype=np.float32)

    # Disjoint half-window & true lag-50 autocorrelation buffers (NO overlapping window bug!)
    c_inst_hist = []
    c_sm_hist = []
    mean_alpha_0mem = []
    mean_alpha_sm = []

    for t in range(1, steps + 1):
        tstar = theta_star_fn(t, d)
        g = curv * (theta - tstar) + rng.randn(D).astype(np.float32) * noise_std
        m = b1 * m + (1.0 - b1) * g
        v = b2 * v + (1.0 - b2) * (g * g)
        m_hat = m / np.float32(1.0 - float(b1) ** t)
        v_hat = v / np.float32(1.0 - float(b2) ** t)
        theta = theta - np.float32(lr) * m_hat / (np.sqrt(v_hat) + eps)

        for a in scalar_alphas:
            af = np.float32(a)
            emas[f"scalar_{a:g}"] = (1.0 - af) * emas[f"scalar_{a:g}"] + af * theta

        bp = (1.0 - 1.0 / t) ** (6.94 + 1.0) if t > 1 else 0.0
        ap = np.float32(1.0 - bp)
        emas["pema_edm2_0.10"] = (1.0 - ap) * emas["pema_edm2_0.10"] + ap * theta

        bb = np.float32((1.0 + t) ** (-0.5))
        emas["bema_ema"] = (1.0 - bb) * emas["bema_ema"] + bb * theta
        emas["bema_paper"] = emas["bema_ema"] + np.float32(float(bb) ** 0.4) * (theta - theta0)

        b1t = float(b1) ** t
        c0_t = np.float32(((1.0 - float(b1)) / (1.0 + float(b1))) * ((1.0 + b1t) / max(1.0 - b1t, 1e-8)))
        r = np.clip((m_hat * m_hat) / (v_hat + eps), 0.0, 1.0)
        s_r = rho_r * s_r + (1.0 - rho_r) * r
        r_bar = s_r / np.float32(1.0 - float(rho_r) ** t)

        c_inst = np.clip((r - c0_t) / max(1.0 - float(c0_t), 1e-6), 0.0, 1.0)
        c_sm = np.clip((r_bar - c0_bar[t]) / max(1.0 - float(c0_bar[t]), 1e-6), 0.0, 1.0)

        a_0p1 = a_min + (a_max - a_min) * c_inst
        a_0p2 = a_min + (a_max - a_min) * (c_inst * c_inst)
        a_sp1 = a_min + (a_max - a_min) * c_sm
        a_sp2 = a_min + (a_max - a_min) * (c_sm * c_sm)
        a_noc0 = a_min + (a_max - a_min) * r_bar
        a_rev = a_min + (a_max - a_min) * (1.0 - c_sm)

        emas["cohema_0mem_p1"] = (1.0 - a_0p1) * emas["cohema_0mem_p1"] + a_0p1 * theta
        emas["cohema_0mem_p2"] = (1.0 - a_0p2) * emas["cohema_0mem_p2"] + a_0p2 * theta
        emas["cohema_smooth_p1"] = (1.0 - a_sp1) * emas["cohema_smooth_p1"] + a_sp1 * theta
        emas["cohema_smooth_p2"] = (1.0 - a_sp2) * emas["cohema_smooth_p2"] + a_sp2 * theta
        emas["cohema_smooth_lagged_p1"] = (1.0 - prev_a_sm) * emas["cohema_smooth_lagged_p1"] + prev_a_sm * theta
        prev_a_sm = a_sp1.copy()

        emas["veto1_fixed_shuf_0mem_p1"] = (1.0 - a_0p1[fixed_perm]) * emas["veto1_fixed_shuf_0mem_p1"] + a_0p1[fixed_perm] * theta
        emas["veto1_fixed_shuf_smooth_p1"] = (1.0 - a_sp1[fixed_perm]) * emas["veto1_fixed_shuf_smooth_p1"] + a_sp1[fixed_perm] * theta
        m0 = np.float32(a_0p1.mean())
        ms = np.float32(a_sp1.mean())
        emas["veto1_mean_matched_0mem_p1"] = (1.0 - m0) * emas["veto1_mean_matched_0mem_p1"] + m0 * theta
        emas["veto1_mean_matched_smooth_p1"] = (1.0 - ms) * emas["veto1_mean_matched_smooth_p1"] + ms * theta
        emas["veto1_noc0_smooth_p1"] = (1.0 - a_noc0) * emas["veto1_noc0_smooth_p1"] + a_noc0 * theta
        emas["veto1_reversed_smooth_p1"] = (1.0 - a_rev) * emas["veto1_reversed_smooth_p1"] + a_rev * theta

        if t > steps // 2:
            mean_alpha_0mem.append(float(m0))
            mean_alpha_sm.append(float(ms))
            if t % 50 == 0:
                c_inst_hist.append(c_inst.copy())
                c_sm_hist.append(c_sm.copy())

    # True lag-50 correlation & strictly disjoint half-window correlation (NO overlap!)
    ci = np.stack(c_inst_hist, axis=0)  # (20, D)
    cs = np.stack(c_sm_hist, axis=0)
    half = ci.shape[0] // 2
    disjoint_corr_inst = float(np.corrcoef(ci[:half].mean(axis=0), ci[half:].mean(axis=0))[0, 1])
    disjoint_corr_sm = float(np.corrcoef(cs[:half].mean(axis=0), cs[half:].mean(axis=0))[0, 1])
    lag50_corr_inst = float(np.mean([np.corrcoef(ci[k], ci[k + 1])[0, 1] for k in range(ci.shape[0] - 1)]))
    lag50_corr_sm = float(np.mean([np.corrcoef(cs[k], cs[k + 1])[0, 1] for k in range(cs.shape[0] - 1)]))

    tstar = theta_star_fn(steps, d)
    arm_losses = {}
    for k, w in emas.items():
        pc = 0.5 * curv * ((w - tstar) ** 2)
        arm_losses[k] = {
            "total": float(pc.mean()),
            "eos_high": float(pc[:d].mean()),
            "med_noisy": float(pc[d : 2 * d].mean()),
            "slow_drift": float(pc[2 * d :].mean()),
        }
    return {
        "name": name,
        "diagnostics": {
            "disjoint_halfwin_corr_inst": disjoint_corr_inst,
            "disjoint_halfwin_corr_smooth": disjoint_corr_sm,
            "true_lag50_corr_inst": lag50_corr_inst,
            "true_lag50_corr_smooth": lag50_corr_sm,
            "mean_alpha_0mem_p1": float(np.mean(mean_alpha_0mem)),
            "mean_alpha_smooth_p1": float(np.mean(mean_alpha_sm)),
            "group_mean_c_sm": [float(cs[:, :d].mean()), float(cs[:, d : 2 * d].mean()), float(cs[:, 2 * d :].mean())],
        },
        "arms": arm_losses,
    }


def main():
    neg = run_negative_controls()
    r_deadlock = run_valley_regime(
        "Non-stationary Drift + EoS Deadlock",
        lambda t, d: np.concatenate([np.zeros(d, np.float32), np.zeros(d, np.float32), np.full(d, 0.04 * t, np.float32)]),
        [50.0, 5.0, 0.5],
        [2.0, 2.0, 0.1],
    )
    r_stat = run_valley_regime(
        "Pure Stationary Guardrail (theta*=0)",
        lambda t, d: np.zeros(3 * d, np.float32),
        [50.0, 5.0, 0.5],
        [2.0, 2.0, 0.5],
    )
    out = {"negative_controls": neg, "deadlock": r_deadlock, "stationary": r_stat}
    out_p = Path("experiments/nv101_05_cohema/results/probe0_valley_quadratic.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("=== 4 ZERO-DRIFT NEGATIVE CONTROLS ===")
    for k, v in neg.items():
        print(f"  {k:22s} | mean_r={v['mean_r']:.4f} c_inst={v['mean_c_inst']:.4f} c_sm={v['mean_c_smooth']:.4f} eff_a0={v['eff_alpha_0mem_p1_amax1']:.4f} eff_asm={v['eff_alpha_smooth_p1_amax1']:.4f}")
    for reg in (r_deadlock, r_stat):
        print(f"\n=== {reg['name']} ===")
        print("  diag:", json.dumps(reg["diagnostics"]))
        for k, v in sorted(reg["arms"].items(), key=lambda kv: kv[1]["total"])[:10]:
            print(f"  {k:28s} | tot={v['total']:.6f} | eos={v['eos_high']:.6f} noisy={v['med_noisy']:.6f} drift={v['slow_drift']:.6f}")


if __name__ == "__main__":
    main()
