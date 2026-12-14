#!/usr/bin/env python3
"""Re-audit Gate P1 (37 panels) and Gate P2 (15 cells) under TWO-SAMPLE finite N_u Oracle Null."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy import stats

D = Path(sys.argv[1])
sys.path.insert(0, str(D))
import run_position_gateP1_unified_audit as P1
import run_position_gateP2_confounder_free_ppi as P2

p1 = json.loads((D / "results/position_gateP1_unified_audit.json").read_text(encoding="utf-8"))
p2 = json.loads((D / "results/position_gateP2_confounder_free_ppi.json").read_text(encoding="utf-8"))
pub = json.loads((D / "data_public/public_proxy_panels.json").read_text(encoding="utf-8"))

def kendall_tau_2d_pair(a_2d: np.ndarray, b_2d: np.ndarray) -> np.ndarray:
    k = a_2d.shape[1]
    iu, ju = np.triu_indices(k, k=1)
    sa = np.sign(a_2d[:, iu] - a_2d[:, ju])
    sb = np.sign(b_2d[:, iu] - b_2d[:, ju])
    num = np.sum(sa * sb, axis=1).astype(np.float64)
    den = np.sqrt(np.sum(sa != 0, axis=1).astype(np.float64) * np.sum(sb != 0, axis=1).astype(np.float64))
    out = np.full(a_2d.shape[0], np.nan)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out

print("=== [A] GATE P2 (15 CELLS @ n_real=128): ONE-SIDED (N_u=inf) vs TWO-SAMPLE (N_u=128, exact matched proxy budget!) ===")
n_fail_inf, n_fail_128, n_fail_crn = 0, 0, 0
rng = np.random.default_rng(2027)
for tk in ["square", "can", "lift"]:
    td = p2["tasks"][tk]
    pnames = td["policy_names"]
    R = np.array([td["raw_binary_trials_real"][p] for p in pnames], float)  # 24x128
    r_gt = R.mean(1)
    r_louis, _ = P2.empirical_bayes_louis(r_gt, 128)
    # 1) Two-sample independent binomials (N_u=128, n_real=128)
    B_mc = 5000
    sim_real = np.column_stack([rng.binomial(128, p, size=B_mc) / 128.0 for p in r_louis])
    sim_prox = np.column_stack([rng.binomial(128, p, size=B_mc) / 128.0 for p in r_louis])
    taus_2samp = kendall_tau_2d_pair(sim_prox, sim_real)
    q025_2samp = float(np.nanpercentile(taus_2samp, 2.5))

    # 2) Paired bootstrap from R itself with rho_trial ~ 0.12 (resample 128 columns with replacement for real, independent 128 columns for twin)
    taus_boot_twin = []
    for _ in range(2000):
        idx_a = rng.integers(0, 128, size=128)
        idx_b = rng.integers(0, 128, size=128)
        taus_boot_twin.append(float(stats.kendalltau(R[:, idx_a].mean(1), R[:, idx_b].mean(1)).statistic))
    q025_twin = float(np.nanpercentile(taus_boot_twin, 2.5))

    for pk in ["exact_phys_matched", "naive_forgiving_sim", "micropert_obs_only", "micropert_act", "micropert_obs_act"]:
        mf = td["metrics_full24"][pk]
        kt = mf["tau"]
        q025_inf = mf["oracle_null_n_paired_louis_eb"]["tau_oracle_ci95"][0]
        f_inf = kt < q025_inf
        f_128 = kt < q025_2samp
        f_twin = kt < q025_twin
        n_fail_inf += int(f_inf)
        n_fail_128 += int(f_128)
        n_fail_crn += int(f_twin)
        flag = " <-- FLIPS FAIL->ENV!" if (f_inf and not f_128) else ""
        print(f"  {tk:6s}|{pk:19s}: obs_tau={kt:.3f} | q025(Nu=inf)={q025_inf:.3f} [{'FAIL' if f_inf else 'ENV '}] | q025(Nu=128)={q025_2samp:.3f} [{'FAIL' if f_128 else 'ENV '}] | q025(twin_boot)={q025_twin:.3f} [{'FAIL' if f_twin else 'ENV '}]{flag}")

print(f">>> Gate P2 @128 failures: Nu=inf gives {n_fail_inf}/15, Two-sample Nu=128 gives {n_fail_128}/15, Empirical Twin-Boot gives {n_fail_crn}/15!")
