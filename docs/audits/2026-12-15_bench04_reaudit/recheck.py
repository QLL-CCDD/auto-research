"""Frozen 5ca6a6f regression examples. Prints observations, never certifies a paper."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import scipy
from scipy.stats import binomtest, kendalltau

LAB = Path(__file__).resolve().parents[3] / "experiments/bench04_wm_evaluator_audit"
sys.path.insert(0, str(LAB))
import run_position_gateP1_unified_audit as a
import run_position_gateP2_confounder_free_ppi as b

P2 = LAB / "results/position_gateP2_confounder_free_ppi.json"


def provenance():
    print("numpy", np.__version__, "scipy", scipy.__version__)
    for path in (Path(a.__file__), Path(b.__file__), P2):
        print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())


def calibration():
    # No p-value prefilter. Keep flat observed draws as non-rejections.
    near = np.linspace(.08, .92, 12)
    anchor = np.r_[np.linspace(.40, .52, 9), .90]
    tests = [
        ("eq/ties", np.repeat([.49, .50, .51], 2), 27, 108),
        ("eq/bimodal", np.repeat([.15, .85], 5), 15, 150),
        ("rank/linear", near, 25, 25),
        ("rank/step", near, 25, 25),
        ("rank/sigmoid", anchor, 15, 60),
    ]
    for i, (label, p, n, u) in enumerate(tests):
        q = p
        if label == "rank/linear":
            q = .30 + .40*p
        if label == "rank/step":
            q = .03 + .9*(p > .50) + .02*p
        if label == "rank/sigmoid":
            q = 1 / (1 + np.exp(-35*(p - .46)))
        if label.startswith("rank"):
            assert np.all(np.diff(q) > 0)
        rng = np.random.default_rng(75200 + i)
        nr, nu = np.full(len(p), n), np.full(len(p), u)
        rejects = flat = 0
        reps = 200
        for j in range(reps):
            x = rng.binomial(n, p)/n
            y = rng.binomial(u, q)/u
            if np.ptp(x) == 0 or np.ptp(y) == 0:
                flat += 1
                continue
            tau = round(float(kendalltau(x, y).statistic), 4)  # match snapshot
            seed = 82800 + j
            if label.startswith("rank"):
                out = a.simulate_rank_preservation_null(
                    x, y, nr, nu, tau, seed=seed, n_mc=6000, b_cal=400, b_in=250)
            else:
                out = a.simulate_oracle_null(
                    a.empirical_bayes_shrink(x, nr)[0], nr, tau, seed=seed,
                    n_proxy_trials_vec=nu, n_mc=10000, b_cal=500, b_in=300,
                    calibrate_prepivot=True)
            rejects += out["verdict"] == "GENUINE_PROXY_FAILURE"
        ci = binomtest(rejects, reps).proportion_ci()
        print(label, "n/Nu", n, u, "rejects", rejects, "/", reps,
              "flat observed", flat, "pointwise 95%", round(ci.low, 4), round(ci.high, 4),
              flush=True)


def paired_records(full):
    tasks = json.loads(P2.read_text(encoding="utf-8"))["tasks"]
    for task, data in tasks.items():
        names = data["policy_names"]
        real = np.array([data["raw_binary_trials_real"][k] for k in names])
        assert real.shape == (24, 128)
        cnt = Counter()
        for arm, metrics in data["metrics_full24"].items():
            raw = data["raw_binary_trials_proxy_paired"][arm]
            proxy = np.array([raw[k] for k in names])
            assert proxy.shape == real.shape
            ref = metrics["oracle_null_n_paired_louis_eb"]
            if arm != "noiseless_target_delay1":
                delta = 100 * (proxy - real).mean(axis=1)
                print(task, arm, ref["verdict"], "signed bias pp", round(delta.mean(), 3),
                      "max absolute pp", round(abs(delta).max(), 3))
            if not full:
                continue
            tau = float(kendalltau(real.mean(axis=1), proxy.mean(axis=1)).statistic)
            for prior in ("louis_eb", "plugin"):
                ref = metrics["oracle_null_n_paired_" + prior]
                for steps in (200, 300):
                    out = b.oracle_null_deattenuation(
                        real.mean(axis=1), tau, n_trials=128, n_mc=5000, seed=2027,
                        prior=prior, n_proxy_trials=128, calibrate_prepivot=True,
                        b_cal=500, b_in=steps)
                    cnt[prior, steps, "rows"] += 1
                    cnt[prior, steps, "object"] += ref != out
                    for key in ("p_deatt_one_sided", "tau_oracle_ci95", "verdict"):
                        cnt[prior, steps, key] += ref[key] != out[key]
        if full:
            for prior in ("louis_eb", "plugin"):
                for steps in (200, 300):
                    print(task, prior, steps, "rows, mismatch object/p/CI/verdict",
                          *[cnt[prior, steps, k] for k in
                            ("rows", "object", "p_deatt_one_sided", "tau_oracle_ci95", "verdict")])


def efficiency():
    # Population of 100 equiprobable atoms, nested events Y and F.
    for m, k in ((50, 18), (25, 50)):
        y, f = m/100, k/100
        vy, vf = y*(1-y), f*(1-f)
        cov = min(y, f) - y*f
        rho = cov / np.sqrt(vy*vf)
        gain = vy / (vy + (1+20/256)*vf - 2*cov)
        print("fixed PPI", m, k, "rho", round(rho, 6), "ESS ratio", round(gain, 6))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="replay P2 and simulate nulls")
    args = parser.parse_args()
    provenance()
    efficiency()
    paired_records(args.full)
    if args.full:
        calibration()
