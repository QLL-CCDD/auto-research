"""CPU-only replay of the fixed BENCH-04 calibration counterexample from PR #6."""
import hashlib
from pathlib import Path
import sys

import numpy as np
import scipy
from scipy.stats import binomtest, kendalltau

LAB = Path(__file__).resolve().parents[3] / "experiments/bench04_wm_evaluator_audit"
sys.path.insert(0, str(LAB))
import run_position_gateP1_unified_audit as p1


def replay():
    # PR #6 recheck.py, calibration(), case index 1. No screening or resampling.
    rng = np.random.default_rng(75201)
    rates = np.repeat([.15, .85], 5)
    n, u = np.full(10, 15), np.full(10, 150)
    flat = fallback = rejected = 0
    for i in range(200):
        x, y = rng.binomial(n, rates) / n, rng.binomial(u, rates) / u
        if np.ptp(x) == 0 or np.ptp(y) == 0:
            flat += 1
            continue
        theta, *_ = p1.empirical_bayes_shrink(x, n)
        out = p1.simulate_oracle_null(
            theta, n, round(float(kendalltau(x, y).statistic), 4),
            seed=82800 + i, n_proxy_trials_vec=u, n_mc=10000, b_cal=500,
            b_in=300, calibrate_prepivot=True, prior_mode="louis_eb", alpha=.025)
        fallback += bool(out.get("underpowered_b0_fallback"))
        rejected += out["verdict"] == "GENUINE_PROXY_FAILURE"
    print("bimodal replay", rejected, "/ 200, observed flat", flat, "B=0 fallback", fallback)
    assert rejected == 74


if __name__ == "__main__":
    print("numpy", np.__version__, "scipy", scipy.__version__)
    digest = hashlib.sha256(Path(p1.__file__).read_bytes()).hexdigest()
    print("P1", digest)
    assert digest == "4a7c178a2e369572896150fd2e137a3c0cd94fa5e1c2e7f2d94b388f645cbde6"
    replay()
    # Intervals from fixed counts. No new simulations for these summaries.
    for k, total in [(74, 200), (79, 1200), (76, 1200), (65, 200), (14, 200)]:
        ci = binomtest(k, total).proportion_ci()
        print(f"{k}/{total} exact pointwise 95% [{ci.low:.6f}, {ci.high:.6f}]")
