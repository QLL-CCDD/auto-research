"""Reconstruct the two PR #6 audit-C counts under the snapshot's P1 settings."""
from replay import np, p1, kendalltau


def check(rates, seed):
    rng = np.random.default_rng(seed)
    n, u = np.full(6, 27), np.full(6, 108)
    flat = fallback = rejected = 0
    for _ in range(1200):
        x = rng.binomial(27, rates) / 27
        y = rng.binomial(108, rates) / 108
        if np.ptp(x) == 0 or np.ptp(y) == 0:
            flat += 1
            continue
        theta = p1.empirical_bayes_shrink(x, n)[0]
        out = p1.simulate_oracle_null(
            theta, n, round(float(kendalltau(x, y).statistic), 4),
            seed=2029, n_proxy_trials_vec=u, n_mc=10000, b_cal=500,
            b_in=300, calibrate_prepivot=True, prior_mode="louis_eb", alpha=.025)
        fallback += bool(out.get("underpowered_b0_fallback"))
        rejected += out["verdict"] == "GENUINE_PROXY_FAILURE"
    print(seed, rates, rejected, "/ 1200, observed flat", flat, "B=0 fallback", fallback)


if __name__ == "__main__":
    check(np.full(6, .5), 4418)
    check(np.repeat([.49, .50, .51], 2), 4419)
