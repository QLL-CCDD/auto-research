import sys, numpy as np
from scipy import special
src = open('sim_audit.py').read().split("rng = np.random.default_rng(0)")[0]
exec(src)
rng = np.random.default_rng(1)
N, M = 100, 3000
b = rng.normal(0, 1.0, M)
print("Strong clones: shared item-level logit shift sd=sig_s; clone ability = non-clone ability")
for sig_s in [1.0, 2.5, 4.0]:
    for alpha in [0.2, 0.4, 0.6]:
        k = int(alpha * N)
        theta = rng.normal(0, 0.5, N)
        s = rng.normal(0, sig_s, M)
        logit = theta[:, None] - b[None, :]; logit[:k] += s[None, :]
        Y = (rng.random((N, M)) < special.expit(logit)).astype(float)
        th, bh = fit_1pl_irt_weighted(Y, np.ones(N)); C0 = residual_corr(Y, th, bh)
        iu = np.triu_indices(k, 1); nu = np.triu_indices(N - k, 1)
        w, C, tr = iter_r2_kish_weights(Y, n_outer=10, trace=True)
        w30, C30, tr30 = iter_r2_kish_weights(Y, n_outer=40, trace=True)
        _, b_nc = fit_1pl_irt_weighted(Y[k:], np.ones(N - k)); _, b_std = fit_1pl_irt_weighted(Y, np.ones(N)); _, b_it = fit_1pl_irt_weighted(Y, w)
        c = lambda x: x - x.mean()
        print(f" sig_s={sig_s} alpha={alpha}: clone corr step0={C0[:k,:k][iu].mean():.3f} -> iter10={C[:k,:k][iu].mean():.3f} | nonclone corr step0={C0[k:,k:][nu].mean():+.3f} | "
              f"w clone={w[:k].mean():.3f} nonclone={w[k:].mean():.3f} (ideal clone share 1/k: {1/k:.3f}) | "
              f"centered MAE to non-clone b: std={np.abs(c(b_std)-c(b_nc)).mean():.3f} iter={np.abs(c(b_it)-c(b_nc)).mean():.3f} | dw@10={tr[-1]:.1e} dw@40={tr30[-1]:.1e} w40 clone={w30[:k].mean():.3f}")
