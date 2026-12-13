"""Independent audit simulations for BENCH-05. Fit functions copied verbatim from
scripts/run_irt_iter_kish_v2.py / run_irt_r2_kish_v3.py (the packet under review)."""
import math
from collections import Counter
import numpy as np
from scipy import special, stats

def fit_1pl_irt_weighted(Y, weights, n_iter=35):
    w = weights / np.mean(weights)
    p_m = np.clip(np.mean(Y, axis=1), 0.02, 0.98)
    theta = np.log(p_m / (1.0 - p_m))
    theta -= np.average(theta, weights=w)
    p_i = np.clip(np.average(Y, axis=0, weights=w), 0.02, 0.98)
    b = -np.log(p_i / (1.0 - p_i))
    lam = 1e-2
    for _ in range(n_iter):
        P = special.expit(theta[:, None] - b[None, :])
        W = P * (1.0 - P)
        g_b = np.sum(w[:, None] * (P - Y), axis=0) - lam * b
        h_b = np.sum(w[:, None] * W, axis=0) + lam
        b = np.clip(b + g_b / h_b, -6.0, 6.0)
        P = special.expit(theta[:, None] - b[None, :])
        W = P * (1.0 - P)
        g_th = np.sum(Y - P, axis=1) - lam * theta
        h_th = np.sum(W, axis=1) + lam
        theta = np.clip(theta + g_th / h_th, -6.0, 6.0)
        theta -= np.average(theta, weights=w)
    return theta, b

def residual_corr(Y, theta, b):
    P = special.expit(theta[:, None] - b[None, :])
    R = (Y - P) / np.sqrt(np.clip(P * (1.0 - P), 1e-3, 1.0))
    C = np.nan_to_num(np.corrcoef(R), nan=0.0)
    np.fill_diagonal(C, 1.0)
    return C

def iter_r2_kish_weights(Y, n_outer=8, c_null=3.841, damp=0.6, trace=False):
    N, M = Y.shape
    null_r2 = c_null / max(2, M - 1)
    w = np.ones(N)
    C_t = np.eye(N)
    tr = []
    for _ in range(n_outer):
        th, b = fit_1pl_irt_weighted(Y, w, n_iter=25)
        C_t = residual_corr(Y, th, b)
        pos = np.maximum(0.0, C_t)
        np.fill_diagonal(pos, 0.0)
        r2_ex = np.maximum(0.0, pos * pos - null_r2)
        r2_ex = r2_ex / max(1e-6, 1.0 - null_r2)
        w_new = 1.0 / (1.0 + np.sum(r2_ex, axis=1))
        w_new /= np.mean(w_new)
        w_prev = w.copy()
        w = (1.0 - damp) * w + damp * w_new
        w /= np.mean(w)
        tr.append(float(np.max(np.abs(w - w_prev))))
    return (w, C_t, tr) if trace else (w, C_t)

def neff(C):
    e = np.maximum(0, np.linalg.eigvalsh(C)); return e.sum() ** 2 / (e ** 2).sum()

rng = np.random.default_rng(0)

# ---------------- Sim A: pure Rasch, INDEPENDENT examinees, NO clones ----------------
print("=== Sim A: exact Rasch, independent examinees, zero residual correlation ===")
M = 1500
b_true = rng.normal(0, 1.5, M)
for mu_core, mu_extra in [(1.5, -0.5), (0.0, 0.0), (-0.5, 1.5)]:
    th_core = rng.normal(mu_core, 1.0, 20)
    th_extra = rng.normal(mu_extra, 1.0, 150)
    theta = np.concatenate([th_core, th_extra])
    Y = (rng.random((170, M)) < special.expit(theta[:, None] - b_true[None, :])).astype(float)
    # family labels: 10 families x2 in core; extras: 100 into the 2 "big" families, 50 'other' (lumped)
    fams = [f"f{i//2}" for i in range(20)] + ["f0"] * 50 + ["f1"] * 50 + ["other"] * 50
    core = list(range(20))
    _, b_ref = fit_1pl_irt_weighted(Y[core], np.ones(20))
    fc = Counter(fams)
    w_ora = np.array([1.0 / fc[f] for f in fams]); w_ora /= w_ora.mean()
    w_it, _ = iter_r2_kish_weights(Y, n_outer=10)
    res = {}
    for nm, w in [("Standard", np.ones(170)), ("IterR2Kish", w_it), ("OracleFamInv", w_ora)]:
        _, b = fit_1pl_irt_weighted(Y, w)
        e = np.abs(b - b_ref)
        d = b - b_ref
        e_al = np.abs(d - np.median(d))  # location-aligned (median equating)
        res[nm] = (e, e_al, stats.spearmanr(b, b_ref).statistic, np.median(d))
    print(f"-- core mean theta={mu_core:+.1f}, extra mean theta={mu_extra:+.1f}")
    for nm, (e, e_al, rho, sh) in res.items():
        print(f"   {nm:13s} raw MAE={e.mean():.4f}  shift={sh:+.3f}  aligned MAE={e_al.mean():.4f}  spearman={rho:.4f}")
    p = stats.ttest_1samp(res['Standard'][0] - res['OracleFamInv'][0], 0).pvalue
    p_al = stats.ttest_1samp(res['Standard'][1] - res['OracleFamInv'][1], 0).pvalue
    print(f"   paired-t p (Std vs Oracle) raw MAE: {p:.2e} | aligned MAE: {p_al:.2e}")
    # noise floor of reference: fresh independent 20 models from same core population
    th2 = rng.normal(mu_core, 1.0, 20)
    Y2 = (rng.random((20, M)) < special.expit(th2[:, None] - b_true[None, :])).astype(float)
    _, b2 = fit_1pl_irt_weighted(Y2, np.ones(20)); d = b2 - b_ref
    print(f"   reference noise floor (2 indep. 20-model cores): raw MAE={np.abs(d).mean():.4f} aligned={np.abs(d-np.median(d)).mean():.4f}; frac items |b_ref|>=5.9: {(np.abs(b_ref)>=5.9).mean():.3f}")

# ---------------- Sim B: independent examinees, model misfit (2PL / 2-dim), NO lineage ----------------
print("\n=== Sim B: independent examinees, NO lineage; 1PL misfit only ===")
N, M = 188, 1763
for label in ["Rasch", "2PL(a~LogN(0,0.5))", "2-dim ability (6 subsets)"]:
    theta = rng.normal(0, 1.2, N)
    b = rng.normal(0, 1.5, M)
    if label == "Rasch":
        logit = theta[:, None] - b[None, :]
    elif label.startswith("2PL"):
        a = np.exp(rng.normal(0, 0.5, M)); logit = a[None, :] * (theta[:, None] - b[None, :])
    else:
        sub = rng.integers(0, 6, M); load = rng.normal(0, 1.0, (N, 6))  # independent subset-specific skill
        logit = theta[:, None] + 0.9 * load[:, sub] - b[None, :]
    Y = (rng.random((N, M)) < special.expit(logit)).astype(float)
    th, bh = fit_1pl_irt_weighted(Y, np.ones(N))
    C = residual_corr(Y, th, bh)
    lam_plus = (1 + math.sqrt(N / M)) ** 2
    spikes = int((np.linalg.eigvalsh(C) > lam_plus).sum())
    w, _, tr = iter_r2_kish_weights(Y, n_outer=10, trace=True)
    iu = np.triu_indices(N, 1)
    print(f"-- {label:28s} raw Neff%={100*neff(np.corrcoef(Y))/N:5.1f}  1PL-resid Neff%={100*neff(C)/N:5.1f}  MP spikes={spikes:2d}  "
          f"IterR2 w max/min={w.max()/w.min():6.2f}  corr(w,|theta-mean|)={np.corrcoef(w, np.abs(theta-theta.mean()))[0,1]:+.2f}  last dw={tr[-1]:.1e}")

# ---------------- Sim C: Theorem 1 check: clone cluster with shared item-level error ----------------
print("\n=== Sim C: clone absorption factor vs (1-alpha)^2 ===")
N, M = 100, 3000
b = rng.normal(0, 1.0, M)
def run_c(alpha, mu_clone, sig_s=1.0, label=""):
    k = int(round(alpha * N))
    theta = np.concatenate([rng.normal(mu_clone, 0.3, k), rng.normal(0.0, 0.3, N - k)])
    s = rng.normal(0, sig_s, M)
    logit = theta[:, None] - b[None, :]
    logit[:k] += s[None, :]
    Y = (rng.random((N, M)) < special.expit(logit)).astype(float)
    th, bh = fit_1pl_irt_weighted(Y, np.ones(N))
    C_fit = residual_corr(Y, th, bh)
    # "unabsorbed" residuals: true non-clone difficulty b, MLE theta given true b (approx by fitted theta shifted)
    th0, _ = fit_1pl_irt_weighted(Y[k:], np.ones(N - k))          # anchor scale on non-clones
    # estimate clone thetas on the non-clone scale with b fixed at non-clone estimate
    _, b_nc = fit_1pl_irt_weighted(Y[k:], np.ones(N - k))
    th_c = np.zeros(k)
    for _ in range(30):
        P = special.expit(th_c[:, None] - b_nc[None, :]); th_c += (Y[:k] - P).sum(1) / (P * (1 - P)).sum(1)
    C_or = residual_corr(Y[:k], th_c, b_nc)
    iu = np.triu_indices(k, 1)
    r_fit, r_or = C_fit[:k, :k][iu].mean(), C_or[iu].mean()
    nc = np.triu_indices(N - k, 1)
    r_nc = C_fit[k:, k:][nc].mean(); r_x = C_fit[:k, k:].mean()
    w, _, tr = iter_r2_kish_weights(Y, n_outer=10, trace=True)
    print(f"   alpha={alpha:.2f} mu_clone={mu_clone:+.1f}: clone resid corr oracle={r_or:.3f} std-IRT={r_fit:.3f} ratio={r_fit/r_or:.3f} vs (1-a)^2={(1-alpha)**2:.3f} | "
          f"non-clone corr={r_nc:+.3f} cross={r_x:+.3f} | IterR2 mean w clone={w[:k].mean():.2f} nonclone={w[k:].mean():.2f} last dw={tr[-1]:.1e}")
for a in [0.1, 0.3, 0.5, 0.7, 0.9]:
    run_c(a, 0.0)
print("   -- heterogeneous ability (clones weak or strong): information-weighted share != alpha")
for mu in [-2.5, 2.5]:
    run_c(0.3, mu)

# ---------------- Sim D: tie censoring produces kappa>1 with ZERO shared noise ----------------
print("\n=== Sim D: decisive-only slope ratio under threshold ties, rho=0 ===")
n = 400000
for tau_c, tau_w in [(0.6, 0.6), (0.6, 1.0), (0.6, 1.5)]:
    out = []
    for tau, sd_gap in [(tau_c, 0.8), (tau_w, 0.5)]:
        d = rng.normal(0, sd_gap, n)
        D = d + rng.logistic(0, 1, n)          # same unit-scale noise in both strata -> rho=0
        keep = np.abs(D) > tau; y = (D[keep] > 0).astype(float); x = d[keep]
        bt = 1.0
        for _ in range(30):
            p = special.expit(bt * x); bt += np.sum(x * (y - p)) / np.sum(x * x * p * (1 - p))
        out.append((bt, 1 - keep.mean()))
    print(f"   tie threshold cross={tau_c} within={tau_w}: tie rate cross={out[0][1]:.2f} within={out[1][1]:.2f}  slope cross={out[0][0]:.3f} within={out[1][0]:.3f}  kappa={out[1][0]/out[0][0]:.3f}  'implied rho'={1-1/(out[1][0]/out[0][0])**2:.3f}")

# ---------------- Sim E: probit truth, logit fit: kappa vs (1-rho)^(-1/2) ----------------
print("\n=== Sim E: Gaussian shared noise (Thm 3 model), logistic BT slope ratio ===")
for rho in [0.2, 0.416, 0.6]:
    for sd_c, sd_w in [(1.0, 1.0), (1.5, 0.4), (0.4, 1.5)]:
        sl = []
        for sd_gap, sig in [(sd_c, math.sqrt(2.0)), (sd_w, math.sqrt(2.0 * (1 - rho)))]:
            d = rng.normal(0, sd_gap, n); y = (d + rng.normal(0, sig, n) > 0).astype(float)
            bt = 1.0
            for _ in range(40):
                p = special.expit(bt * d); bt += np.sum(d * (y - p)) / np.sum(d * d * p * (1 - p))
            sl.append(bt)
        print(f"   rho={rho:.3f} gap sd cross={sd_c} within={sd_w}: kappa_logit={sl[1]/sl[0]:.4f} theory={(1-rho)**-0.5:.4f}  rho_hat={1-1/(sl[1]/sl[0])**2:.3f}")
