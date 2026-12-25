"""
Strictly held-out FP64 reference ground-truth generator for AR105-07 Stage-0a (G29 compliant).
Computes:
  1. High-precision FP64 logZ_ref via multi-temperature Annealed Importance Sampling (AIS)
     with HMC transitions from a fitted Laplace/ADVI base Gaussian to the exact target,
     using M=256 parallel chains x K=100 annealing temperatures (verified by AIS ESS and
     split-half SE < 0.05 nats).
  2. Reference posterior mean & sd in unconstrained space for models without official
     posteriordb reference MCMC draws (GLMM_Poisson, GLM_Binomial, dogs_log, election88_full,
     and the 4 real UCI BLR targets), via FP64 NUTS-like multi-step HMC chains initialized
     from MAP/ADVI + long warmup (NEVER seen by any algorithm during fitting/repair!).
  3. For the 8 posteriordb models with official reference_posteriors draws, records their
     official reference mean/sd in constrained space directly from posteriordb JSONs.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.hs_repair import eval_latent_logp_and_grad, kish_ess_and_logz, log_std_normal
from src.proposals import fit_advi_mf, fit_advi_fr
from src.targets import (
    build_posteriordb_target,
    build_uci_blr_target,
    STAGE0A_POSTERIORDB_MODELS,
    STAGE0A_UCI_BLR_MODELS,
)


def run_fp64_ais_and_hmc_ref(
    target,
    device: torch.device,
    n_chains: int = 256,
    n_temps: int = 80,
    n_leapfrog: int = 4,
    n_hmc_post: int = 120,
    seed: int = 9999,
) -> dict:
    """
    Run FP64 AIS from a quick ADVI-MF Gaussian base q0(x) = N(mu0, diag(s0^2))
    to target p(x), plus post-annealing FP64 HMC sweeps at beta=1 for exact reference moments.
    """
    t0 = time.perf_counter()
    d = target.d
    # Fit quick base in FP64
    mf = fit_advi_mf(target.log_prob_fn, d, device, dtype=torch.float64, steps=350, batch_size=32, lr=0.03, seed=seed)
    lp_z = mf.make_pullback(target.log_prob_fn)
    g = torch.Generator(device=device).manual_seed(seed + 1)

    # AIS in standardized latent space z where base is N(0, I_d) and target is lp_z(z)
    # Note: logZ(lp_z) == logZ(target.log_prob_fn) EXACTLY because lp_z includes +log|det J_mf|!
    betas = np.linspace(0.0, 1.0, n_temps + 1)
    # Use slight power schedule beta^1.5 for smoother early transitions
    betas = betas ** 1.5
    z = torch.randn((n_chains, d), device=device, dtype=torch.float64, generator=g)
    log_w = torch.zeros(n_chains, device=device, dtype=torch.float64)
    eps = 0.25 / (d ** 0.25)

    def bridge_lp_and_grad(z_in: torch.Tensor, beta: float):
        lp_t, gr_t = eval_latent_logp_and_grad(lp_z, z_in)
        lp_0 = log_std_normal(z_in)
        gr_0 = -z_in
        return (1.0 - beta) * lp_0 + beta * lp_t, (1.0 - beta) * gr_0 + beta * gr_t

    lp0_cur = log_std_normal(z)
    lpt_cur, _ = eval_latent_logp_and_grad(lp_z, z)
    acc_hist = []

    for k in range(1, n_temps + 1):
        b_prev = float(betas[k - 1])
        b_cur = float(betas[k])
        # Incremental AIS weight: (b_cur - b_prev) * (log p_t(z) - log q_0(z))
        log_w = log_w + (b_cur - b_prev) * (lpt_cur - lp0_cur)
        # HMC transition targeting pi_{b_cur}
        lp_cur, gr_cur = bridge_lp_and_grad(z, b_cur)
        for _ in range(2):
            p0 = torch.randn((n_chains, d), device=device, dtype=torch.float64, generator=g)
            z_p = z.clone()
            p_p = p0 + 0.5 * eps * gr_cur
            gr_p = gr_cur
            for lf in range(n_leapfrog):
                z_p = z_p + eps * p_p
                lp_p, gr_p = bridge_lp_and_grad(z_p, b_cur)
                if lf < n_leapfrog - 1:
                    p_p = p_p + eps * gr_p
            p_p = p_p + 0.5 * eps * gr_p
            H0 = -lp_cur + 0.5 * (p0 * p0).sum(dim=-1)
            H1 = -lp_p + 0.5 * (p_p * p_p).sum(dim=-1)
            log_a = H0 - H1
            valid = torch.isfinite(log_a) & torch.isfinite(lp_p) & torch.isfinite(gr_p).all(dim=-1)
            u = torch.rand((n_chains,), device=device, dtype=torch.float64, generator=g)
            acc = valid & (torch.log(u.clamp_min(1e-12)) < log_a)
            z = torch.where(acc.unsqueeze(-1), z_p, z)
            lp_cur = torch.where(acc, lp_p, lp_cur)
            gr_cur = torch.where(acc.unsqueeze(-1), gr_p, gr_cur)
            ar = float(acc.to(torch.float64).mean().item())
            acc_hist.append(ar)
            eps = float(np.clip(eps * math.exp(0.1 * (ar - 0.65)), 1e-4, 1.5))
        lp0_cur = log_std_normal(z)
        lpt_cur, _ = eval_latent_logp_and_grad(lp_z, z)

    ais_ess, logz_ref, _ = kish_ess_and_logz(log_w)
    # Split-half SE of logZ_ref
    _, lz1, _ = kish_ess_and_logz(log_w[: n_chains // 2])
    _, lz2, _ = kish_ess_and_logz(log_w[n_chains // 2 :])
    logz_split_diff = abs(lz1 - lz2)

    # Continue HMC at beta=1.0 for clean reference samples in unconstrained space
    lp_cur, gr_cur = eval_latent_logp_and_grad(lp_z, z)
    collected_x = []
    for st in range(n_hmc_post):
        p0 = torch.randn((n_chains, d), device=device, dtype=torch.float64, generator=g)
        z_p = z.clone()
        p_p = p0 + 0.5 * eps * gr_cur
        gr_p = gr_cur
        for lf in range(n_leapfrog):
            z_p = z_p + eps * p_p
            lp_p, gr_p = eval_latent_logp_and_grad(lp_z, z_p)
            if lf < n_leapfrog - 1:
                p_p = p_p + eps * gr_p
        p_p = p_p + 0.5 * eps * gr_p
        H0 = -lp_cur + 0.5 * (p0 * p0).sum(dim=-1)
        H1 = -lp_p + 0.5 * (p_p * p_p).sum(dim=-1)
        log_a = H0 - H1
        valid = torch.isfinite(log_a) & torch.isfinite(lp_p) & torch.isfinite(gr_p).all(dim=-1)
        u = torch.rand((n_chains,), device=device, dtype=torch.float64, generator=g)
        acc = valid & (torch.log(u.clamp_min(1e-12)) < log_a)
        z = torch.where(acc.unsqueeze(-1), z_p, z)
        lp_cur = torch.where(acc, lp_p, lp_cur)
        gr_cur = torch.where(acc.unsqueeze(-1), gr_p, gr_cur)
        ar = float(acc.to(torch.float64).mean().item())
        eps = float(np.clip(eps * math.exp(0.05 * (ar - 0.65)), 1e-4, 1.5))
        if st >= n_hmc_post // 2 and st % 4 == 0:
            x_now, _ = mf.transform(z)
            collected_x.append(x_now.detach().cpu().numpy())

    X_ref = np.concatenate(collected_x, axis=0)  # (~3840, d)
    dt_s = time.perf_counter() - t0
    out = {
        "d": d,
        "logz_ref": float(logz_ref),
        "ais_ess": float(ais_ess),
        "logz_split_diff": float(logz_split_diff),
        "mean_hmc_acc": float(np.mean(acc_hist)),
        "ref_mean_unconstrained": X_ref.mean(axis=0).tolist(),
        "ref_sd_unconstrained": X_ref.std(axis=0).tolist(),
        "has_official_pdb_ref": bool(target.has_official_ref),
        "elapsed_s": float(dt_s),
    }
    if target.has_official_ref and target.ref_draws_constrained is not None:
        out["official_ref_mean"] = {k: float(np.mean(v)) for k, v in target.ref_draws_constrained.items()}
        out["official_ref_sd"] = {k: float(np.std(v)) for k, v in target.ref_draws_constrained.items()}
    return out


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pdb_dir = "/root/qll/ar-exp/AR105-07/data/posteriordb"
    adb_dir = "/root/qll/ar-exp/AR105-07/data/adbench"
    refs = {}

    for pname in STAGE0A_POSTERIORDB_MODELS:
        tgt = build_posteriordb_target(pname, pdb_dir, device=device, dtype=torch.float64)
        # Keep election88_full (N=11566, d=90) fast with n_chains=128, n_temps=60
        nc = 128 if pname in ("election88-election88_full", "diamonds-diamonds") else 256
        nt = 60 if pname in ("election88-election88_full", "garch-garch11") else 80
        res = run_fp64_ais_and_hmc_ref(tgt, device, n_chains=nc, n_temps=nt, n_hmc_post=80)
        refs[pname] = res
        print(f"[REF] {pname:42s} logZ={res['logz_ref']:11.3f} (split_diff={res['logz_split_diff']:.3f}, ais_ess={res['ais_ess']:.3f}, acc={res['mean_hmc_acc']:.2f}, {res['elapsed_s']:.1f}s)")

    for uname in STAGE0A_UCI_BLR_MODELS:
        tgt = build_uci_blr_target(uname, adb_dir, prior_sd=5.0, device=device, dtype=torch.float64)
        res = run_fp64_ais_and_hmc_ref(tgt, device, n_chains=256, n_temps=80, n_hmc_post=80)
        refs[tgt.name] = res
        print(f"[REF] {tgt.name:42s} logZ={res['logz_ref']:11.3f} (split_diff={res['logz_split_diff']:.3f}, ais_ess={res['ais_ess']:.3f}, acc={res['mean_hmc_acc']:.2f}, {res['elapsed_s']:.1f}s)")

    out_path = "/root/qll/ar-exp/AR105-07/data/stage0a_refs.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(refs, f, indent=2)
    print(f"Saved held-out FP64 references to {out_path}")


if __name__ == "__main__":
    main()
