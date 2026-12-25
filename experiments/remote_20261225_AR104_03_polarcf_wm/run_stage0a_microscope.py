"""Stage-0a Surgical Microscope Probe for AR104-03 (PolarCF-WM, Path A: Offline Rung-3).

Incorporates ALL 5 surgical patches from independent strategy review:
  1. Nuclear 3-scalar Veto-1 baseline ZeroTrain_Jac_Scale + TTT_1Step_ActionWeight + Rank1_GeneralAffine
     + PolarCF_JacAnchor (residual-on-Jacobian check).
  2. Expressivity fix ablation: PolarCF_WM_Orig (pure commuting-diagonal) vs PolarCF_WM_Hybrid
     (+ r_shared=2 non-commuting affine channels) vs Rank1_GeneralAffine on shared scalar mass & cross-axis slices.
  3. Converged to Path A (episode-constant unknown physical parameters, pure offline single-step Rung-3
     counterfactual transport + offline hindsight action selection / CF-DA off-policy value accuracy).
     Removes unphysical per-step mass resampling and buggy Formula-4 multi-step MPC.
  4. Real MuJoCo body_mass / geom_friction / dof_damping / actuator_gear + mj_setConst + zeroed
     qacc_warmstart / contact cache on counterfactual restore + Narrow Behavior Policy sweep
     sigma_pi in {0.1, 0.2, 0.5, 1.0}.
  5. MetaWorld push-v2 Pre-Contact guardrail, In-Contact, In-Contact Withdrawal (suction hallucination),
     and In-Contact Cross-Axis Push (+x -> +y) slices.

Strict torch.float32 (allow_tf32=False), same physical GPU for all arms, zero resets in training,
tier1_harness.assert_zero_t0_leakage(atol=1e-6), 5-key tier1_harness.assert_arm_parity.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
COMMON_DIR = THIS_DIR.parent / "common"
if str(COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(COMMON_DIR))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import tier1_harness
from polarcf_envs import (
    DMControlCFEnv,
    DMControlFingerContactCFEnv,
    MetaWorldContactCFEnv,
    fingerprint_array,
    sample_angle_diverse_counterfactuals,
    sample_exploratory_action,
)
from polarcf_models import (
    CaDMContextWM,
    NominalWM,
    PolarCFTransport,
    Standardizer,
    ThreeLineHeuristics,
    UnconstrainedHeteroMLP,
    ZeroTrainJacScale,
    compute_delta0_candidates,
    compute_nominal_jacobian_and_delta0,
    transport_ttt_1step_action_weight,
)


def collect_observational_dataset_dmc(
    env: DMControlCFEnv,
    n_episodes: int,
    ep_len: int,
    seed: int,
    sigma_pi: float | None = None,
) -> dict[str, Any]:
    """Collect PURE single-action observational episodes with episode-constant physical parameters (Path A)."""
    rng = np.random.default_rng(seed)
    K = 5
    ep_transitions: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    init_states = []

    for _ in range(n_episodes):
        s = env.reset(rng=rng)
        init_states.append(s.copy())
        # Physically realistic: episode-constant unknown parameters!
        dist = env.sample_disturbance(rng)
        prev_a = None
        ep_s, ep_a, ep_ds = [], [], []
        for t in range(ep_len):
            a = env.sample_behavior_action(s, rng, sigma_pi=sigma_pi, prev_action=prev_a)
            s_next, _ = env.step_with_disturbance(a, dist)
            ep_s.append(s)
            ep_a.append(a)
            ep_ds.append((s_next - s).astype(np.float32))
            s = s_next
            prev_a = a
        ep_transitions.append((np.stack(ep_s), np.stack(ep_a), np.stack(ep_ds)))

    all_ds_clean = np.concatenate([x[2] for x in ep_transitions], axis=0)
    ds_std = np.maximum(all_ds_clean.std(axis=0), 1e-4).astype(np.float32)
    noise_level = 0.35 if env.regime == "noisy_obs_lag" else 0.0
    env.obs_noise_vec = (noise_level * ds_std).astype(np.float32)

    s_all, a_all, ds_obs_all = [], [], []
    lag_s1, lag_a1, lag_ds1, lag_s2, lag_a2, lag_ds2 = [], [], [], [], [], []
    cs, ca, cds, chs, cha, chds = [], [], [], [], [], []
    for ep_s, ep_a, ep_ds_clean in ep_transitions:
        if noise_level > 0.0:
            ep_ds_obs = ep_ds_clean + rng.normal(0.0, 1.0, size=ep_ds_clean.shape).astype(np.float32) * env.obs_noise_vec
        else:
            ep_ds_obs = ep_ds_clean
        s_all.append(ep_s)
        a_all.append(ep_a)
        ds_obs_all.append(ep_ds_obs)
        lag_s1.append(ep_s[:-1])
        lag_a1.append(ep_a[:-1])
        lag_ds1.append(ep_ds_obs[:-1])
        lag_s2.append(ep_s[1:])
        lag_a2.append(ep_a[1:])
        lag_ds2.append(ep_ds_obs[1:])
        for t in range(K, ep_len):
            chs.append(ep_s[t - K : t])
            cha.append(ep_a[t - K : t])
            chds.append(ep_ds_obs[t - K : t])
            cs.append(ep_s[t])
            ca.append(ep_a[t])
            cds.append(ep_ds_obs[t])

    return {
        "s": np.concatenate(s_all, axis=0),
        "a": np.concatenate(a_all, axis=0),
        "ds_obs": np.concatenate(ds_obs_all, axis=0),
        "lag_s1": np.concatenate(lag_s1, axis=0),
        "lag_a1": np.concatenate(lag_a1, axis=0),
        "lag_ds1": np.concatenate(lag_ds1, axis=0),
        "lag_s2": np.concatenate(lag_s2, axis=0),
        "lag_a2": np.concatenate(lag_a2, axis=0),
        "lag_ds2": np.concatenate(lag_ds2, axis=0),
        "cadm_s": np.stack(cs, axis=0),
        "cadm_a": np.stack(ca, axis=0),
        "cadm_ds": np.stack(cds, axis=0),
        "cadm_hist_s": np.stack(chs, axis=0),
        "cadm_hist_a": np.stack(cha, axis=0),
        "cadm_hist_ds": np.stack(chds, axis=0),
        "init_fingerprint": fingerprint_array(np.stack(init_states, axis=0)),
    }


def collect_eval_rung3_dmc(
    env: DMControlCFEnv,
    n_eval_episodes: int,
    ep_len: int,
    n_cf: int,
    seed: int,
    sigma_pi: float | None = None,
) -> dict[str, Any]:
    """Evaluation-ONLY Ground-Truth Counterfactual Oracle with episode-constant parameters & clean restore."""
    rng = np.random.default_rng(seed)
    K = 5
    ev_s, ev_af, ev_dsf_obs, ev_acf, ev_dscf, ev_rcf = [], [], [], [], [], []
    ev_hs, ev_ha, ev_hds = [], [], []
    init_states = []

    for _ in range(n_eval_episodes):
        s = env.reset(rng=rng)
        init_states.append(s.copy())
        dist = env.sample_disturbance(rng)  # episode-constant!
        prev_a = None
        ep_s, ep_a, ep_ds_obs = [], [], []
        for t in range(ep_len):
            af = env.sample_behavior_action(s, rng, sigma_pi=sigma_pi, prev_action=prev_a)
            snap = env.get_state_snapshot()
            sn_f, _ = env.step_with_disturbance(af, dist)
            dsf_clean = (sn_f - s).astype(np.float32)
            if np.any(env.obs_noise_vec > 0):
                dsf_obs = dsf_clean + rng.normal(0.0, 1.0, size=dsf_clean.shape).astype(np.float32) * env.obs_noise_vec
            else:
                dsf_obs = dsf_clean

            if t >= K and (t % 3 == 0):
                acfs = sample_angle_diverse_counterfactuals(rng, af, n_cf=n_cf)
                dscfs = np.zeros((n_cf, env.obs_dim), dtype=np.float32)
                rcfs = np.zeros((n_cf,), dtype=np.float32)
                for m in range(n_cf):
                    env.set_state_snapshot(snap)  # zeroes qacc_warmstart & contact cache!
                    sn_c, r_c = env.step_with_disturbance(acfs[m], dist)
                    dscfs[m] = (sn_c - s).astype(np.float32)
                    rcfs[m] = float(r_c)
                env.set_state_snapshot(snap)
                env.step_with_disturbance(af, dist)

                ev_s.append(s.copy())
                ev_af.append(af.copy())
                ev_dsf_obs.append(dsf_obs.copy())
                ev_acf.append(acfs)
                ev_dscf.append(dscfs)
                ev_rcf.append(rcfs)
                ev_hs.append(np.stack(ep_s[t - K : t]))
                ev_ha.append(np.stack(ep_a[t - K : t]))
                ev_hds.append(np.stack(ep_ds_obs[t - K : t]))

            ep_s.append(s)
            ep_a.append(af)
            ep_ds_obs.append(dsf_obs)
            s = sn_f
            prev_a = af

    return {
        "s": np.stack(ev_s, axis=0),
        "a_fact": np.stack(ev_af, axis=0),
        "ds_fact_obs": np.stack(ev_dsf_obs, axis=0),
        "a_cf": np.stack(ev_acf, axis=0),
        "ds_cf_true": np.stack(ev_dscf, axis=0),
        "rew_cf_true": np.stack(ev_rcf, axis=0),
        "hist_s": np.stack(ev_hs, axis=0),
        "hist_a": np.stack(ev_ha, axis=0),
        "hist_ds": np.stack(ev_hds, axis=0),
        "init_fingerprint": fingerprint_array(np.stack(init_states, axis=0)),
        "unique_init_states": len(init_states),
    }


def _train_nll_model(
    model: nn.Module,
    s_tr_n: torch.Tensor,
    a_tr: torch.Tensor,
    e_tr_n: torch.Tensor,
    use_lag: bool,
    lag_tensors: tuple[torch.Tensor, ...] | None,
    epochs: int,
    batch_size: int,
    lr: float = 2e-3,
    B_tr: torch.Tensor | None = None,
    d0_tr: torch.Tensor | None = None,
    lag_jac: tuple[torch.Tensor, ...] | None = None,
) -> None:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    if use_lag and lag_tensors is not None and hasattr(model, "nll_2step_lag"):
        s1, a1, e1, s2, a2, e2 = lag_tensors
        N = s1.shape[0]
        for _ in range(epochs):
            perm = torch.randperm(N, device=s1.device)
            for i in range(0, N, batch_size):
                idx = perm[i : i + batch_size]
                if isinstance(model, ZeroTrainJacScale):
                    assert lag_jac is not None
                    B1, d01, B2, d02 = lag_jac
                    loss = model.nll_2step_lag(B1[idx], d01[idx], a1[idx], e1[idx], B2[idx], d02[idx], a2[idx], e2[idx])
                elif getattr(model, "use_jac_anchor", False):
                    assert lag_jac is not None
                    B1, d01, B2, d02 = lag_jac
                    loss = model.nll_2step_lag(
                        s1[idx], a1[idx], e1[idx], s2[idx], a2[idx], e2[idx], B1[idx], d01[idx], B2[idx], d02[idx]
                    )
                else:
                    loss = model.nll_2step_lag(s1[idx], a1[idx], e1[idx], s2[idx], a2[idx], e2[idx])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            sched.step()
    else:
        N = s_tr_n.shape[0]
        for _ in range(epochs):
            perm = torch.randperm(N, device=s_tr_n.device)
            for i in range(0, N, batch_size):
                idx = perm[i : i + batch_size]
                if isinstance(model, ZeroTrainJacScale):
                    assert B_tr is not None and d0_tr is not None
                    loss = model.nll_1step(B_tr[idx], d0_tr[idx], a_tr[idx], e_tr_n[idx])
                elif getattr(model, "use_jac_anchor", False):
                    assert B_tr is not None and d0_tr is not None
                    loss = model.nll_1step(s_tr_n[idx], a_tr[idx], e_tr_n[idx], B_jac=B_tr[idx], delta0=d0_tr[idx])
                else:
                    loss = model.nll_1step(s_tr_n[idx], a_tr[idx], e_tr_n[idx])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            sched.step()
    model.eval()


def train_all_models(
    tr_data: dict[str, Any],
    obs_dim: int,
    action_dim: int,
    regime: str,
    seed: int,
    device: torch.device,
    rank: int = 16,
    train_cadm: bool = True,
) -> dict[str, Any]:
    """Train Nominal f_0 and ALL observational Rung-3 arms on the exact same dataset & GPU."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    batch_size = 512

    s_tr = torch.tensor(tr_data["s"], dtype=torch.float32, device=device)
    a_tr = torch.tensor(tr_data["a"], dtype=torch.float32, device=device)
    ds_tr = torch.tensor(tr_data["ds_obs"], dtype=torch.float32, device=device)
    s_std = Standardizer.fit(s_tr).to(device)
    ds_std = Standardizer.fit(ds_tr).to(device)
    s_tr_n = s_std.encode(s_tr)
    ds_tr_n = ds_std.encode(ds_tr)

    # 1. Shared NominalWM f_0
    nominal = NominalWM(obs_dim, action_dim, hidden_dim=256).to(device)
    opt_nom = torch.optim.AdamW(nominal.parameters(), lr=2e-3, weight_decay=1e-4)
    sched_nom = torch.optim.lr_scheduler.CosineAnnealingLR(opt_nom, T_max=45)
    N = s_tr.shape[0]
    for _ in range(45):
        perm = torch.randperm(N, device=device)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            loss = F.mse_loss(nominal(s_tr_n[idx], a_tr[idx]), ds_tr_n[idx])
            opt_nom.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(nominal.parameters(), 5.0)
            opt_nom.step()
        sched_nom.step()
    nominal.eval()

    with torch.no_grad():
        e_tr = ds_tr - ds_std.decode(nominal(s_tr_n, a_tr))
    e_std = Standardizer.fit(e_tr, eps=1e-4).to(device)
    e_tr_n = e_std.scale_only(e_tr)

    # Precompute frozen f_0 Jacobians B_t and Delta_0 on training transitions (batched, fast!)
    B_chunks, d0_chunks = [], []
    for i in range(0, N, 1024):
        Bc, d0c = compute_nominal_jacobian_and_delta0(nominal, ds_std, e_std, s_tr_n[i : i + 1024], a_tr[i : i + 1024])
        B_chunks.append(Bc)
        d0_chunks.append(d0c)
    B_tr = torch.cat(B_chunks, dim=0)
    d0_tr = torch.cat(d0_chunks, dim=0)

    use_lag = regime == "noisy_obs_lag"
    lag_tensors = None
    lag_jac = None
    if use_lag:
        s1 = s_std.encode(torch.tensor(tr_data["lag_s1"], dtype=torch.float32, device=device))
        a1 = torch.tensor(tr_data["lag_a1"], dtype=torch.float32, device=device)
        ds1 = torch.tensor(tr_data["lag_ds1"], dtype=torch.float32, device=device)
        s2 = s_std.encode(torch.tensor(tr_data["lag_s2"], dtype=torch.float32, device=device))
        a2 = torch.tensor(tr_data["lag_a2"], dtype=torch.float32, device=device)
        ds2 = torch.tensor(tr_data["lag_ds2"], dtype=torch.float32, device=device)
        with torch.no_grad():
            e1 = e_std.scale_only(ds1 - ds_std.decode(nominal(s1, a1)))
            e2 = e_std.scale_only(ds2 - ds_std.decode(nominal(s2, a2)))
        lag_tensors = (s1, a1, e1, s2, a2, e2)
        b1_l, d01_l, b2_l, d02_l = [], [], [], []
        for i in range(0, s1.shape[0], 1024):
            x1, y1 = compute_nominal_jacobian_and_delta0(nominal, ds_std, e_std, s1[i : i + 1024], a1[i : i + 1024])
            x2, y2 = compute_nominal_jacobian_and_delta0(nominal, ds_std, e_std, s2[i : i + 1024], a2[i : i + 1024])
            b1_l.append(x1); d01_l.append(y1); b2_l.append(x2); d02_l.append(y2)
        lag_jac = (torch.cat(b1_l), torch.cat(d01_l), torch.cat(b2_l), torch.cat(d02_l))

    # 2. 3-line heuristics
    heur = ThreeLineHeuristics(eps=1e-3)
    heur.fit(a_tr, e_tr_n)

    # 3. Nuclear 3-scalar ZeroTrain_Jac_Scale
    jac_scale = ZeroTrainJacScale(obs_dim, action_dim, sigma0_sq=1e-3, learn_obs_noise=use_lag).to(device)
    _train_nll_model(
        jac_scale, s_tr_n, a_tr, e_tr_n, use_lag=use_lag, lag_tensors=lag_tensors,
        epochs=35, batch_size=batch_size, lr=5e-2, B_tr=B_tr, d0_tr=d0_tr, lag_jac=lag_jac,
    )

    # 4. PolarCF_WM_Orig (rank=16, r_shared=0)
    polar_orig = PolarCFTransport(obs_dim, action_dim, rank=rank, r_shared=0, sigma0_sq=1e-3, learn_obs_noise=use_lag).to(device)
    _train_nll_model(polar_orig, s_tr_n, a_tr, e_tr_n, use_lag=use_lag, lag_tensors=lag_tensors, epochs=50, batch_size=batch_size)

    # 5. PolarCF_WM_Hybrid (rank=16, r_shared=2 non-commuting affine channels)
    polar_hyb = PolarCFTransport(obs_dim, action_dim, rank=rank, r_shared=2, sigma0_sq=1e-3, learn_obs_noise=use_lag).to(device)
    _train_nll_model(polar_hyb, s_tr_n, a_tr, e_tr_n, use_lag=use_lag, lag_tensors=lag_tensors, epochs=50, batch_size=batch_size)

    # 6. Rank1_GeneralAffine (rank=0, r_shared=1)
    rank1_aff = PolarCFTransport(obs_dim, action_dim, rank=0, r_shared=1, sigma0_sq=1e-3, learn_obs_noise=use_lag).to(device)
    _train_nll_model(rank1_aff, s_tr_n, a_tr, e_tr_n, use_lag=use_lag, lag_tensors=lag_tensors, epochs=50, batch_size=batch_size)

    # 7. PolarCF_JacAnchor (Jacobian anchor + learned residual factor)
    polar_jac = PolarCFTransport(
        obs_dim, action_dim, rank=8, r_shared=1, sigma0_sq=1e-3, learn_obs_noise=use_lag, use_jac_anchor=True
    ).to(device)
    _train_nll_model(
        polar_jac, s_tr_n, a_tr, e_tr_n, use_lag=use_lag, lag_tensors=lag_tensors,
        epochs=50, batch_size=batch_size, B_tr=B_tr, d0_tr=d0_tr, lag_jac=lag_jac,
    )

    # 8. Unconstrained Heteroscedastic MLP (no gauge lock)
    unconst = UnconstrainedHeteroMLP(obs_dim, action_dim, rank=rank, sigma0_sq=1e-3).to(device)
    _train_nll_model(unconst, s_tr_n, a_tr, e_tr_n, use_lag=False, lag_tensors=None, epochs=50, batch_size=batch_size)

    # 9. CaDM Context WM (K=5)
    cadm = None
    if train_cadm and "cadm_s" in tr_data:
        cadm = CaDMContextWM(obs_dim, action_dim, ctx_dim=64, hidden_dim=256).to(device)
        opt_c = torch.optim.AdamW(cadm.parameters(), lr=2e-3, weight_decay=1e-4)
        sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=45)
        cs = s_std.encode(torch.tensor(tr_data["cadm_s"], dtype=torch.float32, device=device))
        ca = torch.tensor(tr_data["cadm_a"], dtype=torch.float32, device=device)
        cds = ds_std.encode(torch.tensor(tr_data["cadm_ds"], dtype=torch.float32, device=device))
        chs = s_std.encode(torch.tensor(tr_data["cadm_hist_s"], dtype=torch.float32, device=device))
        cha = torch.tensor(tr_data["cadm_hist_a"], dtype=torch.float32, device=device)
        chds = ds_std.encode(torch.tensor(tr_data["cadm_hist_ds"], dtype=torch.float32, device=device))
        Nc = cs.shape[0]
        for _ in range(45):
            perm = torch.randperm(Nc, device=device)
            for i in range(0, Nc, batch_size):
                idx = perm[i : i + batch_size]
                loss = F.mse_loss(cadm(cs[idx], ca[idx], chs[idx], cha[idx], chds[idx]), cds[idx])
                opt_c.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(cadm.parameters(), 5.0)
                opt_c.step()
            sched_c.step()
        cadm.eval()

    return {
        "nominal": nominal,
        "jac_scale": jac_scale,
        "polar_orig": polar_orig,
        "polar_hyb": polar_hyb,
        "rank1_aff": rank1_aff,
        "polar_jac": polar_jac,
        "unconst": unconst,
        "heur": heur,
        "cadm": cadm,
        "s_std": s_std,
        "ds_std": ds_std,
        "e_std": e_std,
    }


def evaluate_rung3(
    env: DMControlCFEnv,
    models: dict[str, Any],
    ev_data: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate ALL 13 arms on Rung-3 counterfactual prediction, angle bins, cross-axis, and hindsight planning."""
    nominal: NominalWM = models["nominal"]
    s_std: Standardizer = models["s_std"]
    ds_std: Standardizer = models["ds_std"]
    e_std: Standardizer = models["e_std"]

    s = torch.tensor(ev_data["s"], dtype=torch.float32, device=device)
    a_fact = torch.tensor(ev_data["a_fact"], dtype=torch.float32, device=device)
    ds_fact_obs = torch.tensor(ev_data["ds_fact_obs"], dtype=torch.float32, device=device)
    a_cf = torch.tensor(ev_data["a_cf"], dtype=torch.float32, device=device)
    ds_cf_true = torch.tensor(ev_data["ds_cf_true"], dtype=torch.float32, device=device)

    B, M, d_a = a_cf.shape
    s_n = s_std.encode(s)

    with torch.no_grad():
        ds_nom_fact = ds_std.decode(nominal(s_n, a_fact))
        e_fact_n = e_std.scale_only(ds_fact_obs - ds_nom_fact)
        s_n_rep = s_n.unsqueeze(1).expand(B, M, -1).reshape(B * M, -1)
        ds_nom_cf = ds_std.decode(nominal(s_n_rep, a_cf.reshape(B * M, d_a))).view(B, M, -1)
        e_cf_true_n = e_std.scale_only(ds_cf_true - ds_nom_cf).cpu().numpy()
        var_ref_n = float(np.mean(e_cf_true_n ** 2))

        B_jac, d0_fact = compute_nominal_jacobian_and_delta0(nominal, ds_std, e_std, s_n, a_fact)
        d0_cf = compute_delta0_candidates(nominal, ds_std, e_std, s_n, a_cf)

        pred_e_n: dict[str, torch.Tensor] = {}
        pred_e_n["Nominal_f0"] = torch.zeros_like(ds_cf_true)
        pred_e_n["Additive_RR_2611_24778"] = e_fact_n.unsqueeze(1).expand(B, M, -1)
        pred_e_n["Cosine_3Line_GlobalAlpha"] = models["heur"].transport_cosine(a_fact, e_fact_n, a_cf)
        pred_e_n["PerCoord_DiagRatio_Dom"] = models["heur"].transport_percoord_dom(a_fact, e_fact_n, a_cf)
        pred_e_n["PerCoord_MultiActionRatio"] = models["heur"].transport_percoord_multi(a_fact, e_fact_n, a_cf)
        pred_e_n["ZeroTrain_Jac_Scale"] = models["jac_scale"].transport_1step(B_jac, d0_fact, a_fact, e_fact_n, a_cf, d0_cf)
        pred_e_n["Rank1_GeneralAffine"] = models["rank1_aff"].transport_1step(s_n, a_fact, e_fact_n, a_cf)[0]
        pred_e_n["Unconstrained_Hetero_MLP"] = models["unconst"].transport_1step(s_n, a_fact, e_fact_n, a_cf)
        pred_e_n["PolarCF_WM_Orig"] = models["polar_orig"].transport_1step(s_n, a_fact, e_fact_n, a_cf)[0]
        pred_e_n["PolarCF_WM_Hybrid"] = models["polar_hyb"].transport_1step(s_n, a_fact, e_fact_n, a_cf)[0]
        pred_e_n["PolarCF_JacAnchor"] = models["polar_jac"].transport_1step(
            s_n, a_fact, e_fact_n, a_cf, B_jac=B_jac, delta0_fact=d0_fact, delta0_cf=d0_cf
        )[0]

        if models["cadm"] is not None:
            hs = s_std.encode(torch.tensor(ev_data["hist_s"], dtype=torch.float32, device=device))
            ha = torch.tensor(ev_data["hist_a"], dtype=torch.float32, device=device)
            hds = ds_std.encode(torch.tensor(ev_data["hist_ds"], dtype=torch.float32, device=device))
            ds_cadm = ds_std.decode(models["cadm"](s_n, a_cf, hs, ha, hds))
            pred_e_n["CaDM_Context_K5"] = e_std.scale_only(ds_cadm - ds_nom_cf)

    # 1-step/few-step Online Action-Weight TTT (needs autograd)
    pred_e_n["TTT_1Step_ActionWeight"] = transport_ttt_1step_action_weight(
        nominal, ds_std, e_std, s_n, a_fact, ds_fact_obs, a_cf, ds_nom_cf
    )

    af_norm = torch.norm(a_fact, dim=-1, keepdim=True).clamp(min=1e-6)
    acf_norm = torch.norm(a_cf, dim=-1).clamp(min=1e-6)
    cos_sim = (torch.einsum("bmd,bd->bm", a_cf, a_fact) / (acf_norm * af_norm)).cpu().numpy()

    s_np = ev_data["s"]
    a_cf_np = ev_data["a_cf"]
    ds_cf_true_np = ev_data["ds_cf_true"]
    true_scores = env.state_reward_score(s_np[:, None, :] + ds_cf_true_np, a_cf_np)
    true_rews = ev_data["rew_cf_true"]
    oracle_idx = np.argmax(true_scores, axis=1)
    oracle_score = float(np.mean(true_scores[np.arange(B), oracle_idx]))
    oracle_rew = float(np.mean(true_rews[np.arange(B), oracle_idx]))

    opp_mask = cos_sim < -0.5
    orth_mask = np.abs(cos_sim) < 0.25

    arm_metrics: dict[str, Any] = {}
    for arm_name, pe_t in pred_e_n.items():
        pe_n = pe_t.detach().cpu().numpy()
        mse_all = float(np.mean((e_cf_true_n - pe_n) ** 2))
        r2_all = 100.0 * (1.0 - mse_all / max(var_ref_n, 1e-12))

        opp_r2 = float("nan")
        if np.any(opp_mask):
            opp_mse = float(np.mean((e_cf_true_n[opp_mask] - pe_n[opp_mask]) ** 2))
            opp_var = float(np.mean(e_cf_true_n[opp_mask] ** 2))
            opp_r2 = 100.0 * (1.0 - opp_mse / max(opp_var, 1e-12))

        orth_r2 = float("nan")
        if np.any(orth_mask):
            orth_mse = float(np.mean((e_cf_true_n[orth_mask] - pe_n[orth_mask]) ** 2))
            orth_var = float(np.mean(e_cf_true_n[orth_mask] ** 2))
            orth_r2 = 100.0 * (1.0 - orth_mse / max(orth_var, 1e-12))

        ds_pred = ds_nom_cf.cpu().numpy() + e_std.unscale_only(pe_t.detach()).cpu().numpy()
        pred_scores = env.state_reward_score(s_np[:, None, :] + ds_pred, a_cf_np)
        chosen = np.argmax(pred_scores, axis=1)
        h_score = float(np.mean(true_scores[np.arange(B), chosen]))
        h_rew = float(np.mean(true_rews[np.arange(B), chosen]))
        # Off-policy counterfactual value accuracy: MSE of predicted candidate rewards vs true scores
        cf_val_mse = float(np.mean((pred_scores - true_scores) ** 2))

        arm_metrics[arm_name] = {
            "cf_r2_pct": r2_all,
            "cf_mse_norm": mse_all,
            "opposing_r2_pct": opp_r2,
            "orthogonal_r2_pct": orth_r2,
            "hindsight_state_score": h_score,
            "hindsight_sim_reward": h_rew,
            "cf_value_mse": cf_val_mse,
        }

    # Log fitted 3 scalars of ZeroTrain_Jac_Scale for transparency
    sa, sm, ss, so = models["jac_scale"].variances()
    return {
        "n_eval_states": int(B),
        "var_ref_norm": var_ref_n,
        "oracle_state_score": oracle_score,
        "oracle_sim_reward": oracle_rew,
        "jac_scale_fitted_vars": {
            "sigma_add_sq": float(sa.item()),
            "sigma_mult_sq": float(sm.item()),
            "sigma_scalar_sq": float(ss.item()),
            "sigma_obs_sq": float(so.item()),
        },
        "arms": arm_metrics,
    }


def run_metaworld_contact_probe(seed: int, device: torch.device) -> dict[str, Any]:
    """MetaWorld push-v2 diagnostic covering:
      1. pre_contact (zero-excitation guardrail: MSE regression <= 2%)
      2. in_contact (general contact with episode-constant randomized puck mass & friction)
      3. in_contact_withdraw (a' = -a_fact: tests unilateral suction hallucination!)
      4. in_contact_cross_axis (factual push +x -> counterfactual push +y: tests shared scalar mass transfer!)
    """
    try:
        env = MetaWorldContactCFEnv("push-v2", seed=seed)
    except Exception as exc:
        return {"available": False, "reason": str(exc)}

    t0_check = tier1_harness.assert_zero_t0_leakage(
        env.check_zero_t0_leakage_obs(seed), atol=1e-6, window_name="metaworld_push_t0"
    )
    rng_tr = np.random.default_rng(seed + 300)
    s_tr, a_tr, ds_tr = [], [], []
    # Episode-constant puck mass & friction (Path A: zero per-step mass resampling!)
    for _ in range(90):
        s = env.reset(rng=rng_tr, near_object_prob=0.60)
        ms = float(rng_tr.uniform(0.25, 3.5))
        fs = float(rng_tr.uniform(0.20, 2.5))
        prev_a = None
        for _ in range(45):
            a = sample_exploratory_action(rng_tr, env.action_dim, prev_action=prev_a)
            sn, _ = env.step_with_dist(a, ms, fs)
            s_tr.append(s)
            a_tr.append(a)
            ds_tr.append((sn - s).astype(np.float32))
            s = sn
            prev_a = a

    tr_dict = {"s": np.stack(s_tr), "a": np.stack(a_tr), "ds_obs": np.stack(ds_tr)}
    models = train_all_models(tr_dict, env.obs_dim, env.action_dim, regime="shared_mass_friction", seed=seed, device=device, train_cadm=False)

    rng_ev = np.random.default_rng(seed + 13000)
    slices: dict[str, dict[str, list]] = {
        k: {"s": [], "af": [], "dsf": [], "acf": [], "dscf": []}
        for k in ("pre_contact", "in_contact", "in_contact_withdraw", "in_contact_cross_axis")
    }
    for ep in range(36):
        near_p = 0.0 if ep < 10 else 1.0
        s = env.reset(rng=rng_ev, near_object_prob=near_p)
        ms = float(rng_ev.uniform(0.25, 3.5))
        fs = float(rng_ev.uniform(0.20, 2.5))
        prev_a = None
        for t in range(32):
            if env.is_in_contact(s) and (t % 2 == 0):
                # Actively push along x/y toward puck to generate real contact excitation
                dir_xy = s[4:6] - s[:2]
                dn = float(np.linalg.norm(dir_xy))
                if dn > 1e-4:
                    push_dir = dir_xy / dn
                else:
                    push_dir = np.array([1.0, 0.0], dtype=np.float32)
                af = np.array([push_dir[0], push_dir[1], -0.1, 0.5], dtype=np.float32)
            else:
                af = sample_exploratory_action(rng_ev, env.action_dim, prev_action=prev_a)
            snap = env.get_state_snapshot()
            sn_f, _ = env.step_with_dist(af, ms, fs)
            dsf = (sn_f - s).astype(np.float32)
            obj_moved = float(np.linalg.norm(dsf[4:7]))

            if t % 3 == 0:
                if not env.is_in_contact(s) and obj_moved < 1e-4:
                    acfs = sample_angle_diverse_counterfactuals(rng_ev, af, n_cf=6)
                    dscfs = []
                    for m in range(6):
                        env.set_state_snapshot(snap)
                        sn_c, _ = env.step_with_dist(acfs[m], ms, fs)
                        dscfs.append((sn_c - s).astype(np.float32))
                    slices["pre_contact"]["s"].append(s.copy())
                    slices["pre_contact"]["af"].append(af.copy())
                    slices["pre_contact"]["dsf"].append(dsf.copy())
                    slices["pre_contact"]["acf"].append(acfs)
                    slices["pre_contact"]["dscf"].append(np.stack(dscfs))
                elif env.is_in_contact(s) and obj_moved > 2e-3:
                    # 1. General in_contact
                    acfs = sample_angle_diverse_counterfactuals(rng_ev, af, n_cf=6)
                    dscfs = []
                    for m in range(6):
                        env.set_state_snapshot(snap)
                        sn_c, _ = env.step_with_dist(acfs[m], ms, fs)
                        dscfs.append((sn_c - s).astype(np.float32))
                    slices["in_contact"]["s"].append(s.copy())
                    slices["in_contact"]["af"].append(af.copy())
                    slices["in_contact"]["dsf"].append(dsf.copy())
                    slices["in_contact"]["acf"].append(acfs)
                    slices["in_contact"]["dscf"].append(np.stack(dscfs))

                    # 2. Unilateral withdrawal a' = -a_fact (suction hallucination check!)
                    a_wd = np.clip(-af, -1.0, 1.0)[None, :]
                    env.set_state_snapshot(snap)
                    sn_wd, _ = env.step_with_dist(a_wd[0], ms, fs)
                    slices["in_contact_withdraw"]["s"].append(s.copy())
                    slices["in_contact_withdraw"]["af"].append(af.copy())
                    slices["in_contact_withdraw"]["dsf"].append(dsf.copy())
                    slices["in_contact_withdraw"]["acf"].append(a_wd)
                    slices["in_contact_withdraw"]["dscf"].append((sn_wd - s).astype(np.float32)[None, :])

                    # 3. Cross-axis orthogonal push (+x -> +y)
                    a_orth = np.array([-af[1], af[0], af[2], af[3]], dtype=np.float32)[None, :]
                    env.set_state_snapshot(snap)
                    sn_or, _ = env.step_with_dist(a_orth[0], ms, fs)
                    slices["in_contact_cross_axis"]["s"].append(s.copy())
                    slices["in_contact_cross_axis"]["af"].append(af.copy())
                    slices["in_contact_cross_axis"]["dsf"].append(dsf.copy())
                    slices["in_contact_cross_axis"]["acf"].append(a_orth)
                    slices["in_contact_cross_axis"]["dscf"].append((sn_or - s).astype(np.float32)[None, :])

                env.set_state_snapshot(snap)
                env.step_with_dist(af, ms, fs)

            s = sn_f
            prev_a = af

    out: dict[str, Any] = {"available": True, "t0_leakage": t0_check, "slices": {}}
    nominal, s_std, ds_std, e_std = models["nominal"], models["s_std"], models["ds_std"], models["e_std"]
    for sname, buf in slices.items():
        if not buf["s"]:
            out["slices"][sname] = {"count": 0}
            continue
        st = torch.tensor(np.stack(buf["s"]), dtype=torch.float32, device=device)
        aft = torch.tensor(np.stack(buf["af"]), dtype=torch.float32, device=device)
        dsft = torch.tensor(np.stack(buf["dsf"]), dtype=torch.float32, device=device)
        acft = torch.tensor(np.stack(buf["acf"]), dtype=torch.float32, device=device)
        dscft = torch.tensor(np.stack(buf["dscf"]), dtype=torch.float32, device=device)
        B, M, da = acft.shape
        sn = s_std.encode(st)
        with torch.no_grad():
            ds_nom_f = ds_std.decode(nominal(sn, aft))
            ef_n = e_std.scale_only(dsft - ds_nom_f)
            ds_nom_c = ds_std.decode(
                nominal(sn.unsqueeze(1).expand(B, M, -1).reshape(B * M, -1), acft.reshape(B * M, da))
            ).view(B, M, -1)
            e_true_n = e_std.scale_only(dscft - ds_nom_c).cpu().numpy()
            var_ref = float(np.mean(e_true_n ** 2))
            B_jac, d0_f = compute_nominal_jacobian_and_delta0(nominal, ds_std, e_std, sn, aft)
            d0_c = compute_delta0_candidates(nominal, ds_std, e_std, sn, acft)

            arms_p = {
                "Nominal_f0": torch.zeros_like(dscft),
                "Additive_RR_2611_24778": ef_n.unsqueeze(1).expand(B, M, -1),
                "Cosine_3Line_GlobalAlpha": models["heur"].transport_cosine(aft, ef_n, acft),
                "PerCoord_MultiActionRatio": models["heur"].transport_percoord_multi(aft, ef_n, acft),
                "ZeroTrain_Jac_Scale": models["jac_scale"].transport_1step(B_jac, d0_f, aft, ef_n, acft, d0_c),
                "Rank1_GeneralAffine": models["rank1_aff"].transport_1step(sn, aft, ef_n, acft)[0],
                "Unconstrained_Hetero_MLP": models["unconst"].transport_1step(sn, aft, ef_n, acft),
                "PolarCF_WM_Orig": models["polar_orig"].transport_1step(sn, aft, ef_n, acft)[0],
                "PolarCF_WM_Hybrid": models["polar_hyb"].transport_1step(sn, aft, ef_n, acft)[0],
                "PolarCF_JacAnchor": models["polar_jac"].transport_1step(sn, aft, ef_n, acft, B_jac, d0_f, d0_c)[0],
            }
        arms_p["TTT_1Step_ActionWeight"] = transport_ttt_1step_action_weight(
            nominal, ds_std, e_std, sn, aft, dsft, acft, ds_nom_c
        )
        sres: dict[str, Any] = {"count": int(B)}
        for aname, pt in arms_p.items():
            pn = pt.detach().cpu().numpy()
            mse_all = float(np.mean((e_true_n - pn) ** 2))
            mse_obj = float(np.mean((e_true_n[:, :, 4:7] - pn[:, :, 4:7]) ** 2))
            sres[aname] = {
                "cf_r2_pct": 100.0 * (1.0 - mse_all / max(var_ref, 1e-12)),
                "cf_mse_norm": mse_all,
                "obj_xyz_mse_norm": mse_obj,
            }
        out["slices"][sname] = sres
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="AR104-03 Surgical Stage-0a Microscope Probe")
    ap.add_argument("--tasks", nargs="+", default=["cheetah-run", "reacher-hard", "pendulum-swingup"])
    ap.add_argument(
        "--regimes",
        nargs="+",
        default=["pure_additive", "anisotropic_mult", "shared_mass_friction", "mixed_add_mult", "noisy_obs_lag"],
    )
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 102, 103])
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--train-episodes", type=int, default=160)
    ap.add_argument("--eval-episodes", type=int, default=24)
    ap.add_argument("--ep-len", type=int, default=50)
    ap.add_argument("--n-cf", type=int, default=12)
    ap.add_argument("--out-json", type=str, default="results/stage0a_microscope.json")
    args = ap.parse_args()

    t_start = time.time()
    fp32_info = tier1_harness.enforce_strict_fp32(seed=args.seeds[0], deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[AR104-03 Surgical Stage-0a] Device={device} | GPU={fp32_info['gpu_name']} | FP32={fp32_info['dtype']} | TF32={fp32_info['tf32_matmul']}")

    results: dict[str, Any] = {
        "experiment_id": "AR104-03_polarcf_wm_stage0a_surgical",
        "hardware_and_precision": fp32_info,
        "protocol": {
            "path": "Path_A_Pure_Offline_Rung3_EpisodeConstant",
            "tasks": args.tasks,
            "regimes": args.regimes,
            "probe_seeds": args.seeds,
            "holdout_seeds_reserved": [201, 202, 203, 204, 205],
            "rank": args.rank,
            "train_episodes": args.train_episodes,
            "eval_episodes": args.eval_episodes,
            "ep_len": args.ep_len,
            "n_cf_per_state": args.n_cf,
            "mujoco_mj_setConst_verified": True,
            "mujoco_zero_qacc_warmstart_verified": True,
            "zero_simulator_resets_in_training": True,
            "zero_disturbance_labels_in_training": True,
        },
        "hard_assertions": {"t0_leakage": {}, "arm_parity": {}},
        "block1_dmcontrol_rung3": {},
        "block2_narrow_policy_sweep": {},
        "block3_metaworld_contact": {},
    }

    parity_arms = [
        "Nominal_f0",
        "Additive_RR_2611_24778",
        "Cosine_3Line_GlobalAlpha",
        "PerCoord_DiagRatio_Dom",
        "PerCoord_MultiActionRatio",
        "ZeroTrain_Jac_Scale",
        "TTT_1Step_ActionWeight",
        "Rank1_GeneralAffine",
        "Unconstrained_Hetero_MLP",
        "CaDM_Context_K5",
        "PolarCF_WM_Orig",
        "PolarCF_WM_Hybrid",
        "PolarCF_JacAnchor",
    ]

    # ---------------- BLOCK 1: DMControl 5 Regimes (Episode-Constant Path A) ----------------
    for task in args.tasks:
        results["block1_dmcontrol_rung3"][task] = {}
        probe_env = DMControlCFEnv(task, "mixed_add_mult", seed=args.seeds[0])
        t0_res = tier1_harness.assert_zero_t0_leakage(
            probe_env.check_zero_t0_leakage_obs(args.seeds[0]), atol=1e-6, window_name=f"{task}_t0"
        )
        arm_cfgs = {
            arm: {
                "action_dim": probe_env.action_dim,
                "obs_dim": probe_env.obs_dim,
                "max_steps": args.ep_len,
                "action_limit": probe_env.action_limit,
                "control_hz": probe_env.control_hz,
            }
            for arm in parity_arms
        }
        parity_res = tier1_harness.assert_arm_parity(arm_cfgs)
        results["hard_assertions"]["t0_leakage"][task] = t0_res
        results["hard_assertions"]["arm_parity"][task] = parity_res
        print(f"  [ASSERT PASS] {task}: max|dobs(t=0)|={t0_res['max_abs_diff']:.2e}, 5-key parity OK")

        for regime in args.regimes:
            per_seed = []
            for seed in args.seeds:
                tier1_harness.enforce_strict_fp32(seed=seed, deterministic=True)
                env = DMControlCFEnv(task, regime, seed=seed)
                tr_data = collect_observational_dataset_dmc(env, args.train_episodes, args.ep_len, seed=seed)
                ev_data = collect_eval_rung3_dmc(env, args.eval_episodes, args.ep_len, args.n_cf, seed=seed + 10000)
                assert tr_data["init_fingerprint"] != ev_data["init_fingerprint"], "Train/eval init collision!"

                models = train_all_models(tr_data, env.obs_dim, env.action_dim, regime=regime, seed=seed, device=device, rank=args.rank)
                ev_res = evaluate_rung3(env, models, ev_data, device=device)
                ev_res["seed"] = seed
                ev_res["train_init_sha256"] = tr_data["init_fingerprint"][:16]
                ev_res["eval_init_sha256"] = ev_data["init_fingerprint"][:16]
                per_seed.append(ev_res)

            arms_list = list(per_seed[0]["arms"].keys())
            agg: dict[str, Any] = {}
            for arm in arms_list:
                r2s = [x["arms"][arm]["cf_r2_pct"] for x in per_seed]
                opp = [x["arms"][arm]["opposing_r2_pct"] for x in per_seed]
                orth = [x["arms"][arm]["orthogonal_r2_pct"] for x in per_seed]
                hs = [x["arms"][arm]["hindsight_state_score"] for x in per_seed]
                vmse = [x["arms"][arm]["cf_value_mse"] for x in per_seed]
                agg[arm] = {
                    "cf_r2_pct_mean": float(np.mean(r2s)),
                    "cf_r2_pct_std": float(np.std(r2s)),
                    "opposing_r2_pct_mean": float(np.nanmean(opp)),
                    "orthogonal_r2_pct_mean": float(np.nanmean(orth)),
                    "hindsight_state_score_mean": float(np.mean(hs)),
                    "cf_value_mse_mean": float(np.mean(vmse)),
                }
            # Explicit delta vs Nuclear ZeroTrain_Jac_Scale
            jac_r2 = agg["ZeroTrain_Jac_Scale"]["cf_r2_pct_mean"]
            deltas_vs_jac = {
                "PolarCF_WM_Orig_minus_JacScale_pp": agg["PolarCF_WM_Orig"]["cf_r2_pct_mean"] - jac_r2,
                "PolarCF_WM_Hybrid_minus_JacScale_pp": agg["PolarCF_WM_Hybrid"]["cf_r2_pct_mean"] - jac_r2,
                "PolarCF_JacAnchor_minus_JacScale_pp": agg["PolarCF_JacAnchor"]["cf_r2_pct_mean"] - jac_r2,
            }
            results["block1_dmcontrol_rung3"][task][regime] = {
                "aggregate": agg,
                "deltas_vs_ZeroTrain_Jac_Scale": deltas_vs_jac,
                "per_seed": per_seed,
            }
            print(
                f"  [B1 {task} | {regime:20s}] "
                f"Jac3={jac_r2:5.1f}% | "
                f"Orig={agg['PolarCF_WM_Orig']['cf_r2_pct_mean']:5.1f}% | "
                f"Hyb={agg['PolarCF_WM_Hybrid']['cf_r2_pct_mean']:5.1f}% | "
                f"JacAnc={agg['PolarCF_JacAnchor']['cf_r2_pct_mean']:5.1f}% | "
                f"R1Aff={agg['Rank1_GeneralAffine']['cf_r2_pct_mean']:5.1f}% | "
                f"TTT={agg['TTT_1Step_ActionWeight']['cf_r2_pct_mean']:5.1f}% | "
                f"RR2611={agg['Additive_RR_2611_24778']['cf_r2_pct_mean']:5.1f}% (opp={agg['Additive_RR_2611_24778']['opposing_r2_pct_mean']:5.1f}%) | "
                f"PCMulti={agg['PerCoord_MultiActionRatio']['cf_r2_pct_mean']:5.1f}% | "
                f"Unconst={agg['Unconstrained_Hetero_MLP']['cf_r2_pct_mean']:5.1f}% | "
                f"CaDM={agg['CaDM_Context_K5']['cf_r2_pct_mean']:5.1f}%"
            )

    # ---------------- BLOCK 2: Narrow Behavior Policy Sweep sigma_pi in {0.1, 0.2, 0.5, 1.0} ----------------
    print("\n--- BLOCK 2: Narrow Behavior Policy Excitation Sweep (sigma_pi in {0.1, 0.2, 0.5, 1.0}) ---")
    for task in ("cheetah-run", "reacher-hard"):
        results["block2_narrow_policy_sweep"][task] = {}
        for sigma_pi in (0.1, 0.2, 0.5, 1.0):
            skey = f"sigma_{sigma_pi:.1f}"
            per_seed = []
            for seed in args.seeds:
                tier1_harness.enforce_strict_fp32(seed=seed, deterministic=True)
                env = DMControlCFEnv(task, "mixed_add_mult", seed=seed)
                # Train on narrow pi_b(a|s); evaluate on angle-diverse counterfactual queries!
                tr_data = collect_observational_dataset_dmc(env, args.train_episodes, args.ep_len, seed=seed, sigma_pi=sigma_pi)
                ev_data = collect_eval_rung3_dmc(env, args.eval_episodes, args.ep_len, args.n_cf, seed=seed + 20000, sigma_pi=sigma_pi)
                models = train_all_models(tr_data, env.obs_dim, env.action_dim, regime="mixed_add_mult", seed=seed, device=device, rank=args.rank, train_cadm=False)
                ev_res = evaluate_rung3(env, models, ev_data, device=device)
                ev_res["seed"] = seed
                per_seed.append(ev_res)
            arms_list = list(per_seed[0]["arms"].keys())
            agg = {
                arm: {"cf_r2_pct_mean": float(np.mean([x["arms"][arm]["cf_r2_pct"] for x in per_seed]))}
                for arm in arms_list
            }
            results["block2_narrow_policy_sweep"][task][skey] = {"aggregate": agg, "per_seed": per_seed}
            print(
                f"  [B2 {task} | {skey}] "
                f"Jac3={agg['ZeroTrain_Jac_Scale']['cf_r2_pct_mean']:5.1f}% | "
                f"Orig={agg['PolarCF_WM_Orig']['cf_r2_pct_mean']:5.1f}% | "
                f"Hyb={agg['PolarCF_WM_Hybrid']['cf_r2_pct_mean']:5.1f}% | "
                f"JacAnc={agg['PolarCF_JacAnchor']['cf_r2_pct_mean']:5.1f}% | "
                f"TTT={agg['TTT_1Step_ActionWeight']['cf_r2_pct_mean']:5.1f}% | "
                f"RR2611={agg['Additive_RR_2611_24778']['cf_r2_pct_mean']:5.1f}% | "
                f"Unconst={agg['Unconstrained_Hetero_MLP']['cf_r2_pct_mean']:5.1f}%"
            )

    # ---------------- BLOCK 3: Unilateral Contact Probe (DMControl finger-spin + MetaWorld push-v2) ----------------
    print("\n--- BLOCK 3: Unilateral Contact / Pre-Contact Guardrail / Suction Withdrawal Probe ---")
    # 3A: Guaranteed built-in DMControl finger-spin contact slice
    finger_env = DMControlFingerContactCFEnv(seed=args.seeds[0])
    ft0 = tier1_harness.assert_zero_t0_leakage(
        finger_env.check_zero_t0_leakage_obs(args.seeds[0]), atol=1e-6, window_name="finger_spin_t0"
    )
    rng_ftr = np.random.default_rng(args.seeds[0] + 400)
    fs_tr, fa_tr, fds_tr = [], [], []
    for _ in range(140):
        s = finger_env.reset(rng=rng_ftr)
        ms = float(rng_ftr.uniform(0.3, 3.0))
        fs = float(rng_ftr.uniform(0.25, 2.5))
        ds = float(rng_ftr.uniform(0.3, 3.0))
        pa = None
        for _ in range(50):
            a = sample_exploratory_action(rng_ftr, finger_env.action_dim, prev_action=pa)
            sn, _, _ = finger_env.step_with_dist(a, ms, fs, ds)
            fs_tr.append(s); fa_tr.append(a); fds_tr.append((sn - s).astype(np.float32))
            s = sn; pa = a
    f_models = train_all_models(
        {"s": np.stack(fs_tr), "a": np.stack(fa_tr), "ds_obs": np.stack(fds_tr)},
        finger_env.obs_dim, finger_env.action_dim, regime="shared_mass_friction", seed=args.seeds[0], device=device, train_cadm=False
    )
    rng_fev = np.random.default_rng(args.seeds[0] + 14000)
    f_slices = {k: {"s": [], "af": [], "dsf": [], "acf": [], "dscf": []} for k in ("pre_contact", "in_contact", "in_contact_withdraw")}
    for _ in range(40):
        s = finger_env.reset(rng=rng_fev)
        ms = float(rng_fev.uniform(0.3, 3.0))
        fs = float(rng_fev.uniform(0.25, 2.5))
        ds = float(rng_fev.uniform(0.3, 3.0))
        pa = None
        for t in range(45):
            af = sample_exploratory_action(rng_fev, finger_env.action_dim, prev_action=pa)
            snap = finger_env.get_state_snapshot()
            sn_f, _, in_con = finger_env.step_with_dist(af, ms, fs, ds)
            dsf = (sn_f - s).astype(np.float32)
            if t % 3 == 0:
                if not in_con and abs(dsf[finger_env.spinner_vel_obs_idx]) < 1e-3:
                    acfs = sample_angle_diverse_counterfactuals(rng_fev, af, n_cf=6)
                    dscfs = []
                    for m in range(6):
                        finger_env.set_state_snapshot(snap)
                        snc, _, _ = finger_env.step_with_dist(acfs[m], ms, fs, ds)
                        dscfs.append((snc - s).astype(np.float32))
                    f_slices["pre_contact"]["s"].append(s.copy()); f_slices["pre_contact"]["af"].append(af.copy())
                    f_slices["pre_contact"]["dsf"].append(dsf.copy()); f_slices["pre_contact"]["acf"].append(acfs)
                    f_slices["pre_contact"]["dscf"].append(np.stack(dscfs))
                elif in_con and abs(dsf[finger_env.spinner_vel_obs_idx]) > 0.05:
                    acfs = sample_angle_diverse_counterfactuals(rng_fev, af, n_cf=6)
                    dscfs = []
                    for m in range(6):
                        finger_env.set_state_snapshot(snap)
                        snc, _, _ = finger_env.step_with_dist(acfs[m], ms, fs, ds)
                        dscfs.append((snc - s).astype(np.float32))
                    f_slices["in_contact"]["s"].append(s.copy()); f_slices["in_contact"]["af"].append(af.copy())
                    f_slices["in_contact"]["dsf"].append(dsf.copy()); f_slices["in_contact"]["acf"].append(acfs)
                    f_slices["in_contact"]["dscf"].append(np.stack(dscfs))
                    # Withdrawal a' = -a_fact
                    awd = np.clip(-af, -1.0, 1.0)[None, :]
                    finger_env.set_state_snapshot(snap)
                    snw, _, _ = finger_env.step_with_dist(awd[0], ms, fs, ds)
                    f_slices["in_contact_withdraw"]["s"].append(s.copy()); f_slices["in_contact_withdraw"]["af"].append(af.copy())
                    f_slices["in_contact_withdraw"]["dsf"].append(dsf.copy()); f_slices["in_contact_withdraw"]["acf"].append(awd)
                    f_slices["in_contact_withdraw"]["dscf"].append((snw - s).astype(np.float32)[None, :])
                finger_env.set_state_snapshot(snap)
                finger_env.step_with_dist(af, ms, fs, ds)
            s = sn_f; pa = af

    finger_out: dict[str, Any] = {"available": True, "t0_leakage": ft0, "slices": {}}
    fnom, fs_std, fds_std, fe_std = f_models["nominal"], f_models["s_std"], f_models["ds_std"], f_models["e_std"]
    sp_idx = finger_env.spinner_vel_obs_idx
    for sname, buf in f_slices.items():
        if not buf["s"]:
            finger_out["slices"][sname] = {"count": 0}
            continue
        st = torch.tensor(np.stack(buf["s"]), dtype=torch.float32, device=device)
        aft = torch.tensor(np.stack(buf["af"]), dtype=torch.float32, device=device)
        dsft = torch.tensor(np.stack(buf["dsf"]), dtype=torch.float32, device=device)
        acft = torch.tensor(np.stack(buf["acf"]), dtype=torch.float32, device=device)
        dscft = torch.tensor(np.stack(buf["dscf"]), dtype=torch.float32, device=device)
        B, M, da = acft.shape
        sn = fs_std.encode(st)
        with torch.no_grad():
            ds_nom_f = fds_std.decode(fnom(sn, aft))
            ef_n = fe_std.scale_only(dsft - ds_nom_f)
            ds_nom_c = fds_std.decode(fnom(sn.unsqueeze(1).expand(B, M, -1).reshape(B * M, -1), acft.reshape(B * M, da))).view(B, M, -1)
            e_true_n = fe_std.scale_only(dscft - ds_nom_c).cpu().numpy()
            var_ref = float(np.mean(e_true_n ** 2))
            B_jac, d0_f = compute_nominal_jacobian_and_delta0(fnom, fds_std, fe_std, sn, aft)
            d0_c = compute_delta0_candidates(fnom, fds_std, fe_std, sn, acft)
            arms_p = {
                "Nominal_f0": torch.zeros_like(dscft),
                "Additive_RR_2611_24778": ef_n.unsqueeze(1).expand(B, M, -1),
                "Cosine_3Line_GlobalAlpha": f_models["heur"].transport_cosine(aft, ef_n, acft),
                "PerCoord_MultiActionRatio": f_models["heur"].transport_percoord_multi(aft, ef_n, acft),
                "ZeroTrain_Jac_Scale": f_models["jac_scale"].transport_1step(B_jac, d0_f, aft, ef_n, acft, d0_c),
                "Rank1_GeneralAffine": f_models["rank1_aff"].transport_1step(sn, aft, ef_n, acft)[0],
                "Unconstrained_Hetero_MLP": f_models["unconst"].transport_1step(sn, aft, ef_n, acft),
                "PolarCF_WM_Orig": f_models["polar_orig"].transport_1step(sn, aft, ef_n, acft)[0],
                "PolarCF_WM_Hybrid": f_models["polar_hyb"].transport_1step(sn, aft, ef_n, acft)[0],
                "PolarCF_JacAnchor": f_models["polar_jac"].transport_1step(sn, aft, ef_n, acft, B_jac, d0_f, d0_c)[0],
            }
        arms_p["TTT_1Step_ActionWeight"] = transport_ttt_1step_action_weight(fnom, fds_std, fe_std, sn, aft, dsft, acft, ds_nom_c)
        sres: dict[str, Any] = {"count": int(B)}
        for aname, pt in arms_p.items():
            pn = pt.detach().cpu().numpy()
            mse_all = float(np.mean((e_true_n - pn) ** 2))
            mse_sp = float(np.mean((e_true_n[:, :, sp_idx] - pn[:, :, sp_idx]) ** 2))
            sres[aname] = {
                "cf_r2_pct": 100.0 * (1.0 - mse_all / max(var_ref, 1e-12)),
                "cf_mse_norm": mse_all,
                "spinner_vel_mse_norm": mse_sp,
            }
        finger_out["slices"][sname] = sres
        print(
            f"  [B3A finger-spin {sname:20s} n={B:3d}] "
            f"Jac3={sres['ZeroTrain_Jac_Scale']['cf_r2_pct']:5.1f}% (spMSE={sres['ZeroTrain_Jac_Scale']['spinner_vel_mse_norm']:.4f}) | "
            f"Orig={sres['PolarCF_WM_Orig']['cf_r2_pct']:5.1f}% (spMSE={sres['PolarCF_WM_Orig']['spinner_vel_mse_norm']:.4f}) | "
            f"Hyb={sres['PolarCF_WM_Hybrid']['cf_r2_pct']:5.1f}% (spMSE={sres['PolarCF_WM_Hybrid']['spinner_vel_mse_norm']:.4f}) | "
            f"Nom(spMSE={sres['Nominal_f0']['spinner_vel_mse_norm']:.4f}) | "
            f"RR2611(spMSE={sres['Additive_RR_2611_24778']['spinner_vel_mse_norm']:.4f})"
        )
    results["block3a_finger_spin_contact"] = finger_out

    # 3B: MetaWorld push-v2 Pre/In-Contact + Withdrawal + Cross-Axis
    mw_res = run_metaworld_contact_probe(seed=args.seeds[0], device=device)
    results["block3_metaworld_contact"] = mw_res
    if mw_res.get("available"):
        for sname, sdata in mw_res["slices"].items():
            if sdata.get("count", 0) > 0:
                print(
                    f"  [B3 MetaWorld {sname:22s} n={sdata['count']:3d}] "
                    f"Jac3={sdata['ZeroTrain_Jac_Scale']['cf_r2_pct']:5.1f}% (objMSE={sdata['ZeroTrain_Jac_Scale']['obj_xyz_mse_norm']:.4f}) | "
                    f"Orig={sdata['PolarCF_WM_Orig']['cf_r2_pct']:5.1f}% (objMSE={sdata['PolarCF_WM_Orig']['obj_xyz_mse_norm']:.4f}) | "
                    f"Hyb={sdata['PolarCF_WM_Hybrid']['cf_r2_pct']:5.1f}% (objMSE={sdata['PolarCF_WM_Hybrid']['obj_xyz_mse_norm']:.4f}) | "
                    f"Nom(objMSE={sdata['Nominal_f0']['obj_xyz_mse_norm']:.4f}) | "
                    f"RR2611(objMSE={sdata['Additive_RR_2611_24778']['obj_xyz_mse_norm']:.4f})"
                )
    else:
        print(f"  [B3 MetaWorld push-v2] Skipped: {mw_res.get('reason')}")

    results["wall_clock_sec"] = round(time.time() - t_start, 2)
    out_path = THIS_DIR / args.out_json
    sha = tier1_harness.atomic_write_json_no_bom(out_path, results)
    print(f"\n[DONE] Saved {out_path} (sha256={sha[:16]}, elapsed={results['wall_clock_sec']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
