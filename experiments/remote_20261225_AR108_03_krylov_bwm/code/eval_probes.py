#!/usr/bin/env python3
"""
AR108-03 (KrylovBWM) Training Loop, Held-Out Representation & Anisotropy Probes,
LRC_30 Rollout Faithfulness, Dual GN + CEM Visual Planning Eval.
Incorporates ALL 5 surgical review patches:
  - Coherent orthonormal action subspace E (p <= n_ctrl)
  - 20% epoch K=1 warmup for Krylov K-step arms + detached Step-2 Picard / 1-step bilinear GN / fixed ridge
  - Anisotropic scale-compression diagnostic: Var(Proj_unact(z)) / Var(Proj_act(z)) (Patch 4!)
  - Soft pointwise gain centering penalty beta * (E[log g_j(z)])^2 (Patch 4!)
  - Full-trajectory planning cost on CartPole + dual GN & CEM planning evaluation (Patches 3 & 5!)
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score

import tier1_harness  # noqa: F401
from envs import CartPoleSwingupEnv, PushTEnv, t_block_iou
from models import (
    BilinearWorldModel,
    CEMPlanner,
    GaussNewtonPlanner,
    assert_zero_krylov_leakage,
    build_coherent_action_basis,
    sigreg_loss,
)


def build_stacked_windows(imgs: np.ndarray, l_stack: int) -> np.ndarray:
    e, t_len, h, w, c = imgs.shape
    out = np.empty((e, t_len, c * l_stack, h, w), dtype=np.uint8)
    for t in range(t_len):
        for s in range(l_stack):
            src_t = max(0, t - (l_stack - 1 - s))
            out[:, t, s * c : (s + 1) * c] = np.transpose(imgs[:, src_t], (0, 3, 1, 2))
    return out


def assert_disjoint_endpoint_frames(l_stack: int, k_horizon: int) -> None:
    if l_stack == 2:
        assert k_horizon >= 4, f"Disjoint velocity frame guard violated: L={l_stack}, K={k_horizon}"
    else:
        assert k_horizon >= l_stack, f"Endpoint frame overlap: L={l_stack}, K={k_horizon}"


def train_world_model_arm(
    arm_cfg: dict[str, Any],
    train_data: dict[str, np.ndarray],
    val_data: dict[str, np.ndarray],
    action_dim: int,
    n_ctrl: int,
    k_horizon: int,
    device: torch.device,
    seed: int = 101,
    epochs: int = 65,
    batch_size: int = 128,
    lr: float = 3e-4,
    lambda_inv: float = 1.0,
    lambda_sigreg: float = 1.0,
    beta_gain: float = 0.05,
    gamma_0: float = 1e-2,
) -> tuple[BilinearWorldModel, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    l_stack = int(arm_cfg["l_stack"])
    fwd_steps = int(arm_cfg["fwd_steps"])
    use_krylov_k = bool(arm_cfg["use_krylov_k"])
    krylov_mode = str(arm_cfg.get("krylov_mode", "picard_2step_detached"))
    use_relative_ridge = bool(arm_cfg.get("use_relative_ridge", True))
    use_coherent_basis = bool(arm_cfg.get("use_coherent_basis", True))
    p_t_override = arm_cfg.get("p_t_override", None)
    k_override = arm_cfg.get("k_override", None)
    eff_k = int(k_override) if k_override is not None else int(k_horizon)
    use_gain_mod = bool(arm_cfg.get("use_gain_mod", False))
    use_sigreg = bool(arm_cfg.get("use_sigreg", False))
    use_neural_epidm = bool(arm_cfg.get("use_neural_epidm", False))
    warmup_frac = float(arm_cfg.get("warmup_frac", 0.20 if use_krylov_k else 0.0))
    lambda_inv_k = float(arm_cfg.get("lambda_inv_k", lambda_inv))

    if use_krylov_k or use_neural_epidm:
        assert_disjoint_endpoint_frames(l_stack, eff_k)

    basis_E = build_coherent_action_basis(
        k=eff_k, m=action_dim, n_ctrl=n_ctrl,
        use_coherent_basis=use_coherent_basis, p_t_override=p_t_override,
    )
    basis_E_dev = basis_E.to(device=device, dtype=torch.float32)
    p_dim = int(basis_E.shape[1])

    seq_k = max(fwd_steps, eff_k if (use_krylov_k or use_neural_epidm) else 1)
    k_horizon = eff_k

    tr_stacked = build_stacked_windows(train_data["imgs"], l_stack)
    va_stacked = build_stacked_windows(val_data["imgs"], l_stack)
    tr_acts = train_data["actions"]
    va_acts = val_data["actions"]

    # Keep uint8 stacked tensors on 48GB GPU (~0.3 GB) for zero CPU-to-GPU bottleneck in strict FP32
    tr_stacked_gpu = torch.from_numpy(tr_stacked).to(device=device)
    va_stacked_gpu = torch.from_numpy(va_stacked).to(device=device)
    tr_acts_gpu = torch.from_numpy(tr_acts).to(device=device, dtype=torch.float32)
    va_acts_gpu = torch.from_numpy(va_acts).to(device=device, dtype=torch.float32)

    min_t = max(0, l_stack - 1)
    tr_e, tr_t_plus1 = tr_stacked.shape[0], tr_stacked.shape[1]
    va_e, va_t_plus1 = va_stacked.shape[0], va_stacked.shape[1]
    va_seq_k = max(seq_k, k_horizon)
    tr_pairs_arr = np.asarray([(e, t) for e in range(tr_e) for t in range(min_t, tr_t_plus1 - seq_k)], dtype=np.int32)
    va_pairs_arr = np.asarray([(e, t) for e in range(va_e) for t in range(min_t, va_t_plus1 - va_seq_k)], dtype=np.int32)
    tr_ep_all = torch.from_numpy(tr_pairs_arr[:, 0]).to(device=device, dtype=torch.long)
    tr_t_all = torch.from_numpy(tr_pairs_arr[:, 1]).to(device=device, dtype=torch.long)
    va_ep_all = torch.from_numpy(va_pairs_arr[:, 0]).to(device=device, dtype=torch.long)
    va_t_all = torch.from_numpy(va_pairs_arr[:, 1]).to(device=device, dtype=torch.long)
    dt_acts = torch.arange(seq_k, device=device, dtype=torch.long)
    dt_va_acts = torch.arange(va_seq_k, device=device, dtype=torch.long)

    # Neural EP-IDM outputs full K*m actions (standard 2610.07540)
    model = BilinearWorldModel(
        in_channels=3 * l_stack,
        action_dim=action_dim,
        latent_dim=192,
        horizon_k=k_horizon,
        epidm_out_dim=k_horizon * action_dim,
        use_gain_mod=use_gain_mod,
        use_neural_epidm=use_neural_epidm,
        vit_depth=4,
    ).to(device=device, dtype=torch.float32)

    leakage_pre = assert_zero_krylov_leakage(model, k=k_horizon, basis_E=basis_E_dev, device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps_per_epoch = max(1, len(tr_pairs_arr) // batch_size)
    total_steps = epochs * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.05)

    warmup_epochs = int(round(warmup_frac * epochs))
    rng = np.random.default_rng(seed + 999)
    grad_norms: list[float] = []
    fp_diffs: list[float] = []
    a1_maxs: list[float] = []
    cond_c1s: list[float] = []
    cond_c2s: list[float] = []
    nan_steps = 0

    t_train_start = time.perf_counter()
    last_train_metrics: dict[str, float] = {}

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(tr_pairs_arr))
        ep_fwd, ep_inv1, ep_invk, ep_sig, ep_gain = [], [], [], [], []
        krylov_active = use_krylov_k and (ep >= warmup_epochs)

        need_steps = sorted(set(list(range(fwd_steps + 1)) + ([k_horizon] if (krylov_active or use_neural_epidm) else [1])))
        need_steps_t = torch.tensor(need_steps, device=device, dtype=torch.long)

        for step_i in range(steps_per_epoch):
            idx = torch.from_numpy(perm[step_i * batch_size : (step_i + 1) * batch_size]).to(device=device, dtype=torch.long)
            ep_ids = tr_ep_all[idx]
            t_ids = tr_t_all[idx]
            b_sz = int(ep_ids.shape[0])

            # Gather only needed frames directly on GPU -> strict float32 in [0, 1]
            sub_frames = tr_stacked_gpu[ep_ids.unsqueeze(1), t_ids.unsqueeze(1) + need_steps_t.unsqueeze(0)]
            sub_frames = sub_frames.reshape(b_sz * len(need_steps), -1, 64, 64).to(dtype=torch.float32).div_(255.0)
            acts = tr_acts_gpu[ep_ids.unsqueeze(1), t_ids.unsqueeze(1) + dt_acts.unsqueeze(0)]

            z_sub = model.encode(sub_frames).reshape(b_sz, len(need_steps), -1)
            z_map = {st: z_sub[:, i] for i, st in enumerate(need_steps)}

            # 1. Forward rollout MSE (1..fwd_steps)
            z_roll = model.dynamics.rollout(z_map[0], acts[:, :fwd_steps])
            fwd_losses = [F.mse_loss(z_roll[:, k_i - 1], z_map[k_i]) for k_i in range(1, fwd_steps + 1)]
            loss_fwd = sum(fwd_losses) / float(len(fwd_losses))

            # 2. 1-step BWM closed-form action inversion (present in all BWM variants)
            a_hat_1, _ = model.dynamics.invert_krylov(
                z_map[0], z_map[1], k=1, basis_E=None, gamma_0=gamma_0,
                use_relative_ridge=use_relative_ridge, mode="auto_1step",
            )
            loss_inv1 = F.mse_loss(a_hat_1, acts[:, 0])
            loss = loss_fwd + lambda_inv * loss_inv1

            # 3. K-step endpoint inversion (KrylovBWM in coherent basis E vs decoupled Neural EP-IDM)
            loss_invk_val = 0.0
            if krylov_active:
                a_bar_hat, diag_k = model.dynamics.invert_krylov(
                    z_map[0], z_map[k_horizon], k=k_horizon, basis_E=basis_E_dev,
                    gamma_0=gamma_0, use_relative_ridge=use_relative_ridge, mode=krylov_mode,
                )
                a_flat_gt = acts[:, :k_horizon].reshape(b_sz, k_horizon * action_dim)
                a_bar_gt = torch.matmul(a_flat_gt, basis_E_dev)  # (B, p)
                loss_invk = F.mse_loss(a_bar_hat, a_bar_gt)
                loss = loss + lambda_inv_k * loss_invk
                loss_invk_val = float(loss_invk.item())
                fp_diffs.append(float(diag_k["fixed_point_diff"].item()))
                a1_maxs.append(float(diag_k["a1_max_abs"].item()))
                cond_c1s.append(float(diag_k["cond_c1"].item()))
                cond_c2s.append(float(diag_k["cond_c2"].item()))
            elif use_neural_epidm and model.neural_epidm is not None:
                a_hat_k = model.neural_epidm(z_map[0], z_map[k_horizon])
                a_flat_gt = acts[:, :k_horizon].reshape(b_sz, k_horizon * action_dim)
                loss_invk = F.mse_loss(a_hat_k, a_flat_gt)
                loss = loss + lambda_inv * loss_invk
                loss_invk_val = float(loss_invk.item())

            # 4. SIGReg (Veto-1e, Veto-1b+, Veto-1c)
            loss_sig_val = 0.0
            if use_sigreg:
                z_all = torch.cat([z_map[0], z_map[1]], dim=0)
                loss_sig = sigreg_loss(z_all, num_slices=64)
                loss = loss + lambda_sigreg * loss_sig
                loss_sig_val = float(loss_sig.item())

            # 5. Soft pointwise gain log-mean anchor (Patch 4, when use_gain_mod=True)
            loss_gain_val = 0.0
            if use_gain_mod:
                loss_g = model.dynamics.gain_anchor_loss(z_map[0])
                loss = loss + beta_gain * loss_g
                loss_gain_val = float(loss_g.item())

            if not torch.isfinite(loss):
                nan_steps += 1
                optimizer.zero_grad(set_to_none=True)
                continue

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0).item())
            if not math.isfinite(gn):
                nan_steps += 1
                optimizer.zero_grad(set_to_none=True)
                continue
            grad_norms.append(gn)
            optimizer.step()
            scheduler.step()

            ep_fwd.append(float(loss_fwd.item()))
            ep_inv1.append(float(loss_inv1.item()))
            ep_invk.append(loss_invk_val)
            ep_sig.append(loss_sig_val)
            ep_gain.append(loss_gain_val)

        last_train_metrics = {
            "train_fwd_mse": float(np.mean(ep_fwd)) if ep_fwd else float("nan"),
            "train_inv1_mse": float(np.mean(ep_inv1)) if ep_inv1 else float("nan"),
            "train_invK_mse": float(np.mean(ep_invk)) if ep_invk else 0.0,
            "train_sigreg": float(np.mean(ep_sig)) if ep_sig else 0.0,
            "train_gain_anchor": float(np.mean(ep_gain)) if ep_gain else 0.0,
        }

    train_wall_s = time.perf_counter() - t_train_start
    leakage_post = assert_zero_krylov_leakage(model, k=k_horizon, basis_E=basis_E_dev, device=device)

    # Validation metrics (including Krylov K-step coherent inversion MSE & C_K spectrum for ALL arms)
    model.eval()
    va_fwd_l, va_inv1_l, va_invk_krylov_l, va_invk_head_l, va_cond_ck = [], [], [], [], []
    va_svals_list = []
    with torch.no_grad():
        n_va = min(len(va_pairs_arr), 1024)
        dt_frames = torch.arange(va_seq_k + 1, device=device, dtype=torch.long)
        for st_i in range(0, n_va, batch_size):
            ep_ids = va_ep_all[st_i : min(st_i + batch_size, n_va)]
            t_ids = va_t_all[st_i : min(st_i + batch_size, n_va)]
            b_sz = int(ep_ids.shape[0])
            frames = va_stacked_gpu[ep_ids.unsqueeze(1), t_ids.unsqueeze(1) + dt_frames.unsqueeze(0)].to(dtype=torch.float32).div_(255.0)
            acts = va_acts_gpu[ep_ids.unsqueeze(1), t_ids.unsqueeze(1) + dt_va_acts.unsqueeze(0)]

            z_all = model.encode(frames.reshape(b_sz * (va_seq_k + 1), -1, 64, 64)).reshape(b_sz, va_seq_k + 1, -1)
            z_roll = model.dynamics.rollout(z_all[:, 0], acts[:, :fwd_steps])
            va_fwd_l.append(float(F.mse_loss(z_roll, z_all[:, 1 : fwd_steps + 1]).item()))

            a1, _ = model.dynamics.invert_krylov(
                z_all[:, 0], z_all[:, 1], k=1, basis_E=None, gamma_0=gamma_0,
                use_relative_ridge=use_relative_ridge, mode="auto_1step",
            )
            va_inv1_l.append(float(F.mse_loss(a1, acts[:, 0]).item()))

            a_flat_gt = acts[:, :k_horizon].reshape(b_sz, k_horizon * action_dim)
            a_bar_gt = torch.matmul(a_flat_gt, basis_E_dev)
            ak, dk = model.dynamics.invert_krylov(
                z_all[:, 0], z_all[:, k_horizon], k=k_horizon, basis_E=basis_E_dev,
                gamma_0=gamma_0, use_relative_ridge=use_relative_ridge,
                mode=krylov_mode if use_krylov_k else "picard_2step_detached",
            )
            va_invk_krylov_l.append(float(F.mse_loss(ak, a_bar_gt).item()))
            va_cond_ck.append(float(dk["cond_c2"].item()))

            z_bar = [z_all[:, 0]]
            zc = z_all[:, 0]
            for _ in range(k_horizon - 1):
                zc = torch.matmul(zc, model.dynamics.A.T)
                z_bar.append(zc)
            Ck_red = torch.matmul(model.dynamics._build_krylov_matrix(z_bar), basis_E_dev)
            va_svals_list.append(torch.linalg.svdvals(Ck_red).cpu().numpy())

            if model.neural_epidm is not None:
                ah = model.neural_epidm(z_all[:, 0], z_all[:, k_horizon])
                va_invk_head_l.append(float(F.mse_loss(ah, a_flat_gt).item()))

    svals_mean = np.mean(np.concatenate(va_svals_list, axis=0), axis=0).tolist() if va_svals_list else []
    val_invk_krylov = float(np.mean(va_invk_krylov_l))
    tr_invk = float(last_train_metrics.get("train_invK_mse", 0.0))
    gen_ratio = (val_invk_krylov / (tr_invk + 1e-6)) if (use_krylov_k and tr_invk > 0.0) else None

    train_summary = {
        **last_train_metrics,
        "basis_p_dim": p_dim,
        "warmup_epochs": warmup_epochs,
        "val_fwd_mse": round(float(np.mean(va_fwd_l)), 6),
        "val_inv1_mse": round(float(np.mean(va_inv1_l)), 6),
        "val_invK_krylov_mse": round(val_invk_krylov, 6),
        "val_invK_neural_head_mse": round(float(np.mean(va_invk_head_l)), 6) if va_invk_head_l else None,
        "invK_val_over_train_ratio": round(float(gen_ratio), 4) if gen_ratio is not None else None,
        "val_cond_CK_mean": round(float(np.mean(va_cond_ck)), 4),
        "val_CK_singular_values_mean": [round(float(x), 5) for x in svals_mean],
        "grad_norm_mean": round(float(np.mean(grad_norms)), 4) if grad_norms else 0.0,
        "grad_norm_p99": round(float(np.percentile(grad_norms, 99)), 4) if grad_norms else 0.0,
        "grad_norm_max": round(float(np.max(grad_norms)), 4) if grad_norms else 0.0,
        "nan_or_inf_steps": int(nan_steps),
        "two_step_diff_mean": round(float(np.mean(fp_diffs)), 5) if fp_diffs else 0.0,
        "two_step_a1_max_p99": round(float(np.percentile(a1_maxs, 99)), 4) if a1_maxs else 0.0,
        "train_cond_C1_last200": round(float(np.mean(cond_c1s[-200:])), 4) if cond_c1s else None,
        "train_cond_C2_last200": round(float(np.mean(cond_c2s[-200:])), 4) if cond_c2s else None,
        "train_wall_s": round(float(train_wall_s), 2),
        "param_count_total": int(sum(p.numel() for p in model.parameters())),
        "param_count_encoder": int(sum(p.numel() for p in model.encoder.parameters())),
        "leakage_pre": leakage_pre,
        "leakage_post": leakage_post,
    }
    del tr_stacked_gpu, va_stacked_gpu, tr_acts_gpu, va_acts_gpu
    torch.cuda.empty_cache()
    return model, train_summary


# ---------------------------------------------------------------------------
# Held-Out Probes: R2_act/unact, Anisotropic Scale Compression (Patch 4!), PCA, LRC_30
# ---------------------------------------------------------------------------
def evaluate_representation_and_rollout(
    model: BilinearWorldModel,
    val_data: dict[str, np.ndarray],
    l_stack: int,
    state_names: tuple[str, ...],
    act_indices: tuple[int, ...],
    unact_indices: tuple[int, ...],
    action_dim: int,
    n_phys: int,
    device: torch.device,
    is_pusht: bool = False,
) -> dict[str, Any]:
    model.eval()
    stacked = build_stacked_windows(val_data["imgs"], l_stack)
    states = val_data["states"]
    actions = val_data["actions"]
    distractors = val_data.get("distractors")

    e, t_plus1 = stacked.shape[0], stacked.shape[1]
    min_t = max(0, l_stack - 1)

    z_all = np.zeros((e, t_plus1, model.latent_dim), dtype=np.float32)
    g_all = np.ones((e, t_plus1, action_dim), dtype=np.float32)
    with torch.no_grad():
        for ep_i in range(e):
            x = torch.from_numpy(stacked[ep_i]).to(device=device, dtype=torch.float32).div_(255.0)
            z = model.encode(x)
            _, g = model.dynamics.compute_M(z)
            z_all[ep_i] = z.cpu().numpy()
            g_all[ep_i] = g.cpu().numpy()

    split_e = max(2, int(0.6 * e))
    Z_tr = z_all[:split_e, min_t:].reshape(-1, model.latent_dim)
    Z_te = z_all[split_e:, min_t:].reshape(-1, model.latent_dim)
    S_tr = states[:split_e, min_t:].reshape(-1, states.shape[-1])
    S_te = states[split_e:, min_t:].reshape(-1, states.shape[-1])

    alphas = np.logspace(-3, 3, 13)
    per_coord_r2: dict[str, float] = {}
    for j, nm in enumerate(state_names):
        reg = RidgeCV(alphas=alphas)
        reg.fit(Z_tr, S_tr[:, j])
        per_coord_r2[nm] = round(float(r2_score(S_te[:, j], reg.predict(Z_te))), 5)

    r2_act = float(np.mean([per_coord_r2[state_names[j]] for j in act_indices]))
    r2_unact = float(np.mean([per_coord_r2[state_names[j]] for j in unact_indices]))

    # Patch 4 Diagnostic: Latent Anisotropic Scale Compression!
    # How much of latent Euclidean energy ||z - z_bar||^2 is explained by unactuated vs actuated state?
    # Predict z from S_act vs S_unact (forward regression S -> Z) on held-out test split!
    Z_tr_c = Z_tr - Z_tr.mean(axis=0, keepdims=True)
    Z_te_c = Z_te - Z_te.mean(axis=0, keepdims=True)
    tot_z_var = float(np.mean(np.sum(Z_te_c ** 2, axis=-1))) + 1e-12

    reg_act_to_z = RidgeCV(alphas=alphas).fit(S_tr[:, list(act_indices)], Z_tr_c)
    Z_hat_act = reg_act_to_z.predict(S_te[:, list(act_indices)])
    var_explained_act = float(np.mean(np.sum(Z_hat_act ** 2, axis=-1))) / tot_z_var

    # Residualized unactuated variance: how much of Z orthogonal to S_act is driven by S_unact?
    Z_tr_res = Z_tr_c - reg_act_to_z.predict(S_tr[:, list(act_indices)])
    Z_te_res = Z_te_c - Z_hat_act
    reg_unact_to_z = RidgeCV(alphas=alphas).fit(S_tr[:, list(unact_indices)], Z_tr_res)
    Z_hat_unact = reg_unact_to_z.predict(S_te[:, list(unact_indices)])
    var_explained_unact_orth = float(np.mean(np.sum(Z_hat_unact ** 2, axis=-1))) / tot_z_var
    unact_to_act_latent_var_ratio = var_explained_unact_orth / max(var_explained_act, 1e-6)

    # Exogenous noise / distractor probe
    r2_noise = 0.0
    if distractors is not None:
        D_tr = distractors[:split_e, min_t:].reshape(-1, 3)
        D_te = distractors[split_e:, min_t:].reshape(-1, 3)
        d_r2s = []
        for c_i in range(3):
            reg = RidgeCV(alphas=alphas).fit(Z_tr, D_tr[:, c_i])
            d_r2s.append(float(r2_score(D_te[:, c_i], reg.predict(Z_te))))
        r2_noise = float(np.mean(d_r2s))

    # Push-T untouched-block probe & Contact vs Free-Space Gain Ratio
    r2_unact_untouched = None
    gain_metrics: dict[str, Any] = {}
    if is_pusht and "dists" in val_data and "contacts" in val_data:
        dists_te = val_data["dists"][split_e:, min_t:].reshape(-1)
        mask_far = dists_te > 100.0
        if int(mask_far.sum()) >= 30:
            far_r2s = []
            for j in unact_indices:
                reg = RidgeCV(alphas=alphas).fit(Z_tr, S_tr[:, j])
                far_r2s.append(float(r2_score(S_te[mask_far, j], reg.predict(Z_te[mask_far]))))
            r2_unact_untouched = round(float(np.mean(far_r2s)), 5)

        contacts_flat = val_data["contacts"][:, min_t:].reshape(-1)
        g_step = g_all[:, min_t : t_plus1 - 1].reshape(-1, action_dim).mean(axis=-1)
        c_mask = contacts_flat.astype(bool)
        f_mask = ~c_mask
        if int(c_mask.sum()) >= 10 and int(f_mask.sum()) >= 10:
            g_free = float(np.mean(g_step[f_mask]))
            g_cont = float(np.mean(g_step[c_mask]))
            gain_metrics = {
                "g_free_mean": round(g_free, 5),
                "g_contact_mean": round(g_cont, 5),
                "g_free_to_contact_ratio": round(g_free / max(g_cont, 1e-6), 5),
                "g_std_all": round(float(np.std(g_step)), 5),
                "contact_fraction_val": round(float(np.mean(c_mask)), 4),
            }

    # PCA rank-m collapse diagnostics
    cov = (Z_te_c.T @ Z_te_c) / max(len(Z_te_c) - 1, 1)
    eigvals = np.maximum(np.linalg.eigvalsh(cov)[::-1], 0.0)
    tot_eig = float(np.sum(eigvals)) + 1e-12
    pca_top_m = float(np.sum(eigvals[:action_dim]) / tot_eig)
    pca_top_n = float(np.sum(eigvals[:n_phys]) / tot_eig)
    pca_eff_rank = float((tot_eig ** 2) / (float(np.sum(eigvals ** 2)) + 1e-12))

    # LRC_30 open-loop rollout faithfulness
    h_roll = min(30, t_plus1 - 1 - min_t)
    with torch.no_grad():
        z0_t = torch.from_numpy(z_all[split_e:, min_t]).to(device=device, dtype=torch.float32)
        a_seq = torch.from_numpy(actions[split_e:, min_t : min_t + h_roll]).to(device=device, dtype=torch.float32)
        z_pred = model.dynamics.rollout(z0_t, a_seq)
        z_true = torch.from_numpy(z_all[split_e:, min_t + 1 : min_t + 1 + h_roll]).to(device=device, dtype=torch.float32)
        cos_sim = F.cosine_similarity(z_pred, z_true, dim=-1)
        mse_step = ((z_pred - z_true) ** 2).mean(dim=-1)
        lrc_cos = float(cos_sim.mean().item())
        lrc_final_cos = float(cos_sim[:, -1].mean().item())
        lrc_mse = float(mse_step.mean().item())

    return {
        "r2_per_coord": per_coord_r2,
        "r2_act": round(r2_act, 5),
        "r2_unact": round(r2_unact, 5),
        "r2_unact_untouched": r2_unact_untouched,
        "r2_noise_target": round(r2_noise, 5),
        "latent_var_frac_act": round(var_explained_act, 5),
        "latent_var_frac_unact_orth": round(var_explained_unact_orth, 5),
        "latent_unact_to_act_var_ratio": round(unact_to_act_latent_var_ratio, 5),
        "pca_top_m_var_ratio": round(pca_top_m, 5),
        "pca_top_n_var_ratio": round(pca_top_n, 5),
        "pca_eff_rank": round(pca_eff_rank, 4),
        "lrc30_mean_cos": round(lrc_cos, 5),
        "lrc30_final_cos": round(lrc_final_cos, 5),
        "lrc30_mean_mse": round(lrc_mse, 5),
        "gain_metrics": gain_metrics,
    }


# ---------------------------------------------------------------------------
# Closed-Loop Visual Planning Evaluation: Dual GN & CEM (Patches 3 & 5)
# ---------------------------------------------------------------------------
def _make_stack_tensor(frame_buf: list[np.ndarray], l_stack: int, device: torch.device) -> torch.Tensor:
    frames = [frame_buf[max(0, len(frame_buf) - l_stack + s)] for s in range(l_stack)]
    stacked = np.concatenate([np.transpose(f, (2, 0, 1)) for f in frames], axis=0)
    return torch.from_numpy(stacked).unsqueeze(0).to(device=device, dtype=torch.float32).div_(255.0)


def eval_cartpole_planning(
    model: BilinearWorldModel,
    l_stack: int,
    eval_specs: list[dict[str, Any]],
    goal_img: np.ndarray,
    device: torch.device,
    horizon: int = 12,
    n_iters: int = 6,
    replan_every: int = 2,
    also_eval_cem: bool = True,
) -> dict[str, Any]:
    """Closed-loop visual planning on CartPole-Swingup (full-traj cost, Patch 5): GN + optional CEM."""
    model.eval()
    env = CartPoleSwingupEnv(seed=101)
    gn_planner = GaussNewtonPlanner(
        model.dynamics, horizon=horizon, n_iters=n_iters,
        action_reg=2e-3, full_traj_cost=True, lm_init=1e-2, action_limit=1.0,
    )

    with torch.no_grad():
        z_goal = model.encode(_make_stack_tensor([goal_img] * l_stack, l_stack, device)).squeeze(0)

    ep_records = []
    all_kappas, all_kappas_nctrl, all_anisos, all_smins, all_ms = [], [], [], [], []
    n_ctrl_idx = 3  # 4th singular value (index 3) for CartPole n_ctrl=4

    for sp in eval_specs:
        img, st = env.reset(init_state=sp["init_state"])
        buf = [img] * l_stack
        gn_planner.reset()

        rews, upright_tail, ep_kappas, ep_ms = [], [], [], []
        reached_upright = False
        cached_plan = None
        for t in range(env.max_steps):
            if t % replan_every == 0 or cached_plan is None:
                with torch.no_grad():
                    z0 = model.encode(_make_stack_tensor(buf, l_stack, device)).squeeze(0)
                a0, pdiag = gn_planner.plan(z0, z_goal)
                cached_plan = gn_planner._prev_plan.reshape(horizon, 1).detach().cpu().numpy()
                ep_kappas.append(pdiag["kappa_JH"])
                all_kappas.append(pdiag["kappa_JH"])
                sv6 = pdiag["svals_top6"]
                kn = sv6[0] / (sv6[min(n_ctrl_idx, len(sv6) - 1)] + 1e-10)
                all_kappas_nctrl.append(kn)
                all_anisos.append(sv6[min(n_ctrl_idx, len(sv6) - 1)] / (sv6[0] + 1e-10))
                all_smins.append(sv6[min(n_ctrl_idx, len(sv6) - 1)])
                ep_ms.append(pdiag["plan_ms"])
                all_ms.append(pdiag["plan_ms"])
            else:
                a0 = cached_plan[min(t % replan_every, horizon - 1)]

            img, st, r, _, info = env.step(a0)
            buf.append(img)
            rews.append(r)
            if info["cos_theta"] > 0.85:
                reached_upright = True
            if t >= int(0.75 * env.max_steps):
                upright_tail.append(1.0 if info["upright"] else 0.0)

        ep_records.append({
            "ep_key": sp["ep_key"],
            "seed": sp["seed"],
            "init_state_idx": sp["init_state_idx"],
            "return_pct": round(100.0 * float(np.mean(rews)), 4),
            "success": bool(np.mean(upright_tail) >= 0.5),
            "reached_upright": bool(reached_upright),
            "final_cos_theta": round(float(st[1]), 4),
            "kappa_JH_median": round(float(np.median(ep_kappas)), 4),
            "plan_ms_mean": round(float(np.mean(ep_ms)), 4),
        })

    out: dict[str, Any] = {
        "gn_return_pct": round(float(np.mean([r["return_pct"] for r in ep_records])), 4),
        "gn_sr_pct": round(100.0 * float(np.mean([r["success"] for r in ep_records])), 4),
        "gn_reach_upright_pct": round(100.0 * float(np.mean([r["reached_upright"] for r in ep_records])), 4),
        "kappa_JH_median": round(float(np.median(all_kappas)), 4),
        "kappa_JH_mean": round(float(np.mean(all_kappas)), 4),
        "kappa_JH_nctrl_median": round(float(np.median(all_kappas_nctrl)), 4),
        "anisotropy_nctrl_median": round(float(np.median(all_anisos)), 6),
        "smin_nctrl_JH_mean": round(float(np.mean(all_smins)), 5),
        "plan_ms_per_step": round(float(np.mean(all_ms)), 4),
        "n_episodes": len(ep_records),
        "episodes": ep_records,
    }

    if also_eval_cem:
        cem_planner = CEMPlanner(
            model.dynamics, horizon=horizon, num_samples=256, num_elites=32, n_iters=5,
            action_reg=2e-3, full_traj_cost=True, action_limit=1.0,
        )
        cem_rets, cem_srs, cem_ms = [], [], []
        gen = torch.Generator(device=device).manual_seed(4242)
        for sp in eval_specs:
            img, _ = env.reset(init_state=sp["init_state"])
            buf = [img] * l_stack
            cem_planner.reset()
            rews, upright_tail = [], []
            cached_cem = None
            for t in range(env.max_steps):
                if t % replan_every == 0 or cached_cem is None:
                    with torch.no_grad():
                        z0 = model.encode(_make_stack_tensor(buf, l_stack, device)).squeeze(0)
                    a0, cdiag = cem_planner.plan(z0, z_goal, gen=gen)
                    cached_cem = cem_planner._prev_mean.detach().cpu().numpy()
                    cem_ms.append(cdiag["plan_ms"])
                else:
                    a0 = cached_cem[min(t % replan_every, horizon - 1)]
                img, _, r, _, info = env.step(a0)
                buf.append(img)
                rews.append(r)
                if t >= int(0.75 * env.max_steps):
                    upright_tail.append(1.0 if info["upright"] else 0.0)
            cem_rets.append(100.0 * float(np.mean(rews)))
            cem_srs.append(bool(np.mean(upright_tail) >= 0.5))
        out["cem_return_pct"] = round(float(np.mean(cem_rets)), 4)
        out["cem_sr_pct"] = round(100.0 * float(np.mean(cem_srs)), 4)
        out["cem_ms_per_step"] = round(float(np.mean(cem_ms)), 4)

    return out


def eval_pusht_planning(
    model: BilinearWorldModel,
    l_stack: int,
    eval_specs: list[dict[str, Any]],
    device: torch.device,
    horizon: int = 10,
    n_iters: int = 6,
    replan_every: int = 2,
    also_eval_cem: bool = True,
) -> dict[str, Any]:
    """Closed-loop visual planning on Push-T far/untouched-block @50/@75 episodes: GN + optional CEM."""
    model.eval()
    env = PushTEnv()
    gn_planner = GaussNewtonPlanner(
        model.dynamics, horizon=horizon, n_iters=n_iters,
        action_reg=2e-3, full_traj_cost=False, stage_weight=0.15, lm_init=1e-2, action_limit=1.0,
    )

    ep_records = []
    all_kappas, all_kappas_nctrl, all_anisos, all_smins, all_ms = [], [], [], [], []
    n_ctrl_idx = 4  # 5th singular value (index 4) for Push-T n_ctrl=5

    for sp in eval_specs:
        img, _ = env.reset(init_state=sp["init_state"])
        buf = [img] * l_stack
        gn_planner.reset()

        goal_pose = sp["goal_pose"]
        goal_block_pose = (goal_pose[2], goal_pose[3], goal_pose[4])
        with torch.no_grad():
            z_goal = model.encode(_make_stack_tensor([sp["goal_img"]] * l_stack, l_stack, device)).squeeze(0)

        best_iou, best_pos_err = 0.0, 999.0
        ever_contact = False
        ep_kappas, ep_ms = [], []
        cached_plan = None

        for t in range(env.max_steps):
            if t % replan_every == 0 or cached_plan is None:
                with torch.no_grad():
                    z0 = model.encode(_make_stack_tensor(buf, l_stack, device)).squeeze(0)
                a0, pdiag = gn_planner.plan(z0, z_goal)
                cached_plan = gn_planner._prev_plan.reshape(horizon, 2).detach().cpu().numpy()
                ep_kappas.append(pdiag["kappa_JH"])
                all_kappas.append(pdiag["kappa_JH"])
                sv6 = pdiag["svals_top6"]
                kn = sv6[0] / (sv6[min(n_ctrl_idx, len(sv6) - 1)] + 1e-10)
                all_kappas_nctrl.append(kn)
                all_anisos.append(sv6[min(n_ctrl_idx, len(sv6) - 1)] / (sv6[0] + 1e-10))
                all_smins.append(sv6[min(n_ctrl_idx, len(sv6) - 1)])
                ep_ms.append(pdiag["plan_ms"])
                all_ms.append(pdiag["plan_ms"])
            else:
                a0 = cached_plan[min(t % replan_every, horizon - 1)]

            img, _, _, _, info = env.step(a0)
            buf.append(img)
            if info["contact"]:
                ever_contact = True
            rp = info["raw_pose"]
            cur_iou = t_block_iou((rp[2], rp[3], rp[4]), goal_block_pose)
            cur_err = math.hypot(rp[2] - goal_pose[2], rp[3] - goal_pose[3])
            best_iou = max(best_iou, cur_iou)
            best_pos_err = min(best_pos_err, cur_err)

        rp_end = env.get_raw_pose()
        end_iou = t_block_iou((rp_end[2], rp_end[3], rp_end[4]), goal_block_pose)
        end_err = math.hypot(rp_end[2] - goal_pose[2], rp_end[3] - goal_pose[3])
        init_err = math.hypot(sp["init_state"][2] - goal_pose[2], sp["init_state"][3] - goal_pose[3])
        progress_pct = 100.0 * max(0.0, (init_err - best_pos_err) / max(init_err, 1e-6))

        ep_records.append({
            "ep_key": sp["ep_key"],
            "seed": sp["seed"],
            "init_state_idx": sp["init_state_idx"],
            "offset_steps": sp["offset_steps"],
            "best_iou_pct": round(100.0 * best_iou, 4),
            "end_iou_pct": round(100.0 * end_iou, 4),
            "best_pos_err_px": round(best_pos_err, 4),
            "end_pos_err_px": round(end_err, 4),
            "progress_pct": round(progress_pct, 4),
            "sr_pos35": bool(best_pos_err <= 35.0),
            "sr_iou65": bool(best_iou >= 0.65),
            "ever_contact": bool(ever_contact),
            "kappa_JH_median": round(float(np.median(ep_kappas)), 4),
            "plan_ms_mean": round(float(np.mean(ep_ms)), 4),
        })

    out: dict[str, Any] = {
        "gn_iou_pct": round(float(np.mean([r["best_iou_pct"] for r in ep_records])), 4),
        "gn_end_iou_pct": round(float(np.mean([r["end_iou_pct"] for r in ep_records])), 4),
        "gn_progress_pct": round(float(np.mean([r["progress_pct"] for r in ep_records])), 4),
        "gn_sr_pos35_pct": round(100.0 * float(np.mean([r["sr_pos35"] for r in ep_records])), 4),
        "gn_sr_iou65_pct": round(100.0 * float(np.mean([r["sr_iou65"] for r in ep_records])), 4),
        "gn_pos_err_px": round(float(np.mean([r["best_pos_err_px"] for r in ep_records])), 4),
        "gn_contact_rate_pct": round(100.0 * float(np.mean([r["ever_contact"] for r in ep_records])), 4),
        "kappa_JH_median": round(float(np.median(all_kappas)), 4),
        "kappa_JH_mean": round(float(np.mean(all_kappas)), 4),
        "kappa_JH_nctrl_median": round(float(np.median(all_kappas_nctrl)), 4),
        "anisotropy_nctrl_median": round(float(np.median(all_anisos)), 6),
        "smin_nctrl_JH_mean": round(float(np.mean(all_smins)), 5),
        "plan_ms_per_step": round(float(np.mean(all_ms)), 4),
        "n_episodes": len(ep_records),
        "episodes": ep_records,
    }

    if also_eval_cem:
        cem_planner = CEMPlanner(
            model.dynamics, horizon=horizon, num_samples=256, num_elites=32, n_iters=5,
            action_reg=2e-3, full_traj_cost=False, stage_weight=0.15, action_limit=1.0,
        )
        cem_ious, cem_sr35, cem_prog, cem_ms = [], [], [], []
        gen = torch.Generator(device=device).manual_seed(4242)
        for sp in eval_specs:
            img, _ = env.reset(init_state=sp["init_state"])
            buf = [img] * l_stack
            cem_planner.reset()
            goal_pose = sp["goal_pose"]
            goal_block_pose = (goal_pose[2], goal_pose[3], goal_pose[4])
            with torch.no_grad():
                z_goal = model.encode(_make_stack_tensor([sp["goal_img"]] * l_stack, l_stack, device)).squeeze(0)
            best_iou, best_err = 0.0, 999.0
            cached_cem = None
            for t in range(env.max_steps):
                if t % replan_every == 0 or cached_cem is None:
                    with torch.no_grad():
                        z0 = model.encode(_make_stack_tensor(buf, l_stack, device)).squeeze(0)
                    a0, cdiag = cem_planner.plan(z0, z_goal, gen=gen)
                    cached_cem = cem_planner._prev_mean.detach().cpu().numpy()
                    cem_ms.append(cdiag["plan_ms"])
                else:
                    a0 = cached_cem[min(t % replan_every, horizon - 1)]
                img, _, _, _, info = env.step(a0)
                buf.append(img)
                rp = info["raw_pose"]
                best_iou = max(best_iou, t_block_iou((rp[2], rp[3], rp[4]), goal_block_pose))
                best_err = min(best_err, math.hypot(rp[2] - goal_pose[2], rp[3] - goal_pose[3]))
            init_err = math.hypot(sp["init_state"][2] - goal_pose[2], sp["init_state"][3] - goal_pose[3])
            cem_ious.append(100.0 * best_iou)
            cem_sr35.append(bool(best_err <= 35.0))
            cem_prog.append(100.0 * max(0.0, (init_err - best_err) / max(init_err, 1e-6)))
        out["cem_iou_pct"] = round(float(np.mean(cem_ious)), 4)
        out["cem_progress_pct"] = round(float(np.mean(cem_prog)), 4)
        out["cem_sr_pos35_pct"] = round(100.0 * float(np.mean(cem_sr35)), 4)
        out["cem_ms_per_step"] = round(float(np.mean(cem_ms)), 4)

    return out
