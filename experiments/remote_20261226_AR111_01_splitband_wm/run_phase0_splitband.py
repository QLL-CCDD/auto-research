#!/usr/bin/env python3
"""
AR111-01 SplitBand-WM — Phase-0.0 Self-Contained Existence & P0-Patched Veto-1 Steelman Gate.

Strict protocol (incorporating all #100 External Red-Team Audit P0 + P1 patches):
  - torch.float32, allow_tf32=False, cudnn.allow_tf32=False
  - Identical physical GPU, identical official-width DIAMOND EDM U-Net, exact 1.00x NFE
  - Zero external checkpoints; fixed-camera real Atari Breakout (sticky=0.25) + DMC reacher_hard
  - Full P0-1 steelman suite: B0_CondEDM (+ Veto1e_CondEDM_MatchedGrid), Veto1a_NoiseAug,
    Veto1d_PureUncond_Fine, Veto1h_FineBandNoiseAug (sigma_ctx in {0.25,0.35,0.50}),
    Veto1i_FineBandLowPass, Veto1j_FineBandStochDrop (p in {0.5,0.75,0.9}),
    Veto1k_RawDiff_Tau0, Ours_SplitBand_WM (tau=0.06), Hybrid_LP_Diff ([LP(x_t), phi_dyn(X_t)])
  - P0-2: Hard raw-sigma fine-band activation assertions (>0 in train & eval) +
          sigma_offset_noise=0.3 vs 0.0 diagnostic + honest K=4 primary & K=3 1.00x DIAMOND audits
  - P0-3: Mandatory static multi-modal identity metrics (Breakout H=100 brick-layout IoU,
          reacher_hard stationary red-target pos error & bg_identity_corr), slowest-20% frame
          tracking error, and per-step clamp(-1,1) + uint8 quantization
  - Mandatory tier1_harness assertions: assert_zero_t0_leakage & 5-key assert_arm_parity
  - Hard cumulative budget guard <= 0.12 GPUh
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent.parent
for _p in (str(_REPO_ROOT), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from experiments.common import tier1_harness
except ImportError:
    import tier1_harness  # type: ignore[no-redef]

from splitband_wm_core import (
    PHASE0_ARMS,
    ArmSpec,
    DiamondEDMUNet,
    FrozenIDM,
    FrozenStateProbe,
    audit_diamond_schedules,
    build_conditioning,
    calibrated_splitband_schedule,
    compute_laplacian_perceptual_l1,
    compute_ms_ssim_dist,
    compute_pearson_corr,
    compute_psnr_db,
    edm_training_loss,
    karras_schedule,
    sample_next_frame_pf_ode,
)


N_HIST = 4


def _to_norm_tchw(frames_u8: np.ndarray) -> torch.Tensor:
    arr = np.moveaxis(frames_u8, -1, -3).astype(np.float32)
    return torch.from_numpy((arr / 127.5) - 1.0)


def _load_env_buffer(data_dir: Path, env_key: str) -> dict[str, Any]:
    path = data_dir / f"{env_key}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing buffer {path}; run collect_phase0_buffers.py first")
    z = np.load(path, allow_pickle=False)
    action_type = str(z["action_type"].item())
    action_dim = int(z["action_dim"].item())
    tr_f = _to_norm_tchw(z["train_frames"])
    va_f = _to_norm_tchw(z["val_frames"])
    if action_type == "discrete":
        tr_a = torch.from_numpy(z["train_actions"].astype(np.int64))
        va_a = torch.from_numpy(z["val_actions"].astype(np.int64))
    else:
        tr_a = torch.from_numpy(z["train_actions"].astype(np.float32))
        va_a = torch.from_numpy(z["val_actions"].astype(np.float32))
    tr_s = torch.from_numpy(z["train_states"].astype(np.float32))
    va_s = torch.from_numpy(z["val_states"].astype(np.float32))

    ep_std = va_f.std(dim=1).amax(dim=1)  # (N_va, 64, 64)
    static_mask = ep_std < 0.02
    assert float(static_mask.float().mean().item()) >= 0.40, f"{env_key} static pixel fraction too low for fixed-camera scope!"

    return {
        "env_key": env_key,
        "action_type": action_type,
        "action_dim": action_dim,
        "train_frames": tr_f,
        "train_actions": tr_a,
        "train_states": tr_s,
        "val_frames": va_f,
        "val_actions": va_a,
        "val_states": va_s,
        "val_static_mask": static_mask,
        "is_dmc": env_key.startswith("dmc_"),
    }


def _sample_train_batch(
    buf: dict[str, Any],
    batch_size: int,
    device: torch.device,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tr_f = buf["train_frames"]
    tr_a = buf["train_actions"]
    n_ep, t_tot = tr_f.shape[0], tr_f.shape[1]
    ep_idx = torch.randint(0, n_ep, (batch_size,), generator=gen)
    t_idx = torch.randint(N_HIST, t_tot, (batch_size,), generator=gen)
    offsets = torch.arange(-N_HIST, 0)
    hist_t = t_idx[:, None] + offsets[None, :]
    x_hist = tr_f[ep_idx[:, None], hist_t].to(device, non_blocking=False)
    acts = tr_a[ep_idx[:, None], hist_t].to(device, non_blocking=False)
    x_tgt = tr_f[ep_idx, t_idx].to(device, non_blocking=False)
    return x_hist, acts, x_tgt


def _train_frozen_probes(
    buf: dict[str, Any],
    device: torch.device,
    seed: int,
    idm_steps: int = 250,
    state_steps: int = 300,
) -> dict[str, Any]:
    gen = torch.Generator().manual_seed(seed + 777)
    tr_f = buf["train_frames"]
    tr_a = buf["train_actions"]
    va_f = buf["val_frames"]
    va_a = buf["val_actions"]
    n_ep, t_tot = tr_f.shape[0], tr_f.shape[1]

    torch.manual_seed(seed + 778)
    idm = FrozenIDM(buf["action_type"], buf["action_dim"]).to(device)
    opt = torch.optim.AdamW(idm.parameters(), lr=1e-3, weight_decay=1e-4)
    idm.train()
    for _ in range(idm_steps):
        e = torch.randint(0, n_ep, (64,), generator=gen)
        t = torch.randint(0, t_tot - 1, (64,), generator=gen)
        xt = tr_f[e, t].to(device)
        xtp1 = tr_f[e, t + 1].to(device)
        at = tr_a[e, t].to(device)
        pred = idm(xt, xtp1)
        loss = F.cross_entropy(pred, at.long()) if buf["action_type"] == "discrete" else F.mse_loss(pred, at.float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    idm.eval()
    for p in idm.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        vt = va_f[:, :-1].reshape(-1, 3, 64, 64).to(device)
        vtp1 = va_f[:, 1:].reshape(-1, 3, 64, 64).to(device)
        va_pred = [idm(vt[s : s + 256], vtp1[s : s + 256]).cpu() for s in range(0, vt.shape[0], 256)]
        va_pred_t = torch.cat(va_pred, dim=0)
        if buf["action_type"] == "discrete":
            idm_real_val = float((va_pred_t.argmax(dim=-1) == va_a.reshape(-1).long()).float().mean().item())
        else:
            va_act = va_a.reshape(-1, buf["action_dim"]).float()
            ss_res = float(((va_pred_t - va_act) ** 2).sum().item())
            ss_tot = float(((va_act - va_act.mean(dim=0, keepdim=True)) ** 2).sum().item())
            idm_real_val = float(1.0 - ss_res / max(ss_tot, 1e-8))

    out: dict[str, Any] = {
        "idm": idm,
        "idm_real_val_ceiling": round(idm_real_val, 4),
        "state_probe": None,
        "state_probe_real_val_r2": None,
    }

    if buf["is_dmc"]:
        tr_s = buf["train_states"]
        va_s = buf["val_states"]
        state_dim = int(tr_s.shape[-1])
        s_mean = tr_s.reshape(-1, state_dim).mean(dim=0)
        s_std = tr_s.reshape(-1, state_dim).std(dim=0).clamp(min=1e-4)

        torch.manual_seed(seed + 779)
        probe = FrozenStateProbe(state_dim).to(device)
        opt_p = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-4)
        probe.train()
        s_mean_d, s_std_d = s_mean.to(device), s_std.to(device)
        for _ in range(state_steps):
            e = torch.randint(0, n_ep, (64,), generator=gen)
            t = torch.randint(0, t_tot, (64,), generator=gen)
            xt = tr_f[e, t].to(device)
            st = (tr_s[e, t].to(device) - s_mean_d) / s_std_d
            loss = F.mse_loss(probe(xt), st)
            opt_p.zero_grad(set_to_none=True)
            loss.backward()
            opt_p.step()
        probe.eval()
        for p in probe.parameters():
            p.requires_grad_(False)

        with torch.no_grad():
            vf = va_f.reshape(-1, 3, 64, 64).to(device)
            vp_t = torch.cat([probe(vf[s : s + 256]).cpu() for s in range(0, vf.shape[0], 256)], dim=0)
            vt_norm = (va_s.reshape(-1, state_dim) - s_mean) / s_std
            ss_res = float(((vp_t - vt_norm) ** 2).sum().item())
            ss_tot = float(((vt_norm - vt_norm.mean(dim=0, keepdim=True)) ** 2).sum().item())
            probe_r2 = float(1.0 - ss_res / max(ss_tot, 1e-8))
        out["state_probe"] = probe
        out["state_mean"] = s_mean
        out["state_std"] = s_std
        out["state_probe_real_val_r2"] = round(probe_r2, 4)

    return out


def _train_arm(
    buf: dict[str, Any],
    arm: ArmSpec,
    device: torch.device,
    seed: int,
    train_steps: int,
    batch_size: int,
    lr: float = 6e-4,
) -> tuple[DiamondEDMUNet, dict[str, Any]]:
    is_split = arm.mode not in ("cond_edm", "noise_aug")
    # 2 warmup steps for CUDA kernel caching outside timing
    torch.manual_seed(seed)
    tmp_m = DiamondEDMUNet(
        n_hist=N_HIST,
        action_type=buf["action_type"],
        action_dim=buf["action_dim"],
        use_band_emb=arm.use_band_emb,
        use_ctx_noise_emb=arm.use_ctx_noise_emb,
    ).to(device)
    tmp_opt = torch.optim.AdamW(tmp_m.parameters(), lr=lr, weight_decay=1e-4)
    w_gen = torch.Generator().manual_seed(seed + 10)
    w_ng = torch.Generator(device=device).manual_seed(seed + 11)
    w_rng = np.random.default_rng(seed + 12)
    tmp_m.train()
    for _ in range(2):
        xh, act, xt = _sample_train_batch(buf, batch_size, device, w_gen)
        loss, _ = edm_training_loss(tmp_m, xh, act, xt, arm, rng_np=w_rng, gen=w_ng)
        tmp_opt.zero_grad(set_to_none=True)
        loss.backward()
        tmp_opt.step()
    del tmp_m, tmp_opt

    # Fresh deterministic initialization for exact parity across all arms
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = DiamondEDMUNet(
        n_hist=N_HIST,
        action_type=buf["action_type"],
        action_dim=buf["action_dim"],
        use_band_emb=arm.use_band_emb,
        use_ctx_noise_emb=arm.use_ctx_noise_emb,
    ).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    param_count = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_steps, eta_min=lr * 0.1)

    batch_gen = torch.Generator().manual_seed(seed + 1000)
    noise_gen = torch.Generator(device=device).manual_seed(seed + 2000)
    sigma_rng = np.random.default_rng(seed + 3000)

    torch.cuda.synchronize(device)
    t_start = time.perf_counter()
    losses = []
    fine_fracs = []
    ema_decay = 0.99
    model.train()
    for step in range(train_steps):
        xh, act, xt = _sample_train_batch(buf, batch_size, device, batch_gen)
        loss, f_frac = edm_training_loss(model, xh, act, xt, arm, rng_np=sigma_rng, gen=noise_gen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        fine_fracs.append(f_frac)
        if step >= 40:
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(ema_decay).add_(pm, alpha=1.0 - ema_decay)
        else:
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.copy_(pm)
        if step >= train_steps - 50:
            losses.append(float(loss.item()))

    torch.cuda.synchronize(device)
    train_s = time.perf_counter() - t_start
    ema_model.eval()
    mean_fine_act = float(np.mean(fine_fracs))
    # P0-2 HARD ASSERTION: band-split arms MUST activate fine band during training (> 0.15)!
    if is_split:
        assert mean_fine_act > 0.15, f"P0-2 FATAL: {arm.name} train fine-band activation={mean_fine_act:.4f} <= 0.15!"

    return ema_model, {
        "param_count": int(param_count),
        "train_steps": int(train_steps),
        "batch_size": int(batch_size),
        "sigma_offset_noise": float(arm.sigma_offset_noise),
        "train_wall_s": round(train_s, 3),
        "train_ms_per_step": round(1000.0 * train_s / max(1, train_steps), 3),
        "train_fine_band_activation_frac": round(mean_fine_act, 4),
        "final50_loss": round(float(np.mean(losses)), 5),
    }


@torch.no_grad()
def _measure_mechanism_diagnostics(
    model: DiamondEDMUNet,
    buf: dict[str, Any],
    arm: ArmSpec,
    sigmas: list[float],
    device: torch.device,
    seed: int,
    eval_param_override: float | None = None,
) -> dict[str, Any]:
    va_f = buf["val_frames"]
    va_a = buf["val_actions"]
    n_va = va_f.shape[0]
    t0 = N_HIST
    x_hist = va_f[:, :t0].to(device)
    acts = va_a[:, :t0].to(device)
    st_mask = buf["val_static_mask"].to(device)[:, None, :, :].float()
    st_denom = torch.clamp(st_mask.sum() * 3.0, min=1.0)

    gen0 = torch.Generator(device=device).manual_seed(seed + 5000)
    z0 = torch.randn((n_va, 3, 64, 64), device=device, generator=gen0, dtype=torch.float32)

    g_a = torch.Generator(device=device).manual_seed(seed + 5001)
    pred_clean, _ = sample_next_frame_pf_ode(model, x_hist, acts, arm, sigmas, z0, gen=g_a, eval_param_override=eval_param_override)

    # 1. Persistent static drift (+0.15 across all L context frames)
    delta_mag = 0.15
    x_hist_persist = torch.clamp(x_hist + delta_mag * st_mask[:, None, :, :, :], -1.0, 1.0)
    g_b = torch.Generator(device=device).manual_seed(seed + 5001)
    pred_persist, _ = sample_next_frame_pf_ode(model, x_hist_persist, acts, arm, sigmas, z0, gen=g_b, eval_param_override=eval_param_override)
    static_perturb_persist = float((((pred_persist - pred_clean).abs() * st_mask).sum() / st_denom).item() / delta_mag)

    # 2. Sub-threshold flicker (±0.025, |diff|=0.05 < tau=0.06)
    flick_mag = 0.025
    signs = torch.tensor([-1.0, 1.0, -1.0, 1.0], device=device, dtype=torch.float32).view(1, N_HIST, 1, 1, 1)
    x_hist_flick = torch.clamp(x_hist + flick_mag * signs * st_mask[:, None, :, :, :], -1.0, 1.0)
    g_c = torch.Generator(device=device).manual_seed(seed + 5001)
    pred_flick, _ = sample_next_frame_pf_ode(model, x_hist_flick, acts, arm, sigmas, z0, gen=g_c, eval_param_override=eval_param_override)
    flicker_perturb_persist = float((((pred_flick - pred_clean).abs() * st_mask).sum() / st_denom).item() / flick_mag)

    # 3. Direct fine-band directional context Jacobian at sigma=0.18 and sigma=0.05
    jac_out: dict[str, float] = {}
    x_next_gt = va_f[:, t0].to(device)
    eps_j = 0.05
    x_hist_j = torch.clamp(x_hist + eps_j * st_mask[:, None, :, :, :], -1.0, 1.0)
    for s_val, tag in ((0.18, "fine_ctx_jacobian_s018"), (0.05, "fine_ctx_jacobian_s005")):
        sig_t = torch.full((n_va,), s_val, device=device, dtype=torch.float32)
        y_n = x_next_gt + s_val * z0
        g1 = torch.Generator(device=device).manual_seed(seed + 5010)
        c1, b1, cn1, _ = build_conditioning(x_hist, sig_t, arm, training=False, gen=g1, eval_param_override=eval_param_override)
        d1 = model.denoise(y_n, sig_t, c1, acts, band_id=b1, ctx_noise=cn1)

        g2 = torch.Generator(device=device).manual_seed(seed + 5010)
        c2, b2, cn2, _ = build_conditioning(x_hist_j, sig_t, arm, training=False, gen=g2, eval_param_override=eval_param_override)
        d2 = model.denoise(y_n, sig_t, c2, acts, band_id=b2, ctx_noise=cn2)
        jac = float((((d2 - d1).abs() * st_mask).sum() / st_denom).item() / eps_j)
        jac_out[tag] = round(jac, 4)

    return {
        "static_perturb_persist": round(static_perturb_persist, 4),
        "flicker_perturb_persist": round(flicker_perturb_persist, 4),
        **jac_out,
    }


def _reacher_red_target_metrics(pred_seq: torch.Tensor, gt_frame0: torch.Tensor) -> dict[str, float]:
    """
    P0-3 Killer Metric on DMC reacher_hard:
    Red target sphere is stationary per episode (varying across episodes = continuous multi-modal identity!).
    Detect red target via redness score R - 0.5*(G + B) > 0.35 in [-1, 1] RGB.
    Returns pixel centroid error (px) & target survival rate (%) at H=50 and H=100.
    """
    n_va = gt_frame0.shape[0]
    yy, xx = torch.meshgrid(
        torch.arange(64, device=pred_seq.device, dtype=torch.float32),
        torch.arange(64, device=pred_seq.device, dtype=torch.float32),
        indexing="ij",
    )

    def _detect_centroid(imgs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # imgs: (..., 3, 64, 64) in [-1, 1]
        redness = imgs[..., 0, :, :] - 0.5 * (imgs[..., 1, :, :] + imgs[..., 2, :, :])
        w = torch.clamp(redness - 0.35, min=0.0)
        mass = w.sum(dim=(-2, -1))
        present = mass > 1.0
        cx = (w * xx).sum(dim=(-2, -1)) / torch.clamp(mass, min=1e-6)
        cy = (w * yy).sum(dim=(-2, -1)) / torch.clamp(mass, min=1e-6)
        return torch.stack([cx, cy], dim=-1), present

    gt_xy, gt_ok = _detect_centroid(gt_frame0)  # (N_va, 2), (N_va,)
    out: dict[str, float] = {"gt_target_detected_eps": int(gt_ok.sum().item())}
    for tag, t_lo, t_hi in (("h50", 20, 50), ("h100", 70, 100)):
        p_xy, p_ok = _detect_centroid(pred_seq[:, t_lo:t_hi])  # (N_va, W, 2), (N_va, W)
        valid_gt = gt_ok[:, None].expand_as(p_ok)
        surv = float(100.0 * (p_ok & valid_gt).float().sum().item() / max(1.0, valid_gt.float().sum().item()))
        dists = torch.linalg.norm(p_xy - gt_xy[:, None, :], dim=-1)
        both = p_ok & valid_gt
        err_px = float(dists[both].mean().item()) if bool(both.any().item()) else 64.0
        out[f"target_survival_{tag}_pct"] = round(surv, 2)
        out[f"target_pos_err_px_{tag}"] = round(err_px, 3)
    return out


def _breakout_brick_iou_metrics(pred_seq: torch.Tensor, gt_seq: torch.Tensor) -> dict[str, float]:
    """
    P0-3 Killer Metric on Atari Breakout:
    Static/quasi-static brick wall layout IoU in rows y in [16..34] at H=50 and H=100.
    Bricks are colored (bright non-black pixels inside the brick wall band).
    """
    out: dict[str, float] = {}
    for tag, t_lo, t_hi in (("h50", 20, 50), ("h100", 70, 100)):
        # Brick band y=[16:34], x=[4:60] (excludes side walls)
        p_band = pred_seq[:, t_lo:t_hi, :, 16:34, 4:60]
        g_band = gt_seq[:, t_lo:t_hi, :, 16:34, 4:60]
        # Colored brick pixel: max RGB > -0.55 (black background is near -1.0)
        p_mask = p_band.amax(dim=2) > -0.55
        g_mask = g_band.amax(dim=2) > -0.55
        inter = (p_mask & g_mask).float().sum(dim=(-2, -1))
        union = (p_mask | g_mask).float().sum(dim=(-2, -1))
        iou = float((inter / torch.clamp(union, min=1.0)).mean().item())
        out[f"brick_layout_iou_{tag}"] = round(iou, 4)
    return out


@torch.no_grad()
def _evaluate_rollout(
    model: DiamondEDMUNet,
    buf: dict[str, Any],
    probes: dict[str, Any],
    arm: ArmSpec,
    sigmas: list[float],
    device: torch.device,
    seed: int,
    horizon: int = 100,
    eval_param_override: float | None = None,
) -> dict[str, Any]:
    va_f = buf["val_frames"]
    va_a = buf["val_actions"]
    va_s = buf["val_states"]
    n_va = va_f.shape[0]
    assert va_f.shape[1] >= N_HIST + horizon

    crn_gen = torch.Generator(device=device).manual_seed(seed + 9000)
    init_noises = torch.randn((horizon, n_va, 3, 64, 64), device=device, generator=crn_gen, dtype=torch.float32)

    x_hist = va_f[:, :N_HIST].to(device).clone()
    preds = []
    fine_act_acc = []

    eval_gen = torch.Generator(device=device).manual_seed(seed + 9100)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for step in range(horizon):
        acts_step = va_a[:, step : step + N_HIST].to(device)
        x_next, f_frac = sample_next_frame_pf_ode(
            model,
            x_hist,
            acts_step,
            arm,
            sigmas,
            init_noises[step],
            gen=eval_gen,
            eval_param_override=eval_param_override,
        )
        preds.append(x_next)
        fine_act_acc.append(f_frac)
        x_hist = torch.cat([x_hist[:, 1:], x_next[:, None]], dim=1)
    torch.cuda.synchronize(device)
    rollout_s = time.perf_counter() - t0

    mean_eval_fine_act = float(np.mean(fine_act_acc))
    if arm.mode not in ("cond_edm", "noise_aug") and any(s <= arm.sigma_cut + 1e-12 for s in sigmas[:-1]):
        assert mean_eval_fine_act > 0.0, f"P0-2 FATAL: {arm.name} eval fine-band activation=0!"

    pred_seq = torch.stack(preds, dim=1)  # (N_va, H, 3, 64, 64)
    gt_seq = va_f[:, N_HIST : N_HIST + horizon].to(device)
    gt_f0 = va_f[:, N_HIST - 1].to(device)
    st_mask = buf["val_static_mask"].to(device)[:, None, None, :, :].float()
    st_cnt = torch.clamp(st_mask.sum() * 3.0, min=1.0)

    def _window_metrics(t_lo: int, t_hi: int) -> dict[str, float]:
        p_w = pred_seq[:, t_lo:t_hi]
        g_w = gt_seq[:, t_lo:t_hi]
        p_flat = p_w.reshape(-1, 3, 64, 64)
        g_flat = g_w.reshape(-1, 3, 64, 64)
        psnr = compute_psnr_db(p_flat, g_flat)
        ms_ssim_d = compute_ms_ssim_dist(p_flat, g_flat)
        lap_l1 = compute_laplacian_perceptual_l1(p_flat, g_flat)
        full_mse = float(F.mse_loss(p_flat, g_flat).item())
        bg_mse = float((((p_w - g_w) ** 2) * st_mask).sum().item() / (st_cnt.item() * (t_hi - t_lo)))
        ch_diff = ((p_w - g_w) * st_mask).sum(dim=(0, 1, 3, 4)) / torch.clamp(st_mask.sum() * (t_hi - t_lo), min=1.0)
        color_drift = float(ch_diff.abs().mean().item())
        # P0-3: Static background identity correlation Corr(pred_bg_t, gt_bg_0)
        st_bool = buf["val_static_mask"].to(device)[:, None, :, :].expand(-1, 3, -1, -1)
        p_bg_mean = p_w.mean(dim=1)[st_bool]
        g_bg_0 = gt_f0[st_bool]
        bg_corr = compute_pearson_corr(p_bg_mean, g_bg_0)
        return {
            "psnr_db": round(psnr, 4),
            "ms_ssim_dist": round(ms_ssim_d, 5),
            "lap_perc_l1": round(lap_l1, 5),
            "full_mse": round(full_mse, 6),
            "static_bg_mse": round(bg_mse, 6),
            "static_color_drift": round(color_drift, 5),
            "bg_identity_corr": round(bg_corr, 4),
        }

    m_h50 = _window_metrics(20, 50)
    m_h100 = _window_metrics(70, 100)

    # --- P0-3: Static Multi-Modal Identity Metrics ---
    if buf["is_dmc"]:
        identity_extra = _reacher_red_target_metrics(pred_seq, gt_f0)
    else:
        identity_extra = _breakout_brick_iou_metrics(pred_seq, gt_seq)

    # --- Small Moving Target / Sprite Survival ---
    gt_bg = va_f.median(dim=1).values.to(device)
    play_mask = torch.ones((1, 1, 64, 64), device=device, dtype=torch.bool)
    if not buf["is_dmc"]:
        play_mask[:, :, :8, :] = False
    pm = play_mask[:, 0]

    pred_mot_h100 = (pred_seq[:, 51:100] - pred_seq[:, 50:99]).abs().amax(dim=2)
    gt_mot_h100 = (gt_seq[:, 51:100] - gt_seq[:, 50:99]).abs().amax(dim=2)
    pred_fg_h100 = (pred_seq[:, 51:100] - gt_bg[:, None]).abs().amax(dim=2)
    gt_fg_h100 = (gt_seq[:, 51:100] - gt_bg[:, None]).abs().amax(dim=2)

    pred_sprite_px = ((pred_fg_h100 > 0.15) & (pred_mot_h100 > 0.12) & pm[:, None]).float().sum(dim=(2, 3))
    gt_sprite_px = ((gt_fg_h100 > 0.15) & (gt_mot_h100 > 0.12) & pm[:, None]).float().sum(dim=(2, 3))
    gt_has_sprite = gt_sprite_px >= 2.0
    if bool(gt_has_sprite.any().item()):
        alive = (pred_sprite_px >= 2.0) & (pred_sprite_px <= 600.0) & gt_has_sprite
        sprite_survival_h100_pct = float(100.0 * alive.float().sum().item() / gt_has_sprite.float().sum().item())
    else:
        sprite_survival_h100_pct = 0.0

    # --- P0-3: Slowest 20% Frame Tracking Error (directly stress-testing tau=0.06 truncation!) ---
    gt_step_mot = (gt_seq[:, 1:50] - gt_seq[:, :49]).abs().mean(dim=(2, 3, 4))  # (N_va, 49)
    q20 = torch.quantile(gt_step_mot.reshape(-1), 0.20)
    slow20_mask = gt_step_mot <= q20  # (N_va, 49)
    # Foreground pixels on those slow-20% frames
    g_fg_50 = (gt_seq[:, 1:50] - gt_bg[:, None]).abs().amax(dim=2) > 0.08  # (N_va, 49, 64, 64)
    p_err_50 = ((pred_seq[:, 1:50] - gt_seq[:, 1:50]) ** 2).mean(dim=2)  # (N_va, 49, 64, 64)
    slow_fg = slow20_mask[:, :, None, None] & g_fg_50 & pm[:, None]
    if bool(slow_fg.any().item()):
        slow20_fg_mse_h50 = float(p_err_50[slow_fg].mean().item())
    else:
        slow20_fg_mse_h50 = float(p_err_50[slow20_mask].mean().item())
    slow20_frame_mse_h50 = float(p_err_50[slow20_mask].mean().item())

    # Low-contrast moving foreground recall at H=1..50
    g_fg = (gt_seq[:, 1:50] - gt_bg[:, None]).abs().amax(dim=2)
    g_mot = (gt_seq[:, 1:50] - gt_seq[:, :49]).abs().amax(dim=2)
    p_fg = (pred_seq[:, 1:50] - gt_bg[:, None]).abs().amax(dim=2)
    dim_mask = (g_fg > 0.08) & (g_fg < 0.65) & (g_mot > 0.06) & pm[:, None]
    if not bool(dim_mask.any().item()):
        dim_mask = (g_fg > 0.08) & (g_mot > 0.06) & pm[:, None]
    low_contrast_fg_recall_h50_pct = (
        float(100.0 * ((p_fg > 0.06) & dim_mask).float().sum().item() / dim_mask.float().sum().item())
        if bool(dim_mask.any().item())
        else 0.0
    )

    gt_dyn_e = float((gt_seq[:, 51:100] - gt_seq[:, 50:99]).abs().mean().item())
    pred_dyn_e = float((pred_seq[:, 51:100] - pred_seq[:, 50:99]).abs().mean().item())
    dyn_energy_ratio_h100 = float(pred_dyn_e / max(gt_dyn_e, 1e-6))

    # --- Frozen IDM Action-Following ---
    idm = probes["idm"]
    def _idm_score(t_lo: int, t_hi: int) -> float:
        xt = pred_seq[:, t_lo : t_hi - 1].reshape(-1, 3, 64, 64)
        xtp1 = pred_seq[:, t_lo + 1 : t_hi].reshape(-1, 3, 64, 64)
        at = va_a[:, N_HIST + t_lo : N_HIST + t_hi - 1]
        pa = torch.cat([idm(xt[s : s + 256], xtp1[s : s + 256]).cpu() for s in range(0, xt.shape[0], 256)], dim=0)
        if buf["action_type"] == "discrete":
            return float((pa.argmax(dim=-1) == at.reshape(-1).long()).float().mean().item())
        at_f = at.reshape(-1, buf["action_dim"]).float()
        ss_res = float(((pa - at_f) ** 2).sum().item())
        ss_tot = float(((at_f - at_f.mean(dim=0, keepdim=True)) ** 2).sum().item())
        return float(1.0 - ss_res / max(ss_tot, 1e-8))

    idm_h50 = _idm_score(0, 50)
    idm_h100 = _idm_score(50, 100)

    # --- Counterfactual Action Sensitivity (12-step CRN paired opposite actions) ---
    cf_k = 12
    cf_gen = torch.Generator(device=device).manual_seed(seed + 9500)
    cf_noises = torch.randn((cf_k, n_va, 3, 64, 64), device=device, generator=cf_gen, dtype=torch.float32)
    h1 = va_f[:, :N_HIST].to(device).clone()
    h2 = va_f[:, :N_HIST].to(device).clone()
    for s in range(cf_k):
        a1 = va_a[:, s : s + N_HIST].to(device)
        a2 = (a1 + 1) % buf["action_dim"] if buf["action_type"] == "discrete" else -a1
        g1 = torch.Generator(device=device).manual_seed(seed + 9600 + s)
        g2 = torch.Generator(device=device).manual_seed(seed + 9600 + s)
        n1, _ = sample_next_frame_pf_ode(model, h1, a1, arm, sigmas, cf_noises[s], gen=g1, eval_param_override=eval_param_override)
        n2, _ = sample_next_frame_pf_ode(model, h2, a2, arm, sigmas, cf_noises[s], gen=g2, eval_param_override=eval_param_override)
        h1 = torch.cat([h1[:, 1:], n1[:, None]], dim=1)
        h2 = torch.cat([h2[:, 1:], n2[:, None]], dim=1)
    cf_action_div_l2 = float(torch.sqrt(F.mse_loss(h1[:, -1], h2[:, -1])).item())

    # --- Frozen State Probe R^2 (DMC only, overall + slowest-20% frames!) ---
    probe_r2_h50 = None
    probe_r2_h100 = None
    probe_r2_slow20 = None
    if probes["state_probe"] is not None:
        sp = probes["state_probe"]
        s_mean = probes["state_mean"]
        s_std = probes["state_std"]
        state_dim = int(va_s.shape[-1])

        def _probe_r2_slice(t_lo: int, t_hi: int) -> float:
            pf = pred_seq[:, t_lo:t_hi].reshape(-1, 3, 64, 64)
            ps_t = torch.cat([sp(pf[s : s + 256]).cpu() for s in range(0, pf.shape[0], 256)], dim=0)
            gt_st = (va_s[:, N_HIST + t_lo : N_HIST + t_hi].reshape(-1, state_dim) - s_mean) / s_std
            ss_res = float(((ps_t - gt_st) ** 2).sum().item())
            ss_tot = float(((gt_st - gt_st.mean(dim=0, keepdim=True)) ** 2).sum().item())
            return float(1.0 - ss_res / max(ss_tot, 1e-8))

        probe_r2_h50 = round(_probe_r2_slice(20, 50), 4)
        probe_r2_h100 = round(_probe_r2_slice(70, 100), 4)

        # Slowest-20% frame state R^2
        pf_50 = pred_seq[:, 1:50][slow20_mask]
        if pf_50.shape[0] >= 4:
            ps_slow = torch.cat([sp(pf_50[s : s + 256]).cpu() for s in range(0, pf_50.shape[0], 256)], dim=0)
            gt_slow = (va_s[:, N_HIST + 1 : N_HIST + 50][slow20_mask.cpu()] - s_mean) / s_std
            ss_res = float(((ps_slow - gt_slow) ** 2).sum().item())
            ss_tot = float(((gt_slow - gt_slow.mean(dim=0, keepdim=True)) ** 2).sum().item())
            probe_r2_slow20 = round(float(1.0 - ss_res / max(ss_tot, 1e-8)), 4)

    return {
        "nfe_per_frame": len(sigmas) - 1,
        "sigmas": [round(x, 5) for x in sigmas],
        "eval_fine_band_activation_frac": round(mean_eval_fine_act, 4),
        "rollout_wall_s_all_eps": round(rollout_s, 4),
        "rollout_ms_per_ep_h100": round(1000.0 * rollout_s / max(1, n_va), 3),
        "h50": m_h50,
        "h100": m_h100,
        "identity": identity_extra,
        "sprite_survival_h100_pct": round(sprite_survival_h100_pct, 2),
        "low_contrast_fg_recall_h50_pct": round(low_contrast_fg_recall_h50_pct, 2),
        "slow20_fg_mse_h50": round(slow20_fg_mse_h50, 6),
        "slow20_frame_mse_h50": round(slow20_frame_mse_h50, 6),
        "dyn_energy_ratio_h100": round(dyn_energy_ratio_h100, 4),
        "idm_score_h50": round(idm_h50, 4),
        "idm_score_h100": round(idm_h100, 4),
        "cf_action_div_l2": round(cf_action_div_l2, 5),
        "probe_state_r2_h50": probe_r2_h50,
        "probe_state_r2_h100": probe_r2_h100,
        "probe_state_r2_slow20": probe_r2_slow20,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--envs", type=str, default="atari_breakout,dmc_reacher_hard")
    ap.add_argument("--seeds", type=str, default="101")
    ap.add_argument("--train_steps", type=int, default=800)
    ap.add_argument("--batch_size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--horizon", type=int, default=100)
    ap.add_argument("--nfe", type=int, default=4)
    ap.add_argument("--max_gpuh", type=float, default=0.115)
    ap.add_argument("--prior_gpuh", type=float, default=0.008)
    args = ap.parse_args()

    fp32_info = tier1_harness.enforce_strict_fp32(seed=101, deterministic=True)
    assert fp32_info["cuda_available"], "CUDA GPU is required"
    assert fp32_info["tf32_matmul"] is False and fp32_info["tf32_cudnn"] is False
    device = torch.device("cuda:0")

    env_list = [e.strip() for e in args.envs.split(",") if e.strip()]
    seed_list = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    selected_arms = list(PHASE0_ARMS)

    schedule_audit = audit_diamond_schedules(sigma_cut=0.18)
    data_dir = Path(args.data_dir)
    t_global_start = time.perf_counter()

    results: dict[str, Any] = {
        "experiment_id": "AR111-01_Phase0_0_SplitBand_WM_P0Patched",
        "fp32_hardware": fp32_info,
        "config": {
            "envs": env_list,
            "seeds": seed_list,
            "train_steps": args.train_steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "horizon": args.horizon,
            "primary_nfe": args.nfe,
            "n_hist": N_HIST,
            "sigma_cut": 0.18,
            "tau": 0.06,
            "p_fine_train": 0.25,
            "uint8_feedback_quantized": True,
            "max_gpuh_guard": args.max_gpuh,
            "prior_gpuh": args.prior_gpuh,
        },
        "schedule_audit": schedule_audit,
        "harness_checks": {},
        "runs": {},
    }

    karras_primary = karras_schedule(args.nfe)
    splitband_primary = calibrated_splitband_schedule(args.nfe, sigma_cut=0.18)
    karras_k3 = karras_schedule(3)
    splitband_k3 = calibrated_splitband_schedule(3, sigma_cut=0.18)

    budget_exceeded = False
    for env_key in env_list:
        buf = _load_env_buffer(data_dir, env_key)

        obs_by_arm = {arm.name: buf["val_frames"][:, :N_HIST].numpy() for arm in selected_arms}
        t0_check = tier1_harness.assert_zero_t0_leakage(obs_by_arm, atol=1e-6, window_name=f"{env_key}_t0_context")

        arm_cfgs = {
            arm.name: {
                "action_dim": buf["action_dim"],
                "obs_dim": 64 * 64 * 3,
                "max_steps": args.horizon,
                "action_limit": 1.0 if buf["action_type"] == "continuous" else float(buf["action_dim"] - 1),
                "control_hz": 15 if not buf["is_dmc"] else 25,
            }
            for arm in selected_arms
        }
        parity_check = tier1_harness.assert_arm_parity(arm_cfgs)
        results["harness_checks"][env_key] = {"t0_leakage": t0_check, "arm_parity": parity_check}
        results["runs"][env_key] = {}

        for seed in seed_list:
            elapsed_gpuh = args.prior_gpuh + (time.perf_counter() - t_global_start) / 3600.0
            if elapsed_gpuh >= args.max_gpuh:
                budget_exceeded = True
                break

            print(f"\n=== ENV={env_key} SEED={seed} (cum={elapsed_gpuh:.4f} GPUh) ===", flush=True)
            probes = _train_frozen_probes(buf, device=device, seed=seed)
            env_seed_rec: dict[str, Any] = {
                "probe_ceilings": {
                    "idm_real_val": probes["idm_real_val_ceiling"],
                    "state_probe_real_val_r2": probes["state_probe_real_val_r2"],
                },
                "arms": {},
                "k3_strict_1x_nfe": {},
                "offset_noise_03_check": {},
            }

            b0_train_ms = None
            b0_rollout_ms = None

            # Include P0-2 sigma_offset_noise=0.3 diagnostic arm on DMC reacher_hard
            arms_for_env = list(selected_arms)
            if buf["is_dmc"]:
                arms_for_env.append(
                    ArmSpec(
                        name="Ours_SplitBand_Offset03",
                        mode="splitband",
                        sigma_cut=0.18,
                        tau=0.06,
                        p_fine_train=0.25,
                        sigma_offset_noise=0.30,
                        use_band_emb=True,
                        default_grid_kind="splitband",
                    )
                )

            for arm in arms_for_env:
                elapsed_gpuh = args.prior_gpuh + (time.perf_counter() - t_global_start) / 3600.0
                if elapsed_gpuh >= args.max_gpuh:
                    print(f"[BUDGET GUARD] Reached {elapsed_gpuh:.4f} GPUh before {arm.name}", flush=True)
                    budget_exceeded = True
                    break

                model, train_info = _train_arm(
                    buf,
                    arm,
                    device=device,
                    seed=seed,
                    train_steps=args.train_steps,
                    batch_size=args.batch_size,
                    lr=args.lr,
                )
                primary_sigmas = karras_primary if arm.default_grid_kind == "karras" else splitband_primary
                mech = _measure_mechanism_diagnostics(model, buf, arm, primary_sigmas, device=device, seed=seed)
                ev = _evaluate_rollout(model, buf, probes, arm, primary_sigmas, device=device, seed=seed, horizon=args.horizon)

                if arm.name == "B0_CondEDM":
                    b0_train_ms = train_info["train_ms_per_step"]
                    b0_rollout_ms = ev["rollout_ms_per_ep_h100"]

                arm_rec: dict[str, Any] = {
                    "train": train_info,
                    "mechanism": mech,
                    "eval": ev,
                }
                if b0_train_ms is not None:
                    arm_rec["systems_parity"] = {
                        "train_wall_ratio_vs_b0": round(train_info["train_ms_per_step"] / max(b0_train_ms, 1e-6), 4),
                        "rollout_wall_ratio_vs_b0": round(ev["rollout_ms_per_ep_h100"] / max(b0_rollout_ms or 1.0, 1e-6), 4),
                    }

                if arm.name == "Ours_SplitBand_Offset03":
                    env_seed_rec["offset_noise_03_check"] = arm_rec
                else:
                    env_seed_rec["arms"][arm.name] = arm_rec

                id_str = (
                    f"tgtSurv={ev['identity']['target_survival_h100_pct']:5.1f}% tgtErr={ev['identity']['target_pos_err_px_h100']:4.1f}px"
                    if buf["is_dmc"]
                    else f"brickIoU={ev['identity']['brick_layout_iou_h100']:.3f}"
                )
                print(
                    f"  [{arm.name:26s}] {train_info['train_wall_s']:4.1f}s ({train_info['train_ms_per_step']:4.1f}ms/st) "
                    f"fineAct={train_info['train_fine_band_activation_frac']:.2f} "
                    f"H100: PSNR={ev['h100']['psnr_db']:5.2f} bgMSE={ev['h100']['static_bg_mse']:.5f} "
                    f"bgCorr={ev['h100']['bg_identity_corr']:+.3f} {id_str} "
                    f"spr={ev['sprite_survival_h100_pct']:5.1f}% slow20MSE={ev['slow20_fg_mse_h50']:.5f} "
                    f"persist={mech['static_perturb_persist']:.3f} jac18={mech['fine_ctx_jacobian_s018']:.3f} "
                    f"stR2={ev['probe_state_r2_h100']}/{ev['probe_state_r2_slow20']}",
                    flush=True,
                )

                # Zero-training-cost sibling evaluations:
                if arm.name == "B0_CondEDM":
                    mech_mg = _measure_mechanism_diagnostics(model, buf, arm, splitband_primary, device=device, seed=seed)
                    ev_mg = _evaluate_rollout(model, buf, probes, arm, splitband_primary, device=device, seed=seed, horizon=args.horizon)
                    env_seed_rec["arms"]["Veto1e_CondEDM_MatchedGrid"] = {
                        "train": {**train_info, "shared_weights_from": "B0_CondEDM"},
                        "mechanism": mech_mg,
                        "eval": ev_mg,
                        "systems_parity": {
                            "train_wall_ratio_vs_b0": 1.0,
                            "rollout_wall_ratio_vs_b0": round(ev_mg["rollout_ms_per_ep_h100"] / max(b0_rollout_ms or 1.0, 1e-6), 4),
                        },
                    }
                    # Strict K=3 (1.00x official DIAMOND NFE)
                    env_seed_rec["k3_strict_1x_nfe"]["B0_karras_K3"] = _evaluate_rollout(model, buf, probes, arm, karras_k3, device=device, seed=seed, horizon=args.horizon)
                    env_seed_rec["k3_strict_1x_nfe"]["B0_splitbandGrid_K3"] = _evaluate_rollout(model, buf, probes, arm, splitband_k3, device=device, seed=seed, horizon=args.horizon)

                elif arm.name == "Veto1a_NoiseAug":
                    for c_val in (0.15, 0.25):
                        tag = f"Veto1a_NoiseAug_c{int(round(c_val*100)):02d}"
                        mech_c = _measure_mechanism_diagnostics(model, buf, arm, splitband_primary, device=device, seed=seed, eval_param_override=c_val)
                        ev_c = _evaluate_rollout(model, buf, probes, arm, splitband_primary, device=device, seed=seed, horizon=args.horizon, eval_param_override=c_val)
                        env_seed_rec["arms"][tag] = {
                            "train": {**train_info, "shared_weights_from": "Veto1a_NoiseAug", "eval_ctx_sigma": c_val},
                            "mechanism": mech_c,
                            "eval": ev_c,
                        }

                elif arm.name == "Veto1h_FineBandNoiseAug":
                    for c_val in (0.25, 0.50):
                        tag = f"Veto1h_FineBandNoiseAug_s{int(round(c_val*100)):02d}"
                        mech_c = _measure_mechanism_diagnostics(model, buf, arm, splitband_primary, device=device, seed=seed, eval_param_override=c_val)
                        ev_c = _evaluate_rollout(model, buf, probes, arm, splitband_primary, device=device, seed=seed, horizon=args.horizon, eval_param_override=c_val)
                        env_seed_rec["arms"][tag] = {
                            "train": {**train_info, "shared_weights_from": "Veto1h_FineBandNoiseAug", "eval_ctx_sigma": c_val},
                            "mechanism": mech_c,
                            "eval": ev_c,
                        }
                    env_seed_rec["k3_strict_1x_nfe"]["Veto1h_splitbandGrid_K3"] = _evaluate_rollout(model, buf, probes, arm, splitband_k3, device=device, seed=seed, horizon=args.horizon)

                elif arm.name == "Veto1j_FineBandStochDrop":
                    for p_val in (0.50, 0.90):
                        tag = f"Veto1j_FineBandStochDrop_p{int(round(p_val*100)):02d}"
                        mech_p = _measure_mechanism_diagnostics(model, buf, arm, splitband_primary, device=device, seed=seed, eval_param_override=p_val)
                        ev_p = _evaluate_rollout(model, buf, probes, arm, splitband_primary, device=device, seed=seed, horizon=args.horizon, eval_param_override=p_val)
                        env_seed_rec["arms"][tag] = {
                            "train": {**train_info, "shared_weights_from": "Veto1j_FineBandStochDrop", "eval_drop_p": p_val},
                            "mechanism": mech_p,
                            "eval": ev_p,
                        }

                elif arm.name in ("Veto1i_FineBandLowPass", "Veto1k_RawDiff_Tau0", "Ours_SplitBand_WM", "Hybrid_LP_Diff"):
                    env_seed_rec["k3_strict_1x_nfe"][f"{arm.name}_splitbandGrid_K3"] = _evaluate_rollout(
                        model, buf, probes, arm, splitband_k3, device=device, seed=seed, horizon=args.horizon
                    )
                    if arm.name == "Ours_SplitBand_WM":
                        env_seed_rec["k3_strict_1x_nfe"]["Ours_SplitBand_karras_K3"] = _evaluate_rollout(
                            model, buf, probes, arm, karras_k3, device=device, seed=seed, horizon=args.horizon
                        )

                del model
                torch.cuda.empty_cache()

            results["runs"][env_key][f"seed_{seed}"] = env_seed_rec
            if budget_exceeded:
                break
        if budget_exceeded:
            break

    total_s = time.perf_counter() - t_global_start
    total_gpuh = total_s / 3600.0
    results["accounting"] = {
        "this_run_gpu_s": round(total_s, 3),
        "this_run_gpuh": round(total_gpuh, 5),
        "prior_calib_gpuh": round(args.prior_gpuh, 5),
        "cumulative_gpuh": round(args.prior_gpuh + total_gpuh, 5),
        "budget_guard_triggered": bool(budget_exceeded),
    }

    sha = tier1_harness.atomic_write_json_no_bom(args.out, results)
    print(f"\n[DONE] gpu_s={total_s:.1f}s ({total_gpuh:.5f} GPUh, cum={args.prior_gpuh + total_gpuh:.5f} GPUh) sha256={sha[:16]} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
