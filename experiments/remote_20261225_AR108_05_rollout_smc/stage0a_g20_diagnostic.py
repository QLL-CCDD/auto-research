#!/usr/bin/env python3
"""Stage-0a G20 Anti-False-Negative Diagnostic for AR108-05 (RolloutSMC).

Runs 3 surgical, fast (<4 min total) diagnostics on RTX PRO 6000 96GB (strict fp32, allow_tf32=False):
  D1. DIAMOND Breakout Oracle Best-of-16 Support Ceiling (at s_churn in {0.0, 0.3, 0.8}):
      Checks whether frozen DIAMOND Breakout.pt actually has particle diversity / oracle test-time
      headroom at H=50, or collapses to a near-deterministic delta function (chi^2 = inf).
      Also checks multi-step offline negative bank (t=1..20 frozen self-rollouts) PhysAUC.
  D2. Push-T Properly-Reconstructing 64-Token AE (foreground-weighted L1 -> PSNR > 34dB, IoU > 0.90)
      + 64-Token Latent DiT-FM: measures Oracle Best-of-16 ceiling, B0, Veto1a_HighNFE, Veto1b_BoN,
      Veto1h_LocalSIR, Veto1i_LocalGreedyBoN, Veto1c_WAV, Abl_TermB_Only, RolloutSMC (K=8, K=16),
      and PhysAUC_within_generated!
  D3. Stochastic Multi-Body Billiards P0-2 Steelmen (Veto1h_LocalSIR_RN, Veto1i_LocalGreedyBoN_RN,
      Abl_TermB_Only_SMC vs RolloutSMC) on Indep R=16 runs & Oracle IDM!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import types
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

if "wandb" not in sys.modules:
    sys.modules["wandb"] = types.SimpleNamespace()
for _mod in ("torcheval", "torcheval.metrics", "torcheval.metrics.functional"):
    if _mod not in sys.modules:
        _m = types.ModuleType(_mod)
        if _mod.endswith("functional"):
            _m.multiclass_confusion_matrix = lambda *a, **k: None
        sys.modules[_mod] = _m

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
DIAMOND_SRC = os.path.join(SCRIPT_DIR, "diamond_src", "src")
if os.path.isdir(DIAMOND_SRC) and DIAMOND_SRC not in sys.path:
    sys.path.insert(0, DIAMOND_SRC)
REPO_COMMON = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "common"))
if os.path.isdir(REPO_COMMON) and REPO_COMMON not in sys.path:
    sys.path.insert(0, REPO_COMMON)

import tier1_harness as th
from billiards_env import BilliardsConfig, StochasticBilliardsSystem, energy_distance_batch, systematic_resample
from models.diffusion.diffusion_sampler import build_sigmas
from stage0a_part1_diamond_breakout import (
    collect_breakout_episodes,
    detect_breakout_objects,
    load_official_diamond_breakout,
    uint8_to_diamond,
)
from stage0a_part2_pusht_ditfm import (
    LatentCoupledContinuousIDM,
    LatentDiTFM,
    PixelOracleContinuousIDM,
    SpatialTokenAE,
    SpectralLatentRealismHead,
    calibrate_joint_rn_weights,
    collect_pusht_episodes,
    detect_pusht_objects,
    ditfm_finish_exact_reverse_sde,
    ditfm_sample_full,
    ditfm_sample_to_mid,
    u8_to_m11,
)


@torch.no_grad()
def diamond_sample_with_churn(denoiser, prev_obs, prev_act, num_steps=3, s_churn=0.0, generator=None):
    """Exact sigma_hat-fixed DIAMOND sampler with controllable stochastic churn."""
    device = prev_obs.device
    b, t, c, h, w = prev_obs.size()
    prev_obs_flat = prev_obs.reshape(b, t * c, h, w)
    sigmas = build_sigmas(num_steps, sigma_min=2e-3, sigma_max=5.0, rho=7, device=device)
    x = torch.randn((b, c, h, w), dtype=torch.float32, device=device, generator=generator)
    gamma_ = min(s_churn / max(len(sigmas) - 1, 1), 2.0 ** 0.5 - 1.0)
    for idx, (sigma, next_sigma) in enumerate(zip(sigmas[:-1], sigmas[1:])):
        if idx > 0 and gamma_ > 0.0:
            sigma_hat = sigma * (1.0 + gamma_)
            eps = torch.randn(x.shape, dtype=torch.float32, device=device, generator=generator)
            x = x + eps * (sigma_hat ** 2 - sigma ** 2).sqrt()
        else:
            sigma_hat = sigma
        denoised = denoiser.denoise(x, sigma_hat, prev_obs_flat, prev_act)
        d = (x - denoised) / sigma_hat
        x = x + d * (next_sigma - sigma_hat)
    return x.clamp(-1.0, 1.0)


@torch.no_grad()
def run_d1_diamond_oracle_ceiling(device: torch.device, seed: int = 101) -> Dict[str, Any]:
    print("\n=== D1: Official DIAMOND Breakout.pt Oracle Best-of-16 Support Ceiling (H=50) ===")
    ckpt = "/root/qll/ar-exp/AR108-05/checkpoints/diamond/atari_100k/models/Breakout.pt"
    denoiser, ac = load_official_diamond_breakout(ckpt, device)
    det_f, det_a = collect_breakout_episodes(ac, n_episodes=32, ep_len=50, seed=seed + 5000, device=device, sticky_prob=0.0)
    init_obs, init_act = det_f[:, :4], det_a[:, :4]
    seq_act, gt_obs = det_a[:, 3:53], det_f[:, 4:54]
    gt_m11 = uint8_to_diamond(gt_obs, device)
    gt_obj = detect_breakout_objects(gt_m11)

    out_d1: Dict[str, Any] = {}
    K = 16
    for churn in (0.0, 0.3, 0.8):
        gen = torch.Generator(device=device).manual_seed(seed + 100)
        N_ep, H = 32, 50
        all_end_frames = torch.zeros((N_ep, K, 5, 3, 64, 64), dtype=torch.float32)
        pix_stds = []
        for b0 in range(0, N_ep, 8):
            b1 = min(N_ep, b0 + 8)
            B = b1 - b0
            obs_buf = uint8_to_diamond(init_obs[b0:b1], device).unsqueeze(1).expand(B, K, 4, 3, 64, 64).clone()
            act_buf = torch.from_numpy(init_act[b0:b1]).to(device=device, dtype=torch.long).unsqueeze(1).expand(B, K, 4).clone()
            acts_h = torch.from_numpy(seq_act[b0:b1]).to(device=device, dtype=torch.long)
            for t in range(H):
                act_buf[:, :, -1] = acts_h[:, t].unsqueeze(1).expand(B, K)
                nx = diamond_sample_with_churn(
                    denoiser, obs_buf.reshape(B * K, 4, 3, 64, 64), act_buf.reshape(B * K, 4),
                    num_steps=3, s_churn=churn, generator=gen,
                ).reshape(B, K, 3, 64, 64)
                if t in (10, 30, 49):
                    pix_stds.append(float(nx.std(dim=1).mean().item()))
                if t >= 45:
                    all_end_frames[b0:b1, :, t - 45] = nx.cpu()
                obs_buf = obs_buf.roll(-1, dims=2)
                act_buf = act_buf.roll(-1, dims=2)
                obs_buf[:, :, -1] = nx

        # Compute per-particle H=46..50 PenErr and BallRecall -> compare Mean(K=16) vs Oracle Best-of-16!
        pr_obj = detect_breakout_objects(all_end_frames.to(device))  # [N, K, 5]
        gv = gt_obj["ball_vis"][:, 45:50].unsqueeze(1).expand(N_ep, K, 5)
        gxy = gt_obj["ball_xy"][:, 45:50].unsqueeze(1).expand(N_ep, K, 5, 2)
        pv = pr_obj["ball_vis"]
        pxy = pr_obj["ball_xy"]
        pen_mat = torch.where(pv, torch.norm(pxy - gxy, dim=-1), torch.full_like(gxy[..., 0], 32.0))
        # Per (ep, k) metrics over GT-visible frames
        ep_pen_k = []
        ep_rec_k = []
        for e in range(N_ep):
            m_e = gt_obj["ball_vis"][e, 45:50]  # [5]
            if m_e.any():
                ep_pen_k.append(pen_mat[e, :, m_e].mean(dim=-1))  # [K]
                ep_rec_k.append(pv[e, :, m_e].float().mean(dim=-1))  # [K]
        ep_pen_k = torch.stack(ep_pen_k, dim=0)  # [N_vis, K]
        ep_rec_k = torch.stack(ep_rec_k, dim=0)
        mean_pen = float(ep_pen_k.mean().item())
        oracle_min_pen = float(ep_pen_k.min(dim=-1).values.mean().item())
        mean_rec = float(ep_rec_k.mean().item())
        oracle_max_rec = float(ep_rec_k.max(dim=-1).values.mean().item())
        # Fraction of episodes where SOME particles drop ball and SOME keep ball (selection headroom!)
        any_keep = (ep_rec_k > 0.5).any(dim=-1)
        all_keep = (ep_rec_k > 0.5).all(dim=-1)
        frac_mixed = float((any_keep & (~all_keep)).float().mean().item())
        frac_all_drop = float((~any_keep).float().mean().item())

        res_c = {
            "mean_K16_pen_err_px": round(mean_pen, 3),
            "oracle_best_of_16_pen_err_px": round(oracle_min_pen, 3),
            "oracle_max_possible_cut_pct": round(100.0 * (mean_pen - oracle_min_pen) / max(mean_pen, 1e-6), 2),
            "mean_K16_ball_recall": round(mean_rec, 4),
            "oracle_best_of_16_ball_recall": round(oracle_max_rec, 4),
            "frac_episodes_mixed_keep_drop": round(frac_mixed, 4),
            "frac_episodes_all_16_drop_ball": round(frac_all_drop, 4),
            "inter_particle_pixel_std": round(float(np.mean(pix_stds)), 5),
        }
        out_d1[f"s_churn={churn}"] = res_c
        print(f"  [DIAMOND s_churn={churn}] {res_c}")
    return out_d1


def run_d2_pusht_clean_ae_and_ditfm(device: torch.device, seed: int = 101) -> Dict[str, Any]:
    print("\n=== D2: Push-T Properly Reconstructing 64-Token AE + Latent DiT-FM Diagnostic ===")
    tr_data = collect_pusht_episodes(120, ep_len=60, seed=seed + 1000)
    orc_data = collect_pusht_episodes(64, ep_len=60, seed=seed + 9000)
    ev_data = collect_pusht_episodes(32, ep_len=50, seed=seed + 5000)

    # Train 64-Token AE with foreground-weighted L1+MSE (non-white T-block & blue pusher get 8x weight!)
    # Plus 45 epochs & cosine LR so reconstruction PSNR > 34 dB and T-block IoU > 0.90!
    t_ae = time.perf_counter()
    ae = SpatialTokenAE(lat_dim=16).to(device)
    all_tr_imgs = tr_data["frames_u8"].reshape(-1, 64, 64, 3)
    opt_ae = torch.optim.AdamW(ae.parameters(), lr=2e-3, weight_decay=1e-4)
    n_ep_ae = 45
    sched_ae = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ae, T_max=n_ep_ae)
    rng_np = np.random.default_rng(seed + 11)
    for ep in range(n_ep_ae):
        ae.train()
        order = rng_np.permutation(len(all_tr_imgs))
        for i in range(0, len(order), 128):
            xb = u8_to_m11(all_tr_imgs[order[i : i + 128]], device)
            rec = ae.decode(ae.encode(xb))
            # Foreground mask: anything darker than near-white (0.85 in [-1,1]) gets 8x weight!
            fg_w = 1.0 + 7.0 * (xb.min(dim=1, keepdim=True).values < 0.75).float()
            loss = (fg_w * (rec - xb).abs()).mean() + 0.5 * (fg_w * (rec - xb) ** 2).mean()
            opt_ae.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ae.parameters(), 5.0)
            opt_ae.step()
        sched_ae.step()
    ae.eval()
    for p in ae.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        vx = u8_to_m11(ev_data["frames_u8"][:16, 10], device)
        vrec = ae.decode(ae.encode(vx))
        ae_psnr = float((10.0 * torch.log10(4.0 / ((vrec - vx) ** 2).mean(dim=(1, 2, 3)).clamp(min=1e-8))).mean().item())
        o_gt, o_rec = detect_pusht_objects(vx), detect_pusht_objects(vrec)
        ae_iou = float(((o_gt["block_mask"] & o_rec["block_mask"]).float().sum(dim=(-2, -1)) / (o_gt["block_mask"] | o_rec["block_mask"]).float().sum(dim=(-2, -1)).clamp(min=1.0)).mean().item())
        ae_berr = float(torch.norm(o_gt["block_xy"] - o_rec["block_xy"], dim=-1).mean().item())
        ae_aerr = float(torch.norm(o_gt["agent_xy"] - o_rec["agent_xy"], dim=-1).mean().item())
    print(f"  [Clean AE] {time.perf_counter()-t_ae:.1f}s | PSNR={ae_psnr:.2f} dB | Recon BlockIoU={ae_iou:.3f} BlockErr={ae_berr:.2f}px AgentErr={ae_aerr:.2f}px")

    @torch.no_grad()
    def encode_eps(frames_u8):
        N, T = frames_u8.shape[0], frames_u8.shape[1]
        flat = frames_u8.reshape(N * T, 64, 64, 3)
        return torch.cat([ae.encode(u8_to_m11(flat[i : i + 256], device)).cpu() for i in range(0, len(flat), 256)], dim=0).reshape(N, T, 64, 16)

    z_tr_raw = encode_eps(tr_data["frames_u8"])
    z_mean = z_tr_raw.mean(dim=(0, 1, 2), keepdim=True).to(device)
    z_std = z_tr_raw.std(dim=(0, 1, 2), keepdim=True).clamp(min=1e-4).to(device)
    norm_z = lambda z: (z - z_mean.reshape(1, 1, -1)) / z_std.reshape(1, 1, -1)
    unnorm_z = lambda z: z * z_std.reshape(1, 1, -1) + z_mean.reshape(1, 1, -1)

    N_tr, T_tr = z_tr_raw.shape[0], z_tr_raw.shape[1]
    zp2_all = norm_z(torch.stack([z_tr_raw[e, t - 2] for e in range(N_tr) for t in range(2, T_tr)]).to(device))
    zp1_all = norm_z(torch.stack([z_tr_raw[e, t - 1] for e in range(N_tr) for t in range(2, T_tr)]).to(device))
    zn_all = norm_z(torch.stack([z_tr_raw[e, t] for e in range(N_tr) for t in range(2, T_tr)]).to(device))
    act_all = torch.from_numpy(np.stack([tr_data["actions"][e, t - 1] for e in range(N_tr) for t in range(2, T_tr)])).to(device=device, dtype=torch.float32)

    # Train & FREEZE 64-token Latent DiT-FM (60 epochs ~35s)
    t_dit = time.perf_counter()
    dit = LatentDiTFM(lat_dim=16, n_tokens=64, dim=256, depth=6, n_heads=4, act_dim=2).to(device)
    opt_dit = torch.optim.AdamW(dit.parameters(), lr=4e-4, weight_decay=1e-4)
    M_tr = len(act_all)
    n_ep_dit = 60
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_dit, T_max=n_ep_dit)
    for ep in range(n_ep_dit):
        dit.train()
        order = torch.randperm(M_tr, device=device)
        for i in range(0, M_tr, 128):
            idx = order[i : i + 128]
            p2, p1, z1, a = zp2_all[idx], zp1_all[idx], zn_all[idx], act_all[idx]
            p2_n = p2 + torch.randn_like(p2) * 0.03
            p1_n = p1 + torch.randn_like(p1) * 0.03
            tau = torch.rand(len(idx), dtype=torch.float32, device=device)
            eps = torch.randn_like(z1)
            z_tau = tau[:, None, None] * z1 + (1.0 - tau[:, None, None]) * eps
            loss = F.mse_loss(dit(z_tau, tau, p2_n, p1_n, a, drop_mask=(torch.rand(len(idx), device=device) < 0.10)), z1 - eps)
            opt_dit.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(dit.parameters(), 2.0); opt_dit.step()
        sched.step()
    dit.eval()
    for p in dit.parameters():
        p.requires_grad_(False)
    print(f"  [Clean DiT-FM] Trained & FROZE in {time.perf_counter()-t_dit:.1f}s")

    # Train Offline Spectral-R1 Head A + Coupled Continuous Gaussian IDM
    gen_neg = torch.Generator(device=device).manual_seed(seed + 2000)
    zneg_all = torch.zeros_like(zn_all)
    with torch.no_grad():
        for i in range(0, M_tr, 256):
            zneg_all[i : i + 256] = ditfm_sample_full(dit, zp2_all[i : i + 256], zp1_all[i : i + 256], act_all[i : i + 256], num_steps=8, generator=gen_neg)

    perm_m = torch.randperm(M_tr, device=device)
    n_val = max(800, int(0.15 * M_tr))
    v_idx, t_idx = perm_m[:n_val], perm_m[n_val:]

    head_a = SpectralLatentRealismHead(lat_dim=16).to(device)
    coupled_idm = LatentCoupledContinuousIDM(lat_dim=16, act_dim=2).to(device)
    opt_a = torch.optim.AdamW(head_a.parameters(), lr=8e-4, weight_decay=1e-4)
    opt_b = torch.optim.AdamW(coupled_idm.parameters(), lr=1.2e-3, weight_decay=1e-4)
    for ep in range(15):
        head_a.train(); coupled_idm.train()
        order = t_idx[torch.randperm(len(t_idx), device=device)]
        for i in range(0, len(order), 128):
            idx = order[i : i + 128]
            p2, p1, zp, zn, a = zp2_all[idx], zp1_all[idx], zn_all[idx], zneg_all[idx], act_all[idx]
            gp = head_a.pack_grid(p2, p1, zp).detach().requires_grad_(True)
            gn = head_a.pack_grid(p2, p1, zn).detach()
            la_p, la_n = head_a.forward_grid(gp), head_a.forward_grid(gn)
            bce = 0.5 * (F.binary_cross_entropy_with_logits(la_p, torch.ones_like(la_p)) + F.binary_cross_entropy_with_logits(la_n, torch.zeros_like(la_n)))
            grad_p = torch.autograd.grad(la_p.sum(), gp, create_graph=True)[0]
            loss_a = bce + 1.0 * 0.5 * grad_p.pow(2).reshape(len(idx), -1).sum(dim=-1).mean()
            opt_a.zero_grad(set_to_none=True); loss_a.backward(); opt_a.step()

            _, lpt = coupled_idm.log_probs_both(p2, p1, zn, a)
            lpd, _ = coupled_idm.log_probs_both(p2, p1, zp, a)
            loss_b = -lpt.mean() - lpd.mean() + 0.02 * sum((p * p).mean() for p in coupled_idm.delta_head.parameters())
            opt_b.zero_grad(set_to_none=True); loss_b.backward(); opt_b.step()

    head_a.eval(); coupled_idm.eval()
    with torch.no_grad():
        vp2, vp1, vzp, vzn, va = zp2_all[v_idx], zp1_all[v_idx], zn_all[v_idx], zneg_all[v_idx], act_all[v_idx]
        la_vp, la_vn = head_a(vp2, vp1, vzp), head_a(vp2, vp1, vzn)
        best_ta, best_nll = 1.0, float("inf")
        yb = torch.cat([torch.ones_like(la_vp), torch.zeros_like(la_vn)])
        rb = torch.cat([la_vp, la_vn])
        for tc in np.linspace(0.5, 5.0, 91):
            nll = F.binary_cross_entropy_with_logits(rb / float(tc), yb).item()
            if nll < best_nll:
                best_nll, best_ta = nll, float(tc)
        head_a.temperature.fill_(best_ta)
        lpd_p, lpt_p = coupled_idm.log_probs_both(vp2, vp1, vzp, va)
        lpd_n, lpt_n = coupled_idm.log_probs_both(vp2, vp1, vzn, va)
        alpha_real, alpha_act, nll_gain = calibrate_joint_rn_weights(la_vp / best_ta, la_vn / best_ta, (lpd_p - lpt_p).clamp(-4, 4), (lpd_n - lpt_n).clamp(-4, 4))
    print(f"  [Clean Potentials] T_a={best_ta:.2f}, alpha_real={alpha_real:.3f}, alpha_act={alpha_act:.3f}, nll_gain={nll_gain:.4f}")

    # Evaluate Oracle Best-of-16 Ceiling + Key Arms on H=50!
    ev_z_init = norm_z(encode_eps(ev_data["frames_u8"][:, :2]).to(device))
    ev_acts = torch.from_numpy(ev_data["actions"][:, 1:51]).to(device=device, dtype=torch.float32)
    ev_gt_m11 = u8_to_m11(ev_data["frames_u8"][:, 2:52], device)
    gt_obj = detect_pusht_objects(ev_gt_m11)
    N_ev, H = 32, 50

    @torch.no_grad()
    def eval_u(zp2, zp1, zc, a, mode):
        if mode in ("B0", "HighNFE", "Oracle16"):
            return torch.zeros(zc.shape[0], device=device), torch.zeros(zc.shape[0], device=device)
        lr = head_a(zp2, zp1, zc)
        lpd, lpt = coupled_idm.log_probs_both(zp2, zp1, zc, a)
        if mode == "TermB":
            return (max(alpha_act, 0.5) * (lpd - lpt).clamp(-4, 4)).clamp(-4, 4), (alpha_real * lr).clamp(-4, 4)
        if mode == "WAV":
            return (alpha_real * lr + lpd.clamp(-4, 4)).clamp(-4, 4), (alpha_real * lr).clamp(-4, 4)
        return (alpha_real * lr + alpha_act * (lpd - lpt).clamp(-4, 4)).clamp(-4, 4), (alpha_real * lr).clamp(-4, 4)

    arms_d2 = [
        ("B0_BaseWM", "B0", 1, 8),
        ("Veto1a_HighNFE_S32", "HighNFE", 1, 32),
        ("Oracle_BestOf16_Ceiling", "Oracle16", 16, 8),
        ("Veto1b_BoN_RN_K8", "BoN", 8, 8),
        ("Veto1h_LocalSIR_RN_K8", "LocalSIR", 8, 8),
        ("Veto1i_LocalGreedyBoN_RN_K8", "LocalGreedy", 8, 8),
        ("Veto1c_UncalibratedWAV_SMC_K8", "WAV", 8, 8),
        ("Abl_TermB_Only_SMC_K8", "TermB", 8, 8),
        ("RolloutSMC_K8", "SMC", 8, 8),
        ("RolloutSMC_K16", "SMC", 16, 8),
    ]
    d2_arms: Dict[str, Any] = {}
    for label, mode, K, n_steps in arms_d2:
        gen = torch.Generator(device=device).manual_seed(seed + 4000)
        audit_u, audit_lr, audit_err = [], [], []
        if mode in ("LocalSIR", "LocalGreedy"):
            zp2, zp1 = ev_z_init[:, 0].clone(), ev_z_init[:, 1].clone()
            chosen_z = torch.zeros((N_ev, H, 64, 16), dtype=torch.float32, device=device)
            for t in range(H):
                a_t = ev_acts[:, t]
                zp2_r = zp2.unsqueeze(1).expand(N_ev, K, 64, 16).reshape(N_ev * K, 64, 16)
                zp1_r = zp1.unsqueeze(1).expand(N_ev, K, 64, 16).reshape(N_ev * K, 64, 16)
                a_r = a_t.unsqueeze(1).expand(N_ev, K, 2).reshape(N_ev * K, 2)
                cand = ditfm_sample_full(dit, zp2_r, zp1_r, a_r, num_steps=n_steps, generator=gen)
                u_t, _ = eval_u(zp2_r, zp1_r, cand, a_r, "SMC")
                u_t = u_t.reshape(N_ev, K)
                pick = u_t.argmax(dim=-1) if mode == "LocalGreedy" else torch.multinomial(torch.softmax(u_t, dim=-1), 1, generator=gen).squeeze(-1)
                zn = cand.reshape(N_ev, K, 64, 16)[torch.arange(N_ev, device=device), pick]
                chosen_z[:, t] = zn
                zp2, zp1 = zp1, zn
        else:
            zp2 = ev_z_init[:, 0].unsqueeze(1).expand(N_ev, K, 64, 16).clone()
            zp1 = ev_z_init[:, 1].unsqueeze(1).expand(N_ev, K, 64, 16).clone()
            log_w = torch.full((N_ev, K), -math.log(max(K, 1)), dtype=torch.float32, device=device)
            cum_u = torch.zeros((N_ev, K), dtype=torch.float32, device=device)
            traj_z = torch.zeros((N_ev, K, H, 64, 16), dtype=torch.float32, device=device)
            for t in range(H):
                a_t = ev_acts[:, t].unsqueeze(1).expand(N_ev, K, 2)
                zn = ditfm_sample_full(dit, zp2.reshape(N_ev * K, 64, 16), zp1.reshape(N_ev * K, 64, 16), a_t.reshape(N_ev * K, 2), num_steps=n_steps, generator=gen).reshape(N_ev, K, 64, 16)
                u_t, lr_t = eval_u(zp2.reshape(N_ev * K, 64, 16), zp1.reshape(N_ev * K, 64, 16), zn.reshape(N_ev * K, 64, 16), a_t.reshape(N_ev * K, 2), mode)
                u_t = u_t.reshape(N_ev, K)
                cum_u = cum_u + u_t
                if label == "RolloutSMC_K8" and t in (15, 30, 45):
                    dec = ae.decode(unnorm_z(zn.reshape(N_ev * K, 64, 16))).reshape(N_ev, K, 3, 64, 64)
                    eo = detect_pusht_objects(dec)
                    err = torch.norm(eo["block_xy"] - gt_obj["block_xy"][:, t : t + 1], dim=-1)
                    audit_u.append(u_t.reshape(-1).cpu()); audit_lr.append(lr_t.reshape(-1).cpu()); audit_err.append(err.reshape(-1).cpu())
                if mode in ("SMC", "WAV", "TermB") and K > 1:
                    log_w = log_w + u_t
                    wn = torch.softmax(log_w, dim=-1)
                    need_r = ((1.0 / (wn * wn).sum(dim=-1).clamp(min=1e-12)) / float(K)) < 0.5
                    if need_r.any():
                        anc = systematic_resample(log_w, generator=gen)
                        bk = torch.arange(N_ev, device=device).unsqueeze(1).expand(N_ev, K)
                        zn = torch.where(need_r[:, None, None, None], zn[bk, anc], zn)
                        zp1 = torch.where(need_r[:, None, None, None], zp1[bk, anc], zp1)
                        traj_z = torch.where(need_r[:, None, None, None, None], traj_z[bk, anc], traj_z)
                        log_w = torch.where(need_r[:, None], torch.full_like(log_w, -math.log(K)), log_w)
                zp2, zp1 = zp1, zn
                traj_z[:, :, t] = zn

            b_ar = torch.arange(N_ev, device=device)
            if mode == "Oracle16":
                # Pick ground-truth best of 16 particles at H=50!
                end_imgs = ae.decode(unnorm_z(traj_z[:, :, -1].reshape(N_ev * K, 64, 16))).reshape(N_ev, K, 3, 64, 64)
                eo = detect_pusht_objects(end_imgs)
                errs = torch.where(eo["block_vis"], torch.norm(eo["block_xy"] - gt_obj["block_xy"][:, -1:], dim=-1), torch.full_like(eo["block_vis"], 32.0, dtype=torch.float32))
                c_idx = errs.argmin(dim=-1)
            elif mode in ("B0", "HighNFE"):
                c_idx = torch.zeros(N_ev, dtype=torch.long, device=device)
            elif mode == "BoN":
                c_idx = cum_u.argmax(dim=-1)
            else:
                c_idx = systematic_resample(log_w, generator=gen)[:, 0]
            chosen_z = traj_z[b_ar, c_idx]

        with torch.no_grad():
            pred_imgs = ae.decode(unnorm_z(chosen_z.reshape(N_ev * H, 64, 16))).reshape(N_ev, H, 3, 64, 64)
            po = detect_pusht_objects(pred_imgs)
            gv, pv = gt_obj["block_vis"][:, 45:50], po["block_vis"][:, 45:50]
            b_err = float(torch.where(pv, torch.norm(po["block_xy"][:, 45:50] - gt_obj["block_xy"][:, 45:50], dim=-1), torch.full_like(gv, 32.0, dtype=torch.float32))[gv].mean().item())
            gm, pm = gt_obj["block_mask"][:, 45:50], po["block_mask"][:, 45:50]
            b_iou = float(((gm & pm).float().sum(dim=(-2, -1)) / (gm | pm).float().sum(dim=(-2, -1)).clamp(min=1.0)).mean().item())
            apv = gt_obj["agent_vis"][:, 45:50] & po["agent_vis"][:, 45:50]
            a_err = float(torch.norm(po["agent_xy"][:, 45:50][apv] - gt_obj["agent_xy"][:, 45:50][apv], dim=-1).mean().item()) if apv.any() else 32.0
            psnr = float((10.0 * torch.log10(4.0 / ((pred_imgs[:, -1] - ev_gt_m11[:, -1]) ** 2).mean(dim=(1, 2, 3)).clamp(min=1e-8))).mean().item())

        p_auc = {}
        if audit_u:
            au, alr, aerr = torch.cat(audit_u).numpy(), torch.cat(audit_lr).numpy(), torch.cat(audit_err).numpy()
            good = (aerr < np.median(aerr)).astype(int)
            p_auc = {
                "PhysAUC_FullRN": round(float(roc_auc_score(good, au)), 4),
                "PhysAUC_HeadA": round(float(roc_auc_score(good, alr)), 4),
            }
        d2_arms[label] = {"H50_block_err_px": round(b_err, 3), "H50_block_iou": round(b_iou, 4), "H50_agent_err_px": round(a_err, 3), "H50_psnr_db": round(psnr, 2), **p_auc}
        print(f"  [Clean Push-T] {label:30s} | H50 BlockErr={b_err:5.2f}px IoU={b_iou:.3f} AgentErr={a_err:5.2f}px PSNR={psnr:5.2f} {p_auc}")

    return {"ae_recon": {"psnr": round(ae_psnr, 2), "iou": round(ae_iou, 4), "block_err_px": round(ae_berr, 2)}, "arms": d2_arms}


@torch.no_grad()
def run_d3_billiards_p02_steelmen(device: torch.device, seed: int = 101) -> Dict[str, Any]:
    print("\n=== D3: Stochastic Billiards P0-2 Steelmen (LocalSIR / LocalGreedyBoN / TermB-Only vs RolloutSMC) ===")
    cfg = BilliardsConfig()
    sys_env = StochasticBilliardsSystem(cfg=cfg, device=str(device))
    gen_ev = torch.Generator(device="cpu").manual_seed(seed + 5000)
    s0, prev_a0 = sys_env.sample_initial_states(64, gen_ev)
    actions = sys_env.sample_action_sequence(64, 50, gen_ev)

    # M=64 GT rollouts
    gen_gt = torch.Generator(device=device).manual_seed(seed + 10000)
    st_gt = s0.unsqueeze(1).expand(64, 64, 3, 4).clone()
    pa_gt = prev_a0.unsqueeze(1).expand(64, 64).clone()
    for t in range(50):
        a_t = actions[:, t].unsqueeze(1).expand(64, 64)
        st_gt, _, _ = sys_env.step_data(st_gt, pa_gt, a_t, generator=gen_gt)
        pa_gt = a_t
    gt50 = st_gt[:, :, :, :2].reshape(64, 64, -1) * 64.0

    # Compare R=16 independent runs (K=16) of LocalSIR, LocalGreedyBoN, TermB-Only, RolloutSMC
    results = {}
    R, K = 16, 16
    for arm in ("B0_BaseWM", "Veto1h_LocalSIR_RN", "Veto1i_LocalGreedyBoN_RN", "Abl_TermB_Only_SMC", "RolloutSMC"):
        clouds = []
        for r in range(R):
            gen = torch.Generator(device=device).manual_seed(seed + 90000 + r * 37)
            if arm in ("Veto1h_LocalSIR_RN", "Veto1i_LocalGreedyBoN_RN"):
                st = s0.clone(); pa = prev_a0.clone()
                for t in range(50):
                    a_t = actions[:, t]
                    st_r = st.unsqueeze(1).expand(64, K, 3, 4)
                    pa_r = pa.unsqueeze(1).expand(64, K)
                    at_r = a_t.unsqueeze(1).expand(64, K)
                    cand, _ = sys_env.step_imperfect_wm(st_r, pa_r, at_r, generator=gen)
                    lr, lid, lith, _ = sys_env.exact_potentials_fast(cand, st_r, pa_r, at_r, wm_mode="imperfect")
                    u = (lr + (lid - lith)).clamp(-4.0, 4.0)
                    pick = u.argmax(dim=-1) if arm == "Veto1i_LocalGreedyBoN_RN" else torch.multinomial(torch.softmax(u, dim=-1), 1, generator=gen).squeeze(-1)
                    st = cand[torch.arange(64, device=device), pick]
                    pa = a_t
                clouds.append(st)
            else:
                k_eff = 1 if arm == "B0_BaseWM" else K
                st = s0.unsqueeze(1).expand(64, k_eff, 3, 4).clone()
                pa = prev_a0.unsqueeze(1).expand(64, k_eff).clone()
                lw = torch.full((64, k_eff), -math.log(k_eff), dtype=torch.float32, device=device)
                for t in range(50):
                    a_t = actions[:, t].unsqueeze(1).expand(64, k_eff)
                    nx, _ = sys_env.step_imperfect_wm(st, pa, a_t, generator=gen)
                    if arm != "B0_BaseWM":
                        lr, lid, lith, _ = sys_env.exact_potentials_fast(nx, st, pa, a_t, wm_mode="imperfect")
                        u = ((lid - lith) if arm == "Abl_TermB_Only_SMC" else (lr + (lid - lith))).clamp(-4.0, 4.0)
                        lw = lw + u
                        wn = torch.softmax(lw, dim=-1)
                        need = ((1.0 / (wn * wn).sum(dim=-1).clamp(min=1e-12)) / float(k_eff)) < 0.5
                        if need.any():
                            anc = systematic_resample(lw, generator=gen)
                            bk = torch.arange(64, device=device).unsqueeze(1).expand(64, k_eff)
                            nx = torch.where(need[:, None, None, None], nx[bk, anc], nx)
                            lw = torch.where(need[:, None], torch.full_like(lw, -math.log(k_eff)), lw)
                    st, pa = nx, a_t
                idx = torch.zeros(64, dtype=torch.long, device=device) if arm == "B0_BaseWM" else systematic_resample(lw, generator=gen)[:, 0]
                clouds.append(st[torch.arange(64, device=device), idx])
        cloud50 = torch.stack(clouds, dim=1)[:, :, :, :2].reshape(64, R, -1) * 64.0
        ed = float(energy_distance_batch(cloud50, gt50).mean().item())
        dxx = torch.cdist(cloud50, cloud50).sum(dim=(-2, -1)) / (R * (R - 1))
        dyy = torch.cdist(gt50, gt50).sum(dim=(-2, -1)) / (64 * 63)
        sp = float((dxx.mean() / dyy.mean().clamp(min=1e-6)).item())
        results[arm] = {"indep_R16_H50_ED_px": round(ed, 4), "spread_ratio": round(sp, 4)}
        print(f"  [Billiards D3] {arm:28s} | H50 ED={ed:.4f}px | Spread={sp:.4f}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    th.enforce_strict_fp32(seed=args.seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d1 = run_d1_diamond_oracle_ceiling(device, args.seed)
    d2 = run_d2_pusht_clean_ae_and_ditfm(device, args.seed)
    d3 = run_d3_billiards_p02_steelmen(device, args.seed)
    wall_s = time.perf_counter() - t0
    payload = {
        "meta": {"idea_id": "AR108-05", "stage": "stage0a_g20_diagnostic", "seed": args.seed, "wall_s": round(wall_s, 2), "gpuh": round(wall_s / 3600.0, 5)},
        "d1_diamond_oracle_ceiling": d1,
        "d2_pusht_clean_ae_ditfm": d2,
        "d3_billiards_p02_steelmen": d3,
    }
    th.atomic_write_json_no_bom(args.out_json, payload)
    print(f"\n[DONE G20 Diagnostic] Saved {args.out_json} in {wall_s:.1f}s ({wall_s/3600:.4f} GPUh)")


if __name__ == "__main__":
    main()
