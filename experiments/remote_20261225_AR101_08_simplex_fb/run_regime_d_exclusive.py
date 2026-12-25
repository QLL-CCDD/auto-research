#!/usr/bin/env python3
"""Exclusive-GPU (--job_class train) Strict FP32 RTX 5090 steps/s benchmark for AR101-08."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from simplex_fb_core import (
    BackwardNet,
    LogZEMA,
    SimplexFBMath,
    TwinForwardNet,
    TwoStreamActor,
    enforce_strict_fp32,
    sample_sphere,
    sample_zero_mean_sphere,
    soft_clip_logits,
)


def bench_domain(device: torch.device, obs_dim: int, act_dim: int,
                 B: int = 1024, warmup: int = 40, iters: int = 150) -> dict:
    configs = [
        ("FB (d=50)", "fb", 50, 1024, False),
        ("FB (d=128)", "fb", 128, 1024, False),
        ("FB-EqualWC+SimbaV2 (d=128, H=1536)", "fb", 128, 1536, True),
        ("1-line Pos-FB (d=128)", "pos_fb", 128, 1024, False),
        ("1-line Huber-L2 FB (d=128)", "huber_fb", 128, 1024, False),
        ("VC-FB (d=128)", "vc_fb", 128, 1024, False),
        ("Normalized-FB (log-linear, d=128)", "norm_fb", 128, 1024, False),
        ("Simplex-FB (no-OOD, d=128)", "simplex_no_ood", 128, 1024, False),
        ("Simplex-FB (Ours + z-Pess, d=128)", "simplex_fb", 128, 1024, False),
    ]
    obs = torch.randn((B, obs_dim), device=device, dtype=torch.float32)
    act = torch.tanh(torch.randn((B, act_dim), device=device, dtype=torch.float32))
    nobs = torch.randn((B, obs_dim), device=device, dtype=torch.float32)
    off_w = 1.0 - torch.eye(B, dtype=torch.float32, device=device)
    inv_off = 1.0 / float(B * (B - 1))
    eye = torch.eye(B, device=device, dtype=torch.float32)
    gamma = 0.98

    out = {"obs_dim": obs_dim, "act_dim": act_dim, "batch_size": B, "iters": iters, "arms": {}}
    fb_128_sps = None

    for name, kind, d, hidden, simba in configs:
        is_simplex = kind in ("simplex_fb", "simplex_no_ood")
        fwd = TwinForwardNet(obs_dim, act_dim, d, hidden_dim=hidden, feature_dim=512, preprocess=True, simba=simba).to(device)
        bwd = BackwardNet(obs_dim, d, hidden_dim=512, norm_l2=(not is_simplex and kind != "pos_fb"), simba=simba).to(device)
        tfwd = TwinForwardNet(obs_dim, act_dim, d, hidden_dim=hidden, feature_dim=512, preprocess=True, simba=simba).to(device)
        tbwd = BackwardNet(obs_dim, d, hidden_dim=512, norm_l2=(not is_simplex and kind != "pos_fb"), simba=simba).to(device)
        actor = TwoStreamActor(obs_dim, d, act_dim, hidden_dim=hidden, feature_dim=512, preprocess=True).to(device)
        lz_ema = LogZEMA(d, eta=0.02).to(device)
        opt_fb = torch.optim.Adam(list(fwd.parameters()) + list(bwd.parameters()), lr=1e-4)
        opt_act = torch.optim.Adam(actor.parameters(), lr=1e-4)
        z = sample_zero_mean_sphere(B, d, device=device) if is_simplex else sample_sphere(B, d, device=device)

        def one_step():
            opt_fb.zero_grad(set_to_none=True)
            with torch.no_grad():
                na = (actor(nobs, z) + 0.2 * torch.randn_like(act).clamp(-0.3, 0.3)).clamp(-1.0, 1.0)
                tf1, tf2 = tfwd(nobs, na, z)
                tb = tbwd(nobs)
            if kind in ("simplex_fb", "vc_fb"):
                # Batched ID + OOD forward in one fused kernel (1/4 batch OOD actions -> minimal overhead!)
                n_ood = B // 4
                a_ood = torch.empty((n_ood, act_dim), device=device, dtype=torch.float32).uniform_(-1.0, 1.0)
                obs_cat = torch.cat([obs, obs[:n_ood]], dim=0)
                act_cat = torch.cat([act, a_ood], dim=0)
                z_cat = torch.cat([z, z[:n_ood]], dim=0)
                f1_cat, f2_cat = fwd(obs_cat, act_cat, z_cat)
                f1, fo1 = f1_cat[:B], f1_cat[B:]
                f2, fo2 = f2_cat[:B], f2_cat[B:]
            else:
                f1, f2 = fwd(obs, act, z)
            b = bwd(nobs)

            if is_simplex:
                F1, lF1 = SimplexFBMath.forward_simplex(f1)
                F2, lF2 = SimplexFBMath.forward_simplex(f2)
                b_clip = soft_clip_logits(b, 10.0)
                lz = lz_ema.update(b_clip)
                B_e, lB_e, _ = SimplexFBMath.backward_ema_basis(b, lz, 10.0)
                with torch.no_grad():
                    tF1, _ = SimplexFBMath.forward_simplex(tf1)
                    tF2, _ = SimplexFBMath.forward_simplex(tf2)
                    tB_e, _, _ = SimplexFBMath.backward_ema_basis(tb, lz, 10.0)
                res = SimplexFBMath.bregman_kl_bellman_loss(F1, lF1, F2, lF2, B_e, lB_e, tF1, tF2, tB_e, gamma)
                loss = res["loss"]
                if kind == "simplex_fb":
                    ood_l = 0.5 * (SimplexFBMath.ood_antipodal_pessimism_kl(fo1, z[:B // 4], 2.0)
                                   + SimplexFBMath.ood_antipodal_pessimism_kl(fo2, z[:B // 4], 2.0))
                    loss = loss + 0.05 * ood_l
            elif kind == "norm_fb":
                l1 = (f1 @ b.T) / math.sqrt(d)
                l2 = (f2 @ b.T) / math.sqrt(d)
                with torch.no_grad():
                    pb = 0.5 * (F.softmax((tf1 @ tb.T) / math.sqrt(d), dim=-1) + F.softmax((tf2 @ tb.T) / math.sqrt(d), dim=-1))
                    qt = (1.0 - gamma) * eye + gamma * pb
                loss = -0.5 * ((qt * F.log_softmax(l1, dim=-1)).sum(-1).mean() + (qt * F.log_softmax(l2, dim=-1)).sum(-1).mean())
            else:
                if kind == "pos_fb":
                    f1, f2, b = F.softplus(f1), F.softplus(f2), F.softplus(b)
                    b = b * (math.sqrt(d) / b.norm(dim=-1, keepdim=True).clamp_min(1e-6))
                    tf1, tf2, tb = F.softplus(tf1), F.softplus(tf2), F.softplus(tb)
                    tb = tb * (math.sqrt(d) / tb.norm(dim=-1, keepdim=True).clamp_min(1e-6))
                M1, M2 = f1 @ b.T, f2 @ b.T
                with torch.no_grad():
                    tM = torch.min(tf1 @ tb.T, tf2 @ tb.T)
                if kind == "huber_fb":
                    fb_off = 0.5 * (F.huber_loss(M1 * off_w, (gamma * tM) * off_w, delta=5.0)
                                    + F.huber_loss(M2 * off_w, (gamma * tM) * off_w, delta=5.0))
                else:
                    fb_off = 0.5 * (((M1 - gamma * tM).pow(2) * off_w).sum() * inv_off
                                    + ((M2 - gamma * tM).pow(2) * off_w).sum() * inv_off)
                fb_diag = -(1.0 - gamma) * (M1.diag().mean() + M2.diag().mean())
                Cov = b @ b.T
                orth = (Cov.pow(2) * off_w).sum() * inv_off - 2.0 * Cov.diag().mean()
                loss = fb_off + fb_diag + orth
                if kind == "vc_fb":
                    loss = loss + 0.05 * ((fo1 * z[:B // 4]).sum(-1).mean() + (fo2 * z[:B // 4]).sum(-1).mean())
            loss.backward()
            opt_fb.step()

            opt_act.zero_grad(set_to_none=True)
            pi_a = actor(obs, z)
            qf1, qf2 = fwd(obs, pi_a, z)
            if is_simplex:
                qf1, _ = SimplexFBMath.forward_simplex(qf1)
                qf2, _ = SimplexFBMath.forward_simplex(qf2)
            elif kind == "pos_fb":
                qf1, qf2 = F.softplus(qf1), F.softplus(qf2)
            q1, q2 = (qf1 * z).sum(-1), (qf2 * z).sum(-1)
            (-torch.min(q1, q2).mean()).backward()
            opt_act.step()

        for _ in range(warmup):
            one_step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            one_step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        sps = iters / dt
        if name == "FB (d=128)":
            fb_128_sps = sps
        out["arms"][name] = {
            "steps_per_sec": round(sps, 2),
            "ms_per_step": round(1000.0 * dt / iters, 3),
            "params_total": sum(p.numel() for p in fwd.parameters())
            + sum(p.numel() for p in bwd.parameters())
            + sum(p.numel() for p in actor.parameters()),
        }

    for name, d_info in out["arms"].items():
        d_info["wallclock_ratio_vs_fb128"] = round(fb_128_sps / d_info["steps_per_sec"], 3)
    return out


def main() -> None:
    enforce_strict_fp32()
    device = torch.device("cuda")
    out = {
        "gpu": torch.cuda.get_device_name(0),
        "exclusive_train_slot": True,
        "strict_fp32": True,
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "jaco_42_9": bench_domain(device, 42, 9, B=1024),
        "quadruped_78_12": bench_domain(device, 78, 12, B=1024),
    }
    p = Path("/root/qll/ar-exp/AR101-08/results/regime_d_exclusive_timing.json")
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
