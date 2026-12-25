#!/usr/bin/env python3
"""Quick GPU smoke check + mathematical unit tests for AR108-04 GaugeFlat-LAM.

Runs via a2r.pipelines.task_factory launch on autodl-pro6000-1 (~20s).
Verifies:
  1. Strict float32 + allow_tf32=False
  2. Official DINOv2-S/14 weight loading + linear state readout R^2 of cls vs cls_patch_mean vs patch_mean
  3. DMControl Reacher-Hard, OGBench visual-cube-single-play-v0, Push-T rendering & stepping
  4. Exact mathematical invariants of L_PT (scale invariance, Grassmannian zero-penalty) and L_Lie
     (per-column 0-homogeneity, exact finite-diff jvp match, backward parameter grads)
  5. assert_zero_action_label_leakage enforcement
  6. Per-batch latency ratio GaugeFlat-LAM / B1_Vanilla_ContLAM
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import torch
import torch.nn.functional as F

import tier1_harness as th
from envs_gaugeflat import (
    DMControlPixelEnv,
    FrozenDINOv2Encoder,
    OGBenchCubeVisualEnv,
    PushTVisualEnv,
)
from models_gaugeflat import (
    ControlFieldNet,
    WorldModelArm,
    assert_zero_action_label_leakage,
    fit_ridge_affine,
    lie_bracket_loss,
    parallel_transport_loss,
    _r2_score_np,
)


def main() -> None:
    th.enforce_strict_fp32(seed=101, deterministic=True)
    assert not torch.backends.cuda.matmul.allow_tf32
    assert not torch.backends.cudnn.allow_tf32
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[SMOKE] Device: {device} | GPU: {torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'}")

    # 1. Leakage guard test
    assert_zero_action_label_leakage({"z_t": torch.zeros(2, 4), "z_tp1": torch.zeros(2, 4)}, "GaugeFlat-LAM")
    caught = False
    try:
        assert_zero_action_label_leakage({"z_t": torch.zeros(2, 4), "actions": torch.zeros(2, 2)}, "GaugeFlat-LAM")
    except AssertionError:
        caught = True
    assert caught, "Leakage guard failed to catch action key!"
    print("[PASS] assert_zero_action_label_leakage")

    # 2. Mathematical invariant unit tests for Patched P0 #1 (L_PT + L_conf + RotOnly) and P0 #2 (O(1) Huber L_Lie)
    j_net = ControlFieldNet(state_dim=32, latent_dim=32, action_dim=3, hidden_dim=64).to(device)
    z_t = torch.randn(32, 32, device=device, dtype=torch.float32)
    z_tp1 = z_t + 0.05 * torch.randn_like(z_t)

    # 2a. Patch #1: Exact ZERO self-harm when J_{t+1} == J_t EVEN under anisotropic column scales [1.0, 5.0, 0.2]!
    with torch.no_grad():
        w_view = j_net.fc3.weight.view(32, 3, -1)
        w_view[:, 1, :].mul_(5.0)
        w_view[:, 2, :].mul_(0.2)
    l_same, info_same = parallel_transport_loss(j_net, z_t, z_t)
    print(f"[CHECK P0#1] Anisotropic J_tp1==J_t: L_PT={info_same['pt_loss']:.2e}, L_conf={info_same['conf_loss']:.2e}, cbar={info_same['pt_cbar']:.4f}")
    assert info_same["pt_loss"] < 1e-5 and info_same["conf_loss"] < 1e-5, f"Self-harm detected: {info_same}"

    # 2b. Patch #1: Silent columns in over-specified 2m_true do NOT pull c_bar_w < tau!
    j_net_2m = ControlFieldNet(state_dim=32, latent_dim=32, action_dim=4, hidden_dim=64).to(device)
    with torch.no_grad():
        j_net_2m.fc3.weight.view(32, 4, -1)[:, 2:, :].zero_()
        j_net_2m.fc3.bias.view(32, 4)[:, 2:].zero_()
    l_2m, info_2m = parallel_transport_loss(j_net_2m, z_t, z_t)
    print(f"[CHECK P0#1] OverSpec 2m silent cols: L_PT={info_2m['pt_loss']:.2e}, cbar_w={info_2m['pt_cbar']:.4f}")
    assert info_2m["pt_cbar"] > 0.95 and info_2m["pt_loss"] < 1e-4, f"Silent columns pulled cbar down: {info_2m}"

    # 2c. Patch #1: Pure Grassmannian bending => L_conf == 0, while conformal warp kappa=1.5 => L_conf > 0.05!
    q_mat, _ = torch.linalg.qr(torch.randn(32, 6, device=device))
    u_orth = q_mat[:, :3].unsqueeze(0)
    v_orth = q_mat[:, 3:6].unsqueeze(0)
    theta = 0.30
    j_a = u_orth
    j_b_bend = math.cos(theta) * u_orth + math.sin(theta) * v_orth
    dot_bend = (j_a * j_b_bend).sum(dim=1)
    r_f_bend = dot_bend / (j_a.pow(2).sum(dim=1) + 1e-6)
    r_b_bend = dot_bend / (j_b_bend.pow(2).sum(dim=1) + 1e-6)
    conf_bend = float(((r_f_bend.mean() - r_b_bend.mean()).pow(2) / ((r_f_bend.mean() + r_b_bend.mean()).pow(2) + 1e-2)).item())
    j_b_warp = 1.5 * j_a
    dot_warp = (j_a * j_b_warp).sum(dim=1)
    r_f_warp = dot_warp / (j_a.pow(2).sum(dim=1) + 1e-6)
    r_b_warp = dot_warp / (j_b_warp.pow(2).sum(dim=1) + 1e-6)
    conf_warp = float(((r_f_warp.mean() - r_b_warp.mean()).pow(2) / ((r_f_warp.mean() + r_b_warp.mean()).pow(2) + 1e-2)).item())
    print(f"[CHECK P0#1] Conformal ratio: Grassmann bending={conf_bend:.2e} vs kappa=1.5 warp={conf_warp:.4f}")
    assert conf_bend < 1e-6 and conf_warp > 0.05, f"Conformal ratio check failed: bend={conf_bend}, warp={conf_warp}"

    # 2d. Patch #1: L_PT scale invariance
    l_pt_1, _ = parallel_transport_loss(j_net, z_t, z_tp1)
    with torch.no_grad():
        j_net.fc3.weight.mul_(3.0)
        j_net.fc3.bias.mul_(3.0)
    l_pt_3, _ = parallel_transport_loss(j_net, z_t, z_tp1)
    with torch.no_grad():
        j_net.fc3.weight.div_(3.0)
        j_net.fc3.bias.div_(3.0)
    pt_scale_diff = abs(float(l_pt_1.item() - l_pt_3.item()))
    print(f"[CHECK P0#1] L_PT+L_conf scale invariance |L(J) - L(3J)| = {pt_scale_diff:.2e}")
    assert pt_scale_diff < 1e-3, f"L_PT not scale-invariant: {pt_scale_diff}"

    # 2e. Patch #2: Analytical O(1) pair JVP vs torch.func.jvp on BOTH k=1 AND k=3 stacked states!
    from torch.func import functional_call, jvp
    for fs in (1, 3):
        jn_fs = ControlFieldNet(state_dim=32 * fs, latent_dim=32, action_dim=3, hidden_dim=64).to(device)
        s_fs = torch.randn(16, 32 * fs, device=device, dtype=torch.float32)
        pb = {**dict(jn_fs.named_parameters()), **dict(jn_fs.named_buffers())}
        j_ref = functional_call(jn_fs, pb, (s_fs,))
        pad = torch.zeros(16, 32 * (fs - 1), device=device) if fs > 1 else None
        t0_vec = torch.cat([pad, j_ref[:, :, 0]], dim=-1) if fs > 1 else j_ref[:, :, 0]
        t2_vec = torch.cat([pad, j_ref[:, :, 2]], dim=-1) if fs > 1 else j_ref[:, :, 2]
        dv2_v0_ref = jvp(lambda s: functional_call(jn_fs, pb, (s,)), (s_fs,), (t0_vec,))[1][:, :, 2]
        dv0_v2_ref = jvp(lambda s: functional_call(jn_fs, pb, (s,)), (s_fs,), (t2_vec,))[1][:, :, 0]
        _, dv2_v0_ana, dv0_v2_ana = jn_fs.forward_with_pair_jvp(s_fs, 0, 2)
        err = float(max((dv2_v0_ref - dv2_v0_ana).abs().max().item(), (dv0_v2_ref - dv0_v2_ana).abs().max().item()))
        print(f"[CHECK P0#2] O(1) pair JVP (frame_stack={fs}) vs torch.func.jvp max_abs_err = {err:.2e}")
        assert err < 1e-5, f"Pair JVP mismatch for fs={fs}: {err}"

    # 2f. L_Lie backward grad check
    l_lie_1, _ = lie_bracket_loss(j_net, z_t, subsample=16)
    l_lie_1.backward()
    grad_norm = sum(float(p.grad.norm().item()) for p in j_net.parameters() if p.grad is not None)
    assert math.isfinite(grad_norm) and grad_norm > 0.0, f"Bad L_Lie grad_norm: {grad_norm}"
    j_net.zero_grad()

    # 3. Latency benchmark: GaugeFlat-LAM vs B1_Vanilla_ContLAM (d=384, m=5 & m=2, B=256)
    results: dict[str, object] = {}
    for m_bench in (2, 5):
        z1 = torch.randn(256, 384, device=device)
        z2 = z1 + 0.05 * torch.randn_like(z1)
        m_b1 = WorldModelArm("B1_Vanilla_ContLAM", "A_dinov2", 384, m_bench).to(device)
        m_gf = WorldModelArm("GaugeFlat-LAM", "A_dinov2", 384, m_bench).to(device)
        opt_b1 = torch.optim.AdamW(m_b1.parameters(), lr=1e-3)
        opt_gf = torch.optim.AdamW(m_gf.parameters(), lr=1e-3)

        for _ in range(10):
            u, _ = m_b1.infer_latent_action(z1, z2)
            loss = F.mse_loss(m_b1.predict_next(z1, u), z2) + 0.2 * m_b1.sigreg(u)
            opt_b1.zero_grad(set_to_none=True); loss.backward(); opt_b1.step()
            u2, _ = m_gf.infer_latent_action(z1, z2)
            j_t = m_gf.fdm.j_net(z1)
            zhat2 = m_gf.fdm.drift_only(z1) + torch.matmul(j_t, u2.unsqueeze(-1)).squeeze(-1)
            lpt, _ = parallel_transport_loss(m_gf.fdm.j_net, z1, z2, j_t_cached=j_t)
            llie, _ = lie_bracket_loss(m_gf.fdm.j_net, z1, subsample=64)
            loss2 = F.mse_loss(zhat2, z2) + 0.2 * m_gf.sigreg(u2) + 0.5 * lpt + 0.1 * llie
            opt_gf.zero_grad(set_to_none=True); loss2.backward(); opt_gf.step()

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(60):
            u, _ = m_b1.infer_latent_action(z1, z2)
            loss = F.mse_loss(m_b1.predict_next(z1, u), z2) + 0.2 * m_b1.sigreg(u)
            opt_b1.zero_grad(set_to_none=True); loss.backward(); opt_b1.step()
        torch.cuda.synchronize()
        dt_b1 = (time.perf_counter() - t0) / 60.0

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for step_idx in range(60):
            u2, _ = m_gf.infer_latent_action(z1, z2)
            j_t = m_gf.fdm.j_net(z1)
            zhat2 = m_gf.fdm.drift_only(z1) + torch.matmul(j_t, u2.unsqueeze(-1)).squeeze(-1)
            # Subsample L_PT on 64 transitions and O(1) 1-pair L_Lie on 32 transitions -> unbiased & ultra-fast!
            lpt, _ = parallel_transport_loss(m_gf.fdm.j_net, z1[:64], z2[:64], j_t_cached=j_t[:64])
            loss2 = F.mse_loss(zhat2, z2) + 0.2 * m_gf.sigreg(u2) + 0.5 * lpt
            if step_idx % 2 == 0:
                llie, _ = lie_bracket_loss(m_gf.fdm.j_net, z1, subsample=32)
                loss2 = loss2 + 0.2 * llie
            opt_gf.zero_grad(set_to_none=True); loss2.backward(); opt_gf.step()
        torch.cuda.synchronize()
        dt_gf = (time.perf_counter() - t0) / 60.0
        ratio = dt_gf / dt_b1
        print(f"[LATENCY m={m_bench}] B1={dt_b1*1000:.2f}ms/step | GaugeFlat={dt_gf*1000:.2f}ms/step | ratio={ratio:.2f}x")
        results[f"latency_m{m_bench}"] = {"b1_ms": dt_b1 * 1000.0, "gf_ms": dt_gf * 1000.0, "ratio": ratio}

    # 4. Patch #4b: Push-T hard engineering assertion (relative=True, deterministic set_state, corr(a, dp) > 0.7)
    env_p = PushTVisualEnv(img_size=64, action_repeat=2)
    assert env_p.relative is True, "Push-T must use relative continuous control!"
    img0, s0 = env_p.reset(seed=101)
    env_p.step(np.array([0.8, -0.4], dtype=np.float32), render=True)
    img0_again = env_p.set_state(s0)
    diff_reset = float(np.max(np.abs(img0.astype(np.float32) - img0_again.astype(np.float32))))
    rng_p = np.random.RandomState(101)
    a_list, dp_list = [], []
    for ep in range(6):
        env_p.reset(seed=500 + ep)
        for _ in range(20):
            p0 = env_p.get_state()[:2].copy()
            a = rng_p.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)
            env_p.step(a, render=False)
            p1 = env_p.get_state()[:2].copy()
            a_list.append(a)
            dp_list.append(p1 - p0)
    a_arr = np.stack(a_list)
    dp_arr = np.stack(dp_list)
    corr_x = float(np.corrcoef(a_arr[:, 0], dp_arr[:, 0])[0, 1])
    corr_y = float(np.corrcoef(a_arr[:, 1], dp_arr[:, 1])[0, 1])
    corr_mean = 0.5 * (corr_x + corr_y)
    env_p.close()
    print(f"[ASSERT P0#4b Push-T] relative={env_p.relative}, set_state_diff={diff_reset:.2f}, corr(a, dp)=({corr_x:.3f}, {corr_y:.3f}) mean={corr_mean:.3f}")
    assert diff_reset < 1e-4, f"Push-T set_state not deterministic: {diff_reset}"
    assert corr_mean > 0.7, f"Push-T corr(a, dp) <= 0.7: {corr_mean}"
    results["pusht_assert_4b"] = {"relative": True, "set_state_diff": diff_reset, "corr_mean": corr_mean}

    # 5. Patch #4c: Frozen DINOv2-S/14 CLS vs cls_patch_mean vs spatial4x4_jl on Reacher-Hard & OGBench cube-single!
    for mode in ("cls", "cls_patch_mean", "spatial4x4_jl"):
        enc = FrozenDINOv2Encoder(img_size=224, feature_mode=mode, device=device)
        env_r = DMControlPixelEnv("reacher", "hard", img_size=224, action_repeat=2)
        rng = np.random.RandomState(101)
        imgs_r, states_r = [], []
        for ep in range(25):
            img, _ = env_r.reset(seed=1000 + ep)
            acts = env_r.sample_action_sequence(20, rho=0.85, rng=rng)
            for t in range(20):
                imgs_r.append(img)
                states_r.append(env_r.get_task_metric_state())
                img, _ = env_r.step(acts[t], render=True)
        z_r = enc.encode_uint8_batch(np.stack(imgs_r), batch_size=64)
        s_r = np.stack(states_r)
        s_r_smooth = np.stack([s_r[:, 0], s_r[:, 1], np.cos(s_r[:, 2]), np.sin(s_r[:, 2]), np.cos(s_r[:, 3]), np.sin(s_r[:, 3])], axis=-1)
        w, b = fit_ridge_affine(z_r[:380], s_r_smooth[:380], alpha=50.0)
        r2_r_finger = _r2_score_np(s_r_smooth[380:, :2], (z_r[380:] @ w.T + b)[:, :2])
        r2_r_all = _r2_score_np(s_r_smooth[380:], z_r[380:] @ w.T + b)

        env_o = OGBenchCubeVisualEnv("visual-cube-single-play-v0", img_size=224, action_repeat=3)
        imgs_o, states_o = [], []
        for ep in range(16):
            img, _ = env_o.reset(seed=2000 + ep)
            target_xy = rng.uniform([-0.15, -0.15], [0.15, 0.15]).astype(np.float32)
            phase = 0
            for t in range(20):
                imgs_o.append(img)
                states_o.append(env_o.get_task_metric_state())
                act, phase = env_o.scripted_play_action(target_xy, phase, rng, noise_scale=0.25)
                img, _ = env_o.step(act, render=True)
        z_o = enc.encode_uint8_batch(np.stack(imgs_o), batch_size=64)
        s_o = np.stack(states_o)
        w2, b2 = fit_ridge_affine(z_o[:240], s_o[:240], alpha=50.0)
        r2_o_cube = _r2_score_np(s_o[240:, :2], (z_o[240:] @ w2.T + b2)[:, :2])
        r2_o_arm = _r2_score_np(s_o[240:, 3:6], (z_o[240:] @ w2.T + b2)[:, 3:6])
        env_o.close()
        results[f"dinov2_{mode}"] = {
            "reacher_finger_xy_r2": r2_r_finger,
            "reacher_smooth_r2": r2_r_all,
            "ogbench_cube_xy_r2": r2_o_cube,
            "ogbench_arm_xyz_r2": r2_o_arm,
        }
        print(f"[DINOv2 {mode:14s}] Reacher finger_xy R2={r2_r_finger:.3f} (all={r2_r_all:.3f}) | OGBench cube_xy R2={r2_o_cube:.3f}, arm_xyz R2={r2_o_arm:.3f}")

    with open("/root/qll/ar-exp/AR108-04/smoke_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("[SMOKE ALL PASS]")


if __name__ == "__main__":
    main()
