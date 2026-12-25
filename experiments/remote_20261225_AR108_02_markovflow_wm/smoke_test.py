#!/usr/bin/env python3
import os, sys, time
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import torch
import tier1_harness as th
from env_ogbench_visual import (
    OGBenchVisualCubeEnv,
    verify_clean_vs_textured_zero_physics_leakage,
    collect_paired_dataset_and_eval_bank,
)
from models_markovflow import FlatConvNFWM, MarkovFlowWM, CompactLatentWM

fp32 = th.enforce_strict_fp32(101, deterministic=True)
device = torch.device("cuda")
print("FP32:", fp32, flush=True)

env = OGBenchVisualCubeEnv(env_id="visual-cube-single-play-v0", img_size=64)
print("Env:", env.env_id, "act_dim:", env.action_dim, "ctrl_hz:", env.control_hz, "cam:", env.camera_name, "tex:", env.texture_info, flush=True)
chk = verify_clean_vs_textured_zero_physics_leakage(env, seed=101)
print("t0_chk:", chk, flush=True)

bundle = collect_paired_dataset_and_eval_bank(
    env, n_train_eps=6, n_val_eps=2, n_probe_eps=2, ep_len=30, n_eval_subgoals=4, data_seed=2026
)
print("mini bundle meta:", bundle["meta"], flush=True)

x = torch.randn(4, 5, 3, 64, 64, device=device, dtype=torch.float32).clamp(-1, 1)
a = torch.randn(4, 4, env.action_dim, device=device, dtype=torch.float32).clamp(-1, 1)

for name, m in [
    ("FlatConvNFWM", FlatConvNFWM(env.action_dim, use_t0_anchor=True, lambda_inv=2.0)),
    ("MarkovFlowWM_strict", MarkovFlowWM(env.action_dim, mode="strict")),
    ("MarkovFlowWM_weak", MarkovFlowWM(env.action_dim, mode="weak_coupled")),
    ("LeWM_SIGReg", CompactLatentWM(env.action_dim, variant="lewm_sigreg")),
    ("LeWM_PixRecon", CompactLatentWM(env.action_dim, variant="lewm_pixrecon")),
    ("AE_Flow", CompactLatentWM(env.action_dim, variant="ae_flow")),
]:
    m = m.to(device)
    t0 = time.perf_counter()
    loss, met = m.compute_loss(x, a)
    loss.backward()
    torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    inv_err = None
    with torch.no_grad():
        m.eval()
        if isinstance(m, MarkovFlowWM):
            zd, zng, zns, _ = m.encode_split(x[:, 0])
            xr = m.decode_split(zd, zng, zns)
            inv_err = float((xr - x[:, 0]).flatten(1).norm(dim=1).mean().item())
        elif isinstance(m, FlatConvNFWM):
            z, _ = m.encode(x[:, 0])
            xr = m.decode(z)
            inv_err = float((xr - x[:, 0]).flatten(1).norm(dim=1).mean().item())
    print(f"  {name}: loss={loss.item():.4f} step_ms={dt_ms:.1f} inv_l2={inv_err} met={met}", flush=True)

env.close()
print("SMOKE_OK", flush=True)
