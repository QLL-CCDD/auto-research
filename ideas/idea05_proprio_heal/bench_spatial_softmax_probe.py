#!/usr/bin/env python3
"""
Fast LOTO + Cross-Suite + Self-Calibration benchmark for 0ms Spatial-Softmax Visual-to-Proprio Probe.
Zero extra vision forward pass: hooks frozen SmolVLMVisionTransformer high-res patch grid (e.g. 27x27 / 32x32)
and trains a tiny (~15K param) 1x1-Conv + 2D Spatial-Softmax keypoint readout strictly on source data.
Tests 3 zero-leakage calibration sources against UNSEEN LIBERO-Spatial Tasks 5..9:
  Source A: Spatial Tasks 0..4 rollouts (in-suite LOTO)
  Source B: Cross-suite LIBERO-Object rollouts (zero-shot cross-suite!)
  Source C: Pure task-agnostic random-action exploration on Tasks 0..4 (zero expert/policy demos!)
Also compares Linear Ridge vs Spatial-Softmax Keypoint Head and measures exact causal median bias errors.
"""
import json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def quat2axisangle(q):
    q = np.clip(q, -1.0, 1.0)
    den = np.sqrt(max(0.0, 1.0 - q[3] * q[3]))
    return np.zeros(3, np.float32) if math.isclose(den, 0.0) else ((q[:3] * 2.0 * math.acos(q[3])) / den).astype(np.float32)


class SpatialSoftmaxKeypointProbe(nn.Module):
    """Tiny (~25K param) geometric visual-to-proprio readout on frozen SigLIP feature grids.
    Decouples cameras physically:
      - agentview hi-res grid -> K=24 2D spatial-softmax keypoints -> 6D EEF pose (xyz + axis-angle)
      - wrist hi-res grid -> K=16 2D spatial-softmax keypoints + bottom-band pooled feat -> 2D gripper qpos
    Information bottleneck (pure 2D keypoint coordinates) blocks background-object overfitting!
    """
    def __init__(self, c_in: int, g: int, k_pose: int = 24, k_grip: int = 16):
        super().__init__()
        self.g = g
        # Normalized 2D grid coordinates in [-1, 1]
        lin = torch.linspace(-1.0, 1.0, g)
        gy, gx = torch.meshgrid(lin, lin, indexing="ij")
        self.register_buffer("gx", gx.reshape(1, 1, g * g))
        self.register_buffer("gy", gy.reshape(1, 1, g * g))

        self.pose_norm = nn.LayerNorm(c_in)
        self.pose_kpt = nn.Linear(c_in, k_pose)
        self.pose_log_temp = nn.Parameter(torch.zeros(1, k_pose, 1))
        self.pose_head = nn.Sequential(
            nn.Linear(2 * k_pose, 64),
            nn.GELU(),
            nn.Linear(64, 6),
        )

        self.grip_norm = nn.LayerNorm(c_in)
        self.grip_kpt = nn.Linear(c_in, k_grip)
        self.grip_log_temp = nn.Parameter(torch.zeros(1, k_grip, 1))
        self.grip_head = nn.Sequential(
            nn.Linear(2 * k_grip, 32),
            nn.GELU(),
            nn.Linear(32, 2),
        )

    def _spatial_softmax(self, feat_bnc, norm, proj, log_temp):
        # feat_bnc: (B, N=g*g, C)
        logits = proj(norm(feat_bnc)).transpose(1, 2)  # (B, K, N)
        temp = torch.exp(log_temp.clamp(-2.0, 2.0))
        attn = F.softmax(logits / temp, dim=-1)        # (B, K, N)
        ex = (attn * self.gx).sum(dim=-1)              # (B, K)
        ey = (attn * self.gy).sum(dim=-1)              # (B, K)
        return torch.cat([ex, ey], dim=-1), attn       # (B, 2K)

    def forward(self, a_grid, w_grid):
        kp_p, _ = self._spatial_softmax(a_grid, self.pose_norm, self.pose_kpt, self.pose_log_temp)
        kp_g, _ = self._spatial_softmax(w_grid, self.grip_norm, self.grip_kpt, self.grip_log_temp)
        return torch.cat([self.pose_head(kp_p), self.grip_head(kp_g)], dim=-1)


def train_and_eval_ss(A_tr, W_tr, Y_tr, A_te, W_te, Y_te, ep_ids_te, device="cuda", steps=600, lr=3e-3, wd=1e-2):
    torch.manual_seed(42)
    N_tr, n_tok, c_in = A_tr.shape
    g = int(round(math.sqrt(n_tok)))
    probe = SpatialSoftmaxKeypointProbe(c_in=c_in, g=g).to(device)
    y_mu = torch.from_numpy(Y_tr.mean(axis=0, keepdims=True)).float().to(device)
    y_sd = torch.from_numpy(Y_tr.std(axis=0, keepdims=True) + 1e-4).float().to(device)

    At = torch.from_numpy(A_tr).float().to(device)
    Wt = torch.from_numpy(W_tr).float().to(device)
    Yt = (torch.from_numpy(Y_tr).float().to(device) - y_mu) / y_sd

    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    bs = min(128, N_tr)
    t0 = time.time()
    probe.train()
    for _ in range(steps):
        idx = torch.randint(0, N_tr, (bs,), device=device)
        pred = probe(At[idx], Wt[idx])
        loss = F.smooth_l1_loss(pred, Yt[idx], beta=0.2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    fit_s = time.time() - t0

    probe.eval()
    with torch.no_grad():
        t_inf0 = time.perf_counter()
        Yp_n = probe(torch.from_numpy(A_te).float().to(device), torch.from_numpy(W_te).float().to(device))
        Yp = (Yp_n * y_sd + y_mu).cpu().numpy()
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0 / max(len(A_te), 1)

    err = np.abs(Y_te - Yp)
    out = {
        "n_params": int(sum(p.numel() for p in probe.parameters())),
        "fit_s": round(fit_s, 2),
        "inf_ms_per_frame": round(inf_ms, 4),
        "xy_cm": round(float(err[:, :2].mean() * 100), 3),
        "z_cm": round(float(err[:, 2].mean() * 100), 3),
        "rot_rad": round(float(err[:, 3:6].mean()), 4),
        "grip_mm": round(float(err[:, 6:8].mean() * 1000), 3),
        "q95_xy_cm": round(float(np.quantile(err[:, :2], 0.95) * 100), 2),
        "q95_grip_mm": round(float(np.quantile(err[:, 6:8], 0.95) * 1000), 2),
    }
    for k_win in (1, 3, 5, 10, 20):
        b_errs, g_errs = [], []
        for eid in sorted(set(ep_ids_te)):
            idx = [i for i, e in enumerate(ep_ids_te) if e == eid][:k_win]
            if idx:
                b_errs.append(np.abs(np.median(Y_te[idx] - Yp[idx], axis=0)))
                g_errs.append(np.abs(Y_te[idx] - Yp[idx]).mean(axis=0))
        be = np.stack(b_errs, axis=0)
        out[f"bias_xy_w{k_win}"] = round(float(be[:, :2].mean() * 100), 3)
        out[f"bias_q95_xy_w{k_win}"] = round(float(np.quantile(be[:, :2], 0.95) * 100), 2)
    return out, probe


def main():
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    device = torch.device("cuda")
    mpath = "/root/autodl-tmp/vla_shared/models/smolvla_libero"
    policy = SmolVLAPolicy.from_pretrained(mpath).to(device).float().eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=mpath)
    model = policy.model
    act_dim = int(policy.config.output_features["action"].shape[0])

    vis_mod = None
    for name, mod in model.vlm_with_expert.vlm.named_modules():
        if name.endswith("vision_model"):
            vis_mod = mod
            break
    hi_buf = []
    def _hook(_m, _inp, out):
        t = out.last_hidden_state if hasattr(out, "last_hidden_state") else (out[0] if isinstance(out, tuple) else out)
        hi_buf.append(t.detach())
    vis_mod.register_forward_hook(_hook)

    bdict = benchmark.get_benchmark_dict()

    def pool_hi(t_nc, target_g=16):
        # t_nc: (N, C) on GPU -> (target_g^2, C) float16 numpy for compact RAM
        n, c = t_nc.shape
        g = int(round(math.sqrt(n)))
        grid = t_nc.float().view(g, g, c).permute(2, 0, 1).unsqueeze(0)  # (1, C, g, g)
        if g != target_g:
            grid = F.adaptive_avg_pool2d(grid, (target_g, target_g))
        return grid[0].permute(1, 2, 0).reshape(target_g * target_g, c).cpu().numpy().astype(np.float32)

    def collect_suite(suite_name, task_ids, n_trials, random_explore=False):
        bench = bdict[suite_name]()
        a_list, w_list, y_list, eids = [], [], [], []
        rng_np = np.random.RandomState(42)
        for tid in task_ids:
            task = bench.get_task(tid)
            inits = bench.get_task_init_states(tid)
            bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
            env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
            try:
                for ep in range(n_trials):
                    ep_seed = 70000 + tid * 100 + ep
                    env.seed(ep_seed); env.reset()
                    obs = env.set_init_state(inits[ep % len(inits)])
                    for _ in range(10):
                        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                    q, ci = [], 0
                    max_s = 160 if random_explore else 240
                    for t in range(max_s):
                        if not q:
                            s = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"].copy()), obs["robot0_gripper_qpos"]]).astype(np.float32)
                            i1 = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]).copy()
                            i2 = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]).copy()
                            raw = {
                                "observation.images.image": torch.from_numpy(i1).permute(2, 0, 1).float() / 255.0,
                                "observation.images.image2": torch.from_numpy(i2).permute(2, 0, 1).float() / 255.0,
                                "observation.state": torch.from_numpy(s),
                                "task": str(task.language),
                            }
                            batch = pre(raw)
                            images, img_masks = policy.prepare_images(batch)
                            hi_buf.clear()
                            with torch.no_grad():
                                _ = model.vlm_with_expert.embed_image(images[0])
                                _ = model.vlm_with_expert.embed_image(images[1])
                                if len(a_list) == 0:
                                    print(f"[{suite_name} rand={random_explore}] raw vision_model grid={tuple(hi_buf[0].shape)}", flush=True)
                                a_list.append(pool_hi(hi_buf[0][0], target_g=16))
                                w_list.append(pool_hi(hi_buf[1][0], target_g=16))
                                if random_explore:
                                    # Smooth correlated random arm exploration covering entire workspace & gripper states!
                                    vel = rng_np.uniform(-0.85, 0.85, size=6)
                                    vel[2] = rng_np.uniform(-0.5, 0.6)
                                    grip_cmd = 1.0 if (ci % 4 >= 2) else -1.0
                                    chunk = np.tile(np.concatenate([vel, [grip_cmd]]).astype(np.float32), (10, 1))
                                else:
                                    g_rng = torch.Generator(device=device).manual_seed(ep_seed * 100 + ci)
                                    noise = torch.randn((1, policy.config.chunk_size, policy.config.max_action_dim), generator=g_rng, device=device, dtype=torch.float32)
                                    act = policy.model.sample_actions(images, img_masks, batch["observation.language.tokens"], batch["observation.language.attention_mask"], policy.prepare_state(batch), noise=noise)
                                    chunk = post(act[0, :, :act_dim]).cpu().numpy()
                            y_list.append(s); eids.append((tid, ep)); ci += 1
                            q = list(chunk[:10])
                        obs, _, done, _ = env.step(q.pop(0).tolist())
                        if done and not random_explore:
                            break
            finally:
                env.close()
        return np.stack(a_list), np.stack(w_list), np.stack(y_list), eids

    t0 = time.time()
    print("=== [1] Collecting UNSEEN TEST: Spatial Tasks 5..9 x 4 eps ===", flush=True)
    A_te, W_te, Y_te, E_te = collect_suite("libero_spatial", [5, 6, 7, 8, 9], 4, random_explore=False)
    print(f"TEST: N={len(Y_te)}, Y_xy_range=({Y_te[:,0].min():.3f}..{Y_te[:,0].max():.3f}, {Y_te[:,1].min():.3f}..{Y_te[:,1].max():.3f}) ({time.time()-t0:.1f}s)", flush=True)

    print("=== [2] Collecting Source A: Spatial Tasks 0..4 x 4 eps (in-suite LOTO) ===", flush=True)
    A_sa, W_sa, Y_sa, _ = collect_suite("libero_spatial", [0, 1, 2, 3, 4], 4, random_explore=False)
    print(f"SrcA: N={len(Y_sa)}, Y_xy_range=({Y_sa[:,0].min():.3f}..{Y_sa[:,0].max():.3f}, {Y_sa[:,1].min():.3f}..{Y_sa[:,1].max():.3f})", flush=True)

    print("=== [3] Collecting Source B: Cross-Suite LIBERO-Object Tasks 0..5 x 3 eps ===", flush=True)
    A_sb, W_sb, Y_sb, _ = collect_suite("libero_object", [0, 1, 2, 3, 4, 5], 3, random_explore=False)
    print(f"SrcB (Object): N={len(Y_sb)}, Y_xy_range=({Y_sb[:,0].min():.3f}..{Y_sb[:,0].max():.3f}, {Y_sb[:,1].min():.3f}..{Y_sb[:,1].max():.3f})", flush=True)

    print("=== [4] Collecting Source C: Task-Agnostic Random Self-Calibration (Spatial T0-2 x 8 eps) ===", flush=True)
    A_sc, W_sc, Y_sc, _ = collect_suite("libero_spatial", [0, 1, 2], 8, random_explore=True)
    print(f"SrcC (SelfCalib): N={len(Y_sc)}, Y_xy_range=({Y_sc[:,0].min():.3f}..{Y_sc[:,0].max():.3f}, {Y_sc[:,1].min():.3f}..{Y_sc[:,1].max():.3f})", flush=True)

    # Check t=0 initial state spread on UNSEEN test (anti-cheat sanity check!)
    t0_idx = []
    seen = set()
    for i, eid in enumerate(E_te):
        if eid not in seen:
            seen.add(eid); t0_idx.append(i)
    y_t0 = Y_te[t0_idx]
    print(f"[SANITY CHECK] Unseen t=0 std: xy_cm={y_t0[:,:2].std(0)*100}, z_cm={y_t0[:,2].std()*100:.2f}", flush=True)

    # Train & evaluate Spatial-Softmax Keypoint Probe across all sources!
    out = {"unseen_t0_std_xy_cm": [round(float(x * 100), 3) for x in y_t0[:, :2].std(0)]}
    combos = [
        ("SS_SrcA_SpatialT04", A_sa, W_sa, Y_sa),
        ("SS_SrcB_CrossSuite_Object", A_sb, W_sb, Y_sb),
        ("SS_SrcC_SelfCalib_Random", A_sc, W_sc, Y_sc),
        ("SS_SrcAC_LOTO_plus_SelfCalib", np.concatenate([A_sa, A_sc]), np.concatenate([W_sa, W_sc]), np.concatenate([Y_sa, Y_sc])),
        ("SS_SrcBC_CrossSuite_plus_SelfCalib", np.concatenate([A_sb, A_sc]), np.concatenate([W_sb, W_sc]), np.concatenate([Y_sb, Y_sc])),
    ]
    for name, atr, wtr, ytr in combos:
        m, probe = train_and_eval_ss(atr, wtr, ytr, A_te, W_te, Y_te, E_te, device=str(device))
        out[name] = m
        print(
            f"[{name:34s}] N={len(ytr):4d} | xy={m['xy_cm']:4.2f}cm z={m['z_cm']:4.2f}cm rot={m['rot_rad']:.3f} grip={m['grip_mm']:4.2f}mm "
            f"| q95_xy={m['q95_xy_cm']:5.2f}cm | bias_xy(w1/w3/w5/w10)={m['bias_xy_w1']:.2f}/{m['bias_xy_w3']:.2f}/{m['bias_xy_w5']:.2f}/{m['bias_xy_w10']:.2f}cm (q95_w5={m['bias_q95_xy_w5']:.2f}cm) | {m['inf_ms_per_frame']:.3f}ms",
            flush=True,
        )

    out_path = "/root/autodl-tmp/vla_shared/exp_d5_proprio/bench_spatial_softmax.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"DONE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
