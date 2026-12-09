#!/usr/bin/env python3
"""90s offline LOTO benchmark of 0ms visual-to-proprio probes on SmolVLA (Tasks 0..4 -> Unseen Tasks 5..9)."""
import json, math, os, time
import numpy as np
import torch

def quat2axisangle(q):
    q = np.clip(q, -1.0, 1.0)
    den = np.sqrt(max(0.0, 1.0 - q[3] * q[3]))
    return np.zeros(3, np.float32) if math.isclose(den, 0.0) else ((q[:3] * 2.0 * math.acos(q[3])) / den).astype(np.float32)

def l2_dist_sq(A, B):
    a2 = np.sum(A * A, axis=1, keepdims=True)
    b2 = np.sum(B * B, axis=1, keepdims=True).T
    return np.maximum(a2 + b2 - 2.0 * (A @ B.T), 0.0)

def fit_predict_krr(X_tr, Y_tr, X_te, kernel="linear", alpha=10.0, gamma=None):
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-5
    A = (X_tr - mu) / sd
    B = (X_te - mu) / sd
    ym = Y_tr.mean(axis=0, keepdims=True)
    Y0 = Y_tr - ym
    if kernel == "linear":
        scale = 1.0 / A.shape[1]
        Ktr = (A @ A.T) * scale
        Kte = (B @ A.T) * scale
    else:
        Dtr = l2_dist_sq(A, A)
        Dte = l2_dist_sq(B, A)
        if gamma is None:
            med = float(np.median(Dtr[Dtr > 0])) if np.any(Dtr > 0) else float(A.shape[1])
            gamma = 1.0 / max(med, 1e-6)
        if kernel == "rbf":
            Ktr = np.exp(-gamma * Dtr)
            Kte = np.exp(-gamma * Dte)
        elif kernel == "laplace":
            s_g = math.sqrt(gamma)
            Ktr = np.exp(-s_g * np.sqrt(Dtr + 1e-12))
            Kte = np.exp(-s_g * np.sqrt(Dte + 1e-12))
        elif kernel == "matern32":
            r_tr = math.sqrt(3.0 * gamma) * np.sqrt(Dtr + 1e-12)
            r_te = math.sqrt(3.0 * gamma) * np.sqrt(Dte + 1e-12)
            Ktr = (1.0 + r_tr) * np.exp(-r_tr)
            Kte = (1.0 + r_te) * np.exp(-r_te)
        else:
            raise ValueError(kernel)
    w = np.linalg.solve(Ktr + alpha * np.eye(len(A), dtype=np.float64), Y0)
    return (Kte @ w + ym).astype(np.float32)

def eval_preds(Y_true, Y_pred, ep_ids):
    err = np.abs(Y_true - Y_pred)
    out = {
        "xy_cm": round(float(err[:, :2].mean() * 100), 3),
        "z_cm": round(float(err[:, 2].mean() * 100), 3),
        "rot_rad": round(float(err[:, 3:6].mean()), 4),
        "grip_mm": round(float(err[:, 6:8].mean() * 1000), 3),
        "q95_xy_cm": round(float(np.quantile(err[:, :2], 0.95) * 100), 2),
        "q95_grip_mm": round(float(np.quantile(err[:, 6:8], 0.95) * 1000), 2),
    }
    # Episode-level causal median residual error (equivalent to constant-bias estimation error!)
    for k_win in (1, 3, 5, 10):
        b_errs = []
        for eid in sorted(set(ep_ids)):
            idx = [i for i, e in enumerate(ep_ids) if e == eid][:k_win]
            if idx:
                med_err = np.abs(np.median(Y_true[idx] - Y_pred[idx], axis=0))
                b_errs.append(med_err)
        be = np.stack(b_errs, axis=0)
        out[f"bias_xy_cm_w{k_win}"] = round(float(be[:, :2].mean() * 100), 3)
        out[f"bias_q95_xy_cm_w{k_win}"] = round(float(np.quantile(be[:, :2], 0.95) * 100), 2)
    return out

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

    # Inspect vision tower for pre-connector hi-res hook
    vlm = model.vlm_with_expert.vlm
    vis_mod = None
    for name, mod in vlm.named_modules():
        if name.endswith("vision_model"):
            vis_mod = mod
            print(f"Found vision_model hook target: {name} -> {type(mod).__name__}", flush=True)
            break
    hi_buf = []
    if vis_mod is not None:
        def _hook(_m, _inp, out):
            t = out.last_hidden_state if hasattr(out, "last_hidden_state") else (out[0] if isinstance(out, tuple) else out)
            hi_buf.append(t.detach())
        vis_mod.register_forward_hook(_hook)

    bench = benchmark.get_benchmark_dict()["libero_spatial"]()
    def collect(task_ids, n_trials):
        a_post, w_post, a_pre, w_pre, a_px, w_px, ys, eids = [], [], [], [], [], [], [], []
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
                    for t in range(240):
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
                                e0 = model.vlm_with_expert.embed_image(images[0])[0].float()  # (64, 960)
                                e1 = model.vlm_with_expert.embed_image(images[1])[0].float()  # (64, 960)
                                # Full 64x960 channel-pooled by 2x -> 30720D (or 4x -> 15360D, exact!)
                                a_post.append(e0.view(64, 240, 4).mean(-1).reshape(-1).cpu().numpy())
                                w_post.append(e1.view(64, 240, 4).mean(-1).reshape(-1).cpu().numpy())
                                if len(hi_buf) >= 2:
                                    # hi_buf[0]: (1, N_hi, D_hi) e.g. (1, 1024, 768) -> 16x16x64 = 16384D
                                    for buf_t, dst in ((hi_buf[0][0].float(), a_pre), (hi_buf[1][0].float(), w_pre)):
                                        nh, dh = buf_t.shape
                                        g = int(round(math.sqrt(nh)))
                                        if g * g == nh and g >= 16:
                                            step = g // 16
                                            g16 = buf_t.view(g, g, dh)[:step*16, :step*16].view(16, step, 16, step, dh).mean((1, 3))
                                            dc = dh // 64
                                            dst.append(g16.view(256, 64, dc).mean(-1).reshape(-1).cpu().numpy())
                                        else:
                                            dst.append(buf_t.mean(0).cpu().numpy())
                                # Also compact 32x32 RGB pixels (3072D) as pure-pixel sanity check
                                a_px.append(torch.nn.functional.avg_pool2d(raw["observation.images.image"].unsqueeze(0), 8).reshape(-1).numpy())
                                w_px.append(torch.nn.functional.avg_pool2d(raw["observation.images.image2"].unsqueeze(0), 8).reshape(-1).numpy())
                                # Step real policy action to traverse genuine state space
                                g_rng = torch.Generator(device=device).manual_seed(ep_seed * 100 + ci)
                                noise = torch.randn((1, policy.config.chunk_size, policy.config.max_action_dim), generator=g_rng, device=device, dtype=torch.float32)
                                act = policy.model.sample_actions(images, img_masks, batch["observation.language.tokens"], batch["observation.language.attention_mask"], policy.prepare_state(batch), noise=noise)
                                chunk = post(act[0, :, :act_dim]).cpu().numpy()
                            ys.append(s); eids.append((tid, ep)); ci += 1
                            q = list(chunk[:10])
                        obs, _, done, _ = env.step(q.pop(0).tolist())
                        if done:
                            break
            finally:
                env.close()
        return {
            "a_post": np.stack(a_post), "w_post": np.stack(w_post),
            "a_pre": np.stack(a_pre) if a_pre else None, "w_pre": np.stack(w_pre) if w_pre else None,
            "a_px": np.stack(a_px), "w_px": np.stack(w_px),
            "Y": np.stack(ys), "eids": eids,
        }

    t0 = time.time()
    print("Collecting CAL (Tasks 0..4 x 4 eps)...", flush=True)
    cal = collect([0, 1, 2, 3, 4], 4)
    print(f"CAL frames={len(cal['Y'])}, a_post={cal['a_post'].shape}, a_pre={None if cal['a_pre'] is None else cal['a_pre'].shape} ({time.time()-t0:.1f}s)", flush=True)
    t1 = time.time()
    print("Collecting UNSEEN TEST (Tasks 5..9 x 4 eps)...", flush=True)
    te = collect([5, 6, 7, 8, 9], 4)
    print(f"TEST frames={len(te['Y'])} ({time.time()-t1:.1f}s)", flush=True)

    results = {}
    def run_combo(name, f_pos_tr, f_pos_te, f_grip_tr, f_grip_te, kernel, alpha):
        yp = np.zeros_like(te["Y"])
        yp[:, :6] = fit_predict_krr(f_pos_tr, cal["Y"][:, :6], f_pos_te, kernel=kernel, alpha=alpha)
        yp[:, 6:8] = fit_predict_krr(f_grip_tr, cal["Y"][:, 6:8], f_grip_te, kernel=kernel, alpha=alpha)
        m = eval_preds(te["Y"], yp, te["eids"])
        results[name] = m
        print(f"[{name:30s}] xy={m['xy_cm']:5.2f}cm z={m['z_cm']:4.2f}cm rot={m['rot_rad']:.3f} grip={m['grip_mm']:4.2f}mm | b_xy(w1/w3/w5)={m['bias_xy_cm_w1']:.2f}/{m['bias_xy_cm_w3']:.2f}/{m['bias_xy_cm_w5']:.2f}cm (q95_w5={m['bias_q95_xy_cm_w5']:.2f}cm)", flush=True)

    # 1) Joint 8x8 linear vs decoupled 8x8 linear/rbf/laplace/matern32
    j_tr = np.concatenate([cal["a_post"], cal["w_post"]], axis=1)
    j_te = np.concatenate([te["a_post"], te["w_post"]], axis=1)
    run_combo("P0_joint_8x8_lin", j_tr, j_te, j_tr, j_te, "linear", 0.05)
    for k in ("linear", "rbf", "laplace", "matern32"):
        for al in (0.005, 0.02, 0.1):
            run_combo(f"P1_dec_8x8_{k}_a{al}", cal["a_post"], te["a_post"], cal["w_post"], te["w_post"], k, al)
    # 2) Pre-connector hi-res 16x16 SigLIP patch grid!
    if cal["a_pre"] is not None:
        for k in ("linear", "laplace", "matern32"):
            for al in (0.005, 0.02, 0.1):
                run_combo(f"P2_hires16_{k}_a{al}", cal["a_pre"], te["a_pre"], cal["w_pre"], te["w_pre"], k, al)
        # Fused hi-res + post
        fp_tr = np.concatenate([cal["a_pre"], cal["a_post"]], axis=1)
        fp_te = np.concatenate([te["a_pre"], te["a_post"]], axis=1)
        fg_tr = np.concatenate([cal["w_pre"], cal["w_post"]], axis=1)
        fg_te = np.concatenate([te["w_pre"], te["w_post"]], axis=1)
        for k in ("laplace", "matern32"):
            run_combo(f"P3_fused_{k}_a0.01", fp_tr, fp_te, fg_tr, fg_te, k, 0.01)
    # 3) Dual-cam weighted (agent + 0.35*wrist for xyz/rot) & pure pixel baseline
    dc_tr = np.concatenate([cal["a_post"], 0.35 * cal["w_post"]], axis=1)
    dc_te = np.concatenate([te["a_post"], 0.35 * te["w_post"]], axis=1)
    run_combo("P4_dualcam_8x8_lap_a0.01", dc_tr, dc_te, cal["w_post"], te["w_post"], "laplace", 0.01)
    run_combo("P5_pixel32_dec_lap_a0.01", cal["a_px"], te["a_px"], cal["w_px"], te["w_px"], "laplace", 0.01)

    out_path = "/root/autodl-tmp/vla_shared/exp_d5_proprio/bench_probes_loto.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"DONE -> {out_path}", flush=True)

if __name__ == "__main__":
    main()
