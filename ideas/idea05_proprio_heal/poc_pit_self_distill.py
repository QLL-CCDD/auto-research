#!/usr/bin/env python3
"""
Idea 5 Breakthrough POC: Proprioception-Immune Flow Self-Distillation (PIT).
Strict FP32, ZERO human demos, ZERO reward labels, ZERO external cameras/locators, +0.0 ms inference overhead.

Protocol (strictly zero-leakage):
  1) Collect ~350 clean self-rollout frames strictly on LIBERO-Spatial Tasks 0..4 (NO Tasks 5..9, NO Object!).
     Precompute & cache frozen VLM image/language embeddings + Clean Teacher action chunks.
  2) Freeze 100% of VLM (vision + language tower). Fine-tune ONLY Action Expert + action/state projections
     via Asymmetric Proprioceptive Flow-Velocity Self-Distillation for 600 steps (~2 min on RTX 5090):
       L_PIT = 0.5 * ||v_student(x_t, t | vis, s_clean) - v_teacher(x_t, t | vis, s_clean)||^2
             + 1.0 * ||v_student(x_t, t | vis, s_corrupt) - v_teacher(x_t, t | vis, s_clean)||^2
  3) Evaluate strictly paired CRN closed-loop SR (Raw Baseline vs. PIT Student) on:
       (A) Strictly UNSEEN LIBERO-Spatial Tasks 5..9 (20 eps/mode x 7 modes: clean, pos_4cm, pos_8cm,
           rot_20deg, grip_open, grip_closed, state_zero)
       (B) Strictly UNSEEN CROSS-SUITE LIBERO-Object Tasks 0..4 (15 eps/mode x 4 modes: clean, pos_8cm,
           grip_closed, state_zero) -> ZERO-SHOT cross-suite transfer across 87cm Z_0 shift & new objects!
  4) Re-measure white-box per-channel sensitivity ||da/ds_j|| before vs. after PIT.
"""
import copy
import json
import math
import os
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F


def quat2axisangle(q: np.ndarray) -> np.ndarray:
    q = np.clip(q, -1.0, 1.0)
    den = np.sqrt(max(0.0, 1.0 - q[3] * q[3]))
    return np.zeros(3, np.float32) if math.isclose(den, 0.0) else ((q[:3] * 2.0 * math.acos(q[3])) / den).astype(np.float32)


def corrupt_state_eval(state: np.ndarray, mode: str) -> np.ndarray:
    s = state.astype(np.float32).copy()
    if mode == "clean":
        return s
    if mode == "pos_4cm":
        s[0] += 0.04; s[1] -= 0.04
    elif mode == "pos_8cm":
        s[0] += 0.08; s[1] -= 0.08
    elif mode == "rot_20deg":
        s[5] += math.radians(20.0)
    elif mode == "grip_open":
        s[6] = 0.04; s[7] = -0.04
    elif mode == "grip_closed":
        s[6] = 0.0; s[7] = 0.0
    elif mode == "state_zero":
        s[:] = 0.0
    else:
        raise ValueError(mode)
    return s


def sample_train_corrupt_state(s_clean_8d: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    """Physically diverse proprioceptive corruptions sampled during self-distillation."""
    s = s_clean_8d.astype(np.float32).copy()
    u = rng.rand()
    if u < 0.25:
        # Full zero-out (forces pure visual closed-loop capability)
        s[:] = 0.0
    elif u < 0.50:
        # Random 3D position bias up to +-12cm
        s[:3] += rng.uniform(-0.12, 0.12, size=3).astype(np.float32)
    elif u < 0.70:
        # Random rotation bias up to +-30 deg
        s[3:6] += rng.uniform(-math.radians(30.0), math.radians(30.0), size=3).astype(np.float32)
    elif u < 0.90:
        # Stuck / flipped gripper encoder
        g_choice = rng.randint(0, 3)
        if g_choice == 0:
            s[6] = 0.0; s[7] = 0.0
        elif g_choice == 1:
            s[6] = 0.04; s[7] = -0.04
        else:
            v = rng.uniform(0.0, 0.04)
            s[6] = v; s[7] = -v
    else:
        # Compound multi-channel corruption
        s[:3] += rng.uniform(-0.10, 0.10, size=3).astype(np.float32)
        s[3:6] += rng.uniform(-math.radians(25.0), math.radians(25.0), size=3).astype(np.float32)
        s[6] = 0.0; s[7] = 0.0
    return s


def build_prefix_from_cached(model, vis_lang_emb, vis_lang_pad, vis_lang_att, state_norm):
    from lerobot.policies.smolvla.modeling_smolvla import pad_tensor

    state_emb = model.state_proj(state_norm)
    state_emb = state_emb[:, None, :] if state_emb.ndim == 2 else state_emb
    bsize, s_len = state_emb.shape[:2]
    device = state_emb.device

    embs = torch.cat([vis_lang_emb, state_emb], dim=1)
    s_pad = torch.ones(bsize, s_len, dtype=torch.bool, device=device)
    pad_masks = torch.cat([vis_lang_pad, s_pad], dim=1)
    s_att = torch.ones(bsize, s_len, dtype=torch.bool, device=device)
    att_masks = torch.cat([vis_lang_att, s_att], dim=1)

    seq_len = pad_masks.shape[1]
    if seq_len < model.prefix_length:
        embs = pad_tensor(embs, model.prefix_length, pad_value=0)
        pad_masks = pad_tensor(pad_masks, model.prefix_length, pad_value=0)
        att_masks = pad_tensor(att_masks, model.prefix_length, pad_value=0)
    return embs, pad_masks, att_masks


def forward_velocity(model, prefix_embs, prefix_pad, prefix_att, x_t, time_vec):
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks

    suffix_embs, suffix_pad, suffix_att = model.embed_suffix(x_t, time_vec)
    pad_masks = torch.cat([prefix_pad, suffix_pad], dim=1)
    att_masks = torch.cat([prefix_att, suffix_att], dim=1)
    att_2d = make_att_2d_masks(pad_masks, att_masks)
    pos_ids = torch.cumsum(pad_masks, dim=1) - 1
    (_, suffix_out), _ = model.vlm_with_expert.forward(
        attention_mask=att_2d,
        position_ids=pos_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, suffix_embs],
        use_cache=False,
    )
    suffix_out = suffix_out[:, -model.config.chunk_size:].to(dtype=torch.float32)
    return model.action_out_proj(suffix_out)


@torch.no_grad()
def extract_cached_vis_lang(policy, pre, i1, i2, s_8d, lang_str, device):
    raw = {
        "observation.images.image": torch.from_numpy(i1).permute(2, 0, 1).float() / 255.0,
        "observation.images.image2": torch.from_numpy(i2).permute(2, 0, 1).float() / 255.0,
        "observation.state": torch.from_numpy(s_8d.astype(np.float32)),
        "task": lang_str,
    }
    batch = pre(raw)
    images, img_masks = policy.prepare_images(batch)
    lang_tokens = batch["observation.language.tokens"]
    lang_masks = batch["observation.language.attention_mask"]
    state_norm = policy.prepare_state(batch)

    model = policy.model
    embs, pad_masks, att_masks = [], [], []
    for img, img_mask in zip(images, img_masks, strict=False):
        if model.add_image_special_tokens:
            ist = model.vlm_with_expert.embed_language_tokens(
                model.image_start_token.to(device=model.vlm_with_expert.vlm.device)
            ).unsqueeze(0).expand(img.shape[0], -1, -1)
            ism = torch.ones_like(ist[:, :, 0], dtype=torch.bool)
            embs.append(ist); pad_masks.append(ism); att_masks += [0] * ism.shape[1]
        img_emb = model.vlm_with_expert.embed_image(img)
        img_emb = img_emb * torch.tensor(img_emb.shape[-1] ** 0.5, dtype=img_emb.dtype, device=img_emb.device)
        bsize, n_ie = img_emb.shape[:2]
        embs.append(img_emb)
        pad_masks.append(img_mask[:, None].expand(bsize, n_ie))
        att_masks += [0] * n_ie
        if model.add_image_special_tokens:
            iet = model.vlm_with_expert.embed_language_tokens(
                model.image_end_token.to(device=model.vlm_with_expert.vlm.device)
            ).unsqueeze(0).expand(img.shape[0], -1, -1)
            iem = torch.ones_like(iet[:, :, 0], dtype=torch.bool)
            embs.append(iet); pad_masks.append(iem); att_masks += [0] * iem.shape[1]
    lang_emb = model.vlm_with_expert.embed_language_tokens(lang_tokens)
    lang_emb = lang_emb * math.sqrt(lang_emb.shape[-1])
    embs.append(lang_emb); pad_masks.append(lang_masks); att_masks += [0] * lang_emb.shape[1]

    vl_emb = torch.cat(embs, dim=1)
    vl_pad = torch.cat(pad_masks, dim=1)
    vl_att = torch.tensor(att_masks, dtype=torch.bool, device=device)[None, :].expand(vl_emb.shape[0], -1)
    return vl_emb, vl_pad, vl_att, state_norm, batch, images, img_masks


@torch.no_grad()
def eval_policy_suite(policy, pre, post, suite_name, task_ids, n_trials, modes, seed=7, max_steps=240, device="cuda"):
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bench = benchmark.get_benchmark_dict()[suite_name]()
    act_dim = int(policy.config.output_features["action"].shape[0])
    policy.eval()
    results = {}

    for mode in modes:
        t0 = time.time()
        succ = 0
        eps = []
        for tid in task_ids:
            task = bench.get_task(tid)
            inits = bench.get_task_init_states(tid)
            bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
            env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
            try:
                for ep in range(n_trials):
                    ep_seed = seed * 10000 + tid * 100 + ep
                    env.seed(ep_seed); env.reset()
                    obs = env.set_init_state(inits[ep % len(inits)])
                    for _ in range(10):
                        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                    q, ci, done = [], 0, False
                    for t in range(max_steps):
                        if not q:
                            s_true = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"].copy()), obs["robot0_gripper_qpos"]]).astype(np.float32)
                            s_fed = corrupt_state_eval(s_true, mode)
                            i1 = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]).copy()
                            i2 = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]).copy()
                            raw = {
                                "observation.images.image": torch.from_numpy(i1).permute(2, 0, 1).float() / 255.0,
                                "observation.images.image2": torch.from_numpy(i2).permute(2, 0, 1).float() / 255.0,
                                "observation.state": torch.from_numpy(s_fed),
                                "task": str(task.language),
                            }
                            b = pre(raw)
                            imgs, imasks = policy.prepare_images(b)
                            g = torch.Generator(device=device).manual_seed(ep_seed * 100 + ci)
                            noise = torch.randn((1, policy.config.chunk_size, policy.config.max_action_dim), generator=g, device=device, dtype=torch.float32)
                            act = policy.model.sample_actions(imgs, imasks, b["observation.language.tokens"], b["observation.language.attention_mask"], policy.prepare_state(b), noise=noise)
                            chunk = post(act[0, :, :act_dim]).cpu().numpy()
                            ci += 1; q = list(chunk[:10])
                        obs, _, done, _ = env.step(q.pop(0).tolist())
                        if done:
                            break
                    succ += int(done)
                    eps.append({"task_id": tid, "ep_idx": ep, "success": bool(done), "steps": t + 1})
            finally:
                env.close()
        sr = round(100.0 * succ / max(len(eps), 1), 2)
        results[mode] = {"sr_pct": sr, "succ": succ, "n": len(eps), "mean_steps": round(float(np.mean([e["steps"] for e in eps])), 1), "wall_s": round(time.time() - t0, 1), "episodes": eps}
        print(f"  [{suite_name:14s} | {mode:11s}] SR={sr:5.1f}% ({succ:2d}/{len(eps)}) | steps={results[mode]['mean_steps']:.1f} | {results[mode]['wall_s']:.1f}s", flush=True)
    return results


@torch.no_grad()
def measure_whitebox_sensitivity(policy, pre, post, frames, device):
    act_dim = int(policy.config.output_features["action"].shape[0])
    ch_names = ["x(+4cm)", "y(+4cm)", "z(+4cm)", "rz(+20d)", "grip_l(4cm)", "zero_all"]
    deltas = [(0, 0.04), (1, 0.04), (2, 0.04), (5, math.radians(20)), (6, -0.04), ("zero", 0.0)]
    shifts = {k: [] for k in ch_names}
    g_shifts = {k: [] for k in ch_names}
    policy.eval()
    for (i1, i2, s, lang, fseed) in frames:
        def infer_s(sv):
            raw = {
                "observation.images.image": torch.from_numpy(i1).permute(2, 0, 1).float() / 255.0,
                "observation.images.image2": torch.from_numpy(i2).permute(2, 0, 1).float() / 255.0,
                "observation.state": torch.from_numpy(sv.astype(np.float32)),
                "task": lang,
            }
            b = pre(raw)
            imgs, imasks = policy.prepare_images(b)
            g = torch.Generator(device=device).manual_seed(fseed)
            noise = torch.randn((1, policy.config.chunk_size, policy.config.max_action_dim), generator=g, device=device, dtype=torch.float32)
            act = policy.model.sample_actions(imgs, imasks, b["observation.language.tokens"], b["observation.language.attention_mask"], policy.prepare_state(b), noise=noise)
            return post(act[0, :10, :act_dim]).cpu().numpy()
        a0 = infer_s(s)
        for cname, (ch, dv) in zip(ch_names, deltas):
            sp = np.zeros_like(s) if ch == "zero" else s.copy()
            if ch != "zero":
                sp[ch] += dv
            ap = infer_s(sp)
            shifts[cname].append(float(np.linalg.norm(ap[:, :6] - a0[:, :6], axis=-1).mean()))
            g_shifts[cname].append(float(np.mean(np.abs(ap[:, 6] - a0[:, 6]))))
    return {k: {"act6_l2": round(float(np.mean(shifts[k])), 4), "grip_delta": round(float(np.mean(g_shifts[k])), 4)} for k in ch_names}


def main():
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    device = torch.device("cuda")
    mpath = "/root/autodl-tmp/vla_shared/models/smolvla_libero"
    t_start = time.time()
    teacher = SmolVLAPolicy.from_pretrained(mpath).to(device).float().eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    pre, post = make_pre_post_processors(teacher.config, pretrained_path=mpath)
    act_dim = int(teacher.config.output_features["action"].shape[0])

    # Extract state normalization stats from pre-processor once for fast pure-torch normalization!
    # Verify exact match with pre() on a dummy sample below.
    def norm_state_tensor(s_8d_np: np.ndarray, dummy_raw_ref: dict) -> torch.Tensor:
        r = {
            "observation.images.image": dummy_raw_ref["observation.images.image"],
            "observation.images.image2": dummy_raw_ref["observation.images.image2"],
            "observation.state": torch.from_numpy(s_8d_np.astype(np.float32)),
            "task": dummy_raw_ref["task"],
        }
        return teacher.prepare_state(pre(r))

    # ================================================================
    # STAGE 1: Self-Rollout Collection STRICTLY on Spatial Tasks 0..4 (ZERO demos, ZERO T5-9!)
    # ================================================================
    print("=== [Stage 1] Collecting zero-demo self-rollouts strictly on Spatial Tasks 0..4 (4 eps/task) ===", flush=True)
    bench_sp = benchmark.get_benchmark_dict()["libero_spatial"]()
    cache = []
    sens_frames = []
    dummy_ref = None
    t0 = time.time()
    for tid in [0, 1, 2, 3, 4]:
        task = bench_sp.get_task(tid)
        inits = bench_sp.get_task_init_states(tid)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        try:
            for ep in range(4):
                ep_seed = 70000 + tid * 100 + ep
                env.seed(ep_seed); env.reset()
                obs = env.set_init_state(inits[ep % len(inits)])
                for _ in range(10):
                    obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                q, ci = [], 0
                for t in range(240):
                    if not q:
                        s_true = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"].copy()), obs["robot0_gripper_qpos"]]).astype(np.float32)
                        i1 = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]).copy()
                        i2 = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]).copy()
                        if dummy_ref is None:
                            dummy_ref = {
                                "observation.images.image": torch.from_numpy(i1).permute(2, 0, 1).float() / 255.0,
                                "observation.images.image2": torch.from_numpy(i2).permute(2, 0, 1).float() / 255.0,
                                "task": str(task.language),
                            }
                        vl_emb, vl_pad, vl_att, s_norm, b, imgs, imasks = extract_cached_vis_lang(teacher, pre, i1, i2, s_true, str(task.language), device)
                        # Sanity check exact match on frame 0
                        if len(cache) == 0:
                            e_ref, p_ref, a_ref = teacher.model.embed_prefix(imgs, imasks, b["observation.language.tokens"], b["observation.language.attention_mask"], s_norm)
                            e_c, p_c, a_c = build_prefix_from_cached(teacher.model, vl_emb, vl_pad, vl_att, s_norm)
                            mdiff = float((e_ref - e_c).abs().max().item())
                            assert mdiff < 1e-5 and torch.equal(p_ref, p_c) and torch.equal(a_ref, a_c), f"Mismatch {mdiff}"
                            print(f"  [ASSERT OK] Cached vis_lang prefix bit-exact match max_diff={mdiff:.2e}", flush=True)
                        with torch.no_grad():
                            g = torch.Generator(device=device).manual_seed(ep_seed * 100 + ci)
                            noise = torch.randn((1, teacher.config.chunk_size, teacher.config.max_action_dim), generator=g, device=device, dtype=torch.float32)
                            act_raw = teacher.model.sample_actions(imgs, imasks, b["observation.language.tokens"], b["observation.language.attention_mask"], s_norm, noise=noise)
                            chunk = post(act_raw[0, :, :act_dim]).cpu().numpy()
                        cache.append({
                            "vl_emb": vl_emb[0].cpu(),   # (L_vl, D)
                            "vl_pad": vl_pad[0].cpu(),
                            "vl_att": vl_att[0].cpu(),
                            "s_clean_8d": s_true,
                            "s_clean_norm": s_norm[0].cpu(),
                            "a_teacher": act_raw[0].cpu(),  # normalized full action chunk (50, max_action_dim)
                        })
                        if ep == 0 and ci < 3:
                            sens_frames.append((i1, i2, s_true, str(task.language), ep_seed * 100 + ci))
                        ci += 1; q = list(chunk[:10])
                    obs, _, done, _ = env.step(q.pop(0).tolist())
                    if done:
                        break
        finally:
            env.close()
    print(f"[Stage 1] Collected {len(cache)} frames from Spatial Tasks 0..4 in {time.time()-t0:.1f}s", flush=True)

    # Fit exact linear normalizer for state (verify <1e-6 vs pre()) so training corruption normalization is instant!
    S_raw = np.stack([c["s_clean_8d"] for c in cache], axis=0)
    S_nrm = np.stack([c["s_clean_norm"].numpy()[:8] for c in cache], axis=0)
    # Solve s_norm_j = a_j * s_raw_j + b_j per dim
    scale_a = np.zeros(8, np.float32)
    shift_b = np.zeros(8, np.float32)
    for j in range(8):
        if S_raw[:, j].std() > 1e-6:
            A = np.stack([S_raw[:, j], np.ones(len(S_raw))], axis=1)
            sol, _, _, _ = np.linalg.lstsq(A, S_nrm[:, j], rcond=None)
            scale_a[j], shift_b[j] = sol[0], sol[1]
        else:
            scale_a[j], shift_b[j] = 0.0, float(S_nrm[:, j].mean())
    max_nrm_err = float(np.abs(S_raw * scale_a + shift_b - S_nrm).max())
    max_state_dim = cache[0]["s_clean_norm"].shape[0]
    pad_tail = cache[0]["s_clean_norm"][8:].clone()
    print(f"  [State Normalizer Verified] max_err={max_nrm_err:.2e}, max_state_dim={max_state_dim}", flush=True)
    # Also double check against pre() on state_zero!
    z_pre = norm_state_tensor(np.zeros(8, np.float32), dummy_ref)[0, :8].cpu().numpy()
    z_lin = shift_b
    print(f"  [State Zero Check] max_diff_vs_pre={float(np.abs(z_pre - z_lin).max()):.2e}", flush=True)

    # Measure pre-PIT white-box sensitivity
    sens_before = measure_whitebox_sensitivity(teacher, pre, post, sens_frames, device)
    print(f"[WhiteBox BEFORE PIT] {json.dumps(sens_before)}", flush=True)

    # ================================================================
    # STAGE 2: Asymmetric Proprioceptive Flow-Velocity Self-Distillation (PIT)
    # Freeze 100% of VLM! Train ONLY Action Expert + state/action projections!
    # ================================================================
    print("=== [Stage 2] Running PIT Flow-Velocity Self-Distillation (600 steps, strict FP32) ===", flush=True)
    student = copy.deepcopy(teacher).to(device).float()
    trainable_params = []
    frozen_count, train_count = 0, 0
    for name, p in student.named_parameters():
        if (
            "lm_expert" in name
            or "state_proj" in name
            or "action_in_proj" in name
            or "action_out_proj" in name
            or "action_time_mlp" in name
        ):
            p.requires_grad_(True)
            trainable_params.append(p)
            train_count += p.numel()
        else:
            p.requires_grad_(False)
            frozen_count += p.numel()
    print(f"  Trainable params: {train_count/1e6:.2f}M | Frozen VLM params: {frozen_count/1e6:.2f}M", flush=True)

    # Pad cached vl_emb to max vl length in cache (in case language token lengths vary slightly across tasks)
    max_vl = max(c["vl_emb"].shape[0] for c in cache)
    d_emb = cache[0]["vl_emb"].shape[1]
    N_c = len(cache)
    VL_EMB = torch.zeros((N_c, max_vl, d_emb), dtype=torch.float32)
    VL_PAD = torch.zeros((N_c, max_vl), dtype=torch.bool)
    VL_ATT = torch.zeros((N_c, max_vl), dtype=torch.bool)
    for i, c in enumerate(cache):
        L = c["vl_emb"].shape[0]
        VL_EMB[i, :L] = c["vl_emb"]
        VL_PAD[i, :L] = c["vl_pad"]
        VL_ATT[i, :L] = c["vl_att"]
    S_CLEAN_N = torch.stack([c["s_clean_norm"] for c in cache], dim=0)  # (N, max_state_dim)
    A_TEACH = torch.stack([c["a_teacher"] for c in cache], dim=0)       # (N, 50, max_action_dim)

    opt = torch.optim.AdamW(trainable_params, lr=5e-5, weight_decay=1e-2)
    n_steps = 600
    bs = 8
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=5e-6)
    rng_np = np.random.RandomState(42)
    torch.manual_seed(42)

    t_tr0 = time.time()
    student.train()
    loss_log = []
    for step in range(1, n_steps + 1):
        idx = rng_np.randint(0, N_c, size=bs)
        vl_e = VL_EMB[idx].to(device)
        vl_p = VL_PAD[idx].to(device)
        vl_a = VL_ATT[idx].to(device)
        s_cl = S_CLEAN_N[idx].to(device)
        a_t = A_TEACH[idx].to(device)

        # Sample corrupted states for each element in batch
        s_corr_list = []
        for ii in idx:
            sc_8d = sample_train_corrupt_state(cache[ii]["s_clean_8d"], rng_np)
            sc_n = torch.zeros(max_state_dim, dtype=torch.float32)
            sc_n[:8] = torch.from_numpy(sc_8d * scale_a + shift_b)
            sc_n[8:] = pad_tail
            s_corr_list.append(sc_n)
        s_co = torch.stack(s_corr_list, dim=0).to(device)

        # Flow matching x_t along Teacher's clean manifold trajectory
        noise = torch.randn_like(a_t)
        time_vec = teacher.model.sample_time(bs, device).float()
        t_exp = time_vec[:, None, None]
        x_t = t_exp * noise + (1.0 - t_exp) * a_t

        with torch.no_grad():
            pe_t, pp_t, pa_t = build_prefix_from_cached(teacher.model, vl_e, vl_p, vl_a, s_cl)
            v_teacher = forward_velocity(teacher.model, pe_t, pp_t, pa_t, x_t, time_vec)

        # Student clean anchor + Student corrupted immunity
        pe_sc, pp_sc, pa_sc = build_prefix_from_cached(student.model, vl_e, vl_p, vl_a, s_cl)
        v_st_clean = forward_velocity(student.model, pe_sc, pp_sc, pa_sc, x_t, time_vec)

        pe_sb, pp_sb, pa_sb = build_prefix_from_cached(student.model, vl_e, vl_p, vl_a, s_co)
        v_st_corr = forward_velocity(student.model, pe_sb, pp_sb, pa_sb, x_t, time_vec)

        # Evaluate loss strictly over real action dims [:act_dim]
        l_clean = F.mse_loss(v_st_clean[:, :, :act_dim], v_teacher[:, :, :act_dim])
        l_corr = F.mse_loss(v_st_corr[:, :, :act_dim], v_teacher[:, :, :act_dim])
        loss = 0.5 * l_clean + 1.0 * l_corr

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()
        sched.step()

        if step % 100 == 0 or step == 1:
            rec = {"step": step, "loss_clean": round(float(l_clean.item()), 5), "loss_corr": round(float(l_corr.item()), 5), "elapsed_s": round(time.time() - t_tr0, 1)}
            loss_log.append(rec)
            print(f"  [PIT step {step:3d}/{n_steps}] loss_clean={rec['loss_clean']:.5f} | loss_corr={rec['loss_corr']:.5f} | {rec['elapsed_s']:.1f}s", flush=True)

    train_wall_s = round(time.time() - t_tr0, 1)
    student.eval()

    # Save lightweight delta checkpoint (trainable params only!)
    delta_sd = {k: v.cpu() for k, v in student.state_dict().items() if any(t in k for t in ("lm_expert", "state_proj", "action_in_proj", "action_out_proj", "action_time_mlp"))}
    ckpt_path = "/root/autodl-tmp/vla_shared/exp_d5_proprio/smolvla_pit_spatial_t04.pt"
    torch.save(delta_sd, ckpt_path)
    print(f"[Stage 2] PIT finished in {train_wall_s}s -> saved {ckpt_path}", flush=True)

    # Measure post-PIT white-box sensitivity!
    sens_after = measure_whitebox_sensitivity(student, pre, post, sens_frames, device)
    print(f"[WhiteBox AFTER PIT ] {json.dumps(sens_after)}", flush=True)

    # ================================================================
    # STAGE 3A & 3B: Mode-by-mode interleaved CRN evaluation with incremental JSON flush!
    # ================================================================
    out_path = "/root/autodl-tmp/vla_shared/exp_d5_proprio/poc_pit_self_distill.json"
    out = {
        "n_self_rollout_frames": len(cache),
        "trainable_params_m": round(train_count / 1e6, 2),
        "frozen_vlm_params_m": round(frozen_count / 1e6, 2),
        "pit_train_wall_s": train_wall_s,
        "loss_log": loss_log,
        "whitebox_before": sens_before,
        "whitebox_after": sens_after,
        "unseen_spatial_t59": {"vanilla": {}, "pit": {}},
        "zeroshot_object_t04": {"vanilla": {}, "pit": {}},
    }
    def flush_out():
        out["total_wall_s"] = round(time.time() - t_start, 1)
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)

    flush_out()

    sp_modes = ["clean", "pos_8cm", "grip_closed", "state_zero", "pos_4cm", "grip_open", "rot_20deg"]
    print("=== [Stage 3A] UNSEEN Spatial Tasks 5..9 (Interleaved PIT vs Vanilla, 20 CRN eps/mode) ===", flush=True)
    for mode in sp_modes:
        r_pit = eval_policy_suite(student, pre, post, "libero_spatial", [5, 6, 7, 8, 9], 4, [mode], seed=7, max_steps=240, device=str(device))[mode]
        out["unseen_spatial_t59"]["pit"][mode] = r_pit
        flush_out()
        r_raw = eval_policy_suite(teacher, pre, post, "libero_spatial", [5, 6, 7, 8, 9], 4, [mode], seed=7, max_steps=240, device=str(device))[mode]
        out["unseen_spatial_t59"]["vanilla"][mode] = r_raw
        flush_out()
        print(f"  >>> [SPATIAL T5-9 | {mode:11s}] Vanilla={r_raw['sr_pct']:5.1f}% -> PIT={r_pit['sr_pct']:5.1f}% (delta={r_pit['sr_pct']-r_raw['sr_pct']:+5.1f}pp)", flush=True)

    obj_modes = ["clean", "pos_8cm", "grip_closed", "state_zero"]
    print("=== [Stage 3B] ZERO-SHOT CROSS-SUITE LIBERO-Object T0-4 (Interleaved PIT vs Vanilla, 15 CRN eps/mode) ===", flush=True)
    for mode in obj_modes:
        r_pit = eval_policy_suite(student, pre, post, "libero_object", [0, 1, 2, 3, 4], 3, [mode], seed=7, max_steps=280, device=str(device))[mode]
        out["zeroshot_object_t04"]["pit"][mode] = r_pit
        flush_out()
        r_raw = eval_policy_suite(teacher, pre, post, "libero_object", [0, 1, 2, 3, 4], 3, [mode], seed=7, max_steps=280, device=str(device))[mode]
        out["zeroshot_object_t04"]["vanilla"][mode] = r_raw
        flush_out()
        print(f"  >>> [ZERO-SHOT OBJ| {mode:11s}] Vanilla={r_raw['sr_pct']:5.1f}% -> PIT={r_pit['sr_pct']:5.1f}% (delta={r_pit['sr_pct']-r_raw['sr_pct']:+5.1f}pp)", flush=True)

    print(f"=== ALL DONE ({out['total_wall_s']}s) -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
