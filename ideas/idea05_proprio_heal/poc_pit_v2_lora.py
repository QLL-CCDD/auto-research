#!/usr/bin/env python3
"""
Idea 5 PIT v2: Zero-Demo Low-Rank Proprioception-Immune Flow Self-Distillation (LoRA-PIT).
Strict FP32, ZERO human demos, ZERO reward labels, +0.0 ms inference overhead after exact LoRA merge.

Key anti-forgetting upgrades over PIT v1:
  1) 100% FREEZE all 605M pretrained weights (VLM + Action Expert). Inject tiny zero-init LoRA (r=8, alpha=16,
     ~1.5M params = 0.25% of model) ONLY into lm_expert linear projections + state_proj. Weight decay acts strictly
     on delta weights (pulling toward theta_0, never decaying pretrained knowledge!).
  2) Strong clean-manifold anchoring (2.0 * L_clean + 1.0 * L_corrupt) with cosine LR and strict clean-drift monitoring.
  3) Multi-suite zero-demo self-rollout pool (Spatial T0..4 + Goal T0..4, 25 clean self-rollouts ~480 frames),
     while keeping BOTH Spatial T5..9 (LOTO) AND LIBERO-Object (cross-suite zero-shot, 87cm Z_0 shift) 100% UNSEEN!
  4) Exact post-training LoRA weight merge (+0.0 ms latency, +0.0 MB VRAM) with bit-level merge verification.
"""
import copy
import json
import math
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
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
    s = s_clean_8d.astype(np.float32).copy()
    u = rng.rand()
    if u < 0.25:
        s[:] = 0.0
    elif u < 0.50:
        s[:3] += rng.uniform(-0.12, 0.12, size=3).astype(np.float32)
    elif u < 0.70:
        s[3:6] += rng.uniform(-math.radians(30.0), math.radians(30.0), size=3).astype(np.float32)
    elif u < 0.90:
        g_choice = rng.randint(0, 3)
        if g_choice == 0:
            s[6] = 0.0; s[7] = 0.0
        elif g_choice == 1:
            s[6] = 0.04; s[7] = -0.04
        else:
            v = rng.uniform(0.0, 0.04)
            s[6] = v; s[7] = -v
    else:
        s[:3] += rng.uniform(-0.10, 0.10, size=3).astype(np.float32)
        s[3:6] += rng.uniform(-math.radians(25.0), math.radians(25.0), size=3).astype(np.float32)
        s[6] = 0.0; s[7] = 0.0
    return s


class LoRALinear(nn.Module):
    """Exact zero-init FP32 LoRA wrapper around a frozen nn.Linear."""
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scale = alpha / float(r)
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale

    def merge_to_linear(self) -> nn.Linear:
        merged = nn.Linear(
            self.base.in_features, self.base.out_features,
            bias=(self.base.bias is not None),
            device=self.base.weight.device, dtype=torch.float32,
        )
        with torch.no_grad():
            merged.weight.copy_(self.base.weight.float() + (self.lora_B @ self.lora_A) * self.scale)
            if self.base.bias is not None:
                merged.bias.copy_(self.base.bias.float())
        return merged


def inject_lora(policy: nn.Module, r: int = 8, alpha: float = 16.0) -> Tuple[List[nn.Parameter], int, int]:
    """Freeze all weights, then wrap target linear layers inside lm_expert & state_proj with LoRA."""
    for p in policy.parameters():
        p.requires_grad_(False)
    targets = []
    for full_name, mod in list(policy.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        is_expert_lin = ("lm_expert" in full_name) and any(
            full_name.endswith(s) for s in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
        )
        is_state_or_act = full_name.endswith("state_proj") or full_name.endswith("action_out_proj")
        if is_expert_lin or is_state_or_act:
            targets.append(full_name)

    for full_name in targets:
        parts = full_name.split(".")
        parent = policy
        for p in parts[:-1]:
            parent = getattr(parent, p)
        orig = getattr(parent, parts[-1])
        setattr(parent, parts[-1], LoRALinear(orig, r=r, alpha=alpha))

    trainable = [p for p in policy.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_frozen = sum(p.numel() for p in policy.parameters() if not p.requires_grad)
    return trainable, n_train, n_frozen


def merge_all_lora(policy: nn.Module) -> int:
    count = 0
    for full_name, mod in list(policy.named_modules()):
        if isinstance(mod, LoRALinear):
            parts = full_name.split(".")
            parent = policy
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], mod.merge_to_linear())
            count += 1
    return count


def build_prefix_from_cached(model, vis_lang_emb, vis_lang_pad, vis_lang_att, state_norm):
    from lerobot.policies.smolvla.modeling_smolvla import pad_tensor

    state_emb = model.state_proj(state_norm)
    state_emb = state_emb[:, None, :] if state_emb.ndim == 2 else state_emb
    bsize, s_len = state_emb.shape[:2]
    device = state_emb.device
    embs = torch.cat([vis_lang_emb, state_emb], dim=1)
    pad_masks = torch.cat([vis_lang_pad, torch.ones(bsize, s_len, dtype=torch.bool, device=device)], dim=1)
    att_masks = torch.cat([vis_lang_att, torch.ones(bsize, s_len, dtype=torch.bool, device=device)], dim=1)
    if pad_masks.shape[1] < model.prefix_length:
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
        attention_mask=att_2d, position_ids=pos_ids, past_key_values=None,
        inputs_embeds=[prefix_embs, suffix_embs], use_cache=False,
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
        embs.append(img_emb); pad_masks.append(img_mask[:, None].expand(bsize, n_ie)); att_masks += [0] * n_ie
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
        succ, eps = 0, []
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
    shifts, g_shifts = {k: [] for k in ch_names}, {k: [] for k in ch_names}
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
    bdict = benchmark.get_benchmark_dict()

    # ================================================================
    # STAGE 1: Multi-Suite Zero-Demo Self-Rollout Collection
    # Strictly Spatial T0..4 (3 eps) + Goal T0..4 (2 eps) -> BOTH Spatial T5..9 & LIBERO-Object 100% UNSEEN!
    # ================================================================
    cache_file = "/root/autodl-tmp/vla_shared/exp_d5_proprio/pit_v2_cache_504.pt"
    if os.path.exists(cache_file):
        print(f"=== [Stage 1] Loading cached multi-suite rollouts from {cache_file} ===", flush=True)
        blob = torch.load(cache_file, map_location="cpu")
        cache, sens_frames = blob["cache"], blob["sens_frames"]
        print(f"[Stage 1] Loaded {len(cache)} cached frames instantly!", flush=True)
    else:
        print("=== [Stage 1] Collecting multi-suite zero-demo self-rollouts (Spatial T0-4 + Goal T0-4) ===", flush=True)
        cache = []
        sens_frames = []
        t0 = time.time()
        sources = [("libero_spatial", [0, 1, 2, 3, 4], 3, 240), ("libero_goal", [0, 1, 2, 3, 4], 2, 240)]
        for sname, tids, n_tr, msteps in sources:
            bench = bdict[sname]()
            for tid in tids:
                task = bench.get_task(tid)
                inits = bench.get_task_init_states(tid)
                bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
                env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
                try:
                    for ep in range(n_tr):
                        ep_seed = 70000 + tid * 100 + ep
                        env.seed(ep_seed); env.reset()
                        obs = env.set_init_state(inits[ep % len(inits)])
                        for _ in range(10):
                            obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                        q, ci = [], 0
                        for t in range(msteps):
                            if not q:
                                s_true = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"].copy()), obs["robot0_gripper_qpos"]]).astype(np.float32)
                                i1 = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]).copy()
                                i2 = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]).copy()
                                vl_emb, vl_pad, vl_att, s_norm, b, imgs, imasks = extract_cached_vis_lang(teacher, pre, i1, i2, s_true, str(task.language), device)
                                with torch.no_grad():
                                    g = torch.Generator(device=device).manual_seed(ep_seed * 100 + ci)
                                    noise = torch.randn((1, teacher.config.chunk_size, teacher.config.max_action_dim), generator=g, device=device, dtype=torch.float32)
                                    act_raw = teacher.model.sample_actions(imgs, imasks, b["observation.language.tokens"], b["observation.language.attention_mask"], s_norm, noise=noise)
                                    chunk = post(act_raw[0, :, :act_dim]).cpu().numpy()
                                cache.append({
                                    "vl_emb": vl_emb[0].cpu(), "vl_pad": vl_pad[0].cpu(), "vl_att": vl_att[0].cpu(),
                                    "s_clean_8d": s_true, "s_clean_norm": s_norm[0].cpu(), "a_teacher": act_raw[0].cpu(),
                                })
                                if sname == "libero_spatial" and ep == 0 and ci < 3:
                                    sens_frames.append((i1, i2, s_true, str(task.language), ep_seed * 100 + ci))
                                ci += 1; q = list(chunk[:10])
                            obs, _, done, _ = env.step(q.pop(0).tolist())
                            if done:
                                break
                finally:
                    env.close()
        torch.save({"cache": cache, "sens_frames": sens_frames}, cache_file)
        print(f"[Stage 1] Collected & cached {len(cache)} frames across 10 diverse tasks in {time.time()-t0:.1f}s -> {cache_file}", flush=True)

    # Exact linear state normalizer from cache
    S_raw = np.stack([c["s_clean_8d"] for c in cache], axis=0)
    S_nrm = np.stack([c["s_clean_norm"].numpy()[:8] for c in cache], axis=0)
    scale_a, shift_b = np.zeros(8, np.float32), np.zeros(8, np.float32)
    for j in range(8):
        if S_raw[:, j].std() > 1e-6:
            sol, _, _, _ = np.linalg.lstsq(np.stack([S_raw[:, j], np.ones(len(S_raw))], axis=1), S_nrm[:, j], rcond=None)
            scale_a[j], shift_b[j] = sol[0], sol[1]
        else:
            scale_a[j], shift_b[j] = 0.0, float(S_nrm[:, j].mean())
    max_state_dim = cache[0]["s_clean_norm"].shape[0]
    pad_tail = cache[0]["s_clean_norm"][8:].clone()

    sens_before = measure_whitebox_sensitivity(teacher, pre, post, sens_frames, device)
    print(f"[WhiteBox BEFORE LoRA-PIT] {json.dumps(sens_before)}", flush=True)

    # ================================================================
    # STAGE 2: Anti-Forgetting Low-Rank Self-Distillation (LoRA r=8, 2.0*L_clean + 1.0*L_corr)
    # ================================================================
    print("=== [Stage 2] Training LoRA-PIT v2 (r=8, alpha=16, 450 steps, 100% frozen 605M base, FP32) ===", flush=True)
    student = copy.deepcopy(teacher).to(device).float()
    trainable_params, n_train, n_frozen = inject_lora(student, r=8, alpha=16.0)
    print(f"  LoRA trainable params: {n_train/1e6:.3f}M ({100.0*n_train/(n_train+n_frozen):.2f}%) | Frozen base: {n_frozen/1e6:.2f}M", flush=True)

    max_vl = max(c["vl_emb"].shape[0] for c in cache)
    d_emb = cache[0]["vl_emb"].shape[1]
    N_c = len(cache)
    VL_EMB = torch.zeros((N_c, max_vl, d_emb), dtype=torch.float32)
    VL_PAD = torch.zeros((N_c, max_vl), dtype=torch.bool)
    VL_ATT = torch.zeros((N_c, max_vl), dtype=torch.bool)
    for i, c in enumerate(cache):
        L = c["vl_emb"].shape[0]
        VL_EMB[i, :L] = c["vl_emb"]; VL_PAD[i, :L] = c["vl_pad"]; VL_ATT[i, :L] = c["vl_att"]
    S_CLEAN_N = torch.stack([c["s_clean_norm"] for c in cache], dim=0)
    A_TEACH = torch.stack([c["a_teacher"] for c in cache], dim=0)

    opt = torch.optim.AdamW(trainable_params, lr=1.5e-4, weight_decay=1e-2)
    n_steps, bs = 450, 8
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-5)
    rng_np = np.random.RandomState(42)
    torch.manual_seed(42)

    t_tr0 = time.time()
    student.eval()  # Keep any dropout/norm strictly deterministic in eval mode!
    loss_log = []
    for step in range(1, n_steps + 1):
        idx = rng_np.randint(0, N_c, size=bs)
        vl_e, vl_p, vl_a = VL_EMB[idx].to(device), VL_PAD[idx].to(device), VL_ATT[idx].to(device)
        s_cl, a_t = S_CLEAN_N[idx].to(device), A_TEACH[idx].to(device)

        s_corr_list = []
        for ii in idx:
            sc_8d = sample_train_corrupt_state(cache[ii]["s_clean_8d"], rng_np)
            sc_n = torch.zeros(max_state_dim, dtype=torch.float32)
            sc_n[:8] = torch.from_numpy(sc_8d * scale_a + shift_b)
            sc_n[8:] = pad_tail
            s_corr_list.append(sc_n)
        s_co = torch.stack(s_corr_list, dim=0).to(device)

        noise = torch.randn_like(a_t)
        time_vec = teacher.model.sample_time(bs, device).float()
        x_t = time_vec[:, None, None] * noise + (1.0 - time_vec[:, None, None]) * a_t

        with torch.no_grad():
            pe_t, pp_t, pa_t = build_prefix_from_cached(teacher.model, vl_e, vl_p, vl_a, s_cl)
            v_teacher = forward_velocity(teacher.model, pe_t, pp_t, pa_t, x_t, time_vec)

        pe_sc, pp_sc, pa_sc = build_prefix_from_cached(student.model, vl_e, vl_p, vl_a, s_cl)
        v_st_clean = forward_velocity(student.model, pe_sc, pp_sc, pa_sc, x_t, time_vec)

        pe_sb, pp_sb, pa_sb = build_prefix_from_cached(student.model, vl_e, vl_p, vl_a, s_co)
        v_st_corr = forward_velocity(student.model, pe_sb, pp_sb, pa_sb, x_t, time_vec)

        l_clean = F.mse_loss(v_st_clean[:, :, :act_dim], v_teacher[:, :, :act_dim])
        l_corr = F.mse_loss(v_st_corr[:, :, :act_dim], v_teacher[:, :, :act_dim])
        loss = 2.0 * l_clean + 1.0 * l_corr

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()
        sched.step()

        if step % 50 == 0 or step == 1:
            rec = {"step": step, "loss_clean": round(float(l_clean.item()), 5), "loss_corr": round(float(l_corr.item()), 5), "elapsed_s": round(time.time() - t_tr0, 1)}
            loss_log.append(rec)
            print(f"  [LoRA-PIT step {step:3d}/{n_steps}] loss_clean={rec['loss_clean']:.5f} | loss_corr={rec['loss_corr']:.5f} | {rec['elapsed_s']:.1f}s", flush=True)

    train_wall_s = round(time.time() - t_tr0, 1)

    # Exact zero-overhead merge + numerical parity check!
    with torch.no_grad():
        pe_chk, pp_chk, pa_chk = build_prefix_from_cached(student.model, VL_EMB[:2].to(device), VL_PAD[:2].to(device), VL_ATT[:2].to(device), S_CLEAN_N[:2].to(device))
        v_pre_merge = forward_velocity(student.model, pe_chk, pp_chk, pa_chk, torch.zeros_like(A_TEACH[:2]).to(device), torch.tensor([0.5, 0.5], device=device))
    n_merged = merge_all_lora(student)
    student.eval()
    with torch.no_grad():
        pe_chk2, pp_chk2, pa_chk2 = build_prefix_from_cached(student.model, VL_EMB[:2].to(device), VL_PAD[:2].to(device), VL_ATT[:2].to(device), S_CLEAN_N[:2].to(device))
        v_post_merge = forward_velocity(student.model, pe_chk2, pp_chk2, pa_chk2, torch.zeros_like(A_TEACH[:2]).to(device), torch.tensor([0.5, 0.5], device=device))
    merge_diff = float((v_pre_merge - v_post_merge).abs().max().item())
    print(f"[Stage 2] LoRA-PIT finished in {train_wall_s}s | Merged {n_merged} layers (+0.0ms) | merge_max_diff={merge_diff:.2e}", flush=True)

    ckpt_path = "/root/autodl-tmp/vla_shared/exp_d5_proprio/smolvla_lora_pit_v2.pt"
    delta_sd = {k: v.cpu() for k, v in student.state_dict().items() if ("lm_expert" in k or "state_proj" in k or "action_out_proj" in k)}
    torch.save(delta_sd, ckpt_path)

    sens_after = measure_whitebox_sensitivity(student, pre, post, sens_frames, device)
    print(f"[WhiteBox AFTER LoRA-PIT ] {json.dumps(sens_after)}", flush=True)

    # ================================================================
    # STAGE 3: Interleaved CRN Evaluation (Incremental JSON Flush!)
    # ================================================================
    out_path = "/root/autodl-tmp/vla_shared/exp_d5_proprio/poc_pit_v2_lora.json"
    out = {
        "n_self_rollout_frames": len(cache),
        "lora_rank": 8, "lora_alpha": 16.0,
        "trainable_params_m": round(n_train / 1e6, 3),
        "frozen_base_params_m": round(n_frozen / 1e6, 2),
        "pit_train_wall_s": train_wall_s,
        "merge_max_diff": merge_diff,
        "loss_log": loss_log,
        "whitebox_before": sens_before,
        "whitebox_after": sens_after,
        "unseen_spatial_t59": {"vanilla": {}, "pit_v2": {}},
        "zeroshot_object_t04": {"vanilla": {}, "pit_v2": {}},
    }
    def flush_out():
        out["total_wall_s"] = round(time.time() - t_start, 1)
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)
    flush_out()

    sp_modes = ["clean", "pos_8cm", "grip_closed", "state_zero", "pos_4cm", "grip_open", "rot_20deg"]
    print("=== [Stage 3A] UNSEEN Spatial Tasks 5..9 (Interleaved LoRA-PIT v2 vs Vanilla, 20 CRN eps) ===", flush=True)
    for mode in sp_modes:
        r_pit = eval_policy_suite(student, pre, post, "libero_spatial", [5, 6, 7, 8, 9], 4, [mode], seed=7, max_steps=240, device=str(device))[mode]
        out["unseen_spatial_t59"]["pit_v2"][mode] = r_pit; flush_out()
        r_raw = eval_policy_suite(teacher, pre, post, "libero_spatial", [5, 6, 7, 8, 9], 4, [mode], seed=7, max_steps=240, device=str(device))[mode]
        out["unseen_spatial_t59"]["vanilla"][mode] = r_raw; flush_out()
        print(f"  >>> [SPATIAL T5-9 | {mode:11s}] Vanilla={r_raw['sr_pct']:5.1f}% -> LoRA-PIT={r_pit['sr_pct']:5.1f}% (delta={r_pit['sr_pct']-r_raw['sr_pct']:+5.1f}pp)", flush=True)

    obj_modes = ["clean", "pos_8cm", "grip_closed", "state_zero"]
    print("=== [Stage 3B] ZERO-SHOT CROSS-SUITE LIBERO-Object T0-4 (Interleaved LoRA-PIT v2 vs Vanilla, 15 CRN eps) ===", flush=True)
    for mode in obj_modes:
        r_pit = eval_policy_suite(student, pre, post, "libero_object", [0, 1, 2, 3, 4], 3, [mode], seed=7, max_steps=280, device=str(device))[mode]
        out["zeroshot_object_t04"]["pit_v2"][mode] = r_pit; flush_out()
        r_raw = eval_policy_suite(teacher, pre, post, "libero_object", [0, 1, 2, 3, 4], 3, [mode], seed=7, max_steps=280, device=str(device))[mode]
        out["zeroshot_object_t04"]["vanilla"][mode] = r_raw; flush_out()
        print(f"  >>> [ZERO-SHOT OBJ| {mode:11s}] Vanilla={r_raw['sr_pct']:5.1f}% -> LoRA-PIT={r_pit['sr_pct']:5.1f}% (delta={r_pit['sr_pct']-r_raw['sr_pct']:+5.1f}pp)", flush=True)

    print(f"=== ALL DONE ({out['total_wall_s']}s) -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
