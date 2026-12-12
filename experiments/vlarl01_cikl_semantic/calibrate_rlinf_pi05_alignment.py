#!/usr/bin/env python3
"""90-second alignment calibration for RLinf-Pi05-LIBERO-130-fullshot-SFT on standard libero_object (3 tasks)."""
import collections
import gc
import json
import os
import pathlib
import sys
import time

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("LIBERO_CONFIG_PATH", "/root/gpufree-data/vla_flow_tts/VLA-CF/.libero")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
sys.path.insert(0, "/root/gpufree-data/vla_flow_tts/VLA-CF")
sys.path.insert(0, "/root/gpufree-data/vla_flow_tts/exp_d3_conformal")

import cv2
import numpy as np
import sentencepiece as spm
import torch
from safetensors.torch import load_file as safetensors_load_file
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from lerobot.policies.pi05.modeling_pi05 import PI05Policy, make_att_2d_masks, prepare_attention_masks_4d
from pi05_probe import quat2axisangle

_orig_load = torch.load
torch.load = lambda *a, **kw: _orig_load(*a, **{**kw, "weights_only": False})

CKPT = pathlib.Path("/root/gpufree-data/contrarian_2026/vlarl01_cikl_semantic/checkpoints/rlinf_pi05_libero130_sft")
TOK_PATH = "/root/gpufree-data/vla_flow_tts/models/paligemma_tokenizer/tokenizer.model"

sp = spm.SentencePieceProcessor(model_file=TOK_PATH)
ns = json.loads((CKPT / "norm_stats.json").read_text())["norm_stats"]
st_q01 = np.asarray(ns["state"]["q01"], dtype=np.float32)
st_q99 = np.asarray(ns["state"]["q99"], dtype=np.float32)
st_mean = np.asarray(ns["state"]["mean"], dtype=np.float32)
st_std = np.asarray(ns["state"]["std"], dtype=np.float32)

act_q01 = torch.tensor(ns["actions"]["q01"][:7], dtype=torch.float32, device="cuda")
act_q99 = torch.tensor(ns["actions"]["q99"][:7], dtype=torch.float32, device="cuda")
act_mean = torch.tensor(ns["actions"]["mean"][:7], dtype=torch.float32, device="cuda")
act_std = torch.tensor(ns["actions"]["std"][:7], dtype=torch.float32, device="cuda")

# Load model once in strict FP32
cfg = PI05Policy.config_class.from_pretrained(str(CKPT))
cfg.device = "cuda"
cfg.dtype = "float32"
policy = PI05Policy(cfg)
raw_sd = safetensors_load_file(str(CKPT / "model.safetensors"), device="cpu")
actor_sd = {k: v.to(dtype=torch.float32) for k, v in raw_sd.items() if not k.startswith("value_head.")}
ek = "paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight"
lk = "paligemma_with_expert.paligemma.lm_head.weight"
if ek not in actor_sd and lk in actor_sd:
    actor_sd[ek] = actor_sd[lk].clone()
policy.model.load_state_dict(actor_sd, strict=False)
policy.to(device="cuda", dtype=torch.float32).eval()
model = policy.model
del raw_sd, actor_sd
gc.collect()


def tokenize_openpi(prompt: str, state_norm: np.ndarray | None, max_len: int = 200):
    cleaned = prompt.strip().replace("_", " ").replace("\n", " ")
    if state_norm is not None:
        # Pad state to 32 like openpi? Test 8D vs 32D? Note in openpi TokenizePrompt runs BEFORE PadStatesAndActions!
        disc = np.digitize(state_norm, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
        state_str = " ".join(map(str, disc))
        full = f"Task: {cleaned}, State: {state_str};\nAction: "
        toks = list(sp.encode(full, add_bos=True))
    else:
        toks = list(sp.encode(cleaned, add_bos=True)) + list(sp.encode("\n"))
    n = len(toks)
    if n < max_len:
        mask = [True] * n + [False] * (max_len - n)
        toks = toks + [0] * (max_len - n)
    else:
        toks = toks[:max_len]
        mask = [True] * max_len
    return (
        torch.tensor([toks], dtype=torch.long, device="cuda"),
        torch.tensor([mask], dtype=torch.bool, device="cuda"),
    )


@torch.no_grad()
def infer_cfg(img_hwc, wrist_hwc, state_8, prompt, action_horizon, discrete_state, use_quantiles, empty_cam, num_steps=10, step_seed=0):
    img = cv2.resize(img_hwc, (224, 224), interpolation=cv2.INTER_LINEAR)
    wrist = cv2.resize(wrist_hwc, (224, 224), interpolation=cv2.INTER_LINEAR)
    t_img = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).unsqueeze(0).to("cuda", dtype=torch.float32) / 255.0 * 2.0 - 1.0
    t_wrist = torch.from_numpy(np.ascontiguousarray(wrist)).permute(2, 0, 1).unsqueeze(0).to("cuda", dtype=torch.float32) / 255.0 * 2.0 - 1.0
    images = [t_img, t_wrist]
    img_masks = [torch.ones(1, dtype=torch.bool, device="cuda"), torch.ones(1, dtype=torch.bool, device="cuda")]
    if empty_cam:
        images.append(torch.ones_like(t_img) * -1.0)
        img_masks.append(torch.zeros(1, dtype=torch.bool, device="cuda"))

    if discrete_state:
        if use_quantiles:
            sn = (state_8 - st_q01[:8]) / (st_q99[:8] - st_q01[:8] + 1e-6) * 2.0 - 1.0
        else:
            sn = (state_8 - st_mean[:8]) / (st_std[:8] + 1e-6)
        lang_tokens, lang_masks = tokenize_openpi(prompt, sn, max_len=200)
    else:
        lang_tokens, lang_masks = tokenize_openpi(prompt, None, max_len=200)

    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    att2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    pos_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    att4d = prepare_attention_masks_4d(att2d)
    model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
    _, pkv = model.paligemma_with_expert.forward(
        attention_mask=att4d,
        position_ids=pos_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=True,
    )
    g = torch.Generator(device="cuda").manual_seed(step_seed)
    model.config.chunk_size = int(action_horizon)
    x = torch.randn((1, action_horizon, 32), generator=g, device="cuda", dtype=torch.float32)
    dt = -1.0 / num_steps
    for s in range(num_steps):
        tt = torch.full((1,), 1.0 + s * dt, dtype=torch.float32, device="cuda")
        x = x + dt * model.denoise_step(prefix_pad_masks=prefix_pad_masks, past_key_values=pkv, x_t=x, timestep=tt)
    act = x[:, :, :7]
    if use_quantiles:
        un = (act + 1.0) / 2.0 * (act_q99 - act_q01 + 1e-6) + act_q01
    else:
        un = act * (act_std + 1e-6) + act_mean
    return un[0].detach().cpu().numpy().astype(np.float32)


suite = benchmark.get_benchmark_dict()["libero_object"]()
combos = [
    ("C1_h10_nodisc_quant_ecam", 10, False, True, True, 5),
    ("C2_h10_disc_quant_ecam", 10, True, True, True, 5),
    ("C3_h10_nodisc_meanstd_ecam", 10, False, False, True, 5),
    ("C4_h50_disc_quant_ecam", 50, True, True, True, 5),
    ("C5_h10_nodisc_quant_noecam", 10, False, True, False, 5),
]

for cname, ah, disc, use_q, ecam, rep in combos:
    succ = 0
    t0 = time.perf_counter()
    details = []
    for tid in [0, 1, 2]:
        task = suite.get_task(tid)
        init_states = suite.get_task_init_states(tid)
        bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
        env.seed(7)
        env.reset()
        obs = env.set_init_state(init_states[0])
        plan = collections.deque()
        done = False
        r_idx = 0
        for step in range(290):
            if step < 10:
                obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
                continue
            if not plan:
                img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                st8 = np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])).astype(np.float32)
                ch = infer_cfg(img, wrist, st8, str(task.language), ah, disc, use_q, ecam, num_steps=10, step_seed=tid * 1000 + r_idx)
                plan.extend(ch[:rep])
                r_idx += 1
            act = plan.popleft()
            obs, _, done, _ = env.step(act.tolist())
            if done:
                break
        env.close()
        succ += int(done)
        details.append((tid, bool(done), step))
    print(f"RESULT {cname}: succ={succ}/3 elapsed={time.perf_counter()-t0:.1f}s details={details}", flush=True)
