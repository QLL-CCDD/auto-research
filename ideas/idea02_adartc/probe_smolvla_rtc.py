import os, sys, time, math, json
import numpy as np
import torch
from pathlib import Path

SHARED = Path('/root/autodl-tmp/vla_shared')
sys.path.insert(0, str(SHARED / 'VLA-CF'))
sys.path.insert(0, str(SHARED / 'VLA-CF/eval'))

from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, make_att_2d_masks
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.policies.rtc.modeling_rtc import RTCProcessor
from lerobot.configs import RTCAttentionSchedule
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
import main_cf as _orig

device = torch.device('cuda')
model_path = str(SHARED / 'models/smolvla_libero')

t0 = time.monotonic()
policy = SmolVLAPolicy.from_pretrained(model_path).to(device).eval()
preprocess, postprocess = make_pre_post_processors(
    policy.config, model_path, preprocessor_overrides={'device_processor': {'device': 'cuda'}}
)
print(f'Loaded SmolVLA in {time.monotonic()-t0:.2f}s', flush=True)

param_dtypes = {}
for n, p in policy.named_parameters():
    dt = str(p.dtype)
    param_dtypes[dt] = param_dtypes.get(dt, 0) + 1
print('Live parameter dtypes:', param_dtypes, flush=True)

dummy_img = torch.rand(3, 256, 256)
dummy_state = torch.zeros(8)
raw = {
    'observation.images.image': dummy_img,
    'observation.images.image2': dummy_img,
    'observation.state': dummy_state,
    'task': 'pick up the black bowl between the plate and the ramekin and place it on the plate',
}

def bench_timing():
    model = policy.model
    batch = preprocess(raw)
    images, img_masks = policy.prepare_images(batch)
    state = policy.prepare_state(batch)
    lang_tokens = batch[OBS_LANGUAGE_TOKENS]
    lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]
    noise = torch.randn(1, 50, 32, device=device, dtype=torch.float32)

    with torch.no_grad():
        _ = model.sample_actions(images, img_masks, lang_tokens, lang_masks, state, noise=noise)
    torch.cuda.synchronize()

    times = {'preproc': [], 'embed_prefix': [], 'prefill_kv': [], 'denoise_10': [], 'total_vanilla': []}
    for _ in range(10):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        batch = preprocess(raw)
        images, img_masks = policy.prepare_images(batch)
        state = policy.prepare_state(batch)
        lang_tokens = batch[OBS_LANGUAGE_TOKENS]
        lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]
        torch.cuda.synchronize(); t1 = time.perf_counter()
        with torch.no_grad():
            pe, ppm, pam = model.embed_prefix(images, img_masks, lang_tokens, lang_masks, state=state)
            torch.cuda.synchronize(); t2 = time.perf_counter()
            att2d = make_att_2d_masks(ppm, pam)
            pos = torch.cumsum(ppm, dim=1) - 1
            _, pkv = model.vlm_with_expert.forward(
                attention_mask=att2d, position_ids=pos, past_key_values=None,
                inputs_embeds=[pe, None], use_cache=model.config.use_cache
            )
            torch.cuda.synchronize(); t3 = time.perf_counter()
            x_t = noise.clone()
            dt = -0.1
            for step in range(10):
                tt = torch.tensor(1.0 + step * dt, dtype=torch.float32, device=device).expand(1)
                v_t = model.denoise_step(ppm, pkv, x_t, tt)
                x_t = x_t + dt * v_t
            torch.cuda.synchronize(); t4 = time.perf_counter()
        times['preproc'].append((t1-t0)*1000)
        times['embed_prefix'].append((t2-t1)*1000)
        times['prefill_kv'].append((t3-t2)*1000)
        times['denoise_10'].append((t4-t3)*1000)
        times['total_vanilla'].append((t4-t0)*1000)
    print('=== Vanilla Timing Breakdown (ms, mean over 10) ===', flush=True)
    for k, v in times.items():
        print(f'  {k:16s}: mean={np.mean(v):.2f} ms, p95={np.percentile(v,95):.2f} ms', flush=True)

    prev_chunk = torch.zeros(1, 50, 32, device=device, dtype=torch.float32)
    rtc_cfg = RTCConfig(enabled=True, prefix_attention_schedule=RTCAttentionSchedule.EXP, max_guidance_weight=5.0, execution_horizon=10)
    rtc_proc = RTCProcessor(rtc_cfg)

    with torch.no_grad():
        pe, ppm, pam = model.embed_prefix(images, img_masks, lang_tokens, lang_masks, state=state)
        att2d = make_att_2d_masks(ppm, pam)
        pos = torch.cumsum(ppm, dim=1) - 1
        _, pkv = model.vlm_with_expert.forward(
            attention_mask=att2d, position_ids=pos, past_key_values=None,
            inputs_embeds=[pe, None], use_cache=model.config.use_cache
        )

    x_test = noise.clone().detach()
    tt = torch.tensor(0.9, dtype=torch.float32, device=device).expand(1)
    with torch.enable_grad():
        v_bug = model.denoise_step(ppm, pkv, x_test, tt)
        print('LeRobot-order (requires_grad AFTER denoise): v_t.requires_grad =', v_bug.requires_grad, flush=True)
    x_test2 = noise.clone().detach().requires_grad_(True)
    with torch.enable_grad():
        v_true = model.denoise_step(ppm, pkv, x_test2, tt)
        print('Exact PI-RTC order (requires_grad BEFORE denoise): v_t.requires_grad =', v_true.requires_grad, flush=True)

    t_lerobot_rtc = []
    for _ in range(10):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            pe, ppm, pam = model.embed_prefix(images, img_masks, lang_tokens, lang_masks, state=state)
            att2d = make_att_2d_masks(ppm, pam)
            pos = torch.cumsum(ppm, dim=1) - 1
            _, pkv = model.vlm_with_expert.forward(
                attention_mask=att2d, position_ids=pos, past_key_values=None,
                inputs_embeds=[pe, None], use_cache=model.config.use_cache
            )
        x_t = noise.clone()
        for step in range(10):
            tv = 1.0 - 0.1 * step
            tt = torch.tensor(tv, dtype=torch.float32, device=device).expand(1)
            v_t = rtc_proc.denoise_step(
                x_t=x_t, prev_chunk_left_over=prev_chunk, inference_delay=4, time=tv,
                original_denoise_step_partial=lambda inp, ct=tt: model.denoise_step(ppm, pkv, inp, ct),
                execution_horizon=10
            )
            x_t = x_t - 0.1 * v_t
        torch.cuda.synchronize(); t_lerobot_rtc.append((time.perf_counter()-t0)*1000)

    t_exact_rtc = []
    w_rtc = rtc_proc.get_prefix_weights(4, 10, 50).to(device).view(1, 50, 1)
    for _ in range(10):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            pe, ppm, pam = model.embed_prefix(images, img_masks, lang_tokens, lang_masks, state=state)
            att2d = make_att_2d_masks(ppm, pam)
            pos = torch.cumsum(ppm, dim=1) - 1
            _, pkv = model.vlm_with_expert.forward(
                attention_mask=att2d, position_ids=pos, past_key_values=None,
                inputs_embeds=[pe, None], use_cache=model.config.use_cache
            )
        x_t = noise.clone()
        for step in range(10):
            tv = 1.0 - 0.1 * step
            tau = 1.0 - tv
            tt = torch.tensor(tv, dtype=torch.float32, device=device).expand(1)
            x_in = x_t.detach().requires_grad_(True)
            with torch.enable_grad():
                v_t = model.denoise_step(ppm, pkv, x_in, tt)
                x0_hat = x_in - tv * v_t
                err = (prev_chunk - x0_hat) * w_rtc
                corr = torch.autograd.grad(x0_hat, x_in, err.detach(), retain_graph=False)[0]
            if tau <= 1e-6:
                gw = 5.0
            else:
                om = (1.0 - tau) ** 2
                gw = min(5.0, ((1.0 - tau) / tau) * ((om + tau * tau) / max(om, 1e-8)))
            v_guided = v_t.detach() - gw * corr.detach()
            x_t = x_t.detach() - 0.1 * v_guided
        torch.cuda.synchronize(); t_exact_rtc.append((time.perf_counter()-t0)*1000)

    t_stitch = []
    for _ in range(10):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            pe, ppm, pam = model.embed_prefix(images, img_masks, lang_tokens, lang_masks, state=state)
            att2d = make_att_2d_masks(ppm, pam)
            pos = torch.cumsum(ppm, dim=1) - 1
            _, pkv = model.vlm_with_expert.forward(
                attention_mask=att2d, position_ids=pos, past_key_values=None,
                inputs_embeds=[pe, None], use_cache=model.config.use_cache
            )
            x_t = noise.clone()
            for step in range(10):
                tv = 1.0 - 0.1 * step
                tt = torch.tensor(tv, dtype=torch.float32, device=device).expand(1)
                v_t = model.denoise_step(ppm, pkv, x_t, tt)
                v_tgt = (x_t - prev_chunk) / tv
                v_mix = (1.0 - w_rtc) * v_t + w_rtc * v_tgt
                x_t = x_t - 0.1 * v_mix
        torch.cuda.synchronize(); t_stitch.append((time.perf_counter()-t0)*1000)

    print(f'LeRobot built-in RTC : mean={np.mean(t_lerobot_rtc):.2f} ms', flush=True)
    print(f'Exact PI-RTC (VJP)   : mean={np.mean(t_exact_rtc):.2f} ms', flush=True)
    print(f'Flow-Stitch (no-grad): mean={np.mean(t_stitch):.2f} ms', flush=True)

bench_timing()

bench_dict = benchmark.get_benchmark_dict()
suite = bench_dict['libero_spatial']()
for replan_steps in [10, 25, 5]:
    succ = 0
    tot = 0
    t_s = time.monotonic()
    for tid in [0, 1, 2]:
        task = suite.get_task(tid)
        init_states = suite.get_task_init_states(tid)
        bddl = os.path.join(str(SHARED / 'VLA-CF/libero/libero/bddl_files'), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        env.seed(7)
        for ep in range(3):
            env.reset()
            obs = env.set_init_state(init_states[ep])
            for _ in range(10):
                obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
            q = []
            done = False
            for step in range(280):
                if not q:
                    img = np.ascontiguousarray(obs['agentview_image'][::-1, ::-1]).copy()
                    wrist = np.ascontiguousarray(obs['robot0_eye_in_hand_image'][::-1, ::-1]).copy()
                    state = np.concatenate([
                        obs['robot0_eef_pos'],
                        _orig._quat2axisangle(obs['robot0_eef_quat']),
                        obs['robot0_gripper_qpos'],
                    ]).astype(np.float32)
                    raw_obs = {
                        'observation.images.image': torch.from_numpy(img).permute(2,0,1).float() / 255.0,
                        'observation.images.image2': torch.from_numpy(wrist).permute(2,0,1).float() / 255.0,
                        'observation.state': torch.from_numpy(state),
                        'task': str(task.language),
                    }
                    b = preprocess(raw_obs)
                    with torch.no_grad():
                        chunk = policy.predict_action_chunk(b).squeeze(0)
                    chunk_u = postprocess(chunk).cpu().numpy()
                    q = list(chunk_u[:replan_steps])
                act = q.pop(0)
                obs, r, done, info = env.step(act.tolist())
                if done:
                    break
            succ += int(done)
            tot += 1
        env.close()
    print(f'[Sanity libero_spatial tasks 0-2 x 3] replan_steps={replan_steps:2d} -> SR={succ}/{tot} ({100*succ/tot:.1f}%), wall={time.monotonic()-t_s:.1f}s', flush=True)
