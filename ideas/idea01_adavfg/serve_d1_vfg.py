"""Unified PyTorch LeRobot (SmolVLA & Pi0.5) WebSocket Policy Server
for Idea 01: Ada-VFG (Adaptive Velocity-Field Guidance) on LIBERO-CF / LIBERO.

Supported backbones (--model_type):
  - smolvla : SmolVLAPolicy (SmolVLM2-500M + Cross-Attn Flow Matching Action Expert)
  - pi05    : PI05Policy (PaliGemma-2B + Gemma-300M AdaRMS Flow Matching Action Expert)

Supported modes (--mode):
  - vanilla       : standard base policy (w = 1.0)
  - tf_cag        : exact TF-CAG baseline (CoRL 2026 Spotlight): dual full forward + endpoint extrapolation
  - vfg_dual      : dual prefix forward + flow-matching velocity-field CFG at every ODE step
  - kv_vfg        : single VLM prefix forward + KV language-token masking at every ODE step
  - kv_vfg_early  : kv_vfg + early high-noise step schedule (t >= t_cutoff) + gripper protection
  - ada_vfg       : single VLM prefix forward + (proprioception-preserving) task-span KV masking
                    + early-step annealing + gripper protection + cosine velocity-conflict gating

Key scientific additions in v2 (for Pi0.5 & causal ablations):
  - --preserve_state_tokens (default True): in Pi0.5, the tokenized prompt is
      "Task: <task>, State: <discretized_state>;\nAction: "
    Naive mask_lang (as in CoRL 2026 openpi-cf/serve_policy_TF.py) accidentally masks out the
    robot's proprioceptive State tokens! Preserving State tokens isolates pure language-intent
    velocity divergence conditioned on identical vision AND proprioception.
  - --preserve_rope_pos (default True): keeps suffix RoPE position_ids anchored to the original
    unmasked prefix length when computing v_u with KV masking, eliminating RoPE index drift.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import pathlib
import sys
import time
from typing import Any, Literal

import numpy as np
import torch
import tyro
from lerobot.policies.factory import make_pre_post_processors
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from openpi_client import base_policy as _base_policy

_VLA_CF_SERVING = pathlib.Path("/root/autodl-tmp/vla_shared/VLA-CF/openvla-oft-cf/serving")
if _VLA_CF_SERVING.exists() and str(_VLA_CF_SERVING) not in sys.path:
    sys.path.insert(0, str(_VLA_CF_SERVING))
from websocket_policy_server import WebsocketPolicyServer  # noqa: E402


ModeType = Literal[
    "vanilla",
    "tf_cag",
    "vfg_dual",
    "kv_vfg",
    "kv_vfg_early",
    "ada_vfg",
]


@dataclasses.dataclass
class Args:
    model_path: str = "/root/autodl-tmp/vla_shared/models/smolvla_libero"
    model_type: Literal["smolvla", "pi05"] = "smolvla"
    # Optional offline local tokenizer path (for pi05: /root/autodl-tmp/vla_shared/models/paligemma_tokenizer)
    tokenizer_path: str = ""
    mode: ModeType = "vanilla"
    guidance_scale: float = 2.0
    # Denoising time window: guide when t >= t_cutoff (t goes 1.0 -> 0.0)
    t_cutoff: float = 0.5
    # Schedule shape inside guided window: "const", "linear", "cosine"
    schedule: Literal["const", "linear", "cosine"] = "linear"
    # Protect gripper dimension (dim index 6 in 7-DoF LIBERO action) from extrapolation
    protect_gripper: bool = True
    # Protect rotation dimensions (dim indices 3,4,5) with a damped factor (1.0 = full guidance, 0.5 = half)
    rot_scale: float = 1.0
    # Adaptive conflict gating parameters (for ada_vfg)
    use_dual_prefix_in_ada: bool = False
    conflict_mode: Literal["cos", "rel_l2", "x1_cos", "x1_rel_l2"] = "cos"
    conflict_tau: float = 0.15
    conflict_temp: float = 0.15
    # Unconditional prompt strategy for dual-prefix / tf_cag modes
    uncond_mode: Literal["mask_lang", "empty_prompt", "generic_prompt"] = "mask_lang"
    generic_prompt: str = "pick up the object and place it on the target"
    # Pi0.5: only mask the <task> span in KV attention, preserving proprioceptive "State: ...; Action:" tokens
    preserve_state_tokens: bool = True
    # Preserve suffix RoPE position_ids anchored to unmasked prefix length during KV-masked v_u pass
    preserve_rope_pos: bool = True
    # Max norm clamp on velocity delta to prevent off-manifold blow-up (0 = disabled)
    delta_clamp: float = 0.0
    # Deterministic noise seed per inference step if >= 0
    seed: int = 7
    host: str = "0.0.0.0"
    port: int = 8100
    device: str = "cuda"


def _compute_step_schedule(t: float, t_cutoff: float, schedule: str) -> float:
    """Return normalized guidance intensity alpha(t) in [0, 1] for flow time t in (0, 1]."""
    if t < t_cutoff - 1e-6:
        return 0.0
    if schedule == "const" or t_cutoff <= 0.0:
        return 1.0
    u = max(0.0, min(1.0, (t - t_cutoff) / max(1e-6, 1.0 - t_cutoff)))
    if schedule == "linear":
        return u
    if schedule == "cosine":
        return 0.5 * (1.0 - math.cos(math.pi * u))
    return 1.0


class _BaseFlowGuidedPolicy(_base_policy.BasePolicy):
    def __init__(self, args: Args) -> None:
        self.args = args
        self.device = torch.device(args.device)
        self._rng = torch.Generator(device=self.device)
        self._rng.manual_seed(args.seed)

        self._call_count = 0
        self._total_infer_ms = 0.0
        self._sum_conflict = 0.0
        self._sum_weff = 0.0
        self._guided_steps_count = 0

        self.action_dim = 7
        self.chunk_size = 50
        self.max_action_dim = 32
        self.num_steps = 10
        self._state_q01: torch.Tensor | None = None
        self._state_q99: torch.Tensor | None = None
        self._act_q01: torch.Tensor | None = None
        self._act_q99: torch.Tensor | None = None
        self._metadata: dict[str, Any] = {}

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    def _obs_to_lerobot_batch(self, obs: dict[str, Any], prompt_override: str | None = None) -> dict[str, Any]:
        img = np.asarray(obs["observation/image"], dtype=np.uint8)
        wrist = np.asarray(obs["observation/wrist_image"], dtype=np.uint8)
        state = np.asarray(obs["observation/state"], dtype=np.float32).reshape(-1)
        prompt = str(obs.get("prompt", "")) if prompt_override is None else prompt_override

        img_t = torch.from_numpy(img).permute(2, 0, 1).contiguous().float() / 255.0
        wrist_t = torch.from_numpy(wrist).permute(2, 0, 1).contiguous().float() / 255.0
        state_t = torch.from_numpy(state).contiguous().float()

        raw = {
            "observation.images.image": img_t,
            "observation.images.image2": wrist_t,
            "observation.state": state_t,
            "task": prompt,
        }
        return self.preprocess(raw)

    def _uncond_prompt_override(self) -> str | None:
        if self.args.uncond_mode == "empty_prompt":
            return ""
        if self.args.uncond_mode == "generic_prompt":
            return self.args.generic_prompt
        return None

    def _build_dim_weights(self, w_scalar: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        w_vec = torch.ones((1, 1, self.max_action_dim), device=device, dtype=dtype)
        w_vec[:, :, 0:3] = w_scalar
        w_rot = 1.0 + self.args.rot_scale * (w_scalar - 1.0)
        w_vec[:, :, 3:6] = w_rot
        if self.action_dim > 6:
            w_vec[:, :, 6] = 1.0 if self.args.protect_gripper else w_scalar
        return w_vec

    def _sample_noise(self, bsize: int = 1) -> torch.Tensor:
        return torch.randn(
            (bsize, self.chunk_size, self.max_action_dim),
            generator=self._rng,
            device=self.device,
            dtype=torch.float32,
        )

    def _combine_velocity(
        self,
        mode: str,
        v_c: torch.Tensor,
        v_u: torch.Tensor,
        alpha_t: float,
        x_t: torch.Tensor | None = None,
        t_val: float | None = None,
    ) -> torch.Tensor:
        delta = v_c - v_u
        if mode == "ada_vfg":
            if self.args.conflict_mode in ("x1_cos", "x1_rel_l2") and x_t is not None and t_val is not None:
                # Tweedie clean-action prediction x1_hat = x_t - t * v cancels shared Gaussian noise x_0
                vc_pos = (x_t - float(t_val) * v_c)[:, :10, 0:3].reshape(-1)
                vu_pos = (x_t - float(t_val) * v_u)[:, :10, 0:3].reshape(-1)
            else:
                vc_pos = v_c[:, :10, 0:3].reshape(-1)
                vu_pos = v_u[:, :10, 0:3].reshape(-1)
            if self.args.conflict_mode in ("cos", "x1_cos"):
                cos_sim = torch.nn.functional.cosine_similarity(
                    vc_pos.unsqueeze(0), vu_pos.unsqueeze(0), eps=1e-6
                ).item()
                conflict = 0.5 * (1.0 - cos_sim)
            else:
                conflict = (torch.linalg.norm(vc_pos - vu_pos) / (torch.linalg.norm(vu_pos) + 1e-6)).item()
            gate = 1.0 / (1.0 + math.exp(-(conflict - self.args.conflict_tau) / max(1e-4, self.args.conflict_temp)))
            w_eff = 1.0 + (self.args.guidance_scale - 1.0) * alpha_t * gate
            self._sum_conflict += conflict
            self._sum_weff += w_eff
            self._guided_steps_count += 1
        else:
            w_eff = 1.0 + (self.args.guidance_scale - 1.0) * alpha_t

        if self.args.delta_clamp > 0.0:
            delta = torch.clamp(delta, -self.args.delta_clamp, self.args.delta_clamp)

        if mode in ("vfg_dual", "kv_vfg"):
            return v_u + w_eff * delta
        w_vec = self._build_dim_weights(w_eff, v_c.device, v_c.dtype)
        return v_u + w_vec * delta

    def _log_timing(self, infer_ms: float) -> None:
        self._call_count += 1
        self._total_infer_ms += infer_ms
        if self._call_count % 200 == 0:
            avg_ms = self._total_infer_ms / self._call_count
            if self._guided_steps_count > 0:
                logging.info(
                    f"[Stats] calls={self._call_count} avg_infer_ms={avg_ms:.1f} "
                    f"avg_conflict={self._sum_conflict/self._guided_steps_count:.3f} "
                    f"avg_weff={self._sum_weff/self._guided_steps_count:.2f}"
                )
            else:
                logging.info(f"[Stats] calls={self._call_count} avg_infer_ms={avg_ms:.1f}")


class SmolVLAFlowGuidedPolicy(_BaseFlowGuidedPolicy):
    def __init__(self, args: Args) -> None:
        super().__init__(args)
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        logging.info(f"Loading SmolVLAPolicy from {args.model_path} on {self.device}...")
        self.policy = SmolVLAPolicy.from_pretrained(args.model_path).to(self.device).eval()
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config,
            args.model_path,
            preprocessor_overrides={"device_processor": {"device": str(self.device)}},
        )
        self.action_dim = int(self.policy.config.action_feature.shape[0])
        self.chunk_size = int(self.policy.config.chunk_size)
        self.max_action_dim = int(self.policy.config.max_action_dim)
        self.num_steps = int(self.policy.config.num_steps)
        self._metadata = {
            "model_path": args.model_path,
            "model_type": "smolvla",
            "mode": args.mode,
            "guidance_scale": args.guidance_scale,
            "t_cutoff": args.t_cutoff,
            "schedule": args.schedule,
            "protect_gripper": args.protect_gripper,
            "rot_scale": args.rot_scale,
            "preserve_rope_pos": args.preserve_rope_pos,
            "uncond_mode": args.uncond_mode,
        }

    def _compute_prefix_with_lang_span(self, images, img_masks, lang_tokens, lang_masks, state):
        from lerobot.policies.smolvla.modeling_smolvla import pad_tensor

        model = self.policy.model
        embs, pad_masks, att_masks = [], [], []
        for img, img_mask in zip(images, img_masks, strict=False):
            if model.add_image_special_tokens:
                image_start_token = (
                    model.vlm_with_expert.embed_language_tokens(
                        model.global_image_start_token.to(device=model.vlm_with_expert.vlm.device)
                    )
                    .unsqueeze(0)
                    .expand(img.shape[0], -1, -1)
                )
                image_start_mask = torch.ones_like(image_start_token[:, :, 0], dtype=torch.bool)
                att_masks += [0] * image_start_mask.shape[-1]
                embs.append(image_start_token)
                pad_masks.append(image_start_mask)

            img_emb = model.vlm_with_expert.embed_image(img)
            img_emb = img_emb * torch.tensor(img_emb.shape[-1] ** 0.5, dtype=img_emb.dtype, device=img_emb.device)
            bsize, num_img_embs = img_emb.shape[:2]
            embs.append(img_emb)
            pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))
            att_masks += [0] * num_img_embs

            if model.add_image_special_tokens:
                image_end_token = (
                    model.vlm_with_expert.embed_language_tokens(
                        model.image_end_token.to(device=model.vlm_with_expert.vlm.device)
                    )
                    .unsqueeze(0)
                    .expand(img.shape[0], -1, -1)
                )
                image_end_mask = torch.ones_like(image_end_token[:, :, 0], dtype=torch.bool)
                embs.append(image_end_token)
                pad_masks.append(image_end_mask)
                att_masks += [0] * image_end_mask.shape[1]

        lang_start = sum(pm.shape[1] for pm in pad_masks)
        lang_emb = model.vlm_with_expert.embed_language_tokens(lang_tokens)
        lang_emb = lang_emb * math.sqrt(lang_emb.shape[-1])
        embs.append(lang_emb)
        pad_masks.append(lang_masks)
        num_lang_embs = lang_emb.shape[1]
        att_masks += [0] * num_lang_embs
        lang_end = lang_start + num_lang_embs

        state_emb = model.state_proj(state)
        state_emb = state_emb[:, None, :] if state_emb.ndim == 2 else state_emb
        embs.append(state_emb)
        bsize = state_emb.shape[0]
        device = state_emb.device
        states_seq_len = state_emb.shape[1]
        pad_masks.append(torch.ones(bsize, states_seq_len, dtype=torch.bool, device=device))
        att_masks += [1] * states_seq_len

        embs_t = torch.cat(embs, dim=1)
        pad_masks_t = torch.cat(pad_masks, dim=1)
        att_masks_t = torch.tensor(att_masks, dtype=torch.bool, device=device)[None, :].expand(bsize, -1)

        if model.prefix_length > 0 and pad_masks_t.shape[1] < model.prefix_length:
            embs_t = pad_tensor(embs_t, model.prefix_length, pad_value=0)
            pad_masks_t = pad_tensor(pad_masks_t, model.prefix_length, pad_value=0)
            att_masks_t = pad_tensor(att_masks_t, model.prefix_length, pad_value=0)

        return embs_t, pad_masks_t, att_masks_t, lang_start, lang_end

    def _prefill_kv(self, prefix_embs, prefix_pad_masks, prefix_att_masks):
        from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks

        model = self.policy.model
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        _, past_key_values = model.vlm_with_expert.forward(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=model.config.use_cache,
        )
        return past_key_values

    def _denoise_step(self, prefix_pad_masks, past_key_values, x_t, timestep, rope_pad_masks=None):
        from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks

        model = self.policy.model
        if rope_pad_masks is None or not self.args.preserve_rope_pos:
            return model.denoise_step(
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=past_key_values,
                x_t=x_t,
                timestep=timestep,
            )

        suffix_embs, suffix_pad_masks, suffix_att_masks = model.embed_suffix(x_t, timestep)
        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]
        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)
        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)
        prefix_offsets = torch.sum(rope_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        outputs_embeds, _ = model.vlm_with_expert.forward(
            attention_mask=full_att_2d_masks,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=model.config.use_cache,
        )
        if past_key_values is not None:
            past_key_values.crop(prefix_len)
        suffix_out = outputs_embeds[1][:, -model.config.chunk_size :].to(dtype=torch.float32)
        return model.action_out_proj(suffix_out)

    @torch.no_grad()
    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        t0 = time.monotonic()
        mode = self.args.mode
        model = self.policy.model
        noise = self._sample_noise(bsize=1)

        batch_c = self._obs_to_lerobot_batch(obs, prompt_override=None)
        images, img_masks = self.policy.prepare_images(batch_c)
        state = self.policy.prepare_state(batch_c)
        lang_tokens_c = batch_c[OBS_LANGUAGE_TOKENS]
        lang_masks_c = batch_c[OBS_LANGUAGE_ATTENTION_MASK]

        if mode == "vanilla":
            actions = model.sample_actions(images, img_masks, lang_tokens_c, lang_masks_c, state, noise=noise)
        elif mode == "tf_cag":
            a_cond = model.sample_actions(images, img_masks, lang_tokens_c, lang_masks_c, state, noise=noise)
            if self.args.uncond_mode == "mask_lang":
                a_uncond = model.sample_actions(
                    images,
                    img_masks,
                    torch.zeros_like(lang_tokens_c),
                    torch.zeros_like(lang_masks_c),
                    state,
                    noise=noise,
                )
            else:
                batch_u = self._obs_to_lerobot_batch(obs, prompt_override=self._uncond_prompt_override())
                a_uncond = model.sample_actions(
                    images,
                    img_masks,
                    batch_u[OBS_LANGUAGE_TOKENS],
                    batch_u[OBS_LANGUAGE_ATTENTION_MASK],
                    state,
                    noise=noise,
                )
            actions = a_uncond + self.args.guidance_scale * (a_cond - a_uncond)
        else:
            use_dual_prefix = (mode == "vfg_dual") or (mode == "ada_vfg" and self.args.use_dual_prefix_in_ada)
            prefix_embs_c, pad_c, att_c, lang_start, lang_end = self._compute_prefix_with_lang_span(
                images, img_masks, lang_tokens_c, lang_masks_c, state
            )
            kv_c = self._prefill_kv(prefix_embs_c, pad_c, att_c)

            if use_dual_prefix:
                if self.args.uncond_mode == "mask_lang":
                    prefix_embs_u = prefix_embs_c.clone()
                    prefix_embs_u[:, lang_start:lang_end, :] = 0.0
                    pad_u = pad_c.clone()
                    pad_u[:, lang_start:lang_end] = False
                    att_u = att_c
                else:
                    batch_u = self._obs_to_lerobot_batch(obs, prompt_override=self._uncond_prompt_override())
                    prefix_embs_u, pad_u, att_u, _, _ = self._compute_prefix_with_lang_span(
                        images,
                        img_masks,
                        batch_u[OBS_LANGUAGE_TOKENS],
                        batch_u[OBS_LANGUAGE_ATTENTION_MASK],
                        state,
                    )
                kv_u = self._prefill_kv(prefix_embs_u, pad_u, att_u)
                rope_u = pad_c if (self.args.preserve_rope_pos and self.args.uncond_mode == "mask_lang") else pad_u
            else:
                pad_u = pad_c.clone()
                pad_u[:, lang_start:lang_end] = False
                kv_u = kv_c
                rope_u = pad_c

            dt = -1.0 / self.num_steps
            x_t = noise
            for step in range(self.num_steps):
                t_val = 1.0 + step * dt
                t_tensor = torch.tensor(t_val, dtype=torch.float32, device=self.device).expand(1)
                alpha_t = 1.0 if mode in ("vfg_dual", "kv_vfg") else _compute_step_schedule(
                    t_val, self.args.t_cutoff, self.args.schedule
                )
                v_c = self._denoise_step(pad_c, kv_c, x_t, t_tensor, rope_pad_masks=pad_c)
                if alpha_t <= 1e-6 or abs(self.args.guidance_scale - 1.0) <= 1e-6:
                    v_t = v_c
                else:
                    v_u = self._denoise_step(pad_u, kv_u, x_t, t_tensor, rope_pad_masks=rope_u)
                    v_t = self._combine_velocity(mode, v_c, v_u, alpha_t, x_t=x_t, t_val=t_val)
                x_t = x_t + dt * v_t
            actions = x_t

        actions = actions[:, :, : self.action_dim]
        if self._act_q01 is not None and self._act_q99 is not None:
            actions_unnorm = (actions.squeeze(0) + 1.0) / 2.0 * (self._act_q99 - self._act_q01 + 1e-6) + self._act_q01
        else:
            actions_unnorm = self.postprocess(actions.squeeze(0))
        actions_np = actions_unnorm.detach().cpu().numpy().astype(np.float32)

        infer_ms = (time.monotonic() - t0) * 1000.0
        self._log_timing(infer_ms)
        return {"actions": actions_np, "policy_timing": {"infer_ms": infer_ms}}


class _SentencePieceTokenizerAdapter:
    """Bit-exact offline SentencePiece wrapper compatible with lerobot TokenizerProcessorStep."""

    def __init__(self, model_file: str) -> None:
        import sentencepiece as spm

        self._sp = spm.SentencePieceProcessor(model_file=model_file)
        self.pad_token_id = int(self._sp.pad_id())
        self.bos_token_id = int(self._sp.bos_id())
        self.eos_token_id = int(self._sp.eos_id())
        self.vocab_size = int(self._sp.vocab_size())

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return list(self._sp.encode(text, add_bos=add_special_tokens, add_eos=False))

    def __call__(
        self,
        prompts: str | list[str],
        *,
        max_length: int = 200,
        truncation: bool = True,
        padding: str | bool = "max_length",
        padding_side: str = "right",
        return_tensors: str = "pt",
        **kwargs: Any,
    ) -> dict[str, Any]:
        if isinstance(prompts, str):
            prompts = [prompts]
        encoded = [self.encode(p, add_special_tokens=True) for p in prompts]
        if truncation:
            encoded = [seq[:max_length] for seq in encoded]
        target_len = max_length if padding == "max_length" else max((len(s) for s in encoded), default=0)
        ids_batch: list[list[int]] = []
        mask_batch: list[list[int]] = []
        for seq in encoded:
            pad_n = max(0, target_len - len(seq))
            if padding_side == "left":
                ids = [self.pad_token_id] * pad_n + seq
                mask = [0] * pad_n + [1] * len(seq)
            else:
                ids = seq + [self.pad_token_id] * pad_n
                mask = [1] * len(seq) + [0] * pad_n
            ids_batch.append(ids)
            mask_batch.append(mask)
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor(ids_batch, dtype=torch.long),
                "attention_mask": torch.tensor(mask_batch, dtype=torch.long),
            }
        return {"input_ids": ids_batch, "attention_mask": mask_batch}


class PI05FlowGuidedPolicy(_BaseFlowGuidedPolicy):
    def __init__(self, args: Args) -> None:
        super().__init__(args)
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy
        from transformers import AutoTokenizer

        logging.info(f"Loading PI05Policy from {args.model_path} on {self.device}...")
        self.policy = PI05Policy.from_pretrained(args.model_path).to(self.device).eval()
        self.policy.config.device = str(self.device)

        overrides: dict[str, Any] = {"device_processor": {"device": str(self.device)}}
        tok_src = args.tokenizer_path or "/root/autodl-tmp/vla_shared/models/paligemma_tokenizer/tokenizer.model"
        if pathlib.Path(tok_src).is_file() and tok_src.endswith(".model"):
            self._tokenizer = _SentencePieceTokenizerAdapter(tok_src)
            overrides["tokenizer_processor"] = {"tokenizer": self._tokenizer, "tokenizer_name": None}
            logging.info(f"Using bit-exact offline SentencePiece PaliGemma tokenizer: {tok_src}")
        elif pathlib.Path(tok_src).exists():
            overrides["tokenizer_processor"] = {"tokenizer_name": tok_src}
            self._tokenizer = AutoTokenizer.from_pretrained(tok_src)
            logging.info(f"Using local HF PaliGemma tokenizer: {tok_src}")
        else:
            self._tokenizer = AutoTokenizer.from_pretrained("google/paligemma-3b-pt-224")

        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config,
            args.model_path,
            preprocessor_overrides=overrides,
        )
        self.action_dim = int(self.policy.config.output_features["action"].shape[0])
        self.chunk_size = int(self.policy.config.chunk_size)
        self.max_action_dim = int(self.policy.config.max_action_dim)
        self.num_steps = int(self.policy.config.num_inference_steps)

        # Load OpenPI quantile norm_stats.json if present (lerobot/pi05_libero_base ships empty normalizer features)
        self._state_q01: torch.Tensor | None = None
        self._state_q99: torch.Tensor | None = None
        self._act_q01: torch.Tensor | None = None
        self._act_q99: torch.Tensor | None = None
        norm_stats_path = pathlib.Path(args.model_path) / "norm_stats.json"
        if norm_stats_path.is_file():
            import json

            ns = json.loads(norm_stats_path.read_text())["norm_stats"]
            self._state_q01 = torch.tensor(ns["state"]["q01"], dtype=torch.float32)
            self._state_q99 = torch.tensor(ns["state"]["q99"], dtype=torch.float32)
            self._act_q01 = torch.tensor(ns["actions"]["q01"][: self.action_dim], dtype=torch.float32, device=self.device)
            self._act_q99 = torch.tensor(ns["actions"]["q99"][: self.action_dim], dtype=torch.float32, device=self.device)
            logging.info(f"Loaded OpenPI quantile norm_stats.json from {norm_stats_path}")

        # Precompute token spans for "Task:" prefix (no trailing space, since SentencePiece merges "▁word" into next token)
        self._task_header_len = len(self._tokenizer.encode("Task:", add_special_tokens=True))
        self._state_marker_ids = self._tokenizer.encode(", State:", add_special_tokens=False)
        self._state_marker_alt = self._tokenizer.encode(" State:", add_special_tokens=False)
        logging.info(
            f"PI05 ready: action_dim={self.action_dim}, chunk_size={self.chunk_size}, "
            f"num_steps={self.num_steps}, task_header_len={self._task_header_len}, "
            f"state_marker_ids={self._state_marker_ids}"
        )

        self._metadata = {
            "model_path": args.model_path,
            "model_type": "pi05",
            "mode": args.mode,
            "guidance_scale": args.guidance_scale,
            "t_cutoff": args.t_cutoff,
            "schedule": args.schedule,
            "protect_gripper": args.protect_gripper,
            "rot_scale": args.rot_scale,
            "preserve_state_tokens": args.preserve_state_tokens,
            "preserve_rope_pos": args.preserve_rope_pos,
            "uncond_mode": args.uncond_mode,
        }

    def _find_task_token_span(self, lang_tokens: torch.Tensor, lang_masks: torch.Tensor, prompt: str) -> tuple[int, int]:
        """Return [start, end) indices inside lang_tokens corresponding strictly to the task description.

        Pi0.5 formats text as: "Task: <cleaned_text>, State: <discretized_state>;\nAction: "
        If preserve_state_tokens=True, we locate ", State:" and mask only [task_header_len, state_pos)
        so the robot's proprioceptive State tokens remain 100% visible to the action expert.
        """
        seq_len = int(lang_tokens.shape[1])
        if not self.args.preserve_state_tokens:
            return 0, seq_len

        ids = lang_tokens[0].detach().cpu().tolist()
        valid_len = int(lang_masks[0].sum().item())

        for marker in (self._state_marker_ids, self._state_marker_alt):
            m_len = len(marker)
            if m_len == 0:
                continue
            for idx in range(self._task_header_len, max(self._task_header_len, valid_len - m_len + 1)):
                if ids[idx : idx + m_len] == marker:
                    return self._task_header_len, idx

        # Fallback: compute exact tokenized length of f"Task: {cleaned_text}"
        cleaned = prompt.strip().replace("_", " ").replace("\n", " ")
        t_end = min(valid_len, len(self._tokenizer.encode(f"Task: {cleaned}", add_special_tokens=True)))
        if t_end > self._task_header_len:
            return self._task_header_len, t_end
        return 0, seq_len

    def _compute_prefix_with_lang_span(self, images, img_masks, tokens, masks):
        model = self.policy.model
        embs, pad_masks, att_masks = [], [], []

        for img, img_mask in zip(images, img_masks, strict=True):
            img_emb = model.paligemma_with_expert.embed_image(img)
            bsize, num_img_embs = img_emb.shape[:2]
            embs.append(img_emb)
            pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))
            att_masks += [0] * num_img_embs

        lang_start = sum(pm.shape[1] for pm in pad_masks)
        lang_emb = model.paligemma_with_expert.embed_language_tokens(tokens)
        embs.append(lang_emb)
        pad_masks.append(masks)
        num_lang_embs = lang_emb.shape[1]
        att_masks += [0] * num_lang_embs
        lang_end = lang_start + num_lang_embs

        embs_t = torch.cat(embs, dim=1)
        pad_masks_t = torch.cat(pad_masks, dim=1)
        bsize = pad_masks_t.shape[0]
        att_masks_t = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks_t.device)[None, :].expand(bsize, -1)
        return embs_t, pad_masks_t, att_masks_t, lang_start, lang_end

    def _prefill_kv(self, prefix_embs, prefix_pad_masks, prefix_att_masks):
        from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks, prepare_attention_masks_4d

        model = self.policy.model
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        prefix_att_2d_masks_4d = prepare_attention_masks_4d(prefix_att_2d_masks)
        model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"

        _, past_key_values = model.paligemma_with_expert.forward(
            attention_mask=prefix_att_2d_masks_4d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )
        return past_key_values

    def _denoise_step(self, prefix_pad_masks, past_key_values, x_t, timestep, rope_pad_masks=None):
        from lerobot.policies.pi05.modeling_pi05 import (
            clone_past_key_values,
            make_att_2d_masks,
            prepare_attention_masks_4d,
        )

        model = self.policy.model
        if rope_pad_masks is None or not self.args.preserve_rope_pos:
            return model.denoise_step(
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=past_key_values,
                x_t=x_t,
                timestep=timestep,
            )

        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = model.embed_suffix(x_t, timestep)
        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]

        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)
        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)

        prefix_offsets = torch.sum(rope_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        full_att_2d_masks_4d = prepare_attention_masks_4d(full_att_2d_masks)
        model.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"

        kv_copy = clone_past_key_values(past_key_values)
        outputs_embeds, _ = model.paligemma_with_expert.forward(
            attention_mask=full_att_2d_masks_4d,
            position_ids=position_ids,
            past_key_values=kv_copy,
            inputs_embeds=[None, suffix_embs],
            use_cache=False,
            adarms_cond=[None, adarms_cond],
        )
        suffix_out = outputs_embeds[1][:, -model.config.chunk_size :].to(dtype=torch.float32)
        return model.action_out_proj(suffix_out)

    @torch.no_grad()
    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        t0 = time.monotonic()
        mode = self.args.mode
        model = self.policy.model
        noise = self._sample_noise(bsize=1)
        prompt = str(obs.get("prompt", ""))
        if self._state_q01 is not None and self._state_q99 is not None:
            obs_norm = dict(obs)
            st = np.asarray(obs["observation/state"], dtype=np.float32).reshape(-1)
            q01 = self._state_q01.numpy()[: st.shape[-1]]
            q99 = self._state_q99.numpy()[: st.shape[-1]]
            obs_norm["observation/state"] = (st - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0
        else:
            obs_norm = obs

        batch_c = self._obs_to_lerobot_batch(obs_norm, prompt_override=None)
        images, img_masks = self.policy._preprocess_images(batch_c)
        lang_tokens_c = batch_c[OBS_LANGUAGE_TOKENS]
        lang_masks_c = batch_c[OBS_LANGUAGE_ATTENTION_MASK]

        if mode == "vanilla":
            actions = model.sample_actions(images, img_masks, lang_tokens_c, lang_masks_c, noise=noise)
        elif mode == "tf_cag":
            # Exact CoRL 2026 TF-CAG baseline (openpi-cf/scripts/serve_policy_TF.py)
            a_cond = model.sample_actions(images, img_masks, lang_tokens_c, lang_masks_c, noise=noise)
            if self.args.uncond_mode == "mask_lang":
                a_uncond = model.sample_actions(
                    images,
                    img_masks,
                    torch.zeros_like(lang_tokens_c),
                    torch.zeros_like(lang_masks_c),
                    noise=noise,
                )
            else:
                batch_u = self._obs_to_lerobot_batch(obs_norm, prompt_override=self._uncond_prompt_override())
                a_uncond = model.sample_actions(
                    images,
                    img_masks,
                    batch_u[OBS_LANGUAGE_TOKENS],
                    batch_u[OBS_LANGUAGE_ATTENTION_MASK],
                    noise=noise,
                )
            actions = a_uncond + self.args.guidance_scale * (a_cond - a_uncond)
        else:
            use_dual_prefix = (mode == "vfg_dual") or (mode == "ada_vfg" and self.args.use_dual_prefix_in_ada)
            prefix_embs_c, pad_c, att_c, lang_start, lang_end = self._compute_prefix_with_lang_span(
                images, img_masks, lang_tokens_c, lang_masks_c
            )
            kv_c = self._prefill_kv(prefix_embs_c, pad_c, att_c)

            task_rel_start, task_rel_end = self._find_task_token_span(lang_tokens_c, lang_masks_c, prompt)
            mask_start = lang_start + task_rel_start
            mask_end = lang_start + task_rel_end

            if use_dual_prefix:
                if self.args.uncond_mode == "mask_lang":
                    prefix_embs_u = prefix_embs_c.clone()
                    prefix_embs_u[:, mask_start:mask_end, :] = 0.0
                    pad_u = pad_c.clone()
                    pad_u[:, mask_start:mask_end] = False
                    att_u = att_c
                else:
                    batch_u = self._obs_to_lerobot_batch(obs_norm, prompt_override=self._uncond_prompt_override())
                    prefix_embs_u, pad_u, att_u, _, _ = self._compute_prefix_with_lang_span(
                        images,
                        img_masks,
                        batch_u[OBS_LANGUAGE_TOKENS],
                        batch_u[OBS_LANGUAGE_ATTENTION_MASK],
                    )
                kv_u = self._prefill_kv(prefix_embs_u, pad_u, att_u)
                rope_u = pad_c if (self.args.preserve_rope_pos and self.args.uncond_mode == "mask_lang") else pad_u
            else:
                # Single VLM prefill + proprioception-preserving task-span KV masking
                pad_u = pad_c.clone()
                pad_u[:, mask_start:mask_end] = False
                kv_u = kv_c
                rope_u = pad_c

            dt = -1.0 / self.num_steps
            x_t = noise
            for step in range(self.num_steps):
                t_val = 1.0 + step * dt
                t_tensor = torch.tensor(t_val, dtype=torch.float32, device=self.device).expand(1)
                alpha_t = 1.0 if mode in ("vfg_dual", "kv_vfg") else _compute_step_schedule(
                    t_val, self.args.t_cutoff, self.args.schedule
                )
                v_c = self._denoise_step(pad_c, kv_c, x_t, t_tensor, rope_pad_masks=pad_c)
                if alpha_t <= 1e-6 or abs(self.args.guidance_scale - 1.0) <= 1e-6:
                    v_t = v_c
                else:
                    v_u = self._denoise_step(pad_u, kv_u, x_t, t_tensor, rope_pad_masks=rope_u)
                    v_t = self._combine_velocity(mode, v_c, v_u, alpha_t, x_t=x_t, t_val=t_val)
                x_t = x_t + dt * v_t
            actions = x_t

        actions = actions[:, :, : self.action_dim]
        if self._act_q01 is not None and self._act_q99 is not None:
            actions_unnorm = (actions.squeeze(0) + 1.0) / 2.0 * (self._act_q99 - self._act_q01 + 1e-6) + self._act_q01
        else:
            actions_unnorm = self.postprocess(actions.squeeze(0))
        actions_np = actions_unnorm.detach().cpu().numpy().astype(np.float32)

        infer_ms = (time.monotonic() - t0) * 1000.0
        self._log_timing(infer_ms)
        return {"actions": actions_np, "policy_timing": {"infer_ms": infer_ms}}


def main(args: Args) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", force=True)
    logging.info(f"Starting server with args: {args}")
    if args.model_type == "smolvla":
        policy: _base_policy.BasePolicy = SmolVLAFlowGuidedPolicy(args)
    elif args.model_type == "pi05":
        policy = PI05FlowGuidedPolicy(args)
    else:
        raise ValueError(f"Unsupported model_type: {args.model_type}")
    server = WebsocketPolicyServer(policy=policy, host=args.host, port=args.port, metadata=policy.metadata)
    logging.info(f"Serving on ws://{args.host}:{args.port} (model={args.model_type}, mode={args.mode}, w={args.guidance_scale})")
    server.serve_forever()


if __name__ == "__main__":
    main(tyro.cli(Args))
