"""Unified PyTorch LeRobot (SmolVLA / Pi0.5) WebSocket Policy Server
for LIBERO-CF Counterfactual Action Guidance & Adaptive Velocity-Field Guidance (Ada-VFG).

Supported modes (--mode):
  - vanilla       : standard base policy (w = 1.0)
  - tf_cag        : exact TF-CAG baseline (CoRL 2026 Spotlight): dual full forward + endpoint extrapolation
  - vfg_dual      : dual prefix forward + flow-matching velocity-field CFG at every ODE step
  - kv_vfg        : single VLM prefix forward + KV language-token masking in action expert ODE steps
  - kv_vfg_early  : kv_vfg + denoising-time annealing (guide early high-noise steps only) + gripper protection
  - ada_vfg       : dual-axis adaptive VFG (KV-mask or dual-prefix, early-step annealing, gripper protection,
                    and velocity-conflict gated adaptive guidance weight)
"""

from __future__ import annotations

import dataclasses
import logging
import math
import time
from typing import Any, Literal

import numpy as np
import torch
import tyro
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from openpi_client import base_policy as _base_policy

import sys
import pathlib

# Allow importing WebsocketPolicyServer from VLA-CF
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
    conflict_mode: Literal["cos", "rel_l2"] = "cos"
    conflict_tau: float = 0.15
    conflict_temp: float = 0.15
    # Unconditional prompt strategy for dual-prefix modes
    uncond_mode: Literal["mask_lang", "empty_prompt", "generic_prompt"] = "mask_lang"
    generic_prompt: str = "pick up the object and place it on the target"
    # Max norm clamp on velocity delta to prevent off-manifold blow-up (0 = disabled)
    delta_clamp: float = 0.0
    # Deterministic noise seed per inference step if >= 0
    seed: int = 7
    host: str = "0.0.0.0"
    port: int = 8000
    device: str = "cuda"


def _compute_step_schedule(t: float, t_cutoff: float, schedule: str) -> float:
    """Return normalized guidance intensity alpha(t) in [0, 1] for flow time t in (0, 1]."""
    if t < t_cutoff - 1e-6:
        return 0.0
    if schedule == "const" or t_cutoff <= 0.0:
        return 1.0
    # Map t in [t_cutoff, 1.0] -> u in [0, 1]
    u = max(0.0, min(1.0, (t - t_cutoff) / max(1e-6, 1.0 - t_cutoff)))
    if schedule == "linear":
        return u
    if schedule == "cosine":
        return 0.5 * (1.0 - math.cos(math.pi * u))
    return 1.0


class SmolVLAFlowGuidedPolicy(_base_policy.BasePolicy):
    def __init__(self, args: Args) -> None:
        self.args = args
        self.device = torch.device(args.device)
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
        self._rng = torch.Generator(device=self.device)
        self._rng.manual_seed(args.seed)

        # Runtime telemetry
        self._call_count = 0
        self._total_infer_ms = 0.0
        self._sum_conflict = 0.0
        self._sum_weff = 0.0
        self._guided_steps_count = 0

        self._metadata = {
            "model_path": args.model_path,
            "model_type": args.model_type,
            "mode": args.mode,
            "guidance_scale": args.guidance_scale,
            "t_cutoff": args.t_cutoff,
            "schedule": args.schedule,
            "protect_gripper": args.protect_gripper,
            "uncond_mode": args.uncond_mode,
        }

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    def _obs_to_lerobot_batch(self, obs: dict[str, Any], prompt_override: str | None = None) -> dict[str, Any]:
        img = np.asarray(obs["observation/image"], dtype=np.uint8)
        wrist = np.asarray(obs["observation/wrist_image"], dtype=np.uint8)
        state = np.asarray(obs["observation/state"], dtype=np.float32).reshape(-1)
        prompt = str(obs.get("prompt", "")) if prompt_override is None else prompt_override

        # Convert HWC uint8 [0,255] -> CHW float32 [0,1]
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

    def _build_dim_weights(self, w_scalar: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Build per-dimension guidance weight vector of shape (1, 1, max_action_dim)."""
        # Default 1.0 for padded dims
        w_vec = torch.ones((1, 1, self.max_action_dim), device=device, dtype=dtype)
        # Translation dims 0,1,2 get full guidance
        w_vec[:, :, 0:3] = w_scalar
        # Rotation dims 3,4,5 get optionally damped guidance
        w_rot = 1.0 + self.args.rot_scale * (w_scalar - 1.0)
        w_vec[:, :, 3:6] = w_rot
        # Gripper dim 6
        if self.action_dim > 6:
            w_vec[:, :, 6] = 1.0 if self.args.protect_gripper else w_scalar
        return w_vec

    def _compute_prefix_with_lang_span(
        self, images, img_masks, lang_tokens, lang_masks, state
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
        """Compute prefix embeddings and exact [lang_start, lang_end) token span in prefix."""
        model = self.policy.model
        embs = []
        pad_masks = []
        att_masks = []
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
            img_mask_exp = img_mask[:, None].expand(bsize, num_img_embs)
            embs.append(img_emb)
            pad_masks.append(img_mask_exp)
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
        state_mask = torch.ones(bsize, states_seq_len, dtype=torch.bool, device=device)
        pad_masks.append(state_mask)
        att_masks += [1] * states_seq_len

        embs_t = torch.cat(embs, dim=1)
        pad_masks_t = torch.cat(pad_masks, dim=1)
        att_masks_t = torch.tensor(att_masks, dtype=torch.bool, device=device)[None, :].expand(bsize, -1)

        if model.prefix_length > 0 and pad_masks_t.shape[1] < model.prefix_length:
            from lerobot.policies.smolvla.modeling_smolvla import pad_tensor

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

    def _uncond_prompt_override(self) -> str | None:
        if self.args.uncond_mode == "empty_prompt":
            return ""
        if self.args.uncond_mode == "generic_prompt":
            return self.args.generic_prompt
        return None

    def _prepare_cond_and_uncond(self, obs: dict[str, Any]):
        batch_c = self._obs_to_lerobot_batch(obs, prompt_override=None)
        images_c, img_masks_c = self.policy.prepare_images(batch_c)
        state_c = self.policy.prepare_state(batch_c)
        lang_tokens_c = batch_c[OBS_LANGUAGE_TOKENS]
        lang_masks_c = batch_c[OBS_LANGUAGE_ATTENTION_MASK]
        return batch_c, images_c, img_masks_c, lang_tokens_c, lang_masks_c, state_c

    def _sample_noise(self, bsize: int = 1) -> torch.Tensor:
        return torch.randn(
            (bsize, self.chunk_size, self.max_action_dim),
            generator=self._rng,
            device=self.device,
            dtype=torch.float32,
        )

    @torch.no_grad()
    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        t0 = time.monotonic()
        mode = self.args.mode
        model = self.policy.model
        noise = self._sample_noise(bsize=1)

        batch_c, images, img_masks, lang_tokens_c, lang_masks_c, state = self._prepare_cond_and_uncond(obs)

        if mode == "vanilla":
            actions = model.sample_actions(images, img_masks, lang_tokens_c, lang_masks_c, state, noise=noise)
        elif mode == "tf_cag":
            # Exact CoRL 2026 TF-CAG baseline: two independent full sample_actions + endpoint linear extrapolation
            a_cond = model.sample_actions(images, img_masks, lang_tokens_c, lang_masks_c, state, noise=noise)
            if self.args.uncond_mode == "mask_lang":
                lang_tokens_u = torch.zeros_like(lang_tokens_c)
                lang_masks_u = torch.zeros_like(lang_masks_c)
                a_uncond = model.sample_actions(images, img_masks, lang_tokens_u, lang_masks_u, state, noise=noise)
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
            # Velocity-field guidance family: vfg_dual, kv_vfg, kv_vfg_early, ada_vfg
            use_dual_prefix = (mode == "vfg_dual") or (mode == "ada_vfg" and self.args.use_dual_prefix_in_ada)

            prefix_embs_c, pad_c, att_c, lang_start, lang_end = self._compute_prefix_with_lang_span(
                images, img_masks, lang_tokens_c, lang_masks_c, state
            )
            kv_c = self._prefill_kv(prefix_embs_c, pad_c, att_c)

            if use_dual_prefix:
                if self.args.uncond_mode == "mask_lang":
                    # Reuse already computed vision embeddings by zeroing lang_masks in a second VLM prefill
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
            else:
                # Single-prefix KV-masked unconditional branch: zero extra vision/VLM prefill!
                pad_u = pad_c.clone()
                pad_u[:, lang_start:lang_end] = False
                kv_u = kv_c

            dt = -1.0 / self.num_steps
            x_t = noise
            for step in range(self.num_steps):
                t_val = 1.0 + step * dt
                t_tensor = torch.tensor(t_val, dtype=torch.float32, device=self.device).expand(1)

                # Determine schedule alpha(t)
                if mode in ("vfg_dual", "kv_vfg"):
                    alpha_t = 1.0
                else:
                    alpha_t = _compute_step_schedule(t_val, self.args.t_cutoff, self.args.schedule)

                v_c = model.denoise_step(prefix_pad_masks=pad_c, past_key_values=kv_c, x_t=x_t, timestep=t_tensor)

                if alpha_t <= 1e-6 or abs(self.args.guidance_scale - 1.0) <= 1e-6:
                    v_t = v_c
                else:
                    v_u = model.denoise_step(prefix_pad_masks=pad_u, past_key_values=kv_u, x_t=x_t, timestep=t_tensor)
                    delta = v_c - v_u

                    if mode == "ada_vfg":
                        # Measure conflict between language-conditioned and vision-only velocity on translational dims
                        vc_pos = v_c[:, :10, 0:3].reshape(-1)
                        vu_pos = v_u[:, :10, 0:3].reshape(-1)
                        if self.args.conflict_mode == "cos":
                            cos_sim = torch.nn.functional.cosine_similarity(
                                vc_pos.unsqueeze(0), vu_pos.unsqueeze(0), eps=1e-6
                            ).item()
                            conflict = 0.5 * (1.0 - cos_sim)  # in [0, 1]
                        else:
                            conflict = (
                                torch.linalg.norm(vc_pos - vu_pos) / (torch.linalg.norm(vu_pos) + 1e-6)
                            ).item()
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
                        v_t = v_u + w_eff * delta
                    else:
                        w_vec = self._build_dim_weights(w_eff, v_c.device, v_c.dtype)
                        v_t = v_u + w_vec * delta

                x_t = x_t + dt * v_t

            actions = x_t

        # Unpad to 7-DoF and postprocess (unnormalize)
        actions = actions[:, :, : self.action_dim]  # (1, chunk_size, 7)
        # Apply postprocess step-by-step on full chunk
        actions_unnorm = self.postprocess(actions.squeeze(0))  # (chunk_size, 7)
        actions_np = actions_unnorm.detach().cpu().numpy().astype(np.float32)

        infer_ms = (time.monotonic() - t0) * 1000.0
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

        return {"actions": actions_np, "policy_timing": {"infer_ms": infer_ms}}


def main(args: Args) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", force=True)
    logging.info(f"Starting server with args: {args}")
    if args.model_type != "smolvla":
        raise NotImplementedError("PI05 handler will be added in v2 once smolvla POC validates.")
    policy = SmolVLAFlowGuidedPolicy(args)
    server = WebsocketPolicyServer(policy=policy, host=args.host, port=args.port, metadata=policy.metadata)
    logging.info(f"Serving on ws://{args.host}:{args.port} (mode={args.mode}, w={args.guidance_scale})")
    server.serve_forever()


if __name__ == "__main__":
    main(tyro.cli(Args))
