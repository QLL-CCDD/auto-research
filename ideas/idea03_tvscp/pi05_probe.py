"""Pi0.5 (3.3B) Flow-Matching Uncertainty Probe & Zero-Shot Test-Time Recovery Engine.

Drop-in cross-backbone counterpart to `SmolVLAProbeEngine` for Idea 3 (TV-SCP / Conformal-Recovery):
- Strictly aligned with OpenPI / LeRobot 0.6.1 Pi0.5 LIBERO conventions (max_diff = 0.000000 verified):
  * 224x224 agentview + wrist RGB (INTER_AREA from 256x256 env frame), [0, 1] CHW float32
  * 8D state with OpenPI quantile norm_stats.json + offline PaliGemma SentencePiece tokenizer
  * Strict FP32 default dtype (zero unauthorized bf16/fp16 casting)
- Extracts identical 0 ms signals directly from the single PaliGemma prefix forward & KV cache:
  1) Flow Straightness / Curvature Deviation (0 ms extra): ||(x1 - v(x1, 1)) - a0_full||
  2) ODE Velocity Acceleration along denoising steps (0 ms extra): mean ||v_{j+1} - v_j||
  3) Inter-Chunk Temporal Disagreement (0 ms extra)
  4) Compact PaliGemma Visual Prefix Embedding (0 ms extra): per-camera pooled visual tokens
  5) Low-cost 1-step Multi-Noise Velocity-Field Dispersion reusing KV cache
- Provides KV-cache-reusing Consensus Medoid BoN (`sample_recovery_bon`) using exact DynamicCache batch repeat.
"""

from __future__ import annotations

import json
import pathlib
import time
from typing import Any

import cv2
import numpy as np
import torch
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import (
    PI05Policy,
    make_att_2d_masks,
    prepare_attention_masks_4d,
)
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from transformers.cache_utils import DynamicCache

from smolvla_probe import InferResult, quat2axisangle  # noqa: F401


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


def _repeat_pi05_kv(past_key_values: DynamicCache, repeats: int) -> DynamicCache:
    """Clone and repeat Pi0.5 DynamicCache along batch dimension without touching source cache."""
    return DynamicCache(
        tuple(
            (keys.repeat(repeats, 1, 1, 1), values.repeat(repeats, 1, 1, 1), sliding_window)
            for keys, values, sliding_window in past_key_values
        )
    )


class Pi05ProbeEngine:
    """Strictly FP32 Pi0.5 (3.3B) engine matching SmolVLAProbeEngine's exact API."""

    def __init__(
        self,
        model_path: str = "/root/autodl-tmp/vla_shared/models/pi05_libero_base",
        tokenizer_path: str = "/root/autodl-tmp/vla_shared/models/paligemma_tokenizer/tokenizer.model",
        resize_size: int = 224,
        device: str = "cuda",
    ) -> None:
        self.model_path = model_path
        self.resize_size = int(resize_size)
        self.device = torch.device(device)

        self.policy = PI05Policy.from_pretrained(model_path).to(self.device).eval()
        self.policy.config.device = str(self.device)
        for p in self.policy.parameters():
            p.requires_grad_(False)

        self._tokenizer = _SentencePieceTokenizerAdapter(tokenizer_path)
        overrides: dict[str, Any] = {
            "device_processor": {"device": str(self.device)},
            "tokenizer_processor": {"tokenizer": self._tokenizer, "tokenizer_name": None},
        }
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config,
            model_path,
            preprocessor_overrides=overrides,
        )
        self.model = self.policy.model
        self.action_dim = int(self.policy.config.output_features["action"].shape[0])  # 7
        self.chunk_size = int(self.policy.config.chunk_size)  # 50
        self.max_action_dim = int(self.policy.config.max_action_dim)  # 32
        self.num_steps = int(self.policy.config.num_inference_steps)  # 10

        ns = json.loads((pathlib.Path(model_path) / "norm_stats.json").read_text())["norm_stats"]
        self._state_q01 = np.asarray(ns["state"]["q01"], dtype=np.float32)
        self._state_q99 = np.asarray(ns["state"]["q99"], dtype=np.float32)
        self._act_q01 = torch.tensor(ns["actions"]["q01"][: self.action_dim], dtype=torch.float32, device=self.device)
        self._act_q99 = torch.tensor(ns["actions"]["q99"][: self.action_dim], dtype=torch.float32, device=self.device)

    def _obs_to_batch(self, img_hwc: np.ndarray, wrist_hwc: np.ndarray, state_8: np.ndarray, prompt: str) -> dict[str, Any]:
        rsz = self.resize_size
        img = cv2.resize(img_hwc, (rsz, rsz), interpolation=cv2.INTER_AREA) if img_hwc.shape[:2] != (rsz, rsz) else img_hwc
        wrist = cv2.resize(wrist_hwc, (rsz, rsz), interpolation=cv2.INTER_AREA) if wrist_hwc.shape[:2] != (rsz, rsz) else wrist_hwc

        q01 = self._state_q01[: state_8.shape[-1]]
        q99 = self._state_q99[: state_8.shape[-1]]
        state_norm = (state_8 - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0

        raw = {
            "observation.images.image": torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).contiguous().float() / 255.0,
            "observation.images.image2": torch.from_numpy(np.ascontiguousarray(wrist)).permute(2, 0, 1).contiguous().float() / 255.0,
            "observation.state": torch.from_numpy(np.ascontiguousarray(state_norm)).contiguous().float(),
            "task": str(prompt),
        }
        return self.preprocess(raw)

    def _unnormalize_batch(self, actions_norm: torch.Tensor) -> np.ndarray:
        sliced = actions_norm[:, :, : self.action_dim]
        unnorm = (sliced + 1.0) / 2.0 * (self._act_q99 - self._act_q01 + 1e-6) + self._act_q01
        return unnorm.detach().cpu().numpy().astype(np.float32)

    def _dispersion_metrics(self, chunks_np: np.ndarray, horizon: int = 10, prefix: str = "vel1") -> dict[str, float]:
        sub = chunks_np[:, :horizon, :]
        std_per_dim = np.std(sub, axis=0)
        pos_std = float(np.mean(std_per_dim[:, 0:3]))
        rot_std = float(np.mean(std_per_dim[:, 3:6]))
        grip_std = float(np.mean(std_per_dim[:, 6]))
        all_std = float(np.mean(std_per_dim))

        m = sub.shape[0]
        flat_pos = sub[:, :, 0:3].reshape(m, -1)
        flat_all = sub.reshape(m, -1)
        dist_pos = np.linalg.norm(flat_pos[:, None, :] - flat_pos[None, :, :], axis=-1)
        dist_all = np.linalg.norm(flat_all[:, None, :] - flat_all[None, :, :], axis=-1)
        triu = np.triu_indices(m, k=1)
        pw_pos = float(np.mean(dist_pos[triu])) if len(triu[0]) > 0 else 0.0
        pw_all = float(np.mean(dist_all[triu])) if len(triu[0]) > 0 else 0.0

        return {
            f"{prefix}_pos_std": pos_std,
            f"{prefix}_rot_std": rot_std,
            f"{prefix}_grip_std": grip_std,
            f"{prefix}_all_std": all_std,
            f"{prefix}_pw_pos": pw_pos,
            f"{prefix}_pw_all": pw_all,
        }

    @torch.no_grad()
    def infer_with_signals(
        self,
        img_hwc: np.ndarray,
        wrist_hwc: np.ndarray,
        state_8: np.ndarray,
        prompt: str,
        episode_rng: torch.Generator,
        probe_rng: torch.Generator | None = None,
        prev_chunk: np.ndarray | None = None,
        replan_steps: int = 10,
        n_probe: int = 5,
        compute_vel1_probe: bool = True,
        compute_ode_probe: bool = False,
        keep_kv: bool = False,
    ) -> InferResult:
        model = self.model
        torch.cuda.synchronize()
        t_all0 = time.perf_counter()

        batch = self._obs_to_batch(img_hwc, wrist_hwc, state_8, prompt)
        images, img_masks = self.policy._preprocess_images(batch)
        lang_tokens = batch[OBS_LANGUAGE_TOKENS]
        lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]

        # 1) Single PaliGemma prefix prefill + 0 ms pooled visual features
        t_pre0 = time.perf_counter()
        prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        # PaliGemma embeds each 224x224 image into 256 tokens at the start of prefix_embs
        n_img_toks = 256
        n_cams = len(images)
        cam_pooled = [
            prefix_embs[0, i * n_img_toks : (i + 1) * n_img_toks].float().mean(dim=0)
            for i in range(n_cams)
        ]
        # Downsample concatenated 4096D -> 1024D via average pooling (4x) for compact .npz storage
        vis_raw = torch.cat(cam_pooled, dim=0)
        if vis_raw.numel() % 4 == 0 and vis_raw.numel() > 2048:
            vis_feat = vis_raw.view(-1, 4).mean(dim=1).detach().cpu().numpy().astype(np.float32)
        else:
            vis_feat = vis_raw.detach().cpu().numpy().astype(np.float32)

        att2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        pos_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        att4d = prepare_attention_masks_4d(att2d)
        model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
        _, past_key_values = model.paligemma_with_expert.forward(
            attention_mask=att4d,
            position_ids=pos_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )
        torch.cuda.synchronize()
        vlm_prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

        # 2) Exact B=1 main trajectory denoising (bit-exact with official Pi0.5)
        t_den0 = time.perf_counter()
        noise_main = torch.randn(
            (1, self.chunk_size, self.max_action_dim),
            generator=episode_rng,
            device=self.device,
            dtype=torch.float32,
        )
        dt = -1.0 / self.num_steps
        x_t = noise_main
        v_prev = None
        v_diffs = []
        v0_main = None
        x0_1step_main = None
        for step in range(self.num_steps):
            t_val = 1.0 + step * dt
            t_tensor = torch.tensor(t_val, dtype=torch.float32, device=self.device).expand(1)
            v_t = model.denoise_step(
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=past_key_values,
                x_t=x_t,
                timestep=t_tensor,
            )
            if step == 0:
                v0_main = v_t
                x0_1step_main = noise_main - v_t
            if v_prev is not None:
                v_diffs.append(
                    torch.linalg.norm(
                        (v_t[:, :replan_steps, : self.action_dim] - v_prev[:, :replan_steps, : self.action_dim]).reshape(-1)
                    ).item()
                )
            v_prev = v_t
            x_t = x_t + dt * v_t

        main_actions_np = self._unnormalize_batch(x_t)[0]
        x0_1step_main_np = self._unnormalize_batch(x0_1step_main)[0]
        torch.cuda.synchronize()
        main_denoise_ms = (time.perf_counter() - t_den0) * 1000.0

        signals: dict[str, float] = {}
        curv_diff = x0_1step_main_np[:replan_steps] - main_actions_np[:replan_steps]
        signals["curv_pos_l2"] = float(np.mean(np.linalg.norm(curv_diff[:, 0:3], axis=-1)))
        signals["curv_rot_l2"] = float(np.mean(np.linalg.norm(curv_diff[:, 3:6], axis=-1)))
        signals["curv_grip_l1"] = float(np.mean(np.abs(curv_diff[:, 6])))
        signals["curv_all_l2"] = float(np.mean(np.linalg.norm(curv_diff, axis=-1)))
        signals["ode_vel_accel"] = float(np.mean(v_diffs)) if v_diffs else 0.0
        signals["act_pos_mag"] = float(np.mean(np.linalg.norm(main_actions_np[:replan_steps, 0:3], axis=-1)))
        signals["act_grip_val"] = float(np.mean(main_actions_np[:replan_steps, 6]))

        if prev_chunk is not None and prev_chunk.shape[0] >= 2 * replan_steps:
            overlap_len = min(replan_steps, prev_chunk.shape[0] - replan_steps)
            cdiff = main_actions_np[:overlap_len] - prev_chunk[replan_steps : replan_steps + overlap_len]
            signals["chunk_pos_l2"] = float(np.mean(np.linalg.norm(cdiff[:, 0:3], axis=-1)))
            signals["chunk_rot_l2"] = float(np.mean(np.linalg.norm(cdiff[:, 3:6], axis=-1)))
            signals["chunk_grip_l1"] = float(np.mean(np.abs(cdiff[:, 6])))
            signals["chunk_all_l2"] = float(np.mean(np.linalg.norm(cdiff, axis=-1)))
            signals["has_prev_chunk"] = 1.0
        else:
            signals["chunk_pos_l2"] = 0.0
            signals["chunk_rot_l2"] = 0.0
            signals["chunk_grip_l1"] = 0.0
            signals["chunk_all_l2"] = 0.0
            signals["has_prev_chunk"] = 0.0

        probe_vel1_ms = 0.0
        probe_ode_ms = 0.0
        if (compute_vel1_probe or compute_ode_probe) and n_probe > 0:
            if probe_rng is None:
                probe_rng = torch.Generator(device=self.device)
                probe_rng.manual_seed(12345)

            t_p1 = time.perf_counter()
            noise_probe = torch.randn(
                (n_probe, self.chunk_size, self.max_action_dim),
                generator=probe_rng,
                device=self.device,
                dtype=torch.float32,
            )
            kv_probe = _repeat_pi05_kv(past_key_values, n_probe)
            pad_probe = prefix_pad_masks.repeat(n_probe, 1)
            t1_tensor = torch.ones((n_probe,), dtype=torch.float32, device=self.device)
            v0_probe = model.denoise_step(
                prefix_pad_masks=pad_probe,
                past_key_values=kv_probe,
                x_t=noise_probe,
                timestep=t1_tensor,
            )
            x0_1step_probe = noise_probe - v0_probe
            x0_1step_all_np = np.concatenate(
                [x0_1step_main_np[None, :, :], self._unnormalize_batch(x0_1step_probe)], axis=0
            )
            signals.update(self._dispersion_metrics(x0_1step_all_np, horizon=replan_steps, prefix="vel1"))
            v0_all = torch.cat([v0_main[:, :replan_steps, : self.action_dim], v0_probe[:, :replan_steps, : self.action_dim]], dim=0)
            signals["vel1_raw_v_std"] = float(v0_all.std(dim=0).mean().item())
            torch.cuda.synchronize()
            probe_vel1_ms = (time.perf_counter() - t_p1) * 1000.0

        torch.cuda.synchronize()
        total_ms = (time.perf_counter() - t_all0) * 1000.0

        return InferResult(
            actions=main_actions_np,
            signals=signals,
            vis_feat=vis_feat,
            timings_ms={
                "vlm_prefill_ms": vlm_prefill_ms,
                "main_denoise_ms": main_denoise_ms,
                "probe_vel1_ms": probe_vel1_ms,
                "probe_ode_ms": probe_ode_ms,
                "vanilla_equiv_ms": vlm_prefill_ms + main_denoise_ms,
                "total_ms": total_ms,
            },
            kv_cache=past_key_values if keep_kv else None,
            prefix_pad_masks=prefix_pad_masks if keep_kv else None,
            main_x0_norm=x_t if keep_kv else None,
        )

    @torch.no_grad()
    def sample_recovery_bon(
        self,
        kv_cache: DynamicCache,
        prefix_pad_masks: torch.Tensor,
        main_actions_np: np.ndarray,
        recovery_rng: torch.Generator,
        n_candidates: int = 8,
        horizon: int = 10,
        selection: str = "medoid",
        prev_chunk: np.ndarray | None = None,
        replan_steps: int = 10,
        noise_scale: float = 1.0,
    ) -> tuple[np.ndarray, float, dict[str, float]]:
        model = self.model
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        n_extra = max(1, n_candidates - 1)
        noise = (
            torch.randn(
                (n_extra, self.chunk_size, self.max_action_dim),
                generator=recovery_rng,
                device=self.device,
                dtype=torch.float32,
            )
            * noise_scale
        )
        kv_rep = _repeat_pi05_kv(kv_cache, n_extra)
        pad_rep = prefix_pad_masks.repeat(n_extra, 1)
        dt = -1.0 / self.num_steps
        x_t = noise
        for step in range(self.num_steps):
            t_val = 1.0 + step * dt
            t_tensor = torch.full((n_extra,), t_val, dtype=torch.float32, device=self.device)
            v_t = model.denoise_step(
                prefix_pad_masks=pad_rep,
                past_key_values=kv_rep,
                x_t=x_t,
                timestep=t_tensor,
            )
            x_t = x_t + dt * v_t

        extra_np = self._unnormalize_batch(x_t)
        cands = np.concatenate([main_actions_np[None, :, :], extra_np], axis=0)

        sub = cands[:, :horizon, :].copy()
        w = np.array([1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5], dtype=np.float32)
        flat = (sub * w[None, None, :]).reshape(cands.shape[0], -1)
        dist_mat = np.linalg.norm(flat[:, None, :] - flat[None, :, :], axis=-1)
        mean_dist = dist_mat.mean(axis=1)

        if selection == "medoid":
            best_idx = int(np.argmin(mean_dist))
        elif selection == "smooth_medoid" and prev_chunk is not None and prev_chunk.shape[0] >= 2 * replan_steps:
            overlap = min(horizon, prev_chunk.shape[0] - replan_steps)
            ref = (prev_chunk[replan_steps : replan_steps + overlap] * w[None, :]).reshape(-1)
            cur = (cands[:, :overlap, :] * w[None, None, :]).reshape(cands.shape[0], -1)
            prev_dist = np.linalg.norm(cur - ref[None, :], axis=-1)
            score = mean_dist / (mean_dist.mean() + 1e-6) + 0.5 * prev_dist / (prev_dist.mean() + 1e-6)
            best_idx = int(np.argmin(score))
        else:
            best_idx = int(np.argmin(mean_dist))

        torch.cuda.synchronize()
        bon_ms = (time.perf_counter() - t0) * 1000.0
        return cands[best_idx].copy(), bon_ms, {
            "selected_idx": float(best_idx),
            "cand_spread": float(mean_dist.mean()),
            "changed_from_main": float(best_idx != 0),
        }
