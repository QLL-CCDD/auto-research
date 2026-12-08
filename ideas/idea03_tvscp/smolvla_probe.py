"""SmolVLA Flow-Matching Uncertainty Probe & Zero-Shot Test-Time Recovery Engine.

Designed for Idea 3 (Conformal-Recovery):
- Strictly preserves FP32 and bit-exact main action trajectory (B=1) using an isolated episode RNG,
  ensuring Paired Common Random Numbers (CRN) alignment between Vanilla and Recovery runs.
- Extracts zero-extra-VLM-prefill signals directly from the single VLM prefix forward & KV cache:
  1) Flow Straightness / Curvature Deviation (0 ms extra): ||(x1 - v(x1,1)) - a0_full||
  2) ODE Velocity Acceleration along denoising steps (0 ms extra): mean ||v_{j+1} - v_j||
  3) Single-step Multi-Noise Velocity-Field Dispersion (low-cost batched 1-step denoise reusing KV cache)
  4) Optional Full-ODE Multi-Noise Dispersion (for offline ablation vs 1-step probe)
  5) Inter-Chunk Temporal Disagreement (0 ms extra): ||A_k[0:L] - A_{k-1}[H:H+L]||
  6) Compact VLM Visual Prefix Embedding (0 ms extra): camera-pooled image tokens from embed_prefix
- Provides KV-cache-reusing zero-shot Test-Time Recovery primitives (Consensus Medoid BoN,
  Smooth/Explore BoN, Safe-Anchor Retract).
"""

from __future__ import annotations

import dataclasses
import math
import time
from typing import Any

import numpy as np
import torch
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import (
    SmolVLAPolicy,
    make_att_2d_masks,
    pad_tensor,
)
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from transformers.cache_utils import DynamicCache


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Convert [x, y, z, w] quaternion to axis-angle (matches robosuite/LIBERO/LeRobot)."""
    quat = np.asarray(quat, dtype=np.float64).copy()
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = math.sqrt(max(0.0, 1.0 - quat[3] * quat[3]))
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    return ((quat[:3] * 2.0 * math.acos(quat[3])) / den).astype(np.float32)


def _clone_and_repeat_kv(past_key_values: DynamicCache, repeats: int) -> DynamicCache:
    """Build a fresh DynamicCache with batch dimension repeated, leaving the source cache untouched."""
    new_cache = DynamicCache()
    for layer_idx, layer in enumerate(past_key_values.layers):
        if getattr(layer, "keys", None) is not None and getattr(layer, "values", None) is not None:
            k = layer.keys.repeat(repeats, 1, 1, 1)
            v = layer.values.repeat(repeats, 1, 1, 1)
            new_cache.update(k, v, layer_idx)
    return new_cache


@dataclasses.dataclass
class InferResult:
    actions: np.ndarray  # (chunk_size, 7) unnormalized FP32
    signals: dict[str, float]
    vis_feat: np.ndarray  # (D,) float32 pooled visual token embedding
    timings_ms: dict[str, float]
    # Optional cached context for on-demand triggered BoN (only populated if keep_kv=True)
    kv_cache: Any = None
    prefix_pad_masks: Any = None
    main_x0_norm: Any = None  # (1, chunk_size, max_action_dim)


class SmolVLAProbeEngine:
    def __init__(
        self,
        model_path: str = "/root/autodl-tmp/vla_shared/models/smolvla_libero",
        device: str = "cuda",
    ) -> None:
        self.model_path = model_path
        self.device = torch.device(device)
        self.policy = SmolVLAPolicy.from_pretrained(model_path).to(self.device).eval()
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config,
            model_path,
            preprocessor_overrides={"device_processor": {"device": str(self.device)}},
        )
        self.action_dim = int(self.policy.config.action_feature.shape[0])
        self.chunk_size = int(self.policy.config.chunk_size)
        self.max_action_dim = int(self.policy.config.max_action_dim)
        self.num_steps = int(self.policy.config.num_steps)

    def _obs_to_batch(self, img_hwc: np.ndarray, wrist_hwc: np.ndarray, state_8: np.ndarray, prompt: str) -> dict[str, Any]:
        # Strictly align with LeRobot official LIBERO preprocessing: HWC uint8 [0,255] -> CHW float32 [0,1]
        img_t = torch.from_numpy(np.ascontiguousarray(img_hwc)).permute(2, 0, 1).float() / 255.0
        wrist_t = torch.from_numpy(np.ascontiguousarray(wrist_hwc)).permute(2, 0, 1).float() / 255.0
        state_t = torch.from_numpy(np.ascontiguousarray(state_8)).float()
        raw = {
            "observation.images.image": img_t,
            "observation.images.image2": wrist_t,
            "observation.state": state_t,
            "task": prompt,
        }
        return self.preprocess(raw)

    def _embed_prefix_and_vis_feat(
        self, images, img_masks, lang_tokens, lang_masks, state
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
        """Exact replica of VLAFlowMatching.embed_prefix that also returns pooled visual embeddings."""
        model = self.policy.model
        embs = []
        pad_masks = []
        att_masks = []
        cam_pooled: list[torch.Tensor] = []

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
            # Pooled per-camera visual feature BEFORE sqrt(d) scaling for clean cosine/Mahalanobis metrics
            cam_pooled.append(img_emb[0].float().mean(dim=0))

            img_emb_dim = img_emb.shape[-1]
            img_emb = img_emb * torch.tensor(img_emb_dim**0.5, dtype=img_emb.dtype, device=img_emb.device)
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

        lang_emb = model.vlm_with_expert.embed_language_tokens(lang_tokens)
        lang_emb = lang_emb * math.sqrt(lang_emb.shape[-1])
        embs.append(lang_emb)
        pad_masks.append(lang_masks)
        att_masks += [0] * lang_emb.shape[1]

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
            embs_t = pad_tensor(embs_t, model.prefix_length, pad_value=0)
            pad_masks_t = pad_tensor(pad_masks_t, model.prefix_length, pad_value=0)
            att_masks_t = pad_tensor(att_masks_t, model.prefix_length, pad_value=0)

        # Concatenate pooled embeddings of agentview + wrist cameras -> compact 1D vector
        vis_feat = torch.cat(cam_pooled, dim=0).detach().cpu().numpy().astype(np.float32)
        return embs_t, pad_masks_t, att_masks_t, vis_feat

    def _unnormalize_batch(self, actions_norm: torch.Tensor) -> np.ndarray:
        """Unnormalize (B, chunk_size, max_action_dim) -> numpy (B, chunk_size, action_dim) FP32."""
        sliced = actions_norm[:, :, : self.action_dim]
        out = []
        for i in range(sliced.shape[0]):
            out.append(self.postprocess(sliced[i]).detach().cpu().numpy().astype(np.float32))
        return np.stack(out, axis=0)

    def _dispersion_metrics(self, chunks_np: np.ndarray, horizon: int = 10, prefix: str = "vel1") -> dict[str, float]:
        """Compute multi-particle dispersion statistics over first `horizon` steps of (M, chunk, 7)."""
        sub = chunks_np[:, :horizon, :]  # (M, L, 7)
        # Per-dimension std across particles, averaged over horizon
        std_per_dim = np.std(sub, axis=0)  # (L, 7)
        pos_std = float(np.mean(std_per_dim[:, 0:3]))
        rot_std = float(np.mean(std_per_dim[:, 3:6]))
        grip_std = float(np.mean(std_per_dim[:, 6]))
        all_std = float(np.mean(std_per_dim))

        # Mean pairwise L2 distance across particles on position dims (scale-consistent geometric spread)
        m = sub.shape[0]
        flat_pos = sub[:, :, 0:3].reshape(m, -1)
        flat_all = sub.reshape(m, -1)
        diff_pos = flat_pos[:, None, :] - flat_pos[None, :, :]
        dist_pos = np.linalg.norm(diff_pos, axis=-1)
        diff_all = flat_all[:, None, :] - flat_all[None, :, :]
        dist_all = np.linalg.norm(diff_all, axis=-1)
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
        """Run exact vanilla B=1 denoising + low-cost KV-reusing uncertainty probes."""
        model = self.policy.model
        torch.cuda.synchronize()
        t_all0 = time.perf_counter()

        batch = self._obs_to_batch(img_hwc, wrist_hwc, state_8, prompt)
        images, img_masks = self.policy.prepare_images(batch)
        state = self.policy.prepare_state(batch)
        lang_tokens = batch[OBS_LANGUAGE_TOKENS]
        lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]

        # 1) Single VLM prefix prefill
        t_pre0 = time.perf_counter()
        prefix_embs, prefix_pad_masks, prefix_att_masks, vis_feat = self._embed_prefix_and_vis_feat(
            images, img_masks, lang_tokens, lang_masks, state
        )
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        _, past_key_values = model.vlm_with_expert.forward(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=model.config.use_cache,
        )
        torch.cuda.synchronize()
        vlm_prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

        # 2) Exact B=1 main trajectory denoising (bit-exact with vanilla SmolVLA)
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

        main_actions_np = self._unnormalize_batch(x_t)[0]  # (50, 7)
        x0_1step_main_np = self._unnormalize_batch(x0_1step_main)[0]  # (50, 7)
        torch.cuda.synchronize()
        main_denoise_ms = (time.perf_counter() - t_den0) * 1000.0

        signals: dict[str, float] = {}

        # Zero-cost Signal A: Flow Straightness / Curvature Deviation (1-step straight vs 10-step ODE)
        curv_diff = x0_1step_main_np[:replan_steps] - main_actions_np[:replan_steps]
        signals["curv_pos_l2"] = float(np.mean(np.linalg.norm(curv_diff[:, 0:3], axis=-1)))
        signals["curv_rot_l2"] = float(np.mean(np.linalg.norm(curv_diff[:, 3:6], axis=-1)))
        signals["curv_grip_l1"] = float(np.mean(np.abs(curv_diff[:, 6])))
        signals["curv_all_l2"] = float(np.mean(np.linalg.norm(curv_diff, axis=-1)))
        signals["ode_vel_accel"] = float(np.mean(v_diffs)) if v_diffs else 0.0
        signals["act_pos_mag"] = float(np.mean(np.linalg.norm(main_actions_np[:replan_steps, 0:3], axis=-1)))
        signals["act_grip_val"] = float(np.mean(main_actions_np[:replan_steps, 6]))

        # Zero-cost Signal B: Inter-Chunk Temporal Disagreement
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

        # Low-cost Signal C: Single-step Multi-Noise Velocity-Field Dispersion (reuses KV cache!)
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
            kv_probe = _clone_and_repeat_kv(past_key_values, n_probe)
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
            # Velocity-field raw norm dispersion at t=1.0
            v0_all = torch.cat([v0_main[:, :replan_steps, : self.action_dim], v0_probe[:, :replan_steps, : self.action_dim]], dim=0)
            signals["vel1_raw_v_std"] = float(v0_all.std(dim=0).mean().item())
            torch.cuda.synchronize()
            probe_vel1_ms = (time.perf_counter() - t_p1) * 1000.0

            if compute_ode_probe:
                t_po = time.perf_counter()
                x_p = noise_probe + dt * v0_probe
                for step in range(1, self.num_steps):
                    t_val = 1.0 + step * dt
                    t_tensor = torch.full((n_probe,), t_val, dtype=torch.float32, device=self.device)
                    v_p = model.denoise_step(
                        prefix_pad_masks=pad_probe,
                        past_key_values=kv_probe,
                        x_t=x_p,
                        timestep=t_tensor,
                    )
                    x_p = x_p + dt * v_p
                ode_all_np = np.concatenate(
                    [main_actions_np[None, :, :], self._unnormalize_batch(x_p)], axis=0
                )
                signals.update(self._dispersion_metrics(ode_all_np, horizon=replan_steps, prefix="ode"))
                torch.cuda.synchronize()
                probe_ode_ms = (time.perf_counter() - t_po) * 1000.0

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
        """Zero-shot Best-of-N action chunk synthesis reusing the already-computed VLM KV cache."""
        model = self.policy.model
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
        kv_rep = _clone_and_repeat_kv(kv_cache, n_extra)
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

        extra_np = self._unnormalize_batch(x_t)  # (n_extra, 50, 7)
        cands = np.concatenate([main_actions_np[None, :, :], extra_np], axis=0)  # (N, 50, 7)

        # Pairwise distance matrix on first `horizon` steps (weighted pos + rot + grip)
        sub = cands[:, :horizon, :].copy()
        w = np.array([1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5], dtype=np.float32)
        flat = (sub * w[None, None, :]).reshape(cands.shape[0], -1)
        dist_mat = np.linalg.norm(flat[:, None, :] - flat[None, :, :], axis=-1)
        mean_dist = dist_mat.mean(axis=1)

        if selection == "medoid":
            # Geometric consensus: candidate with smallest mean distance to all other candidates
            best_idx = int(np.argmin(mean_dist))
        elif selection == "mean":
            # Direct consensus average over top-50% closest candidates to medoid (trimmed mean)
            med_idx = int(np.argmin(mean_dist))
            order = np.argsort(dist_mat[med_idx])
            keep = order[: max(1, len(order) // 2)]
            chosen = np.mean(cands[keep], axis=0).astype(np.float32)
            # Keep crisp gripper sign from medoid
            chosen[:, 6] = cands[med_idx, :, 6]
            torch.cuda.synchronize()
            bon_ms = (time.perf_counter() - t0) * 1000.0
            return chosen, bon_ms, {"selected_idx": float(med_idx), "cand_spread": float(mean_dist.mean())}
        elif selection == "smooth_medoid" and prev_chunk is not None and prev_chunk.shape[0] >= 2 * replan_steps:
            overlap = min(horizon, prev_chunk.shape[0] - replan_steps)
            ref = (prev_chunk[replan_steps : replan_steps + overlap] * w[None, :]).reshape(-1)
            cur = (cands[:, :overlap, :] * w[None, None, :]).reshape(cands.shape[0], -1)
            prev_dist = np.linalg.norm(cur - ref[None, :], axis=-1)
            score = mean_dist / (mean_dist.mean() + 1e-6) + 0.5 * prev_dist / (prev_dist.mean() + 1e-6)
            best_idx = int(np.argmin(score))
        elif selection == "explore_alt":
            # Pick a high-consensus alternative distinct from candidate 0 (escape stalled mode)
            dist_from_main = dist_mat[0].copy()
            # Filter to candidates among the top-60% most central, then pick the farthest from candidate 0
            thresh = np.quantile(mean_dist, 0.65)
            eligible = np.where((mean_dist <= thresh) & (np.arange(len(mean_dist)) > 0))[0]
            if len(eligible) > 0:
                best_idx = int(eligible[np.argmax(dist_from_main[eligible])])
            else:
                best_idx = int(np.argmax(dist_from_main))
        else:
            best_idx = int(np.argmin(mean_dist))

        torch.cuda.synchronize()
        bon_ms = (time.perf_counter() - t0) * 1000.0
        return cands[best_idx].copy(), bon_ms, {
            "selected_idx": float(best_idx),
            "cand_spread": float(mean_dist.mean()),
            "changed_from_main": float(best_idx != 0),
        }
