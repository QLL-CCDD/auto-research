"""GeoAnchor-VTTA: Zero-Forgetting Viewpoint Test-Time Adaptation Server for SmolVLA.

Supported modes (--mode):
  - vanilla          : Standard SmolVLA (clean baseline)
  - wrist_only_vlm   : Masks agentview in VLM & Action Expert while preserving RoPE position_ids
  - cv_gate_flow     : Inference-time cross-view disagreement-gated flow blending (0 params)
  - pwpr_homog       : Precision-Weighted Projective Rectification (8-DoF Homography, frozen VLM)
                       with Source-Free canonical prototype from DISJOINT suite & ZF OOD Gate
  - pure_online_vtta : Zero-reference online TTA (NO prototype; uses only cross-view + temporal
                       flow consistency to adapt 8-DoF homography + lightweight token adapter)
  - geoanchor_vtta   : Full GeoAnchor-VTTA = PW-PR (8-DoF homography) + Cross-View & Temporal
                       flow self-supervised refinement (VisualTokenAdapter <0.03% params) +
                       height-aware cross-view gating + Zero-Forgetting OOD Gate & Anchor Reset
  - naive_tent_tta   : Unanchored online LN-TTA baseline (demonstrates catastrophic forgetting on
                       sequential shifted -> clean deployment)
"""

from __future__ import annotations

import dataclasses
import logging
import math
import pathlib
import sys
import time
from typing import Any, Literal

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tyro
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import (
    SmolVLAPolicy,
    make_att_2d_masks,
    pad_tensor,
)
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from openpi_client import base_policy as _base_policy

_VLA_CF_SERVING = pathlib.Path("/root/autodl-tmp/vla_shared/VLA-CF/openvla-oft-cf/serving")
if _VLA_CF_SERVING.exists() and str(_VLA_CF_SERVING) not in sys.path:
    sys.path.insert(0, str(_VLA_CF_SERVING))
from websocket_policy_server import WebsocketPolicyServer  # noqa: E402

_THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
from view_tta_modules import HomographyRectifier, VisualTokenAdapter  # noqa: E402
from asift_rectifier import ASIFTProjectiveRectifier  # noqa: E402
from asift_rectifier_v2 import ASIFTProjectiveRectifierV2  # noqa: E402
from asift_rectifier_v3 import ASIFTProjectiveRectifierV3  # noqa: E402


ModeType = Literal[
    "vanilla",
    "wrist_only_kv",
    "wrist_only_vlm",
    "ext_only_vlm",
    "cv_gate_flow",
    "pwpr_homog",
    "siglip_ransac_homog",
    "siglip_ransac_vtta",
    "asift_homog",
    "asift_vtta",
    "asift_v2_homog",
    "asift_v2_vtta",
    "asift_v3_homog",
    "asift_v3_vtta",
    "pure_online_vtta",
    "geoanchor_vtta",
    "naive_tent_tta",
]


@dataclasses.dataclass
class Args:
    model_path: str = "/root/autodl-tmp/vla_shared/models/smolvla_libero"
    mode: ModeType = "vanilla"
    proto_path: str = "/root/autodl-tmp/vla_shared/exp_d4_viewtta/results/canonical_proto_libero_object.pt"
    dense_anchor_path: str = "/root/autodl-tmp/vla_shared/exp_d4_viewtta/results/siglip_dense_anchor_task09.pt"
    # ASIFT-RootSIFT + Table-Focused USAC_MAGSAC LOTO reference images (1-shot from Task 09 & alt Task 00)
    asift_ref_primary: str = "/root/autodl-tmp/vla_shared/exp_d4_viewtta/samples/siglip_ransac_check/ref_task09_clean.png"
    asift_ref_alt: str = "/root/autodl-tmp/vla_shared/exp_d4_viewtta/samples/siglip_ransac_check/clean_before.png"
    asift_ood_disp_px: float = 5.5
    asift_y_min_px: int = 45
    asift_v2_static_extras: str = ""
    # SigLIP-MNN + RANSAC settings
    mnn_ood_disp_px: float = 4.0
    mnn_min_sim: float = 0.50
    mnn_passes: int = 2
    mnn_use_warm_reuse: bool = True

    # Zero-Forgetting OOD Gate threshold multiplier over calibration p95 (or explicit float > 0)
    ood_tau_override: float = -1.0
    ood_tau_mult: float = 1.25

    # PW-PR 8-DoF Homography optimization settings
    homog_cold_steps: int = 28
    homog_warm_steps: int = 6
    homog_lr: float = 0.06
    homog_reg: float = 0.004
    homog_coarse_frac: float = 0.35   # First 35% steps optimize affine/shift/scale/rot before full 8-DoF
    homog_multiframe_refresh: int = 0 # Optional lightweight refresh every N infers (0 = episode-start only)

    # Online Cross-View + Temporal Flow Refinement (for geoanchor_vtta / pure_online_vtta)
    use_token_adapter: bool = True
    adapter_rank: int = 16
    adapter_lr: float = 0.002
    adapter_steps_per_infer: int = 2
    adapter_reg: float = 0.10
    w_cv_loss: float = 0.15
    w_temp_loss: float = 0.50
    # Cross-view flow blending (mild near-table safety assist only when gripper is close to objects)
    cv_blend_max: float = 0.12
    cv_blend_tau: float = 0.28
    cv_blend_temp: float = 0.08
    eef_z_low_thresh: float = 0.98   # Height below which wrist view sees target clearly

    # Naive Tent baseline settings
    tent_lr: float = 5e-4
    tent_steps: int = 2

    replan_steps: int = 10
    seed: int = 7
    host: str = "0.0.0.0"
    port: int = 8400
    device: str = "cuda"


class SmolVLAViewTTAPolicy(_base_policy.BasePolicy):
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
        # Strictly freeze 100% of VLM, SigLIP, and Action Expert backbone weights
        for p in self.policy.parameters():
            p.requires_grad_(False)

        self.action_dim = int(self.policy.config.action_feature.shape[0])
        self.chunk_size = int(self.policy.config.chunk_size)
        self.max_action_dim = int(self.policy.config.max_action_dim)
        self.num_steps = int(self.policy.config.num_steps)
        self._rng = torch.Generator(device=self.device)
        self._rng.manual_seed(args.seed)

        # Load Source-Free Canonical Spatial Prototype (extracted from DISJOINT suite libero_object)
        self.mu_norm: torch.Tensor | None = None
        self.prec_w: torch.Tensor | None = None
        self.ood_tau: float = 0.12
        if args.mode in ("pwpr_homog", "geoanchor_vtta"):
            proto = torch.load(args.proto_path, map_location=self.device, weights_only=False)
            self.mu_norm = proto["mu_norm"].to(self.device).float()     # (64, 960)
            self.prec_w = proto["prec_w"].to(self.device).float()       # (64,)
            cal_p95 = float(proto.get("clean_loss_p95", 0.08))
            self.ood_tau = args.ood_tau_override if args.ood_tau_override > 0 else cal_p95 * args.ood_tau_mult
            logging.info(
                f"Loaded canonical proto from {args.proto_path} (source={proto.get('source_suite')}) "
                f"| cal_p95={cal_p95:.4f} | ood_tau={self.ood_tau:.4f}"
            )

        # Load 1-Shot Dense SigLIP Feature Anchor for MNN + RANSAC Homography (zero extra models!)
        self.dense_ref: torch.Tensor | None = None
        self.dense_ref_alt: torch.Tensor | None = None
        self._H_cur: np.ndarray = np.eye(3, dtype=np.float64)
        self._ep_mnn_disp: float = 0.0
        self._ep_mnn_inliers: int = 0
        if args.mode in ("siglip_ransac_homog", "siglip_ransac_vtta"):
            anc = torch.load(args.dense_anchor_path, map_location=self.device, weights_only=False)
            self.dense_ref = anc["feat_ref_dense"].to(self.device).float()
            if "feat_ref_dense_alt" in anc:
                self.dense_ref_alt = anc["feat_ref_dense_alt"].to(self.device).float()
            logging.info(
                f"Loaded dense SigLIP anchor {tuple(self.dense_ref.shape)} from {args.dense_anchor_path} "
                f"(source={anc.get('source')}, has_alt={self.dense_ref_alt is not None})"
            )

        # Load ASIFT-RootSIFT + Table-Focused USAC_MAGSAC Rectifier (zero extra neural weights!)
        self.asift_rect: ASIFTProjectiveRectifier | ASIFTProjectiveRectifierV2 | ASIFTProjectiveRectifierV3 | None = None
        self._ep_asift_telem: dict[str, float] = {}
        if args.mode in ("asift_homog", "asift_vtta"):
            self.asift_rect = ASIFTProjectiveRectifier(
                ref_primary_img_path=args.asift_ref_primary,
                ref_alt_img_path=args.asift_ref_alt,
                ood_disp_thresh=args.asift_ood_disp_px,
                y_min_px=args.asift_y_min_px,
                use_warm_reuse=True,
            )
            logging.info(
                f"Initialized ASIFTProjectiveRectifier (ref_kps={len(self.asift_rect.pts_ref)}, "
                f"alt_kps={len(self.asift_rect.pts_ref_alt) if self.asift_rect.pts_ref_alt is not None else 0}, "
                f"ood_thresh={args.asift_ood_disp_px}px)"
            )
        elif args.mode in ("asift_v2_homog", "asift_v2_vtta"):
            extra_paths = [p.strip() for p in args.asift_v2_static_extras.split(",") if p.strip()]
            self.asift_rect = ASIFTProjectiveRectifierV2(
                ref_primary_img_path=args.asift_ref_primary,
                ref_alt_img_path=args.asift_ref_alt,
                ref_static_extra_paths=extra_paths or None,
                ood_disp_thresh=args.asift_ood_disp_px,
                y_min_px=args.asift_y_min_px,
                use_warm_reuse=True,
            )
            logging.info(
                f"Initialized ASIFTProjectiveRectifierV2 (ref_kps={len(self.asift_rect.pts_ref)}, "
                f"alt_kps={len(self.asift_rect.pts_ref_alt) if self.asift_rect.pts_ref_alt is not None else 0}, "
                f"ood_thresh={args.asift_ood_disp_px}px, static_extras={len(extra_paths)})"
            )
        elif args.mode in ("asift_v3_homog", "asift_v3_vtta"):
            extra_paths = [p.strip() for p in args.asift_v2_static_extras.split(",") if p.strip()]
            self.asift_rect = ASIFTProjectiveRectifierV3(
                ref_primary_img_path=args.asift_ref_primary,
                ref_alt_img_path=args.asift_ref_alt,
                ref_static_extra_paths=extra_paths or None,
                ood_disp_thresh=args.asift_ood_disp_px,
                y_min_px=args.asift_y_min_px,
                use_warm_reuse=True,
            )
            logging.info(
                f"Initialized ASIFTProjectiveRectifierV3 (ref_kps={len(self.asift_rect.pts_ref)}, "
                f"alt_kps={len(self.asift_rect.pts_ref_alt) if self.asift_rect.pts_ref_alt is not None else 0}, "
                f"ood_thresh={args.asift_ood_disp_px}px, static_extras={len(extra_paths)})"
            )

        # Lightweight TTA modules (strictly identity-initialized)
        self.rectifier = HomographyRectifier().to(self.device)
        self.token_adapter = VisualTokenAdapter(
            num_tokens=64, dim=960, rank=args.adapter_rank, use_spatial_warp=False
        ).to(self.device)
        self._adapter_opt = torch.optim.Adam(self.token_adapter.parameters(), lr=args.adapter_lr)
        self._online_homog_opt = torch.optim.Adam(self.rectifier.parameters(), lr=0.015)

        # Naive Tent baseline (unfreezes LayerNorm parameters in Action Expert + VLM — intentionally forgets!)
        self._tent_params: list[nn.Parameter] = []
        self._tent_opt: torch.optim.Optimizer | None = None
        if args.mode == "naive_tent_tta":
            for name, m in self.policy.model.named_modules():
                if isinstance(m, (nn.LayerNorm,)):
                    for p in m.parameters():
                        p.requires_grad_(True)
                        self._tent_params.append(p)
                elif "norm" in name.lower() and hasattr(m, "weight") and isinstance(m.weight, nn.Parameter):
                    m.weight.requires_grad_(True)
                    self._tent_params.append(m.weight)
            self._tent_opt = torch.optim.Adam(self._tent_params, lr=args.tent_lr)
            logging.info(f"Naive Tent TTA unfroze {sum(p.numel() for p in self._tent_params)} norm parameters.")

        # Episode & streaming state
        self._prev_chunk_norm: torch.Tensor | None = None
        self._prev_chunk_unnorm: torch.Tensor | None = None
        self._ep_is_shifted: bool = False
        self._ep_pwa_raw: float = 0.0
        self._ep_pwa_after: float = 0.0
        self._shift_ema: float = 0.0
        self._call_count = 0
        self._total_infer_ms = 0.0

        total_backbone = sum(p.numel() for p in self.policy.parameters())
        tta_params = (8 if args.mode in ("pwpr_homog", "siglip_ransac_homog", "siglip_ransac_vtta", "asift_homog", "asift_vtta", "asift_v2_homog", "asift_v2_vtta", "asift_v3_homog", "asift_v3_vtta", "pure_online_vtta", "geoanchor_vtta") else 0) + (
            self.token_adapter.param_count() if (args.mode in ("siglip_ransac_vtta", "asift_vtta", "asift_v2_vtta", "asift_v3_vtta", "pure_online_vtta", "geoanchor_vtta") and args.use_token_adapter) else 0
        )
        self._metadata = {
            "model_path": args.model_path,
            "mode": args.mode,
            "ood_tau": self.ood_tau,
            "backbone_params": total_backbone,
            "tta_params": tta_params,
            "tta_param_pct": 100.0 * tta_params / max(1, total_backbone),
            "use_token_adapter": args.use_token_adapter,
            "homog_cold_steps": args.homog_cold_steps,
            "cv_blend_max": args.cv_blend_max,
        }
        logging.info(
            f"Initialized mode={args.mode} | backbone={total_backbone/1e6:.1f}M | "
            f"TTA_params={tta_params} ({self._metadata['tta_param_pct']:.4f}%)"
        )

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    def _obs_to_lerobot_batch(self, obs: dict[str, Any]) -> dict[str, Any]:
        img = np.array(obs["observation/image"], dtype=np.uint8, copy=True)
        wrist = np.array(obs["observation/wrist_image"], dtype=np.uint8, copy=True)
        state = np.array(obs["observation/state"], dtype=np.float32, copy=True).reshape(-1)
        prompt = str(obs.get("prompt", ""))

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

    @torch.no_grad()
    def _extract_dense_siglip(self, img_hwc_uint8: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(np.array(img_hwc_uint8, dtype=np.uint8, copy=True)).permute(2, 0, 1).unsqueeze(0).float().to(self.device) / 255.0
        t = F.interpolate(t, size=(512, 512), mode="bilinear", align_corners=False) * 2.0 - 1.0
        vlm = self.policy.model.vlm_with_expert.get_vlm_model()
        hs = vlm.vision_model(pixel_values=t.to(dtype=vlm.vision_model.dtype)).last_hidden_state.float().squeeze(0)
        return F.normalize(hs, dim=-1)

    def _mnn_ransac_step(self, feat_cur: torch.Tensor, feat_ref: torch.Tensor, img_size: int, thresh_px: float):
        N = feat_cur.shape[0]
        G = int(round(N ** 0.5))
        sim = feat_cur @ feat_ref.T
        best_ref = sim.argmax(dim=1)
        best_cur = sim.argmax(dim=0)
        max_sim = sim.max(dim=1).values
        idx = torch.arange(N, device=sim.device)
        is_mnn = (best_cur[best_ref] == idx) & (max_sim >= self.args.mnn_min_sim)
        cur_ids = idx[is_mnn].cpu().numpy()
        ref_ids = best_ref[is_mnn].cpu().numpy()
        if len(cur_ids) < 8:
            return None, 0, 0.0
        cell = img_size / float(G)
        cur_pts = np.stack([(cur_ids % G + 0.5) * cell, (cur_ids // G + 0.5) * cell], axis=1).astype(np.float32)
        ref_pts = np.stack([(ref_ids % G + 0.5) * cell, (ref_ids // G + 0.5) * cell], axis=1).astype(np.float32)
        disp = np.linalg.norm(cur_pts - ref_pts, axis=1)
        H, mask = cv2.findHomography(cur_pts, ref_pts, cv2.RANSAC, ransacReprojThreshold=thresh_px, maxIters=2000)
        inliers = int(mask.sum()) if mask is not None else 0
        inlier_disp = float(np.median(disp[mask.ravel() > 0])) if (mask is not None and inliers > 0) else float(np.median(disp))
        return H, inliers, inlier_disp

    def _estimate_siglip_homography(self, img_hwc_uint8: np.ndarray, prompt: str) -> tuple[bool, float, int, float]:
        """Zero-Forgetting 2-Pass Iterative SigLIP-MNN + RANSAC Projective Rectification."""
        t0 = time.monotonic()
        # Strict Leave-One-Task-Out: when evaluating Task 09 ("on the wooden cabinet"), use alt anchor from Task 00!
        use_alt = (self.dense_ref_alt is not None) and ("on the wooden cabinet" in prompt.lower())
        feat_ref = self.dense_ref_alt if use_alt else self.dense_ref
        assert feat_ref is not None
        img_size = img_hwc_uint8.shape[0]

        # Pass 0 on raw image -> Zero-Forgetting OOD Geometric Gate!
        feat_raw = self._extract_dense_siglip(img_hwc_uint8)
        H0, inl0, disp0 = self._mnn_ransac_step(feat_raw, feat_ref, img_size, thresh_px=14.0)
        if disp0 <= self.args.mnn_ood_disp_px or inl0 < 10 or H0 is None:
            # Clean camera detected (or insufficient match) -> strict identity, 0.0% forgetting!
            self._H_cur = np.eye(3, dtype=np.float64)
            return False, disp0, inl0, (time.monotonic() - t0) * 1000.0

        # Warm-start check: if previous H already rectifies this frame within threshold, reuse instantly!
        if self.args.mnn_use_warm_reuse and (not np.allclose(self._H_cur, np.eye(3), atol=1e-4)):
            warped_prev = cv2.warpPerspective(
                img_hwc_uint8, self._H_cur, (img_size, img_size),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
            )
            feat_w = self._extract_dense_siglip(warped_prev)
            _, inl_w, disp_w = self._mnn_ransac_step(feat_w, feat_ref, img_size, thresh_px=10.0)
            if inl_w >= 12 and disp_w <= max(self.args.mnn_ood_disp_px + 2.0, 0.35 * disp0):
                return True, disp0, inl_w, (time.monotonic() - t0) * 1000.0

        # Cold 2-pass iterative RANSAC homography estimation
        H_total = np.eye(3, dtype=np.float64)
        det0 = abs(float(np.linalg.det(H0[:2, :2])))
        if 0.25 <= det0 <= 4.0:
            H_total = H0
        else:
            self._H_cur = np.eye(3, dtype=np.float64)
            return False, disp0, inl0, (time.monotonic() - t0) * 1000.0

        for p in range(1, self.args.mnn_passes):
            warped = cv2.warpPerspective(
                img_hwc_uint8, H_total, (img_size, img_size),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
            )
            feat_w = self._extract_dense_siglip(warped)
            H_step, inl_s, _ = self._mnn_ransac_step(feat_w, feat_ref, img_size, thresh_px=8.0)
            if H_step is None or inl_s < 10:
                break
            H_cand = H_step @ H_total
            det_c = abs(float(np.linalg.det(H_cand[:2, :2])))
            if 0.25 <= det_c <= 4.0:
                H_total = H_cand

        self._H_cur = H_total
        return True, disp0, inl0, (time.monotonic() - t0) * 1000.0

    def _pwa_loss_from_img512(self, img_512: torch.Tensor) -> torch.Tensor:
        """Compute Precision-Weighted Spatial Prototype loss on (1, 3, 512, 512) image."""
        tok = self.policy.model.vlm_with_expert.embed_image(img_512).float().squeeze(0)  # (64, 960)
        tok_n = F.normalize(tok, dim=-1)
        cos = (tok_n * self.mu_norm).sum(dim=-1)  # (64,)
        return ((1.0 - cos) * self.prec_w).sum()

    def _optimize_homography_pwpr(self, ext_img_512: torch.Tensor) -> tuple[bool, float, float, float]:
        """Run Zero-Forgetting OOD Gate + Coarse-to-Fine 8-DoF Homography Rectification."""
        t0 = time.monotonic()
        with torch.no_grad():
            raw_loss = float(self._pwa_loss_from_img512(ext_img_512).item())

        # Zero-Forgetting OOD Gate: if clean view, reset strictly to identity (0.0% degradation!)
        if raw_loss <= self.ood_tau:
            self.rectifier.reset_identity()
            self.token_adapter.reset_identity()
            return False, raw_loss, raw_loss, (time.monotonic() - t0) * 1000.0

        # Shifted view detected! Check whether previous episode's theta is a good warm start
        with torch.no_grad():
            warm_loss = float(self._pwa_loss_from_img512(self.rectifier(ext_img_512)).item())

        if warm_loss < 0.85 * raw_loss and float(self.rectifier.theta.abs().max().item()) > 1e-4:
            # Same shifted camera continuing -> fast warm refinement
            n_steps = self.args.homog_warm_steps
            coarse_steps = 0
            lr = self.args.homog_lr * 0.5
        else:
            # New shifted camera -> cold start with coarse-to-fine optimization
            self.rectifier.reset_identity()
            self.token_adapter.reset_identity()
            n_steps = self.args.homog_cold_steps
            coarse_steps = int(round(n_steps * self.args.homog_coarse_frac))
            lr = self.args.homog_lr

        best_theta = self.rectifier.theta.detach().clone()
        best_loss = min(raw_loss, warm_loss)

        opt = torch.optim.Adam([self.rectifier.theta], lr=lr)
        with torch.enable_grad():
            for step in range(n_steps):
                opt.zero_grad(set_to_none=True)
                warped = self.rectifier(ext_img_512)
                loss_pwa = self._pwa_loss_from_img512(warped)
                loss = loss_pwa + self.args.homog_reg * self.rectifier.reg_loss()
                loss.backward()
                if step < coarse_steps and self.rectifier.theta.grad is not None:
                    # Coarse phase: suppress shear & projective distortion (indices 5, 6, 7) first
                    self.rectifier.theta.grad[5:8].mul_(0.1)
                opt.step()
                cur_val = float(loss_pwa.item())
                if cur_val < best_loss:
                    best_loss = cur_val
                    best_theta = self.rectifier.theta.detach().clone()

        # Safety rollback: never accept a warp worse than identity
        if best_loss < raw_loss:
            with torch.no_grad():
                self.rectifier.theta.copy_(best_theta)
        else:
            self.rectifier.reset_identity()
            best_loss = raw_loss

        return True, raw_loss, best_loss, (time.monotonic() - t0) * 1000.0

    def _compute_prefix_from_embs(
        self,
        ext_emb: torch.Tensor,
        wrist_emb: torch.Tensor,
        img_masks: list[torch.Tensor],
        lang_tokens: torch.Tensor,
        lang_masks: torch.Tensor,
        state: torch.Tensor,
    ):
        model = self.policy.model
        embs = []
        pad_masks = []
        att_masks = []
        img_spans: list[tuple[int, int]] = []
        cursor = 0
        scale = math.sqrt(ext_emb.shape[-1])

        for raw_emb, img_mask in zip([ext_emb, wrist_emb], img_masks, strict=False):
            span_start = cursor
            e = raw_emb * scale
            bsize, n_tok = e.shape[:2]
            embs.append(e)
            pad_masks.append(img_mask[:, None].expand(bsize, n_tok))
            att_masks += [0] * n_tok
            cursor += n_tok
            img_spans.append((span_start, cursor))

        lang_start = cursor
        lang_emb = model.vlm_with_expert.embed_language_tokens(lang_tokens) * math.sqrt(ext_emb.shape[-1])
        embs.append(lang_emb)
        pad_masks.append(lang_masks)
        att_masks += [0] * lang_emb.shape[1]
        cursor += lang_emb.shape[1]
        lang_end = cursor

        state_emb = model.state_proj(state)
        state_emb = state_emb[:, None, :] if state_emb.ndim == 2 else state_emb
        bsize = state_emb.shape[0]
        device = state_emb.device
        embs.append(state_emb)
        pad_masks.append(torch.ones(bsize, state_emb.shape[1], dtype=torch.bool, device=device))
        att_masks += [1] * state_emb.shape[1]

        embs_t = torch.cat(embs, dim=1)
        pad_masks_t = torch.cat(pad_masks, dim=1)
        att_masks_t = torch.tensor(att_masks, dtype=torch.bool, device=device)[None, :].expand(bsize, -1)

        if model.prefix_length > 0 and pad_masks_t.shape[1] < model.prefix_length:
            embs_t = pad_tensor(embs_t, model.prefix_length, pad_value=0)
            pad_masks_t = pad_tensor(pad_masks_t, model.prefix_length, pad_value=0)
            att_masks_t = pad_tensor(att_masks_t, model.prefix_length, pad_value=0)

        return embs_t, pad_masks_t, att_masks_t, img_spans, (lang_start, lang_end)

    def _prefill_kv(
        self,
        prefix_embs: torch.Tensor,
        prefix_pad_masks: torch.Tensor,
        prefix_att_masks: torch.Tensor,
        position_ids_override: torch.Tensor | None = None,
    ):
        model = self.policy.model
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = (
            position_ids_override if position_ids_override is not None else (torch.cumsum(prefix_pad_masks, dim=1) - 1)
        )
        _, past_key_values = model.vlm_with_expert.forward(
            attention_mask=prefix_att_2d_masks,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=model.config.use_cache,
        )
        return past_key_values

    def _denoise_full(self, pad_mask: torch.Tensor, kv_cache, noise: torch.Tensor) -> torch.Tensor:
        model = self.policy.model
        dt = -1.0 / self.num_steps
        x_t = noise.clone()
        for step in range(self.num_steps):
            t_val = 1.0 + step * dt
            t_tensor = torch.tensor(t_val, dtype=torch.float32, device=self.device).expand(1)
            v_t = model.denoise_step(prefix_pad_masks=pad_mask, past_key_values=kv_cache, x_t=x_t, timestep=t_tensor)
            x_t = x_t + dt * v_t
        return x_t

    def _sample_noise(self, bsize: int = 1) -> torch.Tensor:
        return torch.randn(
            (bsize, self.chunk_size, self.max_action_dim),
            generator=self._rng,
            device=self.device,
            dtype=torch.float32,
        )

    @staticmethod
    def _vel_conflict(v1: torch.Tensor, v2: torch.Tensor, horizon: int = 10) -> tuple[float, float]:
        a = v1[:, :horizon, 0:3].reshape(-1)
        b = v2[:, :horizon, 0:3].reshape(-1)
        cos = F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0), eps=1e-6).item()
        return 0.5 * (1.0 - cos), float(torch.linalg.norm(a - b).item())

    def _run_token_adapter_step(
        self,
        ext_emb_base: torch.Tensor,
        wrist_emb: torch.Tensor,
        img_masks: list[torch.Tensor],
        lang_tokens: torch.Tensor,
        lang_masks: torch.Tensor,
        state: torch.Tensor,
        v_wrist_ref: torch.Tensor,
        noise: torch.Tensor,
        eef_z: float,
    ) -> float:
        """Ultra-fast (<25ms) self-supervised refinement of VisualTokenAdapter (<0.03% params)
        using cross-view wrist flow anchoring + temporal chunk overlap flow matching!
        """
        model = self.policy.model
        # Height-aware wrist confidence: wrist camera only sees target clearly when arm is near table (eef_z < 0.98)
        cv_weight = self.args.w_cv_loss if eef_z < self.args.eef_z_low_thresh else 0.0

        r = self.args.replan_steps
        has_temp = (self._prev_chunk_norm is not None) and (self.chunk_size > r + 4)
        if (cv_weight <= 0.0) and (not has_temp):
            return 0.0
        if has_temp:
            ov_len = min(12, self.chunk_size - r)
            # Construct flow-matching midpoint x_t = (1-t)*a_prev + t*noise, target v = noise - a_prev
            a_target = torch.zeros_like(noise)
            a_target[:, :ov_len, : self.action_dim] = self._prev_chunk_norm[:, r : r + ov_len, : self.action_dim]
            t_mid = 0.5
            x_mid = (1.0 - t_mid) * a_target + t_mid * noise
            v_temp_target = (noise - a_target)[:, :ov_len, : self.action_dim].detach()
            t_mid_tensor = torch.tensor(t_mid, dtype=torch.float32, device=self.device).expand(1)

        t_hi = torch.tensor(1.0, dtype=torch.float32, device=self.device).expand(1)
        last_loss = 0.0

        with torch.enable_grad():
            for _ in range(self.args.adapter_steps_per_infer):
                self._adapter_opt.zero_grad(set_to_none=True)
                ext_adapted = self.token_adapter(ext_emb_base)
                prefix_embs, pad_full, att_masks, _, _ = self._compute_prefix_from_embs(
                    ext_adapted, wrist_emb, img_masks, lang_tokens, lang_masks, state
                )

                loss = self.args.adapter_reg * self.token_adapter.reg_loss()
                if cv_weight > 0.0:
                    kv_cv = self._prefill_kv(prefix_embs, pad_full, att_masks)
                    v_full_hi = model.denoise_step(
                        prefix_pad_masks=pad_full, past_key_values=kv_cv, x_t=noise, timestep=t_hi
                    )
                    # Cosine + damped L2 alignment on early translational velocity with wrist anchor
                    vf = v_full_hi[:, :10, 0:3].reshape(1, -1)
                    vw = v_wrist_ref[:, :10, 0:3].reshape(1, -1).detach()
                    loss_cv = (1.0 - F.cosine_similarity(vf, vw, eps=1e-6).mean()) + 0.1 * F.mse_loss(vf, vw)
                    loss = loss + cv_weight * loss_cv

                if has_temp and self.args.w_temp_loss > 0.0:
                    kv_tmp = self._prefill_kv(prefix_embs, pad_full, att_masks)
                    v_pred_mid = model.denoise_step(
                        prefix_pad_masks=pad_full, past_key_values=kv_tmp, x_t=x_mid, timestep=t_mid_tensor
                    )
                    loss_temp = F.mse_loss(v_pred_mid[:, :ov_len, : self.action_dim], v_temp_target)
                    loss = loss + self.args.w_temp_loss * loss_temp

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.token_adapter.parameters(), max_norm=1.0)
                self._adapter_opt.step()
                last_loss = float(loss.item())

        return last_loss

    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        t0 = time.monotonic()
        mode = self.args.mode
        model = self.policy.model
        ep_start = bool(obs.get("episode_start", False))
        infer_idx = int(obs.get("infer_idx", 0))
        eef_z = float(np.asarray(obs["observation/state"], dtype=np.float32).reshape(-1)[2])

        if ep_start:
            self._prev_chunk_norm = None
            self._prev_chunk_unnorm = None
            self._shift_ema = 0.0
            if mode == "pure_online_vtta":
                self.rectifier.reset_identity()
                self.token_adapter.reset_identity()

        noise = self._sample_noise(bsize=1)
        batch = self._obs_to_lerobot_batch(obs)
        images, img_masks = self.policy.prepare_images(batch)
        state = self.policy.prepare_state(batch)
        lang_tokens = batch[OBS_LANGUAGE_TOKENS]
        lang_masks = batch[OBS_LANGUAGE_ATTENTION_MASK]

        telemetry: dict[str, float] = {}

        if mode == "vanilla":
            with torch.no_grad():
                actions = model.sample_actions(images, img_masks, lang_tokens, lang_masks, state, noise=noise)

        elif mode in ("wrist_only_kv", "wrist_only_vlm", "ext_only_vlm", "cv_gate_flow"):
            with torch.no_grad():
                ext_emb = model.vlm_with_expert.embed_image(images[0])
                wrist_emb = model.vlm_with_expert.embed_image(images[1])
                prefix_embs, pad_full, att_masks, img_spans, _ = self._compute_prefix_from_embs(
                    ext_emb, wrist_emb, img_masks, lang_tokens, lang_masks, state
                )
                ext_s, ext_e = img_spans[0]
                wrist_s, wrist_e = img_spans[1]
                pos_ids_full = torch.cumsum(pad_full, dim=1) - 1

                pad_wrist = pad_full.clone()
                pad_wrist[:, ext_s:ext_e] = False
                pad_ext = pad_full.clone()
                pad_ext[:, wrist_s:wrist_e] = False

                if mode == "wrist_only_kv":
                    kv_full = self._prefill_kv(prefix_embs, pad_full, att_masks)
                    actions = self._denoise_full(pad_wrist, kv_full, noise)
                elif mode == "wrist_only_vlm":
                    kv_wrist = self._prefill_kv(prefix_embs, pad_wrist, att_masks, position_ids_override=pos_ids_full)
                    actions = self._denoise_full(pad_wrist, kv_wrist, noise)
                elif mode == "ext_only_vlm":
                    kv_ext = self._prefill_kv(prefix_embs, pad_ext, att_masks, position_ids_override=pos_ids_full)
                    actions = self._denoise_full(pad_ext, kv_ext, noise)
                else:
                    kv_full = self._prefill_kv(prefix_embs, pad_full, att_masks)
                    kv_wrist = self._prefill_kv(prefix_embs, pad_wrist, att_masks, position_ids_override=pos_ids_full)
                    dt = -1.0 / self.num_steps
                    x_t = noise.clone()
                    alpha_sum = 0.0
                    for step in range(self.num_steps):
                        t_val = 1.0 + step * dt
                        t_tensor = torch.tensor(t_val, dtype=torch.float32, device=self.device).expand(1)
                        v_full = model.denoise_step(prefix_pad_masks=pad_full, past_key_values=kv_full, x_t=x_t, timestep=t_tensor)
                        v_wrist = model.denoise_step(prefix_pad_masks=pad_wrist, past_key_values=kv_wrist, x_t=x_t, timestep=t_tensor)
                        c_fw, _ = self._vel_conflict(v_full, v_wrist)
                        if step == 0:
                            self._shift_ema = c_fw if ep_start else (0.7 * self._shift_ema + 0.3 * c_fw)
                        z = (self._shift_ema - self.args.cv_blend_tau) / max(1e-4, self.args.cv_blend_temp)
                        alpha = self.args.cv_blend_max / (1.0 + math.exp(-max(-20.0, min(20.0, z))))
                        if eef_z > self.args.eef_z_low_thresh:
                            alpha *= 0.25
                        x_t = x_t + dt * ((1.0 - alpha) * v_full + alpha * v_wrist)
                        alpha_sum += alpha
                    actions = x_t
                    telemetry["gate_alpha"] = alpha_sum / self.num_steps

        elif mode in ("asift_homog", "asift_vtta", "asift_v2_homog", "asift_v2_vtta", "asift_v3_homog", "asift_v3_vtta"):
            # Zero-Forgetting ASIFT-RootSIFT + Table-Plane USAC_MAGSAC 2-Pass Rectification
            # (+ optional <0.03% VisualTokenAdapter & height-aware near-table cross-view refinement)
            assert self.asift_rect is not None
            raw_img = np.asarray(obs["observation/image"], dtype=np.uint8)
            prompt_str = str(obs.get("prompt", ""))
            if ep_start:
                is_shifted, st = self.asift_rect.estimate_on_episode_start(raw_img, prompt_str)
                self._ep_is_shifted = is_shifted
                self._ep_asift_telem = {k: float(v) for k, v in st.items()}
                telemetry.update(self._ep_asift_telem)
                if mode in ("asift_vtta", "asift_v2_vtta", "asift_v3_vtta"):
                    self.token_adapter.reset_identity()
                    self._adapter_opt = torch.optim.Adam(self.token_adapter.parameters(), lr=self.args.adapter_lr)

            telemetry["is_shifted"] = 1.0 if self._ep_is_shifted else 0.0
            for _tk in (
                "asift_disp_px",
                "asift_res_px",
                "asift_tier",
                "asift_warm_hold",
                "asift_valid_px",
                "asift_tbl_valid",
                "asift_arm_valid",
                "asift_damped",
            ):
                if _tk in self._ep_asift_telem:
                    telemetry[_tk] = self._ep_asift_telem[_tk]

            if not self._ep_is_shifted:
                # Exact Zero-Forgetting path on clean view: bit-identical to vanilla SmolVLA!
                with torch.no_grad():
                    actions = model.sample_actions(images, img_masks, lang_tokens, lang_masks, state, noise=noise)
            else:
                rect_img = self.asift_rect.warp(raw_img)
                obs_rect = dict(obs)
                obs_rect["observation/image"] = rect_img
                batch_r = self._obs_to_lerobot_batch(obs_rect)
                images_r, img_masks_r = self.policy.prepare_images(batch_r)

                if mode in ("asift_homog", "asift_v2_homog", "asift_v3_homog"):
                    with torch.no_grad():
                        actions = model.sample_actions(images_r, img_masks_r, lang_tokens, lang_masks, state, noise=noise)
                else:
                    # asift_vtta: eliminate 3D off-plane parallax via <0.03% VisualTokenAdapter + near-table wrist anchor
                    with torch.no_grad():
                        ext_emb_base = model.vlm_with_expert.embed_image(images_r[0])
                        wrist_emb = model.vlm_with_expert.embed_image(images_r[1])
                        prefix_tmp, pad_full, att_masks, img_spans, _ = self._compute_prefix_from_embs(
                            ext_emb_base, wrist_emb, img_masks_r, lang_tokens, lang_masks, state
                        )
                        ext_s, ext_e = img_spans[0]
                        pos_ids_full = torch.cumsum(pad_full, dim=1) - 1
                        pad_wrist = pad_full.clone()
                        pad_wrist[:, ext_s:ext_e] = False
                        kv_wrist = self._prefill_kv(prefix_tmp, pad_wrist, att_masks, position_ids_override=pos_ids_full)
                        t_hi = torch.tensor(1.0, dtype=torch.float32, device=self.device).expand(1)
                        v_wrist_hi = model.denoise_step(
                            prefix_pad_masks=pad_wrist, past_key_values=kv_wrist, x_t=noise, timestep=t_hi
                        )

                    if self.args.use_token_adapter and self.args.adapter_steps_per_infer > 0:
                        tta_loss = self._run_token_adapter_step(
                            ext_emb_base, wrist_emb, img_masks_r, lang_tokens, lang_masks, state, v_wrist_hi, noise, eef_z
                        )
                        telemetry["adapter_loss"] = tta_loss

                    with torch.no_grad():
                        ext_emb_final = self.token_adapter(ext_emb_base) if self.args.use_token_adapter else ext_emb_base
                        prefix_embs, pad_full, att_masks, _, _ = self._compute_prefix_from_embs(
                            ext_emb_final, wrist_emb, img_masks_r, lang_tokens, lang_masks, state
                        )
                        kv_full = self._prefill_kv(prefix_embs, pad_full, att_masks)
                        if self.args.cv_blend_max <= 1e-6:
                            actions = self._denoise_full(pad_full, kv_full, noise)
                        else:
                            dt = -1.0 / self.num_steps
                            x_t = noise.clone()
                            alpha_sum = 0.0
                            for step in range(self.num_steps):
                                t_val = 1.0 + step * dt
                                t_tensor = torch.tensor(t_val, dtype=torch.float32, device=self.device).expand(1)
                                v_full = model.denoise_step(
                                    prefix_pad_masks=pad_full, past_key_values=kv_full, x_t=x_t, timestep=t_tensor
                                )
                                if eef_z < self.args.eef_z_low_thresh:
                                    v_wrist = model.denoise_step(
                                        prefix_pad_masks=pad_wrist, past_key_values=kv_wrist, x_t=x_t, timestep=t_tensor
                                    )
                                    c_fw, _ = self._vel_conflict(v_full, v_wrist)
                                    z = (c_fw - self.args.cv_blend_tau) / max(1e-4, self.args.cv_blend_temp)
                                    alpha = self.args.cv_blend_max / (1.0 + math.exp(-max(-20.0, min(20.0, z))))
                                    v_t = (1.0 - alpha) * v_full + alpha * v_wrist
                                    alpha_sum += alpha
                                else:
                                    v_t = v_full
                                x_t = x_t + dt * v_t
                            actions = x_t
                            telemetry["cv_blend_alpha"] = alpha_sum / self.num_steps

        elif mode in ("siglip_ransac_homog", "siglip_ransac_vtta"):
            # Zero-Forgetting 2-Pass Iterative SigLIP-MNN + RANSAC Homography (+ optional Token Adapter & CV Flow)
            raw_img = np.asarray(obs["observation/image"], dtype=np.uint8)
            prompt_str = str(obs.get("prompt", ""))
            if ep_start:
                is_shifted, disp0, inl0, est_ms = self._estimate_siglip_homography(raw_img, prompt_str)
                self._ep_is_shifted = is_shifted
                self._ep_mnn_disp = disp0
                self._ep_mnn_inliers = inl0
                telemetry["mnn_est_ms"] = est_ms
                if mode == "siglip_ransac_vtta":
                    self.token_adapter.reset_identity()
                    self._adapter_opt = torch.optim.Adam(self.token_adapter.parameters(), lr=self.args.adapter_lr)

            telemetry["is_shifted"] = 1.0 if self._ep_is_shifted else 0.0
            telemetry["mnn_disp_px"] = self._ep_mnn_disp
            telemetry["mnn_inliers"] = float(self._ep_mnn_inliers)

            if not self._ep_is_shifted:
                # Exact Zero-Forgetting path on clean view: bit-identical to vanilla SmolVLA!
                with torch.no_grad():
                    actions = model.sample_actions(images, img_masks, lang_tokens, lang_masks, state, noise=noise)
            else:
                # Warp third-person image using estimated homography H_cur
                h_sz = raw_img.shape[0]
                rect_img = cv2.warpPerspective(
                    raw_img, self._H_cur, (h_sz, h_sz),
                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
                )
                obs_rect = dict(obs)
                obs_rect["observation/image"] = rect_img
                batch_r = self._obs_to_lerobot_batch(obs_rect)
                images_r, img_masks_r = self.policy.prepare_images(batch_r)

                if mode == "siglip_ransac_homog":
                    with torch.no_grad():
                        actions = model.sample_actions(images_r, img_masks_r, lang_tokens, lang_masks, state, noise=noise)
                else:
                    # siglip_ransac_vtta: add online Cross-View + Temporal Token Adapter + height-aware CV blend
                    with torch.no_grad():
                        ext_emb_base = model.vlm_with_expert.embed_image(images_r[0])
                        wrist_emb = model.vlm_with_expert.embed_image(images_r[1])
                        prefix_tmp, pad_full, att_masks, img_spans, _ = self._compute_prefix_from_embs(
                            ext_emb_base, wrist_emb, img_masks_r, lang_tokens, lang_masks, state
                        )
                        ext_s, ext_e = img_spans[0]
                        pos_ids_full = torch.cumsum(pad_full, dim=1) - 1
                        pad_wrist = pad_full.clone()
                        pad_wrist[:, ext_s:ext_e] = False
                        kv_wrist = self._prefill_kv(prefix_tmp, pad_wrist, att_masks, position_ids_override=pos_ids_full)
                        t_hi = torch.tensor(1.0, dtype=torch.float32, device=self.device).expand(1)
                        v_wrist_hi = model.denoise_step(
                            prefix_pad_masks=pad_wrist, past_key_values=kv_wrist, x_t=noise, timestep=t_hi
                        )

                    if self.args.use_token_adapter and self.args.adapter_steps_per_infer > 0:
                        tta_loss = self._run_token_adapter_step(
                            ext_emb_base, wrist_emb, img_masks_r, lang_tokens, lang_masks, state, v_wrist_hi, noise, eef_z
                        )
                        telemetry["adapter_loss"] = tta_loss

                    with torch.no_grad():
                        ext_emb_final = self.token_adapter(ext_emb_base) if self.args.use_token_adapter else ext_emb_base
                        prefix_embs, pad_full, att_masks, _, _ = self._compute_prefix_from_embs(
                            ext_emb_final, wrist_emb, img_masks_r, lang_tokens, lang_masks, state
                        )
                        kv_full = self._prefill_kv(prefix_embs, pad_full, att_masks)
                        if self.args.cv_blend_max <= 1e-6:
                            actions = self._denoise_full(pad_full, kv_full, noise)
                        else:
                            dt = -1.0 / self.num_steps
                            x_t = noise.clone()
                            alpha_sum = 0.0
                            for step in range(self.num_steps):
                                t_val = 1.0 + step * dt
                                t_tensor = torch.tensor(t_val, dtype=torch.float32, device=self.device).expand(1)
                                v_full = model.denoise_step(
                                    prefix_pad_masks=pad_full, past_key_values=kv_full, x_t=x_t, timestep=t_tensor
                                )
                                if eef_z < self.args.eef_z_low_thresh:
                                    v_wrist = model.denoise_step(
                                        prefix_pad_masks=pad_wrist, past_key_values=kv_wrist, x_t=x_t, timestep=t_tensor
                                    )
                                    c_fw, _ = self._vel_conflict(v_full, v_wrist)
                                    z = (c_fw - self.args.cv_blend_tau) / max(1e-4, self.args.cv_blend_temp)
                                    alpha = self.args.cv_blend_max / (1.0 + math.exp(-max(-20.0, min(20.0, z))))
                                    v_t = (1.0 - alpha) * v_full + alpha * v_wrist
                                    alpha_sum += alpha
                                else:
                                    v_t = v_full
                                x_t = x_t + dt * v_t
                            actions = x_t
                            telemetry["cv_blend_alpha"] = alpha_sum / self.num_steps

        elif mode == "pwpr_homog":
            # Stage 2: Precision-Weighted Projective Rectification (8-DoF Homography + ZF OOD Gate)
            if ep_start or (self.args.homog_multiframe_refresh > 0 and infer_idx > 0 and infer_idx % self.args.homog_multiframe_refresh == 0):
                is_shifted, raw_l, after_l, opt_ms = self._optimize_homography_pwpr(images[0])
                self._ep_is_shifted = is_shifted
                self._ep_pwa_raw = raw_l
                self._ep_pwa_after = after_l
                telemetry["pwpr_opt_ms"] = opt_ms

            telemetry["is_shifted"] = 1.0 if self._ep_is_shifted else 0.0
            telemetry["pwa_raw"] = self._ep_pwa_raw
            telemetry["pwa_after"] = self._ep_pwa_after

            with torch.no_grad():
                ext_img = self.rectifier(images[0]) if self._ep_is_shifted else images[0]
                actions = model.sample_actions([ext_img, images[1]], img_masks, lang_tokens, lang_masks, state, noise=noise)

        elif mode == "geoanchor_vtta":
            # Full GeoAnchor-VTTA: PW-PR (8-DoF) + Token Adapter (<0.03%) + Height-Aware Cross-View Flow Assist + ZF Gate
            if ep_start:
                is_shifted, raw_l, after_l, opt_ms = self._optimize_homography_pwpr(images[0])
                self._ep_is_shifted = is_shifted
                self._ep_pwa_raw = raw_l
                self._ep_pwa_after = after_l
                telemetry["pwpr_opt_ms"] = opt_ms
                # Always reset lightweight adapter on new episode so no task-specific bias leaks
                self.token_adapter.reset_identity()
                self._adapter_opt = torch.optim.Adam(self.token_adapter.parameters(), lr=self.args.adapter_lr)

            telemetry["is_shifted"] = 1.0 if self._ep_is_shifted else 0.0
            telemetry["pwa_raw"] = self._ep_pwa_raw
            telemetry["pwa_after"] = self._ep_pwa_after

            if not self._ep_is_shifted:
                # Exact Zero-Forgetting path on clean view: bit-identical to vanilla SmolVLA!
                with torch.no_grad():
                    actions = model.sample_actions(images, img_masks, lang_tokens, lang_masks, state, noise=noise)
            else:
                with torch.no_grad():
                    ext_img = self.rectifier(images[0])
                    ext_emb_base = model.vlm_with_expert.embed_image(ext_img)
                    wrist_emb = model.vlm_with_expert.embed_image(images[1])
                    # Precompute clean RoPE-preserved wrist-only KV & anchor velocity
                    prefix_tmp, pad_full, att_masks, img_spans, _ = self._compute_prefix_from_embs(
                        ext_emb_base, wrist_emb, img_masks, lang_tokens, lang_masks, state
                    )
                    ext_s, ext_e = img_spans[0]
                    pos_ids_full = torch.cumsum(pad_full, dim=1) - 1
                    pad_wrist = pad_full.clone()
                    pad_wrist[:, ext_s:ext_e] = False
                    kv_wrist = self._prefill_kv(prefix_tmp, pad_wrist, att_masks, position_ids_override=pos_ids_full)
                    t_hi = torch.tensor(1.0, dtype=torch.float32, device=self.device).expand(1)
                    v_wrist_hi = model.denoise_step(
                        prefix_pad_masks=pad_wrist, past_key_values=kv_wrist, x_t=noise, timestep=t_hi
                    )

                # Online refinement of zero-initialized VisualTokenAdapter (<0.03% params)
                if self.args.use_token_adapter and self.args.adapter_steps_per_infer > 0:
                    tta_loss = self._run_token_adapter_step(
                        ext_emb_base, wrist_emb, img_masks, lang_tokens, lang_masks, state, v_wrist_hi, noise, eef_z
                    )
                    telemetry["adapter_loss"] = tta_loss

                # Inference with adapted tokens + mild height-aware cross-view flow safety blend
                with torch.no_grad():
                    ext_emb_final = self.token_adapter(ext_emb_base) if self.args.use_token_adapter else ext_emb_base
                    prefix_embs, pad_full, att_masks, _, _ = self._compute_prefix_from_embs(
                        ext_emb_final, wrist_emb, img_masks, lang_tokens, lang_masks, state
                    )
                    kv_full = self._prefill_kv(prefix_embs, pad_full, att_masks)

                    if self.args.cv_blend_max <= 1e-6:
                        actions = self._denoise_full(pad_full, kv_full, noise)
                    else:
                        dt = -1.0 / self.num_steps
                        x_t = noise.clone()
                        alpha_sum = 0.0
                        for step in range(self.num_steps):
                            t_val = 1.0 + step * dt
                            t_tensor = torch.tensor(t_val, dtype=torch.float32, device=self.device).expand(1)
                            v_full = model.denoise_step(
                                prefix_pad_masks=pad_full, past_key_values=kv_full, x_t=x_t, timestep=t_tensor
                            )
                            if eef_z < self.args.eef_z_low_thresh:
                                v_wrist = model.denoise_step(
                                    prefix_pad_masks=pad_wrist, past_key_values=kv_wrist, x_t=x_t, timestep=t_tensor
                                )
                                c_fw, _ = self._vel_conflict(v_full, v_wrist)
                                z = (c_fw - self.args.cv_blend_tau) / max(1e-4, self.args.cv_blend_temp)
                                alpha = self.args.cv_blend_max / (1.0 + math.exp(-max(-20.0, min(20.0, z))))
                                v_t = (1.0 - alpha) * v_full + alpha * v_wrist
                                alpha_sum += alpha
                            else:
                                v_t = v_full
                            x_t = x_t + dt * v_t
                        actions = x_t
                        telemetry["cv_blend_alpha"] = alpha_sum / self.num_steps

        elif mode == "pure_online_vtta":
            # Zero-Reference ablation: NO canonical prototype, adapts only via cross-view + temporal consistency!
            with torch.no_grad():
                ext_emb_base = model.vlm_with_expert.embed_image(images[0])
                wrist_emb = model.vlm_with_expert.embed_image(images[1])
                prefix_tmp, pad_full, att_masks, img_spans, _ = self._compute_prefix_from_embs(
                    ext_emb_base, wrist_emb, img_masks, lang_tokens, lang_masks, state
                )
                ext_s, ext_e = img_spans[0]
                pos_ids_full = torch.cumsum(pad_full, dim=1) - 1
                pad_wrist = pad_full.clone()
                pad_wrist[:, ext_s:ext_e] = False
                kv_wrist = self._prefill_kv(prefix_tmp, pad_wrist, att_masks, position_ids_override=pos_ids_full)
                t_hi = torch.tensor(1.0, dtype=torch.float32, device=self.device).expand(1)
                v_wrist_hi = model.denoise_step(
                    prefix_pad_masks=pad_wrist, past_key_values=kv_wrist, x_t=noise, timestep=t_hi
                )
                # Detect shift purely via cross-view conflict (no prototype!)
                kv_raw = self._prefill_kv(prefix_tmp, pad_full, att_masks)
                v_raw_hi = model.denoise_step(
                    prefix_pad_masks=pad_full, past_key_values=kv_raw, x_t=noise, timestep=t_hi
                )
                c_fw, _ = self._vel_conflict(v_raw_hi, v_wrist_hi)
                self._shift_ema = c_fw if ep_start else (0.7 * self._shift_ema + 0.3 * c_fw)
                telemetry["cos_fw"] = c_fw

            if self._shift_ema > self.args.cv_blend_tau:
                if ep_start:
                    self.token_adapter.reset_identity()
                    self._adapter_opt = torch.optim.Adam(self.token_adapter.parameters(), lr=self.args.adapter_lr)
                self._run_token_adapter_step(
                    ext_emb_base, wrist_emb, img_masks, lang_tokens, lang_masks, state, v_wrist_hi, noise, eef_z
                )

            with torch.no_grad():
                ext_emb_final = self.token_adapter(ext_emb_base)
                prefix_embs, pad_full, att_masks, _, _ = self._compute_prefix_from_embs(
                    ext_emb_final, wrist_emb, img_masks, lang_tokens, lang_masks, state
                )
                kv_full = self._prefill_kv(prefix_embs, pad_full, att_masks)
                actions = self._denoise_full(pad_full, kv_full, noise)

        elif mode == "naive_tent_tta":
            # Unanchored LayerNorm TTA baseline (NEVER resets -> exposes catastrophic forgetting on severe->clean!)
            r = self.args.replan_steps
            with torch.no_grad():
                ext_emb = model.vlm_with_expert.embed_image(images[0])
                wrist_emb = model.vlm_with_expert.embed_image(images[1])
                prefix_tmp, pad_full, att_masks, img_spans, _ = self._compute_prefix_from_embs(
                    ext_emb, wrist_emb, img_masks, lang_tokens, lang_masks, state
                )
                ext_s, ext_e = img_spans[0]
                pos_ids_full = torch.cumsum(pad_full, dim=1) - 1
                pad_wrist = pad_full.clone()
                pad_wrist[:, ext_s:ext_e] = False
                kv_wrist = self._prefill_kv(prefix_tmp, pad_wrist, att_masks, position_ids_override=pos_ids_full)
                t_hi = torch.tensor(1.0, dtype=torch.float32, device=self.device).expand(1)
                v_wrist_hi = model.denoise_step(
                    prefix_pad_masks=pad_wrist, past_key_values=kv_wrist, x_t=noise, timestep=t_hi
                )

            with torch.enable_grad():
                for _ in range(self.args.tent_steps):
                    assert self._tent_opt is not None
                    self._tent_opt.zero_grad(set_to_none=True)
                    prefix_embs, pad_full, att_masks, _, _ = self._compute_prefix_from_embs(
                        ext_emb, wrist_emb, img_masks, lang_tokens, lang_masks, state
                    )
                    kv_cv = self._prefill_kv(prefix_embs, pad_full, att_masks)
                    v_full_hi = model.denoise_step(
                        prefix_pad_masks=pad_full, past_key_values=kv_cv, x_t=noise, timestep=t_hi
                    )
                    vf = v_full_hi[:, :10, 0:3].reshape(1, -1)
                    vw = v_wrist_hi[:, :10, 0:3].reshape(1, -1).detach()
                    loss = (1.0 - F.cosine_similarity(vf, vw, eps=1e-6).mean()) + 0.2 * F.mse_loss(vf, vw)
                    if self._prev_chunk_norm is not None and self.chunk_size > r + 4:
                        ov_len = min(12, self.chunk_size - r)
                        a_t = torch.zeros_like(noise)
                        a_t[:, :ov_len, : self.action_dim] = self._prev_chunk_norm[:, r : r + ov_len, : self.action_dim]
                        x_mid = 0.5 * a_t + 0.5 * noise
                        t_mid = torch.tensor(0.5, dtype=torch.float32, device=self.device).expand(1)
                        kv_tmp = self._prefill_kv(prefix_embs, pad_full, att_masks)
                        v_mid = model.denoise_step(
                            prefix_pad_masks=pad_full, past_key_values=kv_tmp, x_t=x_mid, timestep=t_mid
                        )
                        loss = loss + 0.5 * F.mse_loss(
                            v_mid[:, :ov_len, : self.action_dim], (noise - a_t)[:, :ov_len, : self.action_dim].detach()
                        )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self._tent_params, max_norm=1.0)
                    self._tent_opt.step()
                    telemetry["tent_loss"] = float(loss.item())

            with torch.no_grad():
                actions = model.sample_actions(images, img_masks, lang_tokens, lang_masks, state, noise=noise)
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        # Unpad & unnormalize
        actions_7 = actions[:, :, : self.action_dim]
        self._prev_chunk_norm = actions_7.detach().clone()
        actions_unnorm = self.postprocess(actions_7.squeeze(0))  # (chunk_size, 7)

        r = self.args.replan_steps
        if self._prev_chunk_unnorm is not None and self.chunk_size > r:
            ov = min(15, self.chunk_size - r)
            diff = actions_unnorm[:ov, 0:3] - self._prev_chunk_unnorm[r : r + ov, 0:3]
            telemetry["temp_overlap_l2"] = float(torch.linalg.norm(diff).item() / math.sqrt(ov))
        self._prev_chunk_unnorm = actions_unnorm.detach().clone()

        actions_np = actions_unnorm.detach().cpu().numpy().astype(np.float32)
        infer_ms = (time.monotonic() - t0) * 1000.0
        self._call_count += 1
        self._total_infer_ms += infer_ms
        if self._call_count % 200 == 0:
            logging.info(f"[Stats] mode={mode} calls={self._call_count} avg_infer_ms={self._total_infer_ms/self._call_count:.1f}")

        return {"actions": actions_np, "policy_timing": {"infer_ms": infer_ms}, "telemetry": telemetry}


def main(args: Args) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", force=True)
    logging.info(f"Starting ViewTTA server with args: {args}")
    policy = SmolVLAViewTTAPolicy(args)
    server = WebsocketPolicyServer(policy=policy, host=args.host, port=args.port, metadata=policy.metadata)
    logging.info(f"Serving on ws://{args.host}:{args.port} (mode={args.mode})")
    server.serve_forever()


if __name__ == "__main__":
    main(tyro.cli(Args))
