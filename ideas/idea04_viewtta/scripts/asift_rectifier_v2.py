"""ASIFT-v2: Zero-Forgetting Tiered Bidirectional ASIFT-RootSIFT + Geometric-Guarded USAC_MAGSAC Rectifier.

Pure CPU (OpenCV/NumPy FP32/FP64 only, zero neural network weights, zero GPU usage),
strict Leave-One-Task-Out sparse descriptor anchor, exact identity (H = I) on clean view
and clean recovery.

Key upgrades over ASIFT-v1 (asift_rectifier.py):
  1. Physics-aligned tiered vertical-decompression affine bank + match-pair deduplication:
     - Pass-0: raw image (~35ms) -> instant Zero-Forgetting Clean check (H = I).
     - Tier-2: single vertical decompression view (0 deg, sx=1.0, sy=1.45) directly undoing
       tabletop foreshortening under low-elevation shifts (e.g., severe_neg: -41 cm camera z).
     - Tier-3: symmetric oblique decompression views (+/-25 deg, sx=0.85, sy=1.35) for extreme
       yaw/pitch (+/-30..40 deg).
     Matches are collected per affine view and deduplicated at the correspondence-pair level
     so sharp raw keypoints never overwrite valid tilted descriptors while avoiding RANSAC bias.
  2. Tri-State Zero-Forgetting state machine:
     - State A (Confirmed Clean): Pass-0 raw match md <= ood_disp_thresh, inl >= 40, and max
       table-corner displacement <= max_corner_clean_px -> forced H_cur = I (strict zero forgetting).
     - State B (Valid-Mask Warm Reuse): masks out BORDER_REPLICATE stripes before matching;
       valid-mask threshold (inl_w >= 14, md_w <= 4.5) with monotonic polish.
     - State C (Mismatch Preservation): if Pass-0 is NOT clean and fresh estimation fails on a
       transiently occluded episode, keep verified H_cur via weak valid-mask check (inl_w >= 7,
       md_w <= 6.5) instead of wiping H_cur = I and breaking warm reuse for subsequent episodes.
  3. Tabletop-workspace projective geometry guard + valid-mask monotonic Pass-2 acceptance:
     verifies perspective depth w_i > 0.15, strict convexity/orientation, area ratio, Jacobian
     ratio on the active tabletop workspace, eroded valid-pixel mask during Pass-2, and rejects
     any degenerate homography whose verified residual exceeds max_accept_res_px.
  4. Optional multi-frame LOTO static tabletop anchor purification (cross-task invariant keypoints).
"""

from __future__ import annotations

import pathlib
import time
from typing import Sequence

import cv2
import numpy as np


def extract_rootsift(
    img_rgb: np.ndarray,
    upscale: int = 2,
    y_min_px: int = 45,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Extract RootSIFT keypoints and descriptors (strictly OpenCV/NumPy FP32)."""
    if upscale > 1:
        up_w = img_rgb.shape[1] * upscale
        up_h = img_rgb.shape[0] * upscale
        img = cv2.resize(img_rgb, (up_w, up_h), interpolation=cv2.INTER_CUBIC)
        mask_up = (
            cv2.resize(valid_mask, (up_w, up_h), interpolation=cv2.INTER_NEAREST)
            if valid_mask is not None
            else None
        )
    else:
        img = img_rgb
        mask_up = valid_mask

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create(nfeatures=2500, contrastThreshold=0.015, edgeThreshold=18)
    kps, desc = sift.detectAndCompute(gray, mask_up)
    if desc is None or len(kps) < 8:
        return np.zeros((0, 2), dtype=np.float32), None

    pts = np.array([[kp.pt[0] / upscale, kp.pt[1] / upscale] for kp in kps], dtype=np.float32)
    keep = pts[:, 1] >= float(y_min_px)
    pts = pts[keep]
    desc = desc[keep]
    if len(pts) < 8:
        return np.zeros((0, 2), dtype=np.float32), None

    desc = desc / (desc.sum(axis=1, keepdims=True) + 1e-7)
    desc = np.sqrt(np.maximum(desc, 0.0)).astype(np.float32)
    return pts, desc


def _extract_single_affine_view(
    img_rgb: np.ndarray,
    ang: float,
    sx: float,
    sy: float,
    y_min_px: int = 45,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Extract RootSIFT on one synthetic affine-tilted view with eroded valid-pixel mask."""
    H_img, W_img = img_rgb.shape[:2]
    cx, cy = W_img * 0.5, H_img * 0.5
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    S = np.array(
        [[sx, 0.0, cx * (1.0 - sx)], [0.0, sy, cy * (1.0 - sy)], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    M3 = S @ np.vstack([M, [0.0, 0.0, 1.0]])
    warped = cv2.warpAffine(
        img_rgb, M3[:2], (W_img, H_img), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    ones_mask = np.full((H_img, W_img), 255, dtype=np.uint8)
    w_mask = cv2.warpAffine(
        ones_mask, M3[:2], (W_img, H_img), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    w_mask = cv2.erode(w_mask, np.ones((5, 5), dtype=np.uint8), iterations=1)
    pts_w, desc_w = extract_rootsift(warped, upscale=2, y_min_px=12, valid_mask=w_mask)
    if desc_w is None or len(pts_w) == 0:
        return np.zeros((0, 2), dtype=np.float32), None

    M_inv = np.linalg.inv(M3)
    hom = np.concatenate([pts_w, np.ones((len(pts_w), 1), dtype=np.float32)], axis=1)
    pts_orig = (hom @ M_inv.T)[:, :2].astype(np.float32)
    valid = (
        (pts_orig[:, 0] >= 2.0)
        & (pts_orig[:, 0] < W_img - 2.0)
        & (pts_orig[:, 1] >= float(y_min_px))
        & (pts_orig[:, 1] < H_img - 2.0)
    )
    if valid.sum() == 0:
        return np.zeros((0, 2), dtype=np.float32), None
    return pts_orig[valid], desc_w[valid]


def _dedup_correspondences(
    pc: np.ndarray,
    pr: np.ndarray,
    dist: np.ndarray,
    grid_px: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Deduplicate correspondence pairs across affine views keeping the lowest-distance match per cell."""
    if len(pc) == 0:
        return pc, pr
    order = np.argsort(dist, kind="mergesort")
    pc_s = pc[order]
    pr_s = pr[order]
    q_x = np.floor(pc_s[:, 0] / grid_px).astype(np.int64)
    q_y = np.floor(pc_s[:, 1] / grid_px).astype(np.int64)
    r_x = np.floor(pr_s[:, 0] / grid_px).astype(np.int64)
    r_y = np.floor(pr_s[:, 1] / grid_px).astype(np.int64)
    keys = ((q_x * 1024 + q_y) * 1048576) + (r_x * 1024 + r_y)
    _, first_idx = np.unique(keys, return_index=True)
    keep = np.sort(first_idx)
    return pc_s[keep], pr_s[keep]


def _warp_with_valid_mask(
    img_rgb: np.ndarray, H: np.ndarray, erode_iters: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """Warp RGB image with BORDER_REPLICATE and return eroded binary mask of true (non-replicated) pixels."""
    H_img, W_img = img_rgb.shape[:2]
    rect = cv2.warpPerspective(
        img_rgb, H, (W_img, H_img), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    ones = np.full((H_img, W_img), 255, dtype=np.uint8)
    mask = cv2.warpPerspective(
        ones, H, (W_img, H_img), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    if erode_iters > 0:
        mask = cv2.erode(mask, np.ones((3, 3), dtype=np.uint8), iterations=erode_iters)
    return rect, mask


def _max_table_corner_disp(H: np.ndarray, W_img: int, H_img: int, y_min_px: int = 45) -> float:
    """Maximum pixel displacement of the 4 active tabletop workspace corners under H."""
    y_top = max(float(y_min_px), H_img * 0.28)
    corners = np.array(
        [[16.0, y_top], [W_img - 17.0, y_top], [W_img - 17.0, H_img - 13.0], [16.0, H_img - 13.0]],
        dtype=np.float64,
    )
    hom = np.concatenate([corners, np.ones((4, 1), dtype=np.float64)], axis=1)
    proj = hom @ H.T
    w = proj[:, 2]
    if np.any(w <= 1e-6):
        return 1e6
    dst = proj[:, :2] / w[:, None]
    return float(np.max(np.linalg.norm(dst - corners, axis=1)))


def _poly_area(pts: np.ndarray) -> float:
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _validate_homography(
    H: np.ndarray | None,
    W_img: int,
    H_img: int,
    y_min_px: int = 45,
    inl_pts: np.ndarray | None = None,
) -> bool:
    """Projective geometry guard on the active tabletop workspace: depth w_i, convexity, area, Jacobian, spread."""
    if H is None or not np.all(np.isfinite(H)):
        return False
    if abs(float(H[2, 2])) < 1e-8:
        return False
    Hn = H.astype(np.float64) / float(H[2, 2])

    det_full = float(np.linalg.det(Hn))
    if det_full <= 1e-6:
        return False

    # Evaluate projective sanity on the active tabletop manipulation plane (avoiding wall horizon y < 0.28*H)
    y_top = max(float(y_min_px), H_img * 0.28)
    corners = np.array(
        [[16.0, y_top], [W_img - 17.0, y_top], [W_img - 17.0, H_img - 13.0], [16.0, H_img - 13.0]],
        dtype=np.float64,
    )
    hom = np.concatenate([corners, np.ones((4, 1), dtype=np.float64)], axis=1)
    proj = hom @ Hn.T
    w = proj[:, 2]
    if np.any(w <= 0.18) or np.any(w >= 4.5):
        return False

    # Corner depth ratio -> Jacobian ratio = (w_max/w_min)^3; allows +/-40 deg & low pitch while blocking blow-ups
    w_ratio = float(np.max(w) / np.min(w))
    if w_ratio > 3.2:
        return False

    dst = proj[:, :2] / w[:, None]
    for i in range(4):
        p0 = dst[i]
        p1 = dst[(i + 1) % 4]
        p2 = dst[(i + 2) % 4]
        e1 = p1 - p0
        e2 = p2 - p1
        if float(e1[0] * e2[1] - e1[1] * e2[0]) <= 1e-3:
            return False

    src_area = _poly_area(corners)
    dst_area = _poly_area(dst)
    area_ratio = dst_area / max(src_area, 1.0)
    if not (0.25 <= area_ratio <= 3.80):
        return False

    if inl_pts is not None and len(inl_pts) >= 4:
        x_span = float(np.max(inl_pts[:, 0]) - np.min(inl_pts[:, 0]))
        y_span = float(np.max(inl_pts[:, 1]) - np.min(inl_pts[:, 1]))
        if x_span < 0.14 * W_img or y_span < 0.09 * (H_img - y_min_px):
            return False

    return True


def _median_reproj_error(H: np.ndarray, pc: np.ndarray, pr: np.ndarray) -> float:
    if len(pc) == 0:
        return 1e6
    hom = np.concatenate([pc.astype(np.float64), np.ones((len(pc), 1), dtype=np.float64)], axis=1)
    proj = hom @ H.T
    w = proj[:, 2]
    if np.any(np.abs(w) < 1e-8):
        return 1e6
    mapped = proj[:, :2] / w[:, None]
    return float(np.median(np.linalg.norm(mapped - pr.astype(np.float64), axis=1)))


def _purify_static_anchor(
    pts_base: np.ndarray,
    desc_base: np.ndarray,
    extra_imgs_rgb: Sequence[np.ndarray],
    y_min_px: int = 45,
    max_static_disp_px: float = 2.5,
    min_keep_kps: int = 150,
) -> tuple[np.ndarray, np.ndarray]:
    """Retain keypoints that remain spatially stationary (<2.5px) across disjoint LOTO clean frames."""
    if not extra_imgs_rgb or desc_base is None or len(pts_base) < min_keep_kps:
        return pts_base, desc_base

    bf = cv2.BFMatcher(cv2.NORM_L2)
    static_votes = np.zeros(len(pts_base), dtype=np.int32)
    used_extras = 0
    for img_e in extra_imgs_rgb:
        pts_e, desc_e = extract_rootsift(img_e, upscale=2, y_min_px=y_min_px)
        if desc_e is None or len(pts_e) < 30:
            continue
        used_extras += 1
        knn_fwd = bf.knnMatch(desc_base, desc_e, k=2)
        for pair in knn_fwd:
            if len(pair) == 2 and pair[0].distance < 0.85 * pair[1].distance:
                qi = pair[0].queryIdx
                ti = pair[0].trainIdx
                if float(np.linalg.norm(pts_base[qi] - pts_e[ti])) <= max_static_disp_px:
                    static_votes[qi] += 1

    if used_extras == 0:
        return pts_base, desc_base

    keep = static_votes >= 1
    if int(keep.sum()) >= min_keep_kps:
        return pts_base[keep], desc_base[keep]
    return pts_base, desc_base


class ASIFTProjectiveRectifierV2:
    """ASIFT-v2: Physics-Aligned Vertical-Decompression ASIFT + Tri-State Zero-Forgetting + MAGSAC."""

    # Tier-2: single pure vertical decompression view (fixes low-pitch severe_neg & boosts yaw40/severe)
    TIER2_CONFIGS: tuple[tuple[float, float, float], ...] = (
        (0.0, 1.00, 1.45),
    )
    # Tier-3: symmetric oblique decompression views (+/-25 deg) for extreme yaw/pitch/occlusion
    TIER3_CONFIGS: tuple[tuple[float, float, float], ...] = (
        (25.0, 0.85, 1.35),
        (-25.0, 0.85, 1.35),
    )

    def __init__(
        self,
        ref_primary_img_path: str,
        ref_alt_img_path: str | None = None,
        ref_static_extra_paths: Sequence[str] | None = None,
        ood_disp_thresh: float = 5.5,
        y_min_px: int = 45,
        use_warm_reuse: bool = True,
        max_corner_clean_px: float = 10.0,
        max_accept_res_px: float = 4.5,
    ) -> None:
        self.ood_disp_thresh = ood_disp_thresh
        self.y_min_px = y_min_px
        self.use_warm_reuse = use_warm_reuse
        self.max_corner_clean_px = max_corner_clean_px
        self.max_accept_res_px = max_accept_res_px
        self.bf = cv2.BFMatcher(cv2.NORM_L2)
        self.method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)

        extra_imgs: list[np.ndarray] = []
        if ref_static_extra_paths:
            for ep in ref_static_extra_paths:
                if ep and pathlib.Path(ep).exists():
                    extra_imgs.append(cv2.cvtColor(cv2.imread(str(ep)), cv2.COLOR_BGR2RGB))

        img_p = cv2.cvtColor(cv2.imread(str(ref_primary_img_path)), cv2.COLOR_BGR2RGB)
        pts_p, desc_p = extract_rootsift(img_p, upscale=2, y_min_px=y_min_px)
        assert desc_p is not None
        if extra_imgs:
            pts_p, desc_p = _purify_static_anchor(pts_p, desc_p, extra_imgs, y_min_px=y_min_px)
        self.pts_ref = pts_p
        self.desc_ref = desc_p

        self.pts_ref_alt: np.ndarray | None = None
        self.desc_ref_alt: np.ndarray | None = None
        if ref_alt_img_path and pathlib.Path(ref_alt_img_path).exists():
            img_a = cv2.cvtColor(cv2.imread(str(ref_alt_img_path)), cv2.COLOR_BGR2RGB)
            pts_a, desc_a = extract_rootsift(img_a, upscale=2, y_min_px=y_min_px)
            if desc_a is not None:
                if extra_imgs:
                    pts_a, desc_a = _purify_static_anchor(pts_a, desc_a, extra_imgs, y_min_px=y_min_px)
                self.pts_ref_alt = pts_a
                self.desc_ref_alt = desc_a

        self.H_cur: np.ndarray = np.eye(3, dtype=np.float64)

    def _collect_matches(
        self,
        p_c: np.ndarray,
        d_c: np.ndarray | None,
        pts_ref: np.ndarray,
        desc_ref: np.ndarray,
        ratio: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        empty_pt = np.zeros((0, 2), dtype=np.float32)
        empty_d = np.zeros((0,), dtype=np.float32)
        if d_c is None or len(p_c) < 8:
            return empty_pt, empty_pt, empty_d
        knn = self.bf.knnMatch(d_c, desc_ref, k=2)
        gc: list[np.ndarray] = []
        gr: list[np.ndarray] = []
        gd: list[float] = []
        for pair in knn:
            if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
                gc.append(p_c[pair[0].queryIdx])
                gr.append(pts_ref[pair[0].trainIdx])
                gd.append(float(pair[0].distance))
        if not gc:
            return empty_pt, empty_pt, empty_d
        return (
            np.asarray(gc, dtype=np.float32),
            np.asarray(gr, dtype=np.float32),
            np.asarray(gd, dtype=np.float32),
        )

    def _fit_homography_from_pairs(
        self,
        pc: np.ndarray,
        pr: np.ndarray,
        W_img: int,
        H_img: int,
        thresh: float = 5.0,
        min_inliers: int = 12,
        check_spread: bool = True,
    ) -> tuple[np.ndarray | None, int, int, float, float]:
        if len(pc) < 8:
            return None, len(pc), 0, 0.0, 1e6

        H, mask = cv2.findHomography(
            pc, pr, self.method, ransacReprojThreshold=thresh, maxIters=5000, confidence=0.999
        )
        inl = int(mask.sum()) if mask is not None else 0
        if mask is not None and inl > 0:
            m = mask.ravel() > 0
            pc_in = pc[m]
            pr_in = pr[m]
            md = float(np.median(np.linalg.norm(pc_in - pr_in, axis=1)))
        else:
            pc_in = np.zeros((0, 2), dtype=np.float32)
            pr_in = pc_in
            md = float(np.median(np.linalg.norm(pc - pr, axis=1)))

        if H is not None and inl >= min_inliers:
            if not _validate_homography(
                H, W_img, H_img, y_min_px=self.y_min_px, inl_pts=(pc_in if check_spread else None)
            ):
                H = None
            else:
                H = H.astype(np.float64) / float(H[2, 2])
        else:
            H = None

        reproj = _median_reproj_error(H, pc_in, pr_in) if (H is not None and len(pc_in) > 0) else 1e6
        return H, len(pc), inl, md, reproj

    def _run_match(
        self,
        p_c: np.ndarray,
        d_c: np.ndarray | None,
        pts_ref: np.ndarray,
        desc_ref: np.ndarray,
        W_img: int,
        H_img: int,
        ratio: float = 0.80,
        thresh: float = 5.0,
        min_inliers: int = 12,
        check_spread: bool = True,
    ) -> tuple[np.ndarray | None, int, int, float, float]:
        pc, pr, _ = self._collect_matches(p_c, d_c, pts_ref, desc_ref, ratio=ratio)
        return self._fit_homography_from_pairs(
            pc, pr, W_img, H_img, thresh=thresh, min_inliers=min_inliers, check_spread=check_spread
        )

    def estimate_on_episode_start(self, img_rgb: np.ndarray, prompt: str) -> tuple[bool, dict]:
        t0 = time.monotonic()
        use_alt = (self.desc_ref_alt is not None) and ("on the wooden cabinet" in prompt.lower())
        pts_ref = self.pts_ref_alt if use_alt else self.pts_ref
        desc_ref = self.desc_ref_alt if use_alt else self.desc_ref
        assert pts_ref is not None and desc_ref is not None

        H_img, W_img = img_rgb.shape[:2]

        # ------------------------------------------------------------------
        # Pass 0 (State A check): Fast raw RootSIFT -> Strict Zero-Forgetting Clean Gate
        # ------------------------------------------------------------------
        pts_fast, desc_fast = extract_rootsift(img_rgb, upscale=2, y_min_px=self.y_min_px)
        pc0, pr0, dist0 = self._collect_matches(pts_fast, desc_fast, pts_ref, desc_ref, ratio=0.80)
        H, nm, inl, md, reproj = self._fit_homography_from_pairs(pc0, pr0, W_img, H_img, thresh=5.0)
        if H is not None and md <= self.ood_disp_thresh and inl >= 40:
            corner_d = _max_table_corner_disp(H, W_img, H_img, y_min_px=self.y_min_px)
            if corner_d <= self.max_corner_clean_px:
                self.H_cur = np.eye(3, dtype=np.float64)
                return False, {
                    "asift_disp_px": round(md, 2),
                    "asift_inliers": float(inl),
                    "asift_ms": round((time.monotonic() - t0) * 1000.0, 1),
                    "asift_res_px": 0.0,
                    "asift_tier": 0.0,
                    "asift_warm_hold": 0.0,
                }

        # ------------------------------------------------------------------
        # State B: Valid-Mask Warm Reuse check (if previous H_cur != I)
        # ------------------------------------------------------------------
        has_prev_H = self.use_warm_reuse and (not np.allclose(self.H_cur, np.eye(3), atol=1e-4))
        warm_inl = 0
        warm_md = 1e6
        if has_prev_H:
            w_prev, w_mask = _warp_with_valid_mask(img_rgb, self.H_cur, erode_iters=2)
            p_w, d_w = extract_rootsift(w_prev, upscale=2, y_min_px=self.y_min_px, valid_mask=w_mask)
            H_w, _, inl_w, md_w, reproj_w = self._run_match(
                p_w, d_w, pts_ref, desc_ref, W_img, H_img, ratio=0.80, thresh=4.5, min_inliers=10, check_spread=False
            )
            warm_inl = inl_w
            warm_md = md_w
            if inl_w >= 14 and md_w <= 4.5:
                final_res = md_w
                if H_w is not None and inl_w >= 18 and md_w > 1.2:
                    H_c = H_w @ self.H_cur
                    if _validate_homography(H_c, W_img, H_img, y_min_px=self.y_min_px):
                        if reproj_w < md_w - 0.15 and reproj_w <= self.max_accept_res_px:
                            self.H_cur = H_c / float(H_c[2, 2])
                            final_res = reproj_w
                disp_report = md if md > self.ood_disp_thresh else _max_table_corner_disp(
                    self.H_cur, W_img, H_img, y_min_px=self.y_min_px
                )
                return True, {
                    "asift_disp_px": round(float(disp_report), 2),
                    "asift_inliers": float(inl_w),
                    "asift_ms": round((time.monotonic() - t0) * 1000.0, 1),
                    "asift_res_px": round(float(final_res), 2),
                    "asift_tier": 1.0,
                    "asift_warm_hold": 0.0,
                }

        # ------------------------------------------------------------------
        # Tier-2 & Tier-3: Per-view matching + Correspondence-pair deduplication
        # ------------------------------------------------------------------
        tier_used = 0.0
        # Collect raw Pass-0 correspondences at slightly wider ratio for multi-view fusion
        pc_raw_w, pr_raw_w, d_raw_w = self._collect_matches(pts_fast, desc_fast, pts_ref, desc_ref, ratio=0.83)
        pool_pc = [pc_raw_w] if len(pc_raw_w) > 0 else []
        pool_pr = [pr_raw_w] if len(pr_raw_w) > 0 else []
        pool_dist = [d_raw_w] if len(d_raw_w) > 0 else []

        if H is None or inl < 38:
            tier_used = 2.0
            for ang, sx, sy in self.TIER2_CONFIGS:
                p_v, d_v = _extract_single_affine_view(img_rgb, ang, sx, sy, y_min_px=self.y_min_px)
                pc_v, pr_v, dist_v = self._collect_matches(p_v, d_v, pts_ref, desc_ref, ratio=0.83)
                if len(pc_v) > 0:
                    pool_pc.append(pc_v)
                    pool_pr.append(pr_v)
                    pool_dist.append(dist_v)
            if pool_pc:
                pc_m, pr_m = _dedup_correspondences(
                    np.concatenate(pool_pc, axis=0),
                    np.concatenate(pool_pr, axis=0),
                    np.concatenate(pool_dist, axis=0),
                    grid_px=2.0,
                )
                H_a, nm_a, inl_a, md_a, rep_a = self._fit_homography_from_pairs(pc_m, pr_m, W_img, H_img, thresh=5.5)
                if H_a is not None and (H is None or inl_a > inl):
                    H, nm, inl, md, reproj = H_a, nm_a, inl_a, md_a, rep_a

        if H is None or inl < 34:
            tier_used = 3.0
            for ang, sx, sy in self.TIER3_CONFIGS:
                p_v, d_v = _extract_single_affine_view(img_rgb, ang, sx, sy, y_min_px=self.y_min_px)
                pc_v, pr_v, dist_v = self._collect_matches(p_v, d_v, pts_ref, desc_ref, ratio=0.84)
                if len(pc_v) > 0:
                    pool_pc.append(pc_v)
                    pool_pr.append(pr_v)
                    pool_dist.append(dist_v)
            if pool_pc:
                pc_m, pr_m = _dedup_correspondences(
                    np.concatenate(pool_pc, axis=0),
                    np.concatenate(pool_pr, axis=0),
                    np.concatenate(pool_dist, axis=0),
                    grid_px=2.0,
                )
                H_b, nm_b, inl_b, md_b, rep_b = self._fit_homography_from_pairs(pc_m, pr_m, W_img, H_img, thresh=6.0)
                if H_b is not None and (H is None or inl_b > inl):
                    H, nm, inl, md, reproj = H_b, nm_b, inl_b, md_b, rep_b

        # ------------------------------------------------------------------
        # Pass-2 Valid-Mask Monotonic Refinement & Quality Gate
        # ------------------------------------------------------------------
        final_res_px = 1e6
        accepted_new = False
        if H is not None and md > self.ood_disp_thresh:
            rect1, mask1 = _warp_with_valid_mask(img_rgb, H, erode_iters=2)
            pts2, desc2 = extract_rootsift(rect1, upscale=2, y_min_px=self.y_min_px, valid_mask=mask1)
            H2, _, inl2, md2, rep2 = self._run_match(
                pts2, desc2, pts_ref, desc_ref, W_img, H_img, ratio=0.80, thresh=4.0, min_inliers=12, check_spread=False
            )
            if H2 is not None and inl2 >= 14:
                H_comb = H2 @ H
                if _validate_homography(H_comb, W_img, H_img, y_min_px=self.y_min_px):
                    if rep2 < md2 or rep2 <= 1.5:
                        H = H_comb / float(H_comb[2, 2])
                        final_res_px = rep2
                        inl = max(inl, inl2)
                    else:
                        final_res_px = md2
                else:
                    final_res_px = md2 if inl2 >= 12 else reproj
            elif inl2 >= 12:
                final_res_px = md2
            else:
                final_res_px = reproj if inl >= 16 else 1e6

            if final_res_px <= self.max_accept_res_px:
                accepted_new = True

        if accepted_new and H is not None:
            self.H_cur = H / float(H[2, 2])
            return True, {
                "asift_disp_px": round(float(md), 2),
                "asift_inliers": float(inl),
                "asift_ms": round((time.monotonic() - t0) * 1000.0, 1),
                "asift_res_px": round(float(final_res_px), 2),
                "asift_tier": tier_used,
                "asift_warm_hold": 0.0,
            }

        # ------------------------------------------------------------------
        # State C: Non-clean mismatch preservation (do NOT wipe valid H_cur on transient occlusion!)
        # ------------------------------------------------------------------
        if has_prev_H and warm_inl >= 7 and warm_md <= 6.5:
            disp_hold = _max_table_corner_disp(self.H_cur, W_img, H_img, y_min_px=self.y_min_px)
            return True, {
                "asift_disp_px": round(float(disp_hold), 2),
                "asift_inliers": float(warm_inl),
                "asift_ms": round((time.monotonic() - t0) * 1000.0, 1),
                "asift_res_px": round(float(warm_md), 2),
                "asift_tier": tier_used,
                "asift_warm_hold": 1.0,
            }

        self.H_cur = np.eye(3, dtype=np.float64)
        return False, {
            "asift_disp_px": round(float(md), 2),
            "asift_inliers": float(inl),
            "asift_ms": round((time.monotonic() - t0) * 1000.0, 1),
            "asift_res_px": 0.0,
            "asift_tier": tier_used,
            "asift_warm_hold": 0.0,
        }

    def warp(self, img_rgb: np.ndarray) -> np.ndarray:
        H_img, W_img = img_rgb.shape[:2]
        return cv2.warpPerspective(
            img_rgb, self.H_cur, (W_img, H_img), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
