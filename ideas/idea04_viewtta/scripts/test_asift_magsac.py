"""5-second pure-CPU test of Multi-View Affine-RootSIFT + Table-Focused USAC_MAGSAC Homography!

Fixes severe_neg (extreme tilt) via lightweight 3-view synthetic affine tilt (ASIFT-lite, ~90ms CPU)
and prioritizes the tabletop workspace plane (y >= 50) over elevated 3D robot arm parallax,
while keeping a strict Zero-Forgetting OOD gate (med_disp <= 5.5 px -> exact H = I).
"""

from __future__ import annotations

import pathlib
import time
import cv2
import numpy as np

DIR = pathlib.Path("/root/autodl-tmp/vla_shared/exp_d4_viewtta/samples/siglip_ransac_check")
OUT = pathlib.Path("/root/autodl-tmp/vla_shared/exp_d4_viewtta/samples/asift_magsac_check")
OUT.mkdir(parents=True, exist_ok=True)


def _rootsift_on_img(img_rgb: np.ndarray, upscale: int = 2, y_min_px: int = 0):
    if upscale > 1:
        img = cv2.resize(img_rgb, (img_rgb.shape[1] * upscale, img_rgb.shape[0] * upscale), interpolation=cv2.INTER_CUBIC)
    else:
        img = img_rgb
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create(nfeatures=2500, contrastThreshold=0.015, edgeThreshold=18)
    kps, desc = sift.detectAndCompute(gray, None)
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


def _asift_lite_extract(img_rgb: np.ndarray, y_min_px: int = 45):
    """Extract RootSIFT across original + 2 light affine-sheared/tilted views to survive +/-35 deg yaw!"""
    H, W = img_rgb.shape[:2]
    all_pts = []
    all_desc = []

    # 3 affine transforms: identity, +22 deg rot + slight x-tilt, -22 deg rot + slight x-tilt
    cx, cy = W * 0.5, H * 0.5
    configs = [
        (0.0, 1.0, 1.0),
        (22.0, 1.15, 0.92),
        (-22.0, 1.15, 0.92),
    ]
    for ang, sx, sy in configs:
        if abs(ang) < 1e-6:
            pts, desc = _rootsift_on_img(img_rgb, upscale=2, y_min_px=y_min_px)
            if desc is not None:
                all_pts.append(pts)
                all_desc.append(desc)
        else:
            M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
            # Apply mild anisotropic scale around center
            S = np.array([[sx, 0, cx * (1 - sx)], [0, sy, cy * (1 - sy)], [0, 0, 1]], dtype=np.float64)
            M3 = S @ np.vstack([M, [0, 0, 1]])
            warped = cv2.warpAffine(img_rgb, M3[:2], (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            pts_w, desc_w = _rootsift_on_img(warped, upscale=2, y_min_px=15)
            if desc_w is not None and len(pts_w) > 0:
                M_inv = np.linalg.inv(M3)
                hom = np.concatenate([pts_w, np.ones((len(pts_w), 1), dtype=np.float32)], axis=1)
                pts_orig = (hom @ M_inv.T)[:, :2].astype(np.float32)
                valid = (
                    (pts_orig[:, 0] >= 2) & (pts_orig[:, 0] < W - 2) &
                    (pts_orig[:, 1] >= y_min_px) & (pts_orig[:, 1] < H - 2)
                )
                if valid.sum() > 0:
                    all_pts.append(pts_orig[valid])
                    all_desc.append(desc_w[valid])

    if not all_pts:
        return np.zeros((0, 2), dtype=np.float32), None
    return np.concatenate(all_pts, axis=0), np.concatenate(all_desc, axis=0)


def estimate_homography_asift(
    img_cur: np.ndarray,
    pts_ref: np.ndarray,
    desc_ref: np.ndarray,
    ood_disp_thresh: float = 5.5,
    y_min_px: int = 45,
):
    t0 = time.monotonic()
    # Fast pass 0 on raw image ONLY first (40ms) -> instant Zero-Forgetting check!
    pts_fast, desc_fast = _rootsift_on_img(img_cur, upscale=2, y_min_px=y_min_px)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)

    def _run_match(p_c, d_c, ratio=0.80, thresh=5.0):
        if d_c is None or len(p_c) < 8:
            return None, 0, 0, 0.0
        knn = bf.knnMatch(d_c, desc_ref, k=2)
        gc, gr = [], []
        for pair in knn:
            if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
                gc.append(p_c[pair[0].queryIdx])
                gr.append(pts_ref[pair[0].trainIdx])
        if len(gc) < 8:
            return None, len(gc), 0, 0.0
        pc = np.asarray(gc, dtype=np.float32)
        pr = np.asarray(gr, dtype=np.float32)
        H, mask = cv2.findHomography(pc, pr, method, ransacReprojThreshold=thresh, maxIters=5000, confidence=0.999)
        inl = int(mask.sum()) if mask is not None else 0
        if mask is not None and inl > 0:
            m = mask.ravel() > 0
            md = float(np.median(np.linalg.norm(pc[m] - pr[m], axis=1)))
        else:
            md = float(np.median(np.linalg.norm(pc - pr, axis=1)))
        if H is not None and inl >= 12:
            det = float(np.linalg.det(H[:2, :2]))
            if not (0.28 <= det <= 3.5):
                H = None
        else:
            H = None
        return H, len(gc), inl, md

    H, nm, inl, md = _run_match(pts_fast, desc_fast, ratio=0.80, thresh=5.0)
    # Zero-Forgetting OOD Gate: high inliers + tiny displacement -> clean camera!
    if H is not None and md <= ood_disp_thresh and inl >= 40:
        return np.eye(3), False, {"matches": nm, "inliers": inl, "med_disp": round(md, 2), "used_asift": False, "ms": round((time.monotonic() - t0) * 1000, 1)}

    # If shifted view has few inliers (extreme yaw/tilt like severe_neg), escalate to ASIFT-lite!
    used_asift = False
    if H is None or inl < 35:
        used_asift = True
        pts_a, desc_a = _asift_lite_extract(img_cur, y_min_px=y_min_px)
        H_a, nm_a, inl_a, md_a = _run_match(pts_a, desc_a, ratio=0.82, thresh=6.0)
        if H_a is not None and inl_a > inl:
            H, nm, inl, md = H_a, nm_a, inl_a, md_a

    if H is None or md <= ood_disp_thresh:
        return np.eye(3), False, {"matches": nm, "inliers": inl, "med_disp": round(md, 2), "used_asift": used_asift, "ms": round((time.monotonic() - t0) * 1000, 1)}

    # Pass 2 fine refinement on warped image (removes residual perspective skew!)
    h_sz = img_cur.shape[0]
    rect1 = cv2.warpPerspective(img_cur, H, (h_sz, h_sz), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    pts2, desc2 = _rootsift_on_img(rect1, upscale=2, y_min_px=y_min_px)
    H2, nm2, inl2, md2 = _run_match(pts2, desc2, ratio=0.80, thresh=4.0)
    if H2 is not None and inl2 >= 18:
        H_comb = H2 @ H
        det_c = float(np.linalg.det(H_comb[:2, :2]))
        if 0.28 <= det_c <= 3.5:
            H = H_comb

    return H, True, {
        "matches": nm,
        "inliers": inl,
        "inliers_p2": inl2,
        "med_disp": round(md, 2),
        "res_disp_p2": round(md2, 2),
        "used_asift": used_asift,
        "ms": round((time.monotonic() - t0) * 1000, 1),
    }


def main():
    ref_rgb = cv2.cvtColor(cv2.imread(str(DIR / "ref_task09_clean.png")), cv2.COLOR_BGR2RGB)
    # Extract reference points across table+workspace (y >= 45)
    pts_ref, desc_ref = _rootsift_on_img(ref_rgb, upscale=2, y_min_px=45)
    print(f"Ref (disjoint Task 09, y>=45) keypoints: {len(pts_ref)}")
    clean_t0 = cv2.cvtColor(cv2.imread(str(DIR / "clean_before.png")), cv2.COLOR_BGR2RGB)

    for pname in ["clean", "mild", "moderate", "severe", "severe_neg", "yaw40", "shift15"]:
        p = DIR / f"{pname}_before.png"
        if not p.exists():
            continue
        cur_rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        mae_b = float(np.abs(cur_rgb.astype(np.float32) - clean_t0.astype(np.float32)).mean())
        H, shifted, st = estimate_homography_asift(cur_rgb, pts_ref, desc_ref)
        if shifted:
            rect = cv2.warpPerspective(cur_rgb, H, (cur_rgb.shape[1], cur_rgb.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        else:
            rect = cur_rgb.copy()
        mae_a = float(np.abs(rect.astype(np.float32) - clean_t0.astype(np.float32)).mean())
        cv2.imwrite(str(OUT / f"{pname}_rect.png"), cv2.cvtColor(rect, cv2.COLOR_RGB2BGR))
        print(
            f"[{pname:10s}] shifted={str(shifted):5s} asift={str(st['used_asift']):5s} | "
            f"inl={st['inliers']:3d} p2={st.get('inliers_p2',0):3d} | disp={st['med_disp']:5.1f}->{st.get('res_disp_p2',0):4.1f}px | "
            f"MAE: {mae_b:5.1f}->{mae_a:5.1f} ({mae_a-mae_b:+5.1f}) | {st['ms']:5.0f}ms"
        )


if __name__ == "__main__":
    main()
