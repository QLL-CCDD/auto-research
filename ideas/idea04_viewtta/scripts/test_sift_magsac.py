"""5-second pure-CPU test of RootSIFT / AKAZE + USAC_MAGSAC Homography Rectification
on UNSEEN Task 00 shifted views using ONLY 1-shot disjoint Task 09 clean reference!
Zero GPU usage, zero positional-embedding bias.
"""

from __future__ import annotations

import pathlib
import time
import cv2
import numpy as np

DIR = pathlib.Path("/root/autodl-tmp/vla_shared/exp_d4_viewtta/samples/siglip_ransac_check")
OUT = pathlib.Path("/root/autodl-tmp/vla_shared/exp_d4_viewtta/samples/sift_magsac_check")
OUT.mkdir(parents=True, exist_ok=True)


def extract_rootsift(img_rgb: np.ndarray, upscale: int = 2):
    if upscale > 1:
        img = cv2.resize(img_rgb, (img_rgb.shape[1] * upscale, img_rgb.shape[0] * upscale), interpolation=cv2.INTER_CUBIC)
    else:
        img = img_rgb
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create(nfeatures=2000, contrastThreshold=0.02, edgeThreshold=15)
    kps, desc = sift.detectAndCompute(gray, None)
    if desc is None or len(kps) < 8:
        return [], None
    # RootSIFT normalization (Arandjelovic & Zisserman, CVPR 2012)
    desc = desc / (desc.sum(axis=1, keepdims=True) + 1e-7)
    desc = np.sqrt(np.maximum(desc, 0.0)).astype(np.float32)
    pts = np.array([[kp.pt[0] / upscale, kp.pt[1] / upscale] for kp in kps], dtype=np.float32)
    return pts, desc


def match_and_estimate(img_cur: np.ndarray, pts_ref: np.ndarray, desc_ref: np.ndarray, ratio: float = 0.78):
    t0 = time.monotonic()
    pts_cur, desc_cur = extract_rootsift(img_cur, upscale=2)
    if desc_cur is None or len(pts_cur) < 8:
        return None, {"matches": 0, "inliers": 0, "med_disp": 0.0, "ms": 0.0}

    bf = cv2.BFMatcher(cv2.NORM_L2)
    knn = bf.knnMatch(desc_cur, desc_ref, k=2)
    good_cur, good_ref = [], []
    for pair in knn:
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            good_cur.append(pts_cur[pair[0].queryIdx])
            good_ref.append(pts_ref[pair[0].trainIdx])

    if len(good_cur) < 8:
        return None, {"matches": len(good_cur), "inliers": 0, "med_disp": 0.0, "ms": round((time.monotonic() - t0) * 1000, 1)}

    p_cur = np.asarray(good_cur, dtype=np.float32)
    p_ref = np.asarray(good_ref, dtype=np.float32)

    method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
    H, mask = cv2.findHomography(p_cur, p_ref, method, ransacReprojThreshold=4.0, maxIters=5000, confidence=0.999)
    inliers = int(mask.sum()) if mask is not None else 0
    if mask is not None and inliers > 0:
        in_mask = mask.ravel() > 0
        med_disp = float(np.median(np.linalg.norm(p_cur[in_mask] - p_ref[in_mask], axis=1)))
    else:
        med_disp = float(np.median(np.linalg.norm(p_cur - p_ref, axis=1)))

    # Validate homography geometry (no fold/flip/extreme zoom)
    valid = False
    if H is not None and inliers >= 12:
        det = float(np.linalg.det(H[:2, :2]))
        if 0.3 <= det <= 3.3:
            valid = True
    if not valid:
        H = None
    return H, {
        "matches": len(good_cur),
        "inliers": inliers,
        "med_disp": round(med_disp, 2),
        "ms": round((time.monotonic() - t0) * 1000, 1),
    }


def main():
    ref_bgr = cv2.imread(str(DIR / "ref_task09_clean.png"))
    ref_rgb = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB)
    pts_ref, desc_ref = extract_rootsift(ref_rgb, upscale=2)
    print(f"Reference (disjoint Task 09) RootSIFT keypoints: {len(pts_ref)}")

    clean_t0 = cv2.cvtColor(cv2.imread(str(DIR / "clean_before.png")), cv2.COLOR_BGR2RGB)

    for pname in ["clean", "mild", "moderate", "severe", "severe_neg", "yaw40", "shift15"]:
        p = DIR / f"{pname}_before.png"
        if not p.exists():
            continue
        cur_rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        H, stats = match_and_estimate(cur_rgb, pts_ref, desc_ref)

        # Compute pixel MAE to unseen clean_t0 (diagnostic only!)
        mae_before = float(np.abs(cur_rgb.astype(np.float32) - clean_t0.astype(np.float32)).mean())
        shifted = (H is not None) and (stats["med_disp"] > 2.5)
        if shifted:
            rect = cv2.warpPerspective(
                cur_rgb, H, (cur_rgb.shape[1], cur_rgb.shape[0]),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
            )
            # Optional pass 2 refinement on rectified image
            H2, st2 = match_and_estimate(rect, pts_ref, desc_ref)
            if H2 is not None and st2["inliers"] >= 15:
                H_comb = H2 @ H
                if 0.3 <= float(np.linalg.det(H_comb[:2, :2])) <= 3.3:
                    H = H_comb
                    rect = cv2.warpPerspective(
                        cur_rgb, H, (cur_rgb.shape[1], cur_rgb.shape[0]),
                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
                    )
        else:
            rect = cur_rgb.copy()

        mae_after = float(np.abs(rect.astype(np.float32) - clean_t0.astype(np.float32)).mean())
        cv2.imwrite(str(OUT / f"{pname}_rect.png"), cv2.cvtColor(rect, cv2.COLOR_RGB2BGR))
        print(
            f"[{pname:10s}] shifted={str(shifted):5s} | matches={stats['matches']:3d} inliers={stats['inliers']:3d} "
            f"| med_disp={stats['med_disp']:5.1f}px | PixelMAE(to clean): {mae_before:5.1f} -> {mae_after:5.1f} "
            f"({mae_after-mae_before:+5.1f}) | {stats['ms']:.0f}ms"
        )


if __name__ == "__main__":
    main()
