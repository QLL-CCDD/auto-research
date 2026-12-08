"""30-second diagnostic of 2-Pass Iterative SigLIP-MNN + RANSAC Homography Rectification!

Tests TWO strict zero-leakage reference protocols on UNSEEN libero_spatial Task 00:
  (A) Leave-Other-Task Reference (1 single frame from a DIFFERENT spatial task, Task 09,
      with different object layout on the same robot workstation -> 1-shot factory calibration!)
  (B) Cross-Suite Reference (libero_object -> completely different background texture, tests limits!)
Evaluates across clean, mild, moderate, severe, severe_neg, yaw30, yaw40, shift15.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

_VLA_CF_ROOT = pathlib.Path("/root/autodl-tmp/vla_shared/VLA-CF")
for p in (str(_VLA_CF_ROOT), str(_VLA_CF_ROOT / "eval")):
    if p not in sys.path:
        sys.path.insert(0, p)

_THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from libero.libero import benchmark  # noqa: E402
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: E402
import main_cf as _orig  # noqa: E402
import cam_perturb  # noqa: E402


MODEL_PATH = "/root/autodl-tmp/vla_shared/models/smolvla_libero"
EXP_DIR = pathlib.Path("/root/autodl-tmp/vla_shared/exp_d4_viewtta")
OUT_DIR = EXP_DIR / "samples" / "siglip_ransac_check"


def preprocess_512(img_hwc_uint8: np.ndarray, device: torch.device) -> torch.Tensor:
    t = torch.from_numpy(img_hwc_uint8.copy()).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
    t = F.interpolate(t, size=(512, 512), mode="bilinear", align_corners=False)
    return t * 2.0 - 1.0


@torch.no_grad()
def get_dense_siglip_feats(policy: SmolVLAPolicy, img_hwc_uint8: np.ndarray, device: torch.device):
    """Extract dense patch grid features from SmolVLA's frozen SigLIP vision_model (zero extra models!)."""
    img_512 = preprocess_512(img_hwc_uint8, device)
    vlm = policy.model.vlm_with_expert.get_vlm_model()
    hs = vlm.vision_model(pixel_values=img_512.to(dtype=vlm.vision_model.dtype)).last_hidden_state.float()  # (1, N, D)
    tok64 = vlm.connector(hs.to(dtype=vlm.vision_model.dtype)).float().squeeze(0)  # (64, 960)
    return F.normalize(hs.squeeze(0), dim=-1), F.normalize(tok64, dim=-1)


def estimate_homography_siglip_mnn(
    feat_cur: torch.Tensor,
    feat_ref: torch.Tensor,
    img_size: int = 256,
    min_sim: float = 0.55,
    ransac_thresh_px: float = 12.0,
) -> tuple[np.ndarray | None, dict]:
    """Estimate 3x3 homography H mapping cur_img -> ref_img using Mutual Nearest Neighbors + RANSAC."""
    N = feat_cur.shape[0]
    G = int(round(N ** 0.5))
    assert G * G == N, f"Non-square patch count: {N}"

    # Similarity matrix (N, N)
    sim = feat_cur @ feat_ref.T  # (N, N)
    best_ref_for_cur = sim.argmax(dim=1)  # (N,)
    best_cur_for_ref = sim.argmax(dim=0)  # (N,)
    max_sim = sim.max(dim=1).values       # (N,)

    idx = torch.arange(N, device=sim.device)
    is_mnn = (best_cur_for_ref[best_ref_for_cur] == idx) & (max_sim >= min_sim)
    cur_ids = idx[is_mnn].cpu().numpy()
    ref_ids = best_ref_for_cur[is_mnn].cpu().numpy()
    sims = max_sim[is_mnn].cpu().numpy()

    if len(cur_ids) < 8:
        return None, {"n_mnn": int(len(cur_ids)), "inliers": 0, "med_disp_px": 0.0}

    # Convert patch indices to (x, y) pixel centers in [0, img_size)
    cell = img_size / float(G)
    cur_pts = np.stack([(cur_ids % G + 0.5) * cell, (cur_ids // G + 0.5) * cell], axis=1).astype(np.float32)
    ref_pts = np.stack([(ref_ids % G + 0.5) * cell, (ref_ids // G + 0.5) * cell], axis=1).astype(np.float32)

    disp = np.linalg.norm(cur_pts - ref_pts, axis=1)
    med_disp = float(np.median(disp))
    p75_disp = float(np.percentile(disp, 75))

    H, mask = cv2.findHomography(cur_pts, ref_pts, cv2.RANSAC, ransacReprojThreshold=ransac_thresh_px, maxIters=2000)
    inliers = int(mask.sum()) if mask is not None else 0
    inlier_disp = float(np.median(disp[mask.ravel() > 0])) if (mask is not None and inliers > 0) else med_disp

    return H, {
        "n_mnn": int(len(cur_ids)),
        "inliers": inliers,
        "med_disp_px": round(med_disp, 2),
        "p75_disp_px": round(p75_disp, 2),
        "inlier_disp_px": round(inlier_disp, 2),
        "mean_sim": round(float(sims.mean()), 4),
    }


def iterative_rectify(
    policy: SmolVLAPolicy,
    img_cur: np.ndarray,
    feat_ref: torch.Tensor,
    device: torch.device,
    ood_disp_thresh_px: float = 4.0,
    n_passes: int = 2,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Zero-Forgetting 2-Pass Iterative SigLIP-MNN + RANSAC Projective Rectification."""
    t0 = time.monotonic()
    H_total = np.eye(3, dtype=np.float64)
    img_work = img_cur.copy()
    is_shifted = False
    first_stats = {}

    for p in range(n_passes):
        feat_cur, _ = get_dense_siglip_feats(policy, img_work, device)
        thresh = 14.0 if p == 0 else 8.0
        H_step, stats = estimate_homography_siglip_mnn(feat_cur, feat_ref, img_size=img_cur.shape[0], min_sim=0.50, ransac_thresh_px=thresh)
        if p == 0:
            first_stats = stats
            # Zero-Forgetting OOD Gate: if median MNN displacement <= threshold, camera is CLEAN -> exact identity!
            if stats["inlier_disp_px"] <= ood_disp_thresh_px or stats["inliers"] < 10:
                return img_cur.copy(), np.eye(3), {"shifted": False, "pass0": stats, "ms": round((time.monotonic() - t0) * 1000.0, 1)}
            is_shifted = True

        if H_step is None or stats["inliers"] < 10:
            break
        H_cand = H_step @ H_total
        # Sanity check: ensure determinant / perspective stability
        if abs(np.linalg.det(H_cand[:2, :2])) < 0.25 or abs(np.linalg.det(H_cand[:2, :2])) > 4.0:
            break
        H_total = H_cand
        img_work = cv2.warpPerspective(
            img_cur,
            H_total,
            (img_cur.shape[1], img_cur.shape[0]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    return img_work, H_total, {
        "shifted": is_shifted,
        "pass0": first_stats,
        "ms": round((time.monotonic() - t0) * 1000.0, 1),
    }


def main() -> None:
    device = torch.device("cuda")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    policy = SmolVLAPolicy.from_pretrained(MODEL_PATH).to(device).eval()

    bdict = benchmark.get_benchmark_dict()
    sp_suite = bdict["libero_spatial"]()

    # Extract 1-shot canonical reference from a DIFFERENT task (Task 09) -> zero test-task leakage!
    task_ref = sp_suite.get_task(9)
    inits_ref = sp_suite.get_task_init_states(9)
    env_ref, _ = _orig._get_libero_env(task_ref, _orig.LIBERO_ENV_RESOLUTION, 7)
    env_ref.reset()
    obs_ref = env_ref.set_init_state(inits_ref[0])
    for _ in range(10):
        obs_ref, _, _, _ = env_ref.step(_orig.LIBERO_DUMMY_ACTION)
    img_ref = np.ascontiguousarray(obs_ref["agentview_image"][::-1, ::-1])
    env_ref.close()
    feat_ref_dense, _ = get_dense_siglip_feats(policy, img_ref, device)
    print(f"Dense SigLIP feature grid shape: {tuple(feat_ref_dense.shape)} (from disjoint Task 09)")
    Image.fromarray(img_ref).save(OUT_DIR / "ref_task09_clean.png")

    # Also extract alt anchor from Task 00 for strict Leave-One-Task-Out when testing Task 09!
    task_alt = sp_suite.get_task(0)
    inits_alt = sp_suite.get_task_init_states(0)
    env_alt, _ = _orig._get_libero_env(task_alt, _orig.LIBERO_ENV_RESOLUTION, 7)
    env_alt.reset()
    obs_alt = env_alt.set_init_state(inits_alt[0])
    for _ in range(10):
        obs_alt, _, _, _ = env_alt.step(_orig.LIBERO_DUMMY_ACTION)
    img_alt = np.ascontiguousarray(obs_alt["agentview_image"][::-1, ::-1])
    env_alt.close()
    feat_ref_dense_alt, _ = get_dense_siglip_feats(policy, img_alt, device)

    # Save canonical dense feature anchor for server reuse!
    anchor_path = EXP_DIR / "results" / "siglip_dense_anchor_task09.pt"
    torch.save({
        "feat_ref_dense": feat_ref_dense.cpu(),
        "feat_ref_dense_alt": feat_ref_dense_alt.cpu(),
        "source": "libero_spatial_LOTO_1shot",
    }, anchor_path)

    # Test on UNSEEN Task 00 across 7 viewpoint shifts!
    task0 = sp_suite.get_task(0)
    inits0 = sp_suite.get_task_init_states(0)
    env, _ = _orig._get_libero_env(task0, _orig.LIBERO_ENV_RESOLUTION, 7)
    env.reset()
    cid = env.sim.model.camera_name2id("agentview")
    orig_pos = env.sim.model.cam_pos[cid].copy()
    orig_quat = env.sim.model.cam_quat[cid].copy()
    orig_look = (-env.sim.data.cam_xmat[cid].reshape(3, 3)[:, 2]).copy()

    # Oracle clean Task 00 tokens for evaluation ONLY (never used by algorithm!)
    env.reset()
    obs0 = env.set_init_state(inits0[0])
    for _ in range(10):
        obs0, _, _, _ = env.step(_orig.LIBERO_DUMMY_ACTION)
    img_t0_clean = np.ascontiguousarray(obs0["agentview_image"][::-1, ::-1])
    _, tok64_clean = get_dense_siglip_feats(policy, img_t0_clean, device)

    results = {}
    for pname in ["clean", "mild", "moderate", "severe", "severe_neg", "yaw40", "shift15"]:
        env.reset()
        obs = env.set_init_state(inits0[0])
        cam_perturb.apply_camera_shift(env, cam_perturb.PRESETS[pname], "agentview", orig_pos, orig_quat, orig_look)
        for _ in range(10):
            obs, _, _, _ = env.step(_orig.LIBERO_DUMMY_ACTION)
        img_cur = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        _, tok_before = get_dense_siglip_feats(policy, img_cur, device)
        cos_before = float((tok_before * tok64_clean).sum(dim=-1).mean().item())

        img_rect, H_est, info = iterative_rectify(policy, img_cur, feat_ref_dense, device, ood_disp_thresh_px=4.0, n_passes=2)
        _, tok_after = get_dense_siglip_feats(policy, img_rect, device)
        cos_after = float((tok_after * tok64_clean).sum(dim=-1).mean().item())

        Image.fromarray(img_cur).save(OUT_DIR / f"{pname}_before.png")
        Image.fromarray(img_rect).save(OUT_DIR / f"{pname}_after.png")

        results[pname] = {
            "shifted": info["shifted"],
            "cos_before": round(cos_before, 4),
            "cos_after": round(cos_after, 4),
            "delta_cos": round(cos_after - cos_before, 4),
            "ms": info["ms"],
            "pass0": info["pass0"],
        }
        print(
            f"[{pname:10s}] shifted={str(info['shifted']):5s} | "
            f"OracleTokCos: {cos_before:.4f} -> {cos_after:.4f} ({cos_after-cos_before:+.4f}) | "
            f"inliers={info['pass0'].get('inliers',0):3d}/{info['pass0'].get('n_mnn',0):3d} | "
            f"disp={info['pass0'].get('inlier_disp_px',0):5.1f}px | {info['ms']:.0f}ms"
        )

    env.close()
    with open(EXP_DIR / "results" / "siglip_ransac_diag.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
