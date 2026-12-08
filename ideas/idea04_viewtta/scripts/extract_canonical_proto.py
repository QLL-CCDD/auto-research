"""Extract Source-Free Precision-Weighted Spatial Prototype from DISJOINT suite (libero_object)
and run a 30-second diagnostic test of 8-DoF Homography Rectification on libero_spatial shifted views.

Zero test-task data leakage: the canonical spatial prototype is extracted strictly from
`libero_object` (different objects & layout) and tested on `libero_spatial` (unseen tasks).
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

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
from view_tta_modules import HomographyRectifier  # noqa: E402


MODEL_PATH = "/root/autodl-tmp/vla_shared/models/smolvla_libero"
EXP_DIR = pathlib.Path("/root/autodl-tmp/vla_shared/exp_d4_viewtta")
PROTO_PATH = EXP_DIR / "results" / "canonical_proto_libero_object.pt"
SAMPLE_DIR = EXP_DIR / "samples" / "rectify_check"


def preprocess_for_siglip(img_hwc_uint8: np.ndarray, device: torch.device) -> torch.Tensor:
    """Match SmolVLA.prepare_images: HWC uint8 -> (1, 3, 512, 512) float32 in [-1, 1]."""
    t = torch.from_numpy(img_hwc_uint8.copy()).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
    t = F.interpolate(t, size=(512, 512), mode="bilinear", align_corners=False)
    return t * 2.0 - 1.0


def extract_siglip_tokens(policy: SmolVLAPolicy, img_512: torch.Tensor) -> torch.Tensor:
    """Extract (1, 64, 960) visual tokens from frozen SigLIP + connector (differentiable w.r.t. img_512!)."""
    return policy.model.vlm_with_expert.embed_image(img_512)


def main() -> None:
    t0 = time.monotonic()
    device = torch.device("cuda")
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    PROTO_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("Loading frozen SmolVLAPolicy for SigLIP prototype extraction...")
    policy = SmolVLAPolicy.from_pretrained(MODEL_PATH).to(device).eval()
    for p in policy.parameters():
        p.requires_grad_(False)

    # 1. Extract canonical spatial prototype from DISJOINT suite: libero_object (10 tasks x 2 init states = 20 frames)
    bdict = benchmark.get_benchmark_dict()
    obj_suite = bdict["libero_object"]()
    print(f"Extracting canonical prototype from DISJOINT suite libero_object ({obj_suite.n_tasks} tasks x 2 inits)...")

    token_list = []
    img_list = []
    for tid in range(obj_suite.n_tasks):
        task = obj_suite.get_task(tid)
        inits = obj_suite.get_task_init_states(tid)
        env, _ = _orig._get_libero_env(task, _orig.LIBERO_ENV_RESOLUTION, 7)
        for ep in range(min(2, len(inits))):
            env.reset()
            obs = env.set_init_state(inits[ep])
            for _ in range(5):
                obs, _, _, _ = env.step(_orig.LIBERO_DUMMY_ACTION)
            img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
            img_t = preprocess_for_siglip(img, device)
            with torch.no_grad():
                tok = extract_siglip_tokens(policy, img_t).float()  # (1, 64, 960)
            token_list.append(tok.squeeze(0).cpu())
            img_list.append(img.astype(np.float32) / 255.0)
        env.close()

    tokens = torch.stack(token_list, dim=0)  # (N, 64, D)
    tokens_norm = F.normalize(tokens, dim=-1)
    mu_norm = F.normalize(tokens_norm.mean(dim=0), dim=-1)  # (64, D)
    # Per-patch directional variance across different tasks/objects: 1 - mean cos similarity
    cos_to_mu = (tokens_norm * mu_norm.unsqueeze(0)).sum(dim=-1)  # (N, 64)
    patch_var = (1.0 - cos_to_mu).mean(dim=0).clamp(min=1e-4)  # (64,)

    # Precision weight: inverse variance (emphasizes static background, table frame, robot base!)
    raw_prec = 1.0 / (patch_var + 0.01)
    # Also slightly sharpen with power 1.5 so high-precision static anchor patches dominate
    prec_w = (raw_prec ** 1.5)
    prec_w = prec_w / prec_w.sum()  # sums to 1 over 64 patches

    # Also compute pixel-space static template for diagnostics (not even needed if SigLIP works!)
    imgs_arr = np.stack(img_list, axis=0)  # (N, 256, 256, 3)
    img_mu = torch.from_numpy(imgs_arr.mean(axis=0)).permute(2, 0, 1)  # (3, 256, 256)
    img_var = torch.from_numpy(imgs_arr.var(axis=0).mean(axis=-1))  # (256, 256)

    # Clean calibration score distribution on libero_object
    clean_losses = ((1.0 - cos_to_mu) * prec_w.unsqueeze(0)).sum(dim=-1)  # (N,)
    proto_payload = {
        "source_suite": "libero_object",
        "num_frames": int(tokens.shape[0]),
        "mu_norm": mu_norm,             # (64, D)
        "mu_raw": tokens.mean(dim=0),   # (64, D)
        "patch_var": patch_var,         # (64,)
        "prec_w": prec_w,               # (64,)
        "clean_loss_mean": float(clean_losses.mean().item()),
        "clean_loss_std": float(clean_losses.std().item()),
        "clean_loss_p95": float(torch.quantile(clean_losses, 0.95).item()),
        "img_mu": img_mu,
        "img_var": img_var,
    }
    torch.save(proto_payload, PROTO_PATH)
    print(f"Saved canonical prototype to {PROTO_PATH}")
    print(f"  libero_object clean PWA loss: mean={proto_payload['clean_loss_mean']:.4f}, std={proto_payload['clean_loss_std']:.4f}, p95={proto_payload['clean_loss_p95']:.4f}")
    print(f"  top-5 static patch weights (8x8): {prec_w.reshape(8,8).max(dim=1).values.tolist()}")

    # 2. Test on UNSEEN libero_spatial Task 00 across 5 shift presets!
    sp_suite = bdict["libero_spatial"]()
    task0 = sp_suite.get_task(0)
    inits0 = sp_suite.get_task_init_states(0)
    env, desc = _orig._get_libero_env(task0, _orig.LIBERO_ENV_RESOLUTION, 7)
    env.reset()
    cid = env.sim.model.camera_name2id("agentview")
    orig_pos = env.sim.model.cam_pos[cid].copy()
    orig_quat = env.sim.model.cam_quat[cid].copy()
    orig_look = (-env.sim.data.cam_xmat[cid].reshape(3, 3)[:, 2]).copy()

    mu_gpu = mu_norm.to(device)
    prec_gpu = prec_w.to(device)
    # Also prepare 256x256 clean spatial image for pixel-MSE comparison (diagnostic only!)
    env.reset()
    obs = env.set_init_state(inits0[0])
    for _ in range(10):
        obs, _, _, _ = env.step(_orig.LIBERO_DUMMY_ACTION)
    clean_sp_img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    clean_sp_t = preprocess_for_siglip(clean_sp_img, device)
    with torch.no_grad():
        clean_sp_tok = F.normalize(extract_siglip_tokens(policy, clean_sp_t).float().squeeze(0), dim=-1)

    report = {}
    for pname in ["clean", "mild", "moderate", "severe", "severe_neg"]:
        env.reset()
        obs = env.set_init_state(inits0[0])
        cam_perturb.apply_camera_shift(env, cam_perturb.PRESETS[pname], "agentview", orig_pos, orig_quat, orig_look)
        for _ in range(10):
            obs, _, _, _ = env.step(_orig.LIBERO_DUMMY_ACTION)
        img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        Image.fromarray(img).save(SAMPLE_DIR / f"{pname}_before.png")

        img_512 = preprocess_for_siglip(img, device)
        with torch.no_grad():
            tok0 = F.normalize(extract_siglip_tokens(policy, img_512).float().squeeze(0), dim=-1)
            pwa_before = float(((1.0 - (tok0 * mu_gpu).sum(dim=-1)) * prec_gpu).sum().item())
            oracle_cos_before = float((tok0 * clean_sp_tok).sum(dim=-1).mean().item())

        # Optimize 8-DoF HomographyRectifier using ONLY Source-Free PWA loss (zero oracle!)
        rect = HomographyRectifier().to(device)
        opt = torch.optim.Adam(rect.parameters(), lr=0.06)
        t_opt0 = time.monotonic()
        for step in range(25):
            opt.zero_grad(set_to_none=True)
            warped = rect(img_512)
            tok = F.normalize(extract_siglip_tokens(policy, warped).float().squeeze(0), dim=-1)
            loss_pwa = ((1.0 - (tok * mu_gpu).sum(dim=-1)) * prec_gpu).sum()
            loss = loss_pwa + 0.005 * rect.reg_loss()
            loss.backward()
            opt.step()
        opt_ms = (time.monotonic() - t_opt0) * 1000.0

        with torch.no_grad():
            warped_final = rect(img_512)
            tok1 = F.normalize(extract_siglip_tokens(policy, warped_final).float().squeeze(0), dim=-1)
            pwa_after = float(((1.0 - (tok1 * mu_gpu).sum(dim=-1)) * prec_gpu).sum().item())
            oracle_cos_after = float((tok1 * clean_sp_tok).sum(dim=-1).mean().item())
            w_vis = ((warped_final.squeeze(0).clamp(-1, 1) + 1.0) * 127.5).byte().permute(1, 2, 0).cpu().numpy()
            Image.fromarray(w_vis).resize((256, 256)).save(SAMPLE_DIR / f"{pname}_after_pwpr.png")

        params_dict = {k: round(float(v.item()), 4) for k, v in rect.get_bounded_params().items()}
        report[pname] = {
            "pwa_before": round(pwa_before, 4),
            "pwa_after": round(pwa_after, 4),
            "oracle_tok_cos_before": round(oracle_cos_before, 4),
            "oracle_tok_cos_after": round(oracle_cos_after, 4),
            "opt_25steps_ms": round(opt_ms, 1),
            "params": params_dict,
        }
        print(
            f"[{pname:10s}] PWA: {pwa_before:.4f} -> {pwa_after:.4f} | "
            f"OracleTokCos(to clean): {oracle_cos_before:.4f} -> {oracle_cos_after:.4f} | "
            f"opt={opt_ms:.0f}ms | theta={params_dict}"
        )

    env.close()
    with open(EXP_DIR / "results" / "pwpr_singleframe_diag.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"Done in {time.monotonic() - t0:.1f}s")


if __name__ == "__main__":
    main()
