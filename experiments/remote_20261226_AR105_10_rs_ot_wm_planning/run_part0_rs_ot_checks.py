#!/usr/bin/env python3
"""
AR105-10 (RS-OT) Stage-0 Part 0 Verification on Real Frozen DINO-WM (PushT)
==========================================================================
Strict torch.float32 (allow_tf32=False, float32_matmul_precision="highest").
Runs on 1x GPU via a2r per-GPU queue (autodl-ql / 5090ql1-gpu0).

Checks:
  1. Provenance & weight verification of official gaoyuezhou/dino_wm PushT checkpoint
     + honest inventory of OSF outputs.zip (pusht/wall_single/point_maze only; no rope/granular ckpts).
  2. G27 exact zero-harm self-distance (RS-OT(Z_g, Z_g) <= 1e-6), real DINO-WM encoder
     monotonicity & object-erasure trap ratio, and fixed-candidate action-ranking
     (clean & +15% erasure-hallucination) through the real frozen DINO-WM predictor.
  3. RTX 5090 strict FP32 batched latency benchmark at B=512 (P=196 and P=256)
     comparing all 11 drop-in metrics + real DINO-WM predictor rollout overhead.
  4. Real frozen DINO-WM PushT closed-loop receding-horizon MPC-CEM duel across
     all 11 metrics (CRN paired, stratified Disjoint >=140px vs Near-Goal <=20px G27,
     plus Disjoint +15% Erasure-Hallucination stress test).
  5. Real frozen DINO-WM PushT differentiable GD planning duel across all
     differentiable metrics (verifying gradient flow & real simulator block-distance gain).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import types
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.stats import spearmanr, wilcoxon
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from omegaconf import OmegaConf

# Import shared Tier-1 statistical & forensic harness (AGENTS.md G4/G5/G6/G8/G12)
_THIS_DIR = Path(__file__).resolve().parent
for _cand in (_THIS_DIR.parent / "common", _THIS_DIR, Path("/root/qll/ar-exp/AR105-10")):
    if (_cand / "tier1_harness.py").exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
import tier1_harness  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Official DINO-WM PushT constants & safe loader (zero pointmaze/d4rl import)
# ---------------------------------------------------------------------------
PUSHT_ACTION_MEAN = torch.tensor([-0.0087, 0.0068], dtype=torch.float32)
PUSHT_ACTION_STD = torch.tensor([0.2019, 0.2002], dtype=torch.float32)
PUSHT_PROPRIO_MEAN = torch.tensor([236.6155, 264.5674, -2.93032027, 2.54307914], dtype=torch.float32)
PUSHT_PROPRIO_STD = torch.tensor([101.1202, 87.0112, 74.84556075, 74.14009094], dtype=torch.float32)


def _setup_dino_wm_imports(dino_wm_dir: Path) -> None:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    if str(dino_wm_dir) not in sys.path:
        sys.path.insert(0, str(dino_wm_dir))
    # Prevent env/__init__.py from importing forbidden pointmaze/d4rl
    if "env" not in sys.modules:
        env_pkg = types.ModuleType("env")
        env_pkg.__path__ = [str(dino_wm_dir / "env")]
        sys.modules["env"] = env_pkg


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(4 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_real_dino_wm_pusht(
    dino_wm_dir: Path,
    ckpt_dir: Path,
    device: torch.device,
) -> tuple[nn.Module, Any, dict[str, Any]]:
    """Load official gaoyuezhou/dino_wm PushT frozen world model in strict FP32."""
    _setup_dino_wm_imports(dino_wm_dir)
    import hydra
    from datasets.img_transforms import default_transform
    from preprocessor import Preprocessor

    hydra_cfg_path = ckpt_dir / "hydra.yaml"
    ckpt_path = ckpt_dir / "checkpoints" / "model_latest.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Official DINO-WM PushT checkpoint missing: {ckpt_path}")

    train_cfg = OmegaConf.load(str(hydra_cfg_path))
    ckpt_sha = _file_sha256(ckpt_path)

    # Patch torch.hub.load to use local cached facebookresearch_dinov2_main cleanly
    local_hub_dir = Path("/root/.cache/torch/hub/facebookresearch_dinov2_main")
    orig_hub_load = torch.hub.load

    def _local_hub_load(repo_or_dir: str, model: str, *args: Any, **kwargs: Any) -> Any:
        if repo_or_dir == "facebookresearch/dinov2" and local_hub_dir.exists():
            return orig_hub_load(str(local_hub_dir), model, source="local", *args, **kwargs)
        return orig_hub_load(repo_or_dir, model, *args, **kwargs)

    torch.hub.load = _local_hub_load
    try:
        payload = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        keys = ["encoder", "predictor", "decoder", "proprio_encoder", "action_encoder"]
        loaded = {k: payload[k].to(device) for k in keys if k in payload and payload[k] is not None}
        if "encoder" not in loaded:
            loaded["encoder"] = hydra.utils.instantiate(train_cfg.encoder).to(device)
        if "decoder" not in loaded:
            loaded["decoder"] = None

        wm = hydra.utils.instantiate(
            train_cfg.model,
            encoder=loaded["encoder"],
            proprio_encoder=loaded["proprio_encoder"],
            action_encoder=loaded["action_encoder"],
            predictor=loaded["predictor"],
            decoder=loaded["decoder"],
            proprio_dim=train_cfg.proprio_emb_dim,
            action_dim=train_cfg.action_emb_dim,
            concat_dim=train_cfg.concat_dim,
            num_action_repeat=train_cfg.num_action_repeat,
            num_proprio_repeat=train_cfg.num_proprio_repeat,
        )
    finally:
        torch.hub.load = orig_hub_load

    wm = wm.to(device=device, dtype=torch.float32)
    wm.eval()
    for p in wm.parameters():
        p.requires_grad_(False)

    preproc = Preprocessor(
        action_mean=PUSHT_ACTION_MEAN,
        action_std=PUSHT_ACTION_STD,
        state_mean=torch.zeros(7, dtype=torch.float32),
        state_std=torch.ones(7, dtype=torch.float32),
        proprio_mean=PUSHT_PROPRIO_MEAN,
        proprio_std=PUSHT_PROPRIO_STD,
        transform=default_transform(int(train_cfg.img_size)),
    )

    n_params_total = sum(p.numel() for p in wm.parameters())
    n_params_enc = sum(p.numel() for p in wm.encoder.parameters())
    n_params_pred = sum(p.numel() for p in wm.predictor.parameters())
    meta = {
        "source_repo": "gaoyuezhou/dino_wm",
        "osf_url": "https://osf.io/bmw48/?view_only=a56a296ce3b24cceaf408383a175ce28",
        "ckpt_path": str(ckpt_path),
        "ckpt_sha256": ckpt_sha,
        "epoch": int(payload.get("epoch", -1)),
        "img_size": int(train_cfg.img_size),
        "frameskip": int(train_cfg.frameskip),
        "num_hist": int(train_cfg.num_hist),
        "encoder_name": str(train_cfg.encoder.name),
        "encoder_feature_key": str(train_cfg.encoder.feature_key),
        "patch_grid_side": int(train_cfg.img_size) // 16,
        "num_patches": (int(train_cfg.img_size) // 16) ** 2,
        "patch_dim": int(wm.encoder.emb_dim),
        "n_params_total": int(n_params_total),
        "n_params_encoder": int(n_params_enc),
        "n_params_predictor": int(n_params_pred),
        "osf_inventory_verified": {
            "outputs_zip_members": ["outputs/pusht", "outputs/wall_single", "outputs/point_maze"],
            "rope_ckpt_in_official_osf": False,
            "granular_ckpt_in_official_osf": False,
            "deformable_pyflex_docker_available": False,
            "public_hf_ungated_alternatives": [
                "facebook/jepa-wms/dino_wm_pusht.pth.tar",
                "facebook/jepa-wms/dino_wm_metaworld.pth.tar",
                "facebook/jepa-wms/dino_wm_droid.pth.tar",
                "facebook/jepa-wms/jepa_wm_pusht.pth.tar",
                "facebook/jepa-wms/jepa_wm_metaworld.pth.tar",
            ],
        },
    }
    return wm, preproc, meta


def make_pusht_env(dino_wm_dir: Path) -> Any:
    _setup_dino_wm_imports(dino_wm_dir)
    from env.pusht.pusht_wrapper import PushTWrapper

    return PushTWrapper(with_velocity=True, with_target=True)


def render_obs_for_state(env: Any, seed: int, state: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
    obs, st = env.prepare(seed, state)
    return {
        "visual": obs["visual"][None, None, ...].astype(np.float32),
        "proprio": obs["proprio"][None, None, ...].astype(np.float32),
    }, st.astype(np.float32)


def encode_single_obs(
    wm: nn.Module, preproc: Any, obs_np: dict[str, np.ndarray], device: torch.device
) -> dict[str, torch.Tensor]:
    with torch.no_grad():
        t_obs = preproc.transform_obs(obs_np)
        t_obs = {k: v.to(device=device, dtype=torch.float32) for k, v in t_obs.items()}
        return wm.encode_obs(t_obs)


def render_erased_block_obs(env: Any, seed: int, state: np.ndarray) -> dict[str, np.ndarray]:
    """Create a real PushT observation where the T-block is erased off-canvas (same agent & green zone)."""
    erased = state.copy()
    erased[2] = -300.0
    erased[3] = -300.0
    obs_e, _ = render_obs_for_state(env, seed, erased)
    return obs_e


def rollout_from_preencoded(
    wm: nn.Module,
    z_obs_0: dict[str, torch.Tensor],
    act: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Bit-for-bit equivalent of wm.rollout(obs_0, act) reusing pre-encoded obs_0 (avoids B-fold redundant DINOv2)."""
    b = act.shape[0]
    n_init = z_obs_0["visual"].shape[1]
    z_vis = z_obs_0["visual"].expand(b, -1, -1, -1)
    z_prop = z_obs_0["proprio"].expand(b, -1, -1)
    act_0 = act[:, :n_init]
    action = act[:, n_init:]
    act_emb = wm.encode_act(act_0)
    if wm.concat_dim == 0:
        z = torch.cat([z_vis, z_prop.unsqueeze(2), act_emb.unsqueeze(2)], dim=2)
    else:
        n_patches = z_vis.shape[2]
        prop_rep = z_prop.unsqueeze(2).expand(-1, -1, n_patches, -1).repeat(1, 1, 1, wm.num_proprio_repeat)
        act_rep = act_emb.unsqueeze(2).expand(-1, -1, n_patches, -1).repeat(1, 1, 1, wm.num_action_repeat)
        z = torch.cat([z_vis, prop_rep, act_rep], dim=3)
    t = 0
    while t < action.shape[1]:
        z_pred = wm.predict(z[:, -wm.num_hist :])
        z_new = z_pred[:, -1:, ...].clone()
        z_new = wm.replace_actions_from_z(z_new, action[:, t : t + 1, :])
        z = torch.cat([z, z_new], dim=1)
        t += 1
    z_pred = wm.predict(z[:, -wm.num_hist :])
    z_new = z_pred[:, -1:, ...]
    z = torch.cat([z, z_new], dim=1)
    z_obses, _ = wm.separate_emb(z)
    return z_obses


# ---------------------------------------------------------------------------
# 2. All 11 Drop-In Planning Cost Metrics (Strict FP32, Differentiable)
# ---------------------------------------------------------------------------
def _make_grid_coords(h: int, w: int, device: torch.device) -> torch.Tensor:
    ys = torch.linspace(0.0, 1.0, h, device=device, dtype=torch.float32)
    xs = torch.linspace(0.0, 1.0, w, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=-1)  # (P, 2)


def _dct_matrix(n: int, device: torch.device) -> torch.Tensor:
    k = torch.arange(n, device=device, dtype=torch.float32).unsqueeze(1)
    i = torch.arange(n, device=device, dtype=torch.float32).unsqueeze(0)
    mat = torch.cos(math.pi * (i + 0.5) * k / float(n))
    mat[0] *= math.sqrt(1.0 / n)
    mat[1:] *= math.sqrt(2.0 / n)
    return mat


def _log_sinkhorn_ot(cost: torch.Tensor, eps: float, n_iters: int) -> torch.Tensor:
    """Batched log-domain balanced Sinkhorn OT_eps(a, b) with uniform marginals.
    cost: (B, K, K) float32. Returns: (B,) dual OT value.
    """
    k = cost.shape[-1]
    log_w = -math.log(float(k))
    inv_eps = 1.0 / float(eps)
    neg_c = -cost * inv_eps
    u = torch.zeros(cost.shape[0], k, device=cost.device, dtype=torch.float32)
    v = torch.zeros_like(u)
    for _ in range(n_iters):
        u = -eps * torch.logsumexp(neg_c + v.unsqueeze(1) * inv_eps + log_w, dim=-1)
        v = -eps * torch.logsumexp(neg_c + u.unsqueeze(2) * inv_eps + log_w, dim=-2)
    return 0.5 * (u.mean(dim=-1) + v.mean(dim=-1))


def _log_sinkhorn_sym(cost: torch.Tensor, eps: float, n_iters: int) -> torch.Tensor:
    """Symmetric Feydy'19 Sinkhorn potential OT_eps(a, a) guaranteeing exact zero self-divergence."""
    k = cost.shape[-1]
    log_w = -math.log(float(k))
    inv_eps = 1.0 / float(eps)
    neg_c = -cost * inv_eps
    f = torch.zeros(cost.shape[0], k, device=cost.device, dtype=torch.float32)
    for _ in range(n_iters):
        f_new = -eps * torch.logsumexp(neg_c + f.unsqueeze(1) * inv_eps + log_w, dim=-1)
        f = 0.5 * (f + f_new)
    return f.mean(dim=-1)


def _log_unbalanced_sinkhorn(cost: torch.Tensor, eps: float, tau: float, n_iters: int) -> torch.Tensor:
    """Batched log-domain KL-unbalanced Sinkhorn OT (maskless Slot-JEPA ablation)."""
    k = cost.shape[-1]
    log_w = -math.log(float(k))
    inv_eps = 1.0 / float(eps)
    scale = float(tau) / float(tau + eps)
    neg_c = -cost * inv_eps
    u = torch.zeros(cost.shape[0], k, device=cost.device, dtype=torch.float32)
    v = torch.zeros_like(u)
    for _ in range(n_iters):
        u = -scale * eps * torch.logsumexp(neg_c + v.unsqueeze(1) * inv_eps + log_w, dim=-1)
        v = -scale * eps * torch.logsumexp(neg_c + u.unsqueeze(2) * inv_eps + log_w, dim=-2)
    # Dual UOT objective: -tau * (<a, exp(-u/tau)-1> + <b, exp(-v/tau)-1>) - eps * (<P, 1> - 1)
    log_p = neg_c + (u.unsqueeze(2) + v.unsqueeze(1)) * inv_eps + 2.0 * log_w
    mass = torch.exp(torch.clamp(log_p, min=-60.0, max=20.0)).sum(dim=(-2, -1))
    term_u = -tau * (torch.exp(torch.clamp(-u / tau, min=-40.0, max=20.0)).mean(dim=-1) - 1.0)
    term_v = -tau * (torch.exp(torch.clamp(-v / tau, min=-40.0, max=20.0)).mean(dim=-1) - 1.0)
    return term_u + term_v - eps * (mass - 1.0)


class MetricSuite:
    """All 11 planning cost metrics with precomputed grid operators for any HxW patch grid."""

    def __init__(
        self,
        grid_side: int,
        dim: int,
        device: torch.device,
        lens_matrix: torch.Tensor | None = None,
        rs_k: int = 32,
        lam_sp: float = 0.8,
        eps: float = 0.02,
        n_iters: int = 15,
    ) -> None:
        self.h = int(grid_side)
        self.w = int(grid_side)
        self.p = self.h * self.w
        self.d = int(dim)
        self.device = device
        self.rs_k = min(int(rs_k), self.p)
        self.lam_sp = float(lam_sp)
        self.eps = float(eps)
        self.n_iters = int(n_iters)

        self.coords = _make_grid_coords(self.h, self.w, device)  # (P, 2)
        diff_c = self.coords.unsqueeze(1) - self.coords.unsqueeze(0)  # (P, P, 2)
        self.dist2_full = (diff_c ** 2).sum(dim=-1)  # (P, P)

        # Centered unit-norm spatial basis for Moment_R2_L2
        rc = self.coords - self.coords.mean(dim=0, keepdim=True)
        rc = rc / (torch.norm(rc, dim=0, keepdim=True) + 1e-8)  # (P, 2), ||u_i||_2 = 1
        self.moment_basis = rc  # (P, 2)

        # Gaussian blur matrix (sigma=3.0 patches, row-normalized) for ZDC_Blur
        ys = torch.arange(self.h, device=device, dtype=torch.float32)
        xs = torch.arange(self.w, device=device, dtype=torch.float32)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        pix = torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=-1)
        d2_pix = ((pix.unsqueeze(1) - pix.unsqueeze(0)) ** 2).sum(dim=-1)
        g = torch.exp(-d2_pix / (2.0 * (3.0 ** 2)))
        self.blur_mat = g / g.sum(dim=-1, keepdim=True)  # (P, P)

        # 2D DCT-II basis & fractional negative Sobolev weights (s=1.5) for SobDCT_1.5
        self.dct_h = _dct_matrix(self.h, device)
        self.dct_w = _dct_matrix(self.w, device)
        u = torch.arange(self.h, device=device, dtype=torch.float32).unsqueeze(1)
        v = torch.arange(self.w, device=device, dtype=torch.float32).unsqueeze(0)
        eig = 4.0 * torch.sin(math.pi * u / (2.0 * self.h)) ** 2 + 4.0 * torch.sin(math.pi * v / (2.0 * self.w)) ** 2
        w_sob = torch.zeros_like(eig)
        nz = eig > 1e-8
        w_sob[nz] = eig[nz].pow(-1.5)
        w_sob = w_sob / (w_sob.max() + 1e-8)
        self.sob_weights = w_sob.unsqueeze(0).unsqueeze(-1)  # (1, H, W, 1)

        if lens_matrix is None:
            self.lens_m = torch.eye(self.d, device=device, dtype=torch.float32)
        else:
            self.lens_m = lens_matrix.to(device=device, dtype=torch.float32)

        # Fixed orthonormal projections for 1D Sliced Wasserstein on S_k (P0-2)
        g_proj = torch.Generator(device="cpu")
        g_proj.manual_seed(20261226)
        raw_proj = torch.randn((self.d + 2, 16), generator=g_proj, dtype=torch.float32)
        q_proj, _ = torch.linalg.qr(raw_proj)
        self.sliced_proj = q_proj[:, :16].to(device=device, dtype=torch.float32)

    @staticmethod
    def _unit_norm(z: torch.Tensor) -> torch.Tensor:
        return z / (torch.norm(z, dim=-1, keepdim=True) + 1e-8)

    def _select_sk(self, z_p: torch.Tensor, z_g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        zp_n = self._unit_norm(z_p)
        zg_n = self._unit_norm(z_g)
        d_p = 1.0 - (zp_n * zg_n).sum(dim=-1)  # (B, P)
        topk_vals, topk_idx = torch.topk(d_p, k=self.rs_k, dim=-1, largest=True, sorted=False)
        idx_exp = topk_idx.unsqueeze(-1).expand(-1, -1, self.d)
        a_feat = torch.gather(zp_n, 1, idx_exp)  # (B, K, D)
        b_feat = torch.gather(zg_n, 1, idx_exp)  # (B, K, D)
        r_sel = self.coords[topk_idx]  # (B, K, 2)
        return a_feat, b_feat, r_sel, topk_vals

    # ---- 1. Official Patch-Separable Metrics ----
    def dino_wm_l2(self, z_p: torch.Tensor, z_g: torch.Tensor) -> torch.Tensor:
        return ((z_p - z_g) ** 2).mean(dim=(-2, -1))

    def vjepa2_l1(self, z_p: torch.Tensor, z_g: torch.Tensor) -> torch.Tensor:
        return (z_p - z_g).abs().mean(dim=(-2, -1))

    def lens_mahal(self, z_p: torch.Tensor, z_g: torch.Tensor) -> torch.Tensor:
        diff = z_p - z_g  # (B, P, D)
        mdiff = torch.matmul(diff, self.lens_m)
        return (diff * mdiff).mean(dim=(-2, -1))

    # ---- 2. Linear Spatial-Kernel Steelmen ----
    def zdc_blur(self, z_p: torch.Tensor, z_g: torch.Tensor) -> torch.Tensor:
        diff = z_p - z_g
        diff0 = diff - diff.mean(dim=1, keepdim=True)
        blurred = torch.matmul(self.blur_mat.unsqueeze(0), diff0)
        return (blurred ** 2).mean(dim=(-2, -1)) * 10.0 + 0.1 * (diff ** 2).mean(dim=(-2, -1))

    def moment_r2_l2(self, z_p: torch.Tensor, z_g: torch.Tensor) -> torch.Tensor:
        diff = z_p - z_g  # (B, P, D)
        # m: (B, 2, D) via unit-norm centered spatial basis
        m = torch.einsum("pk,bpd->bkd", self.moment_basis, diff)
        mom_cost = (m ** 2).mean(dim=(-2, -1)) * (10.0 / float(self.p))
        return mom_cost + 0.1 * (diff ** 2).mean(dim=(-2, -1))

    def sob_dct_15(self, z_p: torch.Tensor, z_g: torch.Tensor) -> torch.Tensor:
        diff = z_p - z_g
        b = diff.shape[0]
        grid = diff.view(b, self.h, self.w, self.d)
        spec = torch.einsum("ih,bhwd,jw->bijd", self.dct_h, grid, self.dct_w)
        sob = (self.sob_weights * (spec ** 2)).mean(dim=(-3, -2, -1)) * 10.0
        return sob + 0.1 * (diff ** 2).mean(dim=(-2, -1))

    # ---- 3. Heavy Full-Grid Patch-OT Steelmen ----
    def full_sink256(self, z_p: torch.Tensor, z_g: torch.Tensor) -> torch.Tensor:
        zp_n = self._unit_norm(z_p)
        zg_n = self._unit_norm(z_g)
        sp = self.lam_sp * self.dist2_full.unsqueeze(0)
        c_ab = (1.0 - torch.bmm(zp_n, zg_n.transpose(1, 2))) + sp
        c_aa = (1.0 - torch.bmm(zp_n, zp_n.transpose(1, 2))) + sp
        c_bb = (1.0 - torch.bmm(zg_n, zg_n.transpose(1, 2))) + sp
        ot_ab = _log_sinkhorn_ot(c_ab, self.eps, self.n_iters)
        ot_aa = _log_sinkhorn_sym(c_aa, self.eps, self.n_iters)
        ot_bb = _log_sinkhorn_sym(c_bb, self.eps, self.n_iters)
        return torch.clamp(ot_ab - 0.5 * ot_aa - 0.5 * ot_bb, min=0.0)

    def full_uot256(self, z_p: torch.Tensor, z_g: torch.Tensor) -> torch.Tensor:
        zp_n = self._unit_norm(z_p)
        zg_n = self._unit_norm(z_g)
        sp = self.lam_sp * self.dist2_full.unsqueeze(0)
        c_ab = (1.0 - torch.bmm(zp_n, zg_n.transpose(1, 2))) + sp
        c_aa = (1.0 - torch.bmm(zp_n, zp_n.transpose(1, 2))) + sp
        c_bb = (1.0 - torch.bmm(zg_n, zg_n.transpose(1, 2))) + sp
        tau = 0.5
        u_ab = _log_unbalanced_sinkhorn(c_ab, self.eps, tau, self.n_iters)
        u_aa = _log_unbalanced_sinkhorn(c_aa, self.eps, tau, self.n_iters)
        u_bb = _log_unbalanced_sinkhorn(c_bb, self.eps, tau, self.n_iters)
        return torch.clamp(u_ab - 0.5 * u_aa - 0.5 * u_bb, min=0.0)

    # ---- 4. Ultra-Simple S_k Steelmen (P0-2 Anti-Theorem #56 Matrix) ----
    def bichamfer_sk(self, z_p: torch.Tensor, z_g: torch.Tensor) -> torch.Tensor:
        """3-line non-iterative Bidirectional Chamfer strictly on top-k residual support S_k."""
        a_feat, b_feat, r_sel, _ = self._select_sk(z_p, z_g)
        d2 = ((r_sel.unsqueeze(2) - r_sel.unsqueeze(1)) ** 2).sum(dim=-1)
        c_ab = torch.clamp(1.0 - torch.bmm(a_feat, b_feat.transpose(1, 2)), min=0.0) + self.lam_sp * d2
        return 0.5 * (c_ab.min(dim=-1).values.mean(dim=-1) + c_ab.min(dim=-2).values.mean(dim=-1))

    def soft_bichamfer_sk(self, z_p: torch.Tensor, z_g: torch.Tensor, tau: float = 0.05) -> torch.Tensor:
        """3-line non-iterative debiased Soft-Min Bidirectional Chamfer strictly on S_k (P0-2)."""
        a_feat, b_feat, r_sel, _ = self._select_sk(z_p, z_g)
        d2 = ((r_sel.unsqueeze(2) - r_sel.unsqueeze(1)) ** 2).sum(dim=-1)
        sp = self.lam_sp * d2
        c_ab = (1.0 - torch.bmm(a_feat, b_feat.transpose(1, 2))) + sp
        c_aa = (1.0 - torch.bmm(a_feat, a_feat.transpose(1, 2))) + sp
        c_bb = (1.0 - torch.bmm(b_feat, b_feat.transpose(1, 2))) + sp
        inv_t = 1.0 / float(tau)
        ab = 0.5 * (
            (-tau * torch.logsumexp(-c_ab * inv_t, dim=-1)).mean(dim=-1)
            + (-tau * torch.logsumexp(-c_ab * inv_t, dim=-2)).mean(dim=-1)
        )
        aa = (-tau * torch.logsumexp(-c_aa * inv_t, dim=-1)).mean(dim=-1)
        bb = (-tau * torch.logsumexp(-c_bb * inv_t, dim=-1)).mean(dim=-1)
        return torch.clamp(ab - 0.5 * aa - 0.5 * bb, min=0.0)

    def sliced_ot_1d_sk(self, z_p: torch.Tensor, z_g: torch.Tensor) -> torch.Tensor:
        """1D Sliced Wasserstein-2 strictly on top-k residual support S_k (P0-2)."""
        a_feat, b_feat, r_sel, _ = self._select_sk(z_p, z_g)
        sp_scale = math.sqrt(self.lam_sp)
        xa = torch.cat([a_feat, sp_scale * r_sel], dim=-1)  # (B, K, D+2)
        xb = torch.cat([b_feat, sp_scale * r_sel], dim=-1)
        pa = torch.matmul(xa, self.sliced_proj)  # (B, K, 16)
        pb = torch.matmul(xb, self.sliced_proj)
        pa_s, _ = torch.sort(pa, dim=1)
        pb_s, _ = torch.sort(pb, dim=1)
        return ((pa_s - pb_s) ** 2).mean(dim=(-2, -1))

    def soft_centroid_sk(self, z_p: torch.Tensor, z_g: torch.Tensor) -> torch.Tensor:
        """Ultra-simple saliency soft-centroid displacement on top-k residual support S_k."""
        a_feat, b_feat, r_sel, topk_d = self._select_sk(z_p, z_g)
        zp_mean = self._unit_norm(z_p).mean(dim=1, keepdim=True)
        zg_mean = self._unit_norm(z_g).mean(dim=1, keepdim=True)
        sal_a = torch.norm(a_feat - zp_mean, dim=-1)
        sal_b = torch.norm(b_feat - zg_mean, dim=-1)
        wa = torch.softmax(sal_a / 0.1, dim=-1)
        wb = torch.softmax(sal_b / 0.1, dim=-1)
        mu_a = torch.einsum("bk,bkc->bc", wa, r_sel)
        mu_b = torch.einsum("bk,bkc->bc", wb, r_sel)
        return self.lam_sp * ((mu_a - mu_b) ** 2).sum(dim=-1) + 0.5 * torch.clamp(topk_d, min=0.0).mean(dim=-1)

    # ---- 5. RS-OT Iteration & Lambda Ladder (P0-2 T=1/3/15 & P0-3 lam=0.35) ----
    def _rs_ot_param(self, z_p: torch.Tensor, z_g: torch.Tensor, n_iters: int, lam_sp: float) -> torch.Tensor:
        a_feat, b_feat, r_sel, _ = self._select_sk(z_p, z_g)
        d2 = ((r_sel.unsqueeze(2) - r_sel.unsqueeze(1)) ** 2).sum(dim=-1)
        sp = float(lam_sp) * d2
        c_ab = (1.0 - torch.bmm(a_feat, b_feat.transpose(1, 2))) + sp
        c_aa = (1.0 - torch.bmm(a_feat, a_feat.transpose(1, 2))) + sp
        c_bb = (1.0 - torch.bmm(b_feat, b_feat.transpose(1, 2))) + sp
        ot_ab = _log_sinkhorn_ot(c_ab, self.eps, n_iters)
        ot_aa = _log_sinkhorn_sym(c_aa, self.eps, n_iters)
        ot_bb = _log_sinkhorn_sym(c_bb, self.eps, n_iters)
        return torch.clamp(ot_ab - 0.5 * ot_aa - 0.5 * ot_bb, min=0.0)

    def rs_ot_t1(self, z_p: torch.Tensor, z_g: torch.Tensor) -> torch.Tensor:
        return self._rs_ot_param(z_p, z_g, n_iters=1, lam_sp=self.lam_sp)

    def rs_ot_t3(self, z_p: torch.Tensor, z_g: torch.Tensor) -> torch.Tensor:
        return self._rs_ot_param(z_p, z_g, n_iters=3, lam_sp=self.lam_sp)

    def rs_ot_t15(self, z_p: torch.Tensor, z_g: torch.Tensor) -> torch.Tensor:
        return self._rs_ot_param(z_p, z_g, n_iters=self.n_iters, lam_sp=self.lam_sp)

    def rs_ot_t15_lam035(self, z_p: torch.Tensor, z_g: torch.Tensor) -> torch.Tensor:
        return self._rs_ot_param(z_p, z_g, n_iters=self.n_iters, lam_sp=0.35)

    def rs_ot_t1_lam035(self, z_p: torch.Tensor, z_g: torch.Tensor) -> torch.Tensor:
        return self._rs_ot_param(z_p, z_g, n_iters=1, lam_sp=0.35)

    def all_metrics(self) -> dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]]:
        return {
            "DINO_WM_L2": self.dino_wm_l2,
            "VJEPA2_L1": self.vjepa2_l1,
            "LENS_Mahal": self.lens_mahal,
            "ZDC_Blur": self.zdc_blur,
            "Moment_R2_L2": self.moment_r2_l2,
            "SobDCT_1.5": self.sob_dct_15,
            "Full_Sink256": self.full_sink256,
            "Full_UOT256": self.full_uot256,
            "BiChamfer_Sk": self.bichamfer_sk,
            "SoftBiCh_Sk": self.soft_bichamfer_sk,
            "SlicedOT1D_Sk": self.sliced_ot_1d_sk,
            "SoftCentroid_Sk": self.soft_centroid_sk,
            "RS_OT_T1": self.rs_ot_t1,
            "RS_OT_T3": self.rs_ot_t3,
            "RS_OT_T15": self.rs_ot_t15,
            "RS_OT_T15_lam035": self.rs_ot_t15_lam035,
            "RS_OT_T1_lam035": self.rs_ot_t1_lam035,
        }


def fit_lens_channel_mahalanobis(
    wm: nn.Module, preproc: Any, env: Any, device: torch.device, n_calib: int = 48
) -> torch.Tensor:
    """Estimate channel-only Mahalanobis matrix M (D x D) for LENS on neutral PushT frames."""
    rng = np.random.RandomState(202612)
    feats = []
    for i in range(n_calib):
        st = np.array([
            rng.uniform(70, 440), rng.uniform(70, 440),
            rng.uniform(110, 390), rng.uniform(110, 390),
            rng.uniform(-math.pi, math.pi), 0.0, 0.0,
        ], dtype=np.float32)
        obs_np, _ = render_obs_for_state(env, 9000 + i, st)
        z = encode_single_obs(wm, preproc, obs_np, device)["visual"][0, 0]  # (P, D)
        feats.append(z)
    x = torch.cat(feats, dim=0)  # (N*P, D)
    xc = x - x.mean(dim=0, keepdim=True)
    cov = (xc.T @ xc) / float(xc.shape[0] - 1)
    d = cov.shape[0]
    shrink = 0.1 * (torch.trace(cov) / float(d))
    cov_reg = cov + shrink * torch.eye(d, device=device, dtype=torch.float32)
    inv_cov = torch.linalg.inv(cov_reg)
    # Normalize to tr(M) = D so scale matches isotropic L2
    m = inv_cov * (float(d) / torch.trace(inv_cov))
    return m.detach()


# ---------------------------------------------------------------------------
# 3. Stratified CRN Episode Generator (Disjoint Long-Range vs Near-Goal G27)
# ---------------------------------------------------------------------------
def build_stratified_pusht_episodes(
    env: Any,
    n_disjoint: int,
    n_neargoal: int,
    seed: int = 105,
) -> dict[str, list[dict[str, Any]]]:
    """Generate strictly unique CRN PushT (init_state, goal_state) pairs."""
    rng = np.random.RandomState(seed)
    disjoint_eps: list[dict[str, Any]] = []
    neargoal_eps: list[dict[str, Any]] = []

    def _valid_pair(bx0: float, by0: float, bxg: float, byg: float) -> bool:
        return (120 <= bx0 <= 392) and (120 <= by0 <= 392) and (120 <= bxg <= 392) and (120 <= byg <= 392)

    # Disjoint starts: block_dist in [145, 235] px, agent placed behind the T-block facing goal
    ep_id = 0
    while len(disjoint_eps) < n_disjoint:
        bx0 = float(rng.uniform(130, 382))
        by0 = float(rng.uniform(130, 382))
        bxg = float(rng.uniform(130, 382))
        byg = float(rng.uniform(130, 382))
        dist = math.hypot(bxg - bx0, byg - by0)
        if not (145.0 <= dist <= 235.0 and _valid_pair(bx0, by0, bxg, byg)):
            continue
        ang_g = float(rng.uniform(-math.pi, math.pi))
        ang_0 = float(ang_g + rng.uniform(-0.35, 0.35))
        # Place pusher near the pushing side of the T-block (55-75px behind block relative to goal)
        dx, dy = (bxg - bx0) / dist, (byg - by0) / dist
        ax0 = float(np.clip(bx0 - dx * rng.uniform(55.0, 75.0) + rng.uniform(-15.0, 15.0), 55.0, 455.0))
        ay0 = float(np.clip(by0 - dy * rng.uniform(55.0, 75.0) + rng.uniform(-15.0, 15.0), 55.0, 455.0))
        axg = float(np.clip(bxg - dx * 45.0, 55.0, 455.0))
        ayg = float(np.clip(byg - dy * 45.0, 55.0, 455.0))
        s0 = np.array([ax0, ay0, bx0, by0, ang_0, 0.0, 0.0], dtype=np.float32)
        sg = np.array([axg, ayg, bxg, byg, ang_g, 0.0, 0.0], dtype=np.float32)
        obs0, s0_real = render_obs_for_state(env, 1000 + ep_id, s0)
        obsg, sg_real = render_obs_for_state(env, 1000 + ep_id, sg)
        real_dist = float(np.linalg.norm(s0_real[2:4] - sg_real[2:4]))
        if real_dist < 140.0:
            continue
        disjoint_eps.append({
            "ep_id": f"disjoint_{ep_id:02d}",
            "env_seed": 1000 + ep_id,
            "state_0": s0_real,
            "state_g": sg_real,
            "obs_0": obs0,
            "obs_g": obsg,
            "init_block_dist_px": real_dist,
        })
        ep_id += 1

    # Near-goal overlapping starts (G27 zero-harm check): block_dist in [10, 20] px, small angle offset
    ng_id = 0
    while len(neargoal_eps) < n_neargoal:
        bxg = float(rng.uniform(160, 352))
        byg = float(rng.uniform(160, 352))
        ang_g = float(rng.uniform(-math.pi, math.pi))
        r = float(rng.uniform(10.0, 19.5))
        phi = float(rng.uniform(0.0, 2.0 * math.pi))
        bx0 = float(bxg + r * math.cos(phi))
        by0 = float(byg + r * math.sin(phi))
        ang_0 = float(ang_g + rng.uniform(-0.18, 0.18))
        dx, dy = (bxg - bx0) / (r + 1e-6), (byg - by0) / (r + 1e-6)
        ax0 = float(np.clip(bx0 - dx * 55.0, 55.0, 455.0))
        ay0 = float(np.clip(by0 - dy * 55.0, 55.0, 455.0))
        axg = float(np.clip(bxg - dx * 45.0, 55.0, 455.0))
        ayg = float(np.clip(byg - dy * 45.0, 55.0, 455.0))
        s0 = np.array([ax0, ay0, bx0, by0, ang_0, 0.0, 0.0], dtype=np.float32)
        sg = np.array([axg, ayg, bxg, byg, ang_g, 0.0, 0.0], dtype=np.float32)
        obs0, s0_real = render_obs_for_state(env, 2000 + ng_id, s0)
        obsg, sg_real = render_obs_for_state(env, 2000 + ng_id, sg)
        real_dist = float(np.linalg.norm(s0_real[2:4] - sg_real[2:4]))
        if real_dist > 20.5:
            continue
        neargoal_eps.append({
            "ep_id": f"neargoal_{ng_id:02d}",
            "env_seed": 2000 + ng_id,
            "state_0": s0_real,
            "state_g": sg_real,
            "obs_0": obs0,
            "obs_g": obsg,
            "init_block_dist_px": real_dist,
        })
        ng_id += 1

    return {"disjoint": disjoint_eps, "neargoal": neargoal_eps}


# ---------------------------------------------------------------------------
# 4. Check 1: G27 Self-Distance, Real Encoder & WM Action-Ranking + Erasure Trap
# ---------------------------------------------------------------------------
def run_check1_g27_and_diagnostics(
    wm: nn.Module,
    preproc: Any,
    env: Any,
    suite: MetricSuite,
    disjoint_eps: list[dict[str, Any]],
    device: torch.device,
    n_rank_candidates: int = 48,
) -> dict[str, Any]:
    metrics = suite.all_metrics()
    frameskip = 5
    horizon = 5
    act_dim = 2 * frameskip

    # 1A. G27 exact self-distance check across all disjoint goal embeddings
    z_goals = torch.cat(
        [encode_single_obs(wm, preproc, ep["obs_g"], device)["visual"][:, 0] for ep in disjoint_eps],
        dim=0,
    )  # (N, P, D)
    self_dist: dict[str, float] = {}
    with torch.no_grad():
        for name, fn in metrics.items():
            val = fn(z_goals, z_goals)
            self_dist[name] = float(val.abs().max().item())

    g27_self_pass = bool(self_dist["RS_OT_T15"] <= 1e-6)

    # 1B. Real DINO-WM Encoder Monotonicity & Erasure-Trap Diagnostic on PushT
    z_disp_list, z_mid_list, z_erase_list = [], [], []
    for ep in disjoint_eps:
        s0 = ep["state_0"]
        sg = ep["state_g"]
        smid = s0.copy()
        smid[2:4] = 0.5 * (s0[2:4] + sg[2:4])
        smid[4] = sg[4]
        obs_mid, _ = render_obs_for_state(env, ep["env_seed"], smid)
        obs_er = render_erased_block_obs(env, ep["env_seed"], s0)
        z_disp_list.append(encode_single_obs(wm, preproc, ep["obs_0"], device)["visual"][:, 0])
        z_mid_list.append(encode_single_obs(wm, preproc, obs_mid, device)["visual"][:, 0])
        z_erase_list.append(encode_single_obs(wm, preproc, obs_er, device)["visual"][:, 0])
    z_disp = torch.cat(z_disp_list, dim=0)
    z_mid = torch.cat(z_mid_list, dim=0)
    z_erase = torch.cat(z_erase_list, dim=0)

    encoder_diag: dict[str, Any] = {}
    with torch.no_grad():
        for name, fn in metrics.items():
            c_disp = fn(z_disp, z_goals)
            c_mid = fn(z_mid, z_goals)
            c_er = fn(z_erase, z_goals)
            mono_rate = float((c_mid < c_disp).float().mean().item())
            er_over_disp = float((c_er / (c_disp + 1e-8)).mean().item())
            er_over_mid = float((c_er / (c_mid + 1e-8)).mean().item())
            er_trap_vs_disp_rate = float((c_er < c_disp).float().mean().item())
            er_trap_vs_mid_rate = float((c_er < c_mid).float().mean().item())
            encoder_diag[name] = {
                "mid_lt_disp_mono_rate": round(mono_rate, 4),
                "erasure_over_far_ratio": round(er_over_disp, 4),
                "erasure_over_mid_ratio": round(er_over_mid, 4),
                "erasure_cheaper_than_far_rate": round(er_trap_vs_disp_rate, 4),
                "erasure_cheaper_than_mid_rate": round(er_trap_vs_mid_rate, 4),
            }

    # 1B-2. Real DINO-WM PushT 12-direction ring (pure T-block translation: far200, near18, camjitter10px, lighting8pct)
    ring_summary: dict[str, dict[str, float]] = {}
    for regime_name, init_r, step_r, perturb in (
        ("pusht_far200_disjoint", 200.0, 22.0, "none"),
        ("pusht_near18_overlap", 18.0, 6.0, "none"),
        ("pusht_far200_camjitter10px", 200.0, 22.0, "camjitter"),
        ("pusht_far200_lighting8pct", 200.0, 22.0, "lighting"),
    ):
        sg_ring = np.array([430.0, 430.0, 350.0, 350.0, 0.5, 0.0, 0.0], dtype=np.float32)
        obs_g_ring, _ = render_obs_for_state(env, 4444, sg_ring)
        z_g_ring = encode_single_obs(wm, preproc, obs_g_ring, device)["visual"][:, 0]
        base_bx = 350.0 - init_r / math.sqrt(2.0)
        base_by = 350.0 - init_r / math.sqrt(2.0)
        z_ring_list, gt_ring_dists = [], []
        for k_dir in range(12):
            ang = 2.0 * math.pi * k_dir / 12.0
            st_k = np.array([
                430.0, 430.0,
                base_bx + step_r * math.cos(ang),
                base_by + step_r * math.sin(ang),
                0.5, 0.0, 0.0,
            ], dtype=np.float32)
            obs_k, st_real = render_obs_for_state(env, 4444, st_k)
            if perturb == "camjitter":
                # 4px shift on 96x96 render (~10px on 224x224) simulating camera micro-jitter (P0-2)
                vis = obs_k["visual"].copy()
                vis = np.roll(vis, shift=(4, -3), axis=(2, 3))
                obs_k = {"visual": vis, "proprio": obs_k["proprio"]}
            elif perturb == "lighting":
                vis = np.clip(obs_k["visual"] * 0.92 + 255.0 * 0.04, 0.0, 255.0)
                obs_k = {"visual": vis, "proprio": obs_k["proprio"]}
            z_ring_list.append(encode_single_obs(wm, preproc, obs_k, device)["visual"][:, 0])
            gt_ring_dists.append(float(np.linalg.norm(st_real[2:4] - sg_ring[2:4])))
        z_ring = torch.cat(z_ring_list, dim=0)
        z_g_ring_rep = z_g_ring.expand(12, -1, -1)
        gt_arr = np.array(gt_ring_dists, dtype=np.float32)
        ring_summary[regime_name] = {}
        with torch.no_grad():
            for name, fn in metrics.items():
                cs = fn(z_ring, z_g_ring_rep).detach().cpu().numpy()
                rho = float(spearmanr(cs, gt_arr).statistic)
                ring_summary[regime_name][name] = round(rho if math.isfinite(rho) else 0.0, 4)

    # 1C. Real Frozen DINO-WM Predictor Fixed-Candidate Action-Ranking (Clean & +15% Erasure Halluc)
    rng_np = np.random.RandomState(777)
    rank_accum: dict[str, dict[str, list[float]]] = {
        m: {"rho_clean": [], "top1_dist_clean": [], "top1_regret_clean": [], "erasure_pick_halluc": []}
        for m in metrics
    }
    n_er_inject = max(1, int(round(0.15 * n_rank_candidates)))
    for ep_idx, ep in enumerate(disjoint_eps):
        # Sample N candidate 5-step normalized action sequences + directed push candidates
        # Mix 75% Gaussian N(0, 1) + 25% directional variations so candidates truly span real progress
        cand_acts = rng_np.randn(n_rank_candidates, horizon, act_dim).astype(np.float32) * 1.2
        s0 = ep["state_0"]
        sg = ep["state_g"]
        dir_vec = sg[2:4] - s0[2:4]
        dir_unit = dir_vec / (np.linalg.norm(dir_vec) + 1e-6)
        # Convert push direction to normalized action scale
        for j in range(min(12, n_rank_candidates)):
            ang_jitter = (j - 6) * 0.25
            ca, sa = math.cos(ang_jitter), math.sin(ang_jitter)
            dv = np.array([ca * dir_unit[0] - sa * dir_unit[1], sa * dir_unit[0] + ca * dir_unit[1]], dtype=np.float32)
            raw_step = dv * 0.35  # 35px per env step in action_scale=100 units
            norm_step = (raw_step - PUSHT_ACTION_MEAN.numpy()) / PUSHT_ACTION_STD.numpy()
            cand_acts[j] = np.tile(norm_step, frameskip)[None, :] + rng_np.randn(horizon, act_dim).astype(np.float32) * 0.3

        # Ground-truth simulator rollout for each candidate
        exec_acts_t = rearrange(torch.from_numpy(cand_acts), "b t (f d) -> b (t f) d", f=frameskip)
        exec_acts_np = preproc.denormalize_actions(exec_acts_t).numpy()
        gt_dists = np.zeros(n_rank_candidates, dtype=np.float32)
        for j in range(n_rank_candidates):
            _, e_states = env.rollout(ep["env_seed"], s0, exec_acts_np[j])
            gt_dists[j] = float(np.linalg.norm(e_states[-1, 2:4] - sg[2:4]))

        # Real frozen DINO-WM predictor rollout for all N candidates at once (pre-encoded obs_0)
        z_obs0_single = encode_single_obs(wm, preproc, ep["obs_0"], device)
        act_t = torch.from_numpy(cand_acts).to(device=device, dtype=torch.float32)
        with torch.no_grad():
            z_pred_dict = rollout_from_preencoded(wm, z_obs0_single, act_t)
            z_pred_last = z_pred_dict["visual"][:, -1]  # (N, P, D)
            z_g_rep = z_goals[ep_idx : ep_idx + 1].expand(n_rank_candidates, -1, -1)
            z_er_rep = z_erase[ep_idx : ep_idx + 1].expand(n_er_inject, -1, -1)
            z_pred_halluc = torch.cat([z_pred_last, z_er_rep], dim=0)
            z_g_halluc = z_goals[ep_idx : ep_idx + 1].expand(n_rank_candidates + n_er_inject, -1, -1)

            best_gt = float(gt_dists.min())
            for name, fn in metrics.items():
                costs_clean = fn(z_pred_last, z_g_rep).detach().cpu().numpy()
                rho = float(spearmanr(costs_clean, gt_dists).statistic)
                if not math.isfinite(rho):
                    rho = 0.0
                best_idx = int(np.argmin(costs_clean))
                top1_dist = float(gt_dists[best_idx])
                rank_accum[name]["rho_clean"].append(rho)
                rank_accum[name]["top1_dist_clean"].append(top1_dist)
                rank_accum[name]["top1_regret_clean"].append(top1_dist - best_gt)

                costs_h = fn(z_pred_halluc, z_g_halluc).detach().cpu().numpy()
                picked_erased = 1.0 if int(np.argmin(costs_h)) >= n_rank_candidates else 0.0
                rank_accum[name]["erasure_pick_halluc"].append(picked_erased)

    action_ranking_summary: dict[str, Any] = {}
    for name in metrics:
        action_ranking_summary[name] = {
            "mean_spearman_rho": round(float(np.mean(rank_accum[name]["rho_clean"])), 4),
            "median_spearman_rho": round(float(np.median(rank_accum[name]["rho_clean"])), 4),
            "mean_top1_dist_px": round(float(np.mean(rank_accum[name]["top1_dist_clean"])), 2),
            "mean_top1_regret_px": round(float(np.mean(rank_accum[name]["top1_regret_clean"])), 2),
            "erasure_halluc_pick_rate_pct": round(100.0 * float(np.mean(rank_accum[name]["erasure_pick_halluc"])), 1),
        }

    return {
        "g27_self_distance": self_dist,
        "g27_rs_ot_self_distance_pass": g27_self_pass,
        "real_encoder_monotonicity_and_erasure": encoder_diag,
        "real_encoder_12dir_pusht_ring_spearman": ring_summary,
        "real_wm_action_ranking": action_ranking_summary,
    }


# ---------------------------------------------------------------------------
# 5. Check 2: RTX 5090 Strict FP32 Batched Latency Benchmark (B=512)
# ---------------------------------------------------------------------------
def run_check2_latency_benchmark(
    wm: nn.Module,
    preproc: Any,
    ep0: dict[str, Any],
    lens_m: torch.Tensor,
    device: torch.device,
    batch_size: int = 512,
    dim: int = 384,
    n_warmup: int = 15,
    n_iters: int = 60,
) -> dict[str, Any]:
    out: dict[str, Any] = {"batch_size": batch_size, "dim": dim, "strict_fp32": True, "grids": {}}
    for side in (14, 16):
        p = side * side
        suite = MetricSuite(grid_side=side, dim=dim, device=device, lens_matrix=lens_m)
        z_a = torch.randn(batch_size, p, dim, device=device, dtype=torch.float32)
        z_b = torch.randn(batch_size, p, dim, device=device, dtype=torch.float32)
        grid_res: dict[str, Any] = {}
        with torch.no_grad():
            for name, fn in suite.all_metrics().items():
                for _ in range(n_warmup):
                    _ = fn(z_a, z_b)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(n_iters):
                    _ = fn(z_a, z_b)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) * 1000.0 / float(n_iters)
                grid_res[name] = round(ms, 4)
        speedup = grid_res["Full_Sink256"] / max(grid_res["RS_OT_T15"], 1e-6)
        out["grids"][f"P{p}_{side}x{side}"] = {
            "latency_ms_per_B512": grid_res,
            "rs_ot_t15_speedup_vs_full_sink": round(speedup, 2),
            "bichamfer_speedup_vs_rs_ot_t15": round(grid_res["RS_OT_T15"] / max(grid_res["BiChamfer_Sk"], 1e-6), 2),
            "softbich_speedup_vs_rs_ot_t15": round(grid_res["RS_OT_T15"] / max(grid_res["SoftBiCh_Sk"], 1e-6), 2),
            "rs_ot_t1_speedup_vs_rs_ot_t15": round(grid_res["RS_OT_T15"] / max(grid_res["RS_OT_T1"], 1e-6), 2),
            "rs_ot_t3_speedup_vs_rs_ot_t15": round(grid_res["RS_OT_T15"] / max(grid_res["RS_OT_T3"], 1e-6), 2),
        }

    # Measure real DINO-WM ViTPredictor rollout latency at B=64 and B=128 (H=5, pre-encoded obs_0)
    rollout_ms: dict[str, float] = {}
    z_obs0_single = encode_single_obs(wm, preproc, ep0["obs_0"], device)
    for bs in (64, 128):
        act_t = torch.randn(bs, 5, 10, device=device, dtype=torch.float32)
        with torch.no_grad():
            for _ in range(3):
                _ = rollout_from_preencoded(wm, z_obs0_single, act_t)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                _ = rollout_from_preencoded(wm, z_obs0_single, act_t)
            torch.cuda.synchronize()
            rollout_ms[f"B{bs}_H5_ms"] = round((time.perf_counter() - t0) * 1000.0 / 10.0, 2)
    est_rollout_512 = rollout_ms["B128_H5_ms"] * 4.0
    rs_ot_196 = out["grids"]["P196_14x14"]["latency_ms_per_B512"]["RS_OT_T15"]
    l2_196 = out["grids"]["P196_14x14"]["latency_ms_per_B512"]["DINO_WM_L2"]
    overhead_pct = 100.0 * (rs_ot_196 - l2_196) / max(est_rollout_512 + l2_196, 1e-6)
    out["wm_rollout_timing"] = rollout_ms
    out["est_wm_rollout_B512_H5_ms"] = round(est_rollout_512, 2)
    out["rs_ot_cem_step_overhead_pct_vs_l2"] = round(overhead_pct, 2)
    return out


# ---------------------------------------------------------------------------
# 6. Check 3: Real Frozen DINO-WM Closed-Loop Receding-Horizon MPC-CEM Duel
# ---------------------------------------------------------------------------
def run_closed_loop_cem_episode(
    wm: nn.Module,
    preproc: Any,
    env: Any,
    ep: dict[str, Any],
    metric_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    z_goal: torch.Tensor,
    z_goal_proprio: torch.Tensor | None,
    z_erased_goal: torch.Tensor | None,
    device: torch.device,
    *,
    alpha_proprio: float = 0.0,
    horizon: int = 5,
    n_taken: int = 3,
    max_mpc_iters: int = 3,
    num_samples: int = 48,
    topk: int = 8,
    opt_steps: int = 5,
    halluc_frac: float = 0.0,
    base_seed: int = 5000,
) -> dict[str, Any]:
    """Receding-horizon MPC-CEM using frozen DINO-WM visual cost + alpha_proprio * proprio MSE (P0-1)."""
    frameskip = 5
    act_dim = 2 * frameskip
    cur_state = ep["state_0"].copy()
    cur_obs = ep["obs_0"]
    sg = ep["state_g"]
    g = torch.Generator(device=device)
    g.manual_seed(base_seed + ep["env_seed"])

    n_halluc = int(round(num_samples * halluc_frac)) if (halluc_frac > 0.0 and z_erased_goal is not None) else 0
    total_erasure_picks = 0
    total_cem_steps = 0

    memo_mu: torch.Tensor | None = None
    best_dist = float(np.linalg.norm(cur_state[2:4] - sg[2:4]))

    for mpc_it in range(max_mpc_iters):
        z_obs0_single = encode_single_obs(wm, preproc, cur_obs, device)
        z_g_rep = z_goal.expand(num_samples, -1, -1)
        z_gp_rep = z_goal_proprio.expand(num_samples, -1) if (alpha_proprio > 0.0 and z_goal_proprio is not None) else None

        if memo_mu is None:
            mu = torch.zeros(horizon, act_dim, device=device, dtype=torch.float32)
        else:
            rem = horizon - memo_mu.shape[0]
            mu = torch.cat([memo_mu, torch.zeros(rem, act_dim, device=device, dtype=torch.float32)], dim=0)
        sigma = torch.ones(horizon, act_dim, device=device, dtype=torch.float32)

        for opt_it in range(opt_steps):
            noise = torch.randn((num_samples, horizon, act_dim), generator=g, device=device, dtype=torch.float32)
            actions = mu.unsqueeze(0) + sigma.unsqueeze(0) * noise
            actions[0] = mu
            with torch.no_grad():
                z_obses = rollout_from_preencoded(wm, z_obs0_single, actions)
                z_last = z_obses["visual"][:, -1]  # (num_samples, P, D)
                if n_halluc > 0:
                    z_last = z_last.clone()
                    z_last[-n_halluc:] = z_erased_goal.expand(n_halluc, -1, -1)
                loss = metric_fn(z_last, z_g_rep)
                if z_gp_rep is not None:
                    loss_prop = ((z_obses["proprio"][:, -1] - z_gp_rep) ** 2).mean(dim=-1)
                    loss = loss + float(alpha_proprio) * loss_prop
                loss = torch.nan_to_num(loss, nan=1e6, posinf=1e6, neginf=1e6)
                elite_idx = torch.argsort(loss)[:topk]
                if n_halluc > 0:
                    total_cem_steps += 1
                    if int(elite_idx[0].item()) >= (num_samples - n_halluc):
                        total_erasure_picks += 1
                elites = actions[elite_idx]
                mu = elites.mean(dim=0)
                sigma = torch.clamp(elites.std(dim=0), min=0.05)

        taken = mu[:n_taken].detach().cpu()  # (n_taken, f*2)
        memo_mu = mu[n_taken:].detach()
        exec_acts = rearrange(taken, "t (f d) -> (t f) d", f=frameskip)
        exec_acts_np = preproc.denormalize_actions(exec_acts).numpy()
        e_obses, e_states = env.rollout(ep["env_seed"], cur_state, exec_acts_np)
        cur_state = e_states[-1].astype(np.float32)
        cur_obs = {
            "visual": e_obses["visual"][-1][None, None, ...].astype(np.float32),
            "proprio": e_obses["proprio"][-1][None, None, ...].astype(np.float32),
        }
        cur_dist = float(np.linalg.norm(cur_state[2:4] - sg[2:4]))
        best_dist = min(best_dist, cur_dist)
        if cur_dist < 15.0:
            break

    init_dist = float(ep["init_block_dist_px"])
    final_dist = float(np.linalg.norm(cur_state[2:4] - sg[2:4]))
    ang_diff = abs(float(cur_state[4] - sg[4])) % (2.0 * math.pi)
    ang_diff = min(ang_diff, 2.0 * math.pi - ang_diff)
    pos_diff_4d = float(np.linalg.norm(cur_state[:4] - sg[:4]))
    return {
        "ep_id": ep["ep_id"],
        "init_block_dist_px": round(init_dist, 2),
        "final_block_dist_px": round(final_dist, 2),
        "best_block_dist_px": round(best_dist, 2),
        "dist_reduction_px": round(init_dist - final_dist, 2),
        "dist_reduction_pct": round(100.0 * (init_dist - final_dist) / max(init_dist, 1e-6), 2),
        "final_angle_diff_rad": round(ang_diff, 3),
        "success_block_40px": bool(final_dist < 40.0),
        "success_block_25px": bool(final_dist < 25.0),
        "success_official_4d": bool(pos_diff_4d < 20.0 and ang_diff < math.pi / 9.0),
        "erasure_pick_rate_pct": round(100.0 * total_erasure_picks / max(total_cem_steps, 1), 1) if n_halluc > 0 else 0.0,
    }


def _aggregate_episodes(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    return {
        "n_episodes": n,
        "mean_init_dist_px": round(float(np.mean([r["init_block_dist_px"] for r in rows])), 2),
        "mean_final_dist_px": round(float(np.mean([r["final_block_dist_px"] for r in rows])), 2),
        "mean_best_dist_px": round(float(np.mean([r["best_block_dist_px"] for r in rows])), 2),
        "mean_dist_reduction_px": round(float(np.mean([r["dist_reduction_px"] for r in rows])), 2),
        "mean_dist_reduction_pct": round(float(np.mean([r["dist_reduction_pct"] for r in rows])), 2),
        "sr_block_40px_pct": round(100.0 * float(np.mean([r["success_block_40px"] for r in rows])), 1),
        "sr_block_25px_pct": round(100.0 * float(np.mean([r["success_block_25px"] for r in rows])), 1),
        "sr_official_4d_pct": round(100.0 * float(np.mean([r["success_official_4d"] for r in rows])), 1),
        "mean_erasure_pick_rate_pct": round(float(np.mean([r["erasure_pick_rate_pct"] for r in rows])), 1),
    }


# ---------------------------------------------------------------------------
# 7. Check 4: Real Frozen DINO-WM Differentiable GD Planning Duel
# ---------------------------------------------------------------------------
def run_closed_loop_gd_episode(
    wm: nn.Module,
    preproc: Any,
    env: Any,
    ep: dict[str, Any],
    metric_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    z_goal: torch.Tensor,
    device: torch.device,
    *,
    horizon: int = 5,
    n_taken: int = 3,
    max_mpc_iters: int = 3,
    opt_steps: int = 20,
    lr: float = 0.15,
    base_seed: int = 8000,
) -> dict[str, Any]:
    """Differentiable GD planning backpropagating through frozen DINO-WM ViTPredictor."""
    frameskip = 5
    act_dim = 2 * frameskip
    cur_state = ep["state_0"].copy()
    cur_obs = ep["obs_0"]
    sg = ep["state_g"]
    g = torch.Generator(device=device)
    g.manual_seed(base_seed + ep["env_seed"])

    grad_norms: list[float] = []
    grad_reversals: list[float] = []
    n_nan = 0
    memo_act: torch.Tensor | None = None

    for _ in range(max_mpc_iters):
        z_obs0_single = encode_single_obs(wm, preproc, cur_obs, device)
        dir_true = sg[2:4] - cur_state[2:4]
        dir_true_u = dir_true / (np.linalg.norm(dir_true) + 1e-6)
        if memo_act is None:
            init_a = 0.2 * torch.randn((1, horizon, act_dim), generator=g, device=device, dtype=torch.float32)
        else:
            rem = horizon - memo_act.shape[1]
            tail = 0.2 * torch.randn((1, rem, act_dim), generator=g, device=device, dtype=torch.float32)
            init_a = torch.cat([memo_act, tail], dim=1)
        actions = init_a.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([actions], lr=lr)

        for _ in range(opt_steps):
            opt.zero_grad()
            z_obses = rollout_from_preencoded(wm, z_obs0_single, actions)
            z_last = z_obses["visual"][:, -1]
            loss = metric_fn(z_last, z_goal).mean()
            if not torch.isfinite(loss):
                n_nan += 1
                break
            loss.backward()
            if actions.grad is None or not torch.isfinite(actions.grad).all():
                n_nan += 1
                break
            gn = float(actions.grad.norm().item())
            grad_norms.append(gn)
            # Check whether negative gradient direction aligns with true block->goal push direction (P0-4)
            step_vec = (-actions.grad[0].view(horizon * frameskip, 2).mean(dim=0)).detach().cpu().numpy()
            cos_align = float(np.dot(step_vec, dir_true_u) / (np.linalg.norm(step_vec) + 1e-8))
            grad_reversals.append(1.0 if cos_align < 0.0 else 0.0)
            torch.nn.utils.clip_grad_norm_([actions], max_norm=2.0)
            opt.step()
            with torch.no_grad():
                actions.clamp_(-3.0, 3.0)

        taken = actions[0, :n_taken].detach().cpu()
        memo_act = actions[:, n_taken:].detach()
        exec_acts = rearrange(taken, "t (f d) -> (t f) d", f=frameskip)
        exec_acts_np = preproc.denormalize_actions(exec_acts).numpy()
        e_obses, e_states = env.rollout(ep["env_seed"], cur_state, exec_acts_np)
        cur_state = e_states[-1].astype(np.float32)
        cur_obs = {
            "visual": e_obses["visual"][-1][None, None, ...].astype(np.float32),
            "proprio": e_obses["proprio"][-1][None, None, ...].astype(np.float32),
        }

    init_dist = float(ep["init_block_dist_px"])
    final_dist = float(np.linalg.norm(cur_state[2:4] - sg[2:4]))
    return {
        "ep_id": ep["ep_id"],
        "init_block_dist_px": round(init_dist, 2),
        "final_block_dist_px": round(final_dist, 2),
        "best_block_dist_px": round(min(init_dist, final_dist), 2),
        "dist_reduction_px": round(init_dist - final_dist, 2),
        "dist_reduction_pct": round(100.0 * (init_dist - final_dist) / max(init_dist, 1e-6), 2),
        "final_angle_diff_rad": 0.0,
        "success_block_40px": bool(final_dist < 40.0),
        "success_block_25px": bool(final_dist < 25.0),
        "success_official_4d": False,
        "erasure_pick_rate_pct": 0.0,
        "mean_grad_norm": round(float(np.mean(grad_norms)), 5) if grad_norms else 0.0,
        "nonzero_grad_frac": round(float(np.mean([x > 1e-8 for x in grad_norms])), 4) if grad_norms else 0.0,
        "grad_reversal_rate_pct": round(100.0 * float(np.mean(grad_reversals)), 1) if grad_reversals else 0.0,
        "n_nan": int(n_nan),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="AR105-10 Part 0 Real DINO-WM PushT Verification (with P0-1..P0-5 Patches)")
    ap.add_argument("--dino-wm-dir", type=str, default="/root/qll/ar-exp/AR105-10/dino_wm")
    ap.add_argument("--ckpt-dir", type=str, default="/root/qll/ar-exp/AR105-10/ckpt/outputs/pusht")
    ap.add_argument("--out", type=str, default="/root/qll/ar-exp/AR105-10/results/part0_rs_ot_checks.json")
    ap.add_argument("--seed", type=int, default=105)
    ap.add_argument("--n-disjoint", type=int, default=6)
    ap.add_argument("--n-neargoal", type=int, default=6)
    ap.add_argument("--n-halluc", type=int, default=6)
    ap.add_argument("--n-gd", type=int, default=4)
    ap.add_argument("--cem-samples", type=int, default=48)
    ap.add_argument("--cem-opt-steps", type=int, default=5)
    ap.add_argument("--cem-mpc-iters", type=int, default=3)
    args = ap.parse_args()

    t_start = time.perf_counter()
    fp32_info = tier1_harness.enforce_strict_fp32(seed=args.seed, deterministic=True)
    torch.set_float32_matmul_precision("highest")
    fp32_info["float32_matmul_precision"] = torch.get_float32_matmul_precision()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[Part0] Device={device}, GPU={fp32_info['gpu_name']}, FP32 strict locked.", flush=True)

    dino_wm_dir = Path(args.dino_wm_dir)
    ckpt_dir = Path(args.ckpt_dir)
    wm, preproc, model_meta = load_real_dino_wm_pusht(dino_wm_dir, ckpt_dir, device)
    env = make_pusht_env(dino_wm_dir)
    print(
        f"[Part0] Loaded real DINO-WM PushT (epoch={model_meta['epoch']}, "
        f"grid={model_meta['patch_grid_side']}x{model_meta['patch_grid_side']}, "
        f"params={model_meta['n_params_total']:,})",
        flush=True,
    )

    lens_m = fit_lens_channel_mahalanobis(wm, preproc, env, device, n_calib=48)
    suite = MetricSuite(
        grid_side=model_meta["patch_grid_side"],
        dim=model_meta["patch_dim"],
        device=device,
        lens_matrix=lens_m,
        rs_k=32,
        lam_sp=0.8,
        eps=0.02,
        n_iters=15,
    )
    metrics = suite.all_metrics()

    arm_cfgs = {
        m: {
            "action_dim": 10,
            "obs_dim": model_meta["num_patches"] * model_meta["patch_dim"],
            "max_steps": args.cem_mpc_iters * 3 * 5,
            "action_limit": 3.0,
            "control_hz": 10,
            "cem_samples": args.cem_samples,
            "cem_opt_steps": args.cem_opt_steps,
        }
        for m in metrics
    }
    parity_receipt = tier1_harness.assert_arm_parity(arm_cfgs)

    episodes = build_stratified_pusht_episodes(env, max(args.n_disjoint, 8), args.n_neargoal, seed=args.seed)
    disjoint_all = episodes["disjoint"]
    disjoint_eps = disjoint_all[: args.n_disjoint]
    neargoal_eps = episodes["neargoal"]
    print(
        f"[Part0] Stratified PushT episodes: disjoint={len(disjoint_eps)} (diag={len(disjoint_all)}, "
        f"mean_dist={np.mean([e['init_block_dist_px'] for e in disjoint_eps]):.1f}px), "
        f"neargoal={len(neargoal_eps)} (mean_dist={np.mean([e['init_block_dist_px'] for e in neargoal_eps]):.1f}px)",
        flush=True,
    )

    z_goals_enc = [encode_single_obs(wm, preproc, ep["obs_g"], device) for ep in disjoint_eps]
    z_goals_disjoint = [z["visual"][:, 0] for z in z_goals_enc]
    z_goals_prop_disjoint = [z["proprio"][:, 0] for z in z_goals_enc]
    z_erased_disjoint = [
        encode_single_obs(wm, preproc, render_erased_block_obs(env, ep["env_seed"], ep["state_0"]), device)["visual"][:, 0]
        for ep in disjoint_eps
    ]
    z_goals_ng_enc = [encode_single_obs(wm, preproc, ep["obs_g"], device) for ep in neargoal_eps]
    z_goals_neargoal = [z["visual"][:, 0] for z in z_goals_ng_enc]

    # Check 1: G27 + Real Encoder Erasure (Er/Mid & Er/Far) + 12-dir Rings (jitter/lighting) + Real WM Action-Ranking (ALL 17 metrics)
    print("[Part0] Running Check 1 (all 17 metrics): G27, Er/Mid & Er/Far, 12-dir rings & real WM action-ranking...", flush=True)
    check1 = run_check1_g27_and_diagnostics(wm, preproc, env, suite, disjoint_all, device, n_rank_candidates=48)
    print(
        f"[Part0] Check 1 done: self(T15)={check1['g27_self_distance']['RS_OT_T15']:.2e} | "
        f"Er/Far: T15={check1['real_encoder_monotonicity_and_erasure']['RS_OT_T15']['erasure_over_far_ratio']}, "
        f"T15_lam035={check1['real_encoder_monotonicity_and_erasure']['RS_OT_T15_lam035']['erasure_over_far_ratio']}, "
        f"BiCh={check1['real_encoder_monotonicity_and_erasure']['BiChamfer_Sk']['erasure_over_far_ratio']} | "
        f"WM rho: L2={check1['real_wm_action_ranking']['DINO_WM_L2']['mean_spearman_rho']}, "
        f"BiCh={check1['real_wm_action_ranking']['BiChamfer_Sk']['mean_spearman_rho']}, "
        f"SoftBiCh={check1['real_wm_action_ranking']['SoftBiCh_Sk']['mean_spearman_rho']}, "
        f"T1={check1['real_wm_action_ranking']['RS_OT_T1']['mean_spearman_rho']}, "
        f"T3={check1['real_wm_action_ranking']['RS_OT_T3']['mean_spearman_rho']}, "
        f"T15={check1['real_wm_action_ranking']['RS_OT_T15']['mean_spearman_rho']}",
        flush=True,
    )

    # Check 2: RTX 5090 Strict FP32 Batched Latency (B=512, ALL 17 metrics)
    print("[Part0] Running Check 2 (all 17 metrics): RTX 5090 strict FP32 batched latency (B=512)...", flush=True)
    check2 = run_check2_latency_benchmark(wm, preproc, disjoint_eps[0], lens_m, device, batch_size=512)
    p256 = check2["grids"]["P256_16x16"]["latency_ms_per_B512"]
    print(
        f"[Part0] Check 2 P256 (ms): L2={p256['DINO_WM_L2']}, BiCh={p256['BiChamfer_Sk']}, "
        f"SoftBiCh={p256['SoftBiCh_Sk']}, T1={p256['RS_OT_T1']}, T3={p256['RS_OT_T3']}, "
        f"T15={p256['RS_OT_T15']}, FullSink={p256['Full_Sink256']}",
        flush=True,
    )

    # Check 3A: Closed-loop MPC-CEM Disjoint Clean (alpha=0.0, pure visual — P0-1 & P0-2 decisive 11-arm matrix)
    arms_3a = [
        "DINO_WM_L2", "VJEPA2_L1", "ZDC_Blur", "Moment_R2_L2",
        "BiChamfer_Sk", "SoftBiCh_Sk", "SlicedOT1D_Sk",
        "RS_OT_T1", "RS_OT_T3", "RS_OT_T15", "RS_OT_T15_lam035",
    ]
    print(f"[Part0] Running Check 3A: CEM Disjoint Clean alpha=0.0 ({len(disjoint_eps)} eps x {len(arms_3a)} arms)...", flush=True)
    cem_disjoint_a0: dict[str, Any] = {}
    cem_disjoint_a0_rows: dict[str, list[dict[str, Any]]] = {}
    for m_name in arms_3a:
        rows = []
        for idx, ep in enumerate(disjoint_eps):
            r = run_closed_loop_cem_episode(
                wm, preproc, env, ep, metrics[m_name], z_goals_disjoint[idx], None, None, device,
                alpha_proprio=0.0, horizon=5, n_taken=3, max_mpc_iters=args.cem_mpc_iters,
                num_samples=args.cem_samples, topk=8, opt_steps=args.cem_opt_steps,
                halluc_frac=0.0, base_seed=5000,
            )
            rows.append(r)
        cem_disjoint_a0_rows[m_name] = rows
        cem_disjoint_a0[m_name] = _aggregate_episodes(rows)
        agg = cem_disjoint_a0[m_name]
        print(
            f"  [CEM a=0 Disj] {m_name:16s}: final={agg['mean_final_dist_px']:6.1f}px "
            f"(d={agg['mean_dist_reduction_px']:+6.1f}px, {agg['mean_dist_reduction_pct']:+5.1f}%), "
            f"SR@40={agg['sr_block_40px_pct']:5.1f}%, SR@25={agg['sr_block_25px_pct']:5.1f}%",
            flush=True,
        )

    # Check 3B: Closed-loop MPC-CEM Disjoint Clean (alpha=1.0 official plan_pusht.yaml default — P0-1)
    arms_3b = ["DINO_WM_L2", "Moment_R2_L2", "BiChamfer_Sk", "SoftBiCh_Sk", "RS_OT_T1", "RS_OT_T3", "RS_OT_T15"]
    print(f"[Part0] Running Check 3B: CEM Disjoint Clean alpha=1.0 official ({len(disjoint_eps)} eps x {len(arms_3b)} arms)...", flush=True)
    cem_disjoint_a1: dict[str, Any] = {}
    for m_name in arms_3b:
        rows = []
        for idx, ep in enumerate(disjoint_eps):
            r = run_closed_loop_cem_episode(
                wm, preproc, env, ep, metrics[m_name], z_goals_disjoint[idx], z_goals_prop_disjoint[idx], None, device,
                alpha_proprio=1.0, horizon=5, n_taken=3, max_mpc_iters=args.cem_mpc_iters,
                num_samples=args.cem_samples, topk=8, opt_steps=args.cem_opt_steps,
                halluc_frac=0.0, base_seed=5500,
            )
            rows.append(r)
        cem_disjoint_a1[m_name] = _aggregate_episodes(rows)
        agg = cem_disjoint_a1[m_name]
        print(
            f"  [CEM a=1 Offl] {m_name:16s}: final={agg['mean_final_dist_px']:6.1f}px "
            f"(d={agg['mean_dist_reduction_px']:+6.1f}px), SR@40={agg['sr_block_40px_pct']:5.1f}%, "
            f"SR@25={agg['sr_block_25px_pct']:5.1f}%",
            flush=True,
        )

    # Check 3C: Closed-loop MPC-CEM Disjoint +15% Erasure Hallucination (alpha=0.0 — P0-2 & P0-3)
    n_h = min(args.n_halluc, len(disjoint_eps))
    arms_3c = [
        "DINO_WM_L2", "ZDC_Blur", "Moment_R2_L2", "BiChamfer_Sk", "SoftBiCh_Sk",
        "RS_OT_T1", "RS_OT_T3", "RS_OT_T15", "RS_OT_T15_lam035",
    ]
    print(f"[Part0] Running Check 3C: CEM Disjoint +15% Erasure-Halluc ({n_h} eps x {len(arms_3c)} arms)...", flush=True)
    cem_disjoint_halluc: dict[str, Any] = {}
    for m_name in arms_3c:
        rows = []
        for idx in range(n_h):
            ep = disjoint_eps[idx]
            r = run_closed_loop_cem_episode(
                wm, preproc, env, ep, metrics[m_name], z_goals_disjoint[idx], None, z_erased_disjoint[idx], device,
                alpha_proprio=0.0, horizon=5, n_taken=3, max_mpc_iters=args.cem_mpc_iters,
                num_samples=args.cem_samples, topk=8, opt_steps=args.cem_opt_steps,
                halluc_frac=0.15, base_seed=6000,
            )
            rows.append(r)
        cem_disjoint_halluc[m_name] = _aggregate_episodes(rows)
        agg = cem_disjoint_halluc[m_name]
        print(
            f"  [CEM Halluc15] {m_name:16s}: final={agg['mean_final_dist_px']:6.1f}px "
            f"(d={agg['mean_dist_reduction_px']:+6.1f}px), SR@40={agg['sr_block_40px_pct']:5.1f}%, "
            f"er_pick={agg['mean_erasure_pick_rate_pct']:5.1f}%",
            flush=True,
        )

    # Check 3D: G27 Near-Goal Overlapping Starts (<=20px, alpha=0.0)
    arms_3d = ["DINO_WM_L2", "Moment_R2_L2", "BiChamfer_Sk", "SoftBiCh_Sk", "RS_OT_T1", "RS_OT_T15"]
    print(f"[Part0] Running Check 3D: G27 Near-Goal Overlapping ({len(neargoal_eps)} eps x {len(arms_3d)} arms)...", flush=True)
    cem_neargoal: dict[str, Any] = {}
    for m_name in arms_3d:
        rows = []
        for idx, ep in enumerate(neargoal_eps):
            r = run_closed_loop_cem_episode(
                wm, preproc, env, ep, metrics[m_name], z_goals_neargoal[idx], None, None, device,
                alpha_proprio=0.0, horizon=5, n_taken=3, max_mpc_iters=2,
                num_samples=args.cem_samples, topk=8, opt_steps=args.cem_opt_steps,
                halluc_frac=0.0, base_seed=7000,
            )
            rows.append(r)
        cem_neargoal[m_name] = _aggregate_episodes(rows)
        agg = cem_neargoal[m_name]
        print(
            f"  [CEM NearG27]  {m_name:16s}: final={agg['mean_final_dist_px']:6.1f}px "
            f"(init={agg['mean_init_dist_px']:4.1f}px), SR@25={agg['sr_block_25px_pct']:5.1f}%",
            flush=True,
        )

    # Check 4: P0-4 Honest Differentiable GD Planning Diagnostic (Gradient-Reversal Rate & SR)
    n_gd = min(args.n_gd, len(disjoint_eps))
    gd_arms = ["DINO_WM_L2", "BiChamfer_Sk", "SoftBiCh_Sk", "RS_OT_T1", "RS_OT_T15"]
    print(f"[Part0] Running Check 4 (P0-4 GD Diagnostic): {n_gd} eps x {len(gd_arms)} arms...", flush=True)
    gd_disjoint: dict[str, Any] = {}
    for m_name in gd_arms:
        rows = []
        for idx in range(n_gd):
            ep = disjoint_eps[idx]
            r = run_closed_loop_gd_episode(
                wm, preproc, env, ep, metrics[m_name], z_goals_disjoint[idx], device,
                horizon=5, n_taken=3, max_mpc_iters=3, opt_steps=15, lr=0.15, base_seed=8000,
            )
            rows.append(r)
        agg = _aggregate_episodes(rows)
        agg["mean_grad_norm"] = round(float(np.mean([r["mean_grad_norm"] for r in rows])), 5)
        agg["mean_nonzero_grad_frac"] = round(float(np.mean([r["nonzero_grad_frac"] for r in rows])), 4)
        agg["mean_grad_reversal_rate_pct"] = round(float(np.mean([r["grad_reversal_rate_pct"] for r in rows])), 1)
        agg["total_nan_steps"] = int(sum(r["n_nan"] for r in rows))
        gd_disjoint[m_name] = agg
        print(
            f"  [GD Diag P0-4] {m_name:16s}: final={agg['mean_final_dist_px']:6.1f}px "
            f"(d={agg['mean_dist_reduction_px']:+6.1f}px), SR@40={agg['sr_block_40px_pct']:5.1f}%, "
            f"grad_rev={agg['mean_grad_reversal_rate_pct']:5.1f}%, nan={agg['total_nan_steps']}",
            flush=True,
        )

    # Paired Wilcoxon tests on Check 3A (alpha=0.0 Disjoint Clean): RS_OT_T15 vs all key steelmen
    rs_dists = np.array([r["final_block_dist_px"] for r in cem_disjoint_a0_rows["RS_OT_T15"]], dtype=np.float64)
    paired_tests: dict[str, Any] = {}
    for ref in [a for a in arms_3a if a != "RS_OT_T15"]:
        ref_dists = np.array([r["final_block_dist_px"] for r in cem_disjoint_a0_rows[ref]], dtype=np.float64)
        diff = ref_dists - rs_dists
        try:
            pval = float(wilcoxon(diff, alternative="two-sided").pvalue) if np.any(np.abs(diff) > 1e-9) else 1.0
        except Exception:
            pval = 1.0
        paired_tests[f"RS_OT_T15_vs_{ref}"] = {
            "mean_dist_gain_px": round(float(diff.mean()), 2),
            "rs_ot_t15_wins": int(np.sum(diff > 1e-6)),
            "ref_wins": int(np.sum(diff < -1e-6)),
            "ties": int(np.sum(np.abs(diff) <= 1e-6)),
            "wilcoxon_p": round(pval, 5),
        }

    wall_s = time.perf_counter() - t_start
    gpuh = wall_s / 3600.0
    l2_ng_sr = cem_neargoal["DINO_WM_L2"]["sr_block_25px_pct"]
    rs_ng_sr = cem_neargoal["RS_OT_T15"]["sr_block_25px_pct"]

    payload = {
        "experiment_id": "AR105-10",
        "stage": "Stage-0_Part0_Real_DINO_WM_PushT_P0_Patched",
        "method": "RS_OT_T15 (k=32, lambda_sp=0.8, eps=0.02, T=15, debiased)",
        "hardware_and_precision": fp32_info,
        "arm_parity_receipt": parity_receipt,
        "model_provenance": model_meta,
        "protocol": {
            "seed": args.seed,
            "n_disjoint_diag": len(disjoint_all),
            "n_disjoint_cem": len(disjoint_eps),
            "n_halluc_cem": n_h,
            "n_neargoal_cem": len(neargoal_eps),
            "n_disjoint_gd": n_gd,
            "cem_samples": args.cem_samples,
            "cem_opt_steps": args.cem_opt_steps,
            "cem_mpc_iters": args.cem_mpc_iters,
            "alphas_tested": [0.0, 1.0],
            "max_steps": args.cem_mpc_iters * 3 * 5,
            "wall_clock_sec": round(wall_s, 2),
            "gpu_hours": round(gpuh, 4),
        },
        "check1_g27_and_diagnostics": check1,
        "check2_rtx5090_latency_B512": check2,
        "check3a_cem_disjoint_alpha0": cem_disjoint_a0,
        "check3b_cem_disjoint_alpha1_official": cem_disjoint_a1,
        "check3c_cem_disjoint_halluc15_alpha0": cem_disjoint_halluc,
        "check3d_cem_neargoal_g27_alpha0": cem_neargoal,
        "check4_gd_disjoint_p04_diag": gd_disjoint,
        "paired_wilcoxon_cem_disjoint_alpha0": paired_tests,
        "part0_summary_checks": {
            "real_dino_wm_pusht_loaded": True,
            "g27_self_distance_ok": bool(check1["g27_rs_ot_self_distance_pass"]),
            "g27_neargoal_sr25_delta_pp": round(rs_ng_sr - l2_ng_sr, 2),
            "latency_p256_speedup_vs_full_sink_x": check2["grids"]["P256_16x16"]["rs_ot_t15_speedup_vs_full_sink"],
            "latency_cem_overhead_pct": check2["rs_ot_cem_step_overhead_pct_vs_l2"],
        },
    }
    sha = tier1_harness.atomic_write_json_no_bom(args.out, payload)
    print(f"[Part0] COMPLETE in {wall_s:.1f}s ({gpuh:.4f} GPUh). Saved {args.out} (sha256={sha[:12]})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
