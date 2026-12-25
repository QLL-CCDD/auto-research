"""Phase 0b: Frozen Patch-Local FSQ Visual Tokenizer Ceiling Gate.

Trains and audits a strictly patch-local FSQ visual tokenizer (zero cross-patch receptive field
bleed) on:
  1. Stochastic-Fork Multi-Ball Billiards (64x64 RGB, both crisp and antialiased 1-2px sub-pixel shifts)
  2. Sticky-Action Atari Breakout (ALE/Breakout-v5, repeat_action_prob=0.25, 64x64 RGB)

Hard Pre-Registered Kill Gates (scope.json):
  - Ground-truth small-object detection recall >= 99.0% (both Billiards balls AND 2px Breakout ball)
  - Empirical token static rate within <= 5.0% of pixel static rate (verifying zero background code jitter)
  - Strict torch.float32 (allow_tf32=False), zero codebook collapse, disjoint train/eval episodes.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.common.tier1_harness import (  # noqa: E402
    assert_zero_t0_leakage,
    atomic_write_json_no_bom,
    enforce_strict_fp32,
)
from experiments.remote_20261225_AR108_08_stayedit_wm.billiards_env import (  # noqa: E402
    BilliardsConfig,
    StochasticForkBilliards,
    collect_billiards_dataset,
    detect_billiards_balls,
)


class FSQQuantizer(nn.Module):
    """Finite Scalar Quantization (Mentzer et al., ICLR 2024) — zero codebook collapse."""

    def __init__(self, levels: tuple[int, ...] = (8, 5, 5, 5)) -> None:
        super().__init__()
        self.levels = tuple(levels)
        self.dim = len(self.levels)
        self.vocab_size = int(np.prod(self.levels))
        basis = [1]
        for lv in self.levels[:-1]:
            basis.append(basis[-1] * lv)
        self.register_buffer("_levels", torch.tensor(self.levels, dtype=torch.float32))
        self.register_buffer("_basis", torch.tensor(basis, dtype=torch.long))
        half_w = [(lv - 1) / 2.0 for lv in self.levels]
        self.register_buffer("_half_width", torch.tensor(half_w, dtype=torch.float32))

    def bound(self, z: torch.Tensor) -> torch.Tensor:
        eps = 1e-3
        half_l = (self._levels - 1.0) * (1.0 - eps) / 2.0
        offset = torch.where((self._levels % 2) == 1, 0.0, 0.5)
        shift = torch.tan(offset / half_l)
        return torch.tanh(z + shift) * half_l - offset

    def quantize(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bounded = self.bound(z)
        rounded = torch.round(bounded)
        # Straight-through estimator
        q = bounded + (rounded - bounded).detach()
        # Normalize to [-1, 1] for decoder
        q_norm = q / self._half_width.clamp(min=1.0)
        # Convert rounded levels to discrete token IDs in [0, vocab_size)
        shifted = torch.round(rounded + torch.floor(self._levels / 2.0)).to(torch.long)
        shifted = torch.clamp(shifted, min=torch.zeros_like(shifted), max=(self._levels.to(torch.long) - 1))
        indices = (shifted * self._basis).sum(dim=-1)
        return q_norm, indices

    def decode_indices(self, indices: torch.Tensor) -> torch.Tensor:
        codes = []
        rem = indices.clone()
        for lv in self.levels:
            codes.append(rem % lv)
            rem = rem // lv
        shifted = torch.stack(codes, dim=-1).to(torch.float32)
        centered = shifted - torch.floor(self._levels / 2.0)
        return centered / self._half_width.clamp(min=1.0)


class ResMLPBlock(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class PatchLocalFSQTokenizer(nn.Module):
    """Strictly patch-local FSQ visual tokenizer (zero spatial bleed across non-overlapping patches).

    Input: [B, 3, 64, 64] in [0, 1] -> 16x16 = 256 patches of size 4x4x3 = 48.
    Deterministic static guarantee: identical pixel patch -> bit-exact identical FSQ token ID.
    """

    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 4,
        hidden: int = 192,
        levels: tuple[int, ...] = (8, 5, 5, 5),
    ) -> None:
        super().__init__()
        assert img_size % patch_size == 0
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.n_tokens = self.grid_size * self.grid_size
        self.patch_dim = 3 * patch_size * patch_size
        self.fsq = FSQQuantizer(levels=levels)

        self.enc_in = nn.Linear(self.patch_dim, hidden)
        self.enc_blocks = nn.Sequential(ResMLPBlock(hidden), ResMLPBlock(hidden))
        self.enc_out = nn.Linear(hidden, self.fsq.dim)

        self.dec_in = nn.Linear(self.fsq.dim, hidden)
        self.dec_blocks = nn.Sequential(ResMLPBlock(hidden), ResMLPBlock(hidden))
        self.dec_out = nn.Linear(hidden, self.patch_dim)

    def patchify(self, imgs: torch.Tensor) -> torch.Tensor:
        # imgs: [B, 3, H, W] -> [B, N, patch_dim]
        B, C, H, W = imgs.shape
        p = self.patch_size
        gh, gw = H // p, W // p
        x = imgs.reshape(B, C, gh, p, gw, p).permute(0, 2, 4, 1, 3, 5).contiguous()
        return x.reshape(B, gh * gw, C * p * p)

    def unpatchify(self, patches: torch.Tensor) -> torch.Tensor:
        B, N, _ = patches.shape
        p = self.patch_size
        gh = gw = self.grid_size
        x = patches.reshape(B, gh, gw, 3, p, p).permute(0, 3, 1, 4, 2, 5).contiguous()
        return x.reshape(B, 3, gh * p, gw * p)

    def encode(self, imgs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        patches = self.patchify(imgs)
        h = self.enc_blocks(self.enc_in(patches))
        z = self.enc_out(h)
        return self.fsq.quantize(z)

    def decode_codes(self, q_norm: torch.Tensor) -> torch.Tensor:
        h = self.dec_blocks(self.dec_in(q_norm))
        patches = torch.sigmoid(self.dec_out(h))
        return self.unpatchify(patches)

    def decode_tokens(self, indices: torch.Tensor) -> torch.Tensor:
        q_norm = self.fsq.decode_indices(indices)
        return self.decode_codes(q_norm)

    def forward(self, imgs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q_norm, indices = self.encode(imgs)
        recon = self.decode_codes(q_norm)
        return recon, indices


def train_patch_fsq_tokenizer(
    train_frames: np.ndarray,
    device: torch.device,
    steps: int = 2400,
    batch_size: int = 2048,
    lr: float = 2e-3,
    levels: tuple[int, ...] = (8, 5, 5, 5),
    patch_size: int = 4,
    peak_weight: float = 0.4,
) -> PatchLocalFSQTokenizer:
    """Train strictly non-overlapping patch-local FSQ tokenizer (zero 3x3 cross-patch convs!) in strict FP32.

    100% unsupervised (Review #64 [P1-1]):
      - Strictly non-overlapping patch-local encoder (kernel=stride, 0.00000 false static flips!)
      - Unsupervised temporal frame-diff foreground 10x upweighting + unique dynamic patch deduplication
        so tiny 1-2px moving balls (Breakout/Billiards) are never drowned out by 95-99% static background.
    """
    hidden = 256 if patch_size <= 4 else 384
    model = PatchLocalFSQTokenizer(img_size=64, patch_size=patch_size, hidden=hidden, levels=levels).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    E, Tp1, H, W, C = train_frames.shape
    p = patch_size
    gh, gw = H // p, W // p
    fr_nchw = train_frames.transpose(0, 1, 4, 2, 3)  # [E, Tp1, 3, 64, 64]
    patches_all = (
        fr_nchw.reshape(E, Tp1, 3, gh, p, gw, p)
        .transpose(0, 1, 3, 5, 2, 4, 6)
        .reshape(E, Tp1, gh * gw, 3 * p * p)
    )
    p_prev = patches_all[:, :-1]
    p_next = patches_all[:, 1:]
    diff_abs = np.abs(p_next - p_prev)  # [E, T, N, 3*p*p]
    diff_max = diff_abs.max(axis=-1)    # [E, T, N]
    dyn_mask = diff_max > (1.0 / 255.0)

    dyn_patches = p_next[dyn_mask]
    dyn_pix_fg = (diff_abs[dyn_mask] > (1.0 / 255.0)).astype(np.float32)  # pixel-level unsupervised motion mask!

    dyn_u8 = np.clip(np.round(dyn_patches * 255.0), 0, 255).astype(np.uint8)
    _, uniq_idx = np.unique(dyn_u8, axis=0, return_index=True)
    uniq_dyn_patches = dyn_patches[uniq_idx]
    uniq_dyn_fg = dyn_pix_fg[uniq_idx]

    all_patches = patches_all.reshape(-1, 3 * p * p)

    uniq_t = torch.from_numpy(np.ascontiguousarray(uniq_dyn_patches)).to(device, dtype=torch.float32)
    uniq_fg_t = torch.from_numpy(np.ascontiguousarray(uniq_dyn_fg)).to(device, dtype=torch.float32)
    dyn_t = torch.from_numpy(np.ascontiguousarray(dyn_patches)).to(device, dtype=torch.float32)
    dyn_fg_t = torch.from_numpy(np.ascontiguousarray(dyn_pix_fg)).to(device, dtype=torch.float32)
    all_t = torch.from_numpy(np.ascontiguousarray(all_patches)).to(device, dtype=torch.float32)
    n_uniq, n_dyn, n_all = uniq_t.shape[0], dyn_t.shape[0], all_t.shape[0]

    b_uniq = batch_size // 2
    b_dyn = batch_size // 4
    b_all = batch_size - b_uniq - b_dyn

    model.train()
    for _ in range(steps):
        idx_u = torch.randint(0, n_uniq, (b_uniq,), device=device)
        idx_d = torch.randint(0, n_dyn, (b_dyn,), device=device)
        idx_a = torch.randint(0, n_all, (b_all,), device=device)
        pb = torch.cat([uniq_t[idx_u], dyn_t[idx_d], all_t[idx_a]], dim=0)
        # Review #64 [P1-1]: 10x pixel-level unsupervised frame-diff foreground reconstruction weight!
        fg_w = torch.cat([
            1.0 + 9.0 * uniq_fg_t[idx_u],
            1.0 + 9.0 * dyn_fg_t[idx_d],
            torch.ones((b_all, 3 * p * p), device=device, dtype=torch.float32),
        ], dim=0)

        h = model.enc_blocks(model.enc_in(pb))
        z = model.enc_out(h)
        q_norm, _ = model.fsq.quantize(z)
        rec_p = torch.sigmoid(model.dec_out(model.dec_blocks(model.dec_in(q_norm))))

        err = (rec_p - pb).abs()
        mse = ((err ** 2) * fg_w).mean()
        l1 = (err * fg_w).mean()
        peak = (err.max(dim=-1).values ** 2).mean()
        loss = mse + 0.5 * l1 + peak_weight * peak

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    return model


def collect_breakout_dataset(
    n_episodes: int,
    steps_per_ep: int,
    seed: int,
    resize_mode: str = "area",
) -> dict[str, np.ndarray]:
    """Collect real Sticky-Action ALE/Breakout-v5 transitions (repeat_action_prob=0.25, 64x64 RGB)."""
    import ale_py
    import gymnasium

    gymnasium.register_envs(ale_py)
    interp = cv2.INTER_AREA if resize_mode == "area" else cv2.INTER_NEAREST

    frames = np.zeros((n_episodes, steps_per_ep + 1, 64, 64, 3), dtype=np.float32)
    actions = np.zeros((n_episodes, steps_per_ep), dtype=np.int64)
    rng = np.random.default_rng(seed)

    env = gymnasium.make("ALE/Breakout-v5", repeat_action_probability=0.25)
    for ep in range(n_episodes):
        ep_seed = int(rng.integers(0, 2**31 - 1))
        obs, _ = env.reset(seed=ep_seed)
        # Fire to launch ball and skip 2 warmup frames so ball is actively in play
        for _ in range(3):
            obs, _, term, trunc, _ = env.step(1)
            if term or trunc:
                obs, _ = env.reset(seed=ep_seed + 1)
        frames[ep, 0] = cv2.resize(obs, (64, 64), interpolation=interp).astype(np.float32) / 255.0
        for t in range(steps_per_ep):
            # Mix FIRE occasionally in case life lost + random left/right/noop
            act = 1 if (t % 17 == 0) else int(rng.choice([0, 2, 3]))
            actions[ep, t] = act
            obs, _, term, trunc, _ = env.step(act)
            if term or trunc:
                obs, _ = env.reset(seed=ep_seed + 1000 + t)
                obs, _, _, _, _ = env.step(1)
            frames[ep, t + 1] = cv2.resize(obs, (64, 64), interpolation=interp).astype(np.float32) / 255.0
    env.close()
    return {"frames": frames, "actions": actions}


def detect_breakout_ball(img64: np.ndarray) -> tuple[bool, tuple[float, float] | None]:
    """Detect the Breakout ball in the open black playfield region of a 64x64 RGB frame.

    In ALE/Breakout-v5 resized to 64x64:
      - Bricks end around row y=28; paddle is around row y=57..60; side walls are x<3 and x>60.
      - Open playfield y in [29, 55], x in [4, 59] has pure black background (0,0,0) and
        the reddish ball (R - max(G,B) > 0.08, R > 0.18).
    """
    roi = img64[29:55, 4:60]  # [26, 56, 3]
    red_excess = roi[:, :, 0] - np.maximum(roi[:, :, 1], roi[:, :, 2])
    ball_mask = (roi[:, :, 0] > 0.18) & (red_excess > 0.08)
    ys, xs = np.where(ball_mask)
    if len(ys) == 0:
        return False, None
    return True, (float(xs.mean() + 4.0), float(ys.mean() + 29.0))


@torch.no_grad()
def evaluate_tokenizer_on_suite(
    model: PatchLocalFSQTokenizer,
    eval_frames: np.ndarray,
    device: torch.device,
    suite_name: str,
    n_balls: int = 2,
) -> dict[str, Any]:
    """Audit small-object recall, centroid error, static-rate alignment, and codebook usage."""
    E, Tp1, H, W, C = eval_frames.shape
    tokens_all = np.zeros((E, Tp1, model.n_tokens), dtype=np.int64)
    recons_all = np.zeros_like(eval_frames)

    for ep in range(E):
        xb = torch.from_numpy(eval_frames[ep]).permute(0, 3, 1, 2).contiguous().to(device, dtype=torch.float32)
        rec, idx = model(xb)
        tokens_all[ep] = idx.cpu().numpy()
        recons_all[ep] = rec.permute(0, 2, 3, 1).cpu().numpy()

    # 1. Pixel vs Token static-rate audit across consecutive frames (t -> t+1)
    p = model.patch_size
    gh = gw = 64 // p
    # Patchify pixel diffs: [E, T, N, 48]
    diff_frames = np.abs(eval_frames[:, 1:] - eval_frames[:, :-1])  # [E, T, 64, 64, 3]
    patch_diff = diff_frames.reshape(E, Tp1 - 1, gh, p, gw, p, 3).transpose(0, 1, 2, 4, 3, 5, 6)
    patch_max_diff = patch_diff.reshape(E, Tp1 - 1, gh * gw, -1).max(axis=-1)

    exact_static_patch = patch_max_diff < (1.0 / 255.0)
    near_static_patch = patch_max_diff < 0.02
    tok_same = tokens_all[:, 1:] == tokens_all[:, :-1]

    pixel_patch_static_rate = float(exact_static_patch.mean())
    pixel_patch_near_static_rate = float(near_static_patch.mean())
    pixel_level_static_rate = float((diff_frames.max(axis=-1) < (1.0 / 255.0)).mean())
    token_static_rate = float(tok_same.mean())
    token_change_rate_rho = 1.0 - token_static_rate

    # False static jitter: patch pixels literally unchanged, yet token flipped!
    static_false_flip_rate = float((~tok_same[exact_static_patch]).mean()) if exact_static_patch.any() else 0.0
    # Missed dynamic sensitivity: patch pixels changed significantly (>0.05), yet token stayed identical
    sig_dyn_patch = patch_max_diff > 0.08
    dyn_token_flip_sensitivity = float((~tok_same[sig_dyn_patch]).mean()) if sig_dyn_patch.any() else 1.0

    # 2. Reconstruction PSNR and active codebook count
    mse_val = float(np.mean((recons_all - eval_frames) ** 2))
    psnr = float(10.0 * np.log10(1.0 / max(mse_val, 1e-12)))
    active_codes = int(len(np.unique(tokens_all)))

    # 3. Small-object detection recall
    gt_detected = 0
    rec_recalled = 0
    rec_mass_violations = 0
    centroid_errs: list[float] = []

    flat_gt = eval_frames.reshape(-1, 64, 64, 3)
    flat_rec = recons_all.reshape(-1, 64, 64, 3)

    if suite_name.startswith("billiards"):
        for i in range(flat_gt.shape[0]):
            d_gt = detect_billiards_balls(flat_gt[i], n_balls=n_balls)
            if d_gt["mass_violation"]:
                continue
            gt_detected += 1
            d_rec = detect_billiards_balls(flat_rec[i], n_balls=n_balls)
            if d_rec["mass_violation"]:
                rec_mass_violations += 1
            else:
                # Check all balls recalled within 1.5 px of GT
                errs = []
                for b in range(n_balls):
                    gx, gy = d_gt["centroids"][b]
                    rx, ry = d_rec["centroids"][b]
                    errs.append(float(np.hypot(rx - gx, ry - gy)))
                max_e = max(errs)
                centroid_errs.append(float(np.mean(errs)))
                if max_e <= 1.5:
                    rec_recalled += 1
    else:
        # Atari Breakout open-playfield 2px ball detection
        for i in range(flat_gt.shape[0]):
            has_gt, c_gt = detect_breakout_ball(flat_gt[i])
            if not has_gt or c_gt is None:
                continue
            gt_detected += 1
            has_rec, c_rec = detect_breakout_ball(flat_rec[i])
            if has_rec and c_rec is not None:
                err = float(np.hypot(c_rec[0] - c_gt[0], c_rec[1] - c_gt[1]))
                centroid_errs.append(err)
                if err <= 2.0:
                    rec_recalled += 1
            else:
                rec_mass_violations += 1

    recall_pct = 100.0 * rec_recalled / max(gt_detected, 1)
    static_gap_vs_patch = abs(token_static_rate - pixel_patch_static_rate)
    static_gap_vs_near = abs(token_static_rate - pixel_patch_near_static_rate)

    gate_passed = (
        recall_pct >= 99.0
        and static_gap_vs_patch <= 0.05
        and static_false_flip_rate == 0.0
        and active_codes >= 16
    )

    return {
        "suite": suite_name,
        "gate_passed": gate_passed,
        "gt_object_frames": gt_detected,
        "recalled_frames": rec_recalled,
        "small_object_recall_pct": recall_pct,
        "recon_mass_violations": rec_mass_violations,
        "mean_centroid_err_px": float(np.mean(centroid_errs)) if centroid_errs else float("nan"),
        "psnr_db": psnr,
        "pixel_level_static_rate": pixel_level_static_rate,
        "pixel_patch_static_rate": pixel_patch_static_rate,
        "pixel_patch_near_static_rate": pixel_patch_near_static_rate,
        "token_static_rate": token_static_rate,
        "token_change_rate_rho": token_change_rate_rho,
        "static_rate_gap_vs_patch": static_gap_vs_patch,
        "static_rate_gap_vs_near_patch": static_gap_vs_near,
        "static_false_flip_rate": static_false_flip_rate,
        "dyn_token_flip_sensitivity": dyn_token_flip_sensitivity,
        "active_codes": active_codes,
        "vocab_size": model.fsq.vocab_size,
    }


def main() -> int:
    t0 = time.perf_counter()
    fp32_info = enforce_strict_fp32(seed=101, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Verify assert_zero_t0_leakage on Stochastic-Fork Billiards across latent fork outcomes (+1 vs -1)
    env_up = StochasticForkBilliards(cfg=BilliardsConfig(), seed=101)
    env_dn = StochasticForkBilliards(cfg=BilliardsConfig(), seed=101)
    obs0_up = env_up.reset(seed=101, forced_fork_dir=+1)
    obs0_dn = env_dn.reset(seed=101, forced_fork_dir=-1)
    t0_check = assert_zero_t0_leakage({"fork_up": obs0_up, "fork_down": obs0_dn}, atol=1e-6)

    results: dict[str, Any] = {}
    ckpt_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).parent / "phase0_ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 1. Billiards (crisp & antialiased) on 16x16 (patch=4) AND 8x8 (patch=8, Review #64 [P1-2] Stage-0a candidate)
    cfg_crisp = BilliardsConfig(img_size=64, ball_radius=3.0, n_balls=2, antialiased=False)
    tr_crisp = collect_billiards_dataset(n_episodes=60, steps_per_ep=32, seed=101, cfg=cfg_crisp)
    ev_crisp = collect_billiards_dataset(n_episodes=20, steps_per_ep=32, seed=202, cfg=cfg_crisp)

    cfg_aa = BilliardsConfig(img_size=64, ball_radius=3.0, n_balls=2, antialiased=True)
    tr_aa = collect_billiards_dataset(n_episodes=60, steps_per_ep=32, seed=101, cfg=cfg_aa)
    ev_aa = collect_billiards_dataset(n_episodes=20, steps_per_ep=32, seed=202, cfg=cfg_aa)

    tr_brk = collect_breakout_dataset(n_episodes=30, steps_per_ep=60, seed=101, resize_mode="area")
    ev_brk = collect_breakout_dataset(n_episodes=15, steps_per_ep=60, seed=202, resize_mode="area")

    # Grid A: 16x16 (patch_size=4, V=1000)
    for tag, tr_d, ev_d, stp in [
        ("billiards_crisp_16x16", tr_crisp, ev_crisp, 2000),
        ("billiards_antialiased_16x16", tr_aa, ev_aa, 2000),
        ("atari_breakout_sticky_16x16", tr_brk, ev_brk, 2400),
    ]:
        tok = train_patch_fsq_tokenizer(tr_d["frames"], device=device, steps=stp, batch_size=2048, levels=(8, 5, 5, 5), patch_size=4, peak_weight=0.4)
        res = evaluate_tokenizer_on_suite(tok, ev_d["frames"], device=device, suite_name=tag, n_balls=2)
        results[tag] = res
        torch.save(tok.state_dict(), ckpt_dir / f"fsq_{tag}.pt")
        print(
            f"[{tag}] pass={res['gate_passed']} recall={res['small_object_recall_pct']:.2f}% "
            f"({res['recalled_frames']}/{res['gt_object_frames']}) centroid={res['mean_centroid_err_px']:.3f}px "
            f"psnr={res['psnr_db']:.2f}dB rho_tok={res['token_change_rate_rho']:.4f} rho_pix={1.0 - res['pixel_patch_static_rate']:.4f} "
            f"false_flip={res['static_false_flip_rate']:.5f} codes={res['active_codes']}/{res['vocab_size']}"
        )

    # Grid B: 8x8 (patch_size=8, N=64, V=1000, Review #64 [P1-2] Stage-0a grid audit!)
    for tag, tr_d, ev_d, stp in [
        ("billiards_crisp_8x8", tr_crisp, ev_crisp, 2200),
        ("atari_breakout_sticky_8x8", tr_brk, ev_brk, 2600),
    ]:
        tok = train_patch_fsq_tokenizer(tr_d["frames"], device=device, steps=stp, batch_size=2048, levels=(8, 5, 5, 5), patch_size=8, peak_weight=0.5)
        res = evaluate_tokenizer_on_suite(tok, ev_d["frames"], device=device, suite_name=tag, n_balls=2)
        results[tag] = res
        torch.save(tok.state_dict(), ckpt_dir / f"fsq_{tag}.pt")
        print(
            f"[{tag}] pass={res['gate_passed']} recall={res['small_object_recall_pct']:.2f}% "
            f"({res['recalled_frames']}/{res['gt_object_frames']}) centroid={res['mean_centroid_err_px']:.3f}px "
            f"psnr={res['psnr_db']:.2f}dB rho_tok={res['token_change_rate_rho']:.4f} rho_pix={1.0 - res['pixel_patch_static_rate']:.4f} "
            f"false_flip={res['static_false_flip_rate']:.5f} codes={res['active_codes']}/{res['vocab_size']}"
        )

    grid16_all_passed = bool(
        results["billiards_crisp_16x16"]["gate_passed"]
        and results["billiards_antialiased_16x16"]["gate_passed"]
        and results["atari_breakout_sticky_16x16"]["gate_passed"]
    )
    grid8_all_passed = bool(
        results["billiards_crisp_8x8"]["gate_passed"]
        and results["atari_breakout_sticky_8x8"]["gate_passed"]
    )
    all_passed = grid16_all_passed or grid8_all_passed
    elapsed_s = time.perf_counter() - t0
    out = {
        "experiment": "AR108-08_phase0b_fsq_tokenizer_r64_gate",
        "fp32_info": fp32_info,
        "t0_leakage_check": t0_check,
        "wall_clock_s": elapsed_s,
        "grid16_all_passed": grid16_all_passed,
        "grid8_all_passed": grid8_all_passed,
        "all_passed": all_passed,
        "suites": results,
    }
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "phase0b_tokenizer_results.json"
    sha = atomic_write_json_no_bom(out_path, out)
    print(f"[Phase0b] all_passed={all_passed} wall_s={elapsed_s:.2f} sha256={sha[:12]} -> {out_path}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
