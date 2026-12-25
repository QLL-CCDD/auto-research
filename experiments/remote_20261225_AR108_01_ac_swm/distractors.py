"""Distractor background loader and compositing utilities for AR108-01 (AC-SWM).

Supports 4 strictly defined visual regimes:
  - clean: unperturbed MuJoCo RGB frames
  - static_bg: cross-episode static natural image (lambda_dist = 0 within episode)
  - slow_davis: temporally smooth real DAVIS video playback (small lambda_dist)
  - stochastic_jitter: per-step unpredictable random DAVIS frame + color/crop jitter

Guarantees strictly disjoint DAVIS train vs. eval video splits (verified by assertion).
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


DAVIS_URLS = [
    "https://data.davischallenge.org/davis/2017/DAVIS-2017-trainval-480p.zip",
    "https://data.davischallenge.org/davis/2016/DAVIS-data.zip",
]


def _download_and_extract_davis(cache_dir: Path) -> Optional[Path]:
    """Download real DAVIS 480p videos into cache_dir and return JPEGImages path."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    for candidate in [
        cache_dir / "DAVIS" / "JPEGImages" / "480p",
        cache_dir / "DAVIS-2017-trainval-480p" / "DAVIS" / "JPEGImages" / "480p",
    ]:
        if candidate.is_dir() and len(list(candidate.iterdir())) >= 30:
            return candidate

    for url in DAVIS_URLS:
        zip_path = cache_dir / Path(url).name
        try:
            if not zip_path.exists() or zip_path.stat().st_size < 10_000_000:
                print(f"[davis] downloading real DAVIS videos from {url} ...", flush=True)
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=180) as resp, open(zip_path, "wb") as fout:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        fout.write(chunk)
            print(f"[davis] extracting JPEGImages/480p from {zip_path.name} ...", flush=True)
            with zipfile.ZipFile(zip_path, "r") as zf:
                members = [
                    m for m in zf.namelist()
                    if "JPEGImages/480p/" in m and m.lower().endswith((".jpg", ".jpeg", ".png"))
                ]
                for m in members:
                    zf.extract(m, cache_dir)
            for candidate in [
                cache_dir / "DAVIS" / "JPEGImages" / "480p",
                cache_dir / "DAVIS-2017-trainval-480p" / "DAVIS" / "JPEGImages" / "480p",
            ]:
                if candidate.is_dir() and len(list(candidate.iterdir())) >= 30:
                    return candidate
        except Exception as exc:
            print(f"[davis] warning: failed {url}: {exc}", flush=True)
    return None


class DAVISVideoBank:
    """In-memory bank of real DAVIS video frames resized to (H, W, 3) uint8.

    Strictly partitions video sequences into disjoint train and eval splits.
    """

    def __init__(
        self,
        img_size: int = 64,
        cache_dir: str = "/tmp/davis_cache",
        max_train_videos: int = 36,
        max_eval_videos: int = 18,
        max_frames_per_video: int = 60,
    ) -> None:
        self.img_size = int(img_size)
        self.cache_dir = Path(cache_dir)
        self.source = "unknown"

        # Fast path: pre-packed real DAVIS 2017 64x64 archive (downloaded from official DAVIS-2017-trainval-480p.zip)
        npz_path = self.cache_dir if self.cache_dir.suffix == ".npz" else (self.cache_dir / "davis_64x64.npz")
        if npz_path.is_file():
            data = np.load(npz_path, allow_pickle=False)
            seq_names = sorted([k for k in data.files if not k.startswith("__")])
            seq_names.sort(key=lambda name: hashlib.sha256(name.encode("utf-8")).hexdigest())
            if len(seq_names) < max_train_videos + max_eval_videos:
                n_eval = max(10, len(seq_names) // 3)
                n_train = len(seq_names) - n_eval
            else:
                n_train = max_train_videos
                n_eval = max_eval_videos
            self.train_names = seq_names[:n_train]
            self.eval_names = seq_names[n_train : n_train + n_eval]
            assert set(self.train_names).isdisjoint(set(self.eval_names)), (
                "DAVIS train/eval video splits must be strictly disjoint!"
            )
            self.splits = {
                "train": [data[k][:max_frames_per_video].astype(np.uint8) for k in self.train_names],
                "eval": [data[k][:max_frames_per_video].astype(np.uint8) for k in self.eval_names],
            }
            self.source = f"real_DAVIS_2017_npz:{npz_path}"
            print(
                f"[davis] loaded {len(self.splits['train'])} train videos & "
                f"{len(self.splits['eval'])} eval videos ({self.source})",
                flush=True,
            )
            return

        jpeg_root = _download_and_extract_davis(self.cache_dir)

        if jpeg_root is None:
            raise RuntimeError(
                "Failed to fetch real DAVIS video sequences. "
                "Per benchmark contract, synthetic fallback is disallowed for DAVIS regime."
            )

        self.source = f"real_DAVIS:{jpeg_root}"
        seq_dirs = sorted([d for d in jpeg_root.iterdir() if d.is_dir()])
        valid_seqs: List[Tuple[str, List[Path]]] = []
        for d in seq_dirs:
            frames = sorted([p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
            if len(frames) >= 25:
                valid_seqs.append((d.name, frames[:max_frames_per_video]))

        if len(valid_seqs) < max_train_videos + max_eval_videos:
            n_eval = max(10, len(valid_seqs) // 3)
            n_train = len(valid_seqs) - n_eval
        else:
            n_train = max_train_videos
            n_eval = max_eval_videos

        # Deterministic hash-ordered split so alphabetical similarity doesn't leak
        valid_seqs.sort(key=lambda item: hashlib.sha256(item[0].encode("utf-8")).hexdigest())
        train_specs = valid_seqs[:n_train]
        eval_specs = valid_seqs[n_train : n_train + n_eval]

        self.train_names = [s[0] for s in train_specs]
        self.eval_names = [s[0] for s in eval_specs]
        assert set(self.train_names).isdisjoint(set(self.eval_names)), (
            "DAVIS train/eval video splits must be strictly disjoint!"
        )

        self.splits: Dict[str, List[np.ndarray]] = {
            "train": [self._load_sequence(frames) for _, frames in train_specs],
            "eval": [self._load_sequence(frames) for _, frames in eval_specs],
        }
        print(
            f"[davis] loaded {len(self.splits['train'])} train videos & "
            f"{len(self.splits['eval'])} eval videos ({self.source})",
            flush=True,
        )

    def _load_sequence(self, frame_paths: List[Path]) -> np.ndarray:
        arr = np.empty((len(frame_paths), self.img_size, self.img_size, 3), dtype=np.uint8)
        for i, p in enumerate(frame_paths):
            with Image.open(p) as im:
                im = im.convert("RGB").resize((self.img_size, self.img_size), Image.BILINEAR)
                arr[i] = np.asarray(im, dtype=np.uint8)
        return arr

    def metadata(self) -> Dict[str, object]:
        return {
            "source": self.source,
            "img_size": self.img_size,
            "n_train_videos": len(self.train_names),
            "n_eval_videos": len(self.eval_names),
            "train_eval_disjoint": set(self.train_names).isdisjoint(set(self.eval_names)),
            "train_video_sample": self.train_names[:5],
            "eval_video_sample": self.eval_names[:5],
        }

    def sample_episode_state(self, regime: str, split: str, rng: np.random.Generator) -> Dict[str, object]:
        """Initialize per-episode distractor parameters."""
        vids = self.splits[split]
        n_vids = len(vids)
        vid_idx = int(rng.integers(0, n_vids))
        seq = vids[vid_idx]
        start_frame = int(rng.integers(0, len(seq)))
        direction = int(rng.choice([-1, 1]))
        speed = float(rng.uniform(0.35, 0.65))  # slow smooth playback: < 1 frame/step
        return {
            "regime": regime,
            "split": split,
            "vid_idx": vid_idx,
            "n_vids": n_vids,
            "start_frame": start_frame,
            "direction": direction,
            "speed": speed,
        }

    def render_background(
        self,
        ep_state: Dict[str, object],
        step: int,
        rng: np.random.Generator,
    ) -> Tuple[Optional[np.ndarray], np.ndarray]:
        """Return (bg_rgb [H,W,3] uint8 or None for clean, bg_feat [8] float32)."""
        regime = str(ep_state["regime"])
        if regime == "clean":
            return None, np.zeros(8, dtype=np.float32)

        split = str(ep_state["split"])
        vids = self.splits[split]
        n_vids = len(vids)

        if regime == "static_bg":
            vid_idx = int(ep_state["vid_idx"])
            seq = vids[vid_idx]
            frame_idx = int(ep_state["start_frame"]) % len(seq)
            bg = seq[frame_idx]
            phase = float(frame_idx) / max(1, len(seq) - 1)
        elif regime == "slow_davis":
            vid_idx = int(ep_state["vid_idx"])
            seq = vids[vid_idx]
            L = len(seq)
            pos = float(ep_state["start_frame"]) + float(ep_state["direction"]) * float(ep_state["speed"]) * float(step)
            # Smooth triangle wave (ping-pong) so velocity is continuous without jumps
            period = max(2, 2 * (L - 1))
            m = pos % period
            fpos = m if m <= (L - 1) else (period - m)
            lo = int(np.floor(fpos))
            hi = min(L - 1, lo + 1)
            frac = float(fpos - lo)
            if frac < 1e-4:
                bg = seq[lo]
            else:
                bg = np.clip(
                    np.round((1.0 - frac) * seq[lo].astype(np.float32) + frac * seq[hi].astype(np.float32)),
                    0,
                    255,
                ).astype(np.uint8)
            phase = fpos / max(1, L - 1)
        elif regime == "stochastic_jitter":
            vid_idx = int(rng.integers(0, n_vids))
            seq = vids[vid_idx]
            frame_idx = int(rng.integers(0, len(seq)))
            bg = seq[frame_idx].copy()
            # Unpredictable spatial shift + mild color jitter per step
            sy = int(rng.integers(-12, 13))
            sx = int(rng.integers(-12, 13))
            bg = np.roll(np.roll(bg, sy, axis=0), sx, axis=1)
            gain = rng.uniform(0.75, 1.25, size=(1, 1, 3)).astype(np.float32)
            bias = rng.uniform(-20.0, 20.0, size=(1, 1, 3)).astype(np.float32)
            bg = np.clip(bg.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
            phase = float(frame_idx) / max(1, len(seq) - 1)
        else:
            raise ValueError(f"Unknown regime: {regime}")

        angle = 2.0 * np.pi * (float(vid_idx) / max(1, n_vids))
        rgb_f = bg.astype(np.float32) / 255.0
        mean_rgb = rgb_f.mean(axis=(0, 1))
        std_rgb = rgb_f.std(axis=(0, 1))
        bg_feat = np.array(
            [
                np.sin(angle),
                np.cos(angle),
                phase,
                mean_rgb[0],
                mean_rgb[1],
                mean_rgb[2],
                float(std_rgb.mean()),
                float(rgb_f[:, :, 0].mean() - rgb_f[:, :, 2].mean()),
            ],
            dtype=np.float32,
        )
        return bg, bg_feat


def composite_background(rgb: np.ndarray, bg_mask: np.ndarray, bg_rgb: Optional[np.ndarray]) -> np.ndarray:
    """Composite bg_rgb onto pixels where bg_mask is True, preserving foreground cleanly."""
    if bg_rgb is None:
        return rgb
    out = rgb.copy()
    out[bg_mask] = bg_rgb[bg_mask]
    return out
