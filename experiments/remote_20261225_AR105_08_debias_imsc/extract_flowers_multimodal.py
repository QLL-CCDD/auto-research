#!/usr/bin/env python3
"""Extract frozen DINOv2-ViT-B/14 + CLIP-ViT-B/16 + BGE-base-en-v1.5 views on Oxford Flowers-102.

Strictly G12 (torch.float32, allow_tf32=False) and G29 (zero class-name leakage: uses real
Reed et al. per-image human descriptions from `efekankavalci/flowers102-captions` aligned
1-to-1 by `image_XXXXX.jpg` filename to official Oxford `imagelabels.mat`).
"""
from __future__ import annotations

import io
import re
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import scipy.io as sio
import torch
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoTokenizer,
    CLIPModel,
    CLIPProcessor,
)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tier1_harness import enforce_strict_fp32


def main() -> None:
    t0 = time.perf_counter()
    hw = enforce_strict_fp32(seed=0, deterministic=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    root = Path("/root/qll/ar-exp/AR105-08")
    out_path = root / "data" / "flowers20_dinov2_clip_bge.npz"
    print(f"[ExtractFlowers] Device={device} HW={hw}", flush=True)

    # 1. Load official Oxford imagelabels.mat & parquet images+captions aligned by image_XXXXX.jpg
    labels_all = sio.loadmat(root / "data" / "flowers102_cap" / "imagelabels.mat")["labels"].ravel().astype(np.int64)
    tbl = pq.read_table(root / "data" / "flowers102_cap" / "0000.parquet", columns=["image", "text"])
    n_tot = tbl.num_rows

    # Match exact image number from path (image_00001.jpg -> index 0 in imagelabels.mat)
    img_col = tbl["image"]
    txt_col = tbl["text"]
    matched_labels = np.zeros(n_tot, dtype=np.int64)
    for i in range(n_tot):
        p = img_col[i].as_py().get("path", "")
        m = re.search(r"image_(\d+)", p)
        if not m:
            raise ValueError(f"Cannot parse image index from path: {p}")
        img_id = int(m.group(1)) - 1
        matched_labels[i] = labels_all[img_id]

    # Select top-20 most populous classes, up to 100 images per class (deterministic index order)
    uniq, counts = np.unique(matched_labels, return_counts=True)
    top20_classes = np.sort(uniq[np.argsort(counts)[::-1][:20]])
    sel_indices = []
    sel_y = []
    for new_c, orig_c in enumerate(top20_classes):
        idx_c = np.where(matched_labels == orig_c)[0][:100]
        sel_indices.extend(idx_c.tolist())
        sel_y.extend([new_c] * len(idx_c))

    sel_indices = np.array(sel_indices, dtype=np.int64)
    sel_y = np.array(sel_y, dtype=np.int64)
    images = [Image.open(io.BytesIO(img_col[int(i)].as_py()["bytes"])).convert("RGB") for i in sel_indices]
    captions = [str(txt_col[int(i)].as_py()) for i in sel_indices]
    print(f"  Selected Flowers-20: n={len(images)}, K=20, sample caption={captions[0]!r}", flush=True)

    # 2. Extract frozen DINOv2-ViT-B/14 (strict FP32)
    t_d = time.perf_counter()
    dino_dir = str(root / "models" / "dinov2")
    dino_proc = AutoImageProcessor.from_pretrained(dino_dir, local_files_only=True)
    dino_mod = AutoModel.from_pretrained(dino_dir, local_files_only=True).to(device=device, dtype=torch.float32).eval()
    dino_feats = []
    bs = 64
    with torch.no_grad():
        for i in range(0, len(images), bs):
            inp = dino_proc(images=images[i : i + bs], return_tensors="pt")
            inp = {k: v.to(device=device, dtype=torch.float32) for k, v in inp.items()}
            out = dino_mod(**inp).last_hidden_state[:, 0, :]
            out = out / torch.linalg.norm(out, dim=1, keepdim=True).clamp(min=1e-8)
            dino_feats.append(out.cpu().numpy().astype(np.float32))
    X_dino = np.concatenate(dino_feats, axis=0)
    del dino_mod
    torch.cuda.empty_cache()
    print(f"  DINOv2 extracted: {X_dino.shape} in {time.perf_counter()-t_d:.1f}s", flush=True)

    # 3. Extract frozen CLIP-ViT-B/16 image embeddings (strict FP32)
    t_c = time.perf_counter()
    clip_dir = str(root / "models" / "clip")
    clip_proc = CLIPProcessor.from_pretrained(clip_dir, local_files_only=True)
    clip_mod = CLIPModel.from_pretrained(clip_dir, local_files_only=True).to(device=device, dtype=torch.float32).eval()
    clip_feats = []
    with torch.no_grad():
        for i in range(0, len(images), bs):
            inp = clip_proc(images=images[i : i + bs], return_tensors="pt")
            pix = inp["pixel_values"].to(device=device, dtype=torch.float32)
            out = clip_mod.get_image_features(pixel_values=pix)
            if not isinstance(out, torch.Tensor):
                out = out.pooler_output
            out = out / torch.linalg.norm(out, dim=1, keepdim=True).clamp(min=1e-8)
            clip_feats.append(out.cpu().numpy().astype(np.float32))
    X_clip = np.concatenate(clip_feats, axis=0)
    del clip_mod
    torch.cuda.empty_cache()
    print(f"  CLIP extracted: {X_clip.shape} in {time.perf_counter()-t_c:.1f}s", flush=True)

    # 4. Extract frozen BGE-base-en-v1.5 caption embeddings (strict FP32)
    t_b = time.perf_counter()
    bge_dir = str(root / "models" / "bge")
    bge_tok = AutoTokenizer.from_pretrained(bge_dir, local_files_only=True)
    bge_mod = AutoModel.from_pretrained(bge_dir, local_files_only=True).to(device=device, dtype=torch.float32).eval()
    bge_feats = []
    with torch.no_grad():
        for i in range(0, len(captions), 128):
            inp = bge_tok(captions[i : i + 128], padding=True, truncation=True, max_length=128, return_tensors="pt")
            inp = {k: v.to(device=device) for k, v in inp.items()}
            out = bge_mod(**inp).last_hidden_state[:, 0, :]
            out = out / torch.linalg.norm(out, dim=1, keepdim=True).clamp(min=1e-8)
            bge_feats.append(out.cpu().numpy().astype(np.float32))
    X_bge = np.concatenate(bge_feats, axis=0)
    del bge_mod
    torch.cuda.empty_cache()
    print(f"  BGE extracted: {X_bge.shape} in {time.perf_counter()-t_b:.1f}s", flush=True)

    np.savez_compressed(
        out_path,
        dinov2=X_dino,
        clip=X_clip,
        bge=X_bge,
        y=sel_y,
        orig_classes=top20_classes,
    )
    print(f"[ExtractFlowers] DONE in {time.perf_counter()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
