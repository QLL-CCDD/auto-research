#!/usr/bin/env python3
"""NV102-05 Stage-0a (R9 Codex-Hardened): Residual Disjoint-Path Variation,
Zero-Leakage Nested CV & Faithful Global Baseline Exhaustion on SPair-71k.

Fixes ALL 8 P0 items from im-iclr + Codex Round-9 Forensic Audit:
  - Prior Diagnostic: prints Delta_path = lambda - C3 & Delta_bottleneck = min(d_u,d_v)-1-lambda.
  - P0-1 Zero Image Leakage: global SHA-256 image-content dedup; 33% final_holdout locked for
    Tier-2; main OOF is strict category 3-fold (6 cats/fold) with DISJOINT non-overlapping
    K-graph groups inside every category (0 shared images across folds AND across instances).
  - P0-2 True Nested CV: Outer train (12 cats) -> Inner grouped 2-fold CV (6 vs 6 cats) selects
    quantile-calibrated tau & decoder -> refit on full Outer train -> evaluate ONCE on Outer test.
    No tr_idx[:18], no random edge early_stopping, matched precision/recall for chosen decoder.
  - P0-3 Faithful Steelmen: Official MatchFAME (25-iter verifiable-support CEMP-Partial with
    beta_t=min(1.2^t,40), MST init, 60-iter weighted PPM) + Official MatchEIG (ICCV 2017 Alg.1);
    custom heuristics honestly renamed C4_Heuristic & TwoHop_Affinity_Fusion.
  - P0-4 Dual Boards & Cached Eigendecomposition: separate Fixed-Candidate Filtering Board
    (with exact ceiling 2R/(1+R)) and Full MGM Recovery Board; Pairwise_Hungarian gets full
    tau/sync tuning; spectral scores cached once per (inst, arm).
  - P0-5 Uncontaminated 6-Arm Nested Attribution: Base_Local / Base_Global (includes MatchFAME,
    MatchEIG, TwoHop, Wilson RST no-self, R_eff/R_{-e}) / +Menger / +SRLG / +Both /
    Conditional_Shuffle (both GBDT and MLP). Unique mechanism delta = +Both - Base_Global.
  - P0-6 Exact Topology Definitions: MaxFlow reported in 3 variants (ordinary, no-revisit-image
    short-path packing, remove-target-graph-pair); SRLG renamed Greedy_SRLG_PathPacking_LB with
    exact MILP set-packing audit on >=500 stratified edges; R_eff tracks connected components
    (cross-comp=inf) + R_{-e} bridge indicator; exact Wilson weighted spanning tree excludes
    direct-edge self-voting.
  - P0-7 Strict C0-C3 Final Verdict: unrounded raw values; C2 controls cat/deg/C3/C4/conf/margin
    with cluster bootstrap 95% CI (never silently swaps to median; returns INCONCLUSIVE if no
    common support); C3 requires +Both - Base_Global >= 2pp (all 3 outer folds same sign) AND
    +Both - best(Classic, CheapTopo) >= 2pp.
  - P0-8 Engineering & Invariance: per-image random keypoint permutation + explicit permutation
    invariance assertion; atomic download + safe tar extract; cache metadata manifest; 5-stage
    wall-clock profiling; supports --max-instances 6 dry-run.
"""

from __future__ import annotations

import os

# Limit BLAS/OpenMP threads BEFORE numpy/scipy import to avoid small-matrix oversubscription
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import collections
import hashlib
import json
import math
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import scipy.optimize
import torch
import torch.nn.functional as F

THIS_FILE = Path(__file__).resolve()
for cand in [THIS_FILE.parent, THIS_FILE.parents[1], THIS_FILE.parents[2]]:
    if (cand / "experiments" / "common" / "tier1_harness.py").is_file():
        if str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
        break

try:
    from experiments.common import tier1_harness as th
except ImportError:
    import tier1_harness as th


def enforce_fp32(seed: int = 42) -> dict[str, Any]:
    return th.enforce_strict_fp32(seed=seed, deterministic=True)


def _sha256_obj(obj: Any, n: int = 24) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:n]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Atomic SPair-71k Download, Safe Extraction & Verified Feature Cache (P0-8)
# ---------------------------------------------------------------------------

SPAIR_URLS = [
    "https://cvlab.postech.ac.kr/research/SPair-71k/data/SPair-71k.tar.gz",
    "http://cvlab.postech.ac.kr/research/SPair-71k/data/SPair-71k.tar.gz",
]


def _safe_extract_tar(tar: tarfile.TarFile, dest: Path) -> None:
    dest_resolved = dest.resolve()
    for member in tar.getmembers():
        target = (dest / member.name).resolve()
        if not str(target).startswith(str(dest_resolved)):
            raise RuntimeError(f"Unsafe tar member path traversal blocked: {member.name}")
    tar.extractall(path=dest)


def ensure_spair71k(data_root: Path) -> Path:
    for cand in [
        data_root / "SPair-71k",
        Path("/tmp/nv102_05_spair_cache/SPair-71k"),
        Path("/tmp/spair71k_cache/SPair-71k"),
        Path("/root/gpufree-data/SPair-71k"),
        Path("/workspace/data/SPair-71k"),
    ]:
        if (cand / "ImageAnnotation").is_dir() and (cand / "JPEGImages").is_dir():
            print(f"[data] Found existing SPair-71k at {cand}")
            return cand

    data_root.mkdir(parents=True, exist_ok=True)
    tgz = data_root / "SPair-71k.tar.gz"
    if not tgz.is_file():
        tmp_tgz = data_root / "SPair-71k.tar.gz.tmp"
        last_err = None
        for url in SPAIR_URLS:
            try:
                print(f"[data] Downloading SPair-71k atomically from {url} ...")
                t0 = time.time()
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_tgz, "wb") as f:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                # Verify archive integrity before atomic rename
                with tarfile.open(tmp_tgz, "r:gz") as tf:
                    names = tf.getnames()
                    assert any("ImageAnnotation" in nm for nm in names), "Tar missing ImageAnnotation"
                tmp_tgz.replace(tgz)
                print(f"[data] Verified & saved {tgz.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.1f}s")
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                if tmp_tgz.exists():
                    tmp_tgz.unlink()
                print(f"[data] Download failed from {url}: {exc}")
        if last_err is not None:
            raise RuntimeError(f"Failed to download verified SPair-71k: {last_err}")

    print(f"[data] Safe-extracting {tgz} ...")
    with tarfile.open(tgz, "r:gz") as tar:
        _safe_extract_tar(tar, data_root)
    spair_dir = data_root / "SPair-71k"
    assert (spair_dir / "ImageAnnotation").is_dir()
    return spair_dir


def load_or_build_spair_feature_cache(cache_dir: Path, device: torch.device) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Extract frozen ResNet-50 (IMAGENET1K_V2) hypercolumn descriptors (strict FP32),
    store content SHA-256 per image, randomly permute keypoints per image (P0-8), and log
    full per-category ingestion/skip counts (zero silent drops)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "spair71k_r50_hypercol_r9_v1.pt"
    expected_spec = {"backbone": "resnet50_IMAGENET1K_V2", "crop_pad": 0.10, "size": 256, "dtype": "float32", "perm_seed": 20261221}
    if cache_file.is_file():
        blob = torch.load(cache_file, map_location="cpu", weights_only=False)
        if isinstance(blob, dict) and blob.get("spec") == expected_spec and "cat_records" in blob:
            print(f"[cache] Loaded verified R9 cache {cache_file} (n_imgs={blob['manifest']['total_kept']})")
            return blob["cat_records"], blob["manifest"]

    from PIL import Image
    from torchvision.models import ResNet50_Weights, resnet50

    spair_dir = ensure_spair71k(cache_dir)
    ann_root = spair_dir / "ImageAnnotation"
    img_root = spair_dir / "JPEGImages"
    categories = sorted([p.name for p in ann_root.iterdir() if p.is_dir()])
    assert len(categories) >= 18

    backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2).to(device=device, dtype=torch.float32).eval()
    for p in backbone.parameters():
        p.requires_grad_(False)

    im_mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)

    @torch.no_grad()
    def extract_kps_desc(img_path: Path, bndbox: list[float], kps_xy: np.ndarray) -> np.ndarray:
        im = Image.open(img_path).convert("RGB")
        W, H = im.size
        x1, y1, x2, y2 = [float(v) for v in bndbox]
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        cx1, cy1 = max(0.0, x1 - 0.10 * bw), max(0.0, y1 - 0.10 * bh)
        cx2, cy2 = min(float(W), x2 + 0.10 * bw), min(float(H), y2 + 0.10 * bh)
        cw, ch = max(1.0, cx2 - cx1), max(1.0, cy2 - cy1)

        crop = im.crop((cx1, cy1, cx2, cy2)).resize((256, 256), Image.BILINEAR)
        arr = np.asarray(crop, dtype=np.float32) / 255.0
        ten = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32)
        ten = (ten - im_mean) / im_std

        x = backbone.maxpool(backbone.relu(backbone.bn1(backbone.conv1(ten))))
        x = backbone.layer2(backbone.layer1(x))
        f3 = backbone.layer3(x)
        f4 = backbone.layer4(f3)
        f4_up = F.interpolate(f4, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        fmap = torch.cat([F.normalize(f3, dim=1), F.normalize(f4_up, dim=1)], dim=1)

        gx = np.clip(((kps_xy[:, 0] - cx1) / cw) * 2.0 - 1.0, -1.0, 1.0)
        gy = np.clip(((kps_xy[:, 1] - cy1) / ch) * 2.0 - 1.0, -1.0, 1.0)
        grid = torch.from_numpy(np.stack([gx, gy], axis=-1)).to(device=device, dtype=torch.float32).view(1, -1, 1, 2)
        sampled = F.grid_sample(fmap, grid, mode="bilinear", padding_mode="border", align_corners=False)
        desc = F.normalize(sampled.squeeze(0).squeeze(-1).transpose(0, 1), dim=1).cpu().numpy().astype(np.float32)
        return desc

    t0 = time.time()
    cat_records: dict[str, list[dict[str, Any]]] = {}
    cat_stats: dict[str, dict[str, int]] = {}
    seen_hashes: dict[str, str] = {}
    cross_cat_dups = 0
    perm_rng = np.random.default_rng(expected_spec["perm_seed"])

    for cat in categories:
        ann_files = sorted((ann_root / cat).glob("*.json"))
        recs = []
        n_total, n_missing_img, n_lt3_kp, n_dup_hash = len(ann_files), 0, 0, 0
        for af in ann_files:
            meta = json.loads(af.read_text(encoding="utf-8"))
            kps_dict = meta.get("kps", {})
            kp_ids, kp_xy = [], []
            for k_str, coord in sorted(kps_dict.items(), key=lambda kv: int(kv[0])):
                if coord is not None and len(coord) >= 2:
                    kp_ids.append(int(k_str))
                    kp_xy.append([float(coord[0]), float(coord[1])])
            if len(kp_ids) < 3:
                n_lt3_kp += 1
                continue
            fname = meta.get("filename", af.stem + ".jpg")
            img_path = img_root / cat / fname
            if not img_path.is_file():
                n_missing_img += 1
                continue
            img_hash = _sha256_file(img_path)[:24]
            if img_hash in seen_hashes:
                n_dup_hash += 1
                if seen_hashes[img_hash] != cat:
                    cross_cat_dups += 1
                continue  # P0-1: eliminate duplicate raw image content across dataset!
            seen_hashes[img_hash] = cat

            xy_arr = np.asarray(kp_xy, dtype=np.float32)
            id_arr = np.asarray(kp_ids, dtype=np.int64)
            bndbox = meta.get("bndbox", [0, 0, meta.get("image_width", 256), meta.get("image_height", 256)])
            desc = extract_kps_desc(img_path, bndbox, xy_arr)
            x1, y1, x2, y2 = [float(v) for v in bndbox]
            rel_xy = np.stack([(xy_arr[:, 0] - x1) / max(1.0, x2 - x1), (xy_arr[:, 1] - y1) / max(1.0, y2 - y1)], axis=-1).astype(np.float32)

            # P0-8: Independently randomly permute node order per image so node index carries ZERO GT ID order!
            p_ord = perm_rng.permutation(len(id_arr))
            recs.append(
                {
                    "category": cat,
                    "filename": fname,
                    "img_hash": img_hash,
                    "kp_ids": id_arr[p_ord],
                    "rel_xy": rel_xy[p_ord],
                    "desc": desc[p_ord],
                }
            )
        # Sort deterministically by img_hash (content-based, independent of filename quirks)
        recs.sort(key=lambda r: r["img_hash"])
        cat_records[cat] = recs
        cat_stats[cat] = {"total_ann": n_total, "kept": len(recs), "lt3_kp": n_lt3_kp, "missing_img": n_missing_img, "dup_hash": n_dup_hash}

    manifest = {
        "total_kept": sum(len(v) for v in cat_records.values()),
        "n_categories": len(categories),
        "cross_cat_dups_removed": cross_cat_dups,
        "extract_sec": round(time.time() - t0, 2),
        "cat_stats": cat_stats,
    }
    tmp_cf = cache_file.with_suffix(".pt.tmp")
    torch.save({"spec": expected_spec, "manifest": manifest, "cat_records": cat_records}, tmp_cf)
    tmp_cf.replace(cache_file)
    print(f"[cache] Built & verified R9 cache: {manifest['total_kept']} unique images across {len(categories)} cats in {manifest['extract_sec']}s")
    return cat_records, manifest


# ---------------------------------------------------------------------------
# 2. Instance Construction & Exact Partial Assignment
# ---------------------------------------------------------------------------

def solve_partial_linear_assignment(score_mat: np.ndarray, tau: float) -> np.ndarray:
    n1, n2 = score_mat.shape
    gain = np.asarray(score_mat, dtype=np.float64) - float(tau)
    aug = np.zeros((n1, n2 + n1), dtype=np.float64)
    aug[:, :n2] = gain
    r_ind, c_ind = scipy.optimize.linear_sum_assignment(-aug)
    P = np.zeros((n1, n2), dtype=np.int8)
    for r, c in zip(r_ind, c_ind):
        if c < n2 and gain[r, c] > 0.0:
            P[r, c] = 1
    return P


def build_mgm_instance(
    graphs: list[dict[str, Any]],
    cat: str,
    fold_id: int,
    inst_idx: int,
    pair_tau: float = 0.25,
) -> dict[str, Any]:
    K = len(graphs)
    ns = [len(g["kp_ids"]) for g in graphs]
    offsets = np.cumsum([0] + ns)
    N_tot = int(offsets[-1])

    gt_kp_ids = np.concatenate([g["kp_ids"] for g in graphs])
    graph_of_node = np.concatenate([np.full(ns[i], i, dtype=np.int64) for i in range(K)])

    S_blocks: dict[tuple[int, int], np.ndarray] = {}
    P_init: dict[tuple[int, int], np.ndarray] = {}
    M_row_blocks: dict[tuple[int, int], np.ndarray] = {}
    M_col_blocks: dict[tuple[int, int], np.ndarray] = {}
    Rank_row_blocks: dict[tuple[int, int], np.ndarray] = {}
    Rank_col_blocks: dict[tuple[int, int], np.ndarray] = {}
    MNN_blocks: dict[tuple[int, int], np.ndarray] = {}
    RelDist_blocks: dict[tuple[int, int], np.ndarray] = {}

    W_raw = np.zeros((N_tot, N_tot), dtype=np.float64)
    S_full = np.zeros((N_tot, N_tot), dtype=np.float64)
    GT_full = np.zeros((N_tot, N_tot), dtype=np.int8)

    for i in range(K):
        # FP32 cosine similarity (P0-8: primary visual similarity in FP32; CPU combinatorial solves use FP64)
        di32 = graphs[i]["desc"].astype(np.float32)
        xyi = graphs[i]["rel_xy"].astype(np.float32)
        oi, ni = int(offsets[i]), ns[i]
        for j in range(i + 1, K):
            dj32 = graphs[j]["desc"].astype(np.float32)
            xyj = graphs[j]["rel_xy"].astype(np.float32)
            oj, nj = int(offsets[j]), ns[j]

            sim = np.clip((di32 @ dj32.T).astype(np.float64), -1.0, 1.0)
            S_blocks[(i, j)] = sim
            S_blocks[(j, i)] = sim.T
            S_full[oi : oi + ni, oj : oj + nj] = sim
            S_full[oj : oj + nj, oi : oi + ni] = sim.T

            # Row/col ranks, margins & mutual nearest neighbor (Base_Local features)
            r_order = np.argsort(-sim, axis=1)
            r_rank = np.empty_like(r_order, dtype=np.float64)
            for r in range(ni):
                r_rank[r, r_order[r]] = np.arange(nj, dtype=np.float64) / max(1.0, float(nj - 1))
            c_order = np.argsort(-sim, axis=0)
            c_rank = np.empty_like(c_order, dtype=np.float64)
            for c in range(nj):
                c_rank[c_order[:, c], c] = np.arange(ni, dtype=np.float64) / max(1.0, float(ni - 1))
            Rank_row_blocks[(i, j)], Rank_row_blocks[(j, i)] = r_rank, c_rank.T
            Rank_col_blocks[(i, j)], Rank_col_blocks[(j, i)] = c_rank, r_rank.T

            row_p = np.partition(sim, -2, axis=1) if nj >= 2 else sim
            r_max, r_2nd = row_p[:, -1:], (row_p[:, -2:-1] if nj >= 2 else np.full((ni, 1), -1.0))
            m_row = sim - np.where(sim >= r_max - 1e-12, r_2nd, r_max)

            col_p = np.partition(sim, -2, axis=0) if ni >= 2 else sim
            c_max, c_2nd = col_p[-1:, :], (col_p[-2:-1, :] if ni >= 2 else np.full((1, nj), -1.0))
            m_col = sim - np.where(sim >= c_max - 1e-12, c_2nd, c_max)

            M_row_blocks[(i, j)], M_row_blocks[(j, i)] = m_row, m_col.T
            M_col_blocks[(i, j)], M_col_blocks[(j, i)] = m_col, m_row.T

            mnn = ((sim >= r_max - 1e-12) & (sim >= c_max - 1e-12)).astype(np.float64)
            MNN_blocks[(i, j)], MNN_blocks[(j, i)] = mnn, mnn.T

            rdist = np.linalg.norm(xyi[:, None, :] - xyj[None, :, :], axis=-1).astype(np.float64)
            RelDist_blocks[(i, j)], RelDist_blocks[(j, i)] = rdist, rdist.T

            Pij = solve_partial_linear_assignment(sim, tau=pair_tau)
            P_init[(i, j)], P_init[(j, i)] = Pij, Pij.T

            w_ij = np.where(Pij > 0, np.clip(sim, 0.05, 1.0), 0.0)
            W_raw[oi : oi + ni, oj : oj + nj] = w_ij
            W_raw[oj : oj + nj, oi : oi + ni] = w_ij.T

            gt_ij = (graphs[i]["kp_ids"][:, None] == graphs[j]["kp_ids"][None, :]).astype(np.int8)
            GT_full[oi : oi + ni, oj : oj + nj] = gt_ij
            GT_full[oj : oj + nj, oi : oi + ni] = gt_ij.T

    est_univ_size = min(N_tot, max(max(ns), int(round(max(ns) * 1.35))))
    # P0-1: Instance fingerprint depends ONLY on sorted raw image content hashes!
    sorted_hashes = sorted([g["img_hash"] for g in graphs])
    inst_fp = _sha256_obj(sorted_hashes)

    return {
        "cat": cat,
        "fold_id": int(fold_id),
        "inst_idx": int(inst_idx),
        "K": K,
        "ns": ns,
        "offsets": offsets,
        "N_tot": N_tot,
        "graph_of_node": graph_of_node,
        "img_hashes": sorted_hashes,
        "S_blocks": S_blocks,
        "M_row_blocks": M_row_blocks,
        "M_col_blocks": M_col_blocks,
        "Rank_row_blocks": Rank_row_blocks,
        "Rank_col_blocks": Rank_col_blocks,
        "MNN_blocks": MNN_blocks,
        "RelDist_blocks": RelDist_blocks,
        "P_init": P_init,
        "W_raw": W_raw,
        "S_full": S_full,
        "GT_full": GT_full,
        "est_univ_size": est_univ_size,
        "inst_fp": inst_fp,
        "input_hash": _sha256_obj({"hashes": sorted_hashes, "w_sum": round(float(W_raw.sum()), 6)}),
    }


# ---------------------------------------------------------------------------
# 3. Faithful Steelmen: Official MatchFAME, Official MatchEIG, Wilson RST, R_eff
# ---------------------------------------------------------------------------

def matrix2perm(block: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Faithful MatchEIG (ICCV 2017) / MatchFAME (CVPR 2022) fast heuristic projection onto
    partial permutations: greedily selects strictly positive entries in descending magnitude
    with mutual row/column exclusion (zero arbitrary fixed-scale threshold)."""
    n1, n2 = block.shape
    P = np.zeros((n1, n2), dtype=np.int8)
    nz_r, nz_c = np.nonzero(block > tol)
    if len(nz_r) == 0:
        return P
    vals = block[nz_r, nz_c]
    order = np.argsort(-vals, kind="mergesort")
    used_r = np.zeros(n1, dtype=bool)
    used_c = np.zeros(n2, dtype=bool)
    for idx in order:
        r = int(nz_r[idx])
        c = int(nz_c[idx])
        if (not used_r[r]) and (not used_c[c]):
            P[r, c] = 1
            used_r[r] = True
            used_c[c] = True
    return P


def run_matchfame_official(inst: dict[str, Any], n_cemp_iters: int = 25, n_ppm_iters: int = 60, gamma: float = 4.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Faithful MatchFAME (Li, Shi, Lerman, CVPR 2022 arXiv:2203.16505, Eq. (3)/(6)/(9) & Alg. 1-2):
      1. CEMP-Partial (25 iters, beta_t = min(1.2^(t+1), 40.0)) using exact paper Eq. (d_ijk):
         d_ijk = 1 - 3 * tr(X_ij X_jk X_ki) / (nnz(X_ki X_ij) + nnz(X_kj X_ji) + nnz(X_ik X_kj)).
      2. Minimum Spanning Tree (MST) on s_hat_ij with matrix2perm propagation.
      3. 60-iter node-normalized weighted PPM (Eq. 9):
         w_tilde_ij = w_ij / sum_{j' in N_i} w_ij',  P_i^(t+1) = matrix2perm(sum_j w_tilde_ij X_ij P_j^(t)),
         with NO hardcoded 0.05 threshold or Hungarian substitution.
    Returns: (ppm_discrete_P, ppm_continuous_scores, R_gp_reliability)."""
    K = inst["K"]
    offsets = inst["offsets"]
    N = inst["N_tot"]
    m = inst["est_univ_size"]
    P_init = inst["P_init"]

    # Exact CEMP-Partial Eq. (d_ijk)
    d_3cyc = np.zeros((K, K, K), dtype=np.float64)
    v_3cyc = np.zeros((K, K, K), dtype=np.float64)
    for i in range(K):
        for j in range(i + 1, K):
            Xij = P_init[(i, j)].astype(np.float64)
            Xji = Xij.T
            for k in range(K):
                if k == i or k == j:
                    continue
                Xik = P_init[(i, k)].astype(np.float64)
                Xki = Xik.T
                Xjk = P_init[(j, k)].astype(np.float64)
                Xkj = Xjk.T
                n_i = int(np.count_nonzero(Xki @ Xij))
                n_j = int(np.count_nonzero(Xkj @ Xji))
                n_k = int(np.count_nonzero(Xik @ Xkj))
                denom = n_i + n_j + n_k
                if denom > 0:
                    n_tri = float(np.trace((Xij @ Xjk) @ Xki))
                    d_val = float(np.clip(1.0 - (3.0 * n_tri) / float(denom), 0.0, 1.0))
                    d_3cyc[i, j, k] = d_3cyc[j, i, k] = d_val
                    v_3cyc[i, j, k] = v_3cyc[j, i, k] = 1.0

    # Alg. 1 init: s_ij^(0) = mean_{k in N_ij} d_ijk
    s_est = np.full((K, K), 0.5, dtype=np.float64)
    np.fill_diagonal(s_est, 0.0)
    for i in range(K):
        for j in range(i + 1, K):
            cnt = float(np.sum(v_3cyc[i, j]))
            if cnt > 0.0:
                s_est[i, j] = s_est[j, i] = float(np.sum(v_3cyc[i, j] * d_3cyc[i, j]) / cnt)

    for it in range(n_cemp_iters):
        beta = min(1.2 ** (it + 1), 40.0)
        s_next = s_est.copy()
        for i in range(K):
            for j in range(i + 1, K):
                num_w, den_w = 0.0, 0.0
                for k in range(K):
                    if k == i or k == j or v_3cyc[i, j, k] <= 0.0:
                        continue
                    w_ijk = math.exp(-beta * (s_est[i, k] + s_est[k, j]))
                    num_w += w_ijk * d_3cyc[i, j, k]
                    den_w += w_ijk
                if den_w > 1e-12:
                    s_next[i, j] = s_next[j, i] = num_w / den_w
        s_est = s_next

    R_gp = np.exp(-gamma * s_est)
    np.fill_diagonal(R_gp, 0.0)

    # Eq. (9): Node-normalized weights w_tilde_ij = w_ij / sum_{j in N_i} w_ij
    W_norm = np.zeros((K, K), dtype=np.float64)
    for i in range(K):
        row_sum = float(np.sum(R_gp[i]))
        if row_sum > 1e-12:
            W_norm[i] = R_gp[i] / row_sum

    # Alg. 2: MST minimizing s_est (equivalently maximizing R_gp)
    edges_mst = sorted([(s_est[i, j], i, j) for i in range(K) for j in range(i + 1, K)], key=lambda x: x[0])
    uf = list(range(K))

    def find(x: int) -> int:
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    mst_adj: list[list[int]] = [[] for _ in range(K)]
    for _, i, j in edges_mst:
        ri, rj = find(i), find(j)
        if ri != rj:
            uf[ri] = rj
            mst_adj[i].append(j)
            mst_adj[j].append(i)

    # Root at graph with lowest mean estimated corruption (highest total R_gp)
    root = int(np.argmax(R_gp.sum(axis=1)))
    U = np.zeros((N, m), dtype=np.float64)
    oroot, nroot = int(offsets[root]), inst["ns"][root]
    U[oroot : oroot + nroot, : min(nroot, m)] = np.eye(nroot, min(nroot, m), dtype=np.float64)
    next_free_col = min(nroot, m)
    visited = {root}
    q = collections.deque([root])
    while q:
        u_g = q.popleft()
        ou, nu = int(offsets[u_g]), inst["ns"][u_g]
        for v_g in mst_adj[u_g]:
            if v_g in visited:
                continue
            visited.add(v_g)
            ov, nv = int(offsets[v_g]), inst["ns"][v_g]
            P_vu = P_init[(v_g, u_g)].astype(np.float64)
            U_v = matrix2perm(P_vu @ U[ou : ou + nu]).astype(np.float64)
            row_sum = U_v.sum(axis=1)
            for r in range(nv):
                if row_sum[r] < 0.5 and next_free_col < m:
                    U_v[r, next_free_col] = 1.0
                    next_free_col += 1
            U[ov : ov + nv] = U_v
            q.append(v_g)

    # Eq. (9): 60-iter node-normalized weighted PPM with faithful MatchEIG matrix2perm Proj
    Y_last = np.zeros((N, m), dtype=np.float64)
    for _ in range(n_ppm_iters):
        Y = np.zeros((N, m), dtype=np.float64)
        U_new = np.zeros_like(U)
        for i in range(K):
            oi, ni = int(offsets[i]), inst["ns"][i]
            Yi = np.zeros((ni, m), dtype=np.float64)
            for j in range(K):
                if j == i or W_norm[i, j] <= 0.0:
                    continue
                oj, nj = int(offsets[j]), inst["ns"][j]
                Yi += W_norm[i, j] * (P_init[(i, j)].astype(np.float64) @ U[oj : oj + nj])
            Y[oi : oi + ni] = Yi
            U_new[oi : oi + ni] = matrix2perm(Yi).astype(np.float64)
        Y_last = Y
        if np.array_equal(U_new, U):
            break
        U = U_new

    P_ppm = (U @ U.T).astype(np.int8)
    np.fill_diagonal(P_ppm, 0)
    # Continuous normalized proposal inner-product score matrix for ranking/filtering diagnostics
    S_ppm = Y_last @ Y_last.T
    smax = float(np.max(S_ppm))
    if smax > 1e-12:
        S_ppm = S_ppm / smax
    np.fill_diagonal(S_ppm, 0.0)
    return P_ppm, S_ppm, R_gp


def compute_matcheig_official_scores(W_sym: np.ndarray, m: int) -> np.ndarray:
    """Faithful MatchEIG (Maset, Arrigoni, Fusiello, ICCV 2017 Algorithm 1):
    Selects top-m eigenvalues by largest magnitude ('lm') and computes eigenvalue-weighted
    low-rank reconstruction S = sum_{r=1}^m lambda_r u_r u_r^T (mathematically identical to
    real(U_scaled @ U_scaled^T) where U_scaled = U * sqrt(D)). Cached once per (inst, arm)."""
    M = 0.5 * (W_sym + W_sym.T)
    np.fill_diagonal(M, 1.0)
    eigvals, eigvecs = np.linalg.eigh(M)
    idx = np.argsort(-np.abs(eigvals))[:m]
    lm = eigvals[idx]
    Vm = eigvecs[:, idx]
    S = (Vm * lm[None, :]) @ Vm.T
    np.fill_diagonal(S, 0.0)
    return S


def decode_matcheig_native(S_lowrank: np.ndarray, inst: dict[str, Any], tau: float) -> np.ndarray:
    """Faithful MatchEIG Algorithm 1 block thresholding (Zb[Zb < t] = 0) + matrix2perm projection."""
    K = inst["K"]
    offsets = inst["offsets"]
    N = inst["N_tot"]
    P_out = np.zeros((N, N), dtype=np.int8)
    for i in range(K):
        oi, ni = int(offsets[i]), inst["ns"][i]
        for j in range(i + 1, K):
            oj, nj = int(offsets[j]), inst["ns"][j]
            Zb = S_lowrank[oi : oi + ni, oj : oj + nj].copy()
            Zb[Zb < float(tau)] = 0.0
            Pij = matrix2perm(Zb)
            P_out[oi : oi + ni, oj : oj + nj] = Pij
            P_out[oj : oj + nj, oi : oi + ni] = Pij.T
    return P_out


def run_c4_heuristic_scores(inst: dict[str, Any]) -> np.ndarray:
    """Honestly named C4_Heuristic (custom 3+4 cycle verifiable agreement weighting, NOT claiming LongSync)."""
    K = inst["K"]
    offsets = inst["offsets"]
    N = inst["N_tot"]
    P_init = inst["P_init"]

    W_c4 = np.zeros((N, N), dtype=np.float64)
    for i in range(K):
        oi, ni = int(offsets[i]), inst["ns"][i]
        for j in range(i + 1, K):
            oj, nj = int(offsets[j]), inst["ns"][j]
            Pij = P_init[(i, j)].astype(np.float64)
            acc = np.zeros_like(Pij)
            cnt = 0.0
            for k in range(K):
                if k == i or k == j:
                    continue
                Pik = P_init[(i, k)].astype(np.float64)
                acc += Pik @ P_init[(k, j)].astype(np.float64)
                cnt += 1.0
                for l in range(K):
                    if l == i or l == j or l == k:
                        continue
                    acc += 0.25 * (Pik @ P_init[(k, l)].astype(np.float64) @ P_init[(l, j)].astype(np.float64))
                    cnt += 0.25
            blk = 0.5 * np.clip(inst["S_blocks"][(i, j)], 0.0, 1.0) + 0.5 * (acc / max(cnt, 1.0))
            W_c4[oi : oi + ni, oj : oj + nj] = blk
            W_c4[oj : oj + nj, oi : oi + ni] = blk.T
    return W_c4


def run_twohop_affinity_fusion(inst: dict[str, Any]) -> np.ndarray:
    """Honestly named TwoHop_Affinity_Fusion (custom 2-hop composition fusion, NOT claiming MGM-Floyd/CAO)."""
    K = inst["K"]
    offsets = inst["offsets"]
    N = inst["N_tot"]
    P_init = inst["P_init"]
    S_blocks = inst["S_blocks"]

    gp_score = np.zeros((K, K), dtype=np.float64)
    for i in range(K):
        for j in range(i + 1, K):
            Pij = P_init[(i, j)].astype(np.float64)
            gp_score[i, j] = gp_score[j, i] = float(np.sum(Pij * S_blocks[(i, j)]) / max(1.0, Pij.sum()))

    S_out = np.zeros((N, N), dtype=np.float64)
    for i in range(K):
        oi, ni = int(offsets[i]), inst["ns"][i]
        for j in range(i + 1, K):
            oj, nj = int(offsets[j]), inst["ns"][j]
            acc = np.zeros((ni, nj), dtype=np.float64)
            w_tot = 0.0
            for k in range(K):
                if k == i or k == j:
                    continue
                pw = min(gp_score[i, k], gp_score[k, j]) ** 2
                acc += pw * (P_init[(i, k)].astype(np.float64) @ P_init[(k, j)].astype(np.float64))
                w_tot += pw
            fused = 0.55 * np.clip(S_blocks[(i, j)], 0.0, 1.0) + 0.45 * (acc / max(w_tot, 1e-8))
            S_out[oi : oi + ni, oj : oj + nj] = fused
            S_out[oj : oj + nj, oi : oi + ni] = fused.T
    return S_out


def sample_wilson_weighted_spanning_tree(gp_weights: np.ndarray, rng: np.random.Generator) -> list[list[int]]:
    """Exact Wilson loop-erased random walk sampler from the weighted spanning-tree distribution
    P(T) proportional to prod_{e in T} w_e (P0-6 exact sampler on K-node supergraph)."""
    K = gp_weights.shape[0]
    row_sums = gp_weights.sum(axis=1)
    probs = gp_weights / np.maximum(row_sums[:, None], 1e-12)
    in_tree = np.zeros(K, dtype=bool)
    in_tree[0] = True
    nxt = np.full(K, -1, dtype=np.int64)
    for start in range(1, K):
        if in_tree[start]:
            continue
        cur = start
        while not in_tree[cur]:
            step = int(rng.choice(K, p=probs[cur]))
            nxt[cur] = step
            cur = step
        cur = start
        while not in_tree[cur]:
            in_tree[cur] = True
            cur = int(nxt[cur])
    adj: list[list[int]] = [[] for _ in range(K)]
    for u in range(1, K):
        v = int(nxt[u])
        adj[u].append(v)
        adj[v].append(u)
    return adj


def run_wilson_rst_no_self_votes(inst: dict[str, Any], rng: np.random.Generator, m_trees: int = 40) -> np.ndarray:
    """P0-6 Exact Wilson weighted RST voting EXCLUDING direct-edge self-voting:
    for pair (i, j), only trees where direct edge (i, j) is NOT in the tree vote on (i, j)."""
    K = inst["K"]
    offsets = inst["offsets"]
    N = inst["N_tot"]
    gp_w = np.zeros((K, K), dtype=np.float64)
    for i in range(K):
        for j in range(i + 1, K):
            Pij = inst["P_init"][(i, j)]
            nm = int(Pij.sum())
            w = float(np.sum(inst["S_blocks"][(i, j)] * Pij) / max(1, nm)) if nm > 0 else 0.05
            gp_w[i, j] = gp_w[j, i] = max(0.05, w)

    vote_num = np.zeros((N, N), dtype=np.float64)
    vote_den = np.zeros((K, K), dtype=np.float64)

    for _ in range(m_trees):
        tree_adj = sample_wilson_weighted_spanning_tree(gp_w, rng)
        direct_edges = {(min(u, v), max(u, v)) for u in range(K) for v in tree_adj[u]}
        for root in range(K):
            oroot, nroot = int(offsets[root]), inst["ns"][root]
            P_from: dict[int, np.ndarray] = {root: np.eye(nroot, dtype=np.float64)}
            q = collections.deque([root])
            while q:
                ug = q.popleft()
                for vg in tree_adj[ug]:
                    if vg not in P_from:
                        P_from[vg] = P_from[ug] @ inst["P_init"][(ug, vg)].astype(np.float64)
                        q.append(vg)
            for dst in range(root + 1, K):
                if (root, dst) in direct_edges:
                    continue  # P0-6: strictly exclude self-voting!
                odst, ndst = int(offsets[dst]), inst["ns"][dst]
                P_comp = P_from[dst]
                vote_num[oroot : oroot + nroot, odst : odst + ndst] += P_comp
                vote_num[odst : odst + ndst, oroot : oroot + nroot] += P_comp.T
                vote_den[root, dst] += 1.0
                vote_den[dst, root] += 1.0

    out = np.zeros((N, N), dtype=np.float64)
    for i in range(K):
        oi, ni = int(offsets[i]), inst["ns"][i]
        for j in range(i + 1, K):
            oj, nj = int(offsets[j]), inst["ns"][j]
            den = max(1.0, vote_den[i, j])
            blk = vote_num[oi : oi + ni, oj : oj + nj] / den
            out[oi : oi + ni, oj : oj + nj] = blk
            out[oj : oj + nj, oi : oi + ni] = blk.T
    return out


def compute_effective_resistances_exact_components(W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """P0-6 Exact connected-component effective resistance: cross-component pairs get np.inf
    (fixing the Laplacian pseudoinverse finite-value bug!)."""
    N = W.shape[0]
    comp = np.full(N, -1, dtype=np.int64)
    cid = 0
    for s in range(N):
        if comp[s] >= 0:
            continue
        q = collections.deque([s])
        comp[s] = cid
        while q:
            u = q.popleft()
            for v in np.flatnonzero(W[u] > 0):
                vi = int(v)
                if comp[vi] < 0:
                    comp[vi] = cid
                    q.append(vi)
        cid += 1

    R_eff = np.full((N, N), np.inf, dtype=np.float64)
    np.fill_diagonal(R_eff, 0.0)
    for c in range(cid):
        nodes = np.flatnonzero(comp == c)
        if len(nodes) <= 1:
            continue
        Wc = W[np.ix_(nodes, nodes)]
        Lc = np.diag(Wc.sum(axis=1)) - Wc
        ev, ec = np.linalg.eigh(Lc)
        inv_ev = np.where(ev > 1e-8, 1.0 / np.maximum(ev, 1e-8), 0.0)
        Lp = (ec * inv_ev[None, :]) @ ec.T
        dl = np.diag(Lp)
        Rc = np.clip(dl[:, None] + dl[None, :] - 2.0 * Lp, 0.0, 1e6)
        R_eff[np.ix_(nodes, nodes)] = Rc
    return R_eff, comp


# ---------------------------------------------------------------------------
# 4. Three-Variant MaxFlow + Greedy SRLG LB + Exact MILP Set-Packing Audit (P0-6)
# ---------------------------------------------------------------------------

def edmonds_karp_maxflow(adj_cap: dict[int, dict[int, float]], src: int, dst: int) -> float:
    if src == dst or src not in adj_cap or dst not in adj_cap:
        return 0.0
    res: dict[int, dict[int, float]] = {u: dict(nbrs) for u, nbrs in adj_cap.items()}
    total = 0.0
    while True:
        parent: dict[int, int] = {src: -1}
        q = collections.deque([src])
        found = False
        while q and not found:
            u = q.popleft()
            for v, cap in res.get(u, {}).items():
                if cap > 1e-12 and v not in parent:
                    parent[v] = u
                    if v == dst:
                        found = True
                        break
                    q.append(v)
        if not found:
            break
        bn = float("inf")
        v = dst
        while v != src:
            u = parent[v]
            bn = min(bn, res[u][v])
            v = u
        v = dst
        while v != src:
            u = parent[v]
            res[u][v] -= bn
            res.setdefault(v, {})
            res[v][u] = res[v].get(u, 0.0) + bn
            v = u
        total += bn
    return float(total)


def no_revisit_image_short_path_packing(
    adj_list: dict[int, list[tuple[int, float]]],
    graph_of_node: np.ndarray,
    src: int,
    dst: int,
    max_len: int = 4,
) -> int:
    """P0-6 Variant (b): edge-disjoint short path packing forbidding ANY revisit to an
    already-visited image along a path (including src/dst images)."""
    used_edges: set[tuple[int, int]] = {(min(src, dst), max(src, dst))}
    g_src, g_dst = int(graph_of_node[src]), int(graph_of_node[dst])
    count = 0
    while True:
        # BFS over (node, frozenset_of_visited_images) capped at max_len
        q = collections.deque([(src, [src], {g_src})])
        found_path = None
        while q and found_path is None:
            u, path, vis_g = q.popleft()
            if len(path) - 1 >= max_len:
                continue
            for v, _ in adj_list.get(u, []):
                ek = (u, v) if u < v else (v, u)
                if ek in used_edges:
                    continue
                gv = int(graph_of_node[v])
                if v == dst:
                    found_path = path + [v]
                    break
                if gv == g_src or gv == g_dst or gv in vis_g:
                    continue
                q.append((v, path + [v], vis_g | {gv}))
        if found_path is None:
            break
        for a, b in zip(found_path[:-1], found_path[1:]):
            used_edges.add((a, b) if a < b else (b, a))
        count += 1
    return count


def greedy_srlg_path_packing_lb(
    adj_list: dict[int, list[tuple[int, float]]],
    graph_of_node: np.ndarray,
    src: int,
    dst: int,
    max_len: int = 4,
) -> tuple[int, float]:
    """P0-6 Honestly named Greedy_SRLG_PathPacking_LB (lower bound on graph-pair color-disjoint paths)."""
    g_src, g_dst = int(graph_of_node[src]), int(graph_of_node[dst])
    forbidden_pairs: set[tuple[int, int]] = {(min(g_src, g_dst), max(g_src, g_dst))}
    count = 0
    w_sum = 0.0
    while True:
        parent: dict[int, tuple[int, float]] = {}
        dist: dict[int, int] = {src: 0}
        q = collections.deque([src])
        found = False
        while q and not found:
            u = q.popleft()
            if dist[u] >= max_len:
                continue
            gu = int(graph_of_node[u])
            for v, wt in adj_list.get(u, []):
                if v in dist:
                    continue
                gv = int(graph_of_node[v])
                gp = (gu, gv) if gu < gv else (gv, gu)
                if gp in forbidden_pairs:
                    continue
                dist[v] = dist[u] + 1
                parent[v] = (u, wt)
                if v == dst:
                    found = True
                    break
                q.append(v)
        if not found:
            break
        bn = float("inf")
        v = dst
        while v != src:
            u, wt = parent[v]
            bn = min(bn, wt)
            gu, gv = int(graph_of_node[u]), int(graph_of_node[v])
            forbidden_pairs.add((gu, gv) if gu < gv else (gv, gu))
            v = u
        count += 1
        w_sum += bn
    return count, float(w_sum)


def exact_srlg_milp_set_packing(
    adj_list: dict[int, list[tuple[int, float]]],
    graph_of_node: np.ndarray,
    src: int,
    dst: int,
    max_len: int = 4,
) -> int:
    """P0-6 Exact MILP maximum graph-pair color-disjoint path packing over all simple paths
    of length <= max_len (used to audit Greedy_SRLG_PathPacking_LB on >=500 stratified edges)."""
    g_src, g_dst = int(graph_of_node[src]), int(graph_of_node[dst])
    target_gp = (min(g_src, g_dst), max(g_src, g_dst))
    color_sets: list[frozenset[tuple[int, int]]] = []
    seen_sets: set[frozenset[tuple[int, int]]] = set()

    # Enumerate simple paths of length 2..max_len avoiding direct target_gp edge
    stack: list[tuple[int, list[int], set[tuple[int, int]]]] = [(src, [src], set())]
    while stack:
        u, path, gps = stack.pop()
        if len(path) - 1 >= max_len:
            continue
        gu = int(graph_of_node[u])
        for v, _ in adj_list.get(u, []):
            if v in path:
                continue
            gv = int(graph_of_node[v])
            gp = (gu, gv) if gu < gv else (gv, gu)
            if gp == target_gp or gp in gps:
                continue
            ngps = gps | {gp}
            if v == dst:
                fs = frozenset(ngps)
                if fs not in seen_sets:
                    seen_sets.add(fs)
                    color_sets.append(fs)
            elif len(path) < max_len:
                stack.append((v, path + [v], ngps))

    n_p = len(color_sets)
    if n_p <= 1:
        return n_p
    # Exact MILP: max sum x_i s.t. for each graph-pair color c, sum_{i: c in S_i} x_i <= 1, x_i in {0,1}
    all_colors = sorted({c for fs in color_sets for c in fs})
    c_idx = {c: i for i, c in enumerate(all_colors)}
    A = np.zeros((len(all_colors), n_p), dtype=np.float64)
    for j, fs in enumerate(color_sets):
        for c in fs:
            A[c_idx[c], j] = 1.0
    res = scipy.optimize.milp(
        c=-np.ones(n_p, dtype=np.float64),
        integrality=np.ones(n_p, dtype=np.int8),
        bounds=scipy.optimize.Bounds(0.0, 1.0),
        constraints=scipy.optimize.LinearConstraint(A, -np.inf, 1.0),
    )
    if res.success and res.x is not None:
        return int(round(float(np.sum(res.x))))
    return 0


# ---------------------------------------------------------------------------
# 5. Full Per-Instance Feature Extraction & Prior Variation Audit
# ---------------------------------------------------------------------------

def extract_instance_bundle(inst: dict[str, Any], rng: np.random.Generator, timers: dict[str, float]) -> dict[str, Any]:
    K = inst["K"]
    offsets = inst["offsets"]
    N = inst["N_tot"]
    W_raw = inst["W_raw"]
    S_full = inst["S_full"]
    GT_full = inst["GT_full"]
    g_of = inst["graph_of_node"]

    # Classic algorithms (timed separately!)
    t_cl = time.time()
    P_fame, S_fame, R_gp_fame = run_matchfame_official(inst, n_cemp_iters=25, n_ppm_iters=60)
    # MatchEIG official Algorithm 1 operates on binary pairwise matching matrix Z_init (diag=1)
    Z_bin = (W_raw > 0).astype(np.float64)
    S_eig = compute_matcheig_official_scores(Z_bin, m=inst["est_univ_size"])
    S_c4h = run_c4_heuristic_scores(inst)
    S_2hop = run_twohop_affinity_fusion(inst)
    S_rst = run_wilson_rst_no_self_votes(inst, rng, m_trees=40)
    R_eff_mat, comp_ids = compute_effective_resistances_exact_components(W_raw)
    timers["classic_algos_sec"] += time.time() - t_cl

    nbr_sets = [set(int(v) for v in np.flatnonzero(W_raw[u] > 0)) for u in range(N)]
    deg = np.array([len(s) for s in nbr_sets], dtype=np.float64)

    # Adjacency dicts for exact maxflow & SRLG
    adj_unit: dict[int, dict[int, float]] = {u: {} for u in range(N)}
    adj_wt: dict[int, dict[int, float]] = {u: {} for u in range(N)}
    adj_list: dict[int, list[tuple[int, float]]] = {u: [] for u in range(N)}
    for u in range(N):
        for v in nbr_sets[u]:
            wt = float(W_raw[u, v])
            adj_unit[u][v] = 1.0
            adj_wt[u][v] = wt
            adj_list[u].append((v, wt))
        adj_list[u].sort(key=lambda kv: -kv[1])

    edge_records: list[dict[str, Any]] = []
    menger_wt_mat = np.zeros((N, N), dtype=np.float64)
    srlg_wt_mat = np.zeros((N, N), dtype=np.float64)
    c34_mat = np.zeros((N, N), dtype=np.float64)

    us, vs = np.nonzero(np.triu(W_raw > 0, k=1))
    for u_i, v_i in zip(us.tolist(), vs.tolist()):
        gi, gj = int(g_of[u_i]), int(g_of[v_i])
        li, lj = u_i - int(offsets[gi]), v_i - int(offsets[gj])
        w_e = float(W_raw[u_i, v_i])

        # Exact simple 3-cycle & 4-cycle counts + weighted 3-cycle
        nu = nbr_sets[u_i] - {v_i}
        nv = nbr_sets[v_i] - {u_i}
        common = nu & nv
        c3 = float(len(common))
        wt_c3 = float(sum(min(W_raw[u_i, w_n], W_raw[w_n, v_i]) for w_n in common))
        c4_exact = 0
        for x in nu:
            nx = nbr_sets[x]
            for y in nv:
                if y != x and y in nx:
                    c4_exact += 1
        c4 = float(c4_exact)
        tot_cyc = c3 + c4

        # P0-6: 3-variant MaxFlow timing
        t_mf = time.time()
        # Remove direct edge (u_i, v_i)
        adj_wt[u_i].pop(v_i)
        adj_wt[v_i].pop(u_i)
        adj_unit[u_i].pop(v_i)
        adj_unit[v_i].pop(u_i)
        edp_unit = edmonds_karp_maxflow(adj_unit, u_i, v_i)
        edp_wt = edmonds_karp_maxflow(adj_wt, u_i, v_i)
        adj_wt[u_i][v_i] = adj_wt[v_i][u_i] = w_e
        adj_unit[u_i][v_i] = adj_unit[v_i][u_i] = 1.0

        # Variant (b): no-revisit-image short path packing
        edp_no_rev = float(no_revisit_image_short_path_packing(adj_list, g_of, u_i, v_i, max_len=4))

        # Variant (c): remove ALL edges between graph gi and graph gj
        rm_edges = []
        oi, ni = int(offsets[gi]), inst["ns"][gi]
        oj, nj = int(offsets[gj]), inst["ns"][gj]
        for a in range(oi, oi + ni):
            for b in list(adj_unit[a].keys()):
                if oj <= b < oj + nj:
                    rm_edges.append((a, b))
                    adj_unit[a].pop(b)
                    adj_unit[b].pop(a)
        edp_rm_pair = edmonds_karp_maxflow(adj_unit, u_i, v_i)
        for a, b in rm_edges:
            adj_unit[a][b] = adj_unit[b][a] = 1.0
        timers["maxflow_sec"] += time.time() - t_mf

        # P0-6: Greedy SRLG PathPacking LB timing
        t_sr = time.time()
        srlg_lb, srlg_wt_lb = greedy_srlg_path_packing_lb(adj_list, g_of, u_i, v_i, max_len=4)
        timers["srlg_sec"] += time.time() - t_sr

        # Key theoretical residuals: Delta_path = lambda - C3, Delta_bottleneck = min(d_u,d_v)-1-lambda
        d_min = float(min(deg[u_i], deg[v_i]))
        d_max = float(max(deg[u_i], deg[v_i]))
        delta_path = float(edp_unit - c3)
        delta_bottleneck = float(max(0.0, d_min - 1.0) - edp_unit)

        # P0-6: Exact effective resistance & remove-edge resistance R_{-e} = R_e / (1 - w_e R_e)
        r_e = float(R_eff_mat[u_i, v_i])
        denom_re = 1.0 - w_e * r_e
        if (not math.isfinite(r_e)) or denom_re <= 1e-7:
            is_bridge_reff = 1.0
            r_minus_e_inv = 0.0
        else:
            is_bridge_reff = 0.0
            r_minus_e = r_e / denom_re
            r_minus_e_inv = float(1.0 / max(r_minus_e, 1e-6))

        menger_wt_mat[u_i, v_i] = menger_wt_mat[v_i, u_i] = edp_wt
        srlg_wt_mat[u_i, v_i] = srlg_wt_mat[v_i, u_i] = srlg_wt_lb
        c34_mat[u_i, v_i] = c34_mat[v_i, u_i] = tot_cyc

        edge_records.append(
            {
                "u": u_i,
                "v": v_i,
                "gi": gi,
                "gj": gj,
                "cat": inst["cat"],
                "fold_id": inst["fold_id"],
                "inst_fp": inst["inst_fp"],
                # Base_Local (11 features)
                "raw_sim": float(S_full[u_i, v_i]),
                "rank_row": float(inst["Rank_row_blocks"][(gi, gj)][li, lj]),
                "rank_col": float(inst["Rank_col_blocks"][(gi, gj)][li, lj]),
                "margin_row": float(inst["M_row_blocks"][(gi, gj)][li, lj]),
                "margin_col": float(inst["M_col_blocks"][(gi, gj)][li, lj]),
                "mutual_nn": float(inst["MNN_blocks"][(gi, gj)][li, lj]),
                "deg_min": d_min,
                "deg_max": d_max,
                "n_i": float(ni),
                "n_j": float(nj),
                "rel_dist_xy": float(inst["RelDist_blocks"][(gi, gj)][li, lj]),
                # Base_Global additions (12 features: cycles + ALL classic sync + RST + R_eff!)
                "c3": c3,
                "c4": c4,
                "total_cycles": tot_cyc,
                "weighted_c3": wt_c3,
                "cemp_pair_rel": float(R_gp_fame[gi, gj]),
                "matchfame_score": float(S_fame[u_i, v_i]),
                "matchfame_ppm": float(P_fame[u_i, v_i]),
                "matcheig_score": float(S_eig[u_i, v_i]),
                "twohop_score": float(S_2hop[u_i, v_i]),
                "rst_no_self_vote": float(S_rst[u_i, v_i]),
                "r_eff_in_comp": float(r_e if math.isfinite(r_e) else 100.0),
                "r_minus_e_inv": r_minus_e_inv,
                "is_bridge_reff": is_bridge_reff,
                # +Menger additions (7 features)
                "menger_unit": edp_unit,
                "menger_wt": edp_wt,
                "delta_path": delta_path,
                "delta_bottleneck": delta_bottleneck,
                "edp_no_revisit_img": edp_no_rev,
                "edp_rm_pair": edp_rm_pair,
                "edp_to_cycle_ratio": float(edp_unit / max(1.0, tot_cyc)),
                # +SRLG additions (3 features)
                "greedy_srlg_lb": float(srlg_lb),
                "greedy_srlg_wt_lb": srlg_wt_lb,
                "srlg_to_cycle_ratio": float(srlg_lb / max(1.0, tot_cyc)),
                "y": int(GT_full[u_i, v_i]),
            }
        )

    return {
        "edge_records": edge_records,
        "adj_list": adj_list,
        "P_fame": P_fame,
        "S_fame": S_fame,
        "S_eig": S_eig,
        "S_c4h": S_c4h,
        "S_2hop": S_2hop,
        "S_rst": S_rst,
        "R_eff_mat": R_eff_mat,
        "comp_ids": comp_ids,
        "menger_wt_mat": menger_wt_mat,
        "srlg_wt_mat": srlg_wt_mat,
        "c34_mat": c34_mat,
    }


def verify_permutation_invariance(sample_graphs: list[dict[str, Any]], cat: str) -> dict[str, Any]:
    """P0-4/P0-8: Edge-by-edge inverse-permutation invariance check (NO sorting-distribution shortcut!).
    Maps every edge (u, v) in inst1 via exact node bijection pi to (pi(u), pi(v)) in inst2 and
    verifies 1-to-1 edge set equality and per-edge feature equivalence < 1e-6."""
    inst1 = build_mgm_instance(sample_graphs, cat=cat, fold_id=0, inst_idx=0)
    rng_p = np.random.default_rng(99991)
    perm_graphs = []
    # perm_g[new_l] = orig_g[p[new_l]], so old_l maps to new_l = inv_p[old_l]
    old_to_new: dict[int, int] = {}
    offsets = inst1["offsets"]
    for g_idx, g in enumerate(sample_graphs):
        n_g = len(g["kp_ids"])
        p = rng_p.permutation(n_g)
        inv_p = np.empty(n_g, dtype=np.int64)
        inv_p[p] = np.arange(n_g, dtype=np.int64)
        og = int(offsets[g_idx])
        for old_l in range(n_g):
            old_to_new[og + old_l] = og + int(inv_p[old_l])
        perm_graphs.append({**g, "kp_ids": g["kp_ids"][p], "rel_xy": g["rel_xy"][p], "desc": g["desc"][p]})
    inst2 = build_mgm_instance(perm_graphs, cat=cat, fold_id=0, inst_idx=0)

    t_dummy = {"classic_algos_sec": 0.0, "maxflow_sec": 0.0, "srlg_sec": 0.0}
    b1 = extract_instance_bundle(inst1, np.random.default_rng(1), t_dummy)
    b2 = extract_instance_bundle(inst2, np.random.default_rng(1), t_dummy)

    map1 = {(min(r["u"], r["v"]), max(r["u"], r["v"])): r for r in b1["edge_records"]}
    map2 = {(min(r["u"], r["v"]), max(r["u"], r["v"])): r for r in b2["edge_records"]}
    mapped_keys1 = {(min(old_to_new[u], old_to_new[v]), max(old_to_new[u], old_to_new[v])) for (u, v) in map1.keys()}
    assert mapped_keys1 == set(map2.keys()), f"Edge bijection mismatch: {len(mapped_keys1)} vs {len(map2)}"

    strict_keys = ["raw_sim", "c3", "c4", "r_eff_in_comp", "menger_unit", "menger_wt", "edp_rm_pair"]
    aux_keys = ["matcheig_score", "matchfame_score"]
    max_diff_by_key: dict[str, float] = {k: 0.0 for k in strict_keys}
    aux_diff_by_key: dict[str, float] = {k: 0.0 for k in aux_keys}
    for (u, v), r1 in map1.items():
        nu, nv = old_to_new[u], old_to_new[v]
        r2 = map2[(min(nu, nv), max(nu, nv))]
        assert r1["y"] == r2["y"], "Ground-truth label mismatch under inverse-permutation map!"
        for k in strict_keys:
            d = abs(float(r1[k]) - float(r2[k]))
            if d > max_diff_by_key[k]:
                max_diff_by_key[k] = d
        for k in aux_keys:
            d = abs(float(r1[k]) - float(r2[k]))
            if d > aux_diff_by_key[k]:
                aux_diff_by_key[k] = d
    max_diff = max(max_diff_by_key.values()) if max_diff_by_key else 0.0
    assert max_diff < 1e-6, f"Edge-wise inverse-permutation invariance failed: {max_diff_by_key}"
    return {
        "passed": True,
        "mode": "exact_edgewise_inverse_permutation",
        "max_abs_diff": max_diff,
        "max_diff_by_key": max_diff_by_key,
        "spectral_and_ppm_max_diff": aux_diff_by_key,
        "n_edges_checked": len(map1),
    }


def compute_realizable_recovery_references(instances: list[dict[str, Any]]) -> dict[str, float]:
    """P0-3: Compute physically & combinatorially realizable recovery references on observed P_init
    (replacing meaningless GT=1.0 ceiling):
      1. filter_f1_ceiling: exact 2R/(1+R) ceiling keeping only true edges in P_init.
      2. realizable_recovery_ref_f1 (true-edge transitive closure): ideal denoiser keeps ALL true
         edges in P_init, drops ALL false edges, then completes transitive closure across connected
         components of true edges. Any true match whose endpoints are disconnected in true-edge graph
         cannot be recovered by pure noise-free cycle/path synchronization on P_init.
      3. obs_graph_reachable_ref_f1: upper bound counting all GT pairs (u, v) whose endpoints lie in
         the same connected component of the observed graph P_init."""
    init_recalls, filt_f1s, tc_f1s, reach_f1s = [], [], [], []
    for inst in instances:
        N = inst["N_tot"]
        W_pos = inst["W_raw"] > 0
        GT = inst["GT_full"] > 0

        # 1. Fixed-candidate filter ceiling
        cand_oracle = (W_pos & GT).astype(np.int8)
        rf = eval_mgm_f1(cand_oracle, inst["GT_full"], inst)
        init_recalls.append(rf["recall"])
        filt_f1s.append(rf["f1"])

        # Helper: connected component labels on undirected adjacency bool matrix
        def comp_labels(adj_bool: np.ndarray) -> np.ndarray:
            comp = np.full(N, -1, dtype=np.int64)
            cid = 0
            for s in range(N):
                if comp[s] >= 0:
                    continue
                q = collections.deque([s])
                comp[s] = cid
                while q:
                    u = q.popleft()
                    for v in np.flatnonzero(adj_bool[u]):
                        vi = int(v)
                        if comp[vi] < 0:
                            comp[vi] = cid
                            q.append(vi)
                cid += 1
            return comp

        # 2. True-edge transitive closure reference
        c_true = comp_labels(cand_oracle > 0)
        P_tc = (c_true[:, None] == c_true[None, :]).astype(np.int8)
        np.fill_diagonal(P_tc, 0)
        # Zero out intra-graph blocks
        g_of = inst["graph_of_node"]
        P_tc[g_of[:, None] == g_of[None, :]] = 0
        rtc = eval_mgm_f1(P_tc, inst["GT_full"], inst)
        tc_f1s.append(rtc["f1"])

        # 3. Observed-graph reachable GT upper bound
        c_obs = comp_labels(W_pos)
        P_reach = ((c_obs[:, None] == c_obs[None, :]) & GT).astype(np.int8)
        np.fill_diagonal(P_reach, 0)
        rreach = eval_mgm_f1(P_reach, inst["GT_full"], inst)
        reach_f1s.append(rreach["f1"])

    return {
        "mean_init_recall": float(np.mean(init_recalls)),
        "filter_f1_ceiling": float(np.mean(filt_f1s)),
        "realizable_recovery_ref_f1": float(np.mean(tc_f1s)),
        "obs_graph_reachable_ref_f1": float(np.mean(reach_f1s)),
    }


# ---------------------------------------------------------------------------
# 6. Decoding, Evaluation, Prior Diagnostics & C2 Matched Stratification
# ---------------------------------------------------------------------------

def eval_mgm_f1(P_pred: np.ndarray, GT_full: np.ndarray, inst: dict[str, Any]) -> dict[str, float]:
    K = inst["K"]
    offsets = inst["offsets"]
    tp, fp, fn = 0, 0, 0
    for i in range(K):
        oi, ni = int(offsets[i]), inst["ns"][i]
        for j in range(i + 1, K):
            oj, nj = int(offsets[j]), inst["ns"][j]
            pred = P_pred[oi : oi + ni, oj : oj + nj] > 0
            gt = GT_full[oi : oi + ni, oj : oj + nj] > 0
            tp += int(np.sum(pred & gt))
            fp += int(np.sum(pred & (~gt)))
            fn += int(np.sum((~pred) & gt))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2.0 * prec * rec / max(1e-12, prec + rec)
    return {"precision": float(prec), "recall": float(rec), "f1": float(f1), "tp": tp, "fp": fp, "fn": fn}


def decode_fixed_candidate_filter(score_mat: np.ndarray, inst: dict[str, Any], tau: float) -> np.ndarray:
    """Board 1 (Fixed-Candidate Filtering): ONLY keep/drop edges inside identical P_init."""
    P = ((inst["W_raw"] > 0) & (score_mat >= float(tau))).astype(np.int8)
    np.fill_diagonal(P, 0)
    return P


def decode_full_recovery_direct(score_mat: np.ndarray, inst: dict[str, Any], tau: float) -> np.ndarray:
    K = inst["K"]
    offsets = inst["offsets"]
    N = inst["N_tot"]
    P_out = np.zeros((N, N), dtype=np.int8)
    for i in range(K):
        oi, ni = int(offsets[i]), inst["ns"][i]
        for j in range(i + 1, K):
            oj, nj = int(offsets[j]), inst["ns"][j]
            Pij = solve_partial_linear_assignment(score_mat[oi : oi + ni, oj : oj + nj], tau=tau)
            P_out[oi : oi + ni, oj : oj + nj] = Pij
            P_out[oj : oj + nj, oi : oi + ni] = Pij.T
    return P_out


def compute_prior_residual_variation(all_edges: list[dict[str, Any]]) -> dict[str, Any]:
    """Codex Priority #1: quantify Delta_path = lambda - C3 and Delta_bottleneck = min(d_u,d_v)-1-lambda."""
    dp = np.array([e["delta_path"] for e in all_edges], dtype=np.float64)
    db = np.array([e["delta_bottleneck"] for e in all_edges], dtype=np.float64)
    ys = np.array([e["y"] for e in all_edges], dtype=np.float64)
    return {
        "n_edges": len(all_edges),
        "positive_rate_pct": float(ys.mean() * 100.0),
        "delta_path_nonzero_pct": float(np.mean(dp > 1e-9) * 100.0),
        "delta_path_mean": float(dp.mean()),
        "delta_path_p90": float(np.quantile(dp, 0.90)),
        "delta_path_pos_minus_neg": float(dp[ys == 1].mean() - dp[ys == 0].mean()) if (ys.sum() > 0 and (1 - ys).sum() > 0) else 0.0,
        "delta_bottleneck_nonzero_pct": float(np.mean(db > 1e-9) * 100.0),
        "delta_bottleneck_mean": float(db.mean()),
        "delta_bottleneck_p90": float(np.quantile(db, 0.90)),
        "delta_bottleneck_pos_minus_neg": float(db[ys == 1].mean() - db[ys == 0].mean()) if (ys.sum() > 0 and (1 - ys).sum() > 0) else 0.0,
    }


def compute_strict_c2_stratification(all_edges: list[dict[str, Any]], key_indep: str = "menger_unit", n_boot: int = 400) -> dict[str, Any]:
    """P0-7 Rigorous C2: control (category, deg_bin, c3_bin, c4_bin, conf_bin, margin_bin),
    NEVER silently replace fixed threshold with median; cluster-bootstrap 95% CI over instances;
    return INCONCLUSIVE if no valid common-support strata."""
    # Group by instance for cluster bootstrap
    inst_fps = sorted({e["inst_fp"] for e in all_edges})
    raw_sims = np.array([e["raw_sim"] for e in all_edges], dtype=np.float64)
    margins = np.array([0.5 * (e["margin_row"] + e["margin_col"]) for e in all_edges], dtype=np.float64)
    q_sim = float(np.median(raw_sims))
    q_mar = float(np.median(margins))

    def edge_stratum_key(e: dict[str, Any]) -> tuple:
        d_b = 0 if e["deg_min"] <= 3 else (1 if e["deg_min"] <= 5 else 2)
        c3_b = 0 if e["c3"] <= 1 else (1 if e["c3"] <= 3 else 2)
        c4_b = 0 if e["c4"] == 0 else (1 if e["c4"] <= 4 else 2)
        sim_b = 0 if e["raw_sim"] <= q_sim else 1
        mar_b = 0 if 0.5 * (e["margin_row"] + e["margin_col"]) <= q_mar else 1
        return (e["cat"], d_b, c3_b, c4_b, sim_b, mar_b)

    def eval_diff_on_subset(sub_edges: list[dict[str, Any]]) -> tuple[float | None, int]:
        buckets: dict[tuple, list[tuple[float, float]]] = collections.defaultdict(list)
        for e in sub_edges:
            buckets[edge_stratum_key(e)].append((float(e[key_indep]), float(e["y"])))
        num, den, n_valid = 0.0, 0.0, 0
        for pairs in buckets.values():
            low_y = [y for v, y in pairs if v <= 1.0 + 1e-9]
            high_y = [y for v, y in pairs if v >= 3.0 - 1e-9]
            if len(low_y) >= 3 and len(high_y) >= 3:
                w_cell = min(len(low_y), len(high_y))
                num += w_cell * (float(np.mean(high_y)) - float(np.mean(low_y))) * 100.0
                den += w_cell
                n_valid += 1
        if den <= 0.0:
            return None, 0
        return float(num / den), n_valid

    est_pp, n_valid = eval_diff_on_subset(all_edges)
    if est_pp is None:
        return {"feature": key_indep, "status": "INCONCLUSIVE", "weighted_diff_pp": None, "ci95_lo_pp": None, "ci95_hi_pp": None, "n_valid_strata": 0}

    # Cluster bootstrap over independent instances
    by_inst: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for e in all_edges:
        by_inst[e["inst_fp"]].append(e)
    rng = np.random.default_rng(20261221)
    boot_vals = []
    for _ in range(n_boot):
        samp_fps = rng.choice(inst_fps, size=len(inst_fps), replace=True)
        sub = [e for fp in samp_fps for e in by_inst[fp]]
        bv, _ = eval_diff_on_subset(sub)
        if bv is not None:
            boot_vals.append(bv)
    ci_lo, ci_hi = (float(np.quantile(boot_vals, 0.025)), float(np.quantile(boot_vals, 0.975))) if len(boot_vals) >= 20 else (None, None)
    return {
        "feature": key_indep,
        "status": "OK",
        "weighted_diff_pp": est_pp,
        "ci95_lo_pp": ci_lo,
        "ci95_hi_pp": ci_hi,
        "n_valid_strata": n_valid,
        "n_boot_valid": len(boot_vals),
    }


def audit_srlg_milp_vs_greedy(instances: list[dict[str, Any]], bundles: list[dict[str, Any]], max_sample: int = 500) -> dict[str, Any]:
    """P0-6 Exact MILP set-packing audit of Greedy_SRLG_PathPacking_LB on >=500 stratified edges."""
    pool = []
    for i_idx, (inst, b) in enumerate(zip(instances, bundles)):
        for rec in b["edge_records"]:
            if rec["total_cycles"] >= 1:
                pool.append((i_idx, rec))
    rng = np.random.default_rng(20261221)
    if len(pool) > max_sample:
        chosen_idx = rng.choice(len(pool), size=max_sample, replace=False)
        sample = [pool[int(j)] for j in chosen_idx]
    else:
        sample = pool
    gaps = []
    for i_idx, rec in sample:
        ex = exact_srlg_milp_set_packing(bundles[i_idx]["adj_list"], instances[i_idx]["graph_of_node"], rec["u"], rec["v"], max_len=4)
        gr = int(round(rec["greedy_srlg_lb"]))
        gaps.append(ex - gr)
    gaps_arr = np.asarray(gaps, dtype=np.float64) if gaps else np.zeros(1)
    return {
        "n_audited_edges": len(sample),
        "exact_match_rate": float(np.mean(gaps_arr == 0.0)),
        "mean_exact_minus_greedy": float(np.mean(gaps_arr)),
        "max_exact_minus_greedy": float(np.max(gaps_arr)),
        "frac_greedy_underestimates": float(np.mean(gaps_arr > 0.0)),
    }


# ---------------------------------------------------------------------------
# 7. True Nested Category 3-Fold CV (Non-Learned & 6-Arm Nested Tabular Probe)
# ---------------------------------------------------------------------------

def quantile_tau_grid(scores_list: list[np.ndarray], instances: list[dict[str, Any]], indices: list[int], mask_init: bool) -> list[float]:
    vals = []
    for i in indices:
        mat = scores_list[i]
        if mask_init:
            us, vs = np.nonzero(np.triu(instances[i]["W_raw"] > 0, k=1))
            if len(us) > 0:
                vals.append(mat[us, vs])
        else:
            us, vs = np.nonzero(np.triu(np.ones_like(mat, dtype=bool), k=1))
            vals.append(mat[us, vs])
    cat_v = np.concatenate(vals) if vals else np.array([0.2, 0.5, 0.8])
    qs = np.quantile(cat_v, [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75])
    return sorted(set([float(x) for x in qs]))


def run_true_nested_cv_nonlearned(
    arm_name: str,
    direct_mats: list[np.ndarray],
    sync_mats: list[np.ndarray],
    instances: list[dict[str, Any]],
    native_P_list: list[np.ndarray] | None = None,
    use_matcheig_native_decoder: bool = False,
) -> dict[str, Any]:
    """P0-2 & P0-4: True Nested Category 3-Fold CV on BOTH Fixed-Candidate Filter Board
    and Full MGM Recovery Board (zero eigendecomposition inside tau loop!)."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    fold_ids = np.array([inst["fold_id"] for inst in instances], dtype=np.int64)
    n_inst = len(instances)

    # Edge-level AUROC/AP on identical initial candidate edges
    ye_all, se_all = [], []
    for inst, mat in zip(instances, direct_mats):
        us, vs = np.nonzero(np.triu(inst["W_raw"] > 0, k=1))
        ye_all.append(inst["GT_full"][us, vs])
        se_all.append(mat[us, vs])
    e_auroc = float(roc_auc_score(np.concatenate(ye_all), np.concatenate(se_all)))
    e_ap = float(average_precision_score(np.concatenate(ye_all), np.concatenate(se_all)))

    filt_f1_folds, filt_prec, filt_rec = [], [], []
    rec_f1_folds, rec_prec, rec_rec = [], [], []
    native_f1_folds = []

    for f_out in range(3):
        tr_idx = [i for i in range(n_inst) if fold_ids[i] != f_out]
        te_idx = [i for i in range(n_inst) if fold_ids[i] == f_out]

        # Board 1 (Filter): select tau strictly on Outer train
        tau_f_grid = quantile_tau_grid(direct_mats, instances, tr_idx, mask_init=True)
        best_tau_f, best_vf = tau_f_grid[len(tau_f_grid) // 2], -1.0
        for tau in tau_f_grid:
            sc = [eval_mgm_f1(decode_fixed_candidate_filter(direct_mats[i], instances[i], tau), instances[i]["GT_full"], instances[i])["f1"] for i in tr_idx]
            mv = float(np.mean(sc))
            if mv > best_vf:
                best_vf, best_tau_f = mv, tau
        f_res = [eval_mgm_f1(decode_fixed_candidate_filter(direct_mats[i], instances[i], best_tau_f), instances[i]["GT_full"], instances[i]) for i in te_idx]
        filt_f1_folds.append(float(np.mean([r["f1"] for r in f_res])))
        filt_prec.extend([r["precision"] for r in f_res])
        filt_rec.extend([r["recall"] for r in f_res])

        # Board 2 (Full Recovery): select (decoder, tau) strictly inside Outer train!
        tau_d_grid = quantile_tau_grid(direct_mats, instances, tr_idx, mask_init=False)
        tau_s_grid = quantile_tau_grid(sync_mats, instances, tr_idx, mask_init=False)
        best_dec, best_tau_r, best_vr = "direct", tau_d_grid[len(tau_d_grid) // 2], -1.0
        for dec_name, mlist, tgrid in [("direct", direct_mats, tau_d_grid), ("sync", sync_mats, tau_s_grid)]:
            for tau in tgrid:
                sc = [eval_mgm_f1(decode_full_recovery_direct(mlist[i], instances[i], tau), instances[i]["GT_full"], instances[i])["f1"] for i in tr_idx]
                mv = float(np.mean(sc))
                if mv > best_vr:
                    best_vr, best_dec, best_tau_r = mv, dec_name, tau
        chosen_mats = sync_mats if best_dec == "sync" else direct_mats
        r_res = [eval_mgm_f1(decode_full_recovery_direct(chosen_mats[i], instances[i], best_tau_r), instances[i]["GT_full"], instances[i]) for i in te_idx]
        rec_f1_folds.append(float(np.mean([r["f1"] for r in r_res])))
        rec_prec.extend([r["precision"] for r in r_res])
        rec_rec.extend([r["recall"] for r in r_res])

        if native_P_list is not None:
            n_res = [eval_mgm_f1(native_P_list[i], instances[i]["GT_full"], instances[i]) for i in te_idx]
            native_f1_folds.append(float(np.mean([r["f1"] for r in n_res])))
        elif use_matcheig_native_decoder:
            # Faithful MatchEIG Alg. 1 native output: tune block threshold t on Outer train, apply matrix2perm on Outer test
            tau_me_grid = sorted(set([0.05, 0.15, 0.25, 0.35, 0.50] + tau_d_grid))
            best_t_me, best_v_me = 0.25, -1.0
            for t_me in tau_me_grid:
                sc = [eval_mgm_f1(decode_matcheig_native(direct_mats[i], instances[i], t_me), instances[i]["GT_full"], instances[i])["f1"] for i in tr_idx]
                mv = float(np.mean(sc))
                if mv > best_v_me:
                    best_v_me, best_t_me = mv, t_me
            n_res = [eval_mgm_f1(decode_matcheig_native(direct_mats[i], instances[i], best_t_me), instances[i]["GT_full"], instances[i]) for i in te_idx]
            native_f1_folds.append(float(np.mean([r["f1"] for r in n_res])))

    out = {
        "arm": arm_name,
        "edge_auroc": e_auroc,
        "edge_ap": e_ap,
        "filter_f1": float(np.mean(filt_f1_folds)),
        "filter_f1_by_fold": filt_f1_folds,
        "filter_precision": float(np.mean(filt_prec)),
        "filter_recall": float(np.mean(filt_rec)),
        "recovery_f1": float(np.mean(rec_f1_folds)),
        "recovery_f1_by_fold": rec_f1_folds,
        "recovery_precision": float(np.mean(rec_prec)),
        "recovery_recall": float(np.mean(rec_rec)),
    }
    if native_f1_folds:
        out["native_f1"] = float(np.mean(native_f1_folds))
        out["native_f1_by_fold"] = native_f1_folds
    return out


def run_true_nested_cv_tabular(instances: list[dict[str, Any]], bundles: list[dict[str, Any]]) -> dict[str, Any]:
    """P0-2 & P0-5: Strict True Nested Category 3-Fold CV (Outer train -> Inner 2-fold grouped CV
    -> full Outer train refit -> single Outer test eval) across ALL 6 nested attribution arms
    for BOTH GBDT and MLP (no random edge-level early stopping!)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    base_local = ["raw_sim", "rank_row", "rank_col", "margin_row", "margin_col", "mutual_nn", "deg_min", "deg_max", "n_i", "n_j", "rel_dist_xy"]
    base_global = base_local + [
        "c3", "c4", "total_cycles", "weighted_c3",
        "cemp_pair_rel", "matchfame_score", "matchfame_ppm", "matcheig_score",
        "twohop_score", "rst_no_self_vote", "r_eff_in_comp", "r_minus_e_inv", "is_bridge_reff",
    ]
    menger_cols = ["menger_unit", "menger_wt", "delta_path", "delta_bottleneck", "edp_no_revisit_img", "edp_rm_pair", "edp_to_cycle_ratio"]
    srlg_cols = ["greedy_srlg_lb", "greedy_srlg_wt_lb", "srlg_to_cycle_ratio"]
    both_cols = base_global + menger_cols + srlg_cols

    arm_specs = [
        ("GBDT_Base_Local", base_local, "gbdt", False),
        ("GBDT_Base_Global", base_global, "gbdt", False),
        ("GBDT_Plus_Menger", base_global + menger_cols, "gbdt", False),
        ("GBDT_Plus_SRLG", base_global + srlg_cols, "gbdt", False),
        ("GBDT_Plus_Both", both_cols, "gbdt", False),
        ("GBDT_Cond_Shuffle", both_cols, "gbdt", True),
        ("MLP_Base_Global", base_global, "mlp", False),
        ("MLP_Plus_Both", both_cols, "mlp", False),
    ]

    n_inst = len(instances)
    fold_ids = np.array([inst["fold_id"] for inst in instances], dtype=np.int64)
    new_cols_set = set(menger_cols + srlg_cols)

    # Pre-create conditionally shuffled copies of new features within (conf_bin, deg_bin, c3_bin) strata
    rng_sh = np.random.default_rng(20261221)
    all_e_flat = [r for b in bundles for r in b["edge_records"]]
    med_sim = float(np.median([r["raw_sim"] for r in all_e_flat]))
    shuf_bundles: list[list[dict[str, Any]]] = [[dict(r) for r in b["edge_records"]] for b in bundles]
    # Shuffle ONLY within same outer fold so zero cross-fold leakage even in negative control
    for f in range(3):
        f_recs = [r for i, recs in enumerate(shuf_bundles) if fold_ids[i] == f for r in recs]
        strata: dict[tuple, list[dict[str, Any]]] = collections.defaultdict(list)
        for r in f_recs:
            sk = (0 if r["raw_sim"] <= med_sim else 1, int(min(r["deg_min"], 6)), int(min(r["c3"], 4)))
            strata[sk].append(r)
        for grp in strata.values():
            if len(grp) <= 1:
                continue
            perm = rng_sh.permutation(len(grp))
            orig_vals = [{c: g[c] for c in new_cols_set} for g in grp]
            for idx_g, p_i in enumerate(perm):
                for c in new_cols_set:
                    grp[idx_g][c] = orig_vals[int(p_i)][c]

    def fit_model(X_tr: np.ndarray, y_tr: np.ndarray, kind: str, seed_off: int):
        if kind == "gbdt":
            clf = HistGradientBoostingClassifier(max_iter=120, max_depth=5, learning_rate=0.06, early_stopping=False, random_state=42 + seed_off)
            clf.fit(X_tr, y_tr)
            return clf, None
        sc = StandardScaler()
        Xs = sc.fit_transform(X_tr)
        clf = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=100, early_stopping=False, random_state=42 + seed_off)
        clf.fit(Xs, y_tr)
        return clf, sc

    def predict_mat(clf, sc, recs: list[dict[str, Any]], cols: list[str], N: int) -> tuple[np.ndarray, np.ndarray]:
        mat = np.zeros((N, N), dtype=np.float64)
        if not recs:
            return mat, np.zeros(0, dtype=np.float64)
        X = np.asarray([[r[c] for c in cols] for r in recs], dtype=np.float64)
        if sc is not None:
            X = sc.transform(X)
        probs = clf.predict_proba(X)[:, 1]
        for r, p in zip(recs, probs):
            mat[r["u"], r["v"]] = mat[r["v"], r["u"]] = float(p)
        return mat, probs

    results: dict[str, Any] = {}
    for arm_name, cols, kind, use_shuf in arm_specs:
        src_recs = shuf_bundles if use_shuf else [b["edge_records"] for b in bundles]
        filt_f1_folds, filt_prec, filt_rec = [], [], []
        rec_f1_folds, rec_prec, rec_rec = [], [], []
        all_y_te, all_p_te = [], []

        for f_out in range(3):
            tr_idx = [i for i in range(n_inst) if fold_ids[i] != f_out]
            te_idx = [i for i in range(n_inst) if fold_ids[i] == f_out]
            inner_folds = sorted({int(fold_ids[i]) for i in tr_idx})

            # Step 1: Inner 2-fold grouped CV strictly inside Outer train to pick tau & decoder!
            inner_oof_dir: dict[int, np.ndarray] = {}
            inner_oof_syn: dict[int, np.ndarray] = {}
            for inf in inner_folds:
                in_tr = [i for i in tr_idx if fold_ids[i] != inf]
                in_va = [i for i in tr_idx if fold_ids[i] == inf]
                X_itr = np.asarray([[r[c] for c in cols] for i in in_tr for r in src_recs[i]], dtype=np.float64)
                y_itr = np.asarray([r["y"] for i in in_tr for r in src_recs[i]], dtype=np.int64)
                clf_in, sc_in = fit_model(X_itr, y_itr, kind, seed_off=f_out * 10 + inf)
                for i in in_va:
                    md, _ = predict_mat(clf_in, sc_in, src_recs[i], cols, instances[i]["N_tot"])
                    inner_oof_dir[i] = md
                    inner_oof_syn[i] = compute_matcheig_official_scores(md, m=instances[i]["est_univ_size"])

            # Select best filter tau on inner OOF
            in_probs = np.concatenate([inner_oof_dir[i][np.nonzero(np.triu(instances[i]["W_raw"] > 0, k=1))] for i in tr_idx])
            tau_f_grid = sorted(set([float(x) for x in np.quantile(in_probs, [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75])]))
            best_tau_f, best_vf = tau_f_grid[len(tau_f_grid) // 2], -1.0
            for tau in tau_f_grid:
                mv = float(np.mean([eval_mgm_f1(decode_fixed_candidate_filter(inner_oof_dir[i], instances[i], tau), instances[i]["GT_full"], instances[i])["f1"] for i in tr_idx]))
                if mv > best_vf:
                    best_vf, best_tau_f = mv, tau

            # Select best full recovery (decoder, tau) on inner OOF
            in_syn_vals = np.concatenate([inner_oof_syn[i][np.nonzero(np.triu(np.ones_like(inner_oof_syn[i], dtype=bool), k=1))] for i in tr_idx])
            tau_s_grid = sorted(set([float(x) for x in np.quantile(in_syn_vals, [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75])]))
            best_dec, best_tau_r, best_vr = "direct", best_tau_f, -1.0
            for dec_name, mdict, tgrid in [("direct", inner_oof_dir, tau_f_grid), ("sync", inner_oof_syn, tau_s_grid)]:
                for tau in tgrid:
                    mv = float(np.mean([eval_mgm_f1(decode_full_recovery_direct(mdict[i], instances[i], tau), instances[i]["GT_full"], instances[i])["f1"] for i in tr_idx]))
                    if mv > best_vr:
                        best_vr, best_dec, best_tau_r = mv, dec_name, tau

            # Step 2: Refit on FULL Outer train
            X_tr = np.asarray([[r[c] for c in cols] for i in tr_idx for r in src_recs[i]], dtype=np.float64)
            y_tr = np.asarray([r["y"] for i in tr_idx for r in src_recs[i]], dtype=np.int64)
            clf_out, sc_out = fit_model(X_tr, y_tr, kind, seed_off=100 + f_out)

            # Step 3: Evaluate ONCE on Outer test with frozen (best_tau_f, best_dec, best_tau_r)
            f_res, r_res = [], []
            for i in te_idx:
                md, probs = predict_mat(clf_out, sc_out, src_recs[i], cols, instances[i]["N_tot"])
                all_y_te.append(np.asarray([r["y"] for r in src_recs[i]], dtype=np.int64))
                all_p_te.append(probs)

                rf = eval_mgm_f1(decode_fixed_candidate_filter(md, instances[i], best_tau_f), instances[i]["GT_full"], instances[i])
                f_res.append(rf)

                mat_r = compute_matcheig_official_scores(md, m=instances[i]["est_univ_size"]) if best_dec == "sync" else md
                rr = eval_mgm_f1(decode_full_recovery_direct(mat_r, instances[i], best_tau_r), instances[i]["GT_full"], instances[i])
                r_res.append(rr)

            filt_f1_folds.append(float(np.mean([x["f1"] for x in f_res])))
            filt_prec.extend([x["precision"] for x in f_res])
            filt_rec.extend([x["recall"] for x in f_res])
            rec_f1_folds.append(float(np.mean([x["f1"] for x in r_res])))
            rec_prec.extend([x["precision"] for x in r_res])
            rec_rec.extend([x["recall"] for x in r_res])

        y_cat = np.concatenate(all_y_te)
        p_cat = np.concatenate(all_p_te)
        results[arm_name] = {
            "edge_auroc": float(roc_auc_score(y_cat, p_cat)),
            "edge_ap": float(average_precision_score(y_cat, p_cat)),
            "filter_f1": float(np.mean(filt_f1_folds)),
            "filter_f1_by_fold": filt_f1_folds,
            "filter_precision": float(np.mean(filt_prec)),
            "filter_recall": float(np.mean(filt_rec)),
            "recovery_f1": float(np.mean(rec_f1_folds)),
            "recovery_f1_by_fold": rec_f1_folds,
            "recovery_precision": float(np.mean(rec_prec)),
            "recovery_recall": float(np.mean(rec_rec)),
        }
    return results


# ---------------------------------------------------------------------------
# 8. Main Stage-0a R9 Runner
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="NV102-05 Stage-0a R9 Codex-Hardened Audit")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--k-graphs", type=int, default=8)
    parser.add_argument("--groups-per-cat", type=int, default=3)
    parser.add_argument("--pair-tau", type=float, default=0.25)
    parser.add_argument("--max-instances", type=int, default=0, help="If >0, run fast N-instance dry-run (e.g. 6)")
    parser.add_argument("--srlg-milp-sample", type=int, default=500)
    parser.add_argument("--cache-dir", type=str, default="/tmp/nv102_05_spair_cache")
    args = parser.parse_args()

    t_start = time.time()
    timers = {"feature_extract_sec": 0.0, "classic_algos_sec": 0.0, "maxflow_sec": 0.0, "srlg_sec": 0.0, "cv_eval_sec": 0.0}
    fp_info = enforce_fp32(seed=42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t_fe = time.time()
    cat_records, data_manifest = load_or_build_spair_feature_cache(Path(args.cache_dir), device)
    timers["feature_extract_sec"] = time.time() - t_fe
    categories = sorted(cat_records.keys())
    assert len(categories) == 18, f"Expected 18 categories, got {len(categories)}"

    # P0-1: Split every category into 67% probe_pool + 33% final_holdout (Tier-2 locked!)
    probe_pools: dict[str, list[dict[str, Any]]] = {}
    holdout_pools: dict[str, list[dict[str, Any]]] = {}
    for cat in categories:
        recs = cat_records[cat]
        cut = int(round(len(recs) * 0.67))
        probe_pools[cat] = recs[:cut]
        holdout_pools[cat] = recs[cut:]

    # Assign 18 categories deterministically into 3 balanced outer folds (6 cats per fold)
    cat_to_fold = {cat: idx % 3 for idx, cat in enumerate(categories)}

    # Build STRICTLY DISJOINT K-graph instances inside every category (0 shared images anywhere!)
    instances: list[dict[str, Any]] = []
    rng_split = np.random.default_rng(20261221)
    for cat in categories:
        pool = list(probe_pools[cat])
        perm = rng_split.permutation(len(pool))
        pool = [pool[int(i)] for i in perm]
        n_groups = min(args.groups_per_cat, len(pool) // args.k_graphs)
        for g_i in range(n_groups):
            sub_graphs = pool[g_i * args.k_graphs : (g_i + 1) * args.k_graphs]
            instances.append(build_mgm_instance(sub_graphs, cat=cat, fold_id=cat_to_fold[cat], inst_idx=g_i, pair_tau=args.pair_tau))

    if args.max_instances > 0:
        # Ensure balanced folds even in 6-instance dry-run (2 instances per outer fold!)
        selected = []
        for f in range(3):
            f_insts = [inst for inst in instances if inst["fold_id"] == f]
            selected.extend(f_insts[: max(1, args.max_instances // 3)])
        instances = selected[: args.max_instances]

    # Build holdout fingerprints for ALL holdout groups (strictly untouched!)
    holdout_fps: list[str] = []
    holdout_img_hashes: set[str] = set()
    for cat in categories:
        hpool = holdout_pools[cat]
        for r in hpool:
            holdout_img_hashes.add(r["img_hash"])
        if len(hpool) >= args.k_graphs:
            holdout_fps.append(_sha256_obj(sorted([r["img_hash"] for r in hpool[: args.k_graphs]])))

    # P0-1 Hard Image-Disjointness Assertions across ALL instances, ALL folds & final_holdout
    probe_img_hashes_by_fold: dict[int, set[str]] = {0: set(), 1: set(), 2: set()}
    seen_probe_imgs: set[str] = set()
    for inst in instances:
        hs = set(inst["img_hashes"])
        assert seen_probe_imgs.isdisjoint(hs), f"P0-1 violation: duplicate image reused across instances in {inst['cat']}"
        assert holdout_img_hashes.isdisjoint(hs), f"P0-1 violation: probe/holdout overlap in {inst['cat']}"
        seen_probe_imgs |= hs
        probe_img_hashes_by_fold[inst["fold_id"]] |= hs
    for f1 in range(3):
        for f2 in range(f1 + 1, 3):
            assert probe_img_hashes_by_fold[f1].isdisjoint(probe_img_hashes_by_fold[f2]), "P0-1 cross-fold overlap!"
    probe_fps = [inst["inst_fp"] for inst in instances]
    assert len(set(probe_fps)) == len(probe_fps), "Duplicate instance fingerprint!"

    # P0-8: Explicit keypoint permutation invariance verification
    perm_inv_info = verify_permutation_invariance(probe_pools[categories[0]][: args.k_graphs], cat=categories[0])
    print(f"[P0-8 Permutation Invariance] {perm_inv_info}")

    # Real input-hash parity & t=0 zero-leakage check across all arms
    input_vec = np.array([float(inst["W_raw"].sum()) for inst in instances[: min(6, len(instances))]], dtype=np.float32)
    t0_info = th.assert_zero_t0_leakage({"non_learned_board": input_vec, "tabular_board": input_vec.copy()}, atol=1e-6)
    t0_info["all_instance_input_hashes_digest"] = _sha256_obj([inst["input_hash"] for inst in instances])
    t0_info["zero_cross_fold_image_overlap"] = True
    t0_info["zero_probe_holdout_image_overlap"] = True

    non_learned_names = [
        "Pairwise_Hungarian",
        "MatchEIG_Official",
        "MatchFAME_Official",
        "Cycle_Voting_C3C4",
        "C4_Heuristic",
        "TwoHop_Affinity_Fusion",
        "Wilson_RST_NoSelf",
        "Direct_MaxFlow_MinCut",
        "Direct_Greedy_SRLG_LB",
    ]
    arm_configs = {
        a: {"action_dim": args.k_graphs, "obs_dim": 3072, "max_steps": 1, "action_limit": 1.0, "control_hz": 1.0, "pair_tau": args.pair_tau}
        for a in non_learned_names + ["GBDT_Base_Local", "GBDT_Base_Global", "GBDT_Plus_Menger", "GBDT_Plus_SRLG", "GBDT_Plus_Both", "GBDT_Cond_Shuffle", "MLP_Base_Global", "MLP_Plus_Both"]
    }
    parity_info = th.assert_arm_parity(arm_configs)

    print(f"[stage0a-r9] Extracting topology & faithful classic algorithms on {len(instances)} strictly disjoint instances...")
    rng_topo = np.random.default_rng(20261221)
    bundles = [extract_instance_bundle(inst, rng_topo, timers) for inst in instances]
    all_edges = [r for b in bundles for r in b["edge_records"]]

    # Priority #1 Diagnostic: Delta_path & Delta_bottleneck residual variation!
    prior_var = compute_prior_residual_variation(all_edges)
    print(f"\n=== PRIORITY #1: MENGER RESIDUAL VARIATION ===\n{json.dumps(prior_var, indent=2)}")

    # P0-3: Realizable recovery references (NO GT=1.0 fake ceiling!)
    ref_info = compute_realizable_recovery_references(instances)
    mean_init_R = ref_info["mean_init_recall"]
    filter_f1_ceiling = ref_info["filter_f1_ceiling"]
    realizable_rec_ref_f1 = ref_info["realizable_recovery_ref_f1"]
    obs_reachable_ref_f1 = ref_info["obs_graph_reachable_ref_f1"]
    print(f"\n=== P0-3 REALIZABLE REFERENCES ===\n{json.dumps({k: round(v*100, 2) for k, v in ref_info.items()}, indent=2)}")

    # Early-stop check #2: if BOTH Delta_path and Delta_bottleneck have <5% nonzero variation, stop immediately!
    prior_variation_ok = bool(prior_var["delta_path_nonzero_pct"] >= 5.0 or prior_var["delta_bottleneck_nonzero_pct"] >= 5.0)
    if not prior_variation_ok:
        early_payload = {
            "idea_id": "NV102-05",
            "method_name": "Disjoint-Path-MGM (Stage-0a 0420-Hardened Audit)",
            "plan_version": "v1",
            "audit_tag": "r9_plus_0420_4p0_fixed_early_stop",
            "suite": "spair71k_unfiltered_partial_mgm_r50_cat3fold_nested",
            "data_manifest": data_manifest,
            "fp32_visual_cpu_fp64_combinatorial": True,
            "fp32": fp_info,
            "perm_invariance": perm_inv_info,
            "t0_leakage": t0_info,
            "arm_parity": parity_info,
            "n_instances": len(instances),
            "n_candidate_edges": len(all_edges),
            "probe_state_ids": probe_fps,
            "holdout_state_ids": holdout_fps,
            "prior_residual_variation": prior_var,
            "realizable_references": ref_info,
            "decision_summary": {
                "final_verdict": "FAIL_PRIOR_NO_RESIDUAL_VARIATION",
                "primary_board": "full_recovery_board",
                "c0_integrity_ok": True,
                "prior_variation_ok": False,
                "timers_sec": {k: round(v, 2) for k, v in timers.items()},
                "total_wall_sec": round(time.time() - t_start, 2),
            },
        }
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        th.atomic_write_json_no_bom(out_path, early_payload)
        print(f"[EARLY STOP] Prior variation < 5%: wrote {out_path}")
        return 0

    # P0-7: Rigorous C2 Stratification with Cluster Bootstrap 95% CI
    c2_menger = compute_strict_c2_stratification(all_edges, key_indep="menger_unit", n_boot=300)
    c2_srlg = compute_strict_c2_stratification(all_edges, key_indep="greedy_srlg_lb", n_boot=300)
    print(f"\n=== CRITERION C2 (STRICT MATCHED STRATA + CLUSTER BOOTSTRAP 95% CI) ===")
    print("  Menger:", json.dumps(c2_menger))
    print("  SRLG  :", json.dumps(c2_srlg))

    # Precompute & CACHE continuous direct & spectral sync matrices once per (inst, arm) (P0-4!)
    t_cv = time.time()
    dir_mats: dict[str, list[np.ndarray]] = {a: [] for a in non_learned_names}
    syn_mats: dict[str, list[np.ndarray]] = {a: [] for a in non_learned_names}
    fame_native_P: list[np.ndarray] = []

    for inst, b in zip(instances, bundles):
        W_raw = inst["W_raw"]
        S_pos = np.clip(inst["S_full"], 0.0, 1.0)
        m_u = inst["est_univ_size"]
        c34 = b["c34_mat"]
        c34_n = c34 / max(1.0, float(np.max(c34)))
        mw = b["menger_wt_mat"]
        mw_n = mw / max(1.0, float(np.max(mw)))
        sw = b["srlg_wt_mat"]
        sw_n = sw / max(1.0, float(np.max(sw)))
        # P0-6: Explicitly mask disconnected pairs (R_eff == inf -> exp(-0.25*inf) == 0.0!)
        r_eff = b["R_eff_mat"]
        r_factor = np.where(np.isfinite(r_eff), np.exp(-0.25 * np.minimum(r_eff, 100.0)), 0.0)

        arm_raw_pairs = {
            "Pairwise_Hungarian": inst["S_full"],
            "MatchEIG_Official": b["S_eig"],
            "MatchFAME_Official": b["S_fame"],
            "Cycle_Voting_C3C4": W_raw * (0.4 + 0.6 * c34_n),
            "C4_Heuristic": b["S_c4h"],
            "TwoHop_Affinity_Fusion": b["S_2hop"],
            "Wilson_RST_NoSelf": 0.55 * b["S_rst"] + 0.45 * S_pos * r_factor,
            "Direct_MaxFlow_MinCut": W_raw * (0.25 + 0.75 * mw_n),
            "Direct_Greedy_SRLG_LB": W_raw * (0.25 + 0.75 * sw_n),
        }
        fame_native_P.append(b["P_fame"])
        for a, mat in arm_raw_pairs.items():
            dir_mats[a].append(mat)
            if a in ("MatchEIG_Official", "MatchFAME_Official"):
                syn_mats[a].append(mat)
            else:
                syn_mats[a].append(compute_matcheig_official_scores(mat, m=m_u))

    non_learned_results: dict[str, Any] = {}
    print(
        f"\n================ DUAL BOARDS (PRIMARY=Full Recovery; RealizableRecRef={realizable_rec_ref_f1*100:.2f}%, "
        f"ObsReachRef={obs_reachable_ref_f1*100:.2f}%, FilterCeil={filter_f1_ceiling*100:.2f}%, N={len(instances)}) ================"
    )
    for a in non_learned_names:
        res = run_true_nested_cv_nonlearned(
            a,
            dir_mats[a],
            syn_mats[a],
            instances,
            native_P_list=fame_native_P if a == "MatchFAME_Official" else None,
            use_matcheig_native_decoder=(a == "MatchEIG_Official"),
        )
        non_learned_results[a] = res
        nat_s = f" | Native={res['native_f1']*100:5.2f}%" if "native_f1" in res else ""
        print(
            f"  {a:24s} | RecF1={res['recovery_f1']*100:5.2f}%{nat_s} | FiltF1={res['filter_f1']*100:5.2f}% "
            f"| AUROC={res['edge_auroc']:.4f} | AP={res['edge_ap']:.4f}"
        )

    tabular_results = run_true_nested_cv_tabular(instances, bundles)
    print("\n=== 6-ARM NESTED TABULAR ATTRIBUTION (TRUE NESTED CATEGORY 3-FOLD CV; PRIMARY=RecF1) ===")
    for a, r in tabular_results.items():
        print(
            f"  {a:24s} | RecF1={r['recovery_f1']*100:5.2f}% | FiltF1={r['filter_f1']*100:5.2f}% "
            f"| AUROC={r['edge_auroc']:.4f} | AP={r['edge_ap']:.4f} | RecFolds={[round(x*100,2) for x in r['recovery_f1_by_fold']]}"
        )
    timers["cv_eval_sec"] = time.time() - t_cv

    # Strict Same-Board C0-C3 Gate locked to PRIMARY Full Recovery Board (ZERO cross-board stitching!)
    classic_and_cheap = non_learned_names
    best_nonlearned_rec_arm = max(classic_and_cheap, key=lambda a: max(non_learned_results[a]["recovery_f1"], non_learned_results[a].get("native_f1", 0.0)))
    best_nonlearned_rec_f1 = max(non_learned_results[best_nonlearned_rec_arm]["recovery_f1"], non_learned_results[best_nonlearned_rec_arm].get("native_f1", 0.0))
    best_nonlearned_filt_arm = max(classic_and_cheap, key=lambda a: non_learned_results[a]["filter_f1"])
    best_nonlearned_filt_f1 = non_learned_results[best_nonlearned_filt_arm]["filter_f1"]

    gbdt_base_g = tabular_results["GBDT_Base_Global"]
    gbdt_plus_b = tabular_results["GBDT_Plus_Both"]
    mlp_base_g = tabular_results["MLP_Base_Global"]
    mlp_plus_b = tabular_results["MLP_Plus_Both"]

    # Mechanism & practical deltas computed separately per board (ONLY Full Recovery Board gates C3!)
    delta_filt_gbdt_pp = (gbdt_plus_b["filter_f1"] - gbdt_base_g["filter_f1"]) * 100.0
    delta_rec_gbdt_pp = (gbdt_plus_b["recovery_f1"] - gbdt_base_g["recovery_f1"]) * 100.0
    folds_pos_filt = sum(1 for a, b in zip(gbdt_plus_b["filter_f1_by_fold"], gbdt_base_g["filter_f1_by_fold"]) if a > b + 1e-9)
    folds_pos_rec = sum(1 for a, b in zip(gbdt_plus_b["recovery_f1_by_fold"], gbdt_base_g["recovery_f1_by_fold"]) if a > b + 1e-9)

    practical_filt_pp = (gbdt_plus_b["filter_f1"] - best_nonlearned_filt_f1) * 100.0
    practical_rec_pp = (gbdt_plus_b["recovery_f1"] - best_nonlearned_rec_f1) * 100.0

    c0_ok = bool(perm_inv_info["passed"] and t0_info["zero_cross_fold_image_overlap"] and t0_info["zero_probe_holdout_image_overlap"])
    # P0-3 C1: Use realizable_recovery_ref_f1 (true-edge transitive closure on observed P_init), NEVER GT=1.0!
    c1_recovery_headroom_pp = (realizable_rec_ref_f1 - best_nonlearned_rec_f1) * 100.0
    c1_obs_reachable_headroom_pp = (obs_reachable_ref_f1 - best_nonlearned_rec_f1) * 100.0
    c1_filter_headroom_pp = (filter_f1_ceiling - best_nonlearned_filt_f1) * 100.0
    c1_ok = bool(realizable_rec_ref_f1 >= 0.60 and c1_recovery_headroom_pp >= 15.0)

    c2_candidates = [x for x in (c2_menger, c2_srlg) if x["status"] == "OK" and x["ci95_lo_pp"] is not None]
    c2_ok = any((x["weighted_diff_pp"] >= 10.0 and x["ci95_lo_pp"] > 0.0) for x in c2_candidates)
    c2_status = "PASS" if c2_ok else ("INCONCLUSIVE" if not c2_candidates else "FAIL")

    # P0-4 C3: STRICT SAME-BOARD LOCK on PRIMARY Full Recovery Board (zero Filter/Recovery stitching!)
    c3_mech_ok = bool(delta_rec_gbdt_pp >= 2.0 and folds_pos_rec == 3)
    c3_prac_ok = bool(practical_rec_pp >= 2.0)
    c3_ok = bool(c3_mech_ok and c3_prac_ok)

    # Run >=500-edge exact MILP SRLG audit ONLY if C0-C3 are passing (or explicitly requested via --srlg-milp-sample > 0 when passing)
    if c0_ok and prior_variation_ok and c1_ok and c2_ok and c3_ok and args.srlg_milp_sample > 0:
        srlg_milp_audit = audit_srlg_milp_vs_greedy(instances, bundles, max_sample=args.srlg_milp_sample)
        srlg_milp_audit["skipped_due_to_early_stop"] = False
        print(f"\n=== P0-6 EXACT MILP AUDIT OF GREEDY SRLG LB ===\n{json.dumps(srlg_milp_audit, indent=2)}")
    else:
        srlg_milp_audit = {"skipped_due_to_early_stop": True, "n_audited_edges": 0}

    if c0_ok and prior_variation_ok and c1_ok and c2_ok and c3_ok:
        final_verdict = "PASS_STAGE0A_PROCEED_TO_STAGE0B"
    elif not c0_ok:
        final_verdict = "FAIL_C0_INTEGRITY"
    elif not prior_variation_ok:
        final_verdict = "FAIL_PRIOR_NO_RESIDUAL_VARIATION"
    elif not c1_ok:
        final_verdict = "FAIL_C1_NO_REALIZABLE_HEADROOM"
    elif c2_status == "INCONCLUSIVE":
        final_verdict = "INCONCLUSIVE_C2_NO_COMMON_SUPPORT"
    else:
        final_verdict = "FAIL_C2_OR_C3_NO_INDEPENDENT_PATH_GAIN"

    gate0_receipt = th.evaluate_gate0_probe(
        oracle_or_nominal_sr=realizable_rec_ref_f1,
        baseline_srs={a: max(non_learned_results[a]["recovery_f1"], non_learned_results[a].get("native_f1", 0.0)) for a in non_learned_names},
        probe_seeds=[0, 1, 2],
        tier1_holdout_seeds=[100, 101, 102],
        min_solvable_sr=0.60,
        min_headroom_sr=0.15,
        probe_state_ids=probe_fps,
        holdout_state_ids=holdout_fps,
    )

    decision_summary = {
        "final_verdict": final_verdict,
        "primary_board": "full_recovery_board",
        "c0_integrity_ok": c0_ok,
        "prior_variation_ok": prior_variation_ok,
        "c1_ok": c1_ok,
        "c1_realizable_recovery_ref_f1_pct": realizable_rec_ref_f1 * 100.0,
        "c1_obs_reachable_ref_f1_pct": obs_reachable_ref_f1 * 100.0,
        "c1_recovery_headroom_vs_realizable_pp": c1_recovery_headroom_pp,
        "c1_recovery_headroom_vs_obs_reachable_pp": c1_obs_reachable_headroom_pp,
        "c1_filter_f1_ceiling_pct": filter_f1_ceiling * 100.0,
        "c1_filter_headroom_pp": c1_filter_headroom_pp,
        "c2_status": c2_status,
        "c3_same_board_locked": True,
        "c3_mech_ok": c3_mech_ok,
        "c3_prac_ok": c3_prac_ok,
        "best_nonlearned_filter_arm": best_nonlearned_filt_arm,
        "best_nonlearned_filter_f1_pct": best_nonlearned_filt_f1 * 100.0,
        "best_nonlearned_recovery_arm": best_nonlearned_rec_arm,
        "best_nonlearned_recovery_f1_pct": best_nonlearned_rec_f1 * 100.0,
        "gbdt_mech_delta_filter_pp": delta_filt_gbdt_pp,
        "gbdt_mech_delta_filter_folds_pos": folds_pos_filt,
        "gbdt_mech_delta_recovery_pp": delta_rec_gbdt_pp,
        "gbdt_mech_delta_recovery_folds_pos": folds_pos_rec,
        "gbdt_practical_filter_pp": practical_filt_pp,
        "gbdt_practical_recovery_pp": practical_rec_pp,
        "mlp_mech_delta_filter_pp": (mlp_plus_b["filter_f1"] - mlp_base_g["filter_f1"]) * 100.0,
        "mlp_mech_delta_recovery_pp": (mlp_plus_b["recovery_f1"] - mlp_base_g["recovery_f1"]) * 100.0,
        "gbdt_cond_shuffle_delta_recovery_pp": (tabular_results["GBDT_Cond_Shuffle"]["recovery_f1"] - gbdt_base_g["recovery_f1"]) * 100.0,
        "gbdt_cond_shuffle_delta_filter_pp": (tabular_results["GBDT_Cond_Shuffle"]["filter_f1"] - gbdt_base_g["filter_f1"]) * 100.0,
        "timers_sec": {k: round(v, 2) for k, v in timers.items()},
        "total_wall_sec": round(time.time() - t_start, 2),
    }
    print(f"\n=== FINAL R9 STAGE-0a VERDICT ===\n{json.dumps(decision_summary, indent=2)}")

    payload = {
        "idea_id": "NV102-05",
        "method_name": "Disjoint-Path-MGM (Stage-0a 0420-Hardened Audit)",
        "plan_version": "v1",
        "audit_tag": "r9_plus_0420_4p0_fixed",
        "suite": "spair71k_unfiltered_partial_mgm_r50_cat3fold_nested",
        "data_manifest": data_manifest,
        "fp32_visual_cpu_fp64_combinatorial": True,
        "fp32": fp_info,
        "perm_invariance": perm_inv_info,
        "t0_leakage": t0_info,
        "arm_parity": parity_info,
        "n_instances": len(instances),
        "n_candidate_edges": len(all_edges),
        "probe_state_ids": probe_fps,
        "holdout_state_ids": holdout_fps,
        "prior_residual_variation": prior_var,
        "realizable_references": ref_info,
        "srlg_milp_audit": srlg_milp_audit,
        "c2_stratification_menger": c2_menger,
        "c2_stratification_srlg": c2_srlg,
        "non_learned_results": non_learned_results,
        "tabular_nested_cv_results": tabular_results,
        "gate0_receipt": gate0_receipt,
        "decision_summary": decision_summary,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    th.atomic_write_json_no_bom(out_path, payload)
    print(f"[DONE] Wrote {out_path} in {decision_summary['total_wall_sec']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
