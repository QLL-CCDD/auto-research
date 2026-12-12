#!/usr/bin/env python3
"""
W2-07 RL-ANATOMY — Pure 0-GPU Universal 5-Benchmark x 3-Algorithm T-Table Activation-Space Audit
================================================================================================
Strictly CPU-only (CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS=2), zero GPU interference.
Streams ONLY the 78 TimeMod tensors (4 time_mlp + 74 adaRMS.dense = ~237 MB BF16) via
HTTP 206 Range Requests for remote HuggingFace checkpoints (zero full-14GB download, zero disk
bloat), and reads local checkpoints directly via `safetensors.safe_open`.

Evaluates ALL 8 official strict-frozen-VLM RLinf Pi0.5 checkpoints across 5 benchmarks
(LIBERO-130 PPO, MetaWorld-MT50 FlowSDE/FlowNoise, ManiSkill-25Main FlowSDE/FlowNoise,
CALVIN-ABC-D FlowSDE/FlowNoise, RoboTwin-ALOHA Bimanual PPO):
  1. Channel energy decomposition: multiplicative (gate + scale) vs additive (shift)
  2. Subspace lock-in: K-scalar diagonal scaling vs K^2-scalar span(T_sft) vs orthogonal residual
     and exact enrichment factor over random K-D subspace in R^{D_active}
  3. Depth (layers 0-5 / 6-11 / 12-17 / final_norm) & sub-block (Attn-LN vs MLP-LN) profile
  4. Per-step cosine alignment cos(dT[k], T_sft[k]) and static vs dynamic energy split
  5. Cross-algorithm (FlowSDE vs FlowNoise) alignment on MetaWorld, ManiSkill, and CALVIN
  6. 8x8 Cross-benchmark cosine similarity matrix of T_sft and dT
"""
from __future__ import annotations

import gc
import json
import math
import os
import pathlib
import struct
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi
from safetensors import safe_open

torch.set_num_threads(2)

W207_ROOT = pathlib.Path("/root/gpufree-data/vla_flow_tts/exp_w207_rl_anatomy")
CKPT_ROOT = W207_ROOT / "checkpoints"
OUT_JSON = W207_ROOT / "results" / "universal_5bench_ttable_audit.json"
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")


def _get_37_adarms_prefixes() -> List[str]:
    base = "paligemma_with_expert.gemma_expert.model"
    out: List[str] = []
    for i in range(18):
        out.append(f"{base}.layers.{i}.input_layernorm")
        out.append(f"{base}.layers.{i}.post_attention_layernorm")
    out.append(f"{base}.norm")
    assert len(out) == 37
    return out


def _required_timemod_keys() -> List[str]:
    keys = [
        "time_mlp_in.weight",
        "time_mlp_in.bias",
        "time_mlp_out.weight",
        "time_mlp_out.bias",
    ]
    for pfx in _get_37_adarms_prefixes():
        keys.append(f"{pfx}.dense.weight")
        keys.append(f"{pfx}.dense.bias")
    assert len(keys) == 78
    return keys


REQ_KEYS = set(_required_timemod_keys())


def _create_sinusoidal_pos_embedding(
    time_vals: torch.Tensor,
    dimension: int,
    min_period: float = 4e-3,
    max_period: float = 4.0,
) -> torch.Tensor:
    assert dimension % 2 == 0
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=torch.float64)
    period = min_period * (max_period / min_period) ** fraction
    scaling_factor = (1.0 / period) * 2.0 * math.pi
    sin_input = scaling_factor[None, :] * time_vals.to(torch.float64)[:, None]
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1).to(torch.float32)


def _decode_safetensor_bytes(raw: bytes, dtype_str: str, shape: List[int]) -> torch.Tensor:
    buf = bytearray(raw)
    if dtype_str == "BF16":
        t = torch.frombuffer(buf, dtype=torch.bfloat16).reshape(shape).to(torch.float32).clone()
    elif dtype_str == "F32":
        t = torch.frombuffer(buf, dtype=torch.float32).reshape(shape).clone()
    elif dtype_str == "F16":
        t = torch.frombuffer(buf, dtype=torch.float16).reshape(shape).to(torch.float32).clone()
    else:
        raise ValueError(f"Unsupported safetensors dtype: {dtype_str}")
    return t


def _http_range_get(url: str, start: int, end_inclusive: int, timeout: int = 120) -> Tuple[bytes, str]:
    expected = end_inclusive - start + 1
    last_err: Optional[Exception] = None
    for attempt in range(1, 5):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "Range": f"bytes={start}-{end_inclusive}",
                    "User-Agent": "python-urllib/w207-ttable-audit",
                },
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
                final_url = resp.geturl()
            if len(data) != expected:
                raise RuntimeError(f"Short read {len(data)} != {expected} on {url} [{start}-{end_inclusive}]")
            return data, final_url
        except Exception as e:
            last_err = e
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"HTTP Range failed after 4 attempts: {last_err}")


def _http_range_get_parallel(url: str, start: int, end_inclusive: int, part_mb: int = 32, workers: int = 8) -> bytes:
    total = end_inclusive - start + 1
    part_bytes = part_mb * 1024 * 1024
    if total <= part_bytes:
        data, _ = _http_range_get(url, start, end_inclusive, timeout=180)
        return data
    parts: List[Tuple[int, int]] = []
    cur = start
    while cur <= end_inclusive:
        pe = min(end_inclusive, cur + part_bytes - 1)
        parts.append((cur, pe))
        cur = pe + 1

    def _fetch(span: Tuple[int, int]) -> bytes:
        d, _ = _http_range_get(url, span[0], span[1], timeout=180)
        return d

    with ThreadPoolExecutor(max_workers=min(workers, len(parts))) as ex:
        blobs = list(ex.map(_fetch, parts))
    return b"".join(blobs)


def _load_timemod_local(ckpt_dir: pathlib.Path) -> Dict[str, torch.Tensor]:
    single = ckpt_dir / "model.safetensors"
    files = [single] if single.exists() else sorted(ckpt_dir.glob("*.safetensors"))
    if not files:
        files = sorted(ckpt_dir.rglob("*.safetensors"))
    assert files, f"No safetensors in {ckpt_dir}"
    out: Dict[str, torch.Tensor] = {}
    for fp in files:
        with safe_open(str(fp), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k in REQ_KEYS:
                    out[k] = f.get_tensor(k).to(torch.float32)
    missing = REQ_KEYS - set(out.keys())
    assert not missing, f"Missing keys in {ckpt_dir}: {sorted(missing)[:5]}"
    return out


def _load_timemod_remote(repo_id: str, api: HfApi) -> Dict[str, torch.Tensor]:
    t0 = time.time()
    files = api.list_repo_files(repo_id=repo_id)
    if "model.safetensors" in files:
        st_files = ["model.safetensors"]
    else:
        st_files = sorted(f for f in files if f.endswith(".safetensors") and "/" not in f)
        if not st_files:
            st_files = sorted(f for f in files if f.endswith(".safetensors"))
    assert st_files, f"No safetensors in {repo_id}: {files[:20]}"

    out: Dict[str, torch.Tensor] = {}
    total_bytes_fetched = 0
    total_reqs = 0

    for sf in st_files:
        if len(out) == len(REQ_KEYS):
            break
        url = f"{HF_ENDPOINT}/{repo_id}/resolve/main/{sf}"
        hdr_len_bytes, final_url = _http_range_get(url, 0, 7, timeout=30)
        hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
        hdr_bytes, _ = _http_range_get(final_url, 8, 8 + hdr_len - 1, timeout=60)
        header = json.loads(hdr_bytes.decode("utf-8"))
        base_offset = 8 + hdr_len

        hits: List[Tuple[int, int, str, str, List[int]]] = []
        for k in REQ_KEYS:
            if k in header and k not in out:
                meta = header[k]
                a, b = meta["data_offsets"]
                hits.append((base_offset + int(a), base_offset + int(b), k, meta["dtype"], meta["shape"]))
        if not hits:
            continue

        # Sort and merge intervals separated by <= 8 MB into contiguous blocks (downloaded with 8-way parallel Range)
        hits.sort(key=lambda x: x[0])
        chunks: List[Tuple[int, int, List[Tuple[int, int, str, str, List[int]]]]] = []
        gap_limit = 8 * 1024 * 1024
        max_chunk = 512 * 1024 * 1024
        for item in hits:
            s, e = item[0], item[1]
            if not chunks:
                chunks.append((s, e, [item]))
            else:
                cs, ce, items = chunks[-1]
                if (s - ce) <= gap_limit and (max(ce, e) - cs) <= max_chunk:
                    chunks[-1] = (cs, max(ce, e), items + [item])
                else:
                    chunks.append((s, e, [item]))

        for cs, ce, items in chunks:
            blob = _http_range_get_parallel(final_url, cs, ce - 1, part_mb=32, workers=8)
            total_bytes_fetched += len(blob)
            total_reqs += 1
            for s, e, k, dt, sh in items:
                out[k] = _decode_safetensor_bytes(blob[s - cs : e - cs], dt, sh)

    missing = REQ_KEYS - set(out.keys())
    assert not missing, f"Missing keys in {repo_id}: {sorted(missing)[:5]}"
    print(
        f"  [STREAMED] {repo_id}: {len(out)} tensors, "
        f"{total_bytes_fetched / 1e6:.1f} MB in {total_reqs} HTTP-206 reqs ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return out


def compute_exact_ttable(sd: Dict[str, torch.Tensor], num_steps: int) -> torch.Tensor:
    prefixes = _get_37_adarms_prefixes()
    dt = -1.0 / float(num_steps)
    t_grid = torch.tensor([1.0 + step * dt for step in range(num_steps)], dtype=torch.float32)
    w_in = sd["time_mlp_in.weight"].float()
    b_in = sd["time_mlp_in.bias"].float()
    w_out = sd["time_mlp_out.weight"].float()
    b_out = sd["time_mlp_out.bias"].float()
    dim_t = int(w_in.shape[1])

    H_sin = _create_sinusoidal_pos_embedding(t_grid, dim_t, min_period=4e-3, max_period=4.0)
    H_mid = F.silu(F.linear(H_sin, w_in, b_in))
    H_out = F.silu(F.linear(H_mid, w_out, b_out))

    rows: List[torch.Tensor] = []
    for pfx in prefixes:
        rows.append(F.linear(H_out, sd[f"{pfx}.dense.weight"].float(), sd[f"{pfx}.dense.bias"].float()))
    return torch.stack(rows, dim=1).contiguous()  # (K, 37, 3072)


def _active_mask_37x3072() -> torch.Tensor:
    """True for the 112,640 active coordinates per step (excludes final_norm's unused gate [2048:3072])."""
    m = torch.ones((37, 3072), dtype=torch.bool)
    m[36, 2048:3072] = False
    assert int(m.sum().item()) == 112640
    return m


ACTIVE_MASK = _active_mask_37x3072()


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.reshape(-1).to(torch.float64)
    bf = b.reshape(-1).to(torch.float64)
    na = float(torch.linalg.norm(af).item())
    nb = float(torch.linalg.norm(bf).item())
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return round(float((af @ bf).item() / (na * nb)), 4)


def analyze_ttable_pair(T_sft: torch.Tensor, T_rl: torch.Tensor, num_steps: int) -> Dict[str, Any]:
    """Compute exact activation-space laws on both full (37*3072) and active (112,640) spaces."""
    dT = (T_rl - T_sft).to(torch.float64)
    Ts = T_sft.to(torch.float64)

    # Full 37*3072 breakdown (matches P92A verbatim)
    tot_e_full = float((dT**2).sum().item())
    ch_slices = {"scale": slice(0, 1024), "shift": slice(1024, 2048), "gate": slice(2048, 3072)}
    ch_full = {
        c: round(100.0 * float((dT[:, :, sl] ** 2).sum().item()) / max(1e-12, tot_e_full), 2)
        for c, sl in ch_slices.items()
    }
    ch_full["multiplicative_pct"] = round(ch_full["scale"] + ch_full["gate"], 2)

    # Exact active-DoF breakdown (excludes final_norm unused gate)
    dT_act = dT[:, ACTIVE_MASK]  # (K, 112640)
    Ts_act = Ts[:, ACTIVE_MASK]  # (K, 112640)
    tot_e_act = float((dT_act**2).sum().item())
    sft_e_act = float((Ts_act**2).sum().item())
    rel_act = math.sqrt(tot_e_act / max(1e-12, sft_e_act))

    # Active channel energy (layer 36 contributes only scale & shift, not unused gate)
    scale_e_act = float((dT[:, :, 0:1024] ** 2).sum().item())
    shift_e_act = float((dT[:, :, 1024:2048] ** 2).sum().item())
    gate_e_act = float((dT[:, 0:36, 2048:3072] ** 2).sum().item())
    ch_act = {
        "scale_pct": round(100.0 * scale_e_act / max(1e-12, tot_e_act), 2),
        "shift_pct": round(100.0 * shift_e_act / max(1e-12, tot_e_act), 2),
        "gate_pct": round(100.0 * gate_e_act / max(1e-12, tot_e_act), 2),
        "multiplicative_pct": round(100.0 * (scale_e_act + gate_e_act) / max(1e-12, tot_e_act), 2),
    }

    # Depth & sub-block (on full tensor, matching P92A)
    depth = {
        "layers_0_5_pct": round(100.0 * float((dT[:, 0:12, :] ** 2).sum().item()) / max(1e-12, tot_e_full), 2),
        "layers_6_11_pct": round(100.0 * float((dT[:, 12:24, :] ** 2).sum().item()) / max(1e-12, tot_e_full), 2),
        "layers_12_17_pct": round(100.0 * float((dT[:, 24:36, :] ** 2).sum().item()) / max(1e-12, tot_e_full), 2),
        "final_norm_pct": round(100.0 * float((dT[:, 36:37, :] ** 2).sum().item()) / max(1e-12, tot_e_full), 2),
    }
    subblock = {
        "input_ln_attn_pct": round(100.0 * float((dT[:, 0:36:2, :] ** 2).sum().item()) / max(1e-12, tot_e_full), 2),
        "post_attn_ln_mlp_pct": round(100.0 * float((dT[:, 1:36:2, :] ** 2).sum().item()) / max(1e-12, tot_e_full), 2),
        "final_norm_pct": depth["final_norm_pct"],
    }

    # Static vs dynamic
    dT_mean = dT_act.mean(dim=0, keepdim=True)
    static_pct = round(100.0 * float((dT_mean.expand_as(dT_act) ** 2).sum().item()) / max(1e-12, tot_e_act), 2)
    dynamic_pct = round(100.0 - static_pct, 2)

    # K-scalar diagonal projection: alpha_k * T_sft[k]
    diag_alphas: List[float] = []
    per_step_cos_sft: List[float] = []
    per_step_energy_pct: List[float] = []
    diag_proj_e = 0.0
    for k in range(num_steps):
        a = dT_act[k]
        b = Ts_act[k]
        bb = float((b @ b).item())
        ab = float((a @ b).item())
        alpha = ab / max(1e-12, bb)
        diag_alphas.append(round(alpha, 5))
        per_step_cos_sft.append(_cos(a, b))
        per_step_energy_pct.append(round(100.0 * float((a @ a).item()) / max(1e-12, tot_e_act), 2))
        diag_proj_e += float(((alpha * b) ** 2).sum().item())
    diag_pct = round(100.0 * diag_proj_e / max(1e-12, tot_e_act), 2)

    # K^2-scalar span(T_sft[0..K-1]) subspace lock-in (QR orthonormal basis of rows of Ts_act)
    Q, _ = torch.linalg.qr(Ts_act.T, mode="reduced")  # (112640, K)
    span_proj = (dT_act @ Q) @ Q.T
    span_e = float((span_proj**2).sum().item())
    span_pct = round(100.0 * span_e / max(1e-12, tot_e_act), 2)
    orth_pct = round(100.0 - span_pct, 2)
    D_act = int(Ts_act.shape[1])
    rand_expected_pct = 100.0 * float(num_steps) / float(D_act)
    enrichment_x = round(span_pct / rand_expected_pct, 1)

    # SVD of dT_act (K x 112640)
    sv = torch.linalg.svdvals(dT_act)
    sv_e = (sv**2) / (sv**2).sum().clamp(min=1e-12)
    c = torch.cumsum(sv_e, dim=0)
    r90 = int((c < 0.90).sum().item()) + 1

    return {
        "num_steps": num_steps,
        "active_params": int(dT_act.numel()),
        "active_param_pct_of_3620M": round(100.0 * dT_act.numel() / 3_622_000_000.0, 5),
        "dT_l2_norm_active": round(math.sqrt(tot_e_act), 4),
        "T_sft_l2_norm_active": round(math.sqrt(sft_e_act), 4),
        "rel_shift_active": round(rel_act, 5),
        "channel_full_pct": ch_full,
        "channel_active_pct": ch_act,
        "depth_pct": depth,
        "subblock_pct": subblock,
        "static_mean_pct": static_pct,
        "dynamic_timevar_pct": dynamic_pct,
        "diag_K_scalars_energy_pct": diag_pct,
        "span_K2_scalars_energy_pct": span_pct,
        "orth_residual_energy_pct": orth_pct,
        "random_KD_expected_pct": round(rand_expected_pct, 5),
        "span_enrichment_over_random_x": enrichment_x,
        "per_step_energy_pct": per_step_energy_pct,
        "per_step_cos_dT_vs_Tsft": per_step_cos_sft,
        "per_step_diag_alpha": diag_alphas,
        "dT_svd_top1_pct": round(100.0 * float(sv_e[0].item()), 2),
        "dT_svd_top2_pct": round(100.0 * float((sv_e[:2].sum()).item()), 2),
        "dT_svd_r90": r90,
    }


PI05_GROUPS = [
    {
        "benchmark": "LIBERO-130",
        "native_K": 10,
        "sft": {"local": "/root/gpufree-data/contrarian_2026/vlarl01_cikl_semantic/checkpoints/rlinf_pi05_libero130_sft"},
        "rls": [
            {"algo": "PPO", "local": "/root/gpufree-data/contrarian_2026/vlarl01_cikl_semantic/checkpoints/rlinf_pi05_libero130_ppo"},
        ],
    },
    {
        "benchmark": "MetaWorld-MT50",
        "native_K": 5,
        "sft": {"local": str(CKPT_ROOT / "pi05_mw_sft")},
        "rls": [
            {"algo": "FlowSDE", "local": str(CKPT_ROOT / "pi05_mw_flowsde")},
            {"algo": "FlowNoise", "local": str(CKPT_ROOT / "pi05_mw_flownoise")},
        ],
    },
    {
        "benchmark": "ManiSkill-25Main",
        "native_K": 5,
        "sft": {"repo": "RLinf/RLinf-Pi05-ManiSkill-25Main-SFT"},
        "rls": [
            {"algo": "FlowSDE", "repo": "RLinf/RLinf-Pi05-ManiSkill-25Main-RL-FlowSDE"},
            {"algo": "FlowNoise", "repo": "RLinf/RLinf-Pi05-ManiSkill-25Main-RL-FlowNoise"},
        ],
    },
    {
        "benchmark": "CALVIN-ABC-D",
        "native_K": 5,
        "sft": {"repo": "RLinf/RLinf-Pi05-CALVIN-ABC-D-SFT"},
        "rls": [
            {"algo": "FlowSDE", "repo": "RLinf/RLinf-Pi05-CALVIN-ABC-D-RL-FlowSDE"},
            {"algo": "FlowNoise", "repo": "RLinf/RLinf-Pi05-CALVIN-ABC-D-RL-FlowNoise"},
        ],
    },
    {
        "benchmark": "RoboTwin-ALOHA",
        "native_K": 10,
        "sft": {"repo": "RLinf/RLinf-Pi05-RoboTwin-SFT-adjust_bottle"},
        "rls": [
            {"algo": "PPO", "repo": "RLinf/RLinf-Pi05-RoboTwin-PPO-adjust_bottle"},
        ],
    },
]


def _load_spec(spec: Dict[str, str], api: HfApi) -> Dict[str, torch.Tensor]:
    if "local" in spec:
        return _load_timemod_local(pathlib.Path(spec["local"]))
    return _load_timemod_remote(spec["repo"], api)


def main() -> None:
    t_start = time.time()
    api = HfApi()

    results: Dict[str, Any] = {
        "meta": {
            "script": "run_universal_5bench_ttable_audit.py",
            "mode": "0-GPU_CPU_HTTP206_STREAMING_FP32",
            "active_dim_per_step": 112640,
            "full_dim_per_step": 113664,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "pairs": {},
        "cross_algo_pairs": {},
        "cross_benchmark_k5": {},
        "summary": {},
    }

    sft_k5_store: Dict[str, torch.Tensor] = {}
    dT_k5_store: Dict[str, torch.Tensor] = {}

    for grp in PI05_GROUPS:
        bench = grp["benchmark"]
        native_K = grp["native_K"]
        print(f"\n=== [{bench}] (native K={native_K}) ===", flush=True)
        sft_sd = _load_spec(grp["sft"], api)
        T_sft_5 = compute_exact_ttable(sft_sd, 5)
        T_sft_10 = compute_exact_ttable(sft_sd, 10)
        sft_k5_store[bench] = T_sft_5[:, ACTIVE_MASK].to(torch.float64)

        bench_dTs: Dict[str, torch.Tensor] = {}
        for rl_spec in grp["rls"]:
            algo = rl_spec["algo"]
            pid = f"{bench}_pi05_{algo}"
            rl_sd = _load_spec(rl_spec, api)
            T_rl_5 = compute_exact_ttable(rl_sd, 5)
            T_rl_10 = compute_exact_ttable(rl_sd, 10)
            a5 = analyze_ttable_pair(T_sft_5, T_rl_5, 5)
            a10 = analyze_ttable_pair(T_sft_10, T_rl_10, 10)
            results["pairs"][pid] = {
                "benchmark": bench,
                "algo": algo,
                "native_K": native_K,
                "K5": a5,
                "K10": a10,
            }
            dT5_act = (T_rl_5 - T_sft_5)[:, ACTIVE_MASK].to(torch.float64)
            dT_k5_store[pid] = dT5_act
            bench_dTs[algo] = dT5_act
            print(
                f"  [{pid:30s}] K=5: mult={a5['channel_active_pct']['multiplicative_pct']:5.2f}% "
                f"(gate={a5['channel_active_pct']['gate_pct']:5.2f}, scale={a5['channel_active_pct']['scale_pct']:5.2f}, shift={a5['channel_active_pct']['shift_pct']:4.2f}) | "
                f"span25={a5['span_K2_scalars_energy_pct']:5.2f}% ({a5['span_enrichment_over_random_x']:7.1f}x) | "
                f"diag5={a5['diag_K_scalars_energy_pct']:5.2f}% | "
                f"L12-17={a5['depth_pct']['layers_12_17_pct']:5.2f}% | MLP-LN={a5['subblock_pct']['post_attn_ln_mlp_pct']:5.2f}%",
                flush=True,
            )
            del rl_sd
            gc.collect()

        if "FlowSDE" in bench_dTs and "FlowNoise" in bench_dTs:
            a, b = bench_dTs["FlowSDE"], bench_dTs["FlowNoise"]
            results["cross_algo_pairs"][bench] = {
                "overall_cos_k5": _cos(a, b),
                "per_step_cos_k5": [_cos(a[k], b[k]) for k in range(5)],
            }
        del sft_sd
        gc.collect()

    # Cross-benchmark 5x5 T_sft cosine and 8x8 dT cosine at K=5
    benches = list(sft_k5_store.keys())
    pids = list(dT_k5_store.keys())
    results["cross_benchmark_k5"] = {
        "benchmarks": benches,
        "T_sft_cosine_matrix": [
            [_cos(sft_k5_store[bi], sft_k5_store[bj]) for bj in benches] for bi in benches
        ],
        "pair_ids": pids,
        "dT_cosine_matrix": [
            [_cos(dT_k5_store[pi], dT_k5_store[pj]) for pj in pids] for pi in pids
        ],
    }

    # Aggregate 8/8 summary stats
    all_k5 = [v["K5"] for v in results["pairs"].values()]
    all_native = [v["K10"] if v["native_K"] == 10 else v["K5"] for v in results["pairs"].values()]
    results["summary"] = {
        "num_pairs": len(all_k5),
        "k5_mean_multiplicative_pct": round(float(np.mean([x["channel_active_pct"]["multiplicative_pct"] for x in all_k5])), 2),
        "k5_min_multiplicative_pct": round(float(np.min([x["channel_active_pct"]["multiplicative_pct"] for x in all_k5])), 2),
        "k5_mean_gate_pct": round(float(np.mean([x["channel_active_pct"]["gate_pct"] for x in all_k5])), 2),
        "k5_mean_scale_pct": round(float(np.mean([x["channel_active_pct"]["scale_pct"] for x in all_k5])), 2),
        "k5_mean_shift_pct": round(float(np.mean([x["channel_active_pct"]["shift_pct"] for x in all_k5])), 2),
        "k5_mean_span25_pct": round(float(np.mean([x["span_K2_scalars_energy_pct"] for x in all_k5])), 2),
        "k5_min_span25_pct": round(float(np.min([x["span_K2_scalars_energy_pct"] for x in all_k5])), 2),
        "k5_mean_enrichment_x": round(float(np.mean([x["span_enrichment_over_random_x"] for x in all_k5])), 1),
        "k5_mean_diag5_pct": round(float(np.mean([x["diag_K_scalars_energy_pct"] for x in all_k5])), 2),
        "k5_mean_layers_12_17_pct": round(float(np.mean([x["depth_pct"]["layers_12_17_pct"] for x in all_k5])), 2),
        "k5_mean_mlp_ln_pct": round(float(np.mean([x["subblock_pct"]["post_attn_ln_mlp_pct"] for x in all_k5])), 2),
        "native_mean_span_pct": round(float(np.mean([x["span_K2_scalars_energy_pct"] for x in all_native])), 2),
        "native_mean_multiplicative_pct": round(float(np.mean([x["channel_active_pct"]["multiplicative_pct"] for x in all_native])), 2),
        "elapsed_s": round(time.time() - t_start, 2),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(results, indent=2), encoding="utf-8")
    os.replace(tmp, OUT_JSON)
    print(f"\n=== DONE in {results['summary']['elapsed_s']}s -> {OUT_JSON} ===", flush=True)
    print(json.dumps(results["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
