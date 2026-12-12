"""WILD-01 Stage 3d (L40S 48GB, Strict FP32): Qwen2.5-3B-Instruct True Double-Buffered
Pre-Allocated Pinned Async Offload Hardware Pareto (VRAM x Wall-Clock Latency x 0.0 FP32 Diff).
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def run_mode(model_dir: str, resident_frac: float, input_ids: torch.Tensor, ref_logits: torch.Tensor | None):
    device = torch.device("cuda")
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32, trust_remote_code=True)
    model.eval()
    layers = model.model.layers
    n_layers = len(layers)
    n_res = n_layers if resident_frac >= 0.999 else max(1, int(round(resident_frac * n_layers)))

    # Move non-layer modules + resident layers to GPU
    model.model.embed_tokens.to(device)
    model.model.norm.to(device)
    model.model.rotary_emb.to(device)
    model.lm_head.to(device)
    for li in range(n_res):
        layers[li].to(device)

    pinned_states = {}
    staging = None
    stream = torch.cuda.Stream()
    if n_res < n_layers:
        # Double-buffered pre-allocated GPU staging layers (2 layers on GPU)
        staging = [copy.deepcopy(layers[n_res]).to(device), copy.deepcopy(layers[n_res]).to(device)]
        for s in staging:
            s.eval()
        for li in range(n_res, n_layers):
            st = {}
            for k, v in layers[li].state_dict().items():
                st[k] = v.detach().contiguous().pin_memory()
            pinned_states[li] = st
            layers[li].to("meta")  # free CPU/GPU duplicate references cleanly

    def copy_layer_async(slot_mod, li: int):
        st = pinned_states[li]
        with torch.cuda.stream(stream):
            for k, p in slot_mod.named_parameters():
                p.data.copy_(st[k], non_blocking=True)
            for k, b in slot_mod.named_buffers():
                b.data.copy_(st[k], non_blocking=True)

    def forward_once(ids: torch.Tensor):
        with torch.no_grad():
            h = model.model.embed_tokens(ids)
            pos = torch.arange(ids.shape[1], device=device).unsqueeze(0)
            pos_emb = model.model.rotary_emb(h, pos)
            for li in range(n_res):
                o = layers[li](h, position_embeddings=pos_emb)
                h = o[0] if isinstance(o, tuple) else o
            if n_res < n_layers:
                # Prefetch first offloaded layer
                copy_layer_async(staging[0], n_res)
                for idx, li in enumerate(range(n_res, n_layers)):
                    cur_slot = idx % 2
                    nxt_slot = (idx + 1) % 2
                    torch.cuda.current_stream().wait_stream(stream)
                    if li + 1 < n_layers:
                        copy_layer_async(staging[nxt_slot], li + 1)
                    o = staging[cur_slot](h, position_embeddings=pos_emb)
                    h = o[0] if isinstance(o, tuple) else o
            h = model.model.norm(h)
            return model.lm_head(h)[0, -1].float()

    # Warmup + timed runs
    _ = forward_once(input_ids)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    out_logits = None
    for _ in range(5):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out_logits = forward_once(input_ids)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    out_cpu = out_logits.cpu()
    max_diff = 0.0 if ref_logits is None else float((out_cpu - ref_logits).abs().max().item())

    del model, staging, pinned_states
    gc.collect(); torch.cuda.empty_cache()
    return {
        "resident_frac": resident_frac,
        "resident_layers": f"{n_res}/{n_layers}",
        "peak_vram_mb": round(peak_mb, 1),
        "lat_ms": round(float(sum(times) / len(times)), 2),
        "max_abs_diff": max_diff,
    }, out_cpu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="/root/gpufree-data/ms_cache/models/Qwen--Qwen2.5-3B-Instruct/snapshots/master")
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    prompt = "Precision 3D robotic assembly task (tolerance +/-1 mm). Current M3 brass bolt X-coordinate: 312 mm. Move 17 mm right. Target X-coordinate:"
    ids = tok(prompt, return_tensors="pt")["input_ids"].to("cuda")

    rows = []
    ref_logits = None
    full_vram, full_lat = 1.0, 1.0
    for frac in [1.0, 0.50, 0.25, 0.10]:
        r, out_l = run_mode(args.model_dir, frac, ids, ref_logits)
        if ref_logits is None:
            ref_logits = out_l
            full_vram, full_lat = r["peak_vram_mb"], r["lat_ms"]
        r["vram_pct"] = round(r["peak_vram_mb"] / full_vram * 100.0, 1)
        r["slowdown_x"] = round(r["lat_ms"] / full_lat, 2)
        rows.append(r)
        print(f"  [WILD-01 P55 3B DoubleBuf] frac={frac}: {r}", flush=True)

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    elapsed = round(time.time() - t0, 1)
    (out_dir / "metrics_3b_doublebuf_pareto_l40s.json").write_text(json.dumps({"rows": rows, "elapsed_s": elapsed}, indent=2), encoding="utf-8")

    lines = [
        "# WILD-01 Stage 3d（L40S 48GB 严格 FP32）：`Qwen2.5-3B` 双缓冲预分配异步卸载真实硬件帕累托",
        "",
        f"- **架构实现**：双 GPU Staging 槽位 + 预锁页 Pinned CPU 权重 + 独立 CUDA Stream 异步预取（零运行时 CPU 分配），严格 FP32，总耗时 `{elapsed}s`。",
        "",
        "| 常驻层比例 | GPU 常驻层数 | 实测峰值显存 (MB) | 显存占比 | 单步耗时 (ms) | 相对减速倍率 | FP32 Logit 最大误差 |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(f"| `{int(r['resident_frac']*100)}%` | {r['resident_layers']} | **{r['peak_vram_mb']}** | **{r['vram_pct']}%** | {r['lat_ms']} | `{r['slowdown_x']}×` | **`{r['max_abs_diff']}`** |")
    (out_dir / "summary_3b_doublebuf_pareto_l40s.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[WILD-01 P55] DONE in {elapsed}s", flush=True)


if __name__ == "__main__":
    main()
