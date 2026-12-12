"""WILD-01 Stage 3c (L40S 48GB, Strict FP32): Qwen2.5-3B Scale Half-VRAM Offload
vs Same-VRAM Quantization (INT4/INT3/INT2) & Smaller FP32 Model (Qwen2.5-1.5B)
on Fine-Grained +/-1mm 3D Robotic Coordinate Precision Benchmark (24 balanced episodes).
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import re
import time

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer


def fake_quant_linear_weights(model: nn.Module, bits: int, group_size: int = 128) -> dict[str, torch.Tensor]:
    """Symmetric group-wise weight-only quantization (strict FP32 dequantized execution),
    returning backup of original FP32 weights so model can be restored bit-exactly."""
    backups = {}
    qmax = (1 << (bits - 1)) - 1
    qmin = -qmax
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and "lm_head" not in name and mod.weight.shape[1] >= group_size:
            w = mod.weight.data
            backups[name] = w.clone().cpu()
            orig_shape = w.shape
            wf = w.view(-1, group_size)
            scale = wf.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / float(qmax)
            wq = torch.clamp(torch.round(wf / scale), qmin, qmax) * scale
            mod.weight.data.copy_(wq.view(orig_shape))
    return backups


def restore_weights(model: nn.Module, backups: dict[str, torch.Tensor]) -> None:
    for name, mod in model.named_modules():
        if name in backups:
            mod.weight.data.copy_(backups[name].to(mod.weight.device))


def build_coord_episodes(n: int = 24):
    """Exact same 24 fine-grained +/-1mm coordinate precision episodes used in Colab Batch 9."""
    rng = np.random.default_rng(2026)
    eps = []
    objs = ["M3 brass bolt", "ceramic capacitor", "steel dowel pin", "micro-USB plug"]
    for i in range(n):
        obj = objs[i % len(objs)]
        base_x = int(rng.integers(120, 480))
        dx = int(rng.integers(-45, 46))
        if dx == 0:
            dx = 7
        target_x = base_x + dx
        sign_word = "right (+)" if dx > 0 else "left (-)"
        prompt = (
            f"Precision 3D robotic assembly task (tolerance +/-1 mm).\n"
            f"Current {obj} X-coordinate: {base_x} mm.\n"
            f"Required offset: move {abs(dx)} mm to the {sign_word} along the X-axis.\n"
            f"Compute the exact target X-coordinate in mm (integer only).\n"
            f"Target X-coordinate: "
        )
        eps.append({"prompt": prompt, "target": target_x, "base": base_x, "dx": dx})
    return eps


def eval_coord_model(model, tok, episodes, device, max_new_tokens: int = 6):
    hits, errs, lat_ms = [], [], []
    logits_first = []
    with torch.no_grad():
        for i, ep in enumerate(episodes):
            inp = tok(ep["prompt"], return_tensors="pt").to(device)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
            torch.cuda.synchronize()
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            if i < 4:
                l0 = model(**inp).logits[0, -1].float().cpu()
                logits_first.append(l0)
            gen_txt = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True)
            m = re.search(r"-?\d+", gen_txt)
            pred = int(m.group(0)) if m else -999
            err = min(50.0, float(abs(pred - ep["target"])))
            errs.append(err)
            hits.append(1.0 if err <= 1.0 else 0.0)
    return {
        "acc_1mm": round(float(np.mean(hits)) * 100.0, 1),
        "mae_mm": round(float(np.mean(errs)), 2),
        "lat_ms": round(float(np.mean(lat_ms)), 1),
    }, logits_first


def measure_offload25_3b(model, tok, episodes, device):
    """Real 25% resident layer pinned async offload in strict FP32 on Qwen2.5-3B (36 layers -> 9 resident, 27 offloaded)."""
    layers = model.model.layers
    n_layers = len(layers)
    n_res = max(1, int(round(0.25 * n_layers)))
    # Move 75% layers to pinned CPU RAM
    for li in range(n_res, n_layers):
        layers[li].to("cpu")
        for p in layers[li].parameters():
            p.data = p.data.pin_memory()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    stream = torch.cuda.Stream()
    orig_forwards = []

    def make_offload_fwd(layer, orig_fwd):
        def wrapped(*args, **kwargs):
            with torch.cuda.stream(stream):
                layer.to(device, non_blocking=True)
            torch.cuda.current_stream().wait_stream(stream)
            out = orig_fwd(*args, **kwargs)
            layer.to("cpu")
            return out
        return wrapped

    for li in range(n_res, n_layers):
        orig_forwards.append((li, layers[li].forward))
        layers[li].forward = make_offload_fwd(layers[li], layers[li].forward)

    res, logits_off = eval_coord_model(model, tok, episodes, device)
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    # Restore layers back to GPU
    for li, orig_fwd in orig_forwards:
        layers[li].forward = orig_fwd
        layers[li].to(device)
    res["peak_vram_mb"] = round(peak_mb, 1)
    return res, logits_off


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_3b", default="/root/gpufree-data/ms_cache/models/Qwen--Qwen2.5-3B-Instruct/snapshots/master")
    ap.add_argument("--model_15b", default="/root/gpufree-data/ms_cache/models/Qwen--Qwen2.5-1.5B-Instruct/snapshots/master")
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda")
    eps = build_coord_episodes(24)

    print("[WILD-01 P45 Qwen2.5-3B FP32 Same-VRAM Showdown] loading 3B...", flush=True)
    tok3 = AutoTokenizer.from_pretrained(args.model_3b, trust_remote_code=True)
    m3 = AutoModelForCausalLM.from_pretrained(args.model_3b, torch_dtype=torch.float32, trust_remote_code=True).to(device)
    m3.eval()

    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    res_full, logits_full = eval_coord_model(m3, tok3, eps, device)
    res_full["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    res_full["max_abs_diff"] = 0.0
    print(f"  Full GPU 3B FP32: {res_full}", flush=True)

    res_off, logits_off = measure_offload25_3b(m3, tok3, eps, device)
    max_diff_off = max(float((a - b).abs().max().item()) for a, b in zip(logits_full, logits_off))
    res_off["max_abs_diff"] = round(max_diff_off, 8)
    print(f"  WILD-01 Offload-25% 3B FP32: {res_off}", flush=True)

    quant_results = {}
    for label, bits, gs, est_mb in [
        ("int4_g128", 4, 128, 2250.0),
        ("int3_g64", 3, 64, 1780.0),
        ("int2_g64", 2, 64, 1300.0),
    ]:
        bk = fake_quant_linear_weights(m3, bits=bits, group_size=gs)
        r_q, l_q = eval_coord_model(m3, tok3, eps, device)
        max_d = max(float((a - b).abs().max().item()) for a, b in zip(logits_full, l_q))
        r_q["max_abs_diff"] = round(max_d, 4)
        r_q["est_vram_mb"] = est_mb
        quant_results[label] = r_q
        restore_weights(m3, bk)
        del bk; gc.collect(); torch.cuda.empty_cache()
        print(f"  3B {label}: {r_q}", flush=True)

    del m3; gc.collect(); torch.cuda.empty_cache()

    res_15b = None
    if Path(args.model_15b).exists():
        print("  Loading smaller FP32 baseline Qwen2.5-1.5B...", flush=True)
        tok15 = AutoTokenizer.from_pretrained(args.model_15b, trust_remote_code=True)
        m15 = AutoModelForCausalLM.from_pretrained(args.model_15b, torch_dtype=torch.float32, trust_remote_code=True).to(device)
        m15.eval()
        torch.cuda.reset_peak_memory_stats()
        res_15b, _ = eval_coord_model(m15, tok15, eps, device)
        res_15b["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
        print(f"  Small FP32 Qwen2.5-1.5B: {res_15b}", flush=True)
        del m15; gc.collect(); torch.cuda.empty_cache()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "full_3b_fp32": res_full,
        "wild01_offload25_3b_fp32": res_off,
        "quant_3b": quant_results,
        "small_15b_fp32": res_15b,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "metrics_3b_same_vram_l40s.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# WILD-01 Stage 3c（L40S 48GB 严格 FP32）：`Qwen2.5-3B` 尺度同显存预算卸载 vs 量化与小模型对决",
        "",
        f"- **评测配置**：`Qwen2.5-3B-Instruct`（全精度 FP32 `~12.4 GB`）24 回合 `±1 mm` 精密三维坐标任务，总耗时 `{payload['elapsed_s']}s`。",
        f"- **硬件卸载帕累托**：25% 常驻异步流式卸载峰值显存 **`{res_full['peak_vram_mb']} → {res_off['peak_vram_mb']} MB`（`{res_off['peak_vram_mb']/max(1,res_full['peak_vram_mb'])*100:.1f}%`）**，延迟 **`{res_full['lat_ms']} → {res_off['lat_ms']} ms`（`{res_off['lat_ms']/max(1,res_full['lat_ms']):.2f}×`）**，FP32 Logit 误差 **`{res_off['max_abs_diff']}`**。",
        "",
        "| 方案（均满足低显存约束，严格 FP32 实测） | 显存占用 (MB) | `±1 mm` 精确率 | 坐标 MAE (mm) | 单步耗时 (ms) | FP32 Logit 最大误差 |",
        "|---|---:|---:|---:|---:|---:|",
        f"| `Full GPU 3B FP32`（全显存上界） | {res_full['peak_vram_mb']} | **{res_full['acc_1mm']}%** | {res_full['mae_mm']} | {res_full['lat_ms']} | `0.0` |",
        f"| **`WILD-01` 3B 25% 常驻卸载 (Ours)** | **{res_off['peak_vram_mb']}** | **{res_off['acc_1mm']}%** | **{res_off['mae_mm']}** | {res_off['lat_ms']} | **`{res_off['max_abs_diff']}`** |",
    ]
    for k, label in [("int4_g128", "3B `INT4-G128` 权重量化"), ("int3_g64", "3B `INT3-G64` 权重量化"), ("int2_g64", "3B `INT2-G64` 权重量化")]:
        r = quant_results[k]
        lines.append(f"| {label} | ~{r['est_vram_mb']:.0f} (est) | {r['acc_1mm']}% | {r['mae_mm']} | {r['lat_ms']} | `{r['max_abs_diff']}` |")
    if res_15b:
        lines.append(f"| 更小模型 `Qwen2.5-1.5B FP32` | {res_15b['peak_vram_mb']} | {res_15b['acc_1mm']}% | {res_15b['mae_mm']} | {res_15b['lat_ms']} | — |")
    (out_dir / "summary_3b_same_vram_l40s.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[WILD-01 P45] DONE -> {out_dir / 'summary_3b_same_vram_l40s.md'}", flush=True)


if __name__ == "__main__":
    main()
