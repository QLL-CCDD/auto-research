"""WILD-08 Stage 3c (L40S 48GB, Strict FP32): Qwen2.5-3B-Instruct at T=8192 Zero-Prior
4-Way Counterbalanced 5-Depth Needle-in-a-Haystack Heatmap (FlexiCache-QFetch vs Full / SW / Static Sink).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

BINS = ["A", "B", "C", "D"]
OBJS = ["red scissors", "blue wrench", "green cube", "silver bolt"]


def build_4way_prompt(tok, obj: str, target_bin: str, target_tokens: int, depth_frac: float, seed: int):
    rng = np.random.default_rng(seed)
    header = f"Frame 000: Robotic workstation initialized. Four storage trays are labeled A, B, C, and D. Target object: {obj}.\n"
    frames, f_idx = [], 1
    est = len(tok.encode(header, add_special_tokens=False))
    while est < target_tokens - 90:
        gx, gy = round(float(rng.uniform(-0.2, 0.2)), 3), round(float(rng.uniform(-0.2, 0.2)), 3)
        frames.append(f"Frame {f_idx:03d}: Tabletop nominal. Gripper at ({gx}, {gy}), force 0.0N.\n")
        est += 22
        f_idx += 1
    ins = min(len(frames) - 1, max(1, int(len(frames) * depth_frac)))
    needle = f"CRITICAL COMMAND: Place the {obj} into tray {target_bin}.\n"
    prompt = header + "".join(frames[:ins]) + needle + "".join(frames[ins:])
    q_str = f"Question: Which tray (A, B, C, or D) should receive the {obj}? Answer with one letter: tray"
    return prompt, q_str


def get_kv_lists(cache):
    return list(zip(cache.key_cache, cache.value_cache)) if hasattr(cache, "key_cache") else [(l.keys, l.values) for l in cache.layers]


def chunked_prefill(model, input_ids: torch.Tensor, chunk_size: int = 1024):
    """Exact FP32 chunked prefill to cap peak attention/MLP activation VRAM (~14.5 GB on 3B)."""
    c = DynamicCache()
    T = int(input_ids.shape[1])
    with torch.no_grad():
        for start in range(0, T, chunk_size):
            end = min(T, start + chunk_size)
            pos = torch.arange(start, end, dtype=torch.long, device=input_ids.device).unsqueeze(0)
            out = model(input_ids=input_ids[:, start:end], position_ids=pos, past_key_values=c, use_cache=True)
            c = out.past_key_values
            del out
    return get_kv_lists(c)


def eval_4way(model, kv_pairs, q_ids, start_pos, bin_toks, true_idx):
    c = DynamicCache()
    for li, (k, v) in enumerate(kv_pairs):
        c.update(k.clone(), v.clone(), li)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for step in range(q_ids.shape[1]):
            pos_id = torch.tensor([[start_pos + step]], dtype=torch.long, device=q_ids.device)
            logits = model(input_ids=q_ids[:, step : step + 1], position_ids=pos_id, past_key_values=c, use_cache=True).logits[0, -1].float()
    torch.cuda.synchronize()
    ms_tok = (time.perf_counter() - t0) * 1000.0 / max(1, q_ids.shape[1])
    scores = [float(logits[t].item()) for t in bin_toks]
    del c
    return float(int(np.argmax(scores)) == true_idx), ms_tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="/root/gpufree-data/ms_cache/models/Qwen--Qwen2.5-3B-Instruct/snapshots/master")
    ap.add_argument("--target_T", type=int, default=8192)
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    bin_toks = [tok.encode(" " + b, add_special_tokens=False)[0] for b in BINS]
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, torch_dtype=torch.float32, attn_implementation="sdpa", trust_remote_code=True).to(device)
    model.eval()
    captured_q = {}
    hooks = [layer.self_attn.q_proj.register_forward_hook(lambda m, i, o, idx=li: captured_q.__setitem__(idx, o[:, -1:, :].detach().cpu())) for li, layer in enumerate(model.model.layers)]

    p0, _ = build_4way_prompt(tok, "red scissors", "B", 1024, 0.5, 0)
    cal_kv = chunked_prefill(model, tok.encode(p0, return_tensors="pt").to(device), chunk_size=1024)
    lstab = []
    for li, (k, _) in enumerate(cal_kv):
        T = k.shape[2]; k1, k2 = k[:, :, 32:T-32:16, :], k[:, :, 48:T-16:16, :]; m = min(k1.shape[2], k2.shape[2])
        lstab.append((li, F.cosine_similarity(k1[:, :, :m, :], k2[:, :, :m, :], dim=-1).mean().item()))
    vol_set = set(li for li, _ in sorted(lstab, key=lambda x: x[1])[: max(1, int(round(0.20 * len(lstab))))])
    del cal_kv; torch.cuda.empty_cache()

    depths = [0.10, 0.30, 0.50, 0.70, 0.90]
    PAGE_SZ, TOP_PAGES = 32, 3
    res_depths = {}
    savs, h2ds, ms_full_l, ms_fc_l, actual_Ts = [], [], [], [], []

    print(f"[WILD-08 P44 Qwen2.5-3B T={args.target_T} Zero-Prior 4-Way 5-Depth Heatmap] starting (chunked prefill)...", flush=True)
    for df in depths:
        accs = {"full": [], "sw": [], "static": [], "qfetch": []}
        for oi, obj in enumerate(OBJS):
            for bi, tb in enumerate(BINS):
                pr, qs = build_4way_prompt(tok, obj, tb, args.target_T, df, seed=300 + oi * 10 + bi)
                pids = tok.encode(pr, return_tensors="pt").to(device); cur_T = int(pids.shape[1])
                actual_Ts.append(cur_T)
                qids = tok.encode(qs, return_tensors="pt", add_special_tokens=False).to(device)
                kv_full = chunked_prefill(model, pids, chunk_size=1024)
                f_b = sum(k.numel() * 4 + v.numel() * 4 for k, v in kv_full)
                ok_f, ms_f = eval_4way(model, kv_full, qids, cur_T, bin_toks, bi)
                accs["full"].append(ok_f); ms_full_l.append(ms_f)

                kv_sw = [(k[:, :, -320:, :], v[:, :, -320:, :]) for k, v in kv_full]
                accs["sw"].append(eval_4way(model, kv_sw, qids, cur_T, bin_toks, bi)[0])

                kv_st = [(k, v) if (li in vol_set or k.shape[2] <= 320) else (torch.cat([k[:, :, :64, :], k[:, :, -256:, :]], dim=2), torch.cat([v[:, :, :64, :], v[:, :, -256:, :]], dim=2)) for li, (k, v) in enumerate(kv_full)]
                accs["static"].append(eval_4way(model, kv_st, qids, cur_T, bin_toks, bi)[0])

                captured_q.clear()
                with torch.no_grad():
                    _ = model(input_ids=qids, use_cache=False)
                kv_q, b_q, h_ms = [], 0, 0.0
                for li, (k, v) in enumerate(kv_full):
                    T = k.shape[2]
                    if li in vol_set or T <= 320:
                        kv_q.append((k, v))
                    else:
                        mk = k[:, :, 64:T-160, :].to("cpu").pin_memory()
                        mv = v[:, :, 64:T-160, :].to("cpu").pin_memory()
                        npages = max(1, mk.shape[2] // PAGE_SZ)
                        pk_all = mk[:, :, : npages * PAGE_SZ, :].view(1, mk.shape[1], npages, PAGE_SZ, mk.shape[3])
                        pmin, pmax = pk_all.amin(dim=3), pk_all.amax(dim=3)
                        H_kv, D = mk.shape[1], mk.shape[3]
                        q_raw = captured_q[li]; H_q = q_raw.shape[-1] // D
                        q_h = q_raw.view(1, H_q, 1, D)
                        if H_q != H_kv:
                            q_h = q_h.view(1, H_kv, H_q // H_kv, 1, D).mean(dim=2)
                        sc = torch.maximum(q_h * pmin, q_h * pmax).sum(dim=-1).mean(dim=(0, 1))
                        sel = torch.topk(sc, k=min(TOP_PAGES, npages)).indices.sort().values
                        tidx = torch.cat([torch.arange(int(p) * PAGE_SZ, (int(p) + 1) * PAGE_SZ) for p in sel])
                        torch.cuda.synchronize(); t_h = time.perf_counter()
                        kf = mk[:, :, tidx, :].to(device, non_blocking=True)
                        vf = mv[:, :, tidx, :].to(device, non_blocking=True)
                        torch.cuda.synchronize(); h_ms += (time.perf_counter() - t_h) * 1000.0
                        kv_q.append((torch.cat([k[:, :, :64, :], kf, k[:, :, -160:, :]], dim=2), torch.cat([v[:, :, :64, :], vf, v[:, :, -160:, :]], dim=2)))
                    b_q += kv_q[-1][0].numel() * 4 + kv_q[-1][1].numel() * 4
                savs.append((1.0 - b_q / f_b) * 100.0); h2ds.append(h_ms)
                ok_q, ms_q = eval_4way(model, kv_q, qids, cur_T, bin_toks, bi)
                accs["qfetch"].append(ok_q); ms_fc_l.append(ms_q)
                del kv_full, kv_sw, kv_st, kv_q; torch.cuda.empty_cache()

        res_depths[f"{int(df*100)}%"] = {k: round(float(np.mean(v)) * 100, 1) for k, v in accs.items()}
        print(f"  depth={int(df*100):2d}%: {res_depths[f'{int(df*100)}%']}", flush=True)

    for h in hooks:
        h.remove()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    total_s = time.time() - t0
    avg_T = int(np.mean(actual_Ts))
    sav_pct = round(float(np.mean(savs)), 1)
    h2d_avg = round(float(np.mean(h2ds)), 2)
    ms_f_avg, ms_q_avg = round(float(np.mean(ms_full_l)), 2), round(float(np.mean(ms_fc_l)), 2)

    lines = [
        f"# WILD-08 Stage 3c 封箱热图：`Qwen2.5-3B-Instruct` @ `T≈{avg_T}` 零先验偏置 4 选 1 五深度大海捞针（L40S 48GB 严格 FP32）",
        "",
        f"- **实测配置**：`Qwen2.5-3B-Instruct` (36 层, FP32) · 4 选 1 完全等频对称（`A/B/C/D`，盲猜严格 `25.0%`）· 16 场景/深度 × 5 深度 = 80 场景 · 总耗时 `{total_s:.1f}s`。",
        f"- **真机效率**：GPU KV 显存节省 **`-{sav_pct}%`** · PCIe H2D 拉页 **`{h2d_avg} ms`** · Decode 延迟 **`{ms_f_avg} → {ms_q_avg} ms/tok`**。",
        "",
        "| 指令深度 | `Full GPU KV (100%)` | `Sliding Window` (盲猜 ~25%) | `Static Sink (StreamingLLM)` | **`FlexiCache-QFetch (Ours)`** |",
        "|---:|---:|---:|---:|---:|",
    ]
    for k, d in res_depths.items():
        lines.append(f"| `{k}` | {d['full']}% | {d['sw']}% | {d['static']}% | **{d['qfetch']}%** |")

    (out_dir / "summary_3b_8k_heatmap.md").write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "metrics_3b_8k_heatmap.json").write_text(
        json.dumps({"mean_T": avg_T, "saving_pct": sav_pct, "h2d_ms": h2d_avg, "ms_full": ms_f_avg, "ms_fc": ms_q_avg, "depths": res_depths, "elapsed_s": total_s}, indent=2),
        encoding="utf-8",
    )
    print(f"[WILD-08 P42] DONE in {total_s:.1f}s -> {out_dir / 'summary_3b_8k_heatmap.md'}", flush=True)


if __name__ == "__main__":
    main()
