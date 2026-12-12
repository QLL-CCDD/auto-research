"""WILD-08 Stage 3d (L40S 48GB, Strict FP32): Qwen2.5-3B-Instruct @ T~8192
Layer-Selection Policy Ablation (Volatile Ours 20% vs Random 20% vs Most-Stable Anti-Oracle 20%)
under BOTH Static (TOP_PAGES=0) and Tight-Budget QFetch (TOP_PAGES=1 = 32 tokens/layer),
4-Way Counterbalanced Zero-Prior (chance = 25.0%), exact chunked prefill.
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
    with torch.no_grad():
        for step in range(q_ids.shape[1]):
            pos_id = torch.tensor([[start_pos + step]], dtype=torch.long, device=q_ids.device)
            logits = model(input_ids=q_ids[:, step : step + 1], position_ids=pos_id, past_key_values=c, use_cache=True).logits[0, -1].float()
    scores = [float(logits[t].item()) for t in bin_toks]
    del c
    return float(int(np.argmax(scores)) == true_idx)


def build_policy_kv(kv_full, full_set, captured_q, device, top_pages: int, page_sz: int = 32):
    out = []
    for li, (k, v) in enumerate(kv_full):
        T = k.shape[2]
        if li in full_set or T <= 320:
            out.append((k, v))
        elif top_pages <= 0:
            out.append((torch.cat([k[:, :, :64, :], k[:, :, -256:, :]], dim=2), torch.cat([v[:, :, :64, :], v[:, :, -256:, :]], dim=2)))
        else:
            mk = k[:, :, 64:T-160, :].to("cpu")
            mv = v[:, :, 64:T-160, :].to("cpu")
            npages = max(1, mk.shape[2] // page_sz)
            pk_all = mk[:, :, : npages * page_sz, :].view(1, mk.shape[1], npages, page_sz, mk.shape[3])
            pmin, pmax = pk_all.amin(dim=3), pk_all.amax(dim=3)
            H_kv, D = mk.shape[1], mk.shape[3]
            q_raw = captured_q[li]
            H_q = q_raw.shape[-1] // D
            q_h = q_raw.view(1, H_q, 1, D)
            if H_q != H_kv:
                q_h = q_h.view(1, H_kv, H_q // H_kv, 1, D).mean(dim=2)
            sc = torch.maximum(q_h * pmin, q_h * pmax).sum(dim=-1).mean(dim=(0, 1))
            sel = torch.topk(sc, k=min(top_pages, npages)).indices.sort().values
            tidx = torch.cat([torch.arange(int(p) * page_sz, (int(p) + 1) * page_sz) for p in sel])
            kf = mk[:, :, tidx, :].to(device)
            vf = mv[:, :, tidx, :].to(device)
            out.append((torch.cat([k[:, :, :64, :], kf, k[:, :, -160:, :]], dim=2), torch.cat([v[:, :, :64, :], vf, v[:, :, -160:, :]], dim=2)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="/root/gpufree-data/ms_cache/models/Qwen--Qwen2.5-3B-Instruct/snapshots/master")
    ap.add_argument("--target_T", type=int, default=6000)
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
    n_layers = len(lstab)
    k_keep = max(1, int(round(0.20 * n_layers)))
    ranked = [li for li, _ in sorted(lstab, key=lambda x: x[1])]
    vol_set = set(ranked[:k_keep])
    anti_set = set(ranked[-k_keep:])
    rng = np.random.default_rng(42)
    rand_sets = [set(int(x) for x in rng.choice(n_layers, size=k_keep, replace=False)) for _ in range(3)]
    del cal_kv; torch.cuda.empty_cache()

    depths = [0.10, 0.30, 0.50, 0.70, 0.90]
    policies = [
        "sliding_window",
        "most_stable_static", "random_static", "volatile_ours_static",
        "most_stable_qfetch1", "random_qfetch1", "volatile_ours_qfetch1",
    ]
    accs = {p: [] for p in policies}
    actual_Ts = []
    print(f"[WILD-08 P54 Qwen2.5-3B Layer-Selection Ablation] vol={sorted(vol_set)} anti={sorted(anti_set)}", flush=True)
    # 5 depths x 8 balanced episodes (2 objs x 4 bins) = 40 zero-prior episodes
    for df in depths:
        for oi, obj in enumerate(OBJS[:2]):
            for bi, tb in enumerate(BINS):
                pr, qs = build_4way_prompt(tok, obj, tb, args.target_T, df, seed=500 + int(df * 100) + oi * 10 + bi)
                pids = tok.encode(pr, return_tensors="pt").to(device); cur_T = int(pids.shape[1])
                actual_Ts.append(cur_T)
                qids = tok.encode(qs, return_tensors="pt", add_special_tokens=False).to(device)
                kv_full = chunked_prefill(model, pids, chunk_size=1024)
                captured_q.clear()
                with torch.no_grad():
                    _ = model(input_ids=qids, use_cache=False)

                kv_sw = [(k[:, :, -320:, :], v[:, :, -320:, :]) for k, v in kv_full]
                accs["sliding_window"].append(eval_4way(model, kv_sw, qids, cur_T, bin_toks, bi))

                for name, fset, tp in [
                    ("most_stable_static", anti_set, 0),
                    ("volatile_ours_static", vol_set, 0),
                    ("most_stable_qfetch1", anti_set, 1),
                    ("volatile_ours_qfetch1", vol_set, 1),
                ]:
                    kv_p = build_policy_kv(kv_full, fset, captured_q, device, tp)
                    accs[name].append(eval_4way(model, kv_p, qids, cur_T, bin_toks, bi))
                    del kv_p

                r_st = [eval_4way(model, build_policy_kv(kv_full, rs, captured_q, device, 0), qids, cur_T, bin_toks, bi) for rs in rand_sets]
                r_q1 = [eval_4way(model, build_policy_kv(kv_full, rs, captured_q, device, 1), qids, cur_T, bin_toks, bi) for rs in rand_sets]
                accs["random_static"].append(float(np.mean(r_st)))
                accs["random_qfetch1"].append(float(np.mean(r_q1)))
                del kv_full, kv_sw; torch.cuda.empty_cache()
        print(f"  done depth={int(df*100)}%: vol_st={np.mean(accs['volatile_ours_static'])*100:.1f}% anti_st={np.mean(accs['most_stable_static'])*100:.1f}% vol_q1={np.mean(accs['volatile_ours_qfetch1'])*100:.1f}%", flush=True)

    for h in hooks:
        h.remove()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    summary_acc = {k: round(float(np.mean(v)) * 100.0, 1) for k, v in accs.items()}
    avg_T = int(np.mean(actual_Ts))
    elapsed = round(time.time() - t0, 1)
    payload = {
        "mean_T": avg_T,
        "volatile_layers_ours": sorted(vol_set),
        "most_stable_layers_anti": sorted(anti_set),
        "acc_40eps": summary_acc,
        "elapsed_s": elapsed,
    }
    (out_dir / "metrics_3b_layer_selection_l40s.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        f"# WILD-08 Stage 3d（L40S 48GB 严格 FP32）：`Qwen2.5-3B` @ `T≈{avg_T}` 选层策略消融",
        "",
        f"- **实测配置**：`Qwen2.5-3B-Instruct` (36 层, FP32) · 4 选 1 零先验（盲猜 `25.0%`）· 40 回合（5 深度均匀分布）· 总耗时 `{elapsed}s`。",
        f"- **稳定性画像选层 (20% = 7 层)**：波动层 `Volatile Ours = {sorted(vol_set)}` vs 最稳定反向对照 `Most-Stable Anti = {sorted(anti_set)}` vs 随机 3 种子均值。",
        "",
        "| 选层策略（20% Full KV + 80% 滑窗） | 纯静态分层 (`TOP_PAGES=0`) | 紧页预算检索 (`+QFetch, TOP_PAGES=1`) |",
        "|---|---:|---:|",
        f"| 纯滑窗基线 (`0% Full KV`) | {summary_acc['sliding_window']}% | — |",
        f"| 最稳定 20% 层（反向对照 `Most-Stable`） | {summary_acc['most_stable_static']}% | {summary_acc['most_stable_qfetch1']}% |",
        f"| 随机 20% 层（3 种子均值 `Random`） | {summary_acc['random_static']}% | {summary_acc['random_qfetch1']}% |",
        f"| **波动 20% 层（本文稳定性画像 `Volatile Ours`）** | **{summary_acc['volatile_ours_static']}%** | **{summary_acc['volatile_ours_qfetch1']}%** |",
    ]
    (out_dir / "summary_3b_layer_selection_l40s.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[WILD-08 P54] DONE in {elapsed}s", flush=True)


if __name__ == "__main__":
    main()
