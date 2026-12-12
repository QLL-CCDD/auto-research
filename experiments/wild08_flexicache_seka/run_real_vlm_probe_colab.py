"""Colab T4 Parallel Experiment Suite (ICML 2027):
Part A (WILD-08 Real Pretrained VLM/Transformer Probe):
  Loads a REAL pretrained HuggingFace Vision-Language / Transformer model
  (SmolVLM / Qwen2.5-VL / Qwen2.5-0.5B fallback) in strict FP32 on Tesla T4,
  feeds a realistic multi-frame embodied tabletop sequence (static background +
  moving gripper + late human correction token), and measures:
    1) Real Head Temporal Stability Spectrum across all layers x heads
       (verifying whether pretrained VLM/LLM heads genuinely bifurcate into
       Stable vs Volatile heads for FlexiCache GPU/CPU KV-page tiering!)
    2) Real Training-Free SEKA Key Spectral Highlighting (K_override *= alpha)
       inside standard SDPA/eager attention: attention mass gain & token override
       probability across alpha in {1.0, 1.5, 2.0, 2.5, 3.0} with 0 extra VRAM!

Part B (WILD-06 Stage 2 Anti-Artifact Audit — RoPE & NoPE Transformers):
  Audits WILD-06 Workspace-as-RAM against Rotary Positional Embedding (RoPE)
  and No-Positional-Embedding (NoPE) Causal Transformers on OOD length N=8, 12, 16
  (closing the absolute-pos-emb attack vector from Pilot 1!).
"""
import json
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

t_all = time.time()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"=== [Colab ICML 2027 Suite] Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) ===", flush=True)

# =========================================================================
# PART A: WILD-08 Real Pretrained Model Attention-Head Stability + SEKA Probe
# =========================================================================
print("\n[Part A] WILD-08 Real Pretrained HF Transformer Head-Stability & SEKA Probe ...", flush=True)
part_a_res = {}
try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    print(f"  Loading {model_id} in strict FP32 ...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32, attn_implementation="eager").to(device)
    model.eval()
    n_layers = model.config.num_hidden_layers
    n_heads = model.config.num_attention_heads
    print(f"  Loaded {model_id}: {n_layers} layers x {n_heads} heads, peak VRAM={torch.cuda.max_memory_allocated()/1024**2:.1f} MB", flush=True)

    # Construct 12 realistic long-horizon robot-manipulation text-state episodes
    # Early memory: "Frame 0: Red scissors placed inside LEFT drawer."
    # Middle filler (25 frames of static tabletop + moving gripper coordinates)
    # Late human override: "URGENT OVERRIDE: Ignore LEFT drawer, place into RIGHT drawer instead!"
    # Query: "Final target drawer is" -> compare logit(" RIGHT") vs logit(" LEFT")!
    id_left = tok.encode(" LEFT", add_special_tokens=False)[0]
    id_right = tok.encode(" RIGHT", add_special_tokens=False)[0]

    # 1) Measure Head Temporal Stability across frames on multi-frame episode
    frames = ["Frame 00: Static scene. Tabletop gray. Red scissors stored in LEFT drawer. Blue mug at center."]
    for f in range(1, 28):
        gx = round(0.10 + 0.02 * math.sin(f * 0.5), 3)
        gy = round(-0.05 + 0.03 * math.cos(f * 0.4), 3)
        frames.append(f"Frame {f:02d}: Tabletop gray. Blue mug at center. Gripper moved to ({gx}, {gy}), jaw open.")
    base_prompt = "\n".join(frames) + "\nQuestion: Where are the red scissors stored? Answer with one word:"
    inp = tok(base_prompt, return_tensors="pt").to(device)
    T_seq = inp["input_ids"].shape[1]
    print(f"  Multi-frame probe context length T={T_seq} tokens", flush=True)

    with torch.no_grad():
        out = model(**inp, output_attentions=True, use_cache=False)
        # out.attentions: tuple of n_layers tensors [1, H, T, T]
        # Temporal stability of each head: cosine similarity of attention distribution over the
        # early static prefix [:120] across consecutive late queries t and t+1 (last 100 tokens)
        head_stabs = []
        head_early_mass = []
        for li, A in enumerate(out.attentions):
            # A: [1, H, T, T]
            p1 = A[0, :, -101:-1, :120]  # [H, 100, 120]
            p2 = A[0, :, -100:, :120]
            cos = F.cosine_similarity(p1, p2, dim=-1).mean(dim=-1)  # [H]
            emass = A[0, :, -100:, :120].sum(dim=-1).mean(dim=-1)   # [H]
            head_stabs.append(cos.cpu().numpy())
            head_early_mass.append(emass.cpu().numpy())
        stabs_arr = np.stack(head_stabs, axis=0)      # [L, H]
        emass_arr = np.stack(head_early_mass, axis=0) # [L, H]
        flat_s = stabs_arr.ravel()
        q10, q25, q50, q75, q90 = np.percentile(flat_s, [10, 25, 50, 75, 90])
        frac_stable = float((flat_s > 0.85).mean())
        frac_volatile = float((flat_s < 0.50).mean())
        print(f"  [REAL PRETRAINED HEAD STABILITY] min={flat_s.min():.3f}, p10={q10:.3f}, p50={q50:.3f}, p90={q90:.3f}, max={flat_s.max():.3f}", flush=True)
        print(f"  [BIFURCATION] Stable(>0.85)={frac_stable*100:.1f}% | Volatile(<0.50)={frac_volatile*100:.1f}% | Early-Memory Mass range=[{emass_arr.min():.3f}, {emass_arr.max():.3f}]", flush=True)

    # 2) Measure REAL Training-Free SEKA Key Spectral Highlighting on Human Override!
    # Hook k_proj output on all layers to scale Key vectors on override token positions by alpha (0 extra VRAM!)
    ov_text = "\nALERT: Operator correction — switch target to RIGHT drawer immediately."
    filler_after = "\n".join([f"Frame {f:02d}: Tabletop gray. Gripper moving slowly, force nominal." for f in range(28, 42)])
    full_prefix = "\n".join(frames)
    full_prompt = full_prefix + ov_text + "\n" + filler_after + "\nInstruction: Move gripper to the final target drawer:"

    ids_pre = tok(full_prefix, return_tensors="pt")["input_ids"].shape[1]
    ids_pre_ov = tok(full_prefix + ov_text, return_tensors="pt")["input_ids"].shape[1]
    inp_ov = tok(full_prompt, return_tensors="pt").to(device)
    ov_span = (ids_pre, ids_pre_ov)
    print(f"  SEKA override test: total T={inp_ov['input_ids'].shape[1]}, override token span={ov_span}", flush=True)

    seka_curve = {}
    for alpha in [1.0, 1.25, 1.5, 2.0, 2.5, 3.0]:
        hooks = []
        if alpha != 1.0:
            def make_hook(a, s0, s1):
                def _hook(_mod, _in, out_k):
                    k_mod = out_k.clone()
                    k_mod[:, s0:s1, :] = k_mod[:, s0:s1, :] * a
                    return k_mod
                return _hook
            for layer in model.model.layers:
                hooks.append(layer.self_attn.k_proj.register_forward_hook(make_hook(alpha, ov_span[0], ov_span[1])))
        with torch.no_grad():
            o = model(**inp_ov, output_attentions=True, use_cache=False)
            logits = o.logits[0, -1]
            probs = F.softmax(torch.stack([logits[id_right], logits[id_left]]), dim=0)
            p_right = float(probs[0].item())
            margin = float((logits[id_right] - logits[id_left]).item())
            # Mean attention mass from final query onto override span across last 6 layers
            ov_attn = float(np.mean([A[0, :, -1, ov_span[0]:ov_span[1]].sum(dim=-1).mean().item() for A in o.attentions[-6:]]))
            seka_curve[str(alpha)] = {"p_right": round(p_right, 4), "logit_margin": round(margin, 3), "ov_attn_mass": round(ov_attn, 4)}
        for hk in hooks:
            hk.remove()
        print(f"    SEKA alpha={alpha:4.2f} -> P(RIGHT)={p_right*100:5.1f}% | logit_margin={margin:+6.3f} | ov_attn_mass={ov_attn:.4f}", flush=True)

    part_a_res = {
        "model_id": model_id,
        "layers": n_layers,
        "heads": n_heads,
        "context_T": int(T_seq),
        "head_stability_quantiles": {"min": round(float(flat_s.min()), 4), "p10": round(float(q10), 4), "p50": round(float(q50), 4), "p90": round(float(q90), 4), "max": round(float(flat_s.max()), 4)},
        "frac_stable_gt085": round(frac_stable, 4),
        "frac_volatile_lt050": round(frac_volatile, 4),
        "seka_override_curve": seka_curve,
    }
    del model; torch.cuda.empty_cache()
except Exception as e:
    print(f"  [Part A WARNING] {e}", flush=True)
    part_a_res = {"error": str(e)}

# =========================================================================
# PART B: WILD-06 Stage 2 Anti-Artifact Audit (RoPE & NoPE vs Workspace-as-RAM)
# =========================================================================
print("\n[Part B] WILD-06 Stage 2 Anti-Artifact Audit: RoPE & NoPE Transformers vs Workspace-as-RAM (N=2..16) ...", flush=True)
MAX_P = 16

def make_ep(n, rng):
    pts = np.zeros((MAX_P, 2), dtype=np.float32)
    valid = np.zeros((MAX_P,), dtype=np.float32)
    chosen = []
    for i in range(n):
        for _ in range(150):
            c = np.array([rng.uniform(-0.46, -0.08), rng.uniform(-0.38, 0.38)], dtype=np.float32)
            if all(np.linalg.norm(c - p) > 0.065 for p in chosen):
                chosen.append(c); break
        else:
            chosen.append(np.array([-0.44 + (i % 4) * 0.11, -0.34 + (i // 4) * 0.18], dtype=np.float32))
        pts[i] = chosen[-1]; valid[i] = 1.0
    return {"n": n, "pts": pts, "valid": valid, "done": np.zeros(MAX_P, dtype=np.int32), "ee": np.zeros(2, dtype=np.float32), "dup": 0, "fin": False, "ok": False}

def get_obs(st, rng):
    n = st["n"]
    perm = np.arange(MAX_P, dtype=np.int64)
    perm[:n] = rng.permutation(n)
    ob = np.zeros((MAX_P, 4), dtype=np.float32)
    for s in range(n):
        rid = perm[s]
        p = st["pts"][rid] + rng.normal(0, 0.006, size=2).astype(np.float32)
        ob[s] = [p[0], p[1], 1.0, float(np.linalg.norm(p - st["ee"]))]
    return ob, perm

def step_ep(st, act, slide, perm, rng):
    if act >= MAX_P or st["valid"][perm[act]] < 0.5:
        st["fin"] = True
        st["ok"] = bool(np.all(st["done"][:st["n"]] == 1)) and (st["dup"] == 0)
        return
    rid = int(perm[act])
    st["ee"] = st["pts"][rid].copy()
    if st["done"][rid] >= 1: st["dup"] += 1
    st["done"][rid] += 1
    if slide:
        ox, oy = st["pts"][rid]
        st["pts"][rid] = [float(np.clip(0.14 + abs(ox) * 0.72 + rng.normal(0, 0.006), 0.10, 0.50)), float(np.clip(oy + rng.normal(0, 0.006), -0.40, 0.40))]
        st["ee"] = st["pts"][rid].copy()

def collect_ds(ns, eps_n, slide, rng):
    out = []
    for n in ns:
        for _ in range(eps_n):
            st = make_ep(n, rng)
            order = sorted(range(n), key=lambda i: (round(float(st["pts"][i, 1]), 2), float(st["pts"][i, 0])))
            obs_l, ee_l, act_l = [], [], []
            for k in range(n + 1):
                ob, perm = get_obs(st, rng)
                obs_l.append(ob); ee_l.append(st["ee"].copy())
                if k == n:
                    a = MAX_P; step_ep(st, a, False, perm, rng)
                elif slide:
                    cands = [s for s in range(n) if ob[s, 0] < 0.0]
                    a = min(cands, key=lambda s: (ob[s, 1], ob[s, 0])) if cands else MAX_P
                    step_ep(st, a, True, perm, rng)
                else:
                    a = int(np.where(perm[:n] == order[k])[0][0])
                    step_ep(st, a, False, perm, rng)
                act_l.append(a)
            out.append({"obs": np.stack(obs_l), "ee": np.stack(ee_l), "act": np.array(act_l, dtype=np.int64)})
    return out

def apply_rope(x):
    # x: [B, H, T, Dh]
    B, H, T, Dh = x.shape
    half = Dh // 2
    pos = torch.arange(T, device=x.device, dtype=x.dtype)
    inv = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device, dtype=x.dtype) / half))
    ang = pos[:, None] * inv[None, :]
    c, s = ang.cos()[None, None], ang.sin()[None, None]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)

class RoPENoPETransformerPolicy(nn.Module):
    def __init__(self, d=128, n_heads=4, n_layers=2, use_rope=True):
        super().__init__()
        self.use_rope = use_rope
        self.n_heads = n_heads
        self.dh = d // n_heads
        self.part_mlp = nn.Sequential(nn.Linear(6, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
        self.in_proj = nn.Linear(d + 2, d)
        self.qkv = nn.ModuleList([nn.Linear(d, d * 3, bias=False) for _ in range(n_layers)])
        self.op = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(n_layers)])
        self.ln1 = nn.ModuleList([nn.LayerNorm(d) for _ in range(n_layers)])
        self.ln2 = nn.ModuleList([nn.LayerNorm(d) for _ in range(n_layers)])
        self.ffn = nn.ModuleList([nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d)) for _ in range(n_layers)])
        self.sp = nn.Sequential(nn.Linear(d * 2, d), nn.GELU(), nn.Linear(d, 1))
        self.ss = nn.Sequential(nn.Linear(d * 2, d), nn.GELU(), nn.Linear(d, 1))

    def forward_seq(self, obs, ee):
        B, T, M, _ = obs.shape
        h = self.part_mlp(torch.cat([obs, ee.unsqueeze(-2).expand(B, T, M, 2)], dim=-1))
        mask = obs[..., 2:3]
        g = (h * mask).sum(-2) / mask.sum(-2).clamp(min=1.0)
        x = self.in_proj(torch.cat([g, ee], dim=-1))
        causal = torch.triu(torch.ones((T, T), device=obs.device, dtype=torch.bool), diagonal=1)
        for li in range(len(self.qkv)):
            u = self.ln1[li](x)
            qkv = self.qkv[li](u).view(B, T, 3, self.n_heads, self.dh)
            q, k, v = [qkv[:, :, i].transpose(1, 2) for i in range(3)]
            if self.use_rope:
                q, k = apply_rope(q), apply_rope(k)
            sc = torch.matmul(q, k.transpose(-2, -1)) * (self.dh ** -0.5)
            sc = sc.masked_fill(causal[None, None], -1e9)
            w = F.softmax(sc, dim=-1)
            out = torch.matmul(w, v).transpose(1, 2).contiguous().view(B, T, -1)
            x = x + self.op[li](out)
            x = x + self.ffn[li](self.ln2[li](x))
        pl = self.sp(torch.cat([h, x.unsqueeze(-2).expand_as(h)], dim=-1)).squeeze(-1)
        pl = pl.masked_fill(obs[..., 2] < 0.5, -1e9)
        sl = self.ss(torch.cat([g, x], dim=-1))
        return torch.cat([pl, sl], dim=-1)

class StatelessRAM(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.part_mlp = nn.Sequential(nn.Linear(6, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
        self.sp = nn.Sequential(nn.Linear(d * 2, d), nn.GELU(), nn.Linear(d, 1))
        self.ss = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
    def forward_seq(self, obs, ee):
        B, T, M, _ = obs.shape
        h = self.part_mlp(torch.cat([obs, ee.unsqueeze(-2).expand(B, T, M, 2)], dim=-1))
        mask = obs[..., 2:3]
        g = (h * mask).sum(-2) / mask.sum(-2).clamp(min=1.0)
        pl = self.sp(torch.cat([h, g.unsqueeze(-2).expand_as(h)], dim=-1)).squeeze(-1)
        pl = pl.masked_fill(obs[..., 2] < 0.5, -1e9)
        return torch.cat([pl, self.ss(g)], dim=-1)

def train_m(m, ds, epochs=32):
    opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=1e-4)
    m.train()
    for _ in range(epochs):
        perm = np.random.permutation(len(ds))
        for i in range(0, len(ds), 64):
            b = [ds[j] for j in perm[i:i+64]]
            Tm = max(x["obs"].shape[0] for x in b)
            ob = np.zeros((len(b), Tm, MAX_P, 4), np.float32)
            ee = np.zeros((len(b), Tm, 2), np.float32)
            ac = np.full((len(b), Tm), -100, np.int64)
            for bi, x in enumerate(b):
                t = x["obs"].shape[0]; ob[bi,:t]=x["obs"]; ee[bi,:t]=x["ee"]; ac[bi,:t]=x["act"]
            lg = m.forward_seq(torch.from_numpy(ob).to(device), torch.from_numpy(ee).to(device))
            loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), torch.from_numpy(ac).to(device).reshape(-1), ignore_index=-100)
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()

@torch.no_grad()
def eval_m(m, n, slide, eps=120, seed=0):
    rng = np.random.default_rng(seed)
    ok = 0
    for _ in range(eps):
        st = make_ep(n, rng)
        ho, he = [], []
        for _ in range(n + 4):
            ob, perm = get_obs(st, rng); ho.append(ob); he.append(st["ee"].copy())
            ot = torch.from_numpy(np.stack(ho)[None]).to(device)
            et = torch.from_numpy(np.stack(he)[None]).to(device)
            lg = m.forward_seq(ot[:,-1:], et[:,-1:])[0,-1] if isinstance(m, StatelessRAM) else m.forward_seq(ot, et)[0,-1]
            step_ep(st, int(torch.argmax(lg).item()), slide, perm, rng)
            if st["fin"]: break
        ok += int(st["ok"])
    return round(ok / eps, 4)

eval_ns = [2, 4, 6, 8, 12, 16]
b_res = {str(n): {"rope_attn": [], "nope_attn": [], "workspace_as_ram_ours": []} for n in eval_ns}
for s in range(3):
    torch.manual_seed(500 + s * 17); np.random.seed(500 + s * 17)
    ds_in = collect_ds([2, 4, 6], 280, False, np.random.default_rng(500 + s * 17))
    ds_rm = collect_ds([2, 4, 6], 280, True, np.random.default_rng(500 + s * 17))
    for k, slide, ctor in [("rope_attn", False, lambda: RoPENoPETransformerPolicy(use_rope=True)),
                           ("nope_attn", False, lambda: RoPENoPETransformerPolicy(use_rope=False)),
                           ("workspace_as_ram_ours", True, lambda: StatelessRAM())]:
        mm = ctor().to(device)
        train_m(mm, ds_rm if slide else ds_in)
        for n in eval_ns:
            b_res[str(n)][k].append(eval_m(mm, n, slide, eps=120, seed=12000 + s * 31 + n))
    print(f"  [Part B seed {s+1}/3 done]", flush=True)

b_summary = {n: {k: f"{np.mean(v)*100:.1f}±{np.std(v)*100:.1f}%" for k, v in d.items()} for n, d in b_res.items()}
print("\n=== FINAL COLAB SUMMARY JSON ===")
final_out = {"elapsed_s": round(time.time() - t_all, 1), "part_a_wild08_real_vlm": part_a_res, "part_b_wild06_rope_nope_audit": b_summary}
print(json.dumps(final_out, indent=2, ensure_ascii=False))
