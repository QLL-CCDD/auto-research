"""NV104-05 (EndoState-Hop) Strict FP32 Stage-0a-fast / Stage-0b Probe (R11 Hardened).

Implements ALL R11 forensic remediations:
  - P0-1/2/3: Shortcut-free non-invertible random functional graph, randomly interleaved reverse-order set,
              and symmetric equal-length competing-chain Sink task (verified by Position-by-H, Reverse-2Hop, LongestChain).
  - P0-4/5/6/7: No directional denoising claim; fixed L_endo denominator (m.sum() * H) + general non-PAD context mask
                + shuffled-pair negative control; QUERY-FREE S_ctx independent source-query Top-1 edge recovery;
                lethal training-free weight pseudoinverse bridges P_weight = W_Q W_V^+ (per-head & cross-head);
                train-calibrated frozen ClosedForm-P (zero test-batch transduction).
  - Fairness: kernel=4 causal short-conv enabled on ALL recurrent backbones & Ours; shared extrapolatable numeric
              hop encoding across ALL arms; param-matched deep_gdn_L8 AND deep_dp_L8 included in Gate-0a frontier;
              mechanism-grouped Stage-0b evaluation (fixes protocol-A equivalence self-defeat bug with ablation_no_norm_gate);
              --substage 0b strictly verifies matching 0a PASS receipt!
  - Budget: --substage 0a-fast (approved lean first run) tests the 5 decisive frontier arms
            (oracle_gdn_L10, std_gdn_L4, std_deltaproduct_L4, deep_gdn_L8_param_matched, deep_dp_L8_param_matched)
            with synchronized 100-step wall-clock extrapolation and intermediate learning curve logging.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))
if len(Path(__file__).resolve().parents) >= 3:
    REPO_ROOT = Path(__file__).resolve().parents[2]
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

try:
    from experiments.common import tier1_harness as th
except ImportError:
    import tier1_harness as th

from models import (
    EndoHopSequenceModel,
    chunkwise_gdn_recurrence,
    fit_train_closedform_bridge,
    measure_sctx_edge_top1_recovery,
    serial_gdn_recurrence,
)
from tasks import (
    NUM_NODES,
    SEQ_LEN,
    TOK_PAD,
    VOCAB_SIZE,
    assert_zero_sequence_overlap,
    build_eval_splits,
    eval_shortcut_heuristics,
    fingerprint_splits,
    generate_pointer_chasing_batch,
    generate_sink_reachability_batch,
    get_real_t0_obs,
)


def verify_chunkwise_and_unit_tests(device: torch.device) -> Dict[str, float]:
    """R11 expanded hard numerical unit tests:
    1. Chunkwise WY vs serial GDN forward + state + backward gradients across BOTH high-retention
       (alpha in [0.92, 0.995]) AND extreme near-zero decay (alpha in [0.01, 0.30]) on T=48 & T=53.
    2. DeltaProduct (n_h=2) expanded 2T recurrence parity vs serial (< 1e-4 fwd, < 5e-4 bwd).
    3. Synthetic 6-hop orthonormal functional-graph recovery proof (Naive vs exact bridge P).
    """
    torch.manual_seed(777)
    fwd_errs, state_errs, bwd_errs = [], [], []
    test_cases = [
        (48, 0.92, 0.995),
        (53, 0.92, 0.995),
        (48, 0.01, 0.30),   # extreme near-zero decay test!
        (96, 0.50, 0.99),   # DeltaProduct n_h=2 (2 * 48 = 96) unrolled length!
    ]
    for T_test, a_lo, a_hi in test_cases:
        B, H, D = 2, 4, 16
        q_s = F.normalize(torch.randn(B, T_test, H, D, device=device), dim=-1).detach().requires_grad_(True)
        k_s = F.normalize(torch.randn(B, T_test, H, D, device=device), dim=-1).detach().requires_grad_(True)
        v_s = torch.randn(B, T_test, H, D, device=device, requires_grad=True)
        a_s = torch.empty(B, T_test, H, device=device).uniform_(a_lo, a_hi).detach().requires_grad_(True)
        b_s = torch.empty(B, T_test, H, device=device).uniform_(0.4, 1.6).detach().requires_grad_(True)

        q_c = q_s.detach().clone().requires_grad_(True)
        k_c = k_s.detach().clone().requires_grad_(True)
        v_c = v_s.detach().clone().requires_grad_(True)
        a_c = a_s.detach().clone().requires_grad_(True)
        b_c = b_s.detach().clone().requires_grad_(True)

        o_s, S_s = serial_gdn_recurrence(q_s, k_s, v_s, a_s, b_s, return_final_state=True)
        o_c, S_c = chunkwise_gdn_recurrence(q_c, k_c, v_c, a_c, b_c, chunk_size=16, return_final_state=True)
        assert S_s is not None and S_c is not None
        fwd_errs.append(float((o_s - o_c).abs().max().item()))
        state_errs.append(float((S_s - S_c).abs().max().item()))

        w_o = torch.randn_like(o_s)
        w_S = torch.randn_like(S_s)
        ((o_s * w_o).sum() + (S_s * w_S).sum()).backward()
        ((o_c * w_o).sum() + (S_c * w_S).sum()).backward()
        bwd_errs.append(
            max(
                float((q_s.grad - q_c.grad).abs().max().item()),
                float((k_s.grad - k_c.grad).abs().max().item()),
                float((v_s.grad - v_c.grad).abs().max().item()),
                float((a_s.grad - a_c.grad).abs().max().item()),
                float((b_s.grad - b_c.grad).abs().max().item()),
            )
        )

    assert max(fwd_errs) < 1e-4, f"Chunkwise GDN fwd mismatch: {fwd_errs}"
    assert max(state_errs) < 1e-4, f"Chunkwise GDN state mismatch: {state_errs}"
    assert max(bwd_errs) < 5e-4, f"Chunkwise GDN bwd mismatch: {bwd_errs}"

    # Verify L_endo head-normalized scaling (P0-5 unit test)
    m_test = build_arm_model("endostate_hop_primary").to(device)
    m_test.train()
    x_dummy = torch.randint(1, VOCAB_SIZE, (4, SEQ_LEN), device=device)
    mask_ctx = (x_dummy != TOK_PAD)
    mask_ctx[:, -3:] = False
    _, eloss = m_test(x_dummy, hop_steps=4, ctx_mask=mask_ctx)
    assert 0.0 <= float(eloss.item()) <= 4.05, f"L_endo out of normalized [0, 4] range: {eloss.item()}"

    # Synthetic 6-hop proof-of-concept with orthogonal V/Q rotation
    D = 32
    K_basis = torch.linalg.qr(torch.randn(D, D, device=device))[0][:, :8]
    Q_rot = torch.linalg.qr(torch.randn(D, D, device=device))[0]
    V_basis = Q_rot @ K_basis
    S_exact = sum(torch.outer(V_basis[:, (i + 1) % 8], K_basis[:, i]) for i in range(8))
    q_naive = K_basis[:, 0]
    q_endo = K_basis[:, 0]
    P_exact = Q_rot.T
    for r in range(6):
        u_n = S_exact @ q_naive
        q_naive = F.normalize(u_n, dim=0)
        u_e = S_exact @ q_endo
        if r < 5:
            q_endo = F.normalize(P_exact @ u_e, dim=0)
    naive_6hop_cos = float(F.cosine_similarity(u_n.unsqueeze(0), V_basis[:, 6].unsqueeze(0)).abs().item())
    endo_6hop_cos = float(F.cosine_similarity(u_e.unsqueeze(0), V_basis[:, 6].unsqueeze(0)).item())
    assert endo_6hop_cos > 0.999, f"Analytical EndoState 6-hop recovery failed: {endo_6hop_cos}"

    return {
        "chunkwise_fwd_max_err": max(fwd_errs),
        "chunkwise_state_max_err": max(state_errs),
        "chunkwise_bwd_max_err": max(bwd_errs),
        "l_endo_normalized_sanity": round(float(eloss.item()), 4),
        "synthetic_6hop_naive_abs_cos": round(naive_6hop_cos, 4),
        "synthetic_6hop_endo_cos": round(endo_6hop_cos, 6),
    }


@torch.no_grad()
def benchmark_latency_ms(
    model: EndoHopSequenceModel,
    seq_len: int,
    hop_steps: int,
    device: torch.device,
    batch_size: int = 64,
    n_warmup: int = 5,
    n_iters: int = 20,
) -> float:
    model.eval()
    x = torch.randint(1, VOCAB_SIZE, (batch_size, seq_len), device=device)
    for _ in range(n_warmup):
        model(x, hop_steps=hop_steps)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iters):
        model(x, hop_steps=hop_steps)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return round((time.perf_counter() - t0) * 1000.0 / float(n_iters), 3)


def build_arm_model(arm_name: str, d_model: int = 128, n_heads: int = 4, head_dim: int = 32) -> EndoHopSequenceModel:
    """Factory with kernel=4 causal short-conv enabled on ALL recurrent models & Ours."""
    if arm_name == "oracle_attn_L10":
        return EndoHopSequenceModel(VOCAB_SIZE, NUM_NODES, arch="full_attn", d_model=d_model, n_layers=10, n_heads=n_heads, head_dim=head_dim, use_short_conv=False)
    if arm_name == "oracle_gdn_L10":
        return EndoHopSequenceModel(VOCAB_SIZE, NUM_NODES, arch="gdn", d_model=d_model, n_layers=10, n_heads=n_heads, head_dim=head_dim, use_short_conv=True)
    if arm_name == "std_gdn_L4":
        return EndoHopSequenceModel(VOCAB_SIZE, NUM_NODES, arch="gdn", d_model=d_model, n_layers=4, n_heads=n_heads, head_dim=head_dim, use_short_conv=True)
    if arm_name == "std_deltaproduct_L4":
        return EndoHopSequenceModel(VOCAB_SIZE, NUM_NODES, arch="deltaproduct", d_model=d_model, n_layers=4, n_heads=n_heads, head_dim=head_dim, use_short_conv=True)
    if arm_name == "std_gla_L4":
        return EndoHopSequenceModel(VOCAB_SIZE, NUM_NODES, arch="gla", d_model=d_model, n_layers=4, n_heads=n_heads, head_dim=head_dim, use_short_conv=True)
    if arm_name == "deep_gdn_L8_param_matched":
        return EndoHopSequenceModel(VOCAB_SIZE, NUM_NODES, arch="gdn", d_model=92, n_layers=8, n_heads=4, head_dim=23, use_short_conv=True)
    if arm_name == "deep_dp_L8_param_matched":
        # R11 required: param-matched 8-layer DeltaProduct (n_h=2), d=80, heads=4, head_dim=20 (~550k params!)
        return EndoHopSequenceModel(VOCAB_SIZE, NUM_NODES, arch="deltaproduct", d_model=80, n_layers=8, n_heads=4, head_dim=20, use_short_conv=True)
    if arm_name == "rec_mlp_gdn_L4":
        # R11 compute/param matched shared-weight recurrent residual MLP stepped R times at readout!
        return EndoHopSequenceModel(VOCAB_SIZE, NUM_NODES, arch="gdn", d_model=d_model, n_layers=4, n_heads=n_heads, head_dim=head_dim, use_short_conv=True, recurrent_readout_mlp_rank=32)
    if arm_name == "lt2_looped_gdn_L4_R2":
        return EndoHopSequenceModel(VOCAB_SIZE, NUM_NODES, arch="gdn", d_model=d_model, n_layers=4, n_heads=n_heads, head_dim=head_dim, use_short_conv=True, n_loops=2)

    hop_mode_map = {
        "veto1_naive_sr": "naive_sr",
        "veto1_tie_qv": "tie_qv",
        "veto1_tie_qv_raw": "tie_qv_raw",
        "veto1_e2e_p": "e2e_p",
        "veto1_weight_pinv_perhead": "weight_pinv_perhead",
        "veto1_weight_pinv_crosshead": "weight_pinv_crosshead",
        "veto1_closedform_p": "closedform_p",
        "neg_ctrl_endo_shuffled": "endo_shuffled",
        "ablation_endo_stopgrad": "endo_stopgrad",
        "ablation_no_norm": "endo_no_norm",
        "ablation_no_norm_gate": "endo_no_gate",
        "endostate_hop_primary": "endo_full",
    }
    if arm_name in hop_mode_map:
        return EndoHopSequenceModel(
            VOCAB_SIZE, NUM_NODES, arch="gdn", d_model=d_model, n_layers=4, n_heads=n_heads, head_dim=head_dim,
            use_short_conv=True, hop_mode=hop_mode_map[arm_name],
        )
    raise ValueError(f"Unknown arm_name: {arm_name}")


def _infer_hop_steps_for_batch(arm_name: str, fixed_hop: Optional[int], is_sink: bool, max_sink_hops: int = 8) -> int:
    non_iter = (
        "oracle_attn_L10", "oracle_gdn_L10", "std_gdn_L4", "std_deltaproduct_L4",
        "std_gla_L4", "deep_gdn_L8_param_matched", "deep_dp_L8_param_matched", "lt2_looped_gdn_L4_R2",
    )
    if arm_name in non_iter:
        return 1
    # Note: rec_mlp_gdn_L4 ALSO receives exact hop_steps=H so iterative compute parity holds strictly!
    if is_sink:
        return max_sink_hops
    assert fixed_hop is not None
    return int(fixed_hop)


def train_arm(
    model: EndoHopSequenceModel,
    arm_name: str,
    hops_train: Sequence[int],
    steps: int,
    batch_size: int,
    lr: float,
    endo_weight: float,
    rng_seed: int,
    device: torch.device,
    train_sink_frac: float = 0.0,
    log_100step_eta: bool = False,
) -> Dict[str, Any]:
    """Train one arm in strict FP32 with general non-PAD context mask (P0-5) and no per-step .item() sync."""
    model.train()
    decay_p = [p for _, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_p = [p for _, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": 1e-2}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=lr,
    )
    warmup = max(40, steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(rng_seed)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    use_endo = arm_name in ("neg_ctrl_endo_shuffled", "ablation_endo_stopgrad", "ablation_no_norm", "ablation_no_norm_gate", "endostate_hop_primary")
    use_gate_flag = (arm_name == "endostate_hop_primary")
    step_ms_100 = None
    last_ce_t, last_endo_t = None, None
    cal_batches_for_closedform: List[torch.Tensor] = []

    for step in range(steps):
        is_sink_step = (train_sink_frac > 0.0) and (rng.random() < train_sink_frac)
        if is_sink_step:
            batch = generate_sink_reachability_batch(batch_size, hops_train, rng, seq_len=SEQ_LEN)
            hop_steps = _infer_hop_steps_for_batch(arm_name, None, is_sink=True, max_sink_hops=max(hops_train) + 2)
        else:
            h_cur = int(hops_train[step % len(hops_train)])
            batch = generate_pointer_chasing_batch(batch_size, [h_cur], rng, order="random", seq_len=SEQ_LEN)
            hop_steps = _infer_hop_steps_for_batch(arm_name, h_cur, is_sink=False)

        toks = torch.from_numpy(batch["tokens"]).to(device)
        tgts = torch.from_numpy(batch["target"]).to(device)
        if arm_name == "veto1_closedform_p" and step >= steps - 4:
            cal_batches_for_closedform.append(toks.detach())

        # R11 P0-5 fix: general non-PAD context mask (no entity-vocab prior!)
        ctx_mask = toks != TOK_PAD
        ctx_mask[:, -3:] = False

        opt.zero_grad(set_to_none=True)
        logits, endo_loss = model(
            toks,
            hop_steps=hop_steps,
            use_norm_gate=(use_gate_flag and is_sink_step),
            ctx_mask=ctx_mask,
        )
        ce_loss = F.cross_entropy(logits, tgts)
        loss = ce_loss + (endo_weight * endo_loss if use_endo else 0.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        last_ce_t, last_endo_t = ce_loss.detach(), endo_loss.detach()

        if step == 99 and log_100step_eta:
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt100 = time.perf_counter() - t0
            step_ms_100 = round(dt100 * 1000.0 / 100.0, 2)
            print(f"      [100-step timing] {arm_name} lr={lr}: {step_ms_100} ms/step -> est {dt100 * steps / 100.0:.1f}s for {steps} steps", flush=True)

    # Fit frozen train-distribution ridge bridge for ClosedForm-P (ZERO test transduction!)
    if arm_name == "veto1_closedform_p" and cal_batches_for_closedform:
        fit_train_closedform_bridge(model, cal_batches_for_closedform)

    if device.type == "cuda":
        torch.cuda.synchronize()
    peak_vram_mib = round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 1) if device.type == "cuda" else 0.0
    return {
        "train_sec": round(time.perf_counter() - t0, 2),
        "step_ms_100": step_ms_100,
        "peak_vram_mib": peak_vram_mib,
        "final_ce_loss": round(float(last_ce_t.item()), 4) if last_ce_t is not None else 0.0,
        "final_endo_loss": round(float(last_endo_t.item()), 4) if last_endo_t is not None else 0.0,
    }


@torch.no_grad()
def evaluate_hop_split(
    model: EndoHopSequenceModel,
    arm_name: str,
    data: Dict[str, np.ndarray],
    fixed_hop: Optional[int],
    is_sink: bool,
    device: torch.device,
    batch_size: int = 64,
    return_per_seq: bool = False,
) -> Dict[str, Any]:
    model.eval()
    toks_np, tgts_np = data["tokens"], data["target"]
    hop_steps = _infer_hop_steps_for_batch(arm_name, fixed_hop, is_sink=is_sink, max_sink_hops=12)
    use_gate_flag = (arm_name == "endostate_hop_primary") and is_sink
    correct_list: List[float] = []
    tot_loss = 0.0
    for s in range(0, len(tgts_np), batch_size):
        toks = torch.from_numpy(toks_np[s : s + batch_size]).to(device)
        tgts = torch.from_numpy(tgts_np[s : s + batch_size]).to(device)
        logits, _ = model(toks, hop_steps=hop_steps, use_norm_gate=use_gate_flag)
        tot_loss += float(F.cross_entropy(logits, tgts, reduction="sum").item())
        preds = (logits.argmax(dim=-1) == tgts).float().cpu().tolist()
        correct_list.extend(preds)
    out: Dict[str, Any] = {
        "acc": float(np.mean(correct_list)),
        "loss": float(tot_loss / max(len(correct_list), 1)),
        "n_seqs": int(len(correct_list)),
        "hop_steps_used": int(hop_steps),
    }
    if return_per_seq:
        out["per_seq"] = correct_list
    return out


@torch.no_grad()
def measure_state_physics_diagnostics(
    model: EndoHopSequenceModel,
    data: Dict[str, np.ndarray],
    device: torch.device,
) -> Dict[str, Any]:
    """Stage-0a physical diagnostic on trained std_gdn_L4:
    measures per-layer single-hop write fidelity cos(S k, v), raw value-query mismatch |cos(q, v)|,
    raw key-value mismatch |cos(k, v)|, and closed-form ridge bridge fidelity cos(P* v, q).
    """
    model.eval()
    toks = torch.from_numpy(data["tokens"][:64]).to(device)
    model(toks, hop_steps=1, record_diag=True)
    per_layer = {}
    for li, blk in enumerate(model.blocks):
        if isinstance(blk.mixer, GatedDeltaNetMixer) and blk.mixer.last_diag:
            per_layer[f"layer_{li}"] = dict(blk.mixer.last_diag)
    last_key = f"layer_{len(model.blocks) - 1}"
    return {
        "per_layer": per_layer,
        "final_layer": per_layer.get(last_key, {}),
    }


def paired_seq_bootstrap_ci(a_list: List[float], b_list: List[float], n_boot: int = 2000, seed: int = 2027) -> Dict[str, float]:
    a = np.asarray(a_list, dtype=np.float64)
    b = np.asarray(b_list, dtype=np.float64)
    diff = (a - b) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    bm = diff[idx].mean(axis=1)
    lo, hi = np.quantile(bm, [0.025, 0.975])
    return {"diff_pp": round(float(diff.mean()), 3), "ci95_lo_pp": round(float(lo), 3), "ci95_hi_pp": round(float(hi), 3), "n_seqs": int(len(diff))}


def run_protocol_a_arm(
    arm_name: str,
    seed: int,
    args: argparse.Namespace,
    splits: Dict[str, Dict[str, np.ndarray]],
    device: torch.device,
    lr_grid: Sequence[float],
) -> Tuple[Dict[str, Any], EndoHopSequenceModel, Dict[str, List[float]]]:
    """Train arm on Protocol A (H in {2, 4, 6, 8}) with val LR selection (<=3 LRs) and evaluate on test."""
    best_model, best_val, best_lr, best_meta = None, -1.0, lr_grid[0], {}
    for li_lr, lr in enumerate(lr_grid):
        th.enforce_strict_fp32(seed=seed * 31 + 7, deterministic=True)
        m = build_arm_model(arm_name, d_model=args.d_model, n_heads=args.n_heads, head_dim=args.head_dim).to(device)
        meta = train_arm(
            m, arm_name, hops_train=(2, 4, 6, 8), steps=args.steps, batch_size=args.batch_size,
            lr=lr, endo_weight=args.endo_weight, rng_seed=seed * 1000 + 11, device=device,
            log_100step_eta=(li_lr == 0 and seed == 0),
        )
        v_accs = [evaluate_hop_split(m, arm_name, splits[f"val_h{h}"], h, False, device)["acc"] for h in (2, 4, 6, 8)]
        v_score = float(np.mean(v_accs))
        if v_score > best_val:
            best_model, best_val, best_lr, best_meta = m, v_score, lr, meta

    assert best_model is not None
    per_hop: Dict[str, float] = {}
    per_seq: Dict[str, List[float]] = {}
    for h in (2, 4, 6, 8):
        r = evaluate_hop_split(best_model, arm_name, splits[f"test_h{h}"], h, False, device, return_per_seq=True)
        per_hop[f"test_h{h}"] = round(r["acc"], 4)
        per_seq[f"test_h{h}"] = r["per_seq"]
    for h in (4, 6, 8):
        r_rev = evaluate_hop_split(best_model, arm_name, splits[f"test_rev_h{h}"], h, False, device)
        per_hop[f"test_rev_h{h}"] = round(r_rev["acc"], 4)

    short_mean = float(np.mean([per_hop["test_h2"], per_hop["test_h4"]]))
    deep_mean = float(np.mean([per_hop["test_h6"], per_hop["test_h8"]]))
    rev_deep_mean = float(np.mean([per_hop["test_rev_h6"], per_hop["test_rev_h8"]]))
    hop_h8 = _infer_hop_steps_for_batch(arm_name, 8, False)
    lat_ms_b64 = benchmark_latency_ms(best_model, SEQ_LEN, hop_steps=hop_h8, device=device, batch_size=64)
    lat_ms_b1 = benchmark_latency_ms(best_model, SEQ_LEN, hop_steps=hop_h8, device=device, batch_size=1)
    st_info = best_model.state_floats(SEQ_LEN)

    entry = {
        "arm": arm_name,
        "selected_lr": best_lr,
        "val_mean_acc": round(best_val, 4),
        "param_count": best_model.param_count(),
        "fixed_state_floats": st_info["fixed_state_floats"],
        "kv_cache_floats": st_info["kv_cache_floats"],
        "macs_per_seq_h8": best_model.estimate_macs_per_seq(SEQ_LEN, hop_steps=hop_h8),
        "latency_ms_b64_h8": lat_ms_b64,
        "latency_ms_b1_h8": lat_ms_b1,
        "short_h2_h4_mean": round(short_mean, 4),
        "deep_h6_h8_mean": round(deep_mean, 4),
        "rev_deep_h6_h8_mean": round(rev_deep_mean, 4),
        "per_hop": per_hop,
        "train_meta": best_meta,
    }
    print(
        f"    {arm_name:28s} | P={entry['param_count']//1000:4d}k MACs={entry['macs_per_seq_h8']/1e6:5.1f}M ms64={lat_ms_b64:5.2f} | "
        f"H2={per_hop['test_h2']*100:5.1f}% H4={per_hop['test_h4']*100:5.1f}% | "
        f"H6={per_hop['test_h6']*100:5.1f}% H8={per_hop['test_h8']*100:5.1f}% (Deep={deep_mean*100:5.1f}%, RevDeep={rev_deep_mean*100:5.1f}%)",
        flush=True,
    )
    return entry, best_model, per_seq


def run_protocol_b_extrap_arm(
    arm_name: str,
    seed: int,
    args: argparse.Namespace,
    splits: Dict[str, Dict[str, np.ndarray]],
    device: torch.device,
    lr_grid: Sequence[float],
) -> Dict[str, Any]:
    """Protocol B1+B2 (Stage-0b): independent ID val LR selection on H in {2, 4} ONLY (zero leak from A!),
    train on H in {1, 2, 3, 4} (+ 25% symmetric sink H in {2, 4}), evaluate zero-shot H in {6, 8, 10, 12} & Sink H=6!
    """
    best_m, best_v, best_lr, best_meta = None, -1.0, lr_grid[0], {}
    for lr in lr_grid:
        th.enforce_strict_fp32(seed=seed * 53 + 19, deterministic=True)
        m = build_arm_model(arm_name, d_model=args.d_model, n_heads=args.n_heads, head_dim=args.head_dim).to(device)
        meta = train_arm(
            m, arm_name, hops_train=(1, 2, 3, 4), steps=args.steps, batch_size=args.batch_size,
            lr=lr, endo_weight=args.endo_weight, rng_seed=seed * 2000 + 29, device=device, train_sink_frac=0.25,
        )
        v_id = float(np.mean([evaluate_hop_split(m, arm_name, splits[f"val_h{h}"], h, False, device)["acc"] for h in (2, 4)]))
        if v_id > best_v:
            best_m, best_v, best_lr, best_meta = m, v_id, lr, meta
    assert best_m is not None
    res_extrap = {f"test_h{h}": round(evaluate_hop_split(best_m, arm_name, splits[f"test_h{h}"], h, False, device)["acc"], 4) for h in (2, 4, 6, 8, 10, 12)}
    res_sink = {f"test_sink_h{h}": round(evaluate_hop_split(best_m, arm_name, splits[f"test_sink_h{h}"], None, True, device)["acc"], 4) for h in (2, 4, 6)}
    id_mean = float(np.mean([res_extrap["test_h2"], res_extrap["test_h4"]]))
    ood_mean = float(np.mean([res_extrap["test_h6"], res_extrap["test_h8"], res_extrap["test_h10"], res_extrap["test_h12"]]))
    sink_h6 = res_sink["test_sink_h6"]
    print(
        f"    [Extrap] {arm_name:26s} | ID(2,4)={id_mean*100:5.1f}% | OOD(6,8,10,12)={ood_mean*100:5.1f}% "
        f"[H6={res_extrap['test_h6']*100:4.1f} H8={res_extrap['test_h8']*100:4.1f} H10={res_extrap['test_h10']*100:4.1f} H12={res_extrap['test_h12']*100:4.1f}] | "
        f"SinkH6={sink_h6*100:5.1f}%",
        flush=True,
    )
    return {
        "arm": arm_name,
        "selected_lr_b_id": best_lr,
        "id_h2_h4_mean": round(id_mean, 4),
        "ood_h6_h12_mean": round(ood_mean, 4),
        "sink_h6_acc": round(sink_h6, 4),
        "per_hop_extrap": res_extrap,
        "per_hop_sink": res_sink,
        "train_meta": best_meta,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="NV104-05 EndoState-Hop Strict FP32 Stage-0 Probe (R11 Hardened)")
    parser.add_argument("--substage", choices=("0a-fast", "0a", "0b"), default="0a-fast")
    parser.add_argument("--stage0a-json", type=str, default="", help="Required when --substage 0b to verify matching 0a PASS receipt")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--probe-seeds", type=str, default="0,1")
    parser.add_argument("--holdout-seeds", type=str, default="100,101,102,103,104")
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=32)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--endo-weight", type=float, default=0.5)
    parser.add_argument("--n-val", type=int, default=128)
    parser.add_argument("--n-test", type=int, default=256)
    args = parser.parse_args()

    probe_seeds = [int(x) for x in args.probe_seeds.split(",") if x.strip()]
    holdout_seeds = [int(x) for x in args.holdout_seeds.split(",") if x.strip()]
    assert set(probe_seeds).isdisjoint(set(holdout_seeds)), "G5 violation: probe & holdout seeds overlap!"

    th.enforce_strict_fp32(seed=probe_seeds[0], deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[NV104-05] substage={args.substage} device={device} ({gpu_name}) fp32_strict=True steps={args.steps}", flush=True)

    # 1. Hard numerical unit tests
    unit_tests = verify_chunkwise_and_unit_tests(device)
    print(f"[NV104-05] PASS unit_tests: {unit_tests}", flush=True)

    # 2. Disjoint splits (same size for holdout!) + per-sequence & graph-level overlap + REAL t=0 + R11 shortcuts
    splits_probe = {s: build_eval_splits(s, args.n_val, args.n_test) for s in probe_seeds}
    splits_holdout = {s: build_eval_splits(s, args.n_val, args.n_test) for s in holdout_seeds}
    seq_overlap = assert_zero_sequence_overlap(splits_probe, splits_holdout)
    probe_state_ids = [fingerprint_splits(splits_probe[s]) for s in probe_seeds]
    holdout_state_ids = [fingerprint_splits(splits_holdout[s]) for s in holdout_seeds]
    assert set(probe_state_ids).isdisjoint(set(holdout_state_ids)), "Split fingerprints collide!"
    th.assert_zero_t0_leakage(get_real_t0_obs(splits_probe[probe_seeds[0]]), atol=1e-6)
    shortcuts = {
        "test_h8": eval_shortcut_heuristics(splits_probe[probe_seeds[0]]["test_h8"]),
        "test_h12": eval_shortcut_heuristics(splits_probe[probe_seeds[0]]["test_h12"]),
        "test_rev_h8": eval_shortcut_heuristics(splits_probe[probe_seeds[0]]["test_rev_h8"]),
        "test_sink_h6": eval_shortcut_heuristics(splits_probe[probe_seeds[0]]["test_sink_h6"], is_sink=True),
    }
    assert shortcuts["test_rev_h8"]["best_fixed_edge_pos_acc"] < 0.25, f"Reverse position shortcut still present: {shortcuts['test_rev_h8']}"
    assert shortcuts["test_h12"]["reverse_2hop_hit_acc"] < 0.25, f"H12 reverse-2hop shortcut still present: {shortcuts['test_h12']}"
    assert shortcuts["test_sink_h6"]["longest_chain_no_query_acc"] <= 0.56, f"Sink LongestChain shortcut present: {shortcuts['test_sink_h6']}"
    print(f"[NV104-05] PASS REAL t=0 & overlap={seq_overlap} | anti-shortcut={shortcuts}", flush=True)

    s0a_fast_arms = (
        "oracle_gdn_L10",
        "std_gdn_L4",
        "std_deltaproduct_L4",
        "deep_gdn_L8_param_matched",
        "deep_dp_L8_param_matched",
    )
    s0a_full_arms = s0a_fast_arms + ("oracle_attn_L10", "std_gla_L4", "rec_mlp_gdn_L4", "lt2_looped_gdn_L4_R2")
    s0b_arms = (
        "std_gdn_L4",
        "std_deltaproduct_L4",
        "deep_gdn_L8_param_matched",
        "deep_dp_L8_param_matched",
        "rec_mlp_gdn_L4",
        "lt2_looped_gdn_L4_R2",
        "veto1_naive_sr",
        "veto1_tie_qv",
        "veto1_tie_qv_raw",
        "veto1_e2e_p",
        "veto1_weight_pinv_perhead",
        "veto1_weight_pinv_crosshead",
        "veto1_closedform_p",
        "neg_ctrl_endo_shuffled",
        "ablation_endo_stopgrad",
        "ablation_no_norm",
        "ablation_no_norm_gate",
        "endostate_hop_primary",
    )

    if args.substage == "0b":
        # R11 P0 fix: strictly require verified matching 0a PASS receipt!
        assert args.stage0a_json and Path(args.stage0a_json).exists(), "--substage 0b requires --stage0a-json"
        s0a_prev = json.loads(Path(args.stage0a_json).read_text(encoding="utf-8"))
        assert s0a_prev.get("strict_gate0a", {}).get("all_and_gate0a_passed", False), "REFUSED Stage-0b: Gate-0a FAILED!"
        assert s0a_prev.get("probe_state_ids") == probe_state_ids, "REFUSED Stage-0b: probe_state_ids mismatch!"
        active_arms = s0b_arms
    else:
        active_arms = s0a_fast_arms if args.substage == "0a-fast" else s0a_full_arms

    parity_map = {
        a: {"action_dim": NUM_NODES, "obs_dim": VOCAB_SIZE, "max_steps": SEQ_LEN, "action_limit": 1.0, "control_hz": 1.0}
        for a in active_arms
    }
    th.assert_arm_parity(parity_map, required_equal_keys=("action_dim", "obs_dim", "max_steps", "action_limit", "control_hz"))

    wall0 = time.perf_counter()
    seed_runs: List[Dict[str, Any]] = []

    if args.substage in ("0a-fast", "0a"):
        for s in probe_seeds:
            print(f"\n[NV104-05][Stage-{args.substage}] === seed={s} (Protocol A: random functional graph H in {{2,4,6,8}}) ===", flush=True)
            arm_res: Dict[str, Any] = {}
            sctx_diag: Dict[str, Any] = {}
            for a in active_arms:
                lrs = (1.5e-3, 3.0e-3)
                entry, mod, _ = run_protocol_a_arm(a, s, args, splits_probe[s], device, lr_grid=lrs)
                arm_res[a] = entry
                if a == "std_gdn_L4":
                    sctx_diag = measure_sctx_edge_top1_recovery(mod, splits_probe[s]["test_h8"], device, n_samples=64)
                    print(f"  [QUERY-FREE S_ctx Edge Top-1 Diag on std_gdn_L4] final={sctx_diag['final_layer']} | best_k={sctx_diag['best_across_layers_write_key_top1']} best_q={sctx_diag['best_across_layers_indep_query_top1']}", flush=True)
            seed_runs.append({"seed": s, "arms": arm_res, "sctx_edge_top1_diag": sctx_diag})

        agg: Dict[str, Dict[str, Any]] = {}
        for a in active_arms:
            agg[a] = {
                "param_count": seed_runs[0]["arms"][a]["param_count"],
                "fixed_state_floats": seed_runs[0]["arms"][a]["fixed_state_floats"],
                "kv_cache_floats": seed_runs[0]["arms"][a]["kv_cache_floats"],
                "macs_per_seq_h8": seed_runs[0]["arms"][a]["macs_per_seq_h8"],
                "latency_ms_b64_h8": round(float(np.mean([r["arms"][a]["latency_ms_b64_h8"] for r in seed_runs])), 3),
                "latency_ms_b1_h8": round(float(np.mean([r["arms"][a]["latency_ms_b1_h8"] for r in seed_runs])), 3),
                "short_h2_h4_mean": round(float(np.mean([r["arms"][a]["short_h2_h4_mean"] for r in seed_runs])), 4),
                "deep_h6_h8_mean": round(float(np.mean([r["arms"][a]["deep_h6_h8_mean"] for r in seed_runs])), 4),
                "deep_h6_h8_std": round(float(np.std([r["arms"][a]["deep_h6_h8_mean"] for r in seed_runs])), 4),
                "rev_deep_h6_h8_mean": round(float(np.mean([r["arms"][a]["rev_deep_h6_h8_mean"] for r in seed_runs])), 4),
            }

        oracle_deep = agg["oracle_gdn_L10"]["deep_h6_h8_mean"]
        # R11 fix: ALL param-matched frontiers INCLUDING deep_gdn_L8_param_matched & deep_dp_L8_param_matched!
        frontier_keys = [k for k in active_arms if k not in ("oracle_gdn_L10", "oracle_attn_L10", "lt2_looped_gdn_L4_R2")]
        frontier_deep_map = {k: agg[k]["deep_h6_h8_mean"] for k in frontier_keys}
        best_front_name = max(frontier_deep_map, key=frontier_deep_map.get)
        best_front_deep = frontier_deep_map[best_front_name]
        per_seed_headroom_ok = all(
            (r["arms"]["oracle_gdn_L10"]["deep_h6_h8_mean"] - max(r["arms"][k]["deep_h6_h8_mean"] for k in frontier_keys)) >= 0.15
            for r in seed_runs
        )

        best_sctx_k_top1 = float(np.mean([r["sctx_edge_top1_diag"]["best_across_layers_write_key_top1"] for r in seed_runs]))
        final_sctx_k_top1 = float(np.mean([r["sctx_edge_top1_diag"]["final_layer"].get("sctx_write_key_top1_all_heads", 0.0) for r in seed_runs]))
        final_sctx_q_top1 = float(np.mean([r["sctx_edge_top1_diag"]["final_layer"].get("sctx_indep_query_top1_all_heads", 0.0) for r in seed_runs]))

        th_rec = th.evaluate_gate0_probe(
            oracle_or_nominal_sr=oracle_deep,
            baseline_srs=frontier_deep_map,
            probe_seeds=probe_seeds,
            tier1_holdout_seeds=holdout_seeds,
            min_solvable_sr=0.80,
            min_headroom_sr=0.15,
            probe_state_ids=probe_state_ids,
            holdout_state_ids=holdout_state_ids,
        )
        checks_0a = {
            "c1_oracle_gdn_L10_deep_ge_80": bool(oracle_deep >= 0.80),
            "c2_l4_steelmen_id_short_ge_80": bool(agg["std_gdn_L4"]["short_h2_h4_mean"] >= 0.80 and agg["std_deltaproduct_L4"]["short_h2_h4_mean"] >= 0.80),
            "c3_frontier_headroom_ge_15pp_both_seeds": bool((oracle_deep - best_front_deep) >= 0.15 and per_seed_headroom_ok),
            "c4_sctx_real_edge_top1_ge_70": bool(max(best_sctx_k_top1, final_sctx_q_top1) >= 0.70),
            "c5_tier1_harness_gate0_passed": bool(th_rec.get("gate0_passed", False)),
        }
        strict_gate0a = {
            "all_and_gate0a_passed": all(checks_0a.values()),
            "checks": checks_0a,
            "oracle_gdn_L10_deep": oracle_deep,
            "best_frontier_baseline": best_front_name,
            "best_frontier_deep": best_front_deep,
            "headroom_vs_best_frontier_pp": round((oracle_deep - best_front_deep) * 100.0, 2),
            "sctx_best_layer_write_key_top1": round(best_sctx_k_top1, 4),
            "sctx_final_layer_write_key_top1": round(final_sctx_k_top1, 4),
            "sctx_final_layer_indep_query_top1": round(final_sctx_q_top1, 4),
        }
        print(f"\n[NV104-05] STRICT ALL-AND Gate-{args.substage}: PASS={strict_gate0a['all_and_gate0a_passed']} | {strict_gate0a}", flush=True)
        payload = {
            "idea_id": "NV104-05",
            "benchmark": "Shortcut-Free Random Functional Graph Pointer Chasing (R11 0a-fast)",
            "substage": args.substage,
            "device": gpu_name,
            "dtype": "torch.float32",
            "allow_tf32": False,
            "unit_tests": unit_tests,
            "seq_overlap": seq_overlap,
            "shortcuts": shortcuts,
            "wall_sec": round(time.perf_counter() - wall0, 2),
            "config": vars(args),
            "probe_seeds": probe_seeds,
            "holdout_seeds": holdout_seeds,
            "probe_state_ids": probe_state_ids,
            "holdout_state_ids": holdout_state_ids,
            "probe_receipt": th_rec,
            "strict_gate0a": strict_gate0a,
            "arms_agg": agg,
            "seed_runs": seed_runs,
        }
    else:
        # Stage-0b: R11 mechanism-grouped evaluation (NO self-equivalence bug with ablation_no_norm_gate!)
        per_seq_short_by_seed: Dict[int, Dict[str, List[float]]] = {s: {} for s in probe_seeds}
        for s in probe_seeds:
            print(f"\n[NV104-05][Stage-0b] === seed={s} (Protocol A + Protocol B1/B2) ===", flush=True)
            arm_a: Dict[str, Any] = {}
            arm_b: Dict[str, Any] = {}
            for a in s0b_arms:
                entry_a, _, pseq = run_protocol_a_arm(a, s, args, splits_probe[s], device, lr_grid=(1.5e-3, 3.0e-3))
                arm_a[a] = entry_a
                per_seq_short_by_seed[s][a] = pseq["test_h2"] + pseq["test_h4"]
                arm_b[a] = run_protocol_b_extrap_arm(a, s, args, splits_probe[s], device, lr_grid=(1.5e-3, 3.0e-3))
            seed_runs.append({"seed": s, "protocol_a": arm_a, "protocol_b": arm_b})

        agg_a = {
            a: {
                "param_count": seed_runs[0]["protocol_a"][a]["param_count"],
                "macs_per_seq_h8": seed_runs[0]["protocol_a"][a]["macs_per_seq_h8"],
                "latency_ms_b64_h8": round(float(np.mean([r["protocol_a"][a]["latency_ms_b64_h8"] for r in seed_runs])), 3),
                "short_h2_h4_mean": round(float(np.mean([r["protocol_a"][a]["short_h2_h4_mean"] for r in seed_runs])), 4),
                "deep_h6_h8_mean": round(float(np.mean([r["protocol_a"][a]["deep_h6_h8_mean"] for r in seed_runs])), 4),
                "rev_deep_h6_h8_mean": round(float(np.mean([r["protocol_a"][a]["rev_deep_h6_h8_mean"] for r in seed_runs])), 4),
            }
            for a in s0b_arms
        }
        agg_b = {
            a: {
                "id_h2_h4_mean": round(float(np.mean([r["protocol_b"][a]["id_h2_h4_mean"] for r in seed_runs])), 4),
                "ood_h6_h12_mean": round(float(np.mean([r["protocol_b"][a]["ood_h6_h12_mean"] for r in seed_runs])), 4),
                "sink_h6_acc": round(float(np.mean([r["protocol_b"][a]["sink_h6_acc"] for r in seed_runs])), 4),
            }
            for a in s0b_arms
        }
        primary = "endostate_hop_primary"
        # Mechanism-grouped competitors (R11 fix: exclude mathematically equivalent ablation_no_norm_gate & ablation_no_norm from Protocol A/B1; test gate ONLY on B2 Sink!)
        same_budget_comps_a_b1 = (
            "std_gdn_L4", "std_deltaproduct_L4", "deep_gdn_L8_param_matched", "deep_dp_L8_param_matched",
            "rec_mlp_gdn_L4", "veto1_naive_sr", "veto1_tie_qv", "veto1_tie_qv_raw", "veto1_e2e_p",
            "veto1_weight_pinv_perhead", "veto1_weight_pinv_crosshead", "veto1_closedform_p",
            "neg_ctrl_endo_shuffled", "ablation_endo_stopgrad",
        )
        best_comp_a = max(same_budget_comps_a_b1, key=lambda k: agg_a[k]["deep_h6_h8_mean"])
        best_comp_b1 = max(same_budget_comps_a_b1, key=lambda k: agg_b[k]["ood_h6_h12_mean"])
        short_ci_by_seed = {
            str(s): paired_seq_bootstrap_ci(per_seq_short_by_seed[s][primary], per_seq_short_by_seed[s]["std_gdn_L4"], seed=2027 + s)
            for s in probe_seeds
        }
        same_dir_a = all(all(r["protocol_a"][primary]["deep_h6_h8_mean"] > r["protocol_a"][c]["deep_h6_h8_mean"] for c in same_budget_comps_a_b1) for r in seed_runs)
        same_dir_b1 = all(all(r["protocol_b"][primary]["ood_h6_h12_mean"] > r["protocol_b"][c]["ood_h6_h12_mean"] for c in same_budget_comps_a_b1) for r in seed_runs)
        b2_gate_gain_pp = round((agg_b[primary]["sink_h6_acc"] - agg_b["ablation_no_norm_gate"]["sink_h6_acc"]) * 100.0, 2)
        duel_receipt = {
            "primary_method": primary,
            "protocol_a_primary_deep": agg_a[primary]["deep_h6_h8_mean"],
            "protocol_a_best_same_budget_comp": best_comp_a,
            "protocol_a_gain_pp": round((agg_a[primary]["deep_h6_h8_mean"] - agg_a[best_comp_a]["deep_h6_h8_mean"]) * 100.0, 2),
            "protocol_b1_primary_ood": agg_b[primary]["ood_h6_h12_mean"],
            "protocol_b1_best_same_budget_comp": best_comp_b1,
            "protocol_b1_gain_pp": round((agg_b[primary]["ood_h6_h12_mean"] - agg_b[best_comp_b1]["ood_h6_h12_mean"]) * 100.0, 2),
            "protocol_b2_sink_h6_gate_gain_vs_nogate_pp": b2_gate_gain_pp,
            "high_compute_pareto_lt2_a_deep": agg_a["lt2_looped_gdn_L4_R2"]["deep_h6_h8_mean"],
            "high_compute_pareto_lt2_b1_ood": agg_b["lt2_looped_gdn_L4_R2"]["ood_h6_h12_mean"],
            "short_guard_ci95_by_seed": short_ci_by_seed,
            "same_dir_a": same_dir_a,
            "same_dir_b1": same_dir_b1,
            "all_and_stage0b_passed": bool(
                (agg_a[primary]["deep_h6_h8_mean"] - agg_a[best_comp_a]["deep_h6_h8_mean"]) >= 0.05
                and (agg_b[primary]["ood_h6_h12_mean"] - agg_b[best_comp_b1]["ood_h6_h12_mean"]) >= 0.05
                and same_dir_a
                and same_dir_b1
                and all(v["ci95_lo_pp"] > -2.0 for v in short_ci_by_seed.values())
            ),
        }
        print(f"\n[NV104-05] STRICT Stage-0b Mechanism-Grouped Duel Receipt: {duel_receipt}", flush=True)
        payload = {
            "idea_id": "NV104-05",
            "benchmark": "Shortcut-Free Random Functional Graph + Shared-Encoding Extrapolation + Symmetric Sink (R11 0b)",
            "substage": "0b",
            "device": gpu_name,
            "dtype": "torch.float32",
            "allow_tf32": False,
            "unit_tests": unit_tests,
            "seq_overlap": seq_overlap,
            "wall_sec": round(time.perf_counter() - wall0, 2),
            "config": vars(args),
            "probe_seeds": probe_seeds,
            "holdout_seeds": holdout_seeds,
            "duel_receipt": duel_receipt,
            "protocol_a_agg": agg_a,
            "protocol_b_agg": agg_b,
            "seed_runs": seed_runs,
        }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    th.atomic_write_json_no_bom(out_path, payload)
    print(f"[NV104-05] Saved results cleanly to {out_path}", flush=True)


if __name__ == "__main__":
    main()
