"""NV104-04 (PoleGauge-Merge) Stage-0a / Stage-0b Strict FP32 Probe (R10 + 04:20 Steer Hardened).

Key audit remediations implemented:
  - P0-1: clone_model() preserves exact device/dtype; assert_model_device_dtype on every merged model.
  - P0-2: Unified BOS default (zero task-id side-channel), LastValue & LocalWindow shortcut diagnostics,
          0.5/0.5 balanced Joint loss, Freeze-Decay-FT falsifier, delay-sweep & clean-history counterfactuals.
  - P0-3: Full-interval H2 pole solver with PSD E12 clipping, negative cross-term unit test (a* ~ 0.94735),
          finite-horizon impulse-response comparison (free gain vs rank-1 SVD vs routed B/C).
  - P0-4: Full 4x3 cross pole-divergence matrix (Base/ExpL/ExpS/LinearAvg x cal_long/cal_short/cal_mix),
          active-channel geometric retention r_i = -E[log a_t], multi-window cumulative retention (32/64/128/160),
          exact merged-dt recalibration ensuring MergeCal(M, M) == M (< 1e-5).
  - P0-5: Honest naming (PolarResidualAvg + W0-anchored OrthoMerge), equal-budget <=9 val tuning,
          Tuned-Linear, Asymmetric-TA, global-trim TIES, all-param DARE control, lethal Veto-1 suite
          (Long-Decay Copy, Decay-Only Interp, Channel-Energy-Routing, Cal-MaxPole, RegMean-FFN-only).
  - 04:20 Steer: Full 2x2 no-route grid + SAME-ROUTING controls (Gauge+Route+LinearPole & Gauge+Route+MaxPole)
          to decouple routing weights from H2 pole gain; pre-registered PRIMARY method = polegauge_cal_linffn.
  - P0-6: Zero-retraining 13-arm bidirectional causal transplants (log_A alone vs dt_proj alone vs full decay vs B/C vs FFN/Head).
  - P0-7: Scenario B isolated to optional math_sanity_gauge_drift (OFF by default); real t=0 obs leakage check;
          per-sequence SHA-256 overlap check across val/test/cal & same-size holdout; real merged-model arm_parity.
  - P0-8: Strict all-AND Gate-0a/0b hard thresholds, per-seed sign consistency, sequence-level paired bootstrap 95% CI
          short-task guard (> -2.0 pp). NO unconditional --run-both! Default runs SelectiveDiagSSM Stage-0a only.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

from merging import (
    _solve_h2_optimal_pole,
    collect_linear_grams,
    collect_mixer_calibration_stats,
    h2_finite_horizon_ir_comparison,
    merge_asymmetric_ta,
    merge_dare_ta,
    merge_linear_avg,
    merge_orthomerge_w0,
    merge_polar_residual_avg,
    merge_polegauge,
    merge_regmean,
    merge_task_arithmetic,
    merge_ties,
    merge_veto1_channel_energy_routing,
    merge_veto1_pole_rule,
    run_bidirectional_causal_transplants,
)
from models import (
    GatedDeltaNetMixer,
    PoleGaugeSequenceModel,
    SelectiveDiagSSMMixer,
    assert_model_device_dtype,
    parallel_scalar_scan,
    serial_scalar_scan,
)
from tasks import (
    NUM_VALUES,
    VOCAB_SIZE,
    assert_zero_sequence_overlap,
    build_eval_splits,
    eval_last_value_heuristic,
    eval_local_window_heuristic,
    fingerprint_splits,
    generate_pretrain_mix_batch,
    generate_task_long_batch,
    generate_task_short_batch,
    get_real_t0_obs,
)


def harmonic_mean(a: float, b: float) -> float:
    if a + b <= 1e-12:
        return 0.0
    return float(2.0 * a * b / (a + b))


def verify_exact_unit_tests(device: torch.device) -> Dict[str, Any]:
    """Comprehensive pre-GPU hard numerical unit tests (P0-1, P0-2, P0-3, P0-4)."""
    torch.manual_seed(777)

    # 1. Parallel vs Serial scalar scan forward + backward gradient parity (non-power-of-2 & near-unit pole)
    scan_fwd_errs, scan_bwd_errs = [], []
    for L_test in (65, 192):
        a_s = torch.empty((2, L_test, 16), device=device, dtype=torch.float32).uniform_(0.95, 0.998).requires_grad_(True)
        u_s = torch.randn((2, L_test, 16), device=device, dtype=torch.float32, requires_grad=True)
        a_p = a_s.detach().clone().requires_grad_(True)
        u_p = u_s.detach().clone().requires_grad_(True)
        h_s = serial_scalar_scan(a_s, u_s)
        h_p = parallel_scalar_scan(a_p, u_p)
        scan_fwd_errs.append(float((h_s - h_p).abs().max().item()))
        w_rand = torch.randn_like(h_s)
        (h_s * w_rand).sum().backward()
        (h_p * w_rand).sum().backward()
        scan_bwd_errs.append(
            max(
                float((a_s.grad - a_p.grad).abs().max().item()),
                float((u_s.grad - u_p.grad).abs().max().item()),
            )
        )
    assert max(scan_fwd_errs) < 1e-4, f"Parallel scan forward mismatch: {scan_fwd_errs}"
    assert max(scan_bwd_errs) < 5e-4, f"Parallel scan backward mismatch: {scan_bwd_errs}"

    x_tok = torch.randint(0, VOCAB_SIZE, (4, 48), device=device)
    x_np = x_tok.cpu().numpy()

    # 2. SelectiveDiagSSM exact Pi * D gauge invariance + datafree & CALIBRATED self-merge MergeCal(M, M) == M
    m_ssm = PoleGaugeSequenceModel(VOCAB_SIZE, NUM_VALUES, backbone="selective_ssm", d_model=32, n_layers=2, n_channels=16).to(device)
    m_ssm.eval()
    m_ssm_g = m_ssm.clone_model()
    assert_model_device_dtype(m_ssm_g, m_ssm)
    m_ssm_g.eval()
    for blk in m_ssm_g.blocks:
        assert isinstance(blk.mixer, SelectiveDiagSSMMixer)
        scales = torch.exp(torch.empty(16, device=device).uniform_(-2.0, 2.0))
        perm = torch.randperm(16, device=device)
        blk.mixer.apply_gauge(scales=scales, perm=perm)
    with torch.no_grad():
        y0 = m_ssm(x_tok)
        yg = m_ssm_g(x_tok)
        ssm_gauge_err = float((y0 - yg).abs().max().item())
        m_lin = merge_linear_avg(m_ssm, m_ssm_g)
        assert_model_device_dtype(m_lin, m_ssm)
        m_pg_df, _ = merge_polegauge(m_ssm, m_ssm_g, use_gauge=True, pole_mode="h2", use_freq_routing=True, allow_perm=True)
        ssm_lin_self_err = float((y0 - m_lin(x_tok)).abs().max().item())
        ssm_pg_df_self_err = float((y0 - m_pg_df(x_tok)).abs().max().item())
        # P0-4 critical unit test: MergeCal(M, M) == M!
        st_m = collect_mixer_calibration_stats(m_ssm, x_np, device)
        m_pg_cal, _ = merge_polegauge(
            m_ssm, m_ssm, use_gauge=True, pole_mode="h2", use_freq_routing=True, allow_perm=False,
            stats_l=st_m, stats_s=st_m, cal_tokens_for_recal=x_np, device=device,
        )
        ssm_pg_cal_self_err = float((y0 - m_pg_cal(x_tok)).abs().max().item())
    assert ssm_gauge_err < 1e-5, f"SSM gauge invariance failed: {ssm_gauge_err}"
    assert ssm_pg_df_self_err < 1e-4, f"SSM PoleGauge datafree self-merge failed: {ssm_pg_df_self_err}"
    assert ssm_pg_cal_self_err < 1e-4, f"SSM MergeCal(M, M) == M failed: {ssm_pg_cal_self_err}"

    # 3. H2 optimal pole comprehensive edge-case unit tests (P0-3)
    # 3a. Negative cross-term counterexample from R10 audit: a1=0.7, a2=0.9, E1=E2=1, E12=-1 -> a* ~ 0.94735
    a_neg, _, _ = _solve_h2_optimal_pole(
        torch.tensor([0.7], device=device),
        torch.tensor([0.9], device=device),
        torch.tensor([1.0], device=device),
        torch.tensor([1.0], device=device),
        torch.tensor([-1.0], device=device),
        lam=0.5,
    )
    a_neg_val = float(a_neg.item())
    assert abs(a_neg_val - 0.94735) < 5e-3, f"H2 negative E12 global opt failed: got {a_neg_val}, expected ~0.94735"

    # 3b. Energy weighting, zero energy, near-unit pole, swap symmetry, lam=0/1, PSD clamping
    a1 = torch.tensor([0.995, 0.995, 0.999, 0.80], device=device)
    a2 = torch.tensor([0.650, 0.650, 0.500, 0.80], device=device)
    E1 = torch.tensor([1.0, 0.002, 0.0, 2.0], device=device)
    E2 = torch.tensor([1.0, 1.0, 0.0, 2.0], device=device)
    E12 = torch.tensor([0.0, 0.0, 5.0, 10.0], device=device)  # deliberately unclipped E12 to test PSD clamp!
    a_star, _, _ = _solve_h2_optimal_pole(a1, a2, E1, E2, E12, lam=0.5)
    a_swap, _, _ = _solve_h2_optimal_pole(a2, a1, E2, E1, E12, lam=0.5)
    assert float(a_star[0].item()) > 0.99, f"H2 failed to protect high-energy long pole: {a_star[0].item()}"
    assert float(a_star[1].item()) < 0.72, f"H2 failed to protect high-energy short pole: {a_star[1].item()}"
    assert torch.allclose(a_star, a_swap, atol=1e-4), f"H2 swap symmetry failed: {a_star} vs {a_swap}"
    assert abs(float(a_star[3].item()) - 0.80) < 1e-5, f"H2 identical-pole failed: {a_star[3].item()}"
    a_lam0, _, _ = _solve_h2_optimal_pole(a1[:2], a2[:2], E1[:2], E2[:2], torch.zeros(2, device=device), lam=0.0)
    a_lam1, _, _ = _solve_h2_optimal_pole(a1[:2], a2[:2], E1[:2], E2[:2], torch.zeros(2, device=device), lam=1.0)
    assert torch.allclose(a_lam0, a1[:2], atol=1e-5) and torch.allclose(a_lam1, a2[:2], atol=1e-5), "H2 lam=0/1 failed"

    # 3c. Finite-horizon impulse-response comparison: free gain vs rank-1 SVD vs routed B/C vs linear avg
    b1 = torch.randn(16, device=device)
    c1 = torch.randn(16, device=device)
    b2 = torch.randn(16, device=device)
    c2 = torch.randn(16, device=device)
    ir_cmp = h2_finite_horizon_ir_comparison(0.995, 0.65, b1, c1, b2, c2, lam=0.5, horizon=192)

    return {
        "scan_fwd_max_err": max(scan_fwd_errs),
        "scan_bwd_max_err": max(scan_bwd_errs),
        "ssm_gauge_max_abs_err": ssm_gauge_err,
        "ssm_linear_self_merge_err": round(ssm_lin_self_err, 5),
        "ssm_polegauge_df_self_merge_err": ssm_pg_df_self_err,
        "ssm_polegauge_cal_self_merge_err": ssm_pg_cal_self_err,
        "h2_neg_cross_counterexample_a_star": round(a_neg_val, 5),
        "h2_unit_caseA_long_pole": round(float(a_star[0].item()), 5),
        "h2_unit_caseB_short_pole": round(float(a_star[1].item()), 5),
        "h2_finite_horizon_ir_cmp": ir_cmp,
    }


@torch.no_grad()
def evaluate_split(
    model: PoleGaugeSequenceModel,
    data: Dict[str, np.ndarray],
    device: torch.device,
    batch_size: int = 64,
    return_per_seq: bool = False,
) -> Dict[str, Any]:
    model.eval()
    toks_np, tgts_np = data["tokens"], data["targets"]
    tot_c, tot_n, tot_loss = 0, 0, 0.0
    per_seq_accs: List[float] = []
    for s in range(0, toks_np.shape[0], batch_size):
        toks = torch.from_numpy(toks_np[s : s + batch_size]).to(device)
        tgts = torch.from_numpy(tgts_np[s : s + batch_size]).to(device)
        logits = model(toks)
        mask = tgts != -100
        if mask.any():
            lm, tm = logits[mask], tgts[mask]
            tot_loss += float(F.cross_entropy(lm, tm, reduction="sum").item())
            tot_c += int((lm.argmax(dim=-1) == tm).sum().item())
            tot_n += int(tm.numel())
        if return_per_seq:
            preds = logits.argmax(dim=-1)
            for bi in range(toks.shape[0]):
                bm = mask[bi]
                if bm.any():
                    per_seq_accs.append(float((preds[bi][bm] == tgts[bi][bm]).float().mean().item()))
    out: Dict[str, Any] = {
        "acc": float(tot_c / max(tot_n, 1)),
        "loss": float(tot_loss / max(tot_n, 1)),
        "n_queries": int(tot_n),
        "n_seqs": int(toks_np.shape[0]),
    }
    if return_per_seq:
        out["per_seq_acc"] = per_seq_accs
    return out


def paired_seq_bootstrap_ci(
    seq_acc_a: List[float],
    seq_acc_b: List[float],
    n_boot: int = 2000,
    seed: int = 2027,
) -> Dict[str, float]:
    """Sequence-level paired bootstrap 95% CI for (acc_a - acc_b) in percentage points."""
    a = np.asarray(seq_acc_a, dtype=np.float64)
    b = np.asarray(seq_acc_b, dtype=np.float64)
    assert len(a) == len(b) and len(a) > 0, "Paired bootstrap requires matching non-empty sequence arrays"
    diff = (a - b) * 100.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(boot_means, [0.025, 0.975])
    return {
        "diff_pp": round(float(diff.mean()), 3),
        "ci95_lo_pp": round(float(lo), 3),
        "ci95_hi_pp": round(float(hi), 3),
        "n_seqs": int(len(diff)),
    }


@torch.no_grad()
def evaluate_dual_task(
    model: PoleGaugeSequenceModel,
    splits: Dict[str, Dict[str, np.ndarray]],
    split_prefix: str,
    device: torch.device,
    return_per_seq: bool = False,
) -> Dict[str, Any]:
    rl = evaluate_split(model, splits[f"{split_prefix}_long"], device, return_per_seq=return_per_seq)
    rs = evaluate_split(model, splits[f"{split_prefix}_short"], device, return_per_seq=return_per_seq)
    hm = harmonic_mean(rl["acc"], rs["acc"])
    mn = 0.5 * (rl["acc"] + rs["acc"])
    out: Dict[str, Any] = {
        "acc_long": rl["acc"],
        "acc_short": rs["acc"],
        "harmonic_mean": hm,
        "arith_mean": mn,
        "loss_long": rl["loss"],
        "loss_short": rs["loss"],
    }
    if return_per_seq:
        out["_per_seq_long"] = rl["per_seq_acc"]
        out["_per_seq_short"] = rs["per_seq_acc"]
    return out


def set_decay_requires_grad(model: PoleGaugeSequenceModel, requires_grad: bool) -> None:
    """Freeze or unfreeze entire decay branch (log_A + dt_proj for SSM; alpha_proj for GDN)."""
    for blk in model.blocks:
        if isinstance(blk.mixer, SelectiveDiagSSMMixer):
            blk.mixer.log_A.requires_grad_(requires_grad)
            blk.mixer.dt_proj.weight.requires_grad_(requires_grad)
            blk.mixer.dt_proj.bias.requires_grad_(requires_grad)
        elif isinstance(blk.mixer, GatedDeltaNetMixer):
            blk.mixer.alpha_proj.weight.requires_grad_(requires_grad)
            blk.mixer.alpha_proj.bias.requires_grad_(requires_grad)


def train_model(
    model: PoleGaugeSequenceModel,
    mode: str,
    steps: int,
    batch_size: int,
    seq_len: int,
    lr: float,
    rng_seed: int,
    device: torch.device,
    unified_bos: bool = True,
    freeze_decay: bool = False,
) -> Dict[str, Any]:
    """Train model in strict FP32. P0-2 fix: Joint mode weights loss_L and loss_S strictly 0.5/0.5."""
    if freeze_decay:
        set_decay_requires_grad(model, False)
    model.train()
    decay_params = [p for _, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for _, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": 1e-2}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=lr,
    )
    warmup = max(30, steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = np.random.default_rng(rng_seed)
    t0 = time.perf_counter()
    tot_q_l, tot_q_s, tot_q_pre = 0, 0, 0

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        if mode == "joint":
            # P0-2 fix: strictly equal 0.5 * loss_L + 0.5 * loss_S regardless of query count per sequence!
            bl = generate_task_long_batch(batch_size // 2, seq_len, rng, unified_bos=unified_bos)
            bs = generate_task_short_batch(batch_size - batch_size // 2, seq_len, rng, unified_bos=unified_bos)
            tl, yl = torch.from_numpy(bl["tokens"]).to(device), torch.from_numpy(bl["targets"]).to(device)
            ts, ys = torch.from_numpy(bs["tokens"]).to(device), torch.from_numpy(bs["targets"]).to(device)
            ml, ms = yl != -100, ys != -100
            tot_q_l += int(ml.sum().item())
            tot_q_s += int(ms.sum().item())
            loss_l = F.cross_entropy(model(tl)[ml], yl[ml])
            loss_s = F.cross_entropy(model(ts)[ms], ys[ms])
            loss = 0.5 * loss_l + 0.5 * loss_s
        else:
            if mode == "pretrain":
                batch = generate_pretrain_mix_batch(batch_size, seq_len, rng, unified_bos=unified_bos)
            elif mode == "long":
                batch = generate_task_long_batch(batch_size, seq_len, rng, unified_bos=unified_bos)
            elif mode == "short":
                batch = generate_task_short_batch(batch_size, seq_len, rng, unified_bos=unified_bos)
            else:
                raise ValueError(f"Unknown train mode: {mode}")
            toks = torch.from_numpy(batch["tokens"]).to(device)
            tgts = torch.from_numpy(batch["targets"]).to(device)
            mask = tgts != -100
            nq = int(mask.sum().item())
            if mode == "long":
                tot_q_l += nq
            elif mode == "short":
                tot_q_s += nq
            else:
                tot_q_pre += nq
            loss = F.cross_entropy(model(toks)[mask], tgts[mask])

        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()

    if freeze_decay:
        set_decay_requires_grad(model, True)
    return {
        "train_sec": round(time.perf_counter() - t0, 2),
        "supervised_queries_L": tot_q_l,
        "supervised_queries_S": tot_q_s,
        "supervised_queries_pre": tot_q_pre,
    }


@torch.no_grad()
def measure_cross_pole_divergence(
    m_base: PoleGaugeSequenceModel,
    m_l: PoleGaugeSequenceModel,
    m_s: PoleGaugeSequenceModel,
    m_lin: PoleGaugeSequenceModel,
    splits: Dict[str, Dict[str, np.ndarray]],
    device: torch.device,
) -> Dict[str, Any]:
    """P0-4 complete 4x3 cross pole-divergence matrix (Base/ExpL/ExpS/LinearAvg x cal_long/cal_short/cal_mix).
    Reports geometric timescale tau_i = 1 / (-E[log a_t]), active-channel (top 80% energy) P90 timescale ratio,
    active energy share, multi-window cumulative retention (32/64/128/160), and input-shift vs weight-shift decoupling.
    """
    models_map = {"base": m_base, "expert_L": m_l, "expert_S": m_s, "linear_avg": m_lin}
    inputs_map = {
        "cal_long": splits["cal_long"]["tokens"],
        "cal_short": splits["cal_short"]["tokens"],
        "cal_mix": splits["cal_mix"]["tokens"],
    }
    raw_stats: Dict[str, Dict[str, List[Dict[str, torch.Tensor]]]] = {}
    matrix_summary: Dict[str, Dict[str, Any]] = {}

    for mname, mod in models_map.items():
        raw_stats[mname] = {}
        matrix_summary[mname] = {}
        for iname, toks in inputs_map.items():
            st = collect_mixer_calibration_stats(mod, toks, device)
            raw_stats[mname][iname] = st
            log_a = torch.cat([s["log_a_mean"] for s in st])
            r = (-log_a).clamp_min(1e-5)
            tau = 1.0 / r
            a_geom = torch.exp(log_a)
            entry: Dict[str, Any] = {
                "a_geom_mean": round(float(a_geom.mean().item()), 4),
                "a_geom_p90": round(float(torch.quantile(a_geom, 0.9).item()), 4),
                "a_geom_p10": round(float(torch.quantile(a_geom, 0.1).item()), 4),
                "tau_median": round(float(torch.median(tau).item()), 2),
                "tau_p90": round(float(torch.quantile(tau, 0.9).item()), 2),
            }
            for w in (32, 64, 128, 160):
                key = f"cum_ret_{w}"
                if key in st[0]:
                    cr = torch.cat([s[key] for s in st])
                    entry[f"cum_ret_{w}_mean"] = round(float(cr.mean().item()), 4)
                    entry[f"cum_ret_{w}_p90"] = round(float(torch.quantile(cr, 0.9).item()), 4)
            matrix_summary[mname][iname] = entry

    def _active_pair_metrics(iname: str) -> Dict[str, float]:
        st_l = raw_stats["expert_L"][iname]
        st_s = raw_stats["expert_S"][iname]
        st_lin = raw_stats["linear_avg"][iname]
        r_l = (-torch.cat([s["log_a_mean"] for s in st_l])).clamp_min(1e-5)
        r_s = (-torch.cat([s["log_a_mean"] for s in st_s])).clamp_min(1e-5)
        r_lin = (-torch.cat([s["log_a_mean"] for s in st_lin])).clamp_min(1e-5)
        tau_l, tau_s, tau_lin = 1.0 / r_l, 1.0 / r_s, 1.0 / r_lin
        ratio_all = torch.maximum(tau_l / tau_s, tau_s / tau_l)

        # Functional active channels: channels covering top 80% combined output energy (excludes dead channels!)
        en_l = torch.cat([s["channel_energy"] for s in st_l])
        en_s = torch.cat([s["channel_energy"] for s in st_s])
        en_comb = (en_l / en_l.sum().clamp_min(1e-12)) + (en_s / en_s.sum().clamp_min(1e-12))
        en_norm = en_comb / en_comb.sum().clamp_min(1e-12)
        order = torch.argsort(en_norm, descending=True)
        csum = torch.cumsum(en_norm[order], dim=0)
        n_act = max(1, int((csum <= 0.80).sum().item()) + 1)
        act_idx = order[: min(n_act, len(order))]
        ratio_act = ratio_all[act_idx]
        a_l = torch.exp(-r_l)
        a_s = torch.exp(-r_s)
        a_lin = torch.exp(-r_lin)
        # Measure LinearAvg long-retention collapse on active channels where ExpL > ExpS
        long_dom = (tau_l[act_idx] > tau_s[act_idx])
        ret160_l = torch.cat([s["cum_ret_160"] for s in st_l])[act_idx] if "cum_ret_160" in st_l[0] else torch.zeros_like(ratio_act)
        ret160_lin = torch.cat([s["cum_ret_160"] for s in st_lin])[act_idx] if "cum_ret_160" in st_lin[0] else torch.zeros_like(ratio_act)
        return {
            "active_channel_count": int(len(act_idx)),
            "total_channel_count": int(len(order)),
            "active_energy_share": round(float(en_norm[act_idx].sum().item()), 4),
            "all_tau_ratio_p90": round(float(torch.quantile(ratio_all, 0.9).item()), 3),
            "active_tau_ratio_median": round(float(torch.median(ratio_act).item()), 3),
            "active_tau_ratio_p90": round(float(torch.quantile(ratio_act, 0.9).item()), 3),
            "active_pole_abs_diff_mean": round(float((a_l[act_idx] - a_s[act_idx]).abs().mean().item()), 4),
            "linear_avg_pole_err_vs_expL": round(float((a_lin[act_idx] - a_l[act_idx]).abs().mean().item()), 4),
            "linear_avg_cum160_expL_mean": round(float(ret160_l[long_dom].mean().item()), 4) if long_dom.any() else 0.0,
            "linear_avg_cum160_merged_mean": round(float(ret160_lin[long_dom].mean().item()), 4) if long_dom.any() else 0.0,
        }

    same_input_divergence = {iname: _active_pair_metrics(iname) for iname in ("cal_mix", "cal_long", "cal_short")}
    # Input-distribution shift on SAME model (Expert L on cal_long vs cal_short)
    r_ll = (-torch.cat([s["log_a_mean"] for s in raw_stats["expert_L"]["cal_long"]])).clamp_min(1e-5)
    r_ls = (-torch.cat([s["log_a_mean"] for s in raw_stats["expert_L"]["cal_short"]])).clamp_min(1e-5)
    in_shift_ratio = torch.maximum(r_ll / r_ls, r_ls / r_ll)
    return {
        "matrix_4x3": matrix_summary,
        "same_input_divergence": same_input_divergence,
        "input_shift_same_model_expL_p90_ratio": round(float(torch.quantile(in_shift_ratio, 0.9).item()), 3),
    }


@torch.no_grad()
def measure_merged_effective_pole_deviation(
    m_merged: PoleGaugeSequenceModel,
    m_l: PoleGaugeSequenceModel,
    m_s: PoleGaugeSequenceModel,
    cal_mix_tokens: np.ndarray,
    device: torch.device,
) -> Dict[str, float]:
    """04:20 steer requirement: measure merged model's actual input-dependent effective poles &
    cumulative retention deviation on real inputs (cal_mix).
    """
    st_m = collect_mixer_calibration_stats(m_merged, cal_mix_tokens, device)
    st_l = collect_mixer_calibration_stats(m_l, cal_mix_tokens, device)
    st_s = collect_mixer_calibration_stats(m_s, cal_mix_tokens, device)
    a_m = torch.exp(torch.cat([s["log_a_mean"] for s in st_m]))
    a_l = torch.exp(torch.cat([s["log_a_mean"] for s in st_l]))
    a_s = torch.exp(torch.cat([s["log_a_mean"] for s in st_s]))
    a_static = torch.cat([blk.mixer.static_poles() for blk in m_merged.blocks])
    out = {
        "eff_a_mean": round(float(a_m.mean().item()), 4),
        "static_vs_eff_abs_diff": round(float((a_static - a_m).abs().mean().item()), 4),
        "eff_vs_expL_abs_diff": round(float((a_m - a_l).abs().mean().item()), 4),
        "eff_vs_expS_abs_diff": round(float((a_m - a_s).abs().mean().item()), 4),
    }
    if "cum_ret_160" in st_m[0]:
        cr_m = torch.cat([s["cum_ret_160"] for s in st_m])
        cr_l = torch.cat([s["cum_ret_160"] for s in st_l])
        out["cum_ret_160_p90_merged"] = round(float(torch.quantile(cr_m, 0.9).item()), 4)
        out["cum_ret_160_p90_expL"] = round(float(torch.quantile(cr_l, 0.9).item()), 4)
    return out


def _extract_real_parity_entry(model: PoleGaugeSequenceModel, seq_len: int) -> Dict[str, Any]:
    p0 = next(model.parameters())
    return {
        "action_dim": NUM_VALUES,
        "obs_dim": VOCAB_SIZE,
        "max_steps": seq_len,
        "action_limit": 1.0,
        "control_hz": 1.0,
        "d_model": model.d_model,
        "n_layers": model.n_layers,
        "param_count": model.param_count(),
        "state_floats": model.state_floats(),
        "dtype": str(p0.dtype),
        "device": str(p0.device),
    }


def _evaluate_and_record_helper(
    methods: Dict[str, Any],
    real_parity: Dict[str, Dict[str, Any]],
    per_seq_store: Dict[str, Dict[str, List[float]]],
    name: str,
    model_merged: PoleGaugeSequenceModel,
    ref_model: PoleGaugeSequenceModel,
    splits: Dict[str, Dict[str, np.ndarray]],
    seq_len: int,
    device: torch.device,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    assert_model_device_dtype(model_merged, ref_model)
    real_parity[name] = _extract_real_parity_entry(model_merged, seq_len)
    t_m0 = time.perf_counter()
    res_test = evaluate_dual_task(model_merged, splits, "test", device, return_per_seq=True)
    per_seq_store[name] = {
        "long": res_test.pop("_per_seq_long"),
        "short": res_test.pop("_per_seq_short"),
    }
    entry = dict(res_test)
    entry["eval_sec"] = round(time.perf_counter() - t_m0, 3)
    if extra:
        entry.update(extra)
    methods[name] = entry
    print(
        f"    {name:34s} | L={res_test['acc_long']*100:5.1f}%  S={res_test['acc_short']*100:5.1f}%  "
        f"HM={res_test['harmonic_mean']*100:5.1f}%  Mean={res_test['arith_mean']*100:5.1f}%",
        flush=True,
    )
    return entry


def run_stage0a_seed(
    backbone: str,
    seed: int,
    args: argparse.Namespace,
    splits: Dict[str, Dict[str, np.ndarray]],
    device: torch.device,
    ckpt_dir: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run strict Stage-0a for one seed and return (json_summary, in_memory_bundle_for_optional_0b)."""
    th.enforce_strict_fp32(seed=seed, deterministic=True)
    print(f"\n[NV104-04][Stage-0a] === Backbone={backbone} seed={seed} unified_bos={args.unified_bos} ===", flush=True)

    # Shortcut heuristics on test splits (P0-2)
    shortcuts = {
        "test_long_last_value": round(eval_last_value_heuristic(splits["test_long"]), 4),
        "test_short_last_value": round(eval_last_value_heuristic(splits["test_short"]), 4),
        "test_long_local_win8": round(eval_local_window_heuristic(splits["test_long"], window_tokens=8), 4),
        "test_short_local_win8": round(eval_local_window_heuristic(splits["test_short"], window_tokens=8), 4),
    }
    print(f"  [Shortcuts] {shortcuts}", flush=True)

    # 1. Shared base pretraining (theta_0)
    m_base = PoleGaugeSequenceModel(
        VOCAB_SIZE, NUM_VALUES, backbone=backbone,
        d_model=args.d_model, n_layers=args.n_layers,
        n_channels=args.n_channels, n_heads=args.n_heads, head_dim=args.head_dim,
    ).to(device)
    tr_pre = train_model(m_base, "pretrain", args.pretrain_steps, args.batch_size, args.seq_len, args.lr, seed * 1000 + 1, device, unified_bos=args.unified_bos)

    # 2. Natural independent fine-tuning from IDENTICAL theta_0
    m_l = m_base.clone_model()
    tr_l = train_model(m_l, "long", args.ft_steps, args.batch_size, args.seq_len, args.ft_lr, seed * 1000 + 2, device, unified_bos=args.unified_bos)

    m_s = m_base.clone_model()
    tr_s = train_model(m_s, "short", args.ft_steps, args.batch_size, args.seq_len, args.ft_lr, seed * 1000 + 3, device, unified_bos=args.unified_bos)

    # 3. Balanced 0.5/0.5 Joint Multi-Task Oracle from identical theta_0
    m_joint = m_base.clone_model()
    tr_j = train_model(m_joint, "joint", args.joint_steps, args.batch_size, args.seq_len, args.ft_lr, seed * 1000 + 4, device, unified_bos=args.unified_bos)

    # 4. P0-2 Freeze-Decay-FT falsifier: freeze entire decay branch (log_A + dt_proj) from identical theta_0
    m_l_frz = m_base.clone_model()
    tr_lf = train_model(m_l_frz, "long", args.ft_steps, args.batch_size, args.seq_len, args.ft_lr, seed * 1000 + 2, device, unified_bos=args.unified_bos, freeze_decay=True)
    m_s_frz = m_base.clone_model()
    tr_sf = train_model(m_s_frz, "short", args.ft_steps, args.batch_size, args.seq_len, args.ft_lr, seed * 1000 + 3, device, unified_bos=args.unified_bos, freeze_decay=True)

    eval_base = evaluate_dual_task(m_base, splits, "test", device)
    eval_l = evaluate_dual_task(m_l, splits, "test", device)
    eval_s = evaluate_dual_task(m_s, splits, "test", device)
    eval_joint = evaluate_dual_task(m_joint, splits, "test", device)
    eval_lf = evaluate_dual_task(m_l_frz, splits, "test", device)
    eval_sf = evaluate_dual_task(m_s_frz, splits, "test", device)
    eval_frz_lin = evaluate_dual_task(merge_linear_avg(m_l_frz, m_s_frz, lam=0.5), splits, "test", device)
    indiv_oracle_hm = harmonic_mean(eval_l["acc_long"], eval_s["acc_short"])

    print(
        f"  [Experts] Base L={eval_base['acc_long']*100:.1f}% S={eval_base['acc_short']*100:.1f}% | "
        f"ExpL L={eval_l['acc_long']*100:.1f}% S={eval_l['acc_short']*100:.1f}% | "
        f"ExpS L={eval_s['acc_long']*100:.1f}% S={eval_s['acc_short']*100:.1f}% | "
        f"Joint L={eval_joint['acc_long']*100:.1f}% S={eval_joint['acc_short']*100:.1f}% (HM={eval_joint['harmonic_mean']*100:.1f}%)",
        flush=True,
    )
    print(
        f"  [Freeze-Decay-FT] ExpL_frz L={eval_lf['acc_long']*100:.1f}% | ExpS_frz S={eval_sf['acc_short']*100:.1f}% | "
        f"LinAvg(frz) L={eval_frz_lin['acc_long']*100:.1f}% S={eval_frz_lin['acc_short']*100:.1f}% HM={eval_frz_lin['harmonic_mean']*100:.1f}%",
        flush=True,
    )

    # Save frozen expert checkpoints so Stage-0b can reuse them with ZERO retraining!
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"ckpt_{backbone}_seed{seed}.pt"
        torch.save(
            {
                "backbone": backbone,
                "seed": seed,
                "config": vars(args),
                "m_base": m_base.state_dict(),
                "m_l": m_l.state_dict(),
                "m_s": m_s.state_dict(),
                "m_joint": m_joint.state_dict(),
            },
            ckpt_path,
        )
        print(f"  [Checkpoint] Saved frozen experts to {ckpt_path}", flush=True)

    # Shared calibration stats (64 unique unlabeled seqs; record forward counts explicitly)
    grams_l = collect_linear_grams(m_l, splits["cal_long"]["tokens"], device)
    grams_s = collect_linear_grams(m_s, splits["cal_short"]["tokens"], device)
    stats_l_mix = collect_mixer_calibration_stats(m_l, splits["cal_mix"]["tokens"], device)
    stats_s_mix = collect_mixer_calibration_stats(m_s, splits["cal_mix"]["tokens"], device)

    m_lin = merge_linear_avg(m_l, m_s, lam=0.5)
    pole_div = measure_cross_pole_divergence(m_base, m_l, m_s, m_lin, splits, device)
    print(
        f"  [Cross Pole Divergence on cal_mix] active_tau_ratio_p90={pole_div['same_input_divergence']['cal_mix']['active_tau_ratio_p90']}x "
        f"(active={pole_div['same_input_divergence']['cal_mix']['active_channel_count']}/{pole_div['same_input_divergence']['cal_mix']['total_channel_count']}, "
        f"energy={pole_div['same_input_divergence']['cal_mix']['active_energy_share']*100:.1f}%) | "
        f"input_shift_same_model_p90={pole_div['input_shift_same_model_expL_p90_ratio']}x",
        flush=True,
    )

    # P0-2 Counterfactual diagnostics: Task L delay curve + Task S clean-history CF
    cf_diag: Dict[str, Any] = {"delay_curve_long": {}, "clean_history_short": {}}
    for mname, mod in (("expert_L", m_l), ("expert_S", m_s), ("linear_avg", m_lin)):
        cf_diag["delay_curve_long"][mname] = {
            dk: round(evaluate_split(mod, dv, device)["acc"], 4)
            for dk, dv in splits["cf_long_delays"].items()
        }
        acc_orig_s = evaluate_split(mod, splits["test_short"], device)["acc"]
        acc_clean_s = evaluate_split(mod, splits["cf_short_clean_hist"], device)["acc"]
        cf_diag["clean_history_short"][mname] = {
            "test_short_with_stale_hist": round(acc_orig_s, 4),
            "cf_short_clean_hist": round(acc_clean_s, 4),
            "stale_hist_interference_pp": round((acc_clean_s - acc_orig_s) * 100.0, 2),
        }
    print(f"  [Counterfactuals] {cf_diag}", flush=True)

    methods_default: Dict[str, Any] = {}
    methods_tuned: Dict[str, Any] = {}
    real_parity: Dict[str, Dict[str, Any]] = {"joint_oracle": _extract_real_parity_entry(m_joint, args.seq_len)}
    per_seq_store: Dict[str, Dict[str, List[float]]] = {}

    # --- Stage-0a Standard Baselines: (A) Default Fixed Params ---
    print("  [Stage-0a Standard Baselines — Default Fixed Params]", flush=True)
    _evaluate_and_record_helper(methods_default, real_parity, per_seq_store, "linear_avg", m_lin, m_l, splits, args.seq_len, device)
    _evaluate_and_record_helper(methods_default, real_parity, per_seq_store, "ta_default", merge_task_arithmetic(m_base, m_l, m_s, alpha=0.5), m_l, splits, args.seq_len, device)
    _evaluate_and_record_helper(methods_default, real_parity, per_seq_store, "ties_default", merge_ties(m_base, m_l, m_s, density=0.5, alpha=0.7, global_trim=True), m_l, splits, args.seq_len, device)
    _evaluate_and_record_helper(methods_default, real_parity, per_seq_store, "dare_default", merge_dare_ta(m_base, m_l, m_s, drop_p=0.5, alpha=0.7, seed=seed * 17 + 5), m_l, splits, args.seq_len, device)
    _evaluate_and_record_helper(methods_default, real_parity, per_seq_store, "polar_residual_avg", merge_polar_residual_avg(m_l, m_s, lam=0.5), m_l, splits, args.seq_len, device)
    _evaluate_and_record_helper(methods_default, real_parity, per_seq_store, "orthomerge_w0_default", merge_orthomerge_w0(m_base, m_l, m_s, alpha=0.5), m_l, splits, args.seq_len, device)
    _evaluate_and_record_helper(methods_default, real_parity, per_seq_store, "regmean_default", merge_regmean(m_l, m_s, grams_l, grams_s, gamma=0.5, lam=0.5), m_l, splits, args.seq_len, device)

    # --- Stage-0a Standard Baselines: (B) Equal-Budget <=9 Val-Tuned ---
    print("  [Stage-0a Standard Baselines — Equal-Budget <=9 Val-Tuned]", flush=True)
    methods_tuned["linear_avg"] = dict(methods_default["linear_avg"])
    methods_tuned["polar_residual_avg"] = dict(methods_default["polar_residual_avg"])

    best_tl, best_tl_v, best_tl_lam = None, -1.0, 0.5
    for lam in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        cand = merge_linear_avg(m_l, m_s, lam=lam)
        v = evaluate_dual_task(cand, splits, "val", device)["harmonic_mean"]
        if v > best_tl_v:
            best_tl, best_tl_v, best_tl_lam = cand, v, lam
    _evaluate_and_record_helper(methods_tuned, real_parity, per_seq_store, "tuned_linear", best_tl, m_l, splits, args.seq_len, device, {"selected_lam": best_tl_lam, "n_val_cfgs": 9})

    best_ta, best_ta_v, best_ta_alpha = None, -1.0, 0.5
    for alpha in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        cand = merge_task_arithmetic(m_base, m_l, m_s, alpha=alpha)
        v = evaluate_dual_task(cand, splits, "val", device)["harmonic_mean"]
        if v > best_ta_v:
            best_ta, best_ta_v, best_ta_alpha = cand, v, alpha
    _evaluate_and_record_helper(methods_tuned, real_parity, per_seq_store, "task_arithmetic", best_ta, m_l, splits, args.seq_len, device, {"selected_alpha": best_ta_alpha, "n_val_cfgs": 9})

    best_ata, best_ata_v, best_ata_cfg = None, -1.0, {}
    for al_ in (0.3, 0.6, 0.9):
        for as_ in (0.3, 0.6, 0.9):
            cand = merge_asymmetric_ta(m_base, m_l, m_s, alpha_l=al_, alpha_s=as_)
            v = evaluate_dual_task(cand, splits, "val", device)["harmonic_mean"]
            if v > best_ata_v:
                best_ata, best_ata_v, best_ata_cfg = cand, v, {"alpha_l": al_, "alpha_s": as_}
    _evaluate_and_record_helper(methods_tuned, real_parity, per_seq_store, "asymmetric_ta", best_ata, m_l, splits, args.seq_len, device, {"selected_cfg": best_ata_cfg, "n_val_cfgs": 9})

    best_ties, best_ties_v, best_ties_cfg = None, -1.0, {}
    for dens in (0.2, 0.5, 0.8):
        for alpha in (0.5, 0.7, 1.0):
            cand = merge_ties(m_base, m_l, m_s, density=dens, alpha=alpha, global_trim=True)
            v = evaluate_dual_task(cand, splits, "val", device)["harmonic_mean"]
            if v > best_ties_v:
                best_ties, best_ties_v, best_ties_cfg = cand, v, {"density": dens, "alpha": alpha, "global_trim": True}
    _evaluate_and_record_helper(methods_tuned, real_parity, per_seq_store, "ties_merging", best_ties, m_l, splits, args.seq_len, device, {"selected_cfg": best_ties_cfg, "n_val_cfgs": 9})

    best_dare, best_dare_v, best_dare_cfg = None, -1.0, {}
    for dp in (0.3, 0.5, 0.7):
        for alpha in (0.5, 0.7, 1.0):
            cand = merge_dare_ta(m_base, m_l, m_s, drop_p=dp, alpha=alpha, seed=seed * 17 + 5, include_1d=False)
            v = evaluate_dual_task(cand, splits, "val", device)["harmonic_mean"]
            if v > best_dare_v:
                best_dare, best_dare_v, best_dare_cfg = cand, v, {"drop_p": dp, "alpha": alpha, "include_1d": False}
    _evaluate_and_record_helper(methods_tuned, real_parity, per_seq_store, "dare_ta", best_dare, m_l, splits, args.seq_len, device, {"selected_cfg": best_dare_cfg, "n_val_cfgs": 9})

    best_dare_all, best_dare_all_v, best_dare_all_cfg = None, -1.0, {}
    for dp in (0.3, 0.5, 0.7):
        for alpha in (0.5, 0.7, 1.0):
            cand = merge_dare_ta(m_base, m_l, m_s, drop_p=dp, alpha=alpha, seed=seed * 17 + 5, include_1d=True)
            v = evaluate_dual_task(cand, splits, "val", device)["harmonic_mean"]
            if v > best_dare_all_v:
                best_dare_all, best_dare_all_v, best_dare_all_cfg = cand, v, {"drop_p": dp, "alpha": alpha, "include_1d": True}
    _evaluate_and_record_helper(methods_tuned, real_parity, per_seq_store, "dare_ta_allparam", best_dare_all, m_l, splits, args.seq_len, device, {"selected_cfg": best_dare_all_cfg, "n_val_cfgs": 9})

    best_om, best_om_v, best_om_alpha = None, -1.0, 0.5
    for alpha in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        cand = merge_orthomerge_w0(m_base, m_l, m_s, alpha=alpha)
        v = evaluate_dual_task(cand, splits, "val", device)["harmonic_mean"]
        if v > best_om_v:
            best_om, best_om_v, best_om_alpha = cand, v, alpha
    _evaluate_and_record_helper(methods_tuned, real_parity, per_seq_store, "orthomerge_w0", best_om, m_l, splits, args.seq_len, device, {"selected_alpha": best_om_alpha, "n_val_cfgs": 9})

    best_rm, best_rm_v, best_rm_cfg = None, -1.0, {"gamma": 0.5, "lam": 0.5}
    for gamma in (0.1, 0.5, 0.9):
        for lam in (0.3, 0.5, 0.7):
            cand = merge_regmean(m_l, m_s, grams_l, grams_s, gamma=gamma, lam=lam)
            v = evaluate_dual_task(cand, splits, "val", device)["harmonic_mean"]
            if v > best_rm_v:
                best_rm, best_rm_v, best_rm_cfg = cand, v, {"gamma": gamma, "lam": lam}
    _evaluate_and_record_helper(methods_tuned, real_parity, per_seq_store, "regmean", best_rm, m_l, splits, args.seq_len, device, {"selected_cfg": best_rm_cfg, "n_val_cfgs": 9, "cal_seqs": args.n_cal})

    # --- Stage-0a P0-6 Zero-Retraining Bidirectional Causal Transplants ---
    print("  [Stage-0a P0-6 Bidirectional Causal Transplants]", flush=True)
    transplants_models = run_bidirectional_causal_transplants(m_l, m_s, m_lin)
    transplants_res: Dict[str, Any] = {}
    for tname, tmod in transplants_models.items():
        _evaluate_and_record_helper(transplants_res, real_parity, per_seq_store, tname, tmod, m_l, splits, args.seq_len, device)

    # Verify real arm parity across every actually constructed model!
    th.assert_arm_parity(
        real_parity,
        required_equal_keys=("action_dim", "obs_dim", "max_steps", "action_limit", "control_hz", "d_model", "n_layers", "param_count", "state_floats", "dtype", "device"),
    )

    # Compute causal recovery fraction for Stage-0a Gate
    gap_l = max(eval_l["acc_long"] - methods_default["linear_avg"]["acc_long"], 1e-6)
    rec_full_decay = transplants_res["lin_plus_expL_full_decay"]["acc_long"] - methods_default["linear_avg"]["acc_long"]
    rec_logA_only = transplants_res["lin_plus_expL_logA_only"]["acc_long"] - methods_default["linear_avg"]["acc_long"]
    rec_dt_only = transplants_res["lin_plus_expL_dt_only"]["acc_long"] - methods_default["linear_avg"]["acc_long"]
    rec_bc = transplants_res["lin_plus_expL_BC"]["acc_long"] - methods_default["linear_avg"]["acc_long"]
    rec_ffn = transplants_res["lin_plus_expL_ffn_head"]["acc_long"] - methods_default["linear_avg"]["acc_long"]
    drop_expL_with_lin_decay = eval_l["acc_long"] - transplants_res["expL_plus_lin_full_decay"]["acc_long"]
    drop_expL_with_lin_logA = eval_l["acc_long"] - transplants_res["expL_plus_lin_logA_only"]["acc_long"]

    causal_summary = {
        "linear_avg_gap_long_pp": round(gap_l * 100.0, 2),
        "lin_plus_expL_full_decay_gain_pp": round(rec_full_decay * 100.0, 2),
        "lin_plus_expL_full_decay_explained_frac": round(float(rec_full_decay / gap_l), 4),
        "lin_plus_expL_logA_only_gain_pp": round(rec_logA_only * 100.0, 2),
        "lin_plus_expL_dt_only_gain_pp": round(rec_dt_only * 100.0, 2),
        "lin_plus_expL_BC_gain_pp": round(rec_bc * 100.0, 2),
        "lin_plus_expL_ffn_head_gain_pp": round(rec_ffn * 100.0, 2),
        "expL_plus_lin_full_decay_drop_pp": round(drop_expL_with_lin_decay * 100.0, 2),
        "expL_plus_lin_logA_only_drop_pp": round(drop_expL_with_lin_logA * 100.0, 2),
    }
    print(f"  [Causal Summary] {causal_summary}", flush=True)

    seed_summary = {
        "backbone": backbone,
        "seed": seed,
        "param_count": m_base.param_count(),
        "state_floats": m_base.state_floats(),
        "shortcuts": shortcuts,
        "train_meta": {"pretrain": tr_pre, "ft_long": tr_l, "ft_short": tr_s, "joint": tr_j, "ft_long_frz": tr_lf, "ft_short_frz": tr_sf},
        "oracles": {
            "base": eval_base,
            "expert_long": eval_l,
            "expert_short": eval_s,
            "individual_oracle_hm": indiv_oracle_hm,
            "joint_multitask_oracle": eval_joint,
            "freeze_decay_ft_long": eval_lf,
            "freeze_decay_ft_short": eval_sf,
            "freeze_decay_ft_linear_avg": eval_frz_lin,
        },
        "cross_pole_divergence": pole_div,
        "counterfactual_diagnostics": cf_diag,
        "methods_default": methods_default,
        "methods_std_tuned": methods_tuned,
        "causal_transplants": transplants_res,
        "causal_summary": causal_summary,
        "real_arm_parity_count": len(real_parity),
    }
    bundle = {
        "m_base": m_base,
        "m_l": m_l,
        "m_s": m_s,
        "m_joint": m_joint,
        "m_lin": m_lin,
        "best_ta": best_ta,
        "best_rm_gamma": best_rm_cfg["gamma"],
        "grams_l": grams_l,
        "grams_s": grams_s,
        "stats_l_mix": stats_l_mix,
        "stats_s_mix": stats_s_mix,
        "real_parity": real_parity,
        "per_seq_store": per_seq_store,
    }
    return seed_summary, bundle


def run_stage0b_seed(
    backbone: str,
    seed: int,
    args: argparse.Namespace,
    splits: Dict[str, Dict[str, np.ndarray]],
    bundle: Dict[str, Any],
    best_std_name: str,
    device: torch.device,
) -> Dict[str, Any]:
    """Run Stage-0b (Veto-1 + 2x2 no-route + Same-Routing Controls + PoleGauge + Seq Bootstrap CI)
    reusing frozen experts from Stage-0a with ZERO retraining!
    """
    print(f"\n[NV104-04][Stage-0b] === Backbone={backbone} seed={seed} (reusing frozen experts) ===", flush=True)
    m_base = bundle["m_base"]
    m_l = bundle["m_l"]
    m_s = bundle["m_s"]
    m_lin = bundle["m_lin"]
    best_ta = bundle["best_ta"]
    best_rm_gamma = bundle["best_rm_gamma"]
    grams_l = bundle["grams_l"]
    grams_s = bundle["grams_s"]
    stats_l_mix = bundle["stats_l_mix"]
    stats_s_mix = bundle["stats_s_mix"]
    real_parity = bundle["real_parity"]
    per_seq_store = bundle["per_seq_store"]
    cal_mix = splits["cal_mix"]["tokens"]

    methods_0b: Dict[str, Any] = {}

    def _rec(name: str, mod: PoleGaugeSequenceModel, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return _evaluate_and_record_helper(methods_0b, real_parity, per_seq_store, name, mod, m_l, splits, args.seq_len, device, extra)

    # 1. Lethal Veto-1 Suite (P0-5)
    print("  [Stage-0b Lethal Veto-1 Suite]", flush=True)
    _rec("veto1_freeze_decay", merge_veto1_pole_rule(m_base, m_l, m_s, "freeze_decay"))
    _rec("veto1_max_pole", merge_veto1_pole_rule(m_base, m_l, m_s, "max_pole"))
    _rec("veto1_ta_freeze_decay", merge_veto1_pole_rule(m_base, m_l, m_s, "freeze_decay", base_merged=best_ta))
    _rec("veto1_ta_max_pole", merge_veto1_pole_rule(m_base, m_l, m_s, "max_pole", base_merged=best_ta))
    _rec("veto1_long_decay_copy", merge_veto1_pole_rule(m_base, m_l, m_s, "long_decay_copy"))
    best_doi, best_doi_v, best_doi_lam = None, -1.0, 0.5
    for dlam in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        cand = merge_veto1_pole_rule(m_base, m_l, m_s, "decay_only_interp", decay_lam=dlam)
        v = evaluate_dual_task(cand, splits, "val", device)["harmonic_mean"]
        if v > best_doi_v:
            best_doi, best_doi_v, best_doi_lam = cand, v, dlam
    _rec("veto1_decay_only_interp", best_doi, {"selected_decay_lam": best_doi_lam, "n_val_cfgs": 9})
    _rec("veto1_log_pole_avg", merge_veto1_pole_rule(m_base, m_l, m_s, "log_pole_avg"))
    _rec("veto1_timeconst_arith_avg", merge_veto1_pole_rule(m_base, m_l, m_s, "timeconst_arith_avg"))
    _rec("veto1_channel_energy_routing", merge_veto1_channel_energy_routing(m_l, m_s, stats_l_mix, stats_s_mix))
    _rec("veto1_cal_max_pole", merge_veto1_pole_rule(m_base, m_l, m_s, "cal_max_pole", stats_l=stats_l_mix, stats_s=stats_s_mix, cal_tokens_for_recal=cal_mix, device=device))
    _rec("veto1_cal_timeconst_arith_avg", merge_veto1_pole_rule(m_base, m_l, m_s, "cal_timeconst_arith_avg", stats_l=stats_l_mix, stats_s=stats_s_mix, cal_tokens_for_recal=cal_mix, device=device))

    # RegMean-FFN-only isolation controls (P0-5)
    m_rm_ffn = merge_regmean(m_l, m_s, grams_l, grams_s, gamma=best_rm_gamma, lam=0.5, ffn_only=True)
    _rec("regmean_ffn_linear_mixer", m_rm_ffn)
    _rec("regmean_ffn_max_pole", merge_veto1_pole_rule(m_base, m_l, m_s, "max_pole", base_merged=m_rm_ffn))

    # Gauge + simple pole controls (P0-5)
    m_gmp, _ = merge_polegauge(m_l, m_s, use_gauge=True, pole_mode="max_pole", use_freq_routing=False, allow_perm=False)
    _rec("veto1_gauge_max_pole", m_gmp)
    m_gtc, _ = merge_polegauge(m_l, m_s, use_gauge=True, pole_mode="timeconst_avg", use_freq_routing=False, allow_perm=False)
    _rec("veto1_gauge_timeconst_avg", m_gtc)

    # 2. Frozen 2x2 No-Route Grid (04:20 steer)
    print("  [Stage-0b 2x2 No-Route Ablation Grid]", flush=True)
    m_go, d_go = merge_polegauge(m_l, m_s, use_gauge=True, pole_mode="linear", use_freq_routing=False, allow_perm=False)
    _rec("ablation_gauge_only", m_go, {"diag": d_go})
    m_h2o, d_h2o = merge_polegauge(m_l, m_s, use_gauge=False, pole_mode="h2", use_freq_routing=False, allow_perm=False)
    _rec("ablation_h2_pole_only", m_h2o, {"diag": d_h2o})
    m_gh2, d_gh2 = merge_polegauge(m_l, m_s, use_gauge=True, pole_mode="h2", use_freq_routing=False, allow_perm=False)
    _rec("ablation_gauge_plus_h2_noroute", m_gh2, {"diag": d_gh2})
    m_cal_gh2, d_cal_gh2 = merge_polegauge(
        m_l, m_s, use_gauge=True, pole_mode="h2", use_freq_routing=False, allow_perm=False,
        stats_l=stats_l_mix, stats_s=stats_s_mix, cal_tokens_for_recal=cal_mix, device=device,
    )
    _rec("ablation_cal_gauge_plus_h2_noroute", m_cal_gh2, {"diag": d_cal_gh2})

    # 3. 04:20 MANDATORY Same-Routing Controls (decoupling routing from H2 poles!)
    print("  [Stage-0b Same-Routing Causal Attribution Controls (04:20 Steer)]", flush=True)
    m_gr_lin, _ = merge_polegauge(m_l, m_s, use_gauge=True, pole_mode="linear", use_freq_routing=True, allow_perm=False)
    _rec("ablation_gauge_route_linear_pole", m_gr_lin)
    m_gr_max, _ = merge_polegauge(m_l, m_s, use_gauge=True, pole_mode="max_pole", use_freq_routing=True, allow_perm=False)
    _rec("ablation_gauge_route_max_pole", m_gr_max)
    m_cgr_lin, _ = merge_polegauge(
        m_l, m_s, use_gauge=True, pole_mode="linear", use_freq_routing=True, allow_perm=False,
        stats_l=stats_l_mix, stats_s=stats_s_mix, cal_tokens_for_recal=cal_mix, device=device,
    )
    _rec("ablation_cal_gauge_route_linear_pole", m_cgr_lin)
    m_cgr_max, _ = merge_polegauge(
        m_l, m_s, use_gauge=True, pole_mode="max_pole", use_freq_routing=True, allow_perm=False,
        stats_l=stats_l_mix, stats_s=stats_s_mix, cal_tokens_for_recal=cal_mix, device=device,
    )
    _rec("ablation_cal_gauge_route_max_pole", m_cgr_max)
    m_h2r_ng, _ = merge_polegauge(
        m_l, m_s, use_gauge=False, pole_mode="h2", use_freq_routing=True, allow_perm=False,
        stats_l=stats_l_mix, stats_s=stats_s_mix, cal_tokens_for_recal=cal_mix, device=device,
    )
    _rec("ablation_cal_h2_route_nogauge", m_h2r_ng)

    # 4. Pre-registered PRIMARY method (polegauge_cal_linffn) + Auxiliary variants
    print("  [Stage-0b PoleGauge-Merge (PRIMARY = polegauge_cal_linffn)]", flush=True)
    m_pg_df, d_pg_df = merge_polegauge(m_l, m_s, use_gauge=True, pole_mode="h2", use_freq_routing=True, allow_perm=False)
    _rec("polegauge_datafree", m_pg_df, {"diag": d_pg_df, "eff_pole_dev": measure_merged_effective_pole_deviation(m_pg_df, m_l, m_s, cal_mix, device)})

    m_pg_cl, d_pg_cl = merge_polegauge(
        m_l, m_s, use_gauge=True, pole_mode="h2", use_freq_routing=True, allow_perm=False,
        stats_l=stats_l_mix, stats_s=stats_s_mix, cal_tokens_for_recal=cal_mix, device=device, regmean_ffn_grams=None,
    )
    _rec("polegauge_cal_linffn", m_pg_cl, {"diag": d_pg_cl, "eff_pole_dev": measure_merged_effective_pole_deviation(m_pg_cl, m_l, m_s, cal_mix, device)})

    m_pg_cr, d_pg_cr = merge_polegauge(
        m_l, m_s, use_gauge=True, pole_mode="h2", use_freq_routing=True, allow_perm=False,
        stats_l=stats_l_mix, stats_s=stats_s_mix, cal_tokens_for_recal=cal_mix, device=device,
        regmean_ffn_grams=(grams_l, grams_s, best_rm_gamma),
    )
    _rec("polegauge_cal_regffn", m_pg_cr, {"diag": d_pg_cr, "eff_pole_dev": measure_merged_effective_pole_deviation(m_pg_cr, m_l, m_s, cal_mix, device)})

    th.assert_arm_parity(
        real_parity,
        required_equal_keys=("action_dim", "obs_dim", "max_steps", "action_limit", "control_hz", "d_model", "n_layers", "param_count", "state_floats", "dtype", "device"),
    )

    # Sequence-level paired bootstrap 95% CI on short-task guard (vs best_std_name)
    short_ci_vs_best_std = paired_seq_bootstrap_ci(
        per_seq_store["polegauge_cal_linffn"]["short"],
        per_seq_store[best_std_name]["short"],
        seed=seed * 101 + 7,
    )
    short_ci_df_vs_best_std = paired_seq_bootstrap_ci(
        per_seq_store["polegauge_datafree"]["short"],
        per_seq_store[best_std_name]["short"],
        seed=seed * 101 + 9,
    )

    # Optional isolated math sanity check (Scenario B — NEVER enters main metrics!)
    math_sanity: Dict[str, Any] = {}
    if args.run_math_sanity:
        torch.manual_seed(seed * 997 + 123)
        m_s_drifted = m_s.clone_model()
        for blk in m_s_drifted.blocks:
            if isinstance(blk.mixer, SelectiveDiagSSMMixer):
                scales = torch.exp(torch.empty(blk.mixer.n_channels, device=device).uniform_(-1.5, 1.5))
                perm = torch.randperm(blk.mixer.n_channels, device=device)
                blk.mixer.apply_gauge(scales=scales, perm=perm)
        ev_s_orig = evaluate_dual_task(m_s, splits, "test", device)
        ev_s_drift = evaluate_dual_task(m_s_drifted, splits, "test", device)
        assert abs(ev_s_drift["acc_short"] - ev_s_orig["acc_short"]) < 1e-4, "Gauge drift altered Expert S!"
        sb_lin = evaluate_dual_task(merge_linear_avg(m_l, m_s_drifted), splits, "test", device)
        m_sb_pg, _ = merge_polegauge(m_l, m_s_drifted, use_gauge=True, pole_mode="h2", use_freq_routing=True, allow_perm=True)
        sb_pg = evaluate_dual_task(m_sb_pg, splits, "test", device)
        math_sanity = {
            "note": "ISOLATED MATH SANITY POSITIVE CONTROL ONLY — excluded from main natural-merging conclusions",
            "linear_avg_hm": sb_lin["harmonic_mean"],
            "polegauge_datafree_hm": sb_pg["harmonic_mean"],
        }

    return {
        "methods_0b": methods_0b,
        "short_guard_ci_primary_vs_best_std": short_ci_vs_best_std,
        "short_guard_ci_datafree_vs_best_std": short_ci_df_vs_best_std,
        "math_sanity_gauge_drift": math_sanity,
        "per_seq_short_primary": per_seq_store["polegauge_cal_linffn"]["short"],
        "per_seq_short_best_std": per_seq_store[best_std_name]["short"],
    }


def evaluate_strict_gate0a(
    runs_0a: List[Dict[str, Any]],
    agg_std: Dict[str, Dict[str, float]],
    probe_seeds: List[int],
    holdout_seeds: List[int],
    probe_state_ids: List[str],
    holdout_state_ids: List[str],
) -> Dict[str, Any]:
    """P0-8 + 04:20 steer strict ALL-AND Gate-0a decision (no loose auto-PASS!)."""
    exp_l_accs = [r["oracles"]["expert_long"]["acc_long"] for r in runs_0a]
    exp_s_accs = [r["oracles"]["expert_short"]["acc_short"] for r in runs_0a]
    joint_l_accs = [r["oracles"]["joint_multitask_oracle"]["acc_long"] for r in runs_0a]
    joint_s_accs = [r["oracles"]["joint_multitask_oracle"]["acc_short"] for r in runs_0a]
    joint_hms = [r["oracles"]["joint_multitask_oracle"]["harmonic_mean"] for r in runs_0a]
    indiv_hms = [r["oracles"]["individual_oracle_hm"] for r in runs_0a]

    joint_hm_mean = float(np.mean(joint_hms))
    indiv_hm_mean = float(np.mean(indiv_hms))
    std_hms = {k: v["harmonic_mean"] for k, v in agg_std.items()}
    best_std_name = max(std_hms, key=std_hms.get)
    best_std_hm = std_hms[best_std_name]

    tau_ratios_mix = [r["cross_pole_divergence"]["same_input_divergence"]["cal_mix"]["active_tau_ratio_p90"] for r in runs_0a]
    causal_gain_pps = [r["causal_summary"]["lin_plus_expL_full_decay_gain_pp"] for r in runs_0a]
    causal_exp_fracs = [r["causal_summary"]["lin_plus_expL_full_decay_explained_frac"] for r in runs_0a]
    frz_l_ratio = float(np.mean([r["oracles"]["freeze_decay_ft_long"]["acc_long"] / max(r["oracles"]["expert_long"]["acc_long"], 1e-6) for r in runs_0a]))
    frz_s_ratio = float(np.mean([r["oracles"]["freeze_decay_ft_short"]["acc_short"] / max(r["oracles"]["expert_short"]["acc_short"], 1e-6) for r in runs_0a]))

    # Standard tier1_harness probe receipt
    th_rec = th.evaluate_gate0_probe(
        oracle_or_nominal_sr=joint_hm_mean,
        baseline_srs=std_hms,
        probe_seeds=probe_seeds,
        tier1_holdout_seeds=holdout_seeds,
        min_solvable_sr=0.65,
        min_headroom_sr=0.15,
        probe_state_ids=probe_state_ids,
        holdout_state_ids=holdout_state_ids,
    )

    checks = {
        "c1_experts_solvable_ge_75": bool(min(exp_l_accs) >= 0.75 and min(exp_s_accs) >= 0.75),
        "c2_joint_capacity_ge_60_60_hm65": bool(
            float(np.mean(joint_l_accs)) >= 0.60
            and float(np.mean(joint_s_accs)) >= 0.60
            and joint_hm_mean >= 0.65
        ),
        "c3_std_headroom_ge_15pp": bool((joint_hm_mean - best_std_hm) >= 0.15),
        "c4_active_pole_div_p90_ge_2x": bool(float(np.mean(tau_ratios_mix)) >= 2.0),
        "c5_causal_decay_recovery_ge_5pp_and_30pct": bool(
            float(np.mean(causal_gain_pps)) >= 5.0 and float(np.mean(causal_exp_fracs)) >= 0.30
        ),
        "c6_tier1_harness_gate0_passed": bool(th_rec.get("gate0_passed", False)),
    }
    all_pass = all(checks.values())
    return {
        "all_and_gate0a_passed": all_pass,
        "checks": checks,
        "individual_oracle_hm_mean": round(indiv_hm_mean, 4),
        "joint_oracle_hm_mean": round(joint_hm_mean, 4),
        "best_std_baseline": best_std_name,
        "best_std_hm": round(best_std_hm, 4),
        "headroom_vs_best_std_pp": round((joint_hm_mean - best_std_hm) * 100.0, 2),
        "active_tau_ratio_p90_cal_mix_mean": round(float(np.mean(tau_ratios_mix)), 3),
        "causal_full_decay_gain_pp_mean": round(float(np.mean(causal_gain_pps)), 2),
        "causal_full_decay_explained_frac_mean": round(float(np.mean(causal_exp_fracs)), 4),
        "freeze_decay_ft_retention_ratio_L": round(frz_l_ratio, 4),
        "freeze_decay_ft_retention_ratio_S": round(frz_s_ratio, 4),
        "tier1_harness_receipt": th_rec,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="NV104-04 PoleGauge-Merge Stage-0 Probe (R10 + 04:20 Hardened)")
    parser.add_argument("--substage", choices=("0a", "0b"), default="0a")
    parser.add_argument(
        "--conditional-0b",
        action="store_true",
        help="ONLY run Stage-0b reusing in-memory experts if ALL-AND Gate-0a checks pass (strict hard-abort on fail; NO unconditional run-both!)",
    )
    parser.add_argument("--ckpt-dir", type=str, default="", help="Directory to save (0a) or load (0b) frozen expert checkpoints")
    parser.add_argument("--stage0a-json", type=str, default="", help="Required when --substage 0b to verify Gate-0a passed")
    parser.add_argument("--run-math-sanity", action="store_true", help="Isolated Scenario B math sanity positive control (OFF by default)")
    parser.add_argument("--backbones", type=str, default="selective_ssm")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--probe-seeds", type=str, default="0,1")
    parser.add_argument("--holdout-seeds", type=str, default="100,101,102,103,104")
    parser.add_argument("--explicit-task-tag", action="store_true", help="Use explicit TOK_TASK_L/S instead of unified BOS (control mode)")
    parser.add_argument("--seq-len", type=int, default=192)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--n-channels", type=int, default=64)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=16)
    parser.add_argument("--pretrain-steps", type=int, default=600)
    parser.add_argument("--ft-steps", type=int, default=800)
    parser.add_argument("--joint-steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--ft-lr", type=float, default=2e-3)
    parser.add_argument("--n-val", type=int, default=128)
    parser.add_argument("--n-test", type=int, default=256)
    parser.add_argument("--n-cal", type=int, default=64)
    args = parser.parse_args()
    args.unified_bos = not args.explicit_task_tag

    probe_seeds = [int(x) for x in args.probe_seeds.split(",") if x.strip()]
    holdout_seeds = [int(x) for x in args.holdout_seeds.split(",") if x.strip()]
    backbones = [x.strip() for x in args.backbones.split(",") if x.strip()]
    assert set(probe_seeds).isdisjoint(set(holdout_seeds)), "G5 violation: probe & holdout seeds overlap!"

    th.enforce_strict_fp32(seed=probe_seeds[0], deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(
        f"[NV104-04] substage={args.substage} conditional_0b={args.conditional_0b} backbones={backbones} "
        f"unified_bos={args.unified_bos} device={device} ({gpu_name}) fp32_strict=True",
        flush=True,
    )

    # 1. Comprehensive hard numerical unit tests (P0-1, P0-2, P0-3, P0-4)
    unit_tests = verify_exact_unit_tests(device)
    print(f"[NV104-04] PASS unit_tests: {unit_tests}", flush=True)

    # 2. Disjoint splits (SAME size for holdout!) + per-sequence SHA-256 overlap check + REAL t=0 leakage check
    splits_probe = {
        s: build_eval_splits(s, args.seq_len, args.n_val, args.n_test, args.n_cal, unified_bos=args.unified_bos)
        for s in probe_seeds
    }
    splits_holdout = {
        s: build_eval_splits(s, args.seq_len, args.n_val, args.n_test, args.n_cal, unified_bos=args.unified_bos)
        for s in holdout_seeds
    }
    seq_overlap_stats = assert_zero_sequence_overlap(splits_probe, splits_holdout)
    probe_state_ids = [fingerprint_splits(splits_probe[s]) for s in probe_seeds]
    holdout_state_ids = [fingerprint_splits(splits_holdout[s]) for s in holdout_seeds]
    assert set(probe_state_ids).isdisjoint(set(holdout_state_ids)), "Split fingerprints collide!"
    if args.unified_bos:
        th.assert_zero_t0_leakage(get_real_t0_obs(splits_probe[probe_seeds[0]]), atol=1e-6)
        print(f"[NV104-04] PASS REAL assert_zero_t0_leakage & zero seq overlap: {seq_overlap_stats}", flush=True)
    else:
        print(f"[NV104-04] Explicit task-tag control mode (t=0 token intentionally encodes task) | overlap: {seq_overlap_stats}", flush=True)

    wall0 = time.perf_counter()
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else None
    by_backbone: Dict[str, Any] = {}
    strict_gate0a_by_bb: Dict[str, Any] = {}
    duel_receipts_by_bb: Dict[str, Any] = {}

    if args.substage == "0b":
        # Standalone Stage-0b strictly requires verified passed Stage-0a JSON + saved expert checkpoints
        assert args.stage0a_json and Path(args.stage0a_json).exists(), "--substage 0b requires --stage0a-json"
        assert ckpt_dir is not None and ckpt_dir.exists(), "--substage 0b requires existing --ckpt-dir from Stage-0a"
        s0a_data = json.loads(Path(args.stage0a_json).read_text(encoding="utf-8"))
        for bb in backbones:
            g0a = s0a_data["strict_gate0a_by_backbone"][bb]
            assert g0a["all_and_gate0a_passed"], f"REFUSED Stage-0b: Stage-0a Gate FAILED for {bb}: {g0a['checks']}"
            best_std_name = g0a["best_std_baseline"]
            s0b_runs: List[Dict[str, Any]] = []
            for s in probe_seeds:
                ck = torch.load(ckpt_dir / f"ckpt_{bb}_seed{s}.pt", map_location=device)
                def _load_m(sd):
                    m = PoleGaugeSequenceModel(
                        VOCAB_SIZE, NUM_VALUES, backbone=bb,
                        d_model=args.d_model, n_layers=args.n_layers,
                        n_channels=args.n_channels, n_heads=args.n_heads, head_dim=args.head_dim,
                    ).to(device)
                    m.load_state_dict(sd)
                    return m
                m_base, m_l, m_s, m_joint = _load_m(ck["m_base"]), _load_m(ck["m_l"]), _load_m(ck["m_s"]), _load_m(ck["m_joint"])
                m_lin = merge_linear_avg(m_l, m_s, lam=0.5)
                grams_l = collect_linear_grams(m_l, splits_probe[s]["cal_long"]["tokens"], device)
                grams_s = collect_linear_grams(m_s, splits_probe[s]["cal_short"]["tokens"], device)
                stats_l_mix = collect_mixer_calibration_stats(m_l, splits_probe[s]["cal_mix"]["tokens"], device)
                stats_s_mix = collect_mixer_calibration_stats(m_s, splits_probe[s]["cal_mix"]["tokens"], device)
                # Rebuild best_std_name & best_ta on val for exact paired seq bootstrap
                s0a_seed = [r for r in s0a_data["by_backbone"][bb]["seed_runs"] if r["seed"] == s][0]
                ta_a = s0a_seed["methods_std_tuned"]["task_arithmetic"]["selected_alpha"]
                rm_g = s0a_seed["methods_std_tuned"]["regmean"]["selected_cfg"]["gamma"]
                best_ta = merge_task_arithmetic(m_base, m_l, m_s, alpha=ta_a)
                # Reconstruct best_std model for sequence-level paired bootstrap
                if best_std_name == "linear_avg":
                    m_best_std = m_lin
                elif best_std_name == "tuned_linear":
                    m_best_std = merge_linear_avg(m_l, m_s, lam=s0a_seed["methods_std_tuned"]["tuned_linear"]["selected_lam"])
                elif best_std_name == "task_arithmetic":
                    m_best_std = best_ta
                elif best_std_name == "asymmetric_ta":
                    cfg = s0a_seed["methods_std_tuned"]["asymmetric_ta"]["selected_cfg"]
                    m_best_std = merge_asymmetric_ta(m_base, m_l, m_s, alpha_l=cfg["alpha_l"], alpha_s=cfg["alpha_s"])
                elif best_std_name == "ties_merging":
                    cfg = s0a_seed["methods_std_tuned"]["ties_merging"]["selected_cfg"]
                    m_best_std = merge_ties(m_base, m_l, m_s, density=cfg["density"], alpha=cfg["alpha"], global_trim=True)
                elif best_std_name == "dare_ta":
                    cfg = s0a_seed["methods_std_tuned"]["dare_ta"]["selected_cfg"]
                    m_best_std = merge_dare_ta(m_base, m_l, m_s, drop_p=cfg["drop_p"], alpha=cfg["alpha"], seed=s * 17 + 5, include_1d=False)
                elif best_std_name == "dare_ta_allparam":
                    cfg = s0a_seed["methods_std_tuned"]["dare_ta_allparam"]["selected_cfg"]
                    m_best_std = merge_dare_ta(m_base, m_l, m_s, drop_p=cfg["drop_p"], alpha=cfg["alpha"], seed=s * 17 + 5, include_1d=True)
                elif best_std_name == "polar_residual_avg":
                    m_best_std = merge_polar_residual_avg(m_l, m_s, lam=0.5)
                elif best_std_name == "orthomerge_w0":
                    m_best_std = merge_orthomerge_w0(m_base, m_l, m_s, alpha=s0a_seed["methods_std_tuned"]["orthomerge_w0"]["selected_alpha"])
                elif best_std_name == "regmean":
                    cfg = s0a_seed["methods_std_tuned"]["regmean"]["selected_cfg"]
                    m_best_std = merge_regmean(m_l, m_s, grams_l, grams_s, gamma=cfg["gamma"], lam=cfg["lam"])
                else:
                    raise ValueError(f"Unsupported best_std_name: {best_std_name}")
                ev_bs = evaluate_dual_task(m_best_std, splits_probe[s], "test", device, return_per_seq=True)
                bundle = {
                    "m_base": m_base, "m_l": m_l, "m_s": m_s, "m_joint": m_joint, "m_lin": m_lin,
                    "best_ta": best_ta, "best_rm_gamma": rm_g,
                    "grams_l": grams_l, "grams_s": grams_s, "stats_l_mix": stats_l_mix, "stats_s_mix": stats_s_mix,
                    "real_parity": {"joint_oracle": _extract_real_parity_entry(m_joint, args.seq_len)},
                    "per_seq_store": {best_std_name: {"long": ev_bs["_per_seq_long"], "short": ev_bs["_per_seq_short"]}},
                }
                s0b_runs.append(run_stage0b_seed(bb, s, args, splits_probe[s], bundle, best_std_name, device))
            strict_gate0a_by_bb[bb] = g0a
            duel_receipts_by_bb[bb] = _aggregate_stage0b(s0a_data["by_backbone"][bb]["seed_runs"], s0b_runs, g0a)
            by_backbone[bb] = {"stage0b_seed_runs": s0b_runs, "duel_receipt": duel_receipts_by_bb[bb]}
    else:
        for bb in backbones:
            runs_0a: List[Dict[str, Any]] = []
            bundles: List[Dict[str, Any]] = []
            for s in probe_seeds:
                r0a, bdl = run_stage0a_seed(bb, s, args, splits_probe[s], device, ckpt_dir=ckpt_dir)
                runs_0a.append(r0a)
                bundles.append(bdl)

            # Aggregate default and equal-budget tuned standard baselines
            def _agg_dict(key_name: str) -> Dict[str, Dict[str, float]]:
                names = list(runs_0a[0][key_name].keys())
                out_d: Dict[str, Dict[str, float]] = {}
                for mn in names:
                    out_d[mn] = {
                        "acc_long_mean": float(np.mean([r[key_name][mn]["acc_long"] for r in runs_0a])),
                        "acc_short_mean": float(np.mean([r[key_name][mn]["acc_short"] for r in runs_0a])),
                        "harmonic_mean": float(np.mean([r[key_name][mn]["harmonic_mean"] for r in runs_0a])),
                        "harmonic_std": float(np.std([r[key_name][mn]["harmonic_mean"] for r in runs_0a])),
                        "arith_mean": float(np.mean([r[key_name][mn]["arith_mean"] for r in runs_0a])),
                    }
                return out_d

            agg_def = _agg_dict("methods_default")
            agg_std = _agg_dict("methods_std_tuned")
            agg_trans = _agg_dict("causal_transplants")

            g0a = evaluate_strict_gate0a(runs_0a, agg_std, probe_seeds, holdout_seeds, probe_state_ids, holdout_state_ids)
            strict_gate0a_by_bb[bb] = g0a
            print(f"\n[NV104-04][{bb}] STRICT ALL-AND Gate-0a: PASS={g0a['all_and_gate0a_passed']} | checks={g0a['checks']}", flush=True)

            s0b_runs: List[Dict[str, Any]] = []
            if args.conditional_0b:
                if g0a["all_and_gate0a_passed"]:
                    print(f"[NV104-04][{bb}] Gate-0a ALL-AND PASSED -> reusing in-memory experts for Stage-0b!", flush=True)
                    best_std_name = g0a["best_std_baseline"]
                    for s, bdl in zip(probe_seeds, bundles):
                        s0b_runs.append(run_stage0b_seed(bb, s, args, splits_probe[s], bdl, best_std_name, device))
                    duel_receipts_by_bb[bb] = _aggregate_stage0b(runs_0a, s0b_runs, g0a)
                    print(f"[NV104-04][{bb}] STRICT Stage-0b Duel Receipt: {duel_receipts_by_bb[bb]}", flush=True)
                else:
                    print(f"[NV104-04][{bb}] HARD-ABORT before Stage-0b: Gate-0a FAILED! Saving honest Stage-0a receipt.", flush=True)

            by_backbone[bb] = {
                "methods_default_agg": agg_def,
                "methods_std_tuned_agg": agg_std,
                "causal_transplants_agg": agg_trans,
                "seed_runs": runs_0a,
                "stage0b_seed_runs": s0b_runs,
            }

    primary_bb = backbones[0]
    payload = {
        "idea_id": "NV104-04",
        "benchmark": "Cross-Timescale Selective Diagonal SSM Merging (Long Delayed Recall + High-Freq Local Overwrite)",
        "primary_method_preregistered": "polegauge_cal_linffn",
        "substage": f"{args.substage}+cond0b" if args.conditional_0b else args.substage,
        "unified_bos": args.unified_bos,
        "device": gpu_name,
        "dtype": "torch.float32",
        "allow_tf32": False,
        "unit_tests": unit_tests,
        "seq_overlap_stats": seq_overlap_stats,
        "wall_sec": round(time.perf_counter() - wall0, 2),
        "config": vars(args),
        "probe_seeds": probe_seeds,
        "holdout_seeds": holdout_seeds,
        "probe_state_ids": probe_state_ids,
        "holdout_state_ids": holdout_state_ids,
        "probe_receipt": strict_gate0a_by_bb[primary_bb]["tier1_harness_receipt"],
        "strict_gate0a_by_backbone": strict_gate0a_by_bb,
        "duel_receipts_by_backbone": duel_receipts_by_bb,
        "by_backbone": by_backbone,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    th.atomic_write_json_no_bom(out_path, payload)
    print(f"[NV104-04] Saved results cleanly to {out_path}", flush=True)


def _aggregate_stage0b(
    runs_0a: List[Dict[str, Any]],
    runs_0b: List[Dict[str, Any]],
    g0a: Dict[str, Any],
) -> Dict[str, Any]:
    """Strict Stage-0b ALL-AND duel receipt for pre-registered PRIMARY method polegauge_cal_linffn."""
    m_names = list(runs_0b[0]["methods_0b"].keys())
    agg_0b: Dict[str, Dict[str, float]] = {}
    for mn in m_names:
        agg_0b[mn] = {
            "acc_long_mean": float(np.mean([r["methods_0b"][mn]["acc_long"] for r in runs_0b])),
            "acc_short_mean": float(np.mean([r["methods_0b"][mn]["acc_short"] for r in runs_0b])),
            "harmonic_mean": float(np.mean([r["methods_0b"][mn]["harmonic_mean"] for r in runs_0b])),
            "harmonic_std": float(np.std([r["methods_0b"][mn]["harmonic_mean"] for r in runs_0b])),
            "arith_mean": float(np.mean([r["methods_0b"][mn]["arith_mean"] for r in runs_0b])),
        }

    primary_name = "polegauge_cal_linffn"
    primary_hm = agg_0b[primary_name]["harmonic_mean"]
    best_std_name = g0a["best_std_baseline"]
    best_std_hm = g0a["best_std_hm"]

    veto_keys = [k for k in m_names if k.startswith("veto1_") or k.startswith("regmean_ffn_")]
    abl_keys = [k for k in m_names if k.startswith("ablation_")]
    same_route_keys = [k for k in m_names if "route_" in k and k.startswith("ablation_")]

    best_veto_name = max(veto_keys, key=lambda k: agg_0b[k]["harmonic_mean"])
    best_veto_hm = agg_0b[best_veto_name]["harmonic_mean"]
    best_abl_name = max(abl_keys, key=lambda k: agg_0b[k]["harmonic_mean"])
    best_abl_hm = agg_0b[best_abl_name]["harmonic_mean"]
    best_sr_name = max(same_route_keys, key=lambda k: agg_0b[k]["harmonic_mean"])
    best_sr_hm = agg_0b[best_sr_name]["harmonic_mean"]

    # Per-seed directional consistency check (every probe seed must beat best_std, best_veto, best_abl, best_same_route)
    per_seed_pos_std = all(
        r0b["methods_0b"][primary_name]["harmonic_mean"] > r0a["methods_std_tuned"][best_std_name]["harmonic_mean"]
        for r0a, r0b in zip(runs_0a, runs_0b)
    )
    per_seed_pos_veto = all(
        r0b["methods_0b"][primary_name]["harmonic_mean"] > r0b["methods_0b"][best_veto_name]["harmonic_mean"]
        for r0b in runs_0b
    )
    per_seed_pos_abl = all(
        r0b["methods_0b"][primary_name]["harmonic_mean"] > r0b["methods_0b"][best_abl_name]["harmonic_mean"]
        for r0b in runs_0b
    )
    per_seed_pos_sr = all(
        r0b["methods_0b"][primary_name]["harmonic_mean"] > r0b["methods_0b"][best_sr_name]["harmonic_mean"]
        for r0b in runs_0b
    )

    # Pooled sequence-level paired bootstrap 95% CI across all probe seeds for short-task guard (> -2.0 pp)
    pooled_p = [x for r in runs_0b for x in r["per_seq_short_primary"]]
    pooled_b = [x for r in runs_0b for x in r["per_seq_short_best_std"]]
    short_guard_ci = paired_seq_bootstrap_ci(pooled_p, pooled_b, n_boot=2000, seed=2027)

    checks_0b = {
        "gate0a_all_and_passed": bool(g0a["all_and_gate0a_passed"]),
        "beat_best_std_ge_5pp": bool((primary_hm - best_std_hm) >= 0.05),
        "beat_best_veto1_ge_5pp": bool((primary_hm - best_veto_hm) >= 0.05),
        "beat_best_ablation_ge_5pp": bool((primary_hm - best_abl_hm) >= 0.05),
        "beat_best_same_routing_ge_5pp": bool((primary_hm - best_sr_hm) >= 0.05),
        "all_probe_seeds_same_direction": bool(per_seed_pos_std and per_seed_pos_veto and per_seed_pos_abl and per_seed_pos_sr),
        "short_task_guard_ci95_lo_gt_minus2pp": bool(short_guard_ci["ci95_lo_pp"] > -2.0),
    }
    return {
        "primary_method": primary_name,
        "all_and_stage0b_passed": all(checks_0b.values()),
        "checks_0b": checks_0b,
        "primary_hm": round(primary_hm, 4),
        "auxiliary_datafree_hm": round(agg_0b["polegauge_datafree"]["harmonic_mean"], 4),
        "auxiliary_cal_regffn_hm": round(agg_0b["polegauge_cal_regffn"]["harmonic_mean"], 4),
        "best_std_baseline": best_std_name,
        "best_std_hm": round(best_std_hm, 4),
        "gain_vs_best_std_pp": round((primary_hm - best_std_hm) * 100.0, 2),
        "best_veto1": best_veto_name,
        "best_veto1_hm": round(best_veto_hm, 4),
        "gain_vs_best_veto1_pp": round((primary_hm - best_veto_hm) * 100.0, 2),
        "best_ablation": best_abl_name,
        "best_ablation_hm": round(best_abl_hm, 4),
        "gain_vs_best_ablation_pp": round((primary_hm - best_abl_hm) * 100.0, 2),
        "best_same_routing": best_sr_name,
        "best_same_routing_hm": round(best_sr_hm, 4),
        "gain_vs_best_same_routing_pp": round((primary_hm - best_sr_hm) * 100.0, 2),
        "short_guard_ci95_pooled": short_guard_ci,
        "methods_0b_agg": agg_0b,
    }


if __name__ == "__main__":
    main()
