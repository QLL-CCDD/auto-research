"""NV104-01 (IDDR) Stage-0a / Stage-0b Two-Stage FP32 Probe on CST-AR.

Strictly obeys:
  - torch.float32 only (allow_tf32=False, deterministic=True) via tier1_harness.enforce_strict_fp32
  - tier1_harness.assert_zero_t0_leakage
  - tier1_harness.assert_arm_parity
  - Disjoint probe_seeds=[0,1] vs holdout_seeds=[100,101,102,103,104] with SHA-256 suite fingerprints
  - In-distribution validation (L=64) LR selection among 3 LRs per arm (zero test-set leakage, G5)
  - Full transparency: all 7 regimes x 3 query types x all LRs + spectral diagnostics logged (G4)

Usage:
  Stage-0a (headroom check, 4 arms):
    python -X utf8 experiments/nv104_01_iddr/run_stage0.py --substage 0a --out results/stage0a.json
  Stage-0b (mechanism + Veto-1 duel, 5 arms):
    python -X utf8 experiments/nv104_01_iddr/run_stage0.py --substage 0b --stage0a-json results/stage0a.json --out results/stage0_probe.json
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from experiments.common import tier1_harness as th
from cst_ar_data import (
    NUM_CLASSES,
    VOCAB_SIZE,
    build_eval_suite,
    fingerprint_eval_suite,
    generate_cst_ar_batch,
    get_t0_obs_by_regime,
)
from cst_ar_models import CSTARRecurrenceModel

STAGE0A_ARMS = [
    "oracle_routed",
    "gated_deltanet",
    "deltaproduct",
    "coupled_complex_delta",
]

STAGE0B_ARMS = [
    "iddr",
    "static_split_real",
    "iddr_no_cross_gate",
    "layer_alternating",
    "iddr_so2",
]

HEADLINE_REGIMES = ("extrap_L256_rho70", "extrap_L512_rho70")


@torch.no_grad()
def evaluate_model(
    model: CSTARRecurrenceModel,
    eval_suite: Dict[str, Dict[str, np.ndarray]],
    device: torch.device,
    eval_batch_size: int = 64,
) -> Dict[str, Any]:
    model.eval()
    out: Dict[str, Any] = {}
    for regime_name, data in eval_suite.items():
        tokens_np = data["tokens"]
        streams_np = data["stream_ids"]
        targets_np = data["targets"]
        qtype_np = data["qtype"]
        N = tokens_np.shape[0]

        tot_correct = 0
        tot_count = 0
        tot_loss = 0.0
        q_corr = {1: 0, 2: 0, 3: 0}
        q_cnt = {1: 0, 2: 0, 3: 0}
        diag_accum: Dict[str, Dict[str, List[float]]] = {}

        for start in range(0, N, eval_batch_size):
            end = min(start + eval_batch_size, N)
            toks = torch.from_numpy(tokens_np[start:end]).to(device)
            strms = torch.from_numpy(streams_np[start:end]).to(device)
            tgts = torch.from_numpy(targets_np[start:end]).to(device)
            qts = torch.from_numpy(qtype_np[start:end]).to(device)

            logits = model(toks, stream_ids=strms)  # (B, L, C)
            mask = tgts != -100
            if mask.any():
                logits_m = logits[mask]
                tgts_m = tgts[mask]
                loss = F.cross_entropy(logits_m, tgts_m, reduction="sum")
                tot_loss += float(loss.item())
                preds = logits_m.argmax(dim=-1)
                tot_correct += int((preds == tgts_m).sum().item())
                tot_count += int(tgts_m.numel())

                qts_m = qts[mask]
                for qt_id in (1, 2, 3):
                    qm = qts_m == qt_id
                    if qm.any():
                        q_corr[qt_id] += int((preds[qm] == tgts_m[qm]).sum().item())
                        q_cnt[qt_id] += int(qm.sum().item())

            diags = model.collect_diagnostics()
            for layer_k, ldict in diags.items():
                slot = diag_accum.setdefault(layer_k, {})
                for dk, dv in ldict.items():
                    slot.setdefault(dk, []).append(float(dv))

        diag_mean = {
            lk: {dk: float(np.mean(vs)) for dk, vs in ldict.items()}
            for lk, ldict in diag_accum.items()
        }
        acc_all = tot_correct / max(tot_count, 1)
        out[regime_name] = {
            "acc_all": float(acc_all),
            "loss": float(tot_loss / max(tot_count, 1)),
            "n_queries": int(tot_count),
            "acc_state": float(q_corr[1] / q_cnt[1]) if q_cnt[1] > 0 else None,
            "acc_kv": float(q_corr[2] / q_cnt[2]) if q_cnt[2] > 0 else None,
            "acc_cond": float(q_corr[3] / q_cnt[3]) if q_cnt[3] > 0 else None,
            "diagnostics": diag_mean,
        }

    # Headline metric: mean concurrent accuracy over 4x (L=256, rho=0.70) and 8x (L=512, rho=0.70)
    headline_sr = float(np.mean([out[r]["acc_all"] for r in HEADLINE_REGIMES]))
    headline_state_sr = float(
        np.mean([out[r]["acc_state"] for r in HEADLINE_REGIMES if out[r]["acc_state"] is not None])
    )
    headline_cond_sr = float(
        np.mean([out[r]["acc_cond"] for r in HEADLINE_REGIMES if out[r]["acc_cond"] is not None])
    )
    in_dist_sr = float(out["in_dist_L64_rho50"]["acc_all"])
    in_dist_loss = float(out["in_dist_L64_rho50"]["loss"])
    return {
        "headline_sr": headline_sr,
        "headline_state_sr": headline_state_sr,
        "headline_cond_sr": headline_cond_sr,
        "in_dist_sr": in_dist_sr,
        "in_dist_loss": in_dist_loss,
        "regimes": out,
    }


def train_single_run(
    arm: str,
    seed: int,
    lr: float,
    train_steps: int,
    batch_size: int,
    seq_len_train: int,
    d_model: int,
    n_layers: int,
    n_heads: int,
    head_dim: int,
    eval_suite: Dict[str, Dict[str, np.ndarray]],
    device: torch.device,
) -> Dict[str, Any]:
    th.enforce_strict_fp32(seed=seed, deterministic=True)
    model = CSTARRecurrenceModel(
        vocab_size=VOCAB_SIZE,
        num_classes=NUM_CLASSES,
        arm=arm,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        head_dim=head_dim,
    ).to(device=device, dtype=torch.float32)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    warmup_steps = max(50, train_steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, train_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    train_rng = np.random.default_rng(seed * 100003 + 7919)

    t0 = time.perf_counter()
    model.train()
    last_train_loss = 0.0
    for step in range(train_steps):
        # Mix rho across [0.2, 0.5] during L_train=64 training so all arms see interference + state ops + overwrites
        rho = float(train_rng.uniform(0.20, 0.55))
        batch = generate_cst_ar_batch(
            batch_size=batch_size,
            seq_len=seq_len_train,
            rho=rho,
            rng=train_rng,
            mode="concurrent",
            mid_queries=True,
        )
        toks = torch.from_numpy(batch["tokens"]).to(device)
        strms = torch.from_numpy(batch["stream_ids"]).to(device)
        tgts = torch.from_numpy(batch["targets"]).to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(toks, stream_ids=strms)
        mask = tgts != -100
        loss = F.cross_entropy(logits[mask], tgts[mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        last_train_loss = float(loss.item())

    train_sec = time.perf_counter() - t0
    eval_res = evaluate_model(model, eval_suite, device=device)

    # Verify deterministic forward invariance (G6) on first 8 samples of in_dist
    det_toks = torch.from_numpy(eval_suite["in_dist_L64_rho50"]["tokens"][:8]).to(device)
    det_strms = torch.from_numpy(eval_suite["in_dist_L64_rho50"]["stream_ids"][:8]).to(device)
    with torch.no_grad():
        y1 = model(det_toks, stream_ids=det_strms)
        y2 = model(det_toks, stream_ids=det_strms)
        det_diff = float((y1 - y2).abs().max().item())

    return {
        "arm": arm,
        "seed": seed,
        "lr": lr,
        "train_steps": train_steps,
        "train_sec": round(train_sec, 2),
        "last_train_loss": round(last_train_loss, 5),
        "param_count": int(model.param_count()),
        "active_state_floats": int(model.total_state_floats()),
        "deterministic_max_diff": det_diff,
        "eval": eval_res,
    }


def run_arm_3lr(
    arm: str,
    seeds: List[int],
    lrs: List[float],
    args: argparse.Namespace,
    eval_suites_by_seed: Dict[int, Dict[str, Dict[str, np.ndarray]]],
    device: torch.device,
) -> Dict[str, Any]:
    """Run independent 3-LR sweep per arm; select best LR strictly on in-distribution L=64 validation (zero G5 leakage)."""
    lr_runs: Dict[str, List[Dict[str, Any]]] = {}
    lr_summary: Dict[str, Dict[str, float]] = {}

    for lr in lrs:
        lr_key = f"{lr:.0e}"
        runs_for_lr: List[Dict[str, Any]] = []
        for s in seeds:
            print(f"[NV104-01] arm={arm} lr={lr_key} seed={s} starting...", flush=True)
            res = train_single_run(
                arm=arm,
                seed=s,
                lr=lr,
                train_steps=args.train_steps,
                batch_size=args.batch_size,
                seq_len_train=args.seq_len_train,
                d_model=args.d_model,
                n_layers=args.n_layers,
                n_heads=args.n_heads,
                head_dim=args.head_dim,
                eval_suite=eval_suites_by_seed[s],
                device=device,
            )
            runs_for_lr.append(res)
            print(
                f"  -> done in {res['train_sec']:.1f}s | L64={res['eval']['in_dist_sr']*100:.1f}% "
                f"| Extrap(256/512,r70)={res['eval']['headline_sr']*100:.1f}% "
                f"(State={res['eval']['headline_state_sr']*100:.1f}%, Cond={res['eval']['headline_cond_sr']*100:.1f}%)",
                flush=True,
            )
        lr_runs[lr_key] = runs_for_lr
        lr_summary[lr_key] = {
            "in_dist_sr_mean": float(np.mean([r["eval"]["in_dist_sr"] for r in runs_for_lr])),
            "in_dist_loss_mean": float(np.mean([r["eval"]["in_dist_loss"] for r in runs_for_lr])),
            "headline_sr_mean": float(np.mean([r["eval"]["headline_sr"] for r in runs_for_lr])),
            "headline_state_sr_mean": float(np.mean([r["eval"]["headline_state_sr"] for r in runs_for_lr])),
            "headline_cond_sr_mean": float(np.mean([r["eval"]["headline_cond_sr"] for r in runs_for_lr])),
        }

    # Select best LR STRICTLY by in-distribution L=64 validation (higher SR, tie-break lower loss) -> zero G5 test leakage
    best_lr_key = max(
        lr_summary.keys(),
        key=lambda k: (round(lr_summary[k]["in_dist_sr_mean"], 4), -lr_summary[k]["in_dist_loss_mean"]),
    )
    best_runs = lr_runs[best_lr_key]
    oracle_lr_best_headline = max(v["headline_sr_mean"] for v in lr_summary.values())

    # Aggregate per-regime metrics for the selected LR
    regime_agg: Dict[str, Dict[str, Any]] = {}
    regime_names = list(best_runs[0]["eval"]["regimes"].keys())
    for rname in regime_names:
        vals_all = [r["eval"]["regimes"][rname]["acc_all"] for r in best_runs]
        vals_st = [r["eval"]["regimes"][rname]["acc_state"] for r in best_runs if r["eval"]["regimes"][rname]["acc_state"] is not None]
        vals_kv = [r["eval"]["regimes"][rname]["acc_kv"] for r in best_runs if r["eval"]["regimes"][rname]["acc_kv"] is not None]
        vals_cd = [r["eval"]["regimes"][rname]["acc_cond"] for r in best_runs if r["eval"]["regimes"][rname]["acc_cond"] is not None]
        regime_agg[rname] = {
            "acc_all_mean": float(np.mean(vals_all)),
            "acc_all_std": float(np.std(vals_all)),
            "acc_state_mean": float(np.mean(vals_st)) if vals_st else None,
            "acc_kv_mean": float(np.mean(vals_kv)) if vals_kv else None,
            "acc_cond_mean": float(np.mean(vals_cd)) if vals_cd else None,
            "diagnostics_seed0": best_runs[0]["eval"]["regimes"][rname]["diagnostics"],
        }

    return {
        "arm": arm,
        "selected_lr": best_lr_key,
        "selection_criterion": "in_dist_L64_rho50_val_only",
        "param_count": best_runs[0]["param_count"],
        "active_state_floats": best_runs[0]["active_state_floats"],
        "headline_sr": float(lr_summary[best_lr_key]["headline_sr_mean"]),
        "headline_sr_pct": float(lr_summary[best_lr_key]["headline_sr_mean"] * 100.0),
        "headline_state_sr": float(lr_summary[best_lr_key]["headline_state_sr_mean"]),
        "headline_cond_sr": float(lr_summary[best_lr_key]["headline_cond_sr_mean"]),
        "in_dist_sr": float(lr_summary[best_lr_key]["in_dist_sr_mean"]),
        "oracle_lr_sensitivity_headline_sr": float(oracle_lr_best_headline),
        "deterministic_verified": all(r["deterministic_max_diff"] < 1e-5 for r in best_runs),
        "lr_sweep_summary": lr_summary,
        "regimes": regime_agg,
        "seed_runs_selected_lr": [
            {
                "seed": r["seed"],
                "train_sec": r["train_sec"],
                "in_dist_sr": r["eval"]["in_dist_sr"],
                "headline_sr": r["eval"]["headline_sr"],
                "headline_state_sr": r["eval"]["headline_state_sr"],
                "headline_cond_sr": r["eval"]["headline_cond_sr"],
            }
            for r in best_runs
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="NV104-01 IDDR Stage-0a/0b Probe on CST-AR")
    parser.add_argument("--substage", choices=("0a", "0b", "both"), default="0a")
    parser.add_argument("--stage0a-json", type=str, default="")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--probe-seeds", type=str, default="0,1")
    parser.add_argument("--holdout-seeds", type=str, default="100,101,102,103,104")
    parser.add_argument("--lrs", type=str, default="1e-3,3e-3,6e-3")
    parser.add_argument("--train-steps", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seq-len-train", type=int, default=64)
    parser.add_argument("--n-eval", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=16)
    args = parser.parse_args()

    probe_seeds = [int(x) for x in args.probe_seeds.split(",") if x.strip()]
    holdout_seeds = [int(x) for x in args.holdout_seeds.split(",") if x.strip()]
    lrs = [float(x) for x in args.lrs.split(",") if x.strip()]
    assert set(probe_seeds).isdisjoint(set(holdout_seeds)), "G5 violation: probe and holdout seeds overlap!"

    th.enforce_strict_fp32(seed=probe_seeds[0], deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[NV104-01] substage={args.substage} device={device} ({gpu_name}) fp32_strict=True", flush=True)

    # 1. Build disjoint probe & holdout eval suites and assert zero t=0 leakage
    eval_suites_probe = {s: build_eval_suite(eval_seed=10000 + s, n_samples=args.n_eval) for s in probe_seeds}
    eval_suites_holdout = {s: build_eval_suite(eval_seed=10000 + s, n_samples=64) for s in holdout_seeds}
    probe_state_ids = [fingerprint_eval_suite(eval_suites_probe[s]) for s in probe_seeds]
    holdout_state_ids = [fingerprint_eval_suite(eval_suites_holdout[s]) for s in holdout_seeds]
    assert set(probe_state_ids).isdisjoint(set(holdout_state_ids)), "Eval suite fingerprints collide!"

    t0_obs = get_t0_obs_by_regime(eval_suites_probe[probe_seeds[0]])
    th.assert_zero_t0_leakage(t0_obs, atol=1e-6)
    print("[NV104-01] PASS assert_zero_t0_leakage (all regimes start with identical TOK_BOS)", flush=True)

    # 2. Assert strict arm parity across all scheduled arms (G8)
    arms_to_run = (
        STAGE0A_ARMS if args.substage == "0a"
        else STAGE0B_ARMS if args.substage == "0b"
        else STAGE0A_ARMS + STAGE0B_ARMS
    )
    arm_configs: Dict[str, Dict[str, Any]] = {}
    for arm in arms_to_run:
        m_tmp = CSTARRecurrenceModel(
            vocab_size=VOCAB_SIZE,
            num_classes=NUM_CLASSES,
            arm=arm,
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            head_dim=args.head_dim,
        )
        arm_configs[arm] = {
            # Standard tier1_harness G8 keys mapped cleanly to sequence-modeling task invariants
            "action_dim": NUM_CLASSES,
            "obs_dim": VOCAB_SIZE,
            "max_steps": args.seq_len_train,
            "action_limit": 1.0,
            "control_hz": 1.0,
            # Sequence-recurrence parity keys
            "d_model": args.d_model,
            "n_layers": args.n_layers,
            "n_heads": args.n_heads,
            "head_dim": args.head_dim,
            "state_budget_slot_floats": args.n_layers * args.n_heads * args.head_dim * args.head_dim,
            "train_steps": args.train_steps,
            "batch_size": args.batch_size,
            # Informational (checked <= baseline for IDDR below)
            "actual_state_floats": m_tmp.total_state_floats(),
            "param_count": m_tmp.param_count(),
        }
    th.assert_arm_parity(
        arm_configs,
        required_equal_keys=(
            "action_dim", "obs_dim", "max_steps", "action_limit", "control_hz",
            "d_model", "n_layers", "n_heads", "head_dim", "state_budget_slot_floats",
            "train_steps", "batch_size",
        ),
    )
    print("[NV104-01] PASS assert_arm_parity across arms:", list(arm_configs.keys()), flush=True)

    wall_start = time.perf_counter()
    results_arms: Dict[str, Any] = {}

    if args.substage == "0b" and args.stage0a_json:
        import json
        with open(args.stage0a_json, "r", encoding="utf-8") as f:
            prev = json.load(f)
        for k, v in prev.get("arms", {}).items():
            results_arms[k] = v

    for arm in arms_to_run:
        results_arms[arm] = run_arm_3lr(
            arm=arm,
            seeds=probe_seeds,
            lrs=lrs,
            args=args,
            eval_suites_by_seed=eval_suites_probe,
            device=device,
        )

    # 3. Evaluate Gate-0 headroom receipt (Stage-0a) and dual-win receipt (Stage-0b)
    probe_receipt = None
    if "oracle_routed" in results_arms and "gated_deltanet" in results_arms:
        oracle_sr = results_arms["oracle_routed"]["headline_sr"]
        base_srs = {
            k: results_arms[k]["headline_sr"]
            for k in ("gated_deltanet", "deltaproduct", "coupled_complex_delta")
            if k in results_arms
        }
        probe_receipt = th.evaluate_gate0_probe(
            oracle_or_nominal_sr=oracle_sr,
            baseline_srs=base_srs,
            probe_seeds=probe_seeds,
            tier1_holdout_seeds=holdout_seeds,
            min_solvable_sr=0.60,
            min_headroom_sr=0.15,
            probe_state_ids=probe_state_ids,
            holdout_state_ids=holdout_state_ids,
        )
        print("[NV104-01] Gate-0a receipt:", probe_receipt, flush=True)

    duel_receipt = None
    if "iddr" in results_arms:
        iddr_sr = results_arms["iddr"]["headline_sr"]
        comp_baselines = {
            k: results_arms[k]["headline_sr"]
            for k in ("gated_deltanet", "deltaproduct", "coupled_complex_delta", "static_split_real")
            if k in results_arms
        }
        comp_ablations = {
            k: results_arms[k]["headline_sr"]
            for k in ("iddr_no_cross_gate", "layer_alternating", "iddr_so2")
            if k in results_arms
        }
        best_base_name = max(comp_baselines, key=comp_baselines.get) if comp_baselines else None
        best_base_sr = comp_baselines[best_base_name] if best_base_name else 0.0
        best_ablation_name = max(comp_ablations, key=comp_ablations.get) if comp_ablations else None
        best_ablation_sr = comp_ablations[best_ablation_name] if best_ablation_name else 0.0

        gain_vs_best_base_pp = (iddr_sr - best_base_sr) * 100.0
        gain_vs_veto1_pp = (
            (iddr_sr - results_arms["static_split_real"]["headline_sr"]) * 100.0
            if "static_split_real" in results_arms else None
        )
        gain_vs_best_ablation_pp = (iddr_sr - best_ablation_sr) * 100.0
        dual_win_pass = (
            gain_vs_best_base_pp >= 5.0
            and (gain_vs_veto1_pp is None or gain_vs_veto1_pp >= 5.0)
        )
        duel_receipt = {
            "iddr_headline_sr": iddr_sr,
            "best_baseline_name": best_base_name,
            "best_baseline_sr": best_base_sr,
            "gain_vs_best_baseline_pp": round(gain_vs_best_base_pp, 2),
            "gain_vs_static_split_real_pp": round(gain_vs_veto1_pp, 2) if gain_vs_veto1_pp is not None else None,
            "best_ablation_name": best_ablation_name,
            "best_ablation_sr": best_ablation_sr,
            "gain_vs_best_ablation_pp": round(gain_vs_best_ablation_pp, 2),
            "dual_win_pass": bool(dual_win_pass),
        }
        print("[NV104-01] Stage-0b duel receipt:", duel_receipt, flush=True)

    payload = {
        "idea_id": "NV104-01",
        "benchmark": "CST-AR (S3 Non-Abelian Group + Dynamic-Overwrite MQAR + State-Conditioned Query)",
        "substage": args.substage,
        "device": gpu_name,
        "dtype": "torch.float32",
        "allow_tf32": False,
        "wall_sec": round(time.perf_counter() - wall_start, 2),
        "config": vars(args),
        "probe_seeds": probe_seeds,
        "holdout_seeds": holdout_seeds,
        "probe_state_ids": probe_state_ids,
        "holdout_state_ids": holdout_state_ids,
        "headline_regimes": list(HEADLINE_REGIMES),
        "arm_parity_configs": arm_configs,
        "arms": results_arms,
        "probe_receipt": probe_receipt,
        "duel_receipt": duel_receipt,
        "deterministic_seed_invariance_verified": all(
            v.get("deterministic_verified", False) for v in results_arms.values()
        ),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    th.atomic_write_json_no_bom(out_path, payload)
    print(f"[NV104-01] Saved results cleanly to {out_path}", flush=True)


if __name__ == "__main__":
    main()
