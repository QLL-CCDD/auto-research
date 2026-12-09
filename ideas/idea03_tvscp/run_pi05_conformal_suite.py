"""Single-Process Resident Pi0.5 (3.3B) End-to-End TV-SCP + Two-Tier Conformal-Recovery Runner.

Loads Pi0.5 ONCE into VRAM (preventing OOM during inter-stage process switches) and runs:
  Stage 1 : 80-ep trajectory collection (0 ms + vel1 probes, bit-exact FP32)
  Stage 2A: CPU subprocess `conformal_eval.py` (20-fold zero-leakage offline eval + cal_*_0ms.json)
  Stage 2B: CPU subprocess `extra_rigor_eval.py` (equal-length truncation + 5-fold unseen-task LOTO)
  Stage 3 : 6-mode Bit-Exact Paired CRN closed-loop recovery (ep_idx 4..7, 40 eps x 6 modes)
  Stage 4 : CPU subprocess `compare_recovery_runs.py` (paired McNemar statistical summary)
"""

from __future__ import annotations

import dataclasses
import logging
import pathlib
import subprocess
import sys

import torch
import tyro

_THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import collect_trajectories as _collect  # noqa: E402
import eval_conformal_recovery as _eval_rec  # noqa: E402
from pi05_probe import Pi05ProbeEngine  # noqa: E402


@dataclasses.dataclass
class Args:
    suite: str = "libero_10"
    tag_prefix: str = "pi05_l10"
    num_trials_collect: int = 8
    start_ep_eval: int = 4
    num_trials_eval: int = 4
    max_tasks: int = 10
    replan_steps: int = 10
    seed: int = 7
    n_probe: int = 5
    bon_n: int = 8
    model_path: str = "/root/autodl-tmp/vla_shared/models/pi05_libero_base"
    data_dir: str = "/root/autodl-tmp/vla_shared/exp_d3_conformal/data"
    res_dir: str = "/root/autodl-tmp/vla_shared/exp_d3_conformal/results_pi05"
    trunc_cuts: str = "160,220,280,340,520"


def main(args: Args) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", force=True)
    data_dir = pathlib.Path(args.data_dir)
    res_dir = pathlib.Path(args.res_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    logging.info(f"Loading resident Pi05ProbeEngine (FP32) from {args.model_path} ...")
    shared_engine = Pi05ProbeEngine(model_path=args.model_path, device="cuda")

    # Inject resident Pi0.5 engine into original unmodified Idea 3 collection & recovery runners
    _collect.SmolVLAProbeEngine = lambda **kw: shared_engine  # type: ignore[assignment]
    _eval_rec.SmolVLAProbeEngine = lambda **kw: shared_engine  # type: ignore[assignment]

    collect_tag = f"{args.tag_prefix}_t{args.num_trials_collect}_r{args.replan_steps}"
    data_json = data_dir / f"{collect_tag}.json"
    feats_npz = data_dir / f"{collect_tag}_feats.npz"
    cal_full = data_dir / f"cal_{args.tag_prefix}.json"
    cal_0ms = data_dir / f"cal_{args.tag_prefix}_0ms.json"
    rigor_json = data_dir / f"{args.tag_prefix}_rigor_eval.json"

    logging.info(f"=== [Pi0.5 Stage 1] Collecting {args.suite} ({args.max_tasks}x{args.num_trials_collect} eps) ===")
    _collect.main(
        _collect.Args(
            suite=args.suite,
            num_trials=args.num_trials_collect,
            max_tasks=args.max_tasks,
            replan_steps=args.replan_steps,
            seed=args.seed,
            n_probe=args.n_probe,
            compute_ode_probe=False,
            model_path=args.model_path,
            out_dir=str(data_dir),
            tag=collect_tag,
        )
    )
    torch.cuda.empty_cache()

    py = sys.executable
    logging.info("=== [Pi0.5 Stage 2A] 20-Fold Zero-Leakage Offline TV-SCP Eval & Calibrator Export ===")
    subprocess.run(
        [
            py,
            str(_THIS_DIR / "conformal_eval.py"),
            "--data-json", str(data_json),
            "--n-splits", "20",
            "--cal-frac", "0.5",
            "--n-bins", "5",
            "--ema-beta", "0.35",
            "--min-k", "3",
            "--cal-ep-idx-lt", str(args.start_ep_eval),
            "--export-cal-json", str(cal_full),
            "--export-0ms-cal-json", str(cal_0ms),
        ],
        check=True,
    )

    logging.info("=== [Pi0.5 Stage 2B] Extra Rigor Audit (Equal-Length Truncation + 5-Fold Unseen LOTO) ===")
    subprocess.run(
        [
            py,
            str(_THIS_DIR / "extra_rigor_eval.py"),
            str(data_json),
            str(feats_npz),
            args.trunc_cuts,
            str(rigor_json),
        ],
        check=True,
    )

    modes_spec = [
        ("vanilla", f"{args.tag_prefix}_v2_vanilla", "", 0.05),
        ("conformal_early_stop", f"{args.tag_prefix}_v2_earlystop_a05", str(cal_0ms), 0.05),
        ("static_recovery", f"{args.tag_prefix}_v2_static_rec_a10", str(cal_0ms), 0.10),
        ("conformal_curv_bon", f"{args.tag_prefix}_v2_curv_bon_g30", str(cal_0ms), 0.05),
        ("conformal_twotier", f"{args.tag_prefix}_v2_twotier_a05_g30", str(cal_0ms), 0.05),
        ("always_bon", f"{args.tag_prefix}_v2_always_bon", "", 0.05),
    ]
    for idx, (mode, tag, cal_path, alpha) in enumerate(modes_spec, 1):
        logging.info(f"=== [Pi0.5 Stage 3.{idx}/6] Closed-Loop Bit-Exact CRN: {mode} ({tag}) ===")
        _eval_rec.main(
            _eval_rec.Args(
                suite=args.suite,
                mode=mode,  # type: ignore[arg-type]
                cal_json=cal_path,
                alpha=alpha,
                prev_gamma=0.30,
                retract_confirm_steps=2,
                start_ep_idx=args.start_ep_eval,
                num_trials=args.num_trials_eval,
                max_tasks=args.max_tasks,
                replan_steps=args.replan_steps,
                seed=args.seed,
                bon_n=args.bon_n,
                model_path=args.model_path,
                out_dir=str(res_dir),
                tag=tag,
            )
        )
        torch.cuda.empty_cache()

    logging.info("=== [Pi0.5 Stage 4] Paired CRN Statistical Comparison ===")
    cmp_out = res_dir / f"{args.tag_prefix}_v2_paired_comparison.json"
    subprocess.run(
        [
            py,
            str(_THIS_DIR / "compare_recovery_runs.py"),
            "--vanilla-json", str(res_dir / f"{args.tag_prefix}_v2_vanilla.json"),
            "--compare-jsons",
            str(res_dir / f"{args.tag_prefix}_v2_earlystop_a05.json"),
            str(res_dir / f"{args.tag_prefix}_v2_static_rec_a10.json"),
            str(res_dir / f"{args.tag_prefix}_v2_curv_bon_g30.json"),
            str(res_dir / f"{args.tag_prefix}_v2_twotier_a05_g30.json"),
            str(res_dir / f"{args.tag_prefix}_v2_always_bon.json"),
            "--out-json", str(cmp_out),
        ],
        check=True,
    )
    logging.info(f"=== [PI05 CONFORMAL FULL SUITE DONE] -> {cmp_out} ===")


if __name__ == "__main__":
    main(tyro.cli(Args))
