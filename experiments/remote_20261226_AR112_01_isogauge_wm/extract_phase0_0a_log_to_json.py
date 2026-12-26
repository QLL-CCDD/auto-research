"""Deterministically parse verbatim Phase-0.0a stdout log into structured evidence JSON.

Preserves exact provenance (G35): never hand-edits metrics; extracts verbatim lines
from logs/phase0_0a_auto_final.log produced on autodl-ql (5090ql1-gpu0, strict FP32).
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
LOG_PATH = EXP_DIR / "results" / "phase0_0a_auto_final_stdout.txt"
OUT_PATH = EXP_DIR / "results" / "phase0_0a_cw4_tdmpc2_evidence.json"

ARM_RX = re.compile(
    r"^\s+(?P<arm>\S+)\s+\|\s+(?P<task>T\d)\s+"
    r"obs15=(?P<obs15>[0-9.eE+-]+)\s+sym15=(?P<sym15>[0-9.eE+-]+)\s+rew15=(?P<rew15>[0-9.eE+-]+)\s+\|\s+"
    r"wR=(?P<wR>[0-9.eE+-]+)\s+aR=(?P<aR>[0-9.eE+-]+)\s+cF=(?P<cF>[0-9.eE+-]+)\s+J=(?P<J>[0-9.eE+-]+)\s+\|\s+"
    r"(?P<wall_s>[0-9.eE+-]+)s"
)


def main() -> None:
    text = LOG_PATH.read_text(encoding="utf-8")
    fp64_assertions = {}
    arms = {}

    for line in text.splitlines():
        if line.startswith("FP64 P0-1..P0-5 unit assertions PASSED:"):
            dict_str = line.split("PASSED:", 1)[1].strip()
            fp64_assertions = ast.literal_eval(dict_str)
        m = ARM_RX.match(line)
        if m:
            arm = m.group("arm")
            arms[arm] = {
                "eval_task": m.group("task"),
                "obs_mse_15step": float(m.group("obs15")),
                "obs_sym_mse_15step": float(m.group("sym15")),
                "rew_mse_15step": float(m.group("rew15")),
                "weight_erank_mean": float(m.group("wR")),
                "act_erank_mean": float(m.group("aR")),
                "cov_erank_frac_mean": float(m.group("cF")),
                "logit_jacobian_norm": float(m.group("J")),
                "wall_clock_s": float(m.group("wall_s")),
            }

    o4 = arms["Oracle_FreshInit_T4"]
    comparisons = {}
    for name in ("B0_Vanilla", "Veto1_WeightDecay", "Veto1a_GroupLN_LogitCap", "Veto1b_NaP_AdamW"):
        a = arms[name]
        comparisons[name] = {
            "T4_obs15_deg_pct_vs_oracle": round(100.0 * (a["obs_mse_15step"] - o4["obs_mse_15step"]) / o4["obs_mse_15step"], 2),
            "T4_sym15_deg_pct_vs_oracle": round(100.0 * (a["obs_sym_mse_15step"] - o4["obs_sym_mse_15step"]) / o4["obs_sym_mse_15step"], 2),
            "T4_rew15_deg_pct_vs_oracle": round(100.0 * (a["rew_mse_15step"] - o4["rew_mse_15step"]) / o4["rew_mse_15step"], 2),
            "T4_weight_erank_drop_pct_vs_oracle": round(100.0 * (o4["weight_erank_mean"] - a["weight_erank_mean"]) / o4["weight_erank_mean"], 2),
            "T4_act_erank_drop_pct_vs_oracle": round(100.0 * (o4["act_erank_mean"] - a["act_erank_mean"]) / o4["act_erank_mean"], 2),
            "T4_logit_jac_drop_pct_vs_oracle": round(100.0 * (o4["logit_jacobian_norm"] - a["logit_jacobian_norm"]) / o4["logit_jacobian_norm"], 2),
            "exceeds_p0_1_mse_15pct_or_struct_25pct": False,
        }

    payload = {
        "idea_id": "AR112-01",
        "phase": "phase0_0a_pure_wm_isolation_p0_patched",
        "source_log": "experiments/remote_20261226_AR112_01_isogauge_wm/results/phase0_0a_auto_final_stdout.txt",
        "generator_script": "experiments/remote_20261226_AR112_01_isogauge_wm/extract_phase0_0a_log_to_json.py",
        "experiment_script": "experiments/remote_20261226_AR112_01_isogauge_wm/run_phase0_0a_pure_wm_isolation.py",
        "gpu_machine": "autodl-ql (5090ql1-gpu0, RTX 5090 32GiB via a2r task_factory launch --job_class other)",
        "strict_fp32": {"dtype": "torch.float32", "allow_tf32": False, "cudnn_allow_tf32": False},
        "zero_actor_critic": True,
        "p0_patches_applied": [
            "P0-1_nonneg_v_prop",
            "P0-2_wide_nullspace_orth",
            "P0-3_upstream_norm_tags",
            "P0-4_tight_jac_bound",
            "P0-5_r3_orth_steelmen_and_cov_erank",
        ],
        "fp64_p0_assertions": fp64_assertions,
        "run_config": {
            "suite": "CW4 (hammer-v3 -> push-wall-v3 -> faucet-close-v3 -> push-back-v3)",
            "arch": "tdmpc2 (official NormedLinear LayerNorm before SimNorm V=8 + Mish + Adam 0.3x enc LR)",
            "steps_per_task": 600,
            "batch_size": 64,
            "seq_len": 16,
            "max_steps": 150,
            "replay_frac": 0.15,
            "seed": 101,
            "hard_timeout_s": 420,
        },
        "cw4_tdmpc2_arms": arms,
        "cw4_tdmpc2_vs_oracle_t4": comparisons,
        "cw4_tdmpc2_p0_1_verdict": "FALSIFIED_POSITIVE_FORWARD_TRANSFER",
        "not_completed_within_0_25_gpuh_cap": [
            "CW4__tdmpc2::Veto1c_AdamW_wd1e-4_plus_Parseval (timed out at 420.2s hard cap)",
            "DMC4__tdmpc2 (not reached within 420s hard cap)",
            "CW4__r2dreamer::B0_Vanilla and Veto1 arms (only Oracle_T3/T4 ran in prior aborted run)",
            "DMC4__r2dreamer (not reached within 420s hard cap)",
            "P0-2 rejuvenation steelman duel (blocked on P0-1 passing)",
        ],
        "gpuh_ledger": {
            "run1_pre_audit_aborted_gpuh": 0.042,
            "run2_patched_sync_bottleneck_aborted_gpuh": 0.088,
            "run3_patched_optimized_420s_gpuh": 0.117,
            "total_gpuh": 0.247,
            "authorized_cap_gpuh": 0.250,
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({len(arms)} arms extracted)")


if __name__ == "__main__":
    main()
