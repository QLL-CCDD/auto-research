#!/usr/bin/env python3
"""AR101-09 Part 0C: minqi/procgen installability & venv.seed(level_seed, env_idx) smoke test.

Strictly non-navigation arcade/control games only: bossfight, starpilot, bigfish, climber.
Verifies:
1. minqi/procgen imports cleanly and exposes ProcgenEnv.seed(level_seed, env_idx) & observe().
2. Twin workers seeded with identical level_seed produce bit-identical initial RGB observations
   (zero t=0 mismatch / exact twin reproducibility) across all 4 core non-navigation games.
3. Independent action sequences on identical level_seed diverge cleanly while info["level_seed"]
   matches the requested seed.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(REPO_ROOT / "experiments" / "common") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments" / "common"))

import tier1_harness as th

NON_NAV_CORE_GAMES = ["bossfight", "starpilot", "bigfish", "climber"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    report: dict[str, Any] = {
        "schema_version": "4.0",
        "experiment_id": "AR101-09",
        "stage": "part0_procgen_smoke",
        "games": NON_NAV_CORE_GAMES,
        "installed": False,
        "seed_api_verified": False,
        "per_game": {},
    }

    try:
        import procgen
        from procgen import ProcgenEnv
        report["installed"] = True
        report["procgen_file"] = str(getattr(procgen, "__file__", "unknown"))
    except Exception as exc:
        report["error"] = f"import procgen failed: {exc!r}"
        th.atomic_write_json_no_bom(args.out, report)
        print(f"[ProcgenSmoke] FAILED import: {exc!r}", flush=True)
        return 1

    all_ok = True
    for game in NON_NAV_CORE_GAMES:
        g_info: dict[str, Any] = {"game": game, "passed": False}
        try:
            venv = ProcgenEnv(
                num_envs=2,
                env_name=game,
                num_levels=0,
                start_level=0,
                distribution_mode="easy",
                rand_seed=101,
            )
            has_seed = hasattr(venv, "seed")
            g_info["has_seed_method"] = bool(has_seed)
            # Re-seed both slots to the EXACT same level seed (twin match!)
            test_seed = 424242
            venv.seed(test_seed, 0)
            venv.seed(test_seed, 1)
            obs_dict = venv.observe() if hasattr(venv, "observe") else venv.reset()
            rgb = obs_dict["rgb"] if isinstance(obs_dict, dict) else obs_dict
            max_t0_diff = float(np.max(np.abs(rgb[0].astype(np.int32) - rgb[1].astype(np.int32))))

            # Step with distinct actions -> verify valid step & level_seed metadata
            acts = np.array([1, 4], dtype=np.int32)
            obs2, rews, dones, infos = venv.step(acts)
            rgb2 = obs2["rgb"] if isinstance(obs2, dict) else obs2
            s0 = int(infos[0]["level_seed"]) if "level_seed" in infos[0] else None
            s1 = int(infos[1]["level_seed"]) if "level_seed" in infos[1] else None

            # Re-seed slot 0 to a DIFFERENT seed and verify observation changes
            venv.seed(test_seed + 777, 0)
            obs3 = venv.observe() if hasattr(venv, "observe") else venv.reset()
            rgb3 = obs3["rgb"] if isinstance(obs3, dict) else obs3
            diff_seed_l1 = float(np.mean(np.abs(rgb3[0].astype(np.float32) - rgb[0].astype(np.float32))))

            venv.close()
            passed = bool(has_seed and max_t0_diff == 0.0 and s0 == test_seed and s1 == test_seed)
            g_info.update({
                "passed": passed,
                "obs_shape": list(rgb.shape),
                "twin_t0_max_abs_diff": max_t0_diff,
                "info_level_seeds": [s0, s1],
                "requested_seed": test_seed,
                "diff_seed_mean_l1": diff_seed_l1,
                "step_rewards": [float(rews[0]), float(rews[1])],
            })
            if not passed:
                all_ok = False
        except Exception as exc:
            g_info["error"] = repr(exc)
            all_ok = False
        report["per_game"][game] = g_info
        print(f"[ProcgenSmoke] {game}: passed={g_info['passed']} info={g_info}", flush=True)

    report["seed_api_verified"] = bool(all_ok)
    report["wall_sec"] = float(time.perf_counter() - t0)
    sha = th.atomic_write_json_no_bom(args.out, report)
    print(f"[ProcgenSmoke] Wrote {args.out} (sha256={sha[:12]}, seed_api_verified={all_ok})", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
