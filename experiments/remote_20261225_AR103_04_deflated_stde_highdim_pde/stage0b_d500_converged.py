"""Stage-0b Surgical Follow-Up: d=500 Converged Wall-Clock Verification (<= 0.65 GPUh).

Reuses the exact unmodified `run_arm_multiseed` & `build_test_set` from `stage0b_main_suite.py`
in strict FP32 (`jax_default_matmul_precision='highest'`), locked (k=8, r=4), B=128, m_eq=20, r_grad1=19,
disjoint 10,000 held-out test points (seed=999999+500), saving to an independent JSON file
`stage0b_d500_converged.json` without touching any prior JSON.

Two leader-approved surgical runs (seeds=[0, 1, 2]):
  1. d=500 pde5_minimal_surface (budget_s=100.0s, Adam):
     5 arms: deflated_asym_T1, veto1g_grad1_deflate, veto1a_orth_asym_eq, stde_asym_eq, exact_factor_steelman
  2. d=500 pde1_iso SOAP (precond_freq=50, budget_s=90.0s):
     3 arms: deflated_asym_T1__soap, stde_asym_eq__soap, sdgd_asym_eq__soap

Usage:
  JAX_ENABLE_X64=0 python stage0b_d500_converged.py --out results/stage0b_d500_converged.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, Any

import jax

jax.config.update("jax_default_matmul_precision", "highest")

from stage0b_main_suite import build_test_set, run_arm_multiseed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    assert not jax.config.jax_enable_x64, "Requires JAX_ENABLE_X64=0"

    d = 500
    B = 128
    m_eq = 20
    r_grad1 = 19
    seeds = [0, 1, 2]

    t0 = time.perf_counter()
    results: Dict[str, Any] = {
        "stage": "stage0b_d500_converged_surgical",
        "d": d,
        "B": B,
        "m_eq": m_eq,
        "r_grad1": r_grad1,
        "k_locked": 8,
        "r_locked": 4,
        "seeds": seeds,
        "jax_version": jax.__version__,
        "devices": [str(dev) for dev in jax.devices()],
        "matmul_precision": jax.config.jax_default_matmul_precision,
        "runs": {},
    }

    def save_now():
        results["total_wall_seconds"] = round(time.perf_counter() - t0, 2)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        tmp = args.out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        os.replace(tmp, args.out)

    # 1. d=500 pde5_minimal_surface (100s x 3 seeds, 5 arms, Adam)
    print("\n================ [1/2] d=500 pde5_minimal_surface (100s x 3 seeds, Adam) ================", flush=True)
    X_t5, u_t5 = build_test_set("pde5_minimal_surface", d, n_test=10000)
    pde5_out = {}
    for arm_name in [
        "deflated_asym_T1",
        "veto1g_grad1_deflate",
        "veto1a_orth_asym_eq",
        "stde_asym_eq",
        "exact_factor_steelman",
    ]:
        key_name = f"{arm_name}__adam"
        rr = run_arm_multiseed(
            pde_name="pde5_minimal_surface",
            arm=arm_name,
            optimizer_name="adam",
            d=d,
            budget_s=100.0,
            seeds=seeds,
            X_test=X_t5,
            u_true_test=u_t5,
            T_refresh=1,
            m_eq=m_eq,
            r_grad1=r_grad1,
            B=B,
            B_bc=B,
            lr_init=1e-3,
        )
        pde5_out[key_name] = rr
        print(
            f"  d=500 | pde5_minimal_surface | {key_name:28s}: "
            f"mean_final={rr['mean_final_rel_l2']} +- {rr['std_final_rel_l2']} "
            f"({rr['mean_ms_per_step']:.3f}ms/st, comp={rr['compile_s']:.1f}s)",
            flush=True,
        )
        results["runs"]["pde5_minimal_surface_100s"] = pde5_out
        save_now()

    # 2. d=500 pde1_iso SOAP(freq=50) (90s x 3 seeds, 3 arms)
    print("\n================ [2/2] d=500 pde1_iso SOAP(freq=50) (90s x 3 seeds) ================", flush=True)
    X_t1, u_t1 = build_test_set("pde1_iso", d, n_test=10000)
    pde1_soap_out = {}
    for arm_name in ["deflated_asym_T1", "stde_asym_eq", "sdgd_asym_eq"]:
        key_name = f"{arm_name}__soap"
        rr = run_arm_multiseed(
            pde_name="pde1_iso",
            arm=arm_name,
            optimizer_name="soap",
            d=d,
            budget_s=90.0,
            seeds=seeds,
            X_test=X_t1,
            u_true_test=u_t1,
            T_refresh=1,
            m_eq=m_eq,
            r_grad1=r_grad1,
            B=B,
            B_bc=B,
            lr_init=2e-3,
            soap_precond_freq=50,
        )
        pde1_soap_out[key_name] = rr
        print(
            f"  d=500 | pde1_iso (SOAP f=50) | {key_name:28s}: "
            f"mean_final={rr['mean_final_rel_l2']} +- {rr['std_final_rel_l2']} "
            f"({rr['mean_ms_per_step']:.3f}ms/st, comp={rr['compile_s']:.1f}s)",
            flush=True,
        )
        results["runs"]["pde1_iso_soap_90s"] = pde1_soap_out
        save_now()

    print(f"\n=== STAGE-0B D=500 CONVERGED SURGICAL RUN DONE ({results['total_wall_seconds']}s) ===", flush=True)


if __name__ == "__main__":
    main()
