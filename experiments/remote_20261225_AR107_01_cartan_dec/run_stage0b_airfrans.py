"""Stage-0a Part 3 (AirfRANS Headroom) + Stage-0b (9-Arm Same-GPU Showdown).

Strict FP32 (allow_tf32=False), probe_seed=42 (holdout seeds [101, 202, 303] untouched),
matched parameter budget (+/-5%, ~200K params) across all 9 arms on one physical GPU.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.airfrans_eval import (
    compute_train_channel_rms,
    evaluate_airfrans_split,
    load_cached_sample,
    sample_to_device,
    train_airfrans_arm,
)
from src.operators import (
    CochainPDESolver,
    CoordFreeAsymGNN,
    GraFINSStyleGNN,
    TransolverModel,
    TwoLevelAsymGNN,
    TwoLevelCochainSolver,
    count_params,
    enforce_strict_fp32,
    match_hidden_dim,
)


def build_airfrans_arms(
    sample: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, torch.nn.Module]:
    """Construct all 9 parameter-matched (+/-5%, ~200K params) 2-Level Stage-0b arms (Branch #1)."""
    nd = sample["node_feat"].shape[1]
    ed = sample["edge_feat"].shape[1]
    fd = sample["face_feat"].shape[1]
    gd = sample["grafins_node_feat"].shape[1]
    cd = sample["coord_node_feat"].shape[1]
    n_substeps = 2

    cartan = TwoLevelCochainSolver(
        nd, ed, fd, hidden_dim=64, out_scalar_dim=2,
        predict_velocity=True, mode="cartan_dec", n_substeps=n_substeps,
    ).to(device)
    target_p = count_params(cartan)

    arms = {
        "rhmp": match_hidden_dim(
            lambda h: TwoLevelCochainSolver(
                nd, ed, fd, hidden_dim=h, out_scalar_dim=2,
                predict_velocity=True, mode="rhmp", n_substeps=n_substeps,
            ),
            target_p,
        ).to(device),
        "cartan_dec": cartan,
        "rhmp_fixed_bc_upwind": match_hidden_dim(
            lambda h: TwoLevelCochainSolver(
                nd, ed, fd, hidden_dim=h, out_scalar_dim=2,
                predict_velocity=True, mode="fixed_bc_upwind", n_substeps=n_substeps,
            ),
            target_p,
        ).to(device),
        "coordfree_upwind_fvm_gnn": match_hidden_dim(
            lambda h: TwoLevelCochainSolver(
                nd, ed, fd, hidden_dim=h, out_scalar_dim=2,
                predict_velocity=True, mode="coordfree_upwind_fvm_gnn", n_substeps=n_substeps,
            ),
            target_p,
        ).to(device),
        "veto1a_asymgnn": match_hidden_dim(
            lambda h: TwoLevelAsymGNN(
                nd, ed, hidden_dim=h, out_scalar_dim=2,
                predict_velocity=True, n_substeps=n_substeps,
            ),
            target_p,
        ).to(device),
        "veto1b_no_upwind": match_hidden_dim(
            lambda h: TwoLevelCochainSolver(
                nd, ed, fd, hidden_dim=h, out_scalar_dim=2,
                predict_velocity=True, mode="no_upwind", n_substeps=n_substeps,
            ),
            target_p,
        ).to(device),
        "grafins_style": match_hidden_dim(
            lambda h: GraFINSStyleGNN(
                gd, ed, hidden_dim=h, n_layers=6, out_scalar_dim=2,
                predict_velocity=True, n_substeps=2,
            ),
            target_p,
        ).to(device),
        "transolver_rotaug": match_hidden_dim(
            lambda h: TransolverModel(
                cd, hidden_dim=h, n_layers=6, n_heads=4, n_slices=32, out_dim=4,
                canonicalize_freestream=False, predict_velocity=True,
            ),
            target_p,
            candidates=range(32, 160, 4),
        ).to(device),
        "transolver_canonical": match_hidden_dim(
            lambda h: TransolverModel(
                cd, hidden_dim=h, n_layers=6, n_heads=4, n_slices=32, out_dim=4,
                canonicalize_freestream=True, predict_velocity=True,
            ),
            target_p,
            candidates=range(32, 160, 4),
        ).to(device),
    }
    return arms


def main() -> None:
    enforce_strict_fp32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = Path(os.environ.get("AIRFRANS_ROOT", "/home/dengke/qll/ar-exp/AR107-01/airfrans_data/Dataset"))
    cache_dir = Path(os.environ.get("AIRFRANS_CACHE", "/home/dengke/qll/ar-exp/AR107-01/airfrans_cache"))
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((data_root / "manifest.json").read_text(encoding="utf-8"))
    scarce_all = manifest["scarce_train"]
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(scarce_all))
    train_names = [scarce_all[i] for i in perm[:180]]
    val_names = [scarce_all[i] for i in perm[180:]]
    test_id_names = manifest["full_test"]
    test_aoa_names = manifest["aoa_test"]
    rot_names = test_id_names[:32]

    print(
        f"Loading AirfRANS cache: train={len(train_names)}, val={len(val_names)}, "
        f"full_test={len(test_id_names)}, aoa_test={len(test_aoa_names)}, rot={len(rot_names)}",
        flush=True,
    )
    train_raw = [load_cached_sample(cache_dir / "canon" / f"{s}.npz") for s in train_names]
    val_raw = [load_cached_sample(cache_dir / "canon" / f"{s}.npz") for s in val_names]
    test_id_raw = [load_cached_sample(cache_dir / "canon" / f"{s}.npz") for s in test_id_names]
    test_aoa_raw = [load_cached_sample(cache_dir / "canon" / f"{s}.npz") for s in test_aoa_names]
    rot0_raw = test_id_raw[:32]
    rot90_raw = [load_cached_sample(cache_dir / "rot90" / f"{s}.npz") for s in rot_names]
    rot137_raw = [load_cached_sample(cache_dir / "rot137" / f"{s}.npz") for s in rot_names]

    train_gpu = [sample_to_device(r, device) for r in train_raw]
    val_gpu = [sample_to_device(r, device) for r in val_raw]
    test_id_gpu = [sample_to_device(r, device) for r in test_id_raw]
    test_aoa_gpu = [sample_to_device(r, device) for r in test_aoa_raw]
    rot0_gpu = test_id_gpu[:32]
    rot90_gpu = [sample_to_device(r, device) for r in rot90_raw]
    rot137_gpu = [sample_to_device(r, device) for r in rot137_raw]

    rms = compute_train_channel_rms(train_gpu)
    print("Train channel RMS (ux, uy, p, nut):", [round(float(x), 4) for x in rms.cpu()], flush=True)

    arms = build_airfrans_arms(train_gpu[0], device)
    print("Parameter parity table:", {k: count_params(v) for k, v in arms.items()}, flush=True)

    epochs = int(os.environ.get("STAGE0B_EPOCHS", "80"))
    results_all: Dict[str, object] = {
        "stage": "stage0b_airfrans_9arm_2level_branch1",
        "probe_seed": 42,
        "holdout_seeds_untouched": [101, 202, 303],
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "dtype": "torch.float32",
        "allow_tf32": False,
        "epochs": epochs,
        "splits": {
            "scarce_train": len(train_names),
            "scarce_val": len(val_names),
            "full_test": len(test_id_names),
            "aoa_ood_test": len(test_aoa_names),
            "rot_ood_subset": len(rot_names),
        },
        "arms": {},
    }

    for name, model in arms.items():
        rot_aug = math.radians(30.0) if name == "transolver_rotaug" else 0.0
        print(f"\n=== TRAINING ARM: {name} (params={count_params(model)}, rot_aug_deg={math.degrees(rot_aug):.1f}) ===", flush=True)
        tr_info = train_airfrans_arm(
            name, model, train_gpu, val_raw, val_gpu, rms,
            epochs=epochs, lr=2e-3, batch_size=4, seed=42, rot_aug_rad=rot_aug,
        )
        collect_diag = name in ("cartan_dec", "rhmp_fixed_bc_upwind", "coordfree_upwind_fvm_gnn", "veto1b_no_upwind")
        ev_id = evaluate_airfrans_split(model, test_id_raw, test_id_gpu, collect_cartan_diag=collect_diag)
        ev_aoa = evaluate_airfrans_split(model, test_aoa_raw, test_aoa_gpu, collect_cartan_diag=collect_diag)
        ev_r0 = evaluate_airfrans_split(model, rot0_raw, rot0_gpu)
        ev_r90 = evaluate_airfrans_split(model, rot90_raw, rot90_gpu)
        ev_r137 = evaluate_airfrans_split(model, rot137_raw, rot137_gpu)

        arm_rec = {
            **tr_info,
            "scarce_test": ev_id,
            "aoa_ood": ev_aoa,
            "rot0_32": ev_r0,
            "rot90_32": ev_r90,
            "rot137_32": ev_r137,
            "rot90_delta_vol_u": abs(ev_r90["vol_u_rel_l2"] - ev_r0["vol_u_rel_l2"]),
            "rot137_delta_vol_u": abs(ev_r137["vol_u_rel_l2"] - ev_r0["vol_u_rel_l2"]),
        }
        results_all["arms"][name] = arm_rec
        print(
            f"[{name}] wall={tr_info['wall_train_sec']}s | "
            f"ID: VolU={ev_id['vol_u_rel_l2']:.4f} WakeU={ev_id['wake_u_rel_l2']:.4f} "
            f"VolP={ev_id['vol_p_rel_l2']:.4f}(R2={ev_id['vol_p_r2']:.4f}) "
            f"Nut={ev_id['vol_nut_rel_l2']:.4f} CL={ev_id['cl_rel_err']:.4f} CD={ev_id['cd_rel_err']:.4f} | "
            f"AoA: VolU={ev_aoa['vol_u_rel_l2']:.4f} WakeU={ev_aoa['wake_u_rel_l2']:.4f} CL={ev_aoa['cl_rel_err']:.4f} | "
            f"Rot137: VolU={ev_r137['vol_u_rel_l2']:.4f}",
            flush=True,
        )

        # Save Stage-0a Part 3 headroom calibration right after RHMP finishes
        if name == "rhmp":
            headroom_ok = (
                ev_id["vol_u_rel_l2"] >= 0.05
                or ev_id["wake_u_rel_l2"] >= 0.05
                or ev_id["cl_rel_err"] >= 0.05
                or ev_aoa["vol_u_rel_l2"] >= 0.05
                or ev_aoa["cl_rel_err"] >= 0.05
            )
            hr = {
                "stage": "stage0a_airfrans_headroom",
                "probe_seed": 42,
                "gpu_name": results_all["gpu_name"],
                "dtype": "torch.float32",
                "allow_tf32": False,
                "rhmp": arm_rec,
                "headroom_passed": headroom_ok,
            }
            (out_dir / "stage0a_airfrans_headroom.json").write_text(json.dumps(hr, indent=2) + "\n", encoding="utf-8")
            if not headroom_ok:
                print("STAGE-0A HARD STOP: RHMP already saturated (<5%) on AirfRANS!", flush=True)
                break

        # Incremental checkpoint after every arm
        (out_dir / "stage0b_airfrans.json").write_text(json.dumps(results_all, indent=2) + "\n", encoding="utf-8")

    print("=== DONE STAGE-0A PART 3 + STAGE-0B ===", flush=True)


if __name__ == "__main__":
    main()
