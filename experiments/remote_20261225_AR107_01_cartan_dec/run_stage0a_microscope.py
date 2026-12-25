"""Stage-0a Part 2: 2D High-Peclet Advection-Diffusion & Curved/Double-Vortex Microscope.

Strict FP32 (allow_tf32=False), same physical GPU, matched parameters (+/-5%) across 4 arms:
  1. RHMP (phi=0 symmetric Hodge baseline)
  2. Veto-1a: CoordFree-AsymGNN (unconstrained asymmetric edge-MLP, identical coord-free inputs)
  3. GraFINS-style (single global inflow reference frame baseline)
  4. Cartan-DEC (full divergence-free skew-advection + SPD upwind cochain solver)
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.mesh_dec import (
    build_polygonal_dec_complex,
    generate_unstructured_unit_square,
)
from src.microscope_data import make_pde_sample
from src.operators import (
    CochainPDESolver,
    CoordFreeAsymGNN,
    GraFINSStyleGNN,
    count_params,
    enforce_strict_fp32,
    match_hidden_dim,
)


def to_device_sample(sample: Dict[str, np.ndarray], static: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    out = dict(static)
    for k, v in sample.items():
        out[k] = torch.tensor(v, dtype=torch.float32, device=device)
    return out


def build_matched_models(
    node_dim: int,
    edge_dim: int,
    face_dim: int,
    grafins_dim: int,
    device: torch.device,
) -> Dict[str, nn.Module]:
    """Build 6 parameter-matched (+/-5%, ~180K params) models with identical n_layers & n_substeps."""
    n_layers = 6
    n_substeps = 3  # 18 transport hops across unstructured mesh
    cartan = CochainPDESolver(
        node_dim, edge_dim, face_dim, hidden_dim=64, n_layers=n_layers, out_scalar_dim=1, mode="cartan_dec", n_substeps=n_substeps
    ).to(device)
    target_p = count_params(cartan)
    models = {
        "cartan_dec": cartan,
        "rhmp": match_hidden_dim(
            lambda h: CochainPDESolver(
                node_dim, edge_dim, face_dim, hidden_dim=h, n_layers=n_layers, out_scalar_dim=1, mode="rhmp", n_substeps=n_substeps
            ),
            target_p,
        ).to(device),
        "rhmp_fixed_bc_upwind": match_hidden_dim(
            lambda h: CochainPDESolver(
                node_dim, edge_dim, face_dim, hidden_dim=h, n_layers=n_layers, out_scalar_dim=1, mode="fixed_bc_upwind", n_substeps=n_substeps
            ),
            target_p,
        ).to(device),
        "coordfree_upwind_fvm_gnn": match_hidden_dim(
            lambda h: CochainPDESolver(
                node_dim, edge_dim, face_dim, hidden_dim=h, n_layers=n_layers, out_scalar_dim=1, mode="coordfree_upwind_fvm_gnn", n_substeps=n_substeps
            ),
            target_p,
        ).to(device),
        "veto1a_asymgnn": match_hidden_dim(
            lambda h: CoordFreeAsymGNN(
                node_dim, edge_dim, face_dim, hidden_dim=h, n_layers=n_layers, out_scalar_dim=1, n_substeps=n_substeps
            ),
            target_p,
        ).to(device),
        "grafins_style": match_hidden_dim(
            lambda h: GraFINSStyleGNN(
                grafins_dim, edge_dim, hidden_dim=h, n_layers=n_layers, out_scalar_dim=1, n_substeps=n_substeps
            ),
            target_p,
        ).to(device),
    }
    return models


def eval_rel_l2(model: nn.Module, samples: List[Dict[str, torch.Tensor]]) -> float:
    model.eval()
    errs = []
    with torch.no_grad():
        for b in samples:
            pred = model(b)
            tgt = b["target"]
            rel = torch.norm(pred - tgt) / (torch.norm(tgt) + 1e-8)
            errs.append(float(rel.item()))
    return float(np.mean(errs))


def collate_graphs(samples: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Disjoint-union batch of unstructured mesh graphs (exact mathematical equivalence)."""
    if len(samples) == 1:
        return samples[0]
    node_feats, edge_feats, face_feats = [], [], []
    phi_harms, inv_degs, targets = [], [], []
    gn_feats, ge_projs = [], []
    es_list, ed_list = [], []
    d1_r_list, d1_c_list, d1_v_list = [], [], []
    fv_f_list, fv_v_list, f_deg_list = [], [], []
    v_off = e_off = f_off = 0
    for s in samples:
        nv = s["node_feat"].shape[0]
        ne = s["edge_src"].shape[0]
        nf = s["face_feat"].shape[0]
        node_feats.append(s["node_feat"])
        edge_feats.append(s["edge_feat"])
        face_feats.append(s["face_feat"])
        phi_harms.append(s["phi_harm"])
        inv_degs.append(s["inv_deg"])
        targets.append(s["target"])
        gn_feats.append(s["grafins_node_feat"])
        ge_projs.append(s["grafins_edge_proj"])
        es_list.append(s["edge_src"] + v_off)
        ed_list.append(s["edge_dst"] + v_off)
        d1_r_list.append(s["d1_rows"] + f_off)
        d1_c_list.append(s["d1_cols"] + e_off)
        d1_v_list.append(s["d1_vals"])
        fv_f_list.append(s["fv_f"] + f_off)
        fv_v_list.append(s["fv_v"] + v_off)
        f_deg_list.append(s["face_deg"])
        v_off += nv
        e_off += ne
        f_off += nf
    return {
        "node_feat": torch.cat(node_feats, dim=0),
        "edge_feat": torch.cat(edge_feats, dim=0),
        "face_feat": torch.cat(face_feats, dim=0),
        "phi_harm": torch.cat(phi_harms, dim=0),
        "inv_deg": torch.cat(inv_degs, dim=0),
        "target": torch.cat(targets, dim=0),
        "grafins_node_feat": torch.cat(gn_feats, dim=0),
        "grafins_edge_proj": torch.cat(ge_projs, dim=0),
        "edge_src": torch.cat(es_list, dim=0),
        "edge_dst": torch.cat(ed_list, dim=0),
        "d1_rows": torch.cat(d1_r_list, dim=0),
        "d1_cols": torch.cat(d1_c_list, dim=0),
        "d1_vals": torch.cat(d1_v_list, dim=0),
        "fv_f": torch.cat(fv_f_list, dim=0),
        "fv_v": torch.cat(fv_v_list, dim=0),
        "face_deg": torch.cat(f_deg_list, dim=0),
        "n_graphs": len(samples),
        "nv_per_graph": samples[0]["node_feat"].shape[0],
    }


def train_and_eval_arm(
    name: str,
    model: nn.Module,
    train_set: List[Dict[str, torch.Tensor]],
    val_set: List[Dict[str, torch.Tensor]],
    test_sets: Dict[str, List[Dict[str, torch.Tensor]]],
    epochs: int = 80,
    lr: float = 2e-3,
    seed: int = 42,
    batch_size: int = 8,
) -> Dict[str, object]:
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_val = float("inf")
    best_state = None
    t0 = time.perf_counter()

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(train_set)).tolist()
        for start in range(0, len(perm), batch_size):
            chunk = [train_set[i] for i in perm[start : start + batch_size]]
            b = collate_graphs(chunk)
            opt.zero_grad(set_to_none=True)
            pred = model(b)
            tgt = b["target"]
            ng = len(chunk)
            nv = chunk[0]["node_feat"].shape[0]
            p_g = pred.view(ng, nv, -1)
            t_g = tgt.view(ng, nv, -1)
            loss = (torch.norm(p_g - t_g, dim=(1, 2)) / (torch.norm(t_g, dim=(1, 2)) + 1e-8)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if (ep + 1) % 10 == 0 or ep == epochs - 1:
            v_err = eval_rel_l2(model, val_set)
            if v_err < best_val:
                best_val = v_err
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    res = {
        "params": count_params(model),
        "val_rel_l2": best_val,
        "wall_sec": round(wall_s, 3),
        "test": {k: eval_rel_l2(model, v) for k, v in test_sets.items()},
    }
    return res


def run_microscope() -> Dict[str, object]:
    enforce_strict_fp32()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pos, tris = generate_unstructured_unit_square(n_side=38, jitter=0.28, seed=42)
    dec = build_polygonal_dec_complex(pos, tris.tolist())

    static = {
        "edge_src": torch.tensor(dec["edge_src"], dtype=torch.long, device=device),
        "edge_dst": torch.tensor(dec["edge_dst"], dtype=torch.long, device=device),
        "inv_deg": torch.tensor(1.0 / dec["deg"], dtype=torch.float32, device=device),
        "d1_rows": torch.tensor(dec["d1_rows"], dtype=torch.long, device=device),
        "d1_cols": torch.tensor(dec["d1_cols"], dtype=torch.long, device=device),
        "d1_vals": torch.tensor(dec["d1_vals"], dtype=torch.float32, device=device),
        "fv_f": torch.tensor(dec["fv_f"], dtype=torch.long, device=device),
        "fv_v": torch.tensor(dec["fv_v"], dtype=torch.long, device=device),
        "face_deg": torch.tensor(dec["face_deg"], dtype=torch.float32, device=device),
    }

    pe_list = [1.0, 10.0, 100.0, 1000.0, 10000.0]
    m1_results: Dict[str, object] = {}

    for pe in pe_list:
        rng = np.random.default_rng(4200 + int(math.log10(pe) * 100))
        nu = 1.0 / pe
        train_s = [to_device_sample(make_pde_sample(pos, tris, dec, nu, rng, "uniform_pe"), static, device) for _ in range(32)]
        val_s = [to_device_sample(make_pde_sample(pos, tris, dec, nu, rng, "uniform_pe"), static, device) for _ in range(8)]
        test_s = [to_device_sample(make_pde_sample(pos, tris, dec, nu, rng, "uniform_pe"), static, device) for _ in range(16)]

        nd = train_s[0]["node_feat"].shape[1]
        ed = train_s[0]["edge_feat"].shape[1]
        fd = train_s[0]["face_feat"].shape[1]
        gd = train_s[0]["grafins_node_feat"].shape[1]

        models = build_matched_models(nd, ed, fd, gd, device)
        pe_key = f"Pe_{int(pe)}"
        m1_results[pe_key] = {}
        for name, m in models.items():
            torch.manual_seed(42)
            m1_results[pe_key][name] = train_and_eval_arm(
                name, m, train_s, val_s, {"id": test_s}, epochs=120, lr=3e-3, seed=42, batch_size=8
            )
            print(f"[M1 {pe_key}] {name}: params={m1_results[pe_key][name]['params']} test_rel_l2={m1_results[pe_key][name]['test']['id']:.4f} wall={m1_results[pe_key][name]['wall_sec']}s", flush=True)

    # M2: Curved / Double-Vortex Multi-Inlet (NO global freestream) + Zero-Shot Rotation OOD
    rng_m2 = np.random.default_rng(7742)
    nu_m2 = 1.0 / 500.0
    m2_train = [to_device_sample(make_pde_sample(pos, tris, dec, nu_m2, rng_m2, "double_vortex", 0.0), static, device) for _ in range(40)]
    m2_val = [to_device_sample(make_pde_sample(pos, tris, dec, nu_m2, rng_m2, "double_vortex", 0.0), static, device) for _ in range(8)]
    m2_test_id = [to_device_sample(make_pde_sample(pos, tris, dec, nu_m2, np.random.default_rng(9000 + i), "double_vortex", 0.0), static, device) for i in range(16)]
    m2_test_rot90 = [to_device_sample(make_pde_sample(pos, tris, dec, nu_m2, np.random.default_rng(9000 + i), "double_vortex", math.pi / 2.0), static, device) for i in range(16)]
    m2_test_rot137 = [to_device_sample(make_pde_sample(pos, tris, dec, nu_m2, np.random.default_rng(9000 + i), "double_vortex", math.radians(137.0)), static, device) for i in range(16)]

    nd = m2_train[0]["node_feat"].shape[1]
    ed = m2_train[0]["edge_feat"].shape[1]
    fd = m2_train[0]["face_feat"].shape[1]
    gd = m2_train[0]["grafins_node_feat"].shape[1]
    models_m2 = build_matched_models(nd, ed, fd, gd, device)
    m2_results: Dict[str, object] = {}
    for name, m in models_m2.items():
        torch.manual_seed(42)
        m2_results[name] = train_and_eval_arm(
            name,
            m,
            m2_train,
            m2_val,
            {"id": m2_test_id, "rot90": m2_test_rot90, "rot137": m2_test_rot137},
            epochs=140,
            lr=3e-3,
            seed=42,
            batch_size=8,
        )
        print(f"[M2 Vortex Pe=500] {name}: id={m2_results[name]['test']['id']:.4f} rot90={m2_results[name]['test']['rot90']:.4f} rot137={m2_results[name]['test']['rot137']:.4f}", flush=True)

    # Check Stage-0a microscope falsifier: at Pe>=100, RHMP degradation vs Cartan-DEC >= 25%
    rhmp_deg_high_pe = {}
    for pe_key in ("Pe_100", "Pe_1000", "Pe_10000"):
        r_err = m1_results[pe_key]["rhmp"]["test"]["id"]
        c_err = m1_results[pe_key]["cartan_dec"]["test"]["id"]
        # Relative degradation of RHMP vs Cartan-DEC: (r - c) / c and error reduction (r - c) / r
        rhmp_deg_high_pe[pe_key] = {
            "rhmp_rel_l2": r_err,
            "cartan_rel_l2": c_err,
            "rhmp_worse_pct": 100.0 * (r_err - c_err) / max(c_err, 1e-8),
            "cartan_err_reduction_pct": 100.0 * (r_err - c_err) / max(r_err, 1e-8),
        }

    report = {
        "stage": "stage0a_microscope",
        "probe_seed": 42,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "dtype": "torch.float32",
        "allow_tf32": False,
        "mesh_nodes": int(dec["n_v"]),
        "mesh_edges": int(dec["n_e"]),
        "mesh_faces": int(dec["n_f"]),
        "M1_peclet_ladder": m1_results,
        "M2_double_vortex_no_freestream": m2_results,
        "high_pe_degradation_summary": rhmp_deg_high_pe,
    }
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "stage0a_microscope.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("WROTE:", out_path)
    return report


if __name__ == "__main__":
    run_microscope()
