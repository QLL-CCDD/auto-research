"""Training, disjoint-union batching, and full physical evaluation for AirfRANS Stage-0a/0b."""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn as nn

from src.airfrans_mesh import eval_cl_cd_from_pred
from src.operators import count_params


def load_cached_sample(npz_path: Path) -> Dict[str, np.ndarray]:
    with np.load(npz_path) as data:
        return {k: data[k] for k in data.files}


def sample_to_device(s: Dict[str, np.ndarray], device: torch.device) -> Dict[str, torch.Tensor]:
    tensor_keys_float = (
        "pos", "node_feat", "edge_feat", "face_feat", "edge_unit", "whitney_pinv",
        "phi_harm", "inv_deg", "d1_vals", "face_deg", "grafins_node_feat",
        "grafins_edge_proj", "coord_node_feat", "canon_coord_node_feat",
        "d_inflow", "u_inf_mag", "target", "is_airfoil",
        "c_cluster_cnt", "c_node_feat", "c_edge_feat", "c_face_feat",
        "c_phi_harm", "c_inv_deg", "c_d1_vals", "c_face_deg",
    )
    tensor_keys_long = (
        "edge_src", "edge_dst", "d1_rows", "d1_cols", "fv_f", "fv_v",
        "c_cluster_id", "c_edge_src", "c_edge_dst", "c_d1_rows", "c_d1_cols", "c_fv_f", "c_fv_v",
    )
    out: Dict[str, torch.Tensor] = {}
    for k in tensor_keys_float:
        if k in s:
            out[k] = torch.tensor(s[k], dtype=torch.float32, device=device)
    for k in tensor_keys_long:
        if k in s:
            out[k] = torch.tensor(s[k], dtype=torch.long, device=device)
    return out


def collate_airfrans_batch(
    samples: List[Dict[str, torch.Tensor]],
    rot_aug_rad: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """Disjoint-union batching for variable-size AirfRANS mixed complexes.

    For Transolver (+RotAug), optionally applies per-graph random 2D rotation in [-rot_aug_rad, +rot_aug_rad]
    to raw coordinate inputs AND target velocity vectors (exact physical rotation augmentation).
    """
    if len(samples) == 1 and rot_aug_rad <= 0.0:
        return samples[0]

    n_list = [s["node_feat"].shape[0] for s in samples]
    cat_keys = (
        "node_feat", "edge_feat", "face_feat", "edge_unit", "whitney_pinv",
        "phi_harm", "inv_deg", "d1_vals", "face_deg", "grafins_node_feat",
        "grafins_edge_proj", "canon_coord_node_feat", "is_airfoil",
        "c_cluster_cnt", "c_node_feat", "c_edge_feat", "c_face_feat",
        "c_phi_harm", "c_inv_deg", "c_d1_vals", "c_face_deg",
    )
    out = {k: torch.cat([s[k] for s in samples], dim=0) for k in cat_keys if k in samples[0]}

    # Handle coord_node_feat and target with optional RotAug
    coord_list, tgt_list, d_in_per_node = [], [], []
    for s in samples:
        c_feat = s["coord_node_feat"]
        tgt = s["target"]
        d_in = s["d_inflow"]
        if rot_aug_rad > 0.0:
            ang = (2.0 * torch.rand(1, device=c_feat.device).item() - 1.0) * rot_aug_rad
            ca, sa = math.cos(ang), math.sin(ang)
            rot = c_feat.new_tensor([[ca, -sa], [sa, ca]])
            c_feat = c_feat.clone()
            c_feat[:, 0:2] = c_feat[:, 0:2] @ rot.t()
            c_feat[:, 2:4] = c_feat[:, 2:4] @ rot.t()
            c_feat[:, 5:7] = c_feat[:, 5:7] @ rot.t()
            tgt = tgt.clone()
            tgt[:, 0:2] = tgt[:, 0:2] @ rot.t()
            d_in = d_in @ rot.t()
        coord_list.append(c_feat)
        tgt_list.append(tgt)
        d_in_per_node.append(d_in.unsqueeze(0).expand(s["node_feat"].shape[0], -1))

    out["coord_node_feat"] = torch.cat(coord_list, dim=0)
    out["target"] = torch.cat(tgt_list, dim=0)
    out["d_inflow_node"] = torch.cat(d_in_per_node, dim=0)
    out["d_inflow"] = samples[0]["d_inflow"]
    out["u_inf_mag"] = samples[0]["u_inf_mag"]

    es_l, ed_l, d1r_l, d1c_l, fvf_l, fvv_l = [], [], [], [], [], []
    cid_l, ces_l, ced_l, cd1r_l, cd1c_l, cfvf_l, cfvv_l = [], [], [], [], [], [], []
    v_off = e_off = f_off = 0
    cv_off = ce_off = cf_off = 0
    has_coarse = "c_cluster_id" in samples[0]
    for s in samples:
        nv = s["node_feat"].shape[0]
        ne = s["edge_src"].shape[0]
        nf = s["face_feat"].shape[0]
        es_l.append(s["edge_src"] + v_off)
        ed_l.append(s["edge_dst"] + v_off)
        d1r_l.append(s["d1_rows"] + f_off)
        d1c_l.append(s["d1_cols"] + e_off)
        fvf_l.append(s["fv_f"] + f_off)
        fvv_l.append(s["fv_v"] + v_off)
        v_off += nv
        e_off += ne
        f_off += nf
        if has_coarse:
            cnv = s["c_node_feat"].shape[0]
            cne = s["c_edge_src"].shape[0]
            cnf = s["c_face_feat"].shape[0]
            cid_l.append(s["c_cluster_id"] + cv_off)
            ces_l.append(s["c_edge_src"] + cv_off)
            ced_l.append(s["c_edge_dst"] + cv_off)
            cd1r_l.append(s["c_d1_rows"] + cf_off)
            cd1c_l.append(s["c_d1_cols"] + ce_off)
            cfvf_l.append(s["c_fv_f"] + cf_off)
            cfvv_l.append(s["c_fv_v"] + cv_off)
            cv_off += cnv
            ce_off += cne
            cf_off += cnf
    out["edge_src"] = torch.cat(es_l, dim=0)
    out["edge_dst"] = torch.cat(ed_l, dim=0)
    out["d1_rows"] = torch.cat(d1r_l, dim=0)
    out["d1_cols"] = torch.cat(d1c_l, dim=0)
    out["fv_f"] = torch.cat(fvf_l, dim=0)
    out["fv_v"] = torch.cat(fvv_l, dim=0)
    if has_coarse:
        out["c_cluster_id"] = torch.cat(cid_l, dim=0)
        out["c_edge_src"] = torch.cat(ces_l, dim=0)
        out["c_edge_dst"] = torch.cat(ced_l, dim=0)
        out["c_d1_rows"] = torch.cat(cd1r_l, dim=0)
        out["c_d1_cols"] = torch.cat(cd1c_l, dim=0)
        out["c_fv_f"] = torch.cat(cfvf_l, dim=0)
        out["c_fv_v"] = torch.cat(cfvv_l, dim=0)
    out["n_list"] = n_list
    return out


def compute_train_channel_rms(train_gpu: List[Dict[str, torch.Tensor]]) -> torch.Tensor:
    """Compute per-channel target RMS on training set ONLY (zero test leakage)."""
    all_t = torch.cat([s["target"] for s in train_gpu], dim=0)
    rms = torch.sqrt(torch.mean(all_t.pow(2), dim=0) + 1e-8)
    # Keep ux, uy on same isotropic scale for exact SO(2) equivariance
    u_rms = torch.sqrt(0.5 * (rms[0].pow(2) + rms[1].pow(2)))
    return torch.stack([u_rms, u_rms, rms[2], rms[3]])


def evaluate_airfrans_split(
    model: nn.Module,
    raw_samples: List[Dict[str, np.ndarray]],
    gpu_samples: List[Dict[str, torch.Tensor]],
    collect_cartan_diag: bool = False,
) -> Dict[str, object]:
    """Evaluate all physical fields (Vol-U, Wake-U, Vol-P, Surf-P, Vol-nut) and C_L / C_D."""
    model.eval()
    vol_u_errs, wake_u_errs, vol_p_errs, surf_p_errs, nut_errs = [], [], [], [], []
    vol_p_r2s, surf_p_r2s = [], []
    cl_preds, cl_trues, cd_preds, cd_trues, cdp_preds, cdp_trues = [], [], [], [], [], []
    phi_divs, alpha_means, psi_abs_means, flux_cos_list = [], [], [], []

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.no_grad():
        for raw, gpu in zip(raw_samples, gpu_samples):
            if collect_cartan_diag:
                pred_t, aux = model(gpu, return_aux=True)
                phi = aux["phi"]
                es, ed = gpu["edge_src"], gpu["edge_dst"]
                div = torch.zeros(gpu["node_feat"].shape[0], device=phi.device)
                div.index_add_(0, ed, phi)
                div.index_add_(0, es, -phi)
                int_m = (gpu["node_feat"][:, 3] < 0.5) & (gpu["is_airfoil"] < 0.5)
                phi_divs.append(float(div[int_m].abs().max().item()))
                alpha_means.append(float(aux["alpha"].mean().item()))
                if "psi" in aux:
                    psi_abs_means.append(float(aux["psi"].abs().mean().item()))
                # Cosine alignment of learned phi with ground-truth edge velocity projection
                u_mid = 0.5 * (gpu["target"][es, :2] + gpu["target"][ed, :2])
                phi_true = (u_mid * gpu["edge_unit"]).sum(dim=-1)
                cos = float(
                    (phi * phi_true).sum().item()
                    / (phi.norm().item() * phi_true.norm().item() + 1e-8)
                )
                flux_cos_list.append(cos)
            else:
                pred_t = model(gpu)

            pred = pred_t.cpu().numpy()
            tgt = raw["target"]
            af_m = raw["is_airfoil"] > 0.5
            wk_m = raw["wake_mask"]

            vol_u_errs.append(float(np.linalg.norm(pred[:, :2] - tgt[:, :2]) / (np.linalg.norm(tgt[:, :2]) + 1e-8)))
            if wk_m.sum() > 5:
                wake_u_errs.append(float(np.linalg.norm(pred[wk_m, :2] - tgt[wk_m, :2]) / (np.linalg.norm(tgt[wk_m, :2]) + 1e-8)))
            vol_p_errs.append(float(np.linalg.norm(pred[:, 2] - tgt[:, 2]) / (np.linalg.norm(tgt[:, 2]) + 1e-8)))
            surf_p_errs.append(float(np.linalg.norm(pred[af_m, 2] - tgt[af_m, 2]) / (np.linalg.norm(tgt[af_m, 2]) + 1e-8)))
            nut_errs.append(float(np.linalg.norm(pred[:, 3] - tgt[:, 3]) / (np.linalg.norm(tgt[:, 3]) + 1e-8)))

            # R^2 on volume & surface pressure
            vp_var = float(np.sum((tgt[:, 2] - tgt[:, 2].mean()) ** 2)) + 1e-12
            vol_p_r2s.append(1.0 - float(np.sum((pred[:, 2] - tgt[:, 2]) ** 2)) / vp_var)
            sp_var = float(np.sum((tgt[af_m, 2] - tgt[af_m, 2].mean()) ** 2)) + 1e-12
            surf_p_r2s.append(1.0 - float(np.sum((pred[af_m, 2] - tgt[af_m, 2]) ** 2)) / sp_var)

            # Integrated aerodynamic forces C_L, C_D, C_{D,p}
            cl_p, cd_p, cdp_p = eval_cl_cd_from_pred(raw, pred)
            cl_t, cd_t, cdp_t = eval_cl_cd_from_pred(raw, tgt)
            cl_preds.append(cl_p)
            cl_trues.append(cl_t)
            cd_preds.append(cd_p)
            cd_trues.append(cd_t)
            cdp_preds.append(cdp_p)
            cdp_trues.append(cdp_t)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    infer_ms = 1000.0 * (time.perf_counter() - t0) / max(len(raw_samples), 1)
    phi_harm_ms = float(np.mean([float(r["phi_harm_ms"]) for r in raw_samples]))

    cl_p_arr, cl_t_arr = np.array(cl_preds), np.array(cl_trues)
    cd_p_arr, cd_t_arr = np.array(cd_preds), np.array(cd_trues)
    cdp_p_arr, cdp_t_arr = np.array(cdp_preds), np.array(cdp_trues)

    cl_rel = float(np.mean(np.abs(cl_p_arr - cl_t_arr) / (np.abs(cl_t_arr) + 0.1)))
    cd_rel = float(np.mean(np.abs(cd_p_arr - cd_t_arr) / (np.abs(cd_t_arr) + 1e-3)))
    cdp_rel = float(np.mean(np.abs(cdp_p_arr - cdp_t_arr) / (np.abs(cdp_t_arr) + 1e-3)))
    cl_rho = float(spearmanr(cl_p_arr, cl_t_arr).statistic) if len(cl_p_arr) > 3 else 0.0
    cd_rho = float(spearmanr(cd_p_arr, cd_t_arr).statistic) if len(cd_p_arr) > 3 else 0.0

    vu = float(np.mean(vol_u_errs))
    wu = float(np.mean(wake_u_errs)) if wake_u_errs else vu
    vp = float(np.mean(vol_p_errs))
    sp = float(np.mean(surf_p_errs))
    vn = float(np.mean(nut_errs))

    res: Dict[str, object] = {
        "n_samples": len(raw_samples),
        "vol_u_rel_l2": vu,
        "wake_u_rel_l2": wu,
        "vol_p_rel_l2": vp,
        "vol_p_r2": float(np.mean(vol_p_r2s)),
        "surf_p_rel_l2": sp,
        "surf_p_r2": float(np.mean(surf_p_r2s)),
        "vol_nut_rel_l2": vn,
        "coupled_mean_rel_l2": float(np.mean([vu, wu, vp, sp, vn])),
        "cl_rel_err": cl_rel,
        "cl_mae": float(np.mean(np.abs(cl_p_arr - cl_t_arr))),
        "cl_spearman": cl_rho if math.isfinite(cl_rho) else 0.0,
        "cd_rel_err": cd_rel,
        "cd_mae": float(np.mean(np.abs(cd_p_arr - cd_t_arr))),
        "cd_spearman": cd_rho if math.isfinite(cd_rho) else 0.0,
        "cdp_rel_err": cdp_rel,
        "infer_ms_per_mesh": round(infer_ms, 3),
        "phi_harm_ms_per_mesh": round(phi_harm_ms, 3),
        "total_infer_with_phi_harm_ms": round(infer_ms + phi_harm_ms, 3),
    }
    if collect_cartan_diag:
        res["cartan_diag"] = {
            "phi_int_div_max": float(np.max(phi_divs)) if phi_divs else 0.0,
            "alpha_mean": float(np.mean(alpha_means)) if alpha_means else 0.0,
            "psi_abs_mean": float(np.mean(psi_abs_means)) if psi_abs_means else 0.0,
            "phi_true_vel_cosine": float(np.mean(flux_cos_list)) if flux_cos_list else 0.0,
        }
    return res


def train_airfrans_arm(
    name: str,
    model: nn.Module,
    train_gpu: List[Dict[str, torch.Tensor]],
    val_raw: List[Dict[str, np.ndarray]],
    val_gpu: List[Dict[str, torch.Tensor]],
    rms: torch.Tensor,
    epochs: int = 80,
    lr: float = 2e-3,
    batch_size: int = 4,
    seed: int = 42,
    rot_aug_rad: float = 0.0,
) -> Dict[str, object]:
    """Train one arm in strict FP32 with identical AdamW + CosineAnnealing schedule."""
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_val = float("inf")
    best_state = None
    inv_rms = (1.0 / rms).unsqueeze(0)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    # Models using per-graph global frames or global slice attention run per-graph with grad-accum
    # over batch_size=4 (zero cross-graph leakage, identical effective batch size & step count!).
    needs_single_graph = name in ("grafins_style", "transolver_canonical", "transolver_rotaug")
    eff_bs = 1 if needs_single_graph else batch_size

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(train_gpu)).tolist()
        if needs_single_graph:
            opt.zero_grad(set_to_none=True)
            acc = 0
            for idx in perm:
                b = collate_airfrans_batch([train_gpu[idx]], rot_aug_rad=rot_aug_rad) if rot_aug_rad > 0.0 else train_gpu[idx]
                pred = model(b)
                tgt = b["target"]
                diff = (pred - tgt) * inv_rms
                af_w = 1.0 + 2.0 * b["is_airfoil"].unsqueeze(-1)
                loss = (diff.pow(2) * af_w).mean() / batch_size
                loss.backward()
                acc += 1
                if acc % batch_size == 0 or acc == len(perm):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
        else:
            for start in range(0, len(perm), eff_bs):
                chunk = [train_gpu[i] for i in perm[start : start + eff_bs]]
                b = collate_airfrans_batch(chunk, rot_aug_rad=rot_aug_rad)
                opt.zero_grad(set_to_none=True)
                pred = model(b)
                tgt = b["target"]
                diff = (pred - tgt) * inv_rms
                af_w = 1.0 + 2.0 * b["is_airfoil"].unsqueeze(-1)
                loss = (diff.pow(2) * af_w).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
        sched.step()

        if (ep + 1) % 10 == 0 or ep == epochs - 1:
            v_metrics = evaluate_airfrans_split(model, val_raw, val_gpu)
            v_score = float(v_metrics["coupled_mean_rel_l2"])
            if v_score < best_val:
                best_val = v_score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    wall_sec = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    return {
        "params": count_params(model),
        "best_val_coupled_rel_l2": best_val,
        "wall_train_sec": round(wall_sec, 2),
        "epochs": epochs,
    }
