"""Stage-0c Step 1 (A2 + A3a): Full Veto-1 Strong Baselines + Fixed EmpSOAP +
Official libcirkit 0.3.1 + Strictly Parameter-Matched PyJuice_Monotone_EM for AR106-06.

Addresses Gate 1 Round 1 findings A2 & A3a without modifying any historical JSON:
  - A3a: Eliminates the 1.48x-1.78x PyJuice parameter confound by running PyJuice 2.7.1
    with proper binary Categorical(num_cats=2) leaves at BOTH K=32 and the exact
    parameter-matched K_pyj where n_params(PyJuice) >= n_params(HCLTSquaredPC(K=32)),
    across all 6 deep UCI datasets (plants, baudio, jester, bnetflix, dna, accidents).
  - A2: Runs ALL promised Veto-1 steelman baselines on True Chow-Liu HCLT
    (plants, baudio, dna, accidents; 3 seeds [101,102,103], 35 ep, strict FP32):
      1) Uniform_Sphere_EmpSOAP_Fixed (Vyas et al. ICLR 2025 Alg. 1: original-coord m1,
         interior-point LR grid {1e-4, 3e-4, 1e-3, 3e-3} + auto 5e-5)
      2) Uniform_Sphere_EmpKFAC (Martens & Grosse ICML 2015 empirical K-FAC on HCLT)
      3) Uniform_Sphere_Muon (Newton-Schulz orthogonalized momentum + sphere retraction)
      4) Unitary_LandingAdam (Loconte et al. ICLR 2026 LandingStiefelAdam on HCLT)
      5) Cirkit_031_SquaredHCLT_AdamW (official libcirkit 0.3.1 squared ChowLiuTree CP,
         on plants, baudio, dna)
      6) Uniform_Exact_KFS_Cholesky (same-physical-GPU reference)
  - Explicitly records exact `n_params` for EVERY arm and saves strictly to a NEW JSON.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch

from baselines_squared_pc import (
    SphereAdamWCosine,
    SphereEmpKFACOptimizer,
    SphereEmpSOAPOptimizer,
    SphereMuonOptimizer,
    UnitaryLandingAdamOptimizer,
)
from ekfs_pc_core import ExactKFSCholeskyOptimizer, set_strict_fp32
from hclt_squared_pc import HCLTSquaredPC, build_chow_liu_tree
from stage0a_benchmark import load_ucla_uci_dataset
from stage0b_hclt_benchmark import evaluate_hclt_nll
from stage0c_step1_a1_detrunc import adaptive_interior_lr_search


def run_hclt_veto_arm(
    arm: str,
    cl_tree: Dict[str, object],
    X_tr: torch.Tensor,
    X_va: torch.Tensor,
    X_te: torch.Tensor,
    K: int,
    epochs: int,
    batch_size: int,
    seed: int,
    lr: float,
    damping: float = 1e-3,
    t_eig: int = 5,
    kl_clip: float = 0.05,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, Any]:
    set_strict_fp32()
    torch.manual_seed(seed)
    np.random.seed(seed)

    init_mode = "ortho" if arm.startswith("Ortho_") or arm == "Unitary_LandingAdam" else "uniform"
    model = HCLTSquaredPC(
        cl_tree=cl_tree,
        num_channels=K,
        num_components=1,
        num_categories=2,
        leaf_type="categorical",
        init_mode=init_mode,
        sphere_init=(arm != "Unitary_LandingAdam"),
        dtype=torch.float32,
        device=device,
    )
    n_train = X_tr.shape[0]
    steps_per_ep = max(1, (n_train + batch_size - 1) // batch_size)
    total_steps = epochs * steps_per_ep
    warmup_steps = max(1, int(0.10 * total_steps))

    if arm == "Uniform_Sphere_EmpSOAP_Fixed":
        opt: Any = SphereEmpSOAPOptimizer(model, lr=lr, t_eig=t_eig, grad_clip_norm=1.0)
    elif arm == "Uniform_Sphere_EmpKFAC":
        opt = SphereEmpKFACOptimizer(model, lr=lr, damping=1e-2, kl_clip=kl_clip, t_eig=t_eig)
    elif arm == "Uniform_Sphere_Muon":
        opt = SphereMuonOptimizer(model, lr=lr, momentum=0.9, ns_steps=5)
    elif arm == "Unitary_LandingAdam":
        opt = UnitaryLandingAdamOptimizer(model, lr=lr)
    elif arm == "Uniform_Exact_KFS_Cholesky":
        opt = ExactKFSCholeskyOptimizer(
            model, lr=lr, damping=damping, kl_clip=kl_clip, t_chol=t_eig,
            momentum=0.0, use_jvp_tr=True, lm_adaptive=True, a_inner_floor=1e-12,
        )
    else:
        raise ValueError(f"Unknown arm: {arm}")

    val0 = evaluate_hclt_nll(model, X_va)
    test0 = evaluate_hclt_nll(model, X_te)
    best_val, best_test, best_ep = val0, test0, 0
    curve = [{"epoch": 0, "wall_s": 0.0, "valid_nll": val0, "test_nll": test0}]
    cum_wall = 0.0
    nan_flag = False
    global_step = 0

    for ep in range(1, epochs + 1):
        perm = torch.randperm(n_train, device=device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for st in range(0, n_train, batch_size):
            xb = X_tr[perm[st : st + batch_size]]
            global_step += 1
            if global_step <= warmup_steps:
                mult = global_step / float(warmup_steps)
            else:
                prog = (global_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            opt.lr = lr * mult

            if arm == "Uniform_Sphere_EmpKFAC":
                nll_b = opt.compute_grads_and_emp_factors(xb, pole_eps_rel=1e-12)
                opt.step()
            elif arm == "Uniform_Exact_KFS_Cholesky":
                cached_gi = getattr(opt, "cached_gram_info", None)
                nll_b, gi = model.fast_step_gradients(xb, precomputed_gram_info=cached_gi, add_grad_log_z=False)
                opt.step(gi, data_grad_only=True)
            else:
                nll_b, _ = model.fast_step_gradients(xb, add_grad_log_z=True)
                if arm == "Uniform_Sphere_Muon":
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            if not math.isfinite(nll_b):
                nan_flag = True
                break
        torch.cuda.synchronize()
        cum_wall += time.perf_counter() - t0
        if nan_flag:
            break
        v_e = evaluate_hclt_nll(model, X_va)
        te_e = evaluate_hclt_nll(model, X_te)
        if not math.isfinite(v_e):
            nan_flag = True
            break
        if v_e < best_val:
            best_val, best_test, best_ep = v_e, te_e, ep
        curve.append({"epoch": ep, "wall_s": cum_wall, "valid_nll": v_e, "test_nll": te_e})

    n_params = sum(p.numel() for p in model.parameters())
    lm_rej = int(getattr(opt, "lm_rejects", 0))
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "arm": arm,
        "seed": seed,
        "lr": lr,
        "K": K,
        "n_params": n_params,
        "epochs_done": len(curve) - 1,
        "total_train_wall_s": cum_wall,
        "nan_detected": nan_flag,
        "lm_rejects": lm_rej,
        "best_valid_nll": best_val,
        "test_nll_at_best_valid": best_test,
        "best_epoch": best_ep,
        "final_test_nll": curve[-1]["test_nll"],
        "curve": curve,
    }


def run_cirkit_squared_hclt(
    pydeps_dir: str,
    X_tr_np: np.ndarray,
    X_va_np: np.ndarray,
    X_te_np: np.ndarray,
    K: int,
    epochs: int,
    batch_size: int,
    seed: int,
    lr: float,
    device: torch.device,
) -> Dict[str, Any]:
    """Official libcirkit 0.3.1 Squared ChowLiuTree CP Circuit trained with AdamW + Cosine."""
    if pydeps_dir and pydeps_dir not in sys.path:
        sys.path.insert(0, pydeps_dir)
    import cirkit.symbolic.functional as SF
    from cirkit.pipeline import PipelineContext
    from cirkit.templates.region_graph.algorithms import ChowLiuTree
    from cirkit.templates.utils import Parameterization, name_to_input_layer_factory, parameterization_to_factory

    set_strict_fp32()
    torch.manual_seed(seed)
    np.random.seed(seed)

    t_build0 = time.perf_counter()
    rg = ChowLiuTree(
        torch.tensor(X_tr_np[: min(4096, len(X_tr_np))], dtype=torch.float32),
        input_type="categorical",
        num_categories=2,
    )
    p_sum = parameterization_to_factory(
        Parameterization(activation="none", initialization="normal", initialization_kwargs={"mean": 0.0, "stddev": 0.15})
    )
    p_in = parameterization_to_factory(
        Parameterization(activation="softmax", initialization="normal", initialization_kwargs={"mean": 0.0, "stddev": 0.5})
    )
    in_fac = name_to_input_layer_factory("categorical", num_categories=2, probs_factory=p_in)
    sc = rg.build_circuit(
        input_factory=in_fac,
        sum_product="cp",
        sum_weight_factory=p_sum,
        num_input_units=K,
        num_sum_units=K,
        num_classes=1,
    )
    sc_sq = SF.multiply(sc, sc)
    sc_z = SF.integrate(sc_sq)
    ctx = PipelineContext(backend="torch", semiring="complex-lse-sum", fold=True, optimize=False)
    tc = ctx.compile(sc)
    tc_z = ctx.compile(sc_z)
    # Move inside a single ModuleList so shared parameter tensors stay aliased on CUDA!
    _pair = torch.nn.ModuleList([tc, tc_z]).to(device)
    assert len(set(tc.parameters()) & set(tc_z.parameters())) > 0, "Cirkit tc and tc_z lost shared params!"
    torch.cuda.synchronize()
    compile_s = time.perf_counter() - t_build0

    params = list(tc.parameters())
    n_params = sum(p.numel() for p in params)

    X_tr = torch.tensor(X_tr_np, dtype=torch.long, device=device)
    X_va = torch.tensor(X_va_np, dtype=torch.long, device=device)
    X_te = torch.tensor(X_te_np, dtype=torch.long, device=device)
    n_train = X_tr.shape[0]
    steps_per_ep = max(1, (n_train + batch_size - 1) // batch_size)
    total_steps = epochs * steps_per_ep
    warmup_steps = max(1, int(0.10 * total_steps))
    opt = torch.optim.AdamW(params, lr=lr)

    @torch.no_grad()
    def _eval_ck(X_ev: torch.Tensor) -> float:
        log_z = float(tc_z().real.squeeze().item())
        tot = 0.0
        for st in range(0, X_ev.shape[0], 512):
            # 2 * Re(log c(x)) = log(c(x)^2)
            lc2 = 2.0 * tc(X_ev[st : st + 512]).real.squeeze()
            tot += float(lc2.sum().item())
        return log_z - tot / float(X_ev.shape[0])

    val0 = _eval_ck(X_va)
    test0 = _eval_ck(X_te)
    best_val, best_test, best_ep = val0, test0, 0
    curve = [{"epoch": 0, "wall_s": 0.0, "valid_nll": val0, "test_nll": test0}]
    cum_wall = 0.0
    nan_flag = not math.isfinite(val0)
    g_step = 0

    for ep in range(1, epochs + 1):
        if nan_flag:
            break
        perm = torch.randperm(n_train, device=device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for st in range(0, n_train, batch_size):
            xb = X_tr[perm[st : st + batch_size]]
            g_step += 1
            if g_step <= warmup_steps:
                mult = g_step / float(warmup_steps)
            else:
                prog = (g_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr * mult
            opt.zero_grad(set_to_none=True)
            log_c2 = 2.0 * tc(xb).real.squeeze()
            log_z = tc_z().real.squeeze()
            loss = (log_z - log_c2).mean()
            if not torch.isfinite(loss):
                nan_flag = True
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        torch.cuda.synchronize()
        cum_wall += time.perf_counter() - t0
        if nan_flag:
            break
        v_e, te_e = _eval_ck(X_va), _eval_ck(X_te)
        if not math.isfinite(v_e):
            nan_flag = True
            break
        if v_e < best_val:
            best_val, best_test, best_ep = v_e, te_e, ep
        curve.append({"epoch": ep, "wall_s": cum_wall, "valid_nll": v_e, "test_nll": te_e})

    del tc, tc_z, opt
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "arm": "Cirkit_031_SquaredHCLT_AdamW",
        "seed": seed,
        "lr": lr,
        "K": K,
        "n_params": n_params,
        "compile_s": compile_s,
        "epochs_done": len(curve) - 1,
        "total_train_wall_s": cum_wall,
        "nan_detected": nan_flag,
        "best_valid_nll": best_val,
        "test_nll_at_best_valid": best_test,
        "best_epoch": best_ep,
        "final_test_nll": curve[-1]["test_nll"],
        "curve": curve,
    }


def _count_pyjuice_params(pc: Any) -> Tuple[int, int, int]:
    n_sum = int(pc.params.numel()) if hasattr(pc, "params") else 0
    n_in = int(sum(il.params.numel() for il in getattr(pc, "input_layer_group", []) if hasattr(il, "params")))
    return n_sum, n_in, n_sum + n_in


def run_pyjuice_param_matched(
    pydeps_dir: str,
    X_tr_np: np.ndarray,
    X_va_np: np.ndarray,
    X_te_np: np.ndarray,
    target_n_params: int,
    K_base: int,
    epochs: int,
    batch_size: int,
    seeds: List[int],
    device: torch.device,
) -> Dict[str, Any]:
    """Run PyJuice 2.7.1 with binary Categorical(num_cats=2) at BOTH K=32 and smallest K_pyj >= target_n_params."""
    if pydeps_dir and pydeps_dir not in sys.path:
        sys.path.insert(0, pydeps_dir)
    import pyjuice as juice
    from pyjuice.nodes.distributions import Categorical as PJ_Cat
    from pyjuice.structures import HCLT as PJ_HCLT

    X_tr = torch.tensor(X_tr_np, dtype=torch.long, device=device)
    X_va = torch.tensor(X_va_np, dtype=torch.long, device=device)
    X_te = torch.tensor(X_te_np, dtype=torch.long, device=device)
    n_train = X_tr.shape[0]
    X_tr_cpu = torch.tensor(X_tr_np, dtype=torch.float32)

    # Find smallest even K_matched >= K_base with n_params(PyJuice_Cat2) >= target_n_params
    K_matched = K_base
    for k_cand in range(K_base, 80, 2):
        ns_chk = PJ_HCLT(X_tr_cpu[: min(2048, n_train)], num_latents=k_cand, input_dist=PJ_Cat(num_cats=2), num_bins=2)
        pc_chk = juice.compile(ns_chk)
        _, _, tot_chk = _count_pyjuice_params(pc_chk)
        del ns_chk, pc_chk
        if tot_chk >= target_n_params:
            K_matched = k_cand
            break

    def _run_k(k_val: int, arm_label: str) -> List[Dict[str, Any]]:
        set_strict_fp32()
        torch.manual_seed(0)
        t_jit0 = time.perf_counter()
        ns_w = PJ_HCLT(X_tr_cpu[: min(2048, n_train)], num_latents=k_val, input_dist=PJ_Cat(num_cats=2), num_bins=2)
        pc_w = juice.compile(ns_w).to(device)
        xb_w = X_tr[: min(batch_size, n_train)]
        pc_w.init_param_flows(flows_memory=0.0)
        _ = pc_w(xb_w)
        pc_w.backward(xb_w, flows_memory=1.0)
        pc_w.mini_batch_em(step_size=1.0, pseudocount=0.1)
        torch.cuda.synchronize()
        jit_s = time.perf_counter() - t_jit0
        del ns_w, pc_w
        gc.collect()
        torch.cuda.empty_cache()

        runs = []
        for s_idx, sd in enumerate(seeds):
            set_strict_fp32()
            torch.manual_seed(sd)
            np.random.seed(sd)
            t_b0 = time.perf_counter()
            ns = PJ_HCLT(X_tr_cpu, num_latents=k_val, input_dist=PJ_Cat(num_cats=2), num_bins=2)
            pc = juice.compile(ns).to(device)
            torch.cuda.synchronize()
            build_s = time.perf_counter() - t_b0
            n_sum, n_in, n_tot = _count_pyjuice_params(pc)

            def _ev(X_ev: torch.Tensor) -> float:
                tot = 0.0
                with torch.no_grad():
                    for st in range(0, X_ev.shape[0], 512):
                        tot += float(pc(X_ev[st : st + 512]).sum().item())
                return -tot / float(X_ev.shape[0])

            v0, te0 = _ev(X_va), _ev(X_te)
            best_v, best_te, best_ep = v0, te0, 0
            s_jit = jit_s if s_idx == 0 else 0.0
            curve = [{"epoch": 0, "wall_s": 0.0, "wall_s_incl_jit": s_jit + build_s, "valid_nll": v0, "test_nll": te0}]
            cum_pure = 0.0
            for ep in range(1, epochs + 1):
                perm = torch.randperm(n_train, device=device)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                pc.init_param_flows(flows_memory=0.0)
                for st in range(0, n_train, batch_size):
                    xb = X_tr[perm[st : st + batch_size]]
                    _ = pc(xb)
                    pc.backward(xb, flows_memory=1.0)
                pc.mini_batch_em(step_size=1.0, pseudocount=0.1)
                torch.cuda.synchronize()
                cum_pure += time.perf_counter() - t0
                v_e, te_e = _ev(X_va), _ev(X_te)
                if v_e < best_v:
                    best_v, best_te, best_ep = v_e, te_e, ep
                curve.append({"epoch": ep, "wall_s": cum_pure, "wall_s_incl_jit": s_jit + build_s + cum_pure, "valid_nll": v_e, "test_nll": te_e})

            runs.append(
                {
                    "arm": arm_label,
                    "seed": sd,
                    "K": k_val,
                    "n_params": n_tot,
                    "n_sum_params": n_sum,
                    "n_input_params": n_in,
                    "jit_compile_s": jit_s,
                    "build_s": build_s,
                    "pure_train_wall_s": cum_pure,
                    "total_train_wall_s": cum_pure,
                    "total_wall_s_incl_jit": s_jit + build_s + cum_pure,
                    "nan_detected": False,
                    "best_valid_nll": best_v,
                    "test_nll_at_best_valid": best_te,
                    "best_epoch": best_ep,
                    "final_test_nll": curve[-1]["test_nll"],
                    "curve": curve,
                }
            )
            del ns, pc
            gc.collect()
            torch.cuda.empty_cache()
        return runs

    return {
        "target_n_params": target_n_params,
        "K_matched": K_matched,
        "PyJuice_Cat2_K32": _run_k(K_base, "PyJuice_Cat2_K32"),
        "PyJuice_Cat2_ParamMatched": _run_k(K_matched, f"PyJuice_Cat2_ParamMatched_K{K_matched}"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--pydeps-dir", type=str, default="")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--seeds", type=str, default="101,102,103")
    parser.add_argument("--epochs", type=int, default=35)
    args = parser.parse_args()

    set_strict_fp32()
    device = torch.device("cuda")
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    data_root = Path(args.data_root)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    payload: Dict[str, Any] = {
        "meta": {
            "script": "stage0c_step1_a2_a3a_baselines.py",
            "device": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "allow_tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "allow_tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "K": 32,
            "epochs": args.epochs,
            "seeds": seeds,
        },
        "a3a_pyjuice_param_matched": {},
        "a2_veto1_baselines": {},
    }

    def _save() -> None:
        payload["meta"]["total_wall_s"] = time.perf_counter() - t0
        out_path.write_text(json.dumps(payload, indent=2))

    # ==================== PART A3a: Parameter-Matched PyJuice on ALL 6 Deep UCI ====================
    a3a_datasets = ["plants", "baudio", "jester", "bnetflix", "dna", "accidents"]
    for ds in a3a_datasets:
        X_tr_np, X_va_np, X_te_np = load_ucla_uci_dataset(data_root, ds)
        cl_tree = build_chow_liu_tree(X_tr_np, is_continuous=False)
        m_tmp = HCLTSquaredPC(cl_tree, num_channels=32, num_components=1, num_categories=2, device=torch.device("cpu"))
        target_np = sum(p.numel() for p in m_tmp.parameters())
        del m_tmp
        eff_bs = min(512, max(64, int(X_tr_np.shape[0] // 12)))
        print(f"\n=== A3a Param-Matched PyJuice: {ds} (D={X_tr_np.shape[1]}, ours_K32_params={target_np}) ===", flush=True)
        res_pj = run_pyjuice_param_matched(
            args.pydeps_dir, X_tr_np, X_va_np, X_te_np,
            target_n_params=target_np, K_base=32, epochs=args.epochs, batch_size=eff_bs, seeds=seeds, device=device,
        )
        payload["a3a_pyjuice_param_matched"][ds] = res_pj
        for key in ["PyJuice_Cat2_K32", "PyJuice_Cat2_ParamMatched"]:
            rs = res_pj[key]
            m_te = float(np.mean([r["test_nll_at_best_valid"] for r in rs]))
            s_te = float(np.std([r["test_nll_at_best_valid"] for r in rs]))
            w_p = float(np.mean([r["pure_train_wall_s"] for r in rs]))
            print(f"  [{ds} {key:26s}] K={rs[0]['K']:2d} n_params={rs[0]['n_params']:7d} | test={m_te:.4f} +/- {s_te:.4f} | pure_wall={w_p:.2f}s", flush=True)
        _save()

    # ==================== PART A2: Full Veto-1 Strong Baselines + libcirkit 0.3.1 ====================
    a2_datasets = ["plants", "baudio", "dna", "accidents"]
    cirkit_datasets = {"plants", "baudio", "dna"}

    for ds in a2_datasets:
        X_tr_np, X_va_np, X_te_np = load_ucla_uci_dataset(data_root, ds)
        cl_tree = build_chow_liu_tree(X_tr_np, is_continuous=False)
        X_tr = torch.tensor(X_tr_np, dtype=torch.long, device=device)
        X_va = torch.tensor(X_va_np, dtype=torch.long, device=device)
        X_te = torch.tensor(X_te_np, dtype=torch.long, device=device)
        eff_bs = min(512, max(64, int(X_tr_np.shape[0] // 12)))
        print(f"\n================ A2 Veto-1 Full Suite: {ds} (D={X_tr.shape[1]}, H={cl_tree['max_depth']}, B={eff_bs}) ================", flush=True)

        ds_out: Dict[str, Any] = {
            "D": int(X_tr.shape[1]),
            "tree_height": int(cl_tree["max_depth"]),  # type: ignore
            "batch_size": eff_bs,
            "selected_lrs": {},
            "lr_sweeps": {},
            "runs": {},
        }

        arm_specs = [
            ("Uniform_Sphere_EmpSOAP_Fixed", [1e-4, 3e-4, 1e-3, 3e-3], [5e-5]),
            ("Uniform_Sphere_EmpKFAC", [0.05, 0.15, 0.5], []),
            ("Uniform_Sphere_Muon", [1e-3, 3e-3, 1e-2, 3e-2], []),
            ("Unitary_LandingAdam", [1e-3, 3e-3, 1e-2, 3e-2], []),
            ("Uniform_Exact_KFS_Cholesky", [0.25, 0.5], []),
        ]
        for arm, grid, lower in arm_specs:
            best_lr, runs, sw = adaptive_interior_lr_search(
                lambda sd, lrv, a=arm: run_hclt_veto_arm(
                    arm=a, cl_tree=cl_tree, X_tr=X_tr, X_va=X_va, X_te=X_te,
                    K=32, epochs=args.epochs, batch_size=eff_bs, seed=sd, lr=lrv,
                    damping=1e-3, t_eig=5, kl_clip=0.05, device=device,
                ),
                grid, lower, seeds, f"{ds}/{arm}",
            )
            ds_out["selected_lrs"][arm] = best_lr
            ds_out["lr_sweeps"][arm] = sw
            ds_out["runs"][arm] = runs
            m_te = float(np.mean([r["test_nll_at_best_valid"] for r in runs]))
            s_te = float(np.std([r["test_nll_at_best_valid"] for r in runs]))
            w_m = float(np.mean([r["total_train_wall_s"] for r in runs]))
            nans = sum(1 for r in runs if r["nan_detected"])
            print(f"  [{ds} {arm:28s}] lr={best_lr:<7g} n_params={runs[0]['n_params']:7d} | test={m_te:.4f} +/- {s_te:.4f} | wall={w_m:.2f}s | nans={nans}", flush=True)
            payload["a2_veto1_baselines"][ds] = ds_out
            _save()

        if ds in cirkit_datasets:
            arm = "Cirkit_031_SquaredHCLT_AdamW"
            best_lr, runs, sw = adaptive_interior_lr_search(
                lambda sd, lrv: run_cirkit_squared_hclt(
                    args.pydeps_dir, X_tr_np, X_va_np, X_te_np,
                    K=32, epochs=args.epochs, batch_size=eff_bs, seed=sd, lr=lrv, device=device,
                ),
                [1e-3, 3e-3, 1e-2], [3e-4], seeds, f"{ds}/{arm}",
            )
            ds_out["selected_lrs"][arm] = best_lr
            ds_out["lr_sweeps"][arm] = sw
            ds_out["runs"][arm] = runs
            m_te = float(np.mean([r["test_nll_at_best_valid"] for r in runs]))
            s_te = float(np.std([r["test_nll_at_best_valid"] for r in runs]))
            w_m = float(np.mean([r["total_train_wall_s"] for r in runs]))
            nans = sum(1 for r in runs if r["nan_detected"])
            print(f"  [{ds} {arm:28s}] lr={best_lr:<7g} n_params={runs[0]['n_params']:7d} | test={m_te:.4f} +/- {s_te:.4f} | wall={w_m:.2f}s | nans={nans}", flush=True)
            payload["a2_veto1_baselines"][ds] = ds_out
            _save()

    print(f"\nSaved {out_path} in {payload['meta']['total_wall_s']:.1f}s ({payload['meta']['total_wall_s']/3600:.3f} GPUh)", flush=True)


if __name__ == "__main__":
    main()
