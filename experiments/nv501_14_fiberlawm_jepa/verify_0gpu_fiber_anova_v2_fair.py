#!/usr/bin/env python3
"""0-GPU verification for NV501-14 (FiberLAWM-JEPA), updated per outer review (cid=454c0d46):
1) Real OGBench visual-cube-single-play-v0-val.npz state->action linear predictability R^2 & lag-1 autocorrelation.
2) Fair Contact-Switching Functional-ANOVA Microscope with:
   - EQUAL differential regularization (lam_dG in {1.0, 5.0, 20.0}) on BOTH Affine+Drift b(s) and ResFiber;
   - Linear action skip included in Static and Naive Concat baselines (zero feature-basis asymmetry);
   - Both zero autonomous drift (d_auto=0) AND non-zero autonomous drift (d_auto(s) != 0) regime testing Hooker's Delta G(s)*mu_beta(s) backdoor.
"""
from __future__ import annotations

import json
import pathlib
import numpy as np

OUT_JSON = pathlib.Path(__file__).resolve().parent / "verify_0gpu_fiber_anova.json"
OGBENCH_VAL = pathlib.Path(__file__).resolve().parents[2] / "_scratch" / "ogbench_cache" / "visual-cube-single-play-v0-val.npz"


def check_real_ogbench_correlation() -> dict:
    if not OGBENCH_VAL.exists():
        return {"available": False, "path": str(OGBENCH_VAL)}
    d = np.load(OGBENCH_VAL)
    q = np.concatenate([d["qpos"][:20000], d["qvel"][:20000]], axis=-1).astype(np.float64)
    a = d["actions"][:20000].astype(np.float64)
    X_tr, Y_tr = q[:10000], a[:10000]
    X_te, Y_te = q[10000:], a[10000:]
    X_tr_b = np.hstack([X_tr, np.ones((len(X_tr), 1))])
    X_te_b = np.hstack([X_te, np.ones((len(X_te), 1))])
    W = np.linalg.solve(X_tr_b.T @ X_tr_b + 1e-2 * np.eye(X_tr_b.shape[1]), X_tr_b.T @ Y_tr)
    Y_hat = X_te_b @ W
    r2_per_dim = 1.0 - np.sum((Y_te - Y_hat) ** 2, axis=0) / np.sum((Y_te - Y_te.mean(axis=0)) ** 2, axis=0)
    ac1 = [float(np.corrcoef(a[:-1, i], a[1:, i])[0, 1]) for i in range(a.shape[1])]
    return {
        "available": True,
        "dataset": "ogbench/visual-cube-single-play-v0-val.npz",
        "obs_shape": list(d["observations"].shape),
        "actions_shape": list(d["actions"].shape),
        "actions_min": [round(float(x), 4) for x in d["actions"].min(axis=0)],
        "actions_max": [round(float(x), 4) for x in d["actions"].max(axis=0)],
        "actions_mean": [round(float(x), 4) for x in d["actions"].mean(axis=0)],
        "actions_std": [round(float(x), 4) for x in d["actions"].std(axis=0)],
        "linear_r2_state_to_action_per_dim": [round(float(x), 4) for x in r2_per_dim],
        "linear_r2_state_to_action_mean": round(float(r2_per_dim.mean()), 4),
        "action_lag1_autocorr_per_dim": [round(float(x), 4) for x in ac1],
    }


def run_fair_microscope(drift_scale: float = 0.0, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)

    def true_delta(phys: np.ndarray, act: np.ndarray) -> np.ndarray:
        ee, obj = phys[:, :2], phys[:, 2:4]
        diff = obj - ee
        dist = np.linalg.norm(diff, axis=-1, keepdims=True)
        in_c = (dist <= 0.35).astype(np.float64)
        ang = np.arctan2(diff[:, 1], diff[:, 0])
        c, s = np.cos(ang), np.sin(ang)
        ax, ay = act[:, 0], act[:, 1]
        dox = (c * ax - s * ay) * 0.25
        doy = (s * ax + c * ay) * 0.25
        d_obj = in_c * np.stack([dox, doy], axis=-1)
        d_ee = (1.0 - in_c) * (0.25 * act) + in_c * (0.10 * act)
        base = np.concatenate([d_ee, d_obj], axis=-1)
        if drift_scale > 0.0:
            # Non-zero autonomous state drift (e.g., gravity/momentum/unremoved IDM state residual)
            drift = drift_scale * np.stack([-0.15 * ee[:, 0], -0.15 * ee[:, 1], -0.10 * obj[:, 0], -0.10 * obj[:, 1]], axis=-1)
            return base + drift
        return base

    W_ctx = rng.normal(0, 0.7, size=(4, 12))
    make_obs = lambda phys: np.concatenate([phys, np.tanh(phys @ W_ctx)], axis=-1)

    N_tr = 1500
    ee_tr = rng.uniform(-1, 1, size=(N_tr, 2))
    obj_tr = rng.uniform(-1, 1, size=(N_tr, 2))
    near = rng.random(N_tr) < 0.5
    obj_tr[near] = ee_tr[near] + rng.normal(0, 0.15, size=(int(near.sum()), 2))
    phys_tr = np.concatenate([ee_tr, obj_tr], axis=-1)
    s_tr = make_obs(phys_tr)
    diff_tr = obj_tr - ee_tr
    dist_tr = np.linalg.norm(diff_tr, axis=-1, keepdims=True)
    pi_a = np.where(
        dist_tr > 0.35,
        diff_tr / (dist_tr + 1e-8) * 0.7,
        -obj_tr / (np.linalg.norm(obj_tr, axis=-1, keepdims=True) + 1e-8) * 0.7,
    )
    a_tr = np.clip(pi_a + rng.normal(0, 0.15, size=(N_tr, 2)), -1, 1)
    u_tr = true_delta(phys_tr, a_tr)

    Ws = rng.normal(0, 0.5, size=(16, 64))
    bs = rng.uniform(0, 2 * np.pi, size=(1, 64))
    Wa = rng.normal(0, 1.0, size=(2, 16))
    ba = rng.uniform(0, 2 * np.pi, size=(1, 16))
    Wsa = rng.normal(0, 0.5, size=(18, 128))
    bsa = rng.uniform(0, 2 * np.pi, size=(1, 128))

    # All baselines given fair linear action skip [1, a]
    Phi_static_lin = lambda s, a: np.hstack([np.ones((len(a), 1)), a, np.cos(a @ Wa + ba)])
    Phi_concat_lin = lambda s, a: np.hstack([np.ones((len(a), 1)), a, np.cos(np.concatenate([s, a], axis=-1) @ Wsa + bsa)])

    def Phi_affine_drift(s, a):
        sf = np.cos(s @ Ws + bs)
        inter = (sf[:, :, None] * a[:, None, :]).reshape(len(a), -1)
        return np.hstack([np.ones((len(a), 1)), a, sf, inter])

    def Phi_res_fiber(s, a):
        sf = np.cos(s @ Ws + bs)
        inter = (sf[:, :, None] * a[:, None, :]).reshape(len(a), -1)
        return np.hstack([np.ones((len(a), 1)), a, inter])

    N_ev, K = 400, 64
    ee_e = rng.uniform(-1, 1, size=(N_ev, 2))
    obj_e = ee_e + rng.normal(0, 0.18, size=(N_ev, 2))
    phys_e = np.concatenate([ee_e, obj_e], axis=-1)
    s_e = make_obs(phys_e)
    a_cf = rng.uniform(-1, 1, size=(N_ev, 2))
    u_cf_true = true_delta(phys_e, a_cf)
    a_rand = rng.uniform(-1, 1, size=(N_ev, K, 2))
    s_rep = np.repeat(s_e, K, axis=0)
    phys_rep = np.repeat(phys_e, K, axis=0)
    u_grid_true = true_delta(phys_rep, a_rand.reshape(-1, 2)).reshape(N_ev, K, 4)
    in_c_ev = np.linalg.norm(obj_e - ee_e, axis=-1) <= 0.35

    a_half = rng.uniform(-1, 1, size=(N_ev, K // 2, 2))
    a_sym = np.concatenate([a_half, -a_half], axis=1)

    results = {}

    def eval_W(name: str, fn, W: np.ndarray):
        id_mse = float(np.mean((fn(s_tr, a_tr) @ W - u_tr) ** 2))
        cf_mse = float(np.mean((fn(s_e, a_cf) @ W - u_cf_true) ** 2))
        cf_c = float(np.mean((fn(s_e[in_c_ev], a_cf[in_c_ev]) @ W - u_cf_true[in_c_ev]) ** 2))
        preds = (fn(s_rep, a_rand.reshape(-1, 2)) @ W).reshape(N_ev, K, 4)
        preds_sym = (fn(s_rep, a_sym.reshape(-1, 2)) @ W).reshape(N_ev, K, 4)
        var_fs = float(np.var(preds_sym.mean(axis=1), axis=0).sum())
        var_tot = float(np.var(preds_sym.reshape(-1, 4), axis=0).sum())
        target_u = u_grid_true[:, 0:1, :]
        best_idx = np.argmin(np.linalg.norm(preds - target_u, axis=-1), axis=-1)
        chosen_true = u_grid_true[np.arange(N_ev), best_idx]
        mpc_all = float(np.linalg.norm(chosen_true - target_u[:, 0, :], axis=-1).mean())
        mpc_c = float(np.linalg.norm(chosen_true[in_c_ev] - target_u[in_c_ev, 0, :], axis=-1).mean())
        results[name] = {
            "id_mse": round(id_mse, 6),
            "cf_mse_all": round(cf_mse, 6),
            "cf_mse_contact": round(cf_c, 6),
            "state_shortcut_ratio": round(var_fs / (var_tot + 1e-12), 6),
            "mpc_err_all": round(mpc_all, 5),
            "mpc_err_contact": round(mpc_c, 5),
        }

    F1 = Phi_static_lin(s_tr, a_tr)
    reg1 = np.diag([1e-3] * 3 + [1.0] * (F1.shape[1] - 3))
    eval_W("static_lin_skip", Phi_static_lin, np.linalg.solve(F1.T @ F1 + reg1, F1.T @ u_tr))

    F2 = Phi_concat_lin(s_tr, a_tr)
    for lam in [1.0, 20.0]:
        reg2 = np.diag([1e-3] * 3 + [lam] * (F2.shape[1] - 3))
        eval_W(f"concat_lin_skip_lam{lam}", Phi_concat_lin, np.linalg.solve(F2.T @ F2 + reg2, F2.T @ u_tr))

    Fd = Phi_affine_drift(s_tr, a_tr)
    F3 = Phi_res_fiber(s_tr, a_tr)
    for lam_g in [1.0, 5.0, 20.0]:
        reg_d = np.diag([1e-3] * 3 + [lam_g] * (Fd.shape[1] - 3))
        eval_W(f"affine_drift_eqreg_lam{lam_g}", Phi_affine_drift, np.linalg.solve(Fd.T @ Fd + reg_d, Fd.T @ u_tr))
        reg_f = np.diag([1e-3] * 3 + [lam_g] * (F3.shape[1] - 3))
        eval_W(f"res_fiber_eqreg_lam{lam_g}", Phi_res_fiber, np.linalg.solve(F3.T @ F3 + reg_f, F3.T @ u_tr))

    return {"drift_scale": drift_scale, "seed": seed, "n_train": N_tr, "n_eval": N_ev, "n_contact_eval": int(in_c_ev.sum()), "arms": results}


def main() -> None:
    payload = {
        "topic": "NV501-14",
        "method": "FiberLAWM-JEPA",
        "ogbench_real_correlation": check_real_ogbench_correlation(),
        "fair_microscope_zero_drift": run_fair_microscope(drift_scale=0.0, seed=42),
        "fair_microscope_nonzero_drift": run_fair_microscope(drift_scale=1.0, seed=42),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {OUT_JSON}")
    for key in ["fair_microscope_zero_drift", "fair_microscope_nonzero_drift"]:
        print(f"\n=== {key} ===")
        for k, v in payload[key]["arms"].items():
            print(f"  {k:28s} | ID={v['id_mse']:.5f} | CF={v['cf_mse_all']:.5f} | CFc={v['cf_mse_contact']:.5f} | Short={v['state_shortcut_ratio']:.5f} | MPC={v['mpc_err_all']:.4f} | MPCc={v['mpc_err_contact']:.4f}")


if __name__ == "__main__":
    main()
