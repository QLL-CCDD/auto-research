#!/usr/bin/env python3
"""0-GPU verification for NV501-14 (FiberLAWM-JEPA):
1) Real OGBench visual-cube-single-play-v0-val.npz state->action linear predictability R^2 & lag-1 autocorrelation.
2) Contact-switching Functional-ANOVA Microscope comparing Static phi(a), Naive Concat([s,a]),
   Affine + Drift b(s), and Residual Control-Fiber b0 + (G0 + Delta G(s)) a with exact f_S(s) === 0.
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


def run_functional_anova_microscope(seed: int = 42) -> dict:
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
        return np.concatenate([d_ee, d_obj], axis=-1)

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

    Phi_static = lambda s, a: np.hstack([np.ones((len(a), 1)), np.cos(a @ Wa + ba)])
    Phi_concat = lambda s, a: np.hstack([np.ones((len(a), 1)), np.cos(np.concatenate([s, a], axis=-1) @ Wsa + bsa)])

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

    F1 = Phi_static(s_tr, a_tr)
    eval_W("static_phi_a", Phi_static, np.linalg.solve(F1.T @ F1 + 1e-2 * np.eye(F1.shape[1]), F1.T @ u_tr))

    F2 = Phi_concat(s_tr, a_tr)
    for lam in [0.01, 1.0, 10.0]:
        eval_W(f"naive_concat_lam{lam}", Phi_concat, np.linalg.solve(F2.T @ F2 + lam * np.eye(F2.shape[1]), F2.T @ u_tr))

    Fd = Phi_affine_drift(s_tr, a_tr)
    eval_W("affine_with_drift_bs", Phi_affine_drift, np.linalg.solve(Fd.T @ Fd + 0.1 * np.eye(Fd.shape[1]), Fd.T @ u_tr))

    F3 = Phi_res_fiber(s_tr, a_tr)
    for lam_g in [1.0, 5.0, 20.0]:
        reg = np.diag([1e-3] * 3 + [lam_g] * (F3.shape[1] - 3))
        eval_W(f"res_fiber_lamdG{lam_g}", Phi_res_fiber, np.linalg.solve(F3.T @ F3 + reg, F3.T @ u_tr))

    return {"seed": seed, "n_train": N_tr, "n_eval": N_ev, "n_contact_eval": int(in_c_ev.sum()), "arms": results}


def main() -> None:
    payload = {
        "topic": "NV501-14",
        "method": "FiberLAWM-JEPA",
        "ogbench_real_correlation": check_real_ogbench_correlation(),
        "functional_anova_microscope": run_functional_anova_microscope(42),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {OUT_JSON}")
    print("OGBench R^2(s->a) mean:", payload["ogbench_real_correlation"].get("linear_r2_state_to_action_mean"))
    for k, v in payload["functional_anova_microscope"]["arms"].items():
        print(f"  {k:24s} -> {v}")


if __name__ == "__main__":
    main()
