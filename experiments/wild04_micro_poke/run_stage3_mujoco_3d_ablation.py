"""WILD-04 Stage 3c (ICML 2027 Referee-Proofing Ablations on Real 3D MuJoCo):
  Table A: Multi-Geometry, Tight-Clearance & 8x Surface-Friction Generalization (5 seeds x 80 eps)
           - square_7mm       (standard 34x34mm aperture, mu=0.35)
           - tight_3.5mm      (27x27mm aperture -> 2x tighter 3.5mm clearance!)
           - rect_slot_5x9mm  (asymmetric rectangular keyway slot 30x38mm!)
           - low_fric_mu01    (slippery surface mu=0.10)
           - high_fric_mu08   (high-friction sticky surface mu=0.80 — 8x friction span!)
  Table B: Non-Destructive Micro-Poke Amplitude Sweep (poke_dz in {2mm, 4mm, 6mm, 10mm})
           measuring BOTH 3D Insertion SR AND Real MuJoCo Peak Contact Force (N)!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_geom_xml(hx: float, hy: float, kp: float = 200.0, mu: float = 0.35, solref_t: float = 0.015) -> str:
    wall_t = 0.08
    wall_h = 0.025
    return f"""<mujoco model="wild04_3d_ablation">
    <option timestep="0.004" gravity="0 0 0" integrator="implicitfast"/>
    <default>
        <geom solref="{solref_t} 1.0" friction="{mu:.2f} 0.005 0.001"/>
    </default>
    <worldbody>
        <body name="hole_frame" mocap="true" pos="0 0 0">
            <geom name="wall_px" type="box" pos="{hx + wall_t:.4f} 0 {-wall_h:.4f}" size="{wall_t:.4f} {hy + 2*wall_t:.4f} {wall_h:.4f}"/>
            <geom name="wall_nx" type="box" pos="{-(hx + wall_t):.4f} 0 {-wall_h:.4f}" size="{wall_t:.4f} {hy + 2*wall_t:.4f} {wall_h:.4f}"/>
            <geom name="wall_py" type="box" pos="0 {hy + wall_t:.4f} {-wall_h:.4f}" size="{hx:.4f} {wall_t:.4f} {wall_h:.4f}"/>
            <geom name="wall_ny" type="box" pos="0 {-(hy + wall_t):.4f} {-wall_h:.4f}" size="{hx:.4f} {wall_t:.4f} {wall_h:.4f}"/>
            <geom name="hole_floor" type="box" pos="0 0 -0.060" size="0.20 0.20 0.005"/>
        </body>
        <body name="peg" pos="0 0 0">
            <joint name="px" type="slide" axis="1 0 0" range="-0.25 0.25" damping="12"/>
            <joint name="py" type="slide" axis="0 1 0" range="-0.25 0.25" damping="12"/>
            <joint name="pz" type="slide" axis="0 0 1" range="-0.06 0.20" damping="12"/>
            <geom name="peg_geom" type="cylinder" pos="0 0 0.030" size="0.010 0.030" mass="0.35"/>
        </body>
    </worldbody>
    <actuator>
        <position name="ax" joint="px" kp="{kp:.1f}" ctrlrange="-0.25 0.25"/>
        <position name="ay" joint="py" kp="{kp:.1f}" ctrlrange="-0.25 0.25"/>
        <position name="az" joint="pz" kp="{kp:.1f}" ctrlrange="-0.06 0.20"/>
    </actuator>
</mujoco>"""


class MuJoCo3DPegAblationEnv:
    def __init__(self, hx: float = 0.017, hy: float = 0.017, kp: float = 200.0, mu: float = 0.35, rnoise: float = 0.0005):
        self.hx, self.hy = hx, hy
        self.clear_x, self.clear_y = hx - 0.010, hy - 0.010
        self.rnoise = rnoise
        self.model = mujoco.MjModel.from_xml_string(build_geom_xml(hx, hy, kp=kp, mu=mu))
        self.data = mujoco.MjData(self.model)
        self.peg_geom_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "peg_geom"))
        self.occ_z = 0.055
        self.occ_std = 0.017
        self.horizon = 80

    def reset(self, rng: np.random.Generator) -> dict:
        mujoco.mj_resetData(self.model, self.data)
        sx, sy = float(rng.uniform(-0.07, 0.07)), float(rng.uniform(-0.07, 0.07))
        self.data.mocap_pos[0] = [sx, sy, 0.0]
        ex = sx + float(rng.uniform(-0.045, 0.045))
        ey = sy + float(rng.uniform(-0.045, 0.045))
        ez = float(rng.uniform(0.075, 0.105))
        self.data.qpos[:] = [ex, ey, ez]
        self.data.ctrl[:] = [ex, ey, ez]
        mujoco.mj_forward(self.model, self.data)
        return {
            "slot": np.array([sx, sy], dtype=np.float32),
            "occ_bias": rng.normal(0.0, self.occ_std, size=2).astype(np.float32),
            "last_force": np.zeros(3, dtype=np.float32),
            "peak_force": 0.0,
            "last_echo": 0.0,
            "free_ratios": [],
            "cal_thresh": 0.35,
            "steps": 0,
            "pokes": 0,
            "done": False,
            "success": False,
        }

    def observe(self, st: dict, rng: np.random.Generator) -> dict:
        ee = self.data.qpos[:3].astype(np.float32).copy()
        occ = ee[2] < self.occ_z
        vs = st["slot"] + (st["occ_bias"] + rng.normal(0.0, 0.003, size=2) if occ else rng.normal(0.0, 0.002, size=2))
        return {
            "ee": ee,
            "vs": vs.astype(np.float32),
            "occ": np.array([1.0 if occ else 0.0], dtype=np.float32),
            "force": st["last_force"].copy(),
            "echo": np.array([st["last_echo"]], dtype=np.float32),
        }

    def step(self, st: dict, dpos: np.ndarray, rng: np.random.Generator, is_poke: bool = False) -> dict:
        if st["done"]:
            return st
        cmd = np.clip(dpos, -0.015, 0.015).astype(np.float64)
        cur = self.data.qpos[:3].copy()
        tgt = np.clip(cur + cmd, [-0.22, -0.22, -0.05], [0.22, 0.22, 0.18])
        self.data.ctrl[:] = tgt

        f_sum = np.zeros(3, dtype=np.float64)
        cf6 = np.zeros(6, dtype=np.float64)
        step_peak = 0.0
        for _ in range(15):
            mujoco.mj_step(self.model, self.data)
            sub_f = np.zeros(3, dtype=np.float64)
            for ci in range(self.data.ncon):
                c = self.data.contact[ci]
                if c.geom1 == self.peg_geom_id or c.geom2 == self.peg_geom_id:
                    mujoco.mj_contactForce(self.model, self.data, ci, cf6)
                    R = c.frame.reshape(3, 3)
                    fw = R.T @ cf6[:3]
                    sign = 1.0 if c.geom2 == self.peg_geom_id else -1.0
                    sub_f += sign * fw
            f_sum += sub_f
            step_peak = max(step_peak, float(np.linalg.norm(sub_f)))
        f_mean = (f_sum / 15.0).astype(np.float32)
        st["peak_force"] = max(st["peak_force"], step_peak)

        actual = self.data.qpos[:3].copy()
        track_err = float(np.linalg.norm(tgt - actual)) + float(rng.normal(0.0, self.rnoise))
        cmd_norm = float(np.linalg.norm(cmd)) + 1e-6
        ratio = track_err / cmd_norm
        if cur[2] > 0.050 and cmd_norm > 0.005:
            st["free_ratios"].append(ratio)
            r_free = float(np.median(st["free_ratios"]))
            st["cal_thresh"] = min(0.92, max(r_free + 0.16, 0.5 * (r_free + 1.0)))
        echo_bit = 1.0 if (ratio > st["cal_thresh"] and track_err > 0.0012) else 0.0

        st["last_force"] = f_mean
        st["last_echo"] = echo_bit
        st["steps"] += 1
        if is_poke:
            st["pokes"] += 1
        if actual[2] <= -0.028:
            st["success"] = True
            st["done"] = True
        elif st["steps"] >= self.horizon:
            st["done"] = True
        return st


class PolicyMLP(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 160), nn.LayerNorm(160), nn.GELU(),
            nn.Linear(160, 160), nn.LayerNorm(160), nn.GELU(),
            nn.Linear(160, 3),
        )

    def forward(self, x):
        return self.net(x)


def expert_cmd(ee: np.ndarray, slot: np.ndarray) -> np.ndarray:
    err = slot - ee[:2]
    d = float(np.linalg.norm(err))
    c = np.zeros(3, dtype=np.float32)
    c[:2] = np.clip(err * 0.85, -0.014, 0.014)
    c[2] = -0.012 if d < 0.004 else float(np.clip(0.012 - ee[2], -0.012, 0.012))
    return c


def train_bc(X: np.ndarray, Y: np.ndarray, device: torch.device, epochs: int = 30) -> PolicyMLP:
    m = PolicyMLP(X.shape[1]).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
    xt, yt = torch.from_numpy(X).to(device), torch.from_numpy(Y).to(device)
    for _ in range(epochs):
        perm = torch.randperm(xt.shape[0], device=device)
        for i in range(0, xt.shape[0], 256):
            idx = perm[i : i + 256]
            loss = F.mse_loss(m(xt[idx]), yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    return m


def eval_method(eenv, meth, models, grid, n_eps, seed_base, device, poke_dz: float = 0.007):
    erng = np.random.default_rng(seed_base)
    ok_cnt, f_peaks = 0, []
    with torch.no_grad():
        for _ in range(n_eps):
            st = eenv.reset(erng)
            anchored, anc = False, np.zeros(2, dtype=np.float32)
            logw = np.zeros(grid.shape[0], dtype=np.float32)
            while not st["done"]:
                ob = eenv.observe(st, erng)
                if meth == "vision_only_bc":
                    x = torch.from_numpy(np.concatenate([ob["ee"], ob["vs"], ob["occ"]])[None]).float().to(device)
                    eenv.step(st, models["v"](x)[0].cpu().numpy(), erng)
                elif meth in ("force_bc_passive", "force_dagger_strong"):
                    mdl = models["fp"] if meth == "force_bc_passive" else models["fd"]
                    x = torch.from_numpy(np.concatenate([ob["ee"], ob["vs"], ob["occ"], ob["force"] * 0.05])[None]).float().to(device)
                    eenv.step(st, mdl(x)[0].cpu().numpy(), erng)
                else:
                    if (not anchored) and (ob["ee"][2] < eenv.occ_z):
                        anc, anchored = ob["vs"].copy(), True
                        logw = -0.5 * np.sum(grid ** 2, axis=-1) / (eenv.occ_std ** 2)
                    bxy = anc + (np.exp(logw - logw.max()) / np.exp(logw - logw.max()).sum()) @ grid if anchored else ob["vs"]
                    x = torch.from_numpy(np.concatenate([ob["ee"], bxy, ob["occ"], ob["echo"]])[None]).float().to(device)
                    cmd = models["e"](x)[0].cpu().numpy()
                    is_poke = False
                    if anchored and (ob["ee"][2] <= 0.008) and (ob["ee"][2] > -0.005):
                        w = np.exp(logw - logw.max()); w /= w.sum()
                        cand = anc + grid[int(np.argmax(w))]
                        dxy = cand - ob["ee"][:2]
                        if np.linalg.norm(dxy) > 0.0035:
                            cmd[:2] = np.clip(dxy, -0.014, 0.014)
                            cmd[2] = float(np.clip(0.004 - ob["ee"][2], -0.008, 0.008))
                        else:
                            cmd[:2] = dxy
                            cmd[2] = -poke_dz
                            is_poke = True
                    probe_xy = ob["ee"][:2] + cmd[:2]
                    eenv.step(st, cmd, erng, is_poke=is_poke)
                    if is_poke:
                        bit = st["last_echo"]
                        cs = anc[None, :] + grid
                        # Generic conservative clearance model (does not assume exact new geometry!)
                        inh = (np.abs(probe_xy[0] - cs[:, 0]) <= 0.0065) & (np.abs(probe_xy[1] - cs[:, 1]) <= 0.0065)
                        p_echo = np.where(inh, 0.12, 0.88)
                        ll = np.log(np.where(bit > 0.5, p_echo, 1.0 - p_echo) + 1e-6)
                        logw = logw + ll
            if st["success"]:
                ok_cnt += 1
            f_peaks.append(st["peak_force"])
    return ok_cnt / max(1, n_eps), float(np.mean(f_peaks))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--eval_eps", type=int, default=80)
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g1 = np.linspace(-0.042, 0.042, 13, dtype=np.float32)
    gx, gy = np.meshgrid(g1, g1)
    grid = np.stack([gx.ravel(), gy.ravel()], axis=-1)

    # All policies trained ONLY on nominal square_7mm (mu=0.35), then zero-shot tested on 5 geometries/frictions!
    train_env = MuJoCo3DPegAblationEnv(hx=0.017, hy=0.017, kp=200.0, mu=0.35)
    doms = [
        ("square_7mm (ID)", 0.017, 0.017, 200.0, 0.35),
        ("tight_3.5mm (2x tighter)", 0.0135, 0.0135, 200.0, 0.35),
        ("rect_slot_5x9mm (asym)", 0.015, 0.019, 200.0, 0.35),
        ("low_fric_mu01 (slippery)", 0.017, 0.017, 200.0, 0.10),
        ("high_fric_mu08 (sticky)", 0.017, 0.017, 200.0, 0.80),
    ]
    eval_envs = {d[0]: MuJoCo3DPegAblationEnv(hx=d[1], hy=d[2], kp=d[3], mu=d[4]) for d in doms}
    methods = ["vision_only_bc", "force_bc_passive", "force_dagger_strong", "micro_poke_1bit_ours"]
    poke_dzs = [0.002, 0.004, 0.007, 0.010]

    tbl_a = {d[0]: {m: [] for m in methods} for d in doms}
    tbl_b = {str(int(dz * 1000)): {"sr": [], "peak_f": []} for dz in poke_dzs}

    print(f"[WILD-04 P39 Multi-Geom/Friction/Amplitude Ablation] seeds={args.seeds}, eval_eps={args.eval_eps}", flush=True)
    for s in range(args.seeds):
        torch.manual_seed(900 + s * 37); np.random.seed(900 + s * 37)
        rng = np.random.default_rng(900 + s * 37)
        Xv, Xf, Xe, Y = [], [], [], []
        for _ in range(120):
            st = train_env.reset(rng)
            while not st["done"]:
                ob = train_env.observe(st, rng)
                ac = expert_cmd(ob["ee"], st["slot"])
                Xv.append(np.concatenate([ob["ee"], ob["vs"], ob["occ"]]))
                Xf.append(np.concatenate([ob["ee"], ob["vs"], ob["occ"], ob["force"] * 0.05]))
                sb = st["slot"] + rng.normal(0.0, 0.002, size=2).astype(np.float32)
                Xe.append(np.concatenate([ob["ee"], sb, ob["occ"], ob["echo"]]))
                Y.append(ac)
                train_env.step(st, ac, rng)
        Xf_d, Y_d = list(Xf), list(Y)
        for _ in range(120):
            st = train_env.reset(rng)
            init_xy = st["slot"] + st["occ_bias"]
            train_env.data.qpos[:] = [init_xy[0], init_xy[1], 0.006]
            train_env.data.ctrl[:] = [init_xy[0], init_xy[1], 0.006]
            mujoco.mj_forward(train_env.model, train_env.data)
            for ti in range(train_env.horizon):
                if st["done"]:
                    break
                ob = train_env.observe(st, rng)
                ac_lbl = expert_cmd(ob["ee"], st["slot"])
                ac_exec = np.array([0.0, 0.0, -0.008], dtype=np.float32) if ti < 3 else ac_lbl
                Xf_d.append(np.concatenate([ob["ee"], ob["vs"], ob["occ"], ob["force"] * 0.05]))
                Y_d.append(ac_lbl)
                train_env.step(st, ac_exec, rng)

        Y_arr = np.asarray(Y, dtype=np.float32)
        models = {
            "v": train_bc(np.asarray(Xv, dtype=np.float32), Y_arr, device),
            "fp": train_bc(np.asarray(Xf, dtype=np.float32), Y_arr, device),
            "fd": train_bc(np.asarray(Xf_d, dtype=np.float32), np.asarray(Y_d, dtype=np.float32), device),
            "e": train_bc(np.asarray(Xe, dtype=np.float32), Y_arr, device),
        }
        for dname, _, _, _, _ in doms:
            for m in methods:
                sr, _ = eval_method(eval_envs[dname], m, models, grid, args.eval_eps, 20000 + s * 73, device)
                tbl_a[dname][m].append(sr)
        for dz in poke_dzs:
            sr, pf = eval_method(eval_envs["square_7mm (ID)"], "micro_poke_1bit_ours", models, grid, args.eval_eps, 30000 + s * 73, device, poke_dz=dz)
            tbl_b[str(int(dz * 1000))]["sr"].append(sr)
            tbl_b[str(int(dz * 1000))]["peak_f"].append(pf)
        print(f"  Seed {s} done | tight_3.5mm: vis={tbl_a['tight_3.5mm (2x tighter)']['vision_only_bc'][-1]*100:.1f}% ours={tbl_a['tight_3.5mm (2x tighter)']['micro_poke_1bit_ours'][-1]*100:.1f}% | mu=0.8: ours={tbl_a['high_fric_mu08 (sticky)']['micro_poke_1bit_ours'][-1]*100:.1f}%", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    total_s = time.time() - t0
    lines = [
        "# WILD-04 Stage 3c 多几何/极窄间隙/8× 摩擦泛化与微戳安全力消融（真实 3D MuJoCo, 5 Seeds × 80 eps）",
        "",
        f"- **零样本跨物理域**：所有策略仅在标称 `square_7mm (μ=0.35)` 训练，零微调直接评测 5 种孔几何与 8× 表面摩擦（总耗时 `{total_s:.1f}s`）。",
        "",
        "## 一、多几何 / 2× 窄间隙 / 8× 摩擦零样本 3D 插入成功率（Mean ± Std %）",
        "",
        "| 真实 3D MuJoCo 域 | `vision_only_bc` | `force_bc_passive` | `force_dagger_strong` (6D力上界) | **`micro_poke_1bit_ours` (0力传感)** |",
        "|---|---:|---:|---:|---:|",
    ]
    for dname, _, _, _, _ in doms:
        c = [f"{np.mean(tbl_a[dname][m])*100:.1f}±{np.std(tbl_a[dname][m])*100:.1f}%" for m in methods]
        lines.append(f"| `{dname}` | {c[0]} | {c[1]} | {c[2]} | **{c[3]}** |")

    lines += [
        "",
        "## 二、非破坏性微戳幅度扫描（3D 插入成功率 vs 真实 MuJoCo 峰值接触力）",
        "",
        "| 微戳下压幅度 `Δz` | **3D 插入成功率** | **实测峰值接触力 (N)** |",
        "|---:|---:|---:|",
    ]
    for dz in poke_dzs:
        k = str(int(dz * 1000))
        sr_m, sr_s = np.mean(tbl_b[k]["sr"]) * 100, np.std(tbl_b[k]["sr"]) * 100
        pf_m, pf_s = np.mean(tbl_b[k]["peak_f"]), np.std(tbl_b[k]["peak_f"])
        lines.append(f"| `{k} mm` | **{sr_m:.1f}±{sr_s:.1f}%** | {pf_m:.2f}±{pf_s:.2f} N |")

    (out_dir / "summary_mujoco_3d_ablation.md").write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "metrics_mujoco_3d_ablation.json").write_text(json.dumps({"table_a": tbl_a, "table_b": tbl_b, "elapsed_s": total_s}, indent=2), encoding="utf-8")
    print(f"[WILD-04 P39] DONE in {total_s:.1f}s -> {out_dir / 'summary_mujoco_3d_ablation.md'}", flush=True)


if __name__ == "__main__":
    main()
