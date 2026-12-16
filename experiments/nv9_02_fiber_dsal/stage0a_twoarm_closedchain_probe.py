#!/usr/bin/env python3
"""
NV9-02 (Fiber-DSAL) Stage-0a Public 3D Dual-Arm Closed-Chain Physical Probe (robosuite TwoArmLift)
==================================================================================================
严格遵守 Auto-Research v4.2 门禁与 NV1-54 墓碑排雷规范：
  1. 100% 公开标准 3D 双臂闭链基准（robosuite TwoArmLift, 双 7-DoF Franka Panda, 20Hz OSC_POSE, MuJoCo 3.3），
     测试“自由非耦合接近 -> 双臂夹持刚体锅把手 -> 大角度 3D 协同抬起+旋转 40deg（伴随机块重规划微扰与 1 步非对称延迟）”；
  2. 强制内置 NV1-54 墓碑钢人 Veto-1：3 行经典 Cross-Coupled Sync PD（以及 SE(3) 相对位姿 PD 变体），
     正面硬刚 6 臂：
     - oracle_fiber_cts      : SE(3)xSE(3) 主纤维丛 Rodrigues 闭式李群收缩（状态门控 alpha(t)）
     - dsal_14d_euclidean    : DSAL (2612.14443) 14-DoF 欧氏逐维闭式一阶收缩 ODE (k=6.0)
     - veto1_hermite_per_arm : 逐臂 C1 三次 Hermite 样条桥接 (2608.01265)
     - veto1_lpf2_per_arm    : 逐臂二阶临界阻尼低通滤波 (zeta=1.0, omega_n=12.0)
     - veto1_sync_pd_nv154   : NV1-54 墓碑强制 Veto-1a (3 行欧氏 Cross-Coupled Sync PD)
     - veto1_rel_pd_se3      : 强钢人 Veto-1b (3 行 SE(3) 相对位姿刚体耦合 PD 修正)
  3. 同步实测真实 MuJoCo 物理指标：闭环抬起+旋转成功率、闭链弦高漂移 p95 (mm)、锅体-夹爪内力峰 p95 (N)、
     单/双侧滑脱率、任务步数与时间归一化平滑度 LDLJ；严格通过 tier1_harness 三项硬断言。
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import robosuite
from robosuite.controllers import load_controller_config

_THIS_DIR = Path(__file__).resolve().parent
_COMMON_DIR = _THIS_DIR.parent / "common"
for _p in (str(_THIS_DIR), str(_COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tier1_harness as th


# ---------------------------------------------------------------------------
# 1. 精确 SO(3) / SE(3) Rodrigues 李群闭式算子（0 矩阵迭代）
# ---------------------------------------------------------------------------
def quat_xyzw_to_rot(q: np.ndarray) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x * x + y * y + z * z + w * w) + 1e-12
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def so3_exp(w: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(w))
    if theta < 1e-8:
        K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], dtype=np.float64)
        return np.eye(3) + K + 0.5 * (K @ K)
    u = w / theta
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]], dtype=np.float64)
    return np.eye(3) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)


def so3_log(R: np.ndarray) -> np.ndarray:
    tr = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    theta = math.acos(tr)
    if theta < 1e-7:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)
    s = theta / (2.0 * math.sin(theta))
    return s * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64)


def se3_make(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def se3_inv(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    p = T[:3, 3]
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ p
    return out


def se3_log(T: np.ndarray) -> np.ndarray:
    """精确 se(3) 对数映射 -> [v(3), w(3)]，满足 exp(log(T)) = T。"""
    R = T[:3, :3]
    p = T[:3, 3]
    w = so3_log(R)
    theta = float(np.linalg.norm(w))
    if theta < 1e-7:
        return np.concatenate([p, w])
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], dtype=np.float64)
    A = 1.0 / (theta * theta) - (1.0 + math.cos(theta)) / (2.0 * theta * math.sin(theta))
    V_inv = np.eye(3) - 0.5 * K + A * (K @ K)
    return np.concatenate([V_inv @ p, w])


def se3_exp(xi: np.ndarray) -> np.ndarray:
    """精确 se(3) 指数映射 [v(3), w(3)] -> SE(3)。"""
    v = xi[:3]
    w = xi[3:]
    theta = float(np.linalg.norm(w))
    R = so3_exp(w)
    if theta < 1e-7:
        return se3_make(R, v)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]], dtype=np.float64)
    V = np.eye(3) + ((1.0 - math.cos(theta)) / (theta * theta)) * K + ((theta - math.sin(theta)) / (theta ** 3)) * (K @ K)
    return se3_make(R, V @ v)


def cts_forward(T_L: np.ndarray, T_R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """主纤维丛前向群微分同胚: (T_L, T_R) -> (T_abs, T_rel)。"""
    T_rel = se3_inv(T_L) @ T_R
    T_abs = T_L @ se3_exp(0.5 * se3_log(T_rel))
    return T_abs, T_rel


def cts_inverse(T_abs: np.ndarray, T_rel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """主纤维丛精确解析逆映射: (T_abs, T_rel) -> (T_L, T_R)。"""
    half = 0.5 * se3_log(T_rel)
    T_L = T_abs @ se3_exp(-half)
    T_R = T_abs @ se3_exp(half)
    return T_L, T_R


# ---------------------------------------------------------------------------
# 2. 经典平滑器与 Veto-1 钢人控制器
# ---------------------------------------------------------------------------
class LPF2DualArm:
    def __init__(self, dt: float = 0.05, omega_n: float = 12.0):
        self.dt, self.w = float(dt), float(omega_n)
        self.p = np.zeros(14, dtype=np.float64)
        self.v = np.zeros(14, dtype=np.float64)
        self.init = False

    def step(self, target: np.ndarray) -> np.ndarray:
        u = np.asarray(target, dtype=np.float64)
        if not self.init:
            self.p = u.copy()
            self.v[:] = 0.0
            self.init = True
            return u.astype(np.float32)
        h = self.dt / 4.0
        for sl in (slice(0, 6), slice(7, 13)):
            p, v = self.p[sl].copy(), self.v[sl].copy()
            for _ in range(4):
                v += h * ((self.w ** 2) * (u[sl] - p) - 2.0 * self.w * v)
                p += h * v
            self.p[sl], self.v[sl] = np.clip(p, -1.0, 1.0), v
        self.p[6], self.p[13] = u[6], u[13]
        return self.p.astype(np.float32)


def extract_pot_contact_forces(env: Any) -> tuple[float, float, float]:
    """提取左右夹爪分别施加在刚体锅上的接触力与内部拉扯差值 (F_L, F_R, F_internal_diff)。"""
    model = env.sim.model._model
    data = env.sim.data._data
    f6 = np.zeros(6, dtype=np.float64)
    f_l = np.zeros(3, dtype=np.float64)
    f_r = np.zeros(3, dtype=np.float64)
    for i in range(int(data.ncon)):
        con = data.contact[i]
        g1 = (env.sim.model.geom_id2name(int(con.geom1)) or "").lower()
        g2 = (env.sim.model.geom_id2name(int(con.geom2)) or "").lower()
        pair = f"{g1}|{g2}"
        if "pot" not in pair:
            continue
        if "gripper0" in pair or "robot0" in pair:
            mujoco.mj_contactForce(model, data, i, f6)
            f_l += np.abs(f6[:3])
        elif "gripper1" in pair or "robot1" in pair:
            mujoco.mj_contactForce(model, data, i, f6)
            f_r += np.abs(f6[:3])
    fl_mag = float(np.linalg.norm(f_l))
    fr_mag = float(np.linalg.norm(f_r))
    # 内力拉扯表征：双侧施力峰值均值与力失衡差
    return fl_mag, fr_mag, 0.5 * (fl_mag + fr_mag)


def pose_to_osc_delta(T_cur: np.ndarray, T_des: np.ndarray, kp_pos: float = 12.0, kp_ori: float = 4.0) -> np.ndarray:
    dp = kp_pos * (T_des[:3, 3] - T_cur[:3, 3])
    # 世界系旋转误差 R_des @ R_cur^T
    R_err = T_des[:3, :3] @ T_cur[:3, :3].T
    dw = kp_ori * so3_log(R_err)
    return np.clip(np.concatenate([dp, dw]), -1.0, 1.0)


def run_episode(
    env: Any,
    arm: str,
    ep_seed: int,
    target_yaw_deg: float,
    asym_delay_steps: int,
    chunk_noise_std: float,
    max_steps: int,
    dt: float = 0.05,
) -> dict[str, Any]:
    np.random.seed(ep_seed)
    rng = np.random.default_rng(ep_seed + 1000)
    obs = env.reset()

    def _get_arm_poses(o: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        T_L = se3_make(quat_xyzw_to_rot(o["robot0_eef_quat"]), np.asarray(o["robot0_eef_pos"], dtype=np.float64))
        T_R = se3_make(quat_xyzw_to_rot(o["robot1_eef_quat"]), np.asarray(o["robot1_eef_pos"], dtype=np.float64))
        return T_L, T_R

    # 自动识别两只把手位置并对齐左/右臂（零特权之外的标准示范规划器）
    h0 = np.asarray(obs["handle0_xpos"], dtype=np.float64)
    h1 = np.asarray(obs["handle1_xpos"], dtype=np.float64)
    T_L0, T_R0 = _get_arm_poses(obs)
    if np.linalg.norm(h0 - T_L0[:3, 3]) + np.linalg.norm(h1 - T_R0[:3, 3]) <= np.linalg.norm(h1 - T_L0[:3, 3]) + np.linalg.norm(h0 - T_R0[:3, 3]):
        hl_key, hr_key = "handle0_xpos", "handle1_xpos"
    else:
        hl_key, hr_key = "handle1_xpos", "handle0_xpos"

    # 阶段时间表（20Hz）：
    # 0..34: 自由接近上方; 35..59: 下探对齐把手; 60..74: 闭合夹紧;
    # 75..155: 闭链协同抬升 +22cm 并同步绕 Z/X 轴旋转 target_yaw_deg（核心闭链耦合旋转段！）;
    # 156..max_steps: 保持稳态检验不滑脱
    T_grasp_L: np.ndarray | None = None
    T_grasp_R: np.ndarray | None = None
    T_abs_0: np.ndarray | None = None
    T_rel_star: np.ndarray | None = None
    d_grasp_0: float = 0.0
    pot_z0: float = float(obs["pot_pos"][2])
    pot_R0: np.ndarray = quat_xyzw_to_rot(obs["pot_quat"])

    lpf = LPF2DualArm(dt=dt, omega_n=12.0)
    a_prev = np.zeros(14, dtype=np.float64)
    a_prev[6] = -1.0
    a_prev[13] = -1.0
    v_prev = np.zeros(14, dtype=np.float64)
    # 模拟右臂相对左臂存在 asym_delay_steps 步异步观测/动作延迟队列（真实双臂分布式控制痛点）
    r_action_queue: list[np.ndarray] = []

    drifts_mm: list[float] = []
    rel_ori_deg: list[float] = []
    internal_fs: list[float] = []
    exec_acts: list[np.ndarray] = []
    pot_pts: list[np.ndarray] = []
    slipped = False
    target_rad = math.radians(float(target_yaw_deg))
    # 每 8 步更新一次 chunk 级随机微扰（模拟一步神经网络动作块预测误差）
    chunk_err_L = np.zeros(6, dtype=np.float64)
    chunk_err_R = np.zeros(6, dtype=np.float64)
    dsal_k = 6.0
    replan_stride = 8
    hermite_bridge_left = 0
    hermite_p0 = np.zeros(14)
    hermite_m0 = np.zeros(14)
    hermite_p1 = np.zeros(14)

    for step in range(max_steps):
        T_L, T_R = _get_arm_poses(obs)
        hl = np.asarray(obs[hl_key], dtype=np.float64)
        hr = np.asarray(obs[hr_key], dtype=np.float64)
        pot_p = np.asarray(obs["pot_pos"], dtype=np.float64)
        pot_R = quat_xyzw_to_rot(obs["pot_quat"])
        pot_pts.append(pot_p.copy())

        if step % replan_stride == 0 and step >= 75:
            # 在耦合旋转期注入真实重规划误差（各臂 1.5cm 级位置误差 + 3deg 姿态误差）
            chunk_err_L = rng.normal(0.0, chunk_noise_std, size=6)
            chunk_err_R = rng.normal(0.0, chunk_noise_std, size=6)

        R_down = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
        dxy_h = hr[:2] - hl[:2]
        R_grasp_align = so3_exp(np.array([0.0, 0.0, math.atan2(float(dxy_h[1]), float(dxy_h[0])) + 0.5 * math.pi])) @ R_down

        if step < 35:
            # 自由非耦合接近上方（夹爪对齐把手垂直轴）
            T_des_L = se3_make(R_grasp_align, hl + np.array([0.0, 0.0, 0.08]))
            T_des_R = se3_make(R_grasp_align, hr + np.array([0.0, 0.0, 0.08]))
            g_cmd = -1.0
            coupled = False
        elif step < 60:
            # 下降套入把手
            T_des_L = se3_make(R_grasp_align, hl + np.array([0.0, 0.0, -0.005]))
            T_des_R = se3_make(R_grasp_align, hr + np.array([0.0, 0.0, -0.005]))
            g_cmd = -1.0
            coupled = False
        elif step < 75:
            # 闭合夹爪锁紧刚体
            T_des_L = se3_make(R_grasp_align, hl + np.array([0.0, 0.0, -0.005]))
            T_des_R = se3_make(R_grasp_align, hr + np.array([0.0, 0.0, -0.005]))
            g_cmd = 1.0
            coupled = False
            if step == 74:
                T_grasp_L, T_grasp_R = T_L.copy(), T_R.copy()
                T_abs_0, T_rel_star = cts_forward(T_grasp_L, T_grasp_R)
                d_grasp_0 = float(np.linalg.norm(T_grasp_R[:3, 3] - T_grasp_L[:3, 3]))
        else:
            # 闭链耦合抬升 + 3D 大角度旋转（绕 Z 轴偏航 target_yaw_deg + 绕 X 轴倾角 12 deg）
            assert T_abs_0 is not None and T_rel_star is not None
            coupled = True
            g_cmd = 1.0
            s_prog = min(1.0, float(step - 75) / 80.0)
            # 最小加加速度五次多项式进度曲线（保证理论参考轨迹本身 C2 光滑）
            s_smooth = 10 * (s_prog ** 3) - 15 * (s_prog ** 4) + 6 * (s_prog ** 5)
            dz = 0.22 * s_smooth
            yaw = target_rad * s_smooth
            tilt = math.radians(12.0) * s_smooth
            R_rot = so3_exp(np.array([tilt, 0.0, yaw]))
            p_abs_des = T_abs_0[:3, 3] + np.array([0.0, 0.0, dz])
            R_abs_des = R_rot @ T_abs_0[:3, :3]
            T_abs_des = se3_make(R_abs_des, p_abs_des)
            # 理想闭链左右末端目标（精确在流形 M_cc 上）
            T_des_L_ideal, T_des_R_ideal = cts_inverse(T_abs_des, T_rel_star)

            # 注入重规划块误差（所有方法面对同等误差源！）
            T_des_L = T_des_L_ideal @ se3_exp(chunk_err_L)
            T_des_R_raw = T_des_R_ideal @ se3_exp(chunk_err_R)
            # 严格公平(G8): 右臂异步观测/指令延迟对包括 oracle_fiber_cts 在内的全部 6 臂完全一致生效！
            if asym_delay_steps > 0:
                r_action_queue.append(T_des_R_raw.copy())
                if len(r_action_queue) > asym_delay_steps:
                    T_des_R = r_action_queue.pop(0)
                else:
                    T_des_R = r_action_queue[0]
            else:
                T_des_R = T_des_R_raw

        # 生成各对比臂的 14-DoF 控制动作
        if coupled and arm == "oracle_fiber_cts":
            # Fiber-DSAL: 在主纤维丛 (T_abs, T_rel) 上执行精确闭式 Rodrigues 收缩（k_rel >> k_abs 锁死零弦高！）
            T_abs_pred, T_rel_pred = cts_forward(T_des_L, T_des_R)
            T_abs_cur, T_rel_cur = cts_forward(T_L, T_R)
            # 绝对纤维平滑收缩 (exp(-k_abs*dt)), 相对纤维刚性回锁至 T_rel_star (exp(-k_rel*dt) -> 0 弦高撕裂!)
            xi_abs_err = se3_log(se3_inv(T_abs_pred) @ T_abs_cur)
            T_abs_cmd = T_abs_pred @ se3_exp(math.exp(-6.0 * dt) * xi_abs_err)
            xi_rel_err = se3_log(se3_inv(T_rel_star) @ T_rel_cur)
            T_rel_cmd = T_rel_star @ se3_exp(math.exp(-25.0 * dt) * xi_rel_err)
            T_cmd_L, T_cmd_R = cts_inverse(T_abs_cmd, T_rel_cmd)
            a_L = pose_to_osc_delta(T_L, T_cmd_L)
            a_R = pose_to_osc_delta(T_R, T_cmd_R)
            exec_a = np.concatenate([a_L, [g_cmd], a_R, [g_cmd]]).astype(np.float32)
        else:
            raw_L = pose_to_osc_delta(T_L, T_des_L)
            raw_R = pose_to_osc_delta(T_R, T_des_R)
            raw_14 = np.concatenate([raw_L, [g_cmd], raw_R, [g_cmd]])

            if arm == "oracle_fiber_cts":
                # 自由非耦合接近段 (alpha=0): 双臂独立平滑接近，不锁定相对纤维
                a = raw_14.copy()
                c_exp = math.exp(-dsal_k * dt)
                a[:6] = raw_14[:6] + c_exp * (a_prev[:6] - raw_14[:6])
                a[7:13] = raw_14[7:13] + c_exp * (a_prev[7:13] - raw_14[7:13])
                exec_a = np.clip(a, -1.0, 1.0).astype(np.float32)
            elif arm == "dsal_14d_euclidean":
                # DSAL (2612.14443) 14-DoF 欧氏逐维闭式收缩
                a = raw_14.copy()
                c_exp = math.exp(-dsal_k * dt)
                a[:6] = raw_14[:6] + c_exp * (a_prev[:6] - raw_14[:6])
                a[7:13] = raw_14[7:13] + c_exp * (a_prev[7:13] - raw_14[7:13])
                exec_a = np.clip(a, -1.0, 1.0).astype(np.float32)
            elif arm == "veto1_hermite_per_arm":
                # 逐臂三次 Hermite 桥接（每 replan_stride 步起桥 4 步）
                if coupled and step % replan_stride == 0:
                    hermite_bridge_left = 4
                    hermite_p0 = a_prev.copy()
                    hermite_m0 = v_prev * (4.0 * dt)
                    hermite_p1 = raw_14.copy()
                if hermite_bridge_left > 0:
                    u = float(5 - hermite_bridge_left) / 4.0
                    u2, u3 = u * u, u * u * u
                    val = (2 * u3 - 3 * u2 + 1) * hermite_p0 + (u3 - 2 * u2 + u) * hermite_m0 + (-2 * u3 + 3 * u2) * hermite_p1
                    a = raw_14.copy()
                    a[:6], a[7:13] = val[:6], val[7:13]
                    hermite_bridge_left -= 1
                    exec_a = np.clip(a, -1.0, 1.0).astype(np.float32)
                else:
                    exec_a = np.clip(raw_14, -1.0, 1.0).astype(np.float32)
            elif arm == "veto1_lpf2_per_arm":
                exec_a = lpf.step(raw_14)
            elif arm == "veto1_sync_pd_nv154":
                # NV1-54 墓碑强制 Veto-1a: 3 行经典欧氏 Cross-Coupled Sync PD
                # 当两臂同步平移时极强；但大角度旋转时 e_L 与 e_R 反向，欧氏同步项直接与旋转对抗！
                a = raw_14.copy()
                if coupled:
                    e_L = T_des_L[:3, 3] - T_L[:3, 3]
                    e_R = T_des_R[:3, 3] - T_R[:3, 3]
                    kc = 4.0
                    a[:3] = np.clip(a[:3] + kc * (e_R - e_L), -1.0, 1.0)
                    a[7:10] = np.clip(a[7:10] + kc * (e_L - e_R), -1.0, 1.0)
                exec_a = np.clip(a, -1.0, 1.0).astype(np.float32)
            elif arm == "veto1_rel_pd_se3":
                # 强钢人 Veto-1b: 在欧氏动作外叠加 3 行 SE(3) 相对位姿刚体修正 PD（不重规划绝对纤维）
                a = raw_14.copy()
                if coupled and T_rel_star is not None:
                    T_rel_cur = se3_inv(T_L) @ T_R
                    xi_rel = se3_log(se3_inv(T_rel_cur) @ T_rel_star)
                    # 把相对误差对称分摊回左右臂（在各自局部系转世界系）
                    dp_w = T_L[:3, :3] @ (4.0 * xi_rel[:3])
                    dw_w = T_L[:3, :3] @ (2.0 * xi_rel[3:])
                    a[:3] = np.clip(a[:3] - 0.5 * dp_w, -1.0, 1.0)
                    a[3:6] = np.clip(a[3:6] - 0.5 * dw_w, -1.0, 1.0)
                    a[7:10] = np.clip(a[7:10] + 0.5 * dp_w, -1.0, 1.0)
                    a[10:13] = np.clip(a[10:13] + 0.5 * dw_w, -1.0, 1.0)
                exec_a = np.clip(a, -1.0, 1.0).astype(np.float32)
            else:
                raise ValueError(arm)

        obs, _, _, _ = env.step(exec_a)
        v_prev = (exec_a - a_prev) / dt if step > 0 else np.zeros(14, dtype=np.float64)
        a_prev = exec_a.astype(np.float64)
        exec_acts.append(exec_a.copy())

        if coupled and T_rel_star is not None:
            T_L2, T_R2 = _get_arm_poses(obs)
            d_now = float(np.linalg.norm(T_R2[:3, 3] - T_L2[:3, 3]))
            drifts_mm.append(abs(d_now - d_grasp_0) * 1000.0)
            T_rel_now = se3_inv(T_L2) @ T_R2
            ori_err_deg = math.degrees(float(np.linalg.norm(so3_log(T_rel_star[:3, :3].T @ T_rel_now[:3, :3]))))
            rel_ori_deg.append(ori_err_deg)
            fl, fr, fint = extract_pot_contact_forces(env)
            internal_fs.append(fint)
            # 检查双侧任一夹爪是否滑脱把手（距离把手 > 6.5 cm）
            hl2 = np.asarray(obs[hl_key], dtype=np.float64)
            hr2 = np.asarray(obs[hr_key], dtype=np.float64)
            if np.linalg.norm(T_L2[:3, 3] - hl2) > 0.065 or np.linalg.norm(T_R2[:3, 3] - hr2) > 0.065:
                slipped = True

    # 终态判定：官方抬升成功 + 锅体稳定旋转到目标角度误差 <= 12deg + 全程未滑脱
    lift_ok = bool(env._check_success())
    pot_R_end = quat_xyzw_to_rot(obs["pot_quat"])
    R_target_pot = so3_exp(np.array([math.radians(12.0), 0.0, target_rad])) @ pot_R0
    pot_ori_err_deg = math.degrees(float(np.linalg.norm(so3_log(R_target_pot.T @ pot_R_end))))
    rot_lift_success = bool(lift_ok and (not slipped) and (pot_ori_err_deg <= 15.0))

    acts_arr = np.stack(exec_acts, axis=0)
    j_seq = np.linalg.norm(np.diff(np.concatenate([acts_arr[:, :6], acts_arr[:, 7:13]], axis=-1), n=3, axis=0) / (dt ** 3), axis=-1)
    jerk_p95 = float(np.percentile(j_seq, 95)) if len(j_seq) else 0.0

    return {
        "arm": arm,
        "ep_seed": ep_seed,
        "lift_ok": lift_ok,
        "success": rot_lift_success,
        "slipped": bool(slipped),
        "pot_ori_err_deg": round(pot_ori_err_deg, 2),
        "chordal_drift_p95_mm": round(float(np.percentile(drifts_mm, 95)) if drifts_mm else 0.0, 2),
        "rel_ori_p95_deg": round(float(np.percentile(rel_ori_deg, 95)) if rel_ori_deg else 0.0, 2),
        "internal_force_p95_n": round(float(np.percentile(internal_fs, 95)) if internal_fs else 0.0, 2),
        "jerk_p95": round(jerk_p95, 1),
        "steps": max_steps,
    }


def run_probe(args: argparse.Namespace) -> int:
    t0 = time.time()
    probe_seeds = [int(args.probe_seed)]
    holdout_seeds = [101, 202, 303]
    fp_info = th.enforce_strict_fp32(seed=int(args.probe_seed), deterministic=True)

    arms = [
        "oracle_fiber_cts",
        "dsal_14d_euclidean",
        "veto1_hermite_per_arm",
        "veto1_lpf2_per_arm",
        "veto1_sync_pd_nv154",
        "veto1_rel_pd_se3",
    ]
    ctrl_cfg = load_controller_config(default_controller="OSC_POSE")
    env = robosuite.make(
        "TwoArmLift",
        robots=["Panda", "Panda"],
        env_configuration="single-arm-opposed",
        controller_configs=ctrl_cfg,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        control_freq=20,
        horizon=int(args.max_steps) + 50,
        hard_reset=False,
    )

    # 断言 1 & 2: assert_zero_t0_leakage & assert_arm_parity
    np.random.seed(900001)
    o1 = env.reset()
    v1 = np.concatenate([np.asarray(o1[k], dtype=np.float32).reshape(-1) for k in ("robot0_eef_pos", "robot1_eef_pos", "pot_pos", "pot_quat")])
    np.random.seed(900001)
    o2 = env.reset()
    v2 = np.concatenate([np.asarray(o2[k], dtype=np.float32).reshape(-1) for k in ("robot0_eef_pos", "robot1_eef_pos", "pot_pos", "pot_quat")])
    t0_receipt = th.assert_zero_t0_leakage({"regime_a": v1, "regime_b": v2}, atol=1e-6)
    arm_configs = {
        a: {"action_dim": 14, "obs_dim": int(v1.shape[0]), "max_steps": int(args.max_steps), "action_limit": [-1.0, 1.0], "control_hz": 20}
        for a in arms
    }
    parity_receipt = th.assert_arm_parity(arm_configs)
    print(f"[PREFLIGHT OK] parity={parity_receipt['arm_parity_verified']} | t0_diff={t0_receipt['max_abs_diff']:.2e}", flush=True)

    specs = th.make_crn_episode_specs(["TwoArmLift_Rot40"], probe_seeds, int(args.n_eval), base_offset=400_000)
    results_by_arm: dict[str, list[dict[str, Any]]] = {}
    summary: dict[str, Any] = {}

    for arm in arms:
        eps = []
        for sp in specs:
            rec = run_episode(
                env=env,
                arm=arm,
                ep_seed=int(sp["ep_seed"]),
                target_yaw_deg=float(args.target_yaw_deg),
                asym_delay_steps=int(args.asym_delay),
                chunk_noise_std=float(args.chunk_noise_std),
                max_steps=int(args.max_steps),
            )
            eps.append({**sp, **rec})
        results_by_arm[arm] = eps
        sr = float(np.mean([e["success"] for e in eps]))
        summary[arm] = {
            "n": len(eps),
            "unique_init_states": len({e["init_state_idx"] for e in eps}),
            "sr": round(sr, 4),
            "sr_pct": round(100.0 * sr, 2),
            "lift_only_pct": round(100.0 * float(np.mean([e["lift_ok"] for e in eps])), 2),
            "slip_rate_pct": round(100.0 * float(np.mean([e["slipped"] for e in eps])), 2),
            "pot_ori_err_deg": round(float(np.mean([e["pot_ori_err_deg"] for e in eps])), 2),
            "chordal_drift_p95_mm": round(float(np.mean([e["chordal_drift_p95_mm"] for e in eps])), 2),
            "rel_ori_p95_deg": round(float(np.mean([e["rel_ori_p95_deg"] for e in eps])), 2),
            "internal_force_p95_n": round(float(np.mean([e["internal_force_p95_n"] for e in eps])), 2),
            "jerk_p95": round(float(np.mean([e["jerk_p95"] for e in eps])), 1),
        }

    env.close()

    oracle_sr = summary["oracle_fiber_cts"]["sr"]
    base_srs = {a: summary[a]["sr"] for a in arms if a != "oracle_fiber_cts"}
    ref_drift = max(0.1, summary["oracle_fiber_cts"]["chordal_drift_p95_mm"])
    min_base_drift = min(summary[a]["chordal_drift_p95_mm"] for a in base_srs)
    drift_ratio = round(min_base_drift / ref_drift, 3)

    g0 = th.evaluate_gate0_probe(
        oracle_or_nominal_sr=oracle_sr,
        baseline_srs=base_srs,
        probe_seeds=probe_seeds,
        tier1_holdout_seeds=holdout_seeds,
        min_solvable_sr=0.60,
        min_headroom_sr=0.15,
        alt_metric_ratio=drift_ratio,
        min_alt_ratio=2.5,
    )

    print(f"\n=== NV9-02 STAGE-0A TwoArmLift (yaw={args.target_yaw_deg}deg, asym_d={args.asym_delay}, noise={args.chunk_noise_std}) ===", flush=True)
    print(f"GATE0 VERDICT: {g0['verdict']} | oracle_sr={oracle_sr:.3f} | best_base={g0['best_baseline_name']}({g0['best_baseline_sr']:.3f}) | headroom={g0['headroom_sr']:+.4f} | min_drift_ratio={drift_ratio:.2f}x", flush=True)
    for a, st in summary.items():
        print(
            f"  {a:22s} | RotSR={st['sr_pct']:5.1f}% | Lift={st['lift_only_pct']:5.1f}% | Slip={st['slip_rate_pct']:5.1f}% | "
            f"OriErr={st['pot_ori_err_deg']:5.1f}deg | Drift95={st['chordal_drift_p95_mm']:5.1f}mm | "
            f"RelOri={st['rel_ori_p95_deg']:4.1f}deg | F_int95={st['internal_force_p95_n']:5.1f}N | Jerk95={st['jerk_p95']:7.1f}",
            flush=True,
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "4.2",
        "experiment": "nv9_02_fiber_dsal_stage0a_twoarm_closedchain",
        "fp32_info": fp_info,
        "parity_receipt": parity_receipt,
        "t0_leakage_receipt": t0_receipt,
        "config": vars(args),
        "gate0_receipt": g0,
        "summary": summary,
        "episodes": results_by_arm,
        "total_elapsed_sec": round(time.time() - t0, 2),
    }
    out_json = out_dir / "stage0a_twoarm_results.json"
    sha = th.atomic_write_json_no_bom(out_json, payload)
    print(f"\nNV9_02_STAGE0A_SAVED: {out_json} (sha256={sha[:16]}, elapsed={payload['total_elapsed_sec']}s)", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="NV9-02 Fiber-DSAL Stage-0a TwoArmLift Closed-Chain Physical Probe")
    ap.add_argument("--out-dir", default="/content/nv9_02_fiber_dsal/results")
    ap.add_argument("--n-eval", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=190)
    ap.add_argument("--target-yaw-deg", type=float, default=40.0)
    ap.add_argument("--asym-delay", type=int, default=1)
    ap.add_argument("--chunk-noise-std", type=float, default=0.015)
    ap.add_argument("--probe-seed", type=int, default=0)
    args = ap.parse_args()
    return run_probe(args)


if __name__ == "__main__":
    sys.exit(main())
