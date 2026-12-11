"""CPU kinematic feasibility of the insert chain into the microwave cavity (no simulation)."""
import sys, re, math, itertools
import numpy as np
sys.path.insert(0, sys.argv[1])
from a2r.benchmark.bimanual_rl.harness import motion_planner as mp
from a2r.benchmark.bimanual_rl import workstation as ws

TXT = open(sys.argv[2]).read()
BOXES = []
for m in re.finditer(r'def Cube "(\w+)".*?\{(.*?)\n\s*\}', TXT.split('over "Door"')[0], re.S):
    f = lambda k: np.array([float(v) for v in re.search(k + r' = \((.*?)\)', m[2])[1].split(',')])
    BOXES.append((m[1], f('xformOp:translate'), f('xformOp:scale') / 2))
DOOR90 = ('door90', np.array([-0.236, -0.345, 0.146]), np.array([0.014, 0.183, 0.121]))

def scene(px, py):
    s = mp.Scene3D()
    for n, c, h in BOXES + [DOOR90, ('tray', np.array([-0.0615, 0.0095, 0.0596]), np.array([0.10, 0.10, 0.004]))]:
        s.add_aligned_box(n, (px + c[1], py - c[0], c[2]), (h[1], h[0], h[2]))
    s.add_aligned_box('table', (0.3, 0.0, -0.05), (1.0, 1.2, 0.05))
    return s

def rot(theta, psi, roll):
    h = np.array([math.cos(psi), math.sin(psi), 0.0])
    a = math.cos(theta) * h + np.array([0, 0, -math.sin(theta)])
    x = roll * (math.sin(theta) * h + np.array([0, 0, math.cos(theta)]))
    return np.stack([x, np.cross(a, x), a], axis=1), h

BASE = np.array(ws.RIGHT_BASE_POS)
planner = mp.RobotArmPlanner(base_pos=BASE, gripper_cmd=0.005)
R_PINCH, Z_PINCH, TOP = 0.0615, 0.048, 0.0636

def rot_side(theta, psi, roll):
    """Lateral-wall pinch: closing horizontal (radial at the side wall), approach pitched down along the insert heading."""
    h = np.array([math.cos(psi), math.sin(psi), 0.0])
    lat = np.array([-h[1], h[0], 0.0])
    a = math.cos(theta) * h + np.array([0, 0, -math.sin(theta)])
    x = roll * lat
    return np.stack([x, np.cross(a, x), a], axis=1), h, lat

def chain(px, py, theta, psi, roll, s, side=0, phi=0.0, back=0.0, pl=None):
    planner_ = pl or planner
    c = np.array([px + 0.0095, py + 0.0615])
    if side:
        R, h, lat = rot_side(theta, psi, roll)
        a, x = R[:, 2], R[:, 0]
        x = x * math.cos(phi) + np.cross(a, x) * math.sin(phi)
        R = np.stack([x, np.cross(a, x), a], axis=1)
        place = np.array([c[0], c[1], TOP + Z_PINCH]) + side * R_PINCH * lat
    else:
        R, h = rot(theta, psi, roll)
        place = np.array([c[0], c[1], TOP + Z_PINCH]) - R_PINCH * h
    place = place - np.array([back, 0, 0])
    high = place + [0, 0, 0.015]
    front = px - 0.1505
    out = high - [c[0] - (front - 0.085), 0, 0]
    way = [out, high, place]
    q, margins, why = None, [], None
    for i, (p0, p1) in enumerate(zip(way[:-1], way[1:])):
        n = max(2, int(np.linalg.norm(p1 - p0) / 0.02) + 1)
        for t in np.linspace(0, 1, n):
            p = p0 + (p1 - p0) * t
            r = planner_.kin.solve_ik(p, R, q_seed=q, num_restarts=12 if q is None else 2)
            if not r['success']:
                return None, f'ik seg{i} t={t:.2f}'
            q = np.asarray(r['q'])
            d = planner_.check_arm_config(s, q, check_self_collision=False)
            if d['collisions']:
                return None, f'col seg{i} t={t:.2f} {d["collisions"][:2]}'
            margins.append(float(np.min(np.minimum(q - planner_.q_min, planner_.q_max - q))))
    return min(margins), 'ok'

def planner_at(pivot, yaw):
    """Rotate the right base by -yaw about the oven pivot so the oven stays axis-aligned."""
    c, s_ = math.cos(-yaw), math.sin(-yaw)
    d = BASE[:2] - pivot
    xy = pivot + np.array([c * d[0] - s_ * d[1], s_ * d[0] + c * d[1]])
    return mp.RobotArmPlanner(base_pos=(xy[0], xy[1], 0.0), base_quat_wxyz=(math.cos(yaw / 2), 0, 0, -math.sin(yaw / 2)), gripper_cmd=0.005)
