"""#1013 expected bank initialisation distribution (seconds, CPU). Ranges are read from the task YAML and drawn the same
way spec_env does (uniform; scene_se2 about the nominal oven pose; bowl relative to the oven).  With an expert-trace npz
it also shows where rows would come from along the trajectory (the bank takes rows evenly over 10 time deciles)."""
import argparse
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib import font_manager as fm

ap = argparse.ArgumentParser()
ap.add_argument("spec")
ap.add_argument("out")
ap.add_argument("--traces")
ap.add_argument("--bases", default="0,0.28,0,-0.28", help="left x,y,right x,y")
a = ap.parse_args()
font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
fm.fontManager.addfont(font)
plt.rcParams["font.family"] = fm.FontProperties(fname=font).get_name()
plt.rcParams["axes.unicode_minus"] = False

S = yaml.safe_load(open(a.spec))
rng = np.random.default_rng(0)
N = 10000
U = lambda r: rng.uniform(r[0], r[1], N)
se2 = S["placement"]["scene_se2"]
ov, bw = S["init"]["oven"], S["init"]["bowl"]
x, y, yaw = ov["x"] + U(se2["x"]), ov["y"] + U(se2["y"]), ov["yaw_rad"] + U(se2["yaw_rad"])
bx, by = U(bw["x"]), U(bw["y"])
c, s = np.cos(yaw), np.sin(yaw)
bowl = np.stack([x + c * bx - s * by, y + s * bx + c * by], 1)
door = U(S["objects"][0]["articulation"]["joints"]["door"]["init_deg"])
lx, ly, rx, ry = map(float, a.bases.split(","))


def w(i, lxy):
    """oven-frame point -> world xy for sample i"""
    return np.array([x[i] + c[i] * lxy[0] - s[i] * lxy[1], y[i] + s[i] * lxy[0] + c[i] * lxy[1]])


n_col = 4 if a.traces else 3
fig, ax = plt.subplots(2, n_col, figsize=(4.6 * n_col, 8.6))
p = ax[0, 0]
for i in range(0, 240):
    body = np.array([w(i, q) for q in ((-0.24, -0.18), (0.24, -0.18), (0.24, 0.18), (-0.24, 0.18), (-0.24, -0.18))])
    p.plot(body[:, 1], body[:, 0], color="0.55", lw=0.3, alpha=0.18)
    t = math.radians(door[i])
    tip = w(i, (-0.232 + 0.366 * math.cos(t), -0.162 - 0.366 * math.sin(t)))
    p.plot(tip[1], tip[0], ".", color="tab:red", ms=2.5)
p.plot(bowl[::10, 1], bowl[::10, 0], ".", color="tab:blue", ms=1)
for bx_, by_, name in ((lx, ly, "左臂底座"), (rx, ry, "右臂底座")):
    p.add_patch(plt.Circle((by_, bx_), 0.15, fill=False, ls="--", color="k"))
    p.plot(by_, bx_, "ks")
    p.annotate(name, (by_, bx_), fontsize=8)
p.set_aspect("equal")
p.invert_xaxis()
p.set_title("俯视（240 样本）：灰=机身 红=门自由端 蓝=碗")
p.set_xlabel("世界 y (m)")
p.set_ylabel("世界 x (m)")


def hist(p, v, title, xlabel):
    p.hist(v, bins=30, color="tab:blue", alpha=0.8)
    p.set_title(title)
    p.set_xlabel(xlabel)


hist(ax[0, 1], door, f"门起始开角 {door.min():.0f}–{door.max():.0f}°（均匀）", "deg")
p = ax[0, 2]
p.hist2d(y, x, bins=30, cmap="Blues")
p.invert_xaxis()
p.set_aspect("equal")
p.set_title(f"机身原点 x {x.min():.2f}–{x.max():.2f}，y {y.min():.2f}–{y.max():.2f}")
p.set_xlabel("世界 y (m)")
p.set_ylabel("世界 x (m)")
d = np.degrees(yaw)
hist(ax[1, 0], d, f"机身偏航 {d.min():.0f}…{d.max():.0f}°", "deg")
p = ax[1, 1]
p.plot(bx[::5] * 100, by[::5] * 100, ".", ms=1.5)
p.plot(-6.15, 0.95, "k+", ms=12)
p.add_patch(plt.Circle((-6.15, 0.95), 5.0, fill=False, ls="--", color="k"))
p.set_aspect("equal")
p.set_title("碗在机身系的位置（虚线=转盘心 5 cm）")
p.set_xlabel("cm")
p.set_ylabel("cm")
hist(ax[1, 2], rng.uniform(bw["yaw_rad"][0], bw["yaw_rad"][1], N) * 180 / math.pi, "碗偏航 ±180°", "deg")

if a.traces:
    z = np.load(a.traces)
    ids = [int(k[2:]) for k in z.files if k.startswith("ok") and str(z[k]) == "success"]
    qi = int(np.argmax([z[f"q{ids[0]}"][0, j] for j in range(z[f"q{ids[0]}"].shape[1])]))
    angle, phase = [[] for _ in range(10)], [[] for _ in range(10)]
    for i in ids:
        q = np.degrees(z[f"q{i}"][:, qi])
        for k, idx in enumerate(np.array_split(np.arange(len(q)), 10)):
            angle[k] += list(q[idx])
            phase[k] += list(z[f"phase{i}"][idx])
    p = ax[0, 3]
    p.boxplot(angle, whis=(0, 100))
    p.set_title(f"专家轨迹各时间十分位的门角（{len(ids)} 条成功）")
    p.set_xlabel("时间十分位（建库按它均分行数）")
    p.set_ylabel("门角 deg")
    p = ax[1, 3]
    names = sorted({n for ph in phase for n in ph})
    bottom = np.zeros(10)
    for n in names:
        v = np.array([ph.count(n) / len(ph) for ph in phase])
        p.bar(range(1, 11), v, bottom=bottom, label=n)
        bottom += v
    p.legend(fontsize=8)
    p.set_title("各十分位所处阶段")
    p.set_xlabel("时间十分位")

fig.suptitle("#1013 关微波炉门 · 预计起点库初始化分布（未建库；双臂从 Home 起）")
fig.tight_layout()
fig.savefig(a.out, dpi=115)
print("ok", a.out)
