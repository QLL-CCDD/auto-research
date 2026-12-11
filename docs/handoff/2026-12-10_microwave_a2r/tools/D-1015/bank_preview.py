"""CPU preview of the reset-bank initial distribution for #1015 (spec placement + the gate-2 expert traces)."""
import sys, numpy as np, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
sys.path.insert(0, "a2r")
from a2r.benchmark.bimanual_rl import workstation as ws

font_manager.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc")
plt.rcParams["font.family"] = font_manager.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc").get_name()
plt.rcParams["axes.unicode_minus"] = False
rng = np.random.default_rng(0)
N = 4000
x = 0.66 + rng.uniform(-0.16, 0.16, N); y = -0.23 + rng.uniform(-0.27, 0.27, N)
yaw = -1.7017 + rng.uniform(-0.6545, 0.6545, N)
c, s = np.cos(yaw), np.sin(yaw)
def world(lx, ly):
    return x + c * lx - s * ly, y + s * lx + c * ly
key = world(0.2027, -0.184)
bowl = world(rng.uniform(-0.0965, -0.0265, N), rng.uniform(-0.0255, 0.0445, N))
fig, ax = plt.subplots(2, 2, figsize=(14, 11), dpi=110)
a = ax[0, 0]
for (px, py), col, lab in (((x, y), "#888888", "微波炉机身中心"), (bowl, "#2a78c2", "碗中心"), (key, "#119944", "启动键面")):
    a.scatter(py, px, s=3, c=col, label=lab, alpha=0.4)
for by, lab in ((0.28, "左臂底座"), (-0.28, "右臂底座")):
    a.plot(by, 0, "ks"); a.text(by, -0.04, lab, ha="center")
a.set_xlim(0.45, -0.85); a.set_ylim(-0.08, 0.82); a.set_aspect("equal"); a.legend(loc="upper left", fontsize=8)
a.set_title("起点分布俯视图（4000 次按规格采样）"); a.set_xlabel("y (m)"); a.set_ylabel("x 前方 (m)")
a = ax[0, 1]
a.hist(np.degrees(yaw), bins=24, color="#888888")
a.set_title("微波炉偏航（-135°…-60°）"); a.set_xlabel("度")
traces = torch.load("v5b/gate2_traces.pt", map_location="cpu", weights_only=True)
names = {"approach_key": ("reach：Home → 键前", "#2a78c2"), "press_key": ("pregrasp：对准并按下", "#119944"),
         "retreat": ("near：松开并撤离", "#d9822b")}
a = ax[1, 0]; count = {k: 0 for k in names}
for i, e in enumerate(traces):
    q = np.stack([f["right/joint_pos"][:6].numpy() for f in e["frames"]])
    tcp = np.stack([np.asarray(ws.fk_piperx(qq)[0]) for qq in q]) + np.array([0.0, -0.28, 0.0])
    ph = [m["phase"] for m in e["meta"]]
    for k, (lab, col) in names.items():
        sel = np.array([p == k for p in ph])
        count[k] += int(sel.sum())
        a.scatter(tcp[sel, 0], tcp[sel, 2], s=6, c=col, label=lab if i == 0 else None)
a.add_patch(plt.Rectangle((key[0].mean(), 0), 0.36, 0.293, color="#cccccc", alpha=0.5))
a.plot(key[0].mean(), 0.1538, "x", c="#119944", ms=10); a.text(key[0].mean() + 0.01, 0.15, "启动键")
a.set_aspect("equal"); a.legend(fontsize=8); a.set_title("右臂 TCP 轨迹侧视（3 条专家轨迹，灰块为名义机身）")
a.set_xlabel("x (m)"); a.set_ylabel("z (m)")
a = ax[1, 1]
tot = sum(count.values())
bars = [count[k] / tot * 100 for k in names]
a.bar([names[k][0] for k in names], bars, color=[names[k][1] for k in names])
for i, v in enumerate(bars):
    a.text(i, v + 0.5, f"{v:.0f}%", ha="center")
a.set_title("轨迹时间占比（≈ 各起点类型的预计占比）"); a.tick_params(axis="x", labelsize=8)
fig.suptitle("#1015 按微波炉启动键 · 建库前分布预览（拟建 8000 行 v3，augment_held_frac 0.0）", fontsize=14)
fig.tight_layout(); fig.savefig("bank_preview.png")
print({k: v for k, v in count.items()}, "key x", key[0].min().round(3), key[0].max().round(3), "y", key[1].min().round(3), key[1].max().round(3))
