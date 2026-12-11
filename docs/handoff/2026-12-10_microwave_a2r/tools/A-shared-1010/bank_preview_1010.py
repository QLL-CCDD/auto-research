"""CPU preview of the reset-bank initial distribution for #1010 (spec placement box + the gate-2 expert traces)."""
import sys, collections, numpy as np, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
F = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"
font_manager.fontManager.addfont(F)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=F).get_name()
plt.rcParams["axes.unicode_minus"] = False
rng = np.random.default_rng(0)
N = 8000
x = rng.uniform(0.56, 0.80, N); y = rng.uniform(-0.56, -0.20, N); yaw = np.radians(rng.uniform(-142, -112, N))
c, s = np.cos(yaw), np.sin(yaw)
def world(lx, ly):
    return x + c * lx - s * ly, y + s * lx + c * ly
button = world(0.188, -0.186)
hinge = world(-0.232, -0.162)
traces = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
qs = np.concatenate([np.stack([f["extra/art/oven/q"].numpy() for f in e["frames"]]) for e in traces])
door_col = int(np.argmax(qs.max(0) - qs.min(0)))
phases = [m["phase"] for e in traces for m in e["meta"]]
door = np.degrees(np.concatenate([np.stack([f["extra/art/oven/q"].numpy() for f in e["frames"]])[:, door_col] for e in traces]))
order = ["press_button", "hook_door", "pull_door", "release_and_retreat"]
lab = {"press_button": "按键（reach：Home 起）", "hook_door": "跨门缘（pregrasp）", "pull_door": "拉门并推到全开（pregrasp）", "release_and_retreat": "撤离（near）"}
col = {"press_button": "#2a78c2", "hook_door": "#119944", "pull_door": "#d9822b", "release_and_retreat": "#8a4fbf"}
cnt = collections.Counter(phases); tot = sum(cnt.values())
fig, ax = plt.subplots(2, 2, figsize=(14, 11), dpi=110)
a = ax[0, 0]
for (px, py), cc, lb in (((x, y), "#888888", "微波炉机身中心"), (button, "#119944", "开门键面"), (hinge, "#d9822b", "铰链")):
    a.scatter(py, px, s=2, c=cc, label=lb, alpha=0.35)
for by, lb in ((0.28, "左臂底座"), (-0.28, "右臂底座")):
    a.plot(by, 0, "ks"); a.text(by, -0.04, lb, ha="center")
a.set_xlim(0.45, -0.85); a.set_ylim(-0.08, 0.95); a.set_aspect("equal"); a.legend(loc="upper left", fontsize=8)
a.set_title("起点分布俯视图（8000 次按规格采样）"); a.set_xlabel("y (m)"); a.set_ylabel("x 前方 (m)")
a = ax[0, 1]
a.hist(np.degrees(yaw), bins=24, color="#888888"); a.set_title("微波炉偏航（-142°…-112°）"); a.set_xlabel("度")
a = ax[1, 0]
bins = np.arange(0, 100, 5)
for k in order:
    d = door[[p == k for p in phases]]
    if len(d): a.hist(d, bins=bins, alpha=0.7, color=col[k], label=lab[k])
a.set_title("门角在专家轨迹中的分布（3 条轨迹的全部帧，初始门关）"); a.set_xlabel("门开角（度）"); a.set_ylabel("帧数"); a.legend(fontsize=8)
a = ax[1, 1]
v = [cnt[k] / tot * 100 for k in order]
a.bar(range(4), v, color=[col[k] for k in order]); a.set_xticks(range(4)); a.set_xticklabels(["按键\nreach", "跨门缘\npregrasp", "拉/推门\npregrasp", "撤离\nnear"], fontsize=9)
for i, t in enumerate(v): a.text(i, t + 0.5, f"{t:.0f}%", ha="center")
a.set_title("轨迹时间占比（≈ 各起点类型的预计占比）")
fig.suptitle("#1010 打开微波炉门 · 建库前分布预览（拟建 8000 行 v3，augment_held_frac 0.0）", fontsize=14)
fig.tight_layout(); fig.savefig(sys.argv[2])
print(dict(cnt), "door_col", door_col, "door max", door.max().round(1), "button x", button[0].min().round(3), button[0].max().round(3), "y", button[1].min().round(3), button[1].max().round(3))
