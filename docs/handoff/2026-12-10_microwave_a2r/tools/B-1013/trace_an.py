import sys, math
import numpy as np, torch
sys.path.insert(0, "/root/autodl-tmp/qll/issue1013/reach")
import workstation as ws
import reach_scan_1013 as R

t = torch.load(sys.argv[1], map_location="cpu", weights_only=False)[0]
f = t["frames"]
steps = [int(v) for v in sys.argv[2:]]
names = ("l2-l3", "l3-l4", "l4-l5", "l5-l6", "l6-gb", "gb-tcp")
for i in steps:
    x = f[min(i, len(f) - 1)]
    q = x["right/joint_pos"].numpy()[:6].astype(float)
    root = x["extra/art/oven/root"].numpy()[:7]
    oq = x["extra/art/oven/q"].numpy()
    Rm = ws.quat_to_rotmat(root[3:7])
    _, rot, lp, _ = ws.fk_piperx_links(q, base_pos=R.RIGHT)
    local = (lp - root[:3]) @ Rm
    door = math.degrees(float(oq[np.argmax(np.abs(oq))]))
    d, n = R.door_axes(door)
    out = []
    for name, (a, b, r) in zip(names, R.SEGS):
        pts = local[a] + (local[b] - local[a]) * np.linspace(0, 1, 9)[:, None]
        rel = pts - np.array([R.HINGE[0], R.HINGE[1], 0.0])
        s, u, z = rel @ d, rel @ n, pts[:, 2]
        dd = np.sqrt(np.maximum(np.maximum(-s, s - R.DOOR_LEN), 0) ** 2 + np.maximum(np.maximum(R.DOOR_Y[0] - u, u - R.DOOR_Y[1]), 0) ** 2
                     + np.maximum(np.maximum(R.DOOR_Z[0] - z, z - R.DOOR_Z[1]), 0) ** 2) - r
        body = np.linalg.norm(np.maximum(np.maximum(R.BODY_LO - pts, pts - R.BODY_HI), 0), axis=-1) - r
        out.append(f"{name} door {1000*dd.min():.0f} body {1000*body.min():.0f}")
    tcp = local[7]; rel = tcp - np.array([R.HINGE[0], R.HINGE[1], 0.0])
    zax = Rm.T @ rot[:, 2]
    print(f"step {i}: door {door:.1f} tcp s={rel@d:.3f} u={rel@n:.3f} z={tcp[2]:.3f} zax(d,n,z)=({zax@d:.2f},{zax@n:.2f},{zax[2]:.2f})"
          f" q={np.round(q,2).tolist()} root_xy={np.round(root[:2],3).tolist()}")
    print("   ", "; ".join(out))
