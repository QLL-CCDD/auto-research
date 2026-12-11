"""#1013: is the series-shared oven pose reachable for pushing the open door shut (rich contact set, CPU)."""
import itertools, json, math, sys
import numpy as np
import workstation as ws
import reach_scan_1013 as R

THETAS = (100.0, 90.0, 80.0, 70.0, 60.0, 45.0, 30.0, 15.0, 1.0)
RHOS, ZS = (0.15, 0.22, 0.31, 0.36), (0.12, 0.19, 0.245, 0.265)
PITCHES, SWINGS = (0.0, 30.0, 55.0, 80.0), (-45.0, 0.0, 45.0, 70.0, 90.0)


def contact(theta, rho, z, pitch, swing):
    d, n = R.door_axes(theta)
    p = np.array([R.HINGE[0], R.HINGE[1], z]) + rho * d + (R.DOOR_Y[0] - 0.006) * n
    a, b = math.radians(pitch), math.radians(swing)
    flat = math.cos(b) * n - math.sin(b) * d          # swing > 0: the hand comes from the free edge toward the hinge
    zax = math.cos(a) * flat + math.sin(a) * np.array([0.0, 0.0, -1.0])
    xax = np.cross(np.array([0.0, 0.0, 1.0]), flat)
    xax /= np.linalg.norm(xax)
    return p, np.column_stack([xax, np.cross(zax, xax), zax])


def main(out):
    rng = np.random.default_rng(0)
    poses = [(x, y, math.radians(w)) for x in (0.57, 0.62, 0.67) for y in (-0.17, -0.14, -0.11) for w in (-102, -90, -78)]
    choices = list(itertools.product(RHOS, ZS, PITCHES, SWINGS))
    Rs = np.stack([R.rz(w) for *_, w in poses])
    org = np.array([[x, y, 0.0] for x, y, _ in poses])
    P, C = len(poses), len(choices)
    feas = np.zeros((P, C, len(THETAS)), bool)
    for ti, th in enumerate(THETAS):
        cp = [contact(th, *c) for c in choices]
        p = np.stack([c[0] for c in cp])
        rot = np.stack([c[1] for c in cp])
        pw = (org[:, None, :] + np.einsum("pij,cj->pci", Rs, p)).reshape(-1, 3)
        rw = np.einsum("pij,cjk->pcik", Rs, rot).reshape(-1, 3, 3)
        ids = np.flatnonzero(np.linalg.norm(pw - R.RIGHT - np.array([0, 0, 0.12]), axis=1) < 0.85)
        ok, q = R.ik_batch(pw[ids] - R.RIGHT, rw[ids], rng)
        ids, q = ids[ok], q[ok]
        _, _, lpts, _ = ws.fk_piperx_links(q, base_pos=R.RIGHT)
        pts, rad = R.seg_points(lpts)
        pi = ids // C
        local = np.einsum("nkj,njl->nkl", pts - org[pi][:, None, :], Rs[pi])
        good = (R.clearance(local, rad, th) > -0.006) & (lpts[:, 2:7, 2].min(axis=1) > 0.03)
        flat = np.zeros(P * C, bool)
        flat[ids[good]] = True
        feas[:, :, ti] = flat.reshape(P, C)
        print(f"theta {th}: reachable {len(ids)} clear {int(good.sum())}; poses with any contact "
              f"{int(feas[:, :, ti].any(1).sum())}/{P}; nominal pose choices {int(feas[13, :, ti].sum())}", flush=True)
    for start in (45.0, 60.0, 80.0, 100.0):
        need = [i for i, a in enumerate(THETAS) if a <= start]
        one = feas[:, :, need].all(2).any(1)
        anyc = feas[:, :, need].any(1).all(1)
        print(f"start {start}: poses with one fixed contact for the whole arc {int(one.sum())}/{P}; "
              f"with contact allowed to change {int(anyc.sum())}/{P}; nominal fixed {bool(one[13])} change {bool(anyc[13])}")
    nom = feas[13]
    best = np.argsort(-nom.sum(1))[:5]
    for c in best:
        print("nominal best", choices[c], [THETAS[i] for i in np.flatnonzero(nom[c])])
    np.savez(out, feas=feas, choices=np.array(choices), poses=np.array(poses), thetas=np.array(THETAS))


if __name__ == "__main__":
    main(sys.argv[1])
