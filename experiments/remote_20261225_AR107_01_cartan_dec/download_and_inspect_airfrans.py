"""Download official AirfRANS Scarce + AoA-OOD splits via hf-mirror and inspect mixed VTK cells."""
from __future__ import annotations

import concurrent.futures
import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pyvista as pv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.mesh_dec import build_polygonal_dec_complex, compute_whitney_pinv

BASE_URL = "https://hf-mirror.com/datasets/OneScience-Group/airfrans/resolve/main/data/Dataset"


def download_file(url: str, dst: Path, retries: int = 3) -> Tuple[bool, str]:
    if dst.exists() and dst.stat().st_size > 0:
        return True, "cached"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
                while True:
                    chunk = resp.read(1 << 18)
                    if not chunk:
                        break
                    f.write(chunk)
            tmp.replace(dst)
            return True, "ok"
        except Exception as e:
            if attempt == retries - 1:
                return False, f"{type(e).__name__}: {e}"
            time.sleep(1.0 * (attempt + 1))
    return False, "failed"


def download_sim(root: Path, sim_name: str) -> Tuple[str, bool, str]:
    suffixes = ["_internal.vtu", "_aerofoil.vtp", "_freestream.vtp"]
    for suf in suffixes:
        fname = sim_name + suf
        url = f"{BASE_URL}/{sim_name}/{fname}"
        ok, msg = download_file(url, root / sim_name / fname)
        if not ok:
            return sim_name, False, f"{fname}: {msg}"
    return sim_name, True, "ok"


def inspect_vtk_sim(root: Path, sim_name: str) -> dict:
    from airfrans.simulation import Simulation

    vtu_path = root / sim_name / f"{sim_name}_internal.vtu"
    vtp_path = root / sim_name / f"{sim_name}_aerofoil.vtp"
    grid = pv.read(str(vtu_path))
    surf = pv.read(str(vtp_path))

    cell_types, counts = np.unique(grid.celltypes, return_counts=True)
    type_map = {int(ct): int(c) for ct, c in zip(cell_types, counts)}
    # VTK_TRIANGLE=5, VTK_QUAD=9
    pos = np.asarray(grid.points[:, :2], dtype=np.float64)
    sdf = np.asarray(grid.point_data["implicit_distance"], dtype=np.float64)

    # Extract mixed tri+quad faces from VTU cells array
    cells_flat = np.asarray(grid.cells, dtype=np.int64)
    n_cells = int(grid.n_cells)
    idx = 0
    faces = []
    for _ in range(n_cells):
        k = int(cells_flat[idx])
        faces.append(cells_flat[idx + 1 : idx + 1 + k].tolist())
        idx += 1 + k

    # Also test exact near-field submesh preserving 100% of boundary layer quads (sdf <= 0.6)
    keep_cell = np.array([np.all(sdf[f] <= 0.6) for f in faces], dtype=bool)
    sub_faces_raw = [f for f, keep in zip(faces, keep_cell) if keep]
    used_verts = np.unique(np.concatenate([np.array(f, dtype=np.int64) for f in sub_faces_raw]))
    old_to_new = np.full(len(pos), -1, dtype=np.int64)
    old_to_new[used_verts] = np.arange(len(used_verts), dtype=np.int64)
    sub_pos = pos[used_verts]
    sub_faces = [[int(old_to_new[v]) for v in f] for f in sub_faces_raw]
    t0 = time.perf_counter()
    dec = build_polygonal_dec_complex(sub_pos, sub_faces)
    w_pinv = compute_whitney_pinv(dec["n_v"], dec["edge_src"], dec["edge_dst"], dec["edge_unit"])
    cond_max = float(np.linalg.cond(np.linalg.inv(w_pinv)).max())
    dec_ms = (time.perf_counter() - t0) * 1000.0

    sim = Simulation(root=str(root), name=sim_name)
    (cd, cdp, cdv), (cl, clp, clv) = sim.force_coefficient(reference=True)

    return {
        "sim_name": sim_name,
        "full_n_points": int(grid.n_points),
        "full_n_cells": n_cells,
        "full_cell_types": type_map,
        "surf_n_points": int(surf.n_points),
        "point_data_keys": list(grid.point_data.keys()),
        "inlet_velocity": float(sim.inlet_velocity),
        "angle_of_attack_deg": float(np.degrees(sim.angle_of_attack)),
        "ref_cl": float(cl),
        "ref_cd": float(cd),
        "submesh_sdf06": {
            "n_v": int(dec["n_v"]),
            "n_e": int(dec["n_e"]),
            "n_f": int(dec["n_f"]),
            "n_quads": int(dec["face_is_quad"].sum()),
            "n_tris": int(dec["n_f"] - dec["face_is_quad"].sum()),
            "d1_d0_exactness_err": float(dec["exactness_err"]),
            "whitney_gram_max_cond": cond_max,
            "build_ms": round(dec_ms, 1),
            "edge_len_min": float(dec["edge_len"].min()),
            "edge_len_max": float(dec["edge_len"].max()),
        },
    }


def main() -> None:
    data_root = Path(os.environ.get("AIRFRANS_ROOT", "/home/dengke/qll/ar-exp/AR107-01/airfrans_data/Dataset"))
    data_root.mkdir(parents=True, exist_ok=True)
    manifest_path = data_root / "manifest.json"
    ok, msg = download_file(f"{BASE_URL}/manifest.json", manifest_path)
    if not ok:
        raise RuntimeError(f"Failed to download manifest.json: {msg}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    print("Manifest splits:", {k: len(v) for k, v in manifest.items()}, flush=True)

    # Download Scarce train (200) + full_test (first 100 -> official eval) + aoa_test (all)
    # Using union avoids duplicating overlapping simulations
    scarce_train = manifest["scarce_train"]
    full_test = manifest["full_test"]
    aoa_test = manifest["aoa_test"]
    need_sims = sorted(set(scarce_train) | set(full_test) | set(aoa_test))
    print(f"Downloading union of scarce_train({len(scarce_train)}) + full_test({len(full_test)}) + aoa_test({len(aoa_test)}) = {len(need_sims)} sims...", flush=True)

    t0 = time.perf_counter()
    done = 0
    failed: List[Tuple[str, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(download_sim, data_root, s) for s in need_sims]
        for fut in concurrent.futures.as_completed(futs):
            name, ok_s, msg_s = fut.result()
            done += 1
            if not ok_s:
                failed.append((name, msg_s))
            if done % 50 == 0 or done == len(need_sims):
                print(f"Progress: {done}/{len(need_sims)} ({time.perf_counter()-t0:.1f}s) failed={len(failed)}", flush=True)

    if failed:
        print("FAILED SIMS:", failed[:10], flush=True)
        raise SystemExit(1)

    # Inspect first 3 simulations for exact mixed tri+quad VTK topology & C_L/C_D
    inspections = [inspect_vtk_sim(data_root, s) for s in scarce_train[:3]]
    summary = {
        "manifest_counts": {k: len(v) for k, v in manifest.items()},
        "downloaded_union_count": len(need_sims),
        "download_sec": round(time.perf_counter() - t0, 1),
        "sample_inspections": inspections,
    }
    out_path = Path(__file__).resolve().parent / "results" / "airfrans_vtk_inspection.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
