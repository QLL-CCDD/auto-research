"""Inspect AirfRANS package API, VTK mixed tri+quad mesh cells, and C_L/C_D computation."""
from __future__ import annotations

import inspect
import json
import os
from pathlib import Path

import airfrans as af
import numpy as np
import pyvista as pv


def main() -> None:
    print("airfrans version:", getattr(af, "__version__", "unknown"))
    print("airfrans file:", af.__file__)
    print("=== af.dataset.download ===")
    print(inspect.getsource(af.dataset.download))
    print("=== af.dataset.load ===")
    print(inspect.getsource(af.dataset.load))
    print("=== Simulation.force_coefficient ===")
    if hasattr(af, "Simulation"):
        sim_cls = af.Simulation
    else:
        from airfrans.simulation import Simulation as sim_cls
    for attr in ("__init__", "force_coefficient", "airfoil_position", "inlet_velocity"):
        if hasattr(sim_cls, attr):
            print(f"--- Simulation.{attr} ---")
            try:
                print(inspect.getsource(getattr(sim_cls, attr)))
            except Exception as e:
                print("cannot get source:", e)


if __name__ == "__main__":
    main()
