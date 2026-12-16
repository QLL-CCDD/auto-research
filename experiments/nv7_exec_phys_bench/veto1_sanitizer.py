#!/usr/bin/env python3
"""
Veto-1 Trivial Steelman Baseline: Universal 25-Line Default Physics Sanitizer.

Implements the canonical static MJCF 'default sanitizer' template a reviewer would ask about:
shrinks timestep to 0.002, adds solver iterations, sets condim=6 + standard solref/solimp +
uniform friction=1.0, adds default armature/damping to hinge/slide joints, clears contact margin,
and sets standard +-20 N*m forcerange.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Any


def universal_25line_physics_sanitizer(broken_xml: str, broken_pred: dict[str, Any]) -> dict[str, Any]:
    root = ET.fromstring(broken_xml)
    opt = root.find("option")
    if opt is None:
        opt = ET.SubElement(root, "option")
    opt.set("timestep", "0.002")
    opt.set("integrator", "implicitfast")
    opt.set("iterations", "80")
    for g in root.iter("geom"):
        if g.attrib.get("contype") != "0":
            g.set("condim", "6")
            g.set("solref", "0.015 1.0")
            g.set("solimp", "0.9 0.95 0.001")
            g.set("friction", "1.0 0.005 0.0001")
            if "margin" in g.attrib:
                g.set("margin", "0.0")
    for j in root.iter("joint"):
        if j.attrib.get("type", "hinge") in ("hinge", "slide"):
            j.set("armature", "0.05")
            j.set("damping", "2.0")
    for a in root.iter("position"):
        a.set("forcerange", "-20 20")
    return {"modified_xml": ET.tostring(root, encoding="unicode"), "predicate_ops": {}}
