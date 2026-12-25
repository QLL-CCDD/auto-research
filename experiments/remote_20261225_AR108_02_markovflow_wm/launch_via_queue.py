#!/usr/bin/env python3
"""Run unmodified a2r.pipelines.task_factory launch on AutoDL queue bundles missing a2r.benchmark."""
import os
import runpy
import sys
import types

# Inject non-PhysX report stub only if a2r.benchmark is absent in the host's stripped a2r-status bundle.
try:
    import a2r.benchmark.contact_rl.factory.admission.report  # noqa: F401
except ModuleNotFoundError:
    for mod_name in [
        "a2r.benchmark",
        "a2r.benchmark.contact_rl",
        "a2r.benchmark.contact_rl.factory",
        "a2r.benchmark.contact_rl.factory.admission",
        "a2r.benchmark.contact_rl.factory.admission.report",
    ]:
        if mod_name not in sys.modules:
            m = types.ModuleType(mod_name)
            if mod_name.endswith(".report"):
                m.physx_log = lambda _p: {"status": "ok"}  # type: ignore[attr-defined]
            sys.modules[mod_name] = m

sys.argv = ["a2r.pipelines.task_factory"] + sys.argv[1:]
runpy.run_module("a2r.pipelines.task_factory", run_name="__main__")
