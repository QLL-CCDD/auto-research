"""Zero-dependency repository and runtime path helpers for controller_v14."""

from pathlib import Path

CODE_REL = Path("scripts", "controller_v14")
RUNTIME_REL = Path("_scratch", "codex_a2r_physics_20261218", "controller_v14")


def find_repo_root(start=None):
    """Locate the auto-research repository root regardless of whether code lives in scripts/ or _scratch/."""
    here = (Path(start) if start is not None else Path(__file__)).resolve()
    if here.is_file():
        here = here.parent
    for cand in (here, *here.parents):
        if (cand / "scripts" / "offline_queue" / "gpu_queue.py").is_file() or (cand / ".git").exists():
            return cand
    parts = here.parts
    for idx in range(len(parts) - 1, 0, -1):
        if parts[idx] in ("_scratch", "scripts"):
            return Path(*parts[:idx])
    return here.parents[1] if len(here.parents) > 1 else here


def runtime_root(start=None):
    """Return the runtime state directory under _scratch/ without committing live state into scripts/."""
    return find_repo_root(start) / RUNTIME_REL
