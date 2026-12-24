"""Antigravity `run_workflow` entrypoint for resumable P-Accept blind review (atomic per-task cache)."""
import importlib.util
import pathlib

_repo = pathlib.Path(args.get("repo_root") or r"C:\Users\33539\Desktop\auto\auto-research").resolve()
_runner_path = _repo / "scripts" / "p_accept_subagent_runner.py"
_spec = importlib.util.spec_from_file_location("p_accept_subagent_runner", _runner_path)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

_res = await _mod.execute_resumable_workflow(args, agent=agent, parallel=parallel, phase=phase, log=log)
print(_res["head"])
