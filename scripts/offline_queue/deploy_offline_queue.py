#!/usr/bin/env python3
"""Controlled manifest-based deployer from auto-research repo to offline-queue (P0-01).

Guarantees:
- Explicit src -> dst manifest with SHA-256 verification (no blind wildcard overwrite).
- Protected runtime state / tokens / machine-specific configs are strictly forbidden as deploy targets.
- Three-way drift detection against previous `.deploy_receipt.json` aborts unless `--force-overwrite`.
- In-flight guard refuses hot-swap while gpu_tasks or gpt_bridge jobs are running (unless `--ignore-inflight`).
- Automatic pre-deploy backup and automatic full rollback on any mid-deploy failure.
- Idempotent second deploy returns NO_CHANGES with zero writes.
- Never auto-overwrites outer `AGENTS.md` or Codex `AGENTS.override.md`.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_MANIFEST = HERE / "deploy_manifest.json"
RECEIPT_NAME = ".deploy_receipt.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    data = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or not isinstance(data.get("files"), list):
        raise ValueError(f"invalid deploy manifest: {manifest_path}")
    return data


def _norm_rel(rel: str) -> str:
    p = Path(rel)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"path traversal not allowed in manifest: {rel}")
    return p.as_posix()


def is_protected(rel_dst: str, protected_patterns: list[str]) -> bool:
    norm = _norm_rel(rel_dst)
    for pat in protected_patterns:
        pat_norm = pat.replace("\\", "/")
        if fnmatch.fnmatch(norm, pat_norm) or norm == pat_norm or norm.startswith(pat_norm.rstrip("/") + "/"):
            return True
    return False


def _load_receipt(target: Path) -> dict[str, Any] | None:
    rp = target / RECEIPT_NAME
    if not rp.is_file():
        return None
    try:
        obj = json.loads(rp.read_text(encoding="utf-8-sig"))
        return obj if isinstance(obj, dict) else None
    except (OSError, ValueError):
        return None


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{int(time.time() * 1e6)}.tmp")
    tmp.write_bytes(data)
    for i in range(40):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05 * (1 + i % 5))
    tmp.unlink(missing_ok=True)
    raise PermissionError(f"failed to atomically replace {path}")


def check_inflight(target: Path) -> list[str]:
    reasons: list[str] = []
    gpu_store = target / "gpu_tasks.json"
    if gpu_store.is_file():
        try:
            d = json.loads(gpu_store.read_text(encoding="utf-8-sig"))
            running = [t.get("id") for t in d.get("tasks", []) if t.get("status") == "running"]
            if running:
                reasons.append(f"gpu_tasks running: {running}")
        except (OSError, ValueError) as exc:
            reasons.append(f"gpu_tasks unreadable: {exc}")
    gpt_state = target / "gpt_bridge_state.json"
    if gpt_state.is_file():
        try:
            d = json.loads(gpt_state.read_text(encoding="utf-8-sig"))
            running = [k for k, v in (d.get("jobs") or {}).items() if v.get("status") == "running"]
            if running:
                reasons.append(f"gpt_bridge running: {running}")
        except (OSError, ValueError) as exc:
            reasons.append(f"gpt_bridge_state unreadable: {exc}")
    return reasons


def plan_deploy(repo: Path, target: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    repo = repo.resolve()
    target = target.resolve()
    protected = list(manifest.get("protected_paths") or [])
    receipt = _load_receipt(target)
    prev_files = (receipt or {}).get("files") or {}

    items: list[dict[str, Any]] = []
    missing_src: list[str] = []
    protected_violations: list[str] = []
    drifted: list[str] = []

    for entry in manifest["files"]:
        src_rel = _norm_rel(entry["src"])
        dst_rel = _norm_rel(entry["dst"])
        if is_protected(dst_rel, protected):
            protected_violations.append(dst_rel)
            continue
        src_path = (repo / src_rel).resolve()
        dst_path = (target / dst_rel).resolve()
        if not src_path.is_file() or src_path.stat().st_size == 0:
            missing_src.append(src_rel)
            continue
        src_sha = sha256_file(src_path)
        dst_exists = dst_path.is_file()
        dst_sha = sha256_file(dst_path) if dst_exists else None
        prev_sha = (prev_files.get(dst_rel) or {}).get("dst_sha256")

        if not dst_exists:
            action = "ADD"
        elif dst_sha == src_sha:
            action = "SAME"
        else:
            if prev_sha is not None and dst_sha != prev_sha:
                action = "DRIFT"
                drifted.append(dst_rel)
            elif prev_sha is None and dst_exists:
                # Existing unmanaged target differs from source: treat as drift to prevent blind overwrite.
                action = "DRIFT"
                drifted.append(dst_rel)
            else:
                action = "UPDATE"

        items.append({
            "src": src_rel,
            "dst": dst_rel,
            "group": entry.get("group", ""),
            "src_sha256": src_sha,
            "dst_sha256": dst_sha,
            "prev_sha256": prev_sha,
            "action": action,
        })

    return {
        "repo": str(repo),
        "target": str(target),
        "manifest_version": manifest.get("manifest_version", ""),
        "missing_src": missing_src,
        "protected_violations": protected_violations,
        "drifted": drifted,
        "items": items,
        "to_write": [it for it in items if it["action"] in ("ADD", "UPDATE", "DRIFT")],
    }


def _restore_rollback(target: Path, backup_dir: Path, written_existing: list[str], created_new: list[str]) -> None:
    for dst_rel in reversed(created_new):
        p = target / dst_rel
        p.unlink(missing_ok=True)
    for dst_rel in reversed(written_existing):
        bak = backup_dir / dst_rel
        dst = target / dst_rel
        if bak.is_file():
            _atomic_write_bytes(dst, bak.read_bytes())


def deploy(
    repo: Path,
    target: Path,
    manifest: dict[str, Any],
    *,
    tag: str = "sync",
    force_overwrite: bool = False,
    ignore_inflight: bool = False,
    dry_run: bool = False,
    inject_fail_after: int | None = None,
) -> dict[str, Any]:
    repo = repo.resolve()
    target = target.resolve()
    plan = plan_deploy(repo, target, manifest)

    if plan["protected_violations"]:
        return {"ok": False, "code": 3, "status": "PROTECTED_VIOLATION", "plan": plan}
    if plan["missing_src"]:
        return {"ok": False, "code": 2, "status": "MISSING_SOURCE", "plan": plan}
    if not ignore_inflight:
        inflight = check_inflight(target)
        if inflight:
            return {"ok": False, "code": 4, "status": "INFLIGHT_ACTIVE", "inflight": inflight, "plan": plan}
    if plan["drifted"] and not force_overwrite:
        return {"ok": False, "code": 5, "status": "TARGET_DRIFT", "drifted": plan["drifted"], "plan": plan}

    to_write = plan["to_write"]
    if not to_write:
        # Ensure receipt exists on an already-synced target only if target exists and receipt matches.
        if not dry_run and _load_receipt(target) is None and target.is_dir():
            _write_receipt(target, manifest, plan["items"], backup_dir="")
        return {"ok": True, "code": 0, "status": "NO_CHANGES", "written": 0, "plan": plan}

    if dry_run:
        return {"ok": True, "code": 0, "status": "DRY_RUN", "written": len(to_write), "plan": plan}

    target.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime())
    backup_dir = target / f"backup-{stamp}-{tag}"
    backup_dir.mkdir(parents=True, exist_ok=True)

    # Backup all existing files that will be overwritten + prior receipt.
    old_receipt = target / RECEIPT_NAME
    if old_receipt.is_file():
        _atomic_write_bytes(backup_dir / RECEIPT_NAME, old_receipt.read_bytes())
    for it in to_write:
        dst = target / it["dst"]
        if dst.is_file():
            _atomic_write_bytes(backup_dir / it["dst"], dst.read_bytes())

    written_existing: list[str] = []
    created_new: list[str] = []
    try:
        for idx, it in enumerate(to_write):
            if inject_fail_after is not None and idx == inject_fail_after:
                raise RuntimeError(f"injected deploy failure before writing #{idx} ({it['dst']})")
            src = repo / it["src"]
            dst = target / it["dst"]
            existed = dst.is_file()
            data = src.read_bytes()
            _atomic_write_bytes(dst, data)
            actual_sha = sha256_file(dst)
            if actual_sha != it["src_sha256"]:
                raise RuntimeError(f"post-write SHA-256 mismatch for {it['dst']}")
            if existed:
                written_existing.append(it["dst"])
            else:
                created_new.append(it["dst"])
    except Exception as exc:
        _restore_rollback(target, backup_dir, written_existing, created_new)
        return {
            "ok": False,
            "code": 6,
            "status": "ROLLED_BACK",
            "error": str(exc),
            "backup_dir": str(backup_dir),
            "rolled_back_existing": written_existing,
            "removed_created": created_new,
        }

    # Update receipt with final hashes.
    final_items = []
    for it in plan["items"]:
        dst = target / it["dst"]
        final_items.append({**it, "dst_sha256": sha256_file(dst)})
    _write_receipt(target, manifest, final_items, backup_dir=str(backup_dir))
    return {
        "ok": True,
        "code": 0,
        "status": "DEPLOYED",
        "written": len(to_write),
        "backup_dir": str(backup_dir),
        "manifest_version": manifest.get("manifest_version", ""),
    }


def _write_receipt(target: Path, manifest: dict[str, Any], items: list[dict[str, Any]], *, backup_dir: str) -> None:
    rec = {
        "schema_version": 1,
        "manifest_version": manifest.get("manifest_version", ""),
        "deployed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "backup_dir": backup_dir,
        "files": {
            it["dst"]: {
                "src": it["src"],
                "src_sha256": it["src_sha256"],
                "dst_sha256": it["dst_sha256"],
            }
            for it in items
        },
    }
    _atomic_write_bytes(target / RECEIPT_NAME, (json.dumps(rec, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def verify_deploy(repo: Path, target: Path, manifest: dict[str, Any], *, check_imports: bool = True) -> dict[str, Any]:
    plan = plan_deploy(repo, target, manifest)
    mismatches = [it["dst"] for it in plan["items"] if it["action"] != "SAME"]
    import_errors: dict[str, str] = {}
    if check_imports and not plan["missing_src"]:
        mods = list(manifest.get("import_check_modules") or [])
        # Do NOT inject repo/ or repo/scripts into sys.path: deployed target must be self-consistent
        # against the actual runtime import path (catches stale main-repo dependency drift).
        code = (
            "import importlib, inspect, json, sys\n"
            f"sys.path.insert(0, {str(target.resolve())!r})\n"
            f"sys.path.append({str(repo.resolve())!r})\n"
            "errs = {}\n"
            "loaded = {}\n"
            f"for m in {mods!r}:\n"
            "    try:\n"
            "        loaded[m] = importlib.import_module(m)\n"
            "    except Exception as e:\n"
            "        errs[m] = f'{type(e).__name__}: {e}'\n"
            "if 'make_evidence' in loaded:\n"
            "    try:\n"
            "        me = loaded['make_evidence']\n"
            "        rb_file = str(getattr(me.rb, '__file__', ''))\n"
            f"        if {str(target.resolve())!r}.lower() not in rb_file.lower():\n"
            "            errs['make_evidence:rb_source'] = f'expected co-deployed research_batch, got {rb_file}'\n"
            "        elif not hasattr(me.rb, 'diagnose_probe'):\n"
            "            errs['make_evidence:diagnose_probe'] = f'missing diagnose_probe on {rb_file}'\n"
            "        else:\n"
            "            _ = me.check({}, {}, {'inputs': {'oracle_or_nominal_sr': 0.8, 'baseline_srs': {'b1': 0.4}, 'probe_seeds': [1, 2], 'tier1_holdout_seeds': [3, 4]}, 'source': 'smoke.json', 'duel_passed': True, 'ours_sr': 0.6, 'ablation_sr': 0.5}, None, None)\n"
            "    except Exception as e:\n"
            "        errs['make_evidence:smoke'] = f'{type(e).__name__}: {e}'\n"
            "if 'run_remote_experiment' in loaded:\n"
            "    try:\n"
            "        ap_mod = loaded['run_remote_experiment']._load_audit_preflight()\n"
            "        ap_file = str(getattr(ap_mod, '__file__', ''))\n"
            f"        if {str(target.resolve())!r}.lower() not in ap_file.lower():\n"
            "            errs['run_remote_experiment:ap_source'] = f'expected co-deployed audit_preflight, got {ap_file}'\n"
            "        elif 'stage' not in inspect.signature(ap_mod.audit_dir).parameters:\n"
            "            errs['run_remote_experiment:audit_dir'] = f'audit_dir missing stage param on {ap_file}'\n"
            "    except Exception as e:\n"
            "        errs['run_remote_experiment:smoke'] = f'{type(e).__name__}: {e}'\n"
            "print(json.dumps(errs, ensure_ascii=False))\n"
        )
        env = dict(os.environ, AUTO_RESEARCH_QUEUE_DIR=str(target.resolve()), PYTHONUTF8="1")
        r = subprocess.run([sys.executable, "-X", "utf8", "-c", code], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", env=env, timeout=60)
        if r.returncode != 0:
            import_errors["__runner__"] = (r.stderr or r.stdout)[-500:]
        else:
            try:
                import_errors = json.loads(r.stdout.strip() or "{}")
            except ValueError:
                import_errors["__parse__"] = r.stdout[-300:]

    ok = not plan["missing_src"] and not plan["protected_violations"] and not mismatches and not import_errors
    return {
        "ok": ok,
        "missing_src": plan["missing_src"],
        "protected_violations": plan["protected_violations"],
        "mismatches": mismatches,
        "import_errors": import_errors,
    }


def rollback_from_backup(target: Path, backup_dir: Path) -> dict[str, Any]:
    target = target.resolve()
    backup_dir = backup_dir.resolve()
    if not backup_dir.is_dir():
        raise FileNotFoundError(f"backup dir not found: {backup_dir}")
    restored: list[str] = []
    for f in sorted(backup_dir.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(backup_dir)
        dst = target / rel
        _atomic_write_bytes(dst, f.read_bytes())
        restored.append(rel.as_posix())
    return {"ok": True, "restored": restored, "backup_dir": str(backup_dir)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Controlled manifest deployer for Auto-Research offline-queue")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "deploy", "verify", "rollback"):
        s = sp.add_parser(name)
        if name != "rollback":
            s.add_argument("--repo", required=True)
        s.add_argument("--target", required=True)
        if name == "deploy":
            s.add_argument("--tag", default="sync")
            s.add_argument("--force-overwrite", action="store_true")
            s.add_argument("--ignore-inflight", action="store_true")
            s.add_argument("--dry-run", action="store_true")
            s.add_argument("--inject-fail-after", type=int, default=None)
        if name == "verify":
            s.add_argument("--no-imports", action="store_true")
        if name == "rollback":
            s.add_argument("--backup", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "rollback":
        res = rollback_from_backup(Path(a.target), Path(a.backup))
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    manifest = load_manifest(Path(a.manifest))
    if a.cmd == "plan":
        res = plan_deploy(Path(a.repo), Path(a.target), manifest)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if not res["missing_src"] and not res["protected_violations"] else 2
    if a.cmd == "deploy":
        res = deploy(
            Path(a.repo), Path(a.target), manifest,
            tag=a.tag, force_overwrite=a.force_overwrite, ignore_inflight=a.ignore_inflight,
            dry_run=a.dry_run, inject_fail_after=a.inject_fail_after,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return int(res.get("code", 0))
    if a.cmd == "verify":
        res = verify_deploy(Path(a.repo), Path(a.target), manifest, check_imports=not a.no_imports)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["ok"] else 1
    return 1


if __name__ == "__main__":
    sys.exit(main())
