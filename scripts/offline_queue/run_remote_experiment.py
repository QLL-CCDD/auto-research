#!/usr/bin/env python3
"""Dispatch one experiment on an existing remote node. See REMOTE_RUN.md."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import time
import uuid

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1].resolve()
if not (REPO_ROOT / "scripts/audit_preflight.py").is_file():
    REPO_ROOT = HERE.parent / "auto-research"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

BANNED_NODES = {
    "4090_first_use", "qianlei", "qianlei-1", "qianlei-2", "5090_westc", "5090_westd",
    "4090_youxian1", "4090_youxian2", "westd", "westd:48571", "featurize-3", "local",
}
NODE_PYTHON = {
    "4090-A": "/home/zhaobo/a2r-e10/py311/bin/python",
    "4090-B": "/home/zhaobo/a2r-e10/py311/bin/python",
    "4090-C": "/home/zhaobo/a2r-environments/envs/train-3de9461f2664/bin/python",
    "4090-D": "/home/zhaobo/a2r-e10/py311/bin/python",
    "4090-E": "/home/bozhao/a2r-e10/py311/bin/python",
    "5090-A": "/home/zyl5090/a2r-e10/py311/bin/python",
    "l40s-1": "/opt/conda/bin/python",
    "colab": "python3",
}
NODE_PYTHONPATH = {
    # 4090-A's /home/zhaobo/wave_mt50_sota/pydeps contains cpython-312 numpy/mujoco binaries incompatible with py311;
    # keep 4090-A on its clean native py311 site-packages (numpy 1.26.0 + torch 2.7.0+cu128).
    "4090-B": "/home/zhaobo/wave_mt50_sota/pydeps",
    "4090-C": "/home/zhaobo/nv3_work/pydeps:/home/zhaobo/flipcup-progress-20261105/pydeps",
    "4090-D": "/home/zhaobo/wave_mt50_sota/pydeps:/home/zhaobo/nv4_pydeps_sg",
    "l40s-1": "/root/gpufree-data/pydeps:/root/gpufree-data/pydeps_mw",
}
NODE_EXTRA_ENV: dict[str, tuple[str, ...]] = {
    "4090-B": ("http_proxy=", "https_proxy=", "HTTP_PROXY=", "HTTPS_PROXY="),
    "5090-A": ("VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json",),
}
G1_REMOTE_NODES: dict[str, tuple[str, list[str]]] = {
    "boden-4090d": ("boden-4090d", []),
    # The still.fail executor may also run a colab-g1 job on a free boden 4090 D (AutoResearch total <= 3 cards,
    # enforced there); collect only accepts the dispatched tiers, so boden must be listed (钱磊 2026-12-24).
    "colab-g1": ("L4", ["G4", "T4", "boden-4090d"]),
    "colab-g4": ("G4", ["L4", "T4"]),
    "colab-l4": ("L4", ["G4", "T4"]),
    "colab-t4": ("T4", []),
}
G1_REMOTE_ORIGIN = "origin"
# Personal concurrency quota on shared 8-GPU boden-4090d host (aligned with gpu_queue_config.json boden_max=4).
BODEN_MAX_CONCURRENT = 4
COLAB_GRABBER_CLI = Path(r"C:\Users\33539\Desktop\auto\colab-grabber\colab_grabber.py")
SSH_BASE_OPTS = [
    "-o", "BatchMode=yes",
    "-o", "ConnectTimeout=10",
    "-o", "ServerAliveInterval=10",
    "-o", "ServerAliveCountMax=2",
]
GPU_MANAGER_CLI = Path(r"C:\Users\33539\gpu-manager\client.py")


def _probe_l40s_counts() -> tuple[int, int] | None:
    """(running, pending) from a fresh, untruncated `status` of the l40s-1 queue (wait_job_done.l40s_live_counts).

    None when the queue cannot be read or its daemon is not running (queued work would never start). Routing must not use
    the watcher's 75 s cached `status | tail -n 25`: back-to-back dispatches all saw the same stale "nothing pending",
    and active jobs listed above 25 finished ones were cut off.
    """
    try:
        import wait_job_done as watcher
        live = watcher.l40s_live_counts()
    except Exception:
        return None
    if live is None:
        return None
    if not live["daemon_alive"]:
        if live["daemon_pid"].isdigit():
            print("L40S_DAEMON_DOWN: l40s-1 records a daemon PID that is not a running gpu_queue_runner daemon; "
                  "auto skips l40s-1 until the daemon is restarted", file=sys.stderr)
        return None
    return live["running"], live["pending"]


def _select_auto_node() -> str:
    """Pick a node for --node auto (钱磊, 2026-12-16): keep l40s-1 fed first, then an idle office-browser Colab,
    then boden-4090d (< BODEN_MAX_CONCURRENT in flight), then platform Colab.

    l40s-1 is chosen while its queue has nothing pending, so it never runs dry. That is a routing target, not a lock:
    dispatches that read the queue before either one is added can both land there. Other office SSH GPUs (lab 4090s)
    are used only with an explicit --node.
    """
    l40s = _probe_l40s_counts()
    if l40s is not None and l40s[1] == 0:
        return "l40s-1"

    if COLAB_GRABBER_CLI.is_file():
        try:
            r_cb = subprocess.run(
                [sys.executable, "-X", "utf8", str(COLAB_GRABBER_CLI), "--daemon-status"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=4,
            )
            if r_cb.returncode == 0:
                cb = json.loads(r_cb.stdout)
                if cb.get("cdp_online") and cb.get("schedulable_idle") and not cb.get("active_background_job"):
                    return "colab"
        except Exception:
            pass

    try:
        import colab_remote as g1
        st = g1.query_remote_status(REPO_ROOT, G1_REMOTE_ORIGIN, timeout=10, inspect_in_flight=True)
        if int(st.get("boden_in_flight_count", 999)) < BODEN_MAX_CONCURRENT:
            return "boden-4090d"
        # Platform Colab has no per-user cap: the executor opens a VM only for a dispatched job and queues it otherwise.
        return "colab-g1"
    except Exception:
        pass

    raise RuntimeError("no verified idle node; specify --node for a managed queue")


def _gpu_manager_call(args_list: list[str]) -> tuple[bool, str, str]:
    if not GPU_MANAGER_CLI.is_file():
        return False, "", "GPU Manager client unavailable"
    env = os.environ.copy()
    env["NO_PROXY"] = "127.0.0.1,localhost"
    try:
        r = subprocess.run(
            [sys.executable, "-X", "utf8", str(GPU_MANAGER_CLI), *args_list],
            capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=8,
        )
        if r.returncode:
            print(f"GPU_MANAGER_WARN {args_list[0]} rc={r.returncode}", file=sys.stderr)
            return False, r.stdout.strip(), r.stderr.strip()
        return True, r.stdout.strip(), r.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"GPU_MANAGER_WARN {args_list[0]} {type(exc).__name__}", file=sys.stderr)
        return False, "", f"{type(exc).__name__}: {exc}"


def _load_audit_preflight():
    """Prefer co-deployed offline-queue/audit_preflight.py before falling back to repo scripts/."""
    if (HERE / "audit_preflight.py").is_file():
        if str(HERE) not in sys.path:
            sys.path.insert(0, str(HERE))
        import audit_preflight as ap
        return ap
    from scripts import audit_preflight as ap
    return ap


def _run_preflight_strict(exp_dir: Path, stage: str = "confirm") -> None:
    import inspect

    ap = _load_audit_preflight()
    orig_root = getattr(ap, "ROOT", None)
    try:
        if orig_root is not None:
            ap.ROOT = REPO_ROOT
        sig = inspect.signature(ap.audit_dir)
        if "stage" in sig.parameters:
            rep = ap.audit_dir(exp_dir, strict=True, stage=stage)
        else:
            rep = ap.audit_dir(exp_dir, strict=True)
            if stage == "probe" and not (exp_dir / "audit_manifest.json").exists():
                rep.errors = [e for e in rep.errors if not (e.startswith("[G24]") and "audit_manifest.json" in e)]
    finally:
        if orig_root is not None:
            ap.ROOT = orig_root
    failures = rep.errors + [w for w in rep.warns if w.startswith(("[G5]", "[G6]", "[G8]", "[G14]", "[G34]"))]
    if failures:
        raise RuntimeError("PREFLIGHT_BLOCKED: " + "; ".join(failures[:3]))


def _remote_run(attempt, files, argv, result, wall_timeout_s=0, cpu_limit_s=0):
    """Sent to the remote Python, independent of the dispatcher's dependencies."""
    import hashlib
    import json
    import os
    from pathlib import Path
    import signal
    import socket
    import subprocess
    import sys
    import time
    from urllib.parse import urlsplit

    def _prepare_network_env():
        env = dict(os.environ)
        proxy_keys = ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY")
        cleared = []
        for key in proxy_keys:
            val = (env.get(key) or "").strip()
            if not val:
                continue
            try:
                parsed = urlsplit(val if "://" in val else "http://" + val)
                host = (parsed.hostname or "").lower()
                port = parsed.port
            except ValueError:
                continue
            if host in ("127.0.0.1", "localhost", "::1") and port:
                try:
                    with socket.create_connection((host, int(port)), timeout=0.5):
                        pass
                except OSError:
                    env.pop(key, None)
                    cleared.append(f"{key}({host}:{port})")
        if cleared:
            print(f"[remote-net] cleared unreachable local proxy: {', '.join(cleared)}", file=sys.stderr, flush=True)
        is_colab = bool(env.get("COLAB_RELEASE_TAG") or Path("/content").is_dir())
        has_live_proxy = any((env.get(k) or "").strip() for k in proxy_keys)
        if not is_colab and not has_live_proxy:
            env.setdefault("PIP_INDEX_URL", "https://pypi.tuna.tsinghua.edu.cn/simple")
            env.setdefault("PIP_EXTRA_INDEX_URL", "https://mirrors.aliyun.com/pypi/simple")
            env.setdefault("PIP_TRUSTED_HOST", "pypi.tuna.tsinghua.edu.cn mirrors.aliyun.com")
            env.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        return env

    def _pgid_alive(pgid):
        if os.name != "posix" or not pgid:
            return False
        try:
            os.killpg(pgid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError:
            return False

    def _pgid_cpu_seconds(pgid, seen_cpu):
        if os.name != "posix" or not Path("/proc").is_dir():
            return 0.0
        clk = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
        live_children_ticks = 0
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                stat_txt = (entry / "stat").read_text(encoding="ascii", errors="ignore")
                rp = stat_txt.rfind(")")
                if rp == -1:
                    continue
                fields = stat_txt[rp + 2:].split()
                if len(fields) < 20:
                    continue
                if int(fields[2]) != pgid:
                    continue
                pid_key = (int(entry.name), int(fields[19]))
                self_ticks = int(fields[11]) + int(fields[12])
                if self_ticks > seen_cpu.get(pid_key, 0):
                    seen_cpu[pid_key] = self_ticks
                live_children_ticks += self_ticks + int(fields[13]) + int(fields[14])
            except (OSError, ValueError):
                continue
        peak_ticks = max(sum(seen_cpu.values()), live_children_ticks)
        return peak_ticks / float(clk or 100)

    def _kill_group(proc, pgid):
        if os.name == "posix" and pgid:
            try:
                os.killpg(pgid, signal.SIGTERM)
            except OSError:
                pass
            deadline = time.monotonic() + 3.0
            while _pgid_alive(pgid) and time.monotonic() < deadline:
                proc.poll()
                time.sleep(0.1)
            if _pgid_alive(pgid):
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except OSError:
                    pass
                deadline2 = time.monotonic() + 2.0
                while _pgid_alive(pgid) and time.monotonic() < deadline2:
                    proc.poll()
                    time.sleep(0.1)
            try:
                proc.wait(timeout=1.0)
            except Exception:
                pass
            return not _pgid_alive(pgid)
        try:
            proc.terminate()
            proc.wait(timeout=3.0)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=2.0)
            except Exception:
                pass
        return proc.poll() is not None

    def _run_with_limits(cmd, env):
        w_lim = int(wall_timeout_s or 0)
        c_lim = int(cpu_limit_s or 0)
        popen_kw = dict(env=env)
        if os.name == "posix":
            popen_kw["start_new_session"] = True
            if c_lim > 0:
                def _apply_rlimit():
                    try:
                        import resource
                        resource.setrlimit(resource.RLIMIT_CPU, (c_lim, c_lim + 5))
                    except Exception as exc:
                        print(f"[remote-hard-stop] warn: RLIMIT_CPU failed: {exc}", file=sys.stderr, flush=True)
                popen_kw["preexec_fn"] = _apply_rlimit
        cancel_sig = [0]
        def _on_term(signum, _frame):
            cancel_sig[0] = signum
        old_handlers = {}
        for sname in ("SIGTERM", "SIGINT"):
            sig = getattr(signal, sname, None)
            if sig is not None:
                try:
                    old_handlers[sig] = signal.getsignal(sig)
                    signal.signal(sig, _on_term)
                except Exception:
                    pass
        proc = subprocess.Popen(cmd, **popen_kw)
        t0 = time.monotonic()
        pgid = proc.pid if os.name == "posix" else None
        seen_cpu = {}
        rc_final = 1
        cleanup_confirmed = True

        def _poll_with_rusage():
            if os.name == "posix" and hasattr(os, "wait4"):
                try:
                    wpid, wstatus, ru = os.wait4(proc.pid, os.WNOHANG)
                except ChildProcessError:
                    return proc.poll(), 0.0
                if wpid == 0:
                    return None, 0.0
                if os.WIFSIGNALED(wstatus):
                    rc_val = -os.WTERMSIG(wstatus)
                elif os.WIFEXITED(wstatus):
                    rc_val = os.WEXITSTATUS(wstatus)
                else:
                    rc_val = 1
                proc.returncode = rc_val
                ru_cpu = float(getattr(ru, "ru_utime", 0.0)) + float(getattr(ru, "ru_stime", 0.0))
                return rc_val, ru_cpu
            return proc.poll(), 0.0

        try:
            while True:
                if cancel_sig[0]:
                    print(f"[remote-hard-stop] wrapper received signal={cancel_sig[0]}; killing process group", file=sys.stderr, flush=True)
                    cleaned = _kill_group(proc, pgid)
                    if not cleaned:
                        cleanup_confirmed = False
                        print("[remote-hard-stop] group_cleanup_incomplete after cancel", file=sys.stderr, flush=True)
                    rc_final = 128 + cancel_sig[0]
                    break
                rc_now, ru_cpu = _poll_with_rusage()
                if rc_now is not None:
                    if rc_now < 0:
                        print(f"[remote-hard-stop] child terminated by signal {-rc_now}", file=sys.stderr, flush=True)
                    # Final CPU check using kernel wait4 rusage + /proc pgid peak before publishing success.
                    if c_lim > 0:
                        pg_cpu = _pgid_cpu_seconds(pgid, seen_cpu) if pgid is not None else 0.0
                        final_cpu = max(ru_cpu, pg_cpu)
                        if final_cpu >= c_lim:
                            print(f"[remote-hard-stop] cpu_limit_s={c_lim} exceeded on exit (final_cpu={final_cpu:.2f}s)", file=sys.stderr, flush=True)
                            rc_now = 137
                    # Even if main child exited normally or via RLIMIT_CPU, sweep any surviving group members before finalizing.
                    if pgid and _pgid_alive(pgid):
                        print("[remote-hard-stop] sweeping lingering child process group after main exit", file=sys.stderr, flush=True)
                        cleaned = _kill_group(proc, pgid)
                        if not cleaned:
                            cleanup_confirmed = False
                            print("[remote-hard-stop] group_cleanup_incomplete after main exit", file=sys.stderr, flush=True)
                            rc_final = 137
                            break
                    rc_final = rc_now
                    break
                if w_lim > 0 and (time.monotonic() - t0) >= w_lim:
                    print(f"[remote-hard-stop] wall_timeout_s={w_lim} exceeded; killing process group", file=sys.stderr, flush=True)
                    cleaned = _kill_group(proc, pgid)
                    if not cleaned:
                        cleanup_confirmed = False
                        print("[remote-hard-stop] group_cleanup_incomplete after wall_timeout", file=sys.stderr, flush=True)
                    rc_final = 124
                    break
                if c_lim > 0 and pgid is not None:
                    used_cpu = _pgid_cpu_seconds(pgid, seen_cpu)
                    if used_cpu >= c_lim:
                        print(f"[remote-hard-stop] cpu_limit_s={c_lim} exceeded ({used_cpu:.1f}s); killing process group", file=sys.stderr, flush=True)
                        cleaned = _kill_group(proc, pgid)
                        if not cleaned:
                            cleanup_confirmed = False
                            print("[remote-hard-stop] group_cleanup_incomplete after cpu_limit", file=sys.stderr, flush=True)
                        rc_final = 137
                        break
                time.sleep(0.5)
        finally:
            for sig, prev in old_handlers.items():
                try:
                    signal.signal(sig, prev)
                except Exception:
                    pass
        return rc_final, cleanup_confirmed

    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    if any(sha(name) != expected for name, expected in files.items()):
        raise RuntimeError("input checksum mismatch")
    # Keep legacy flat imports and package imports on the same verified bytes.
    common = Path("experiments/common")
    common.mkdir(parents=True, exist_ok=True)
    for package in (common.parent, common):
        (package / "__init__.py").touch()
    for name in ("tier1_harness.py", "stage0_3d_runners.py"):
        if name in files:
            os.link(name, common / name)
    if Path(result).exists():
        raise FileExistsError(result)
    Path(result).parent.mkdir(parents=True, exist_ok=True)
    rc, cleanup_confirmed = _run_with_limits([sys.executable, "-u", *argv], _prepare_network_env())
    digest = sha(result) if (not rc and cleanup_confirmed and Path(result).is_file()) else None
    tmp = Path(".done.tmp")
    tmp.write_text(json.dumps([attempt, rc, digest, bool(cleanup_confirmed)]), encoding="utf-8")
    tmp.replace(".done")
    sys.exit(rc or (0 if (digest and cleanup_confirmed) else 1))


def _reserve(args, state, pending, log):
    """Register once before publishing a job. Keep the manager ID across reconnects."""
    ok, output, err = _gpu_manager_call([
        "start", "--task", args.task, "--node", state["node"], "--gpu", args.gpu,
        "--project", "auto-research", "--pid", "0", "--vram-mib", str(args.vram_mib),
        "--log", log, "--note", f"attempt={state['attempt']} job={state.get('job')} state=reserving",
    ])
    if ok:
        try:
            rid = json.loads(output)["record"]["id"]
            if not isinstance(rid, str) or not rid.strip():
                raise ValueError
        except (ValueError, KeyError, TypeError):
            raise RuntimeError("GPU_MANAGER_REGISTER_FAILED: missing record id, check manager before retry")
        state.update(manager_id=rid, registration_state="reserved")
    elif getattr(args, "allow_unregistered", False):
        state["registration_state"] = "unregistered_override"
    else:
        raise RuntimeError(f"GPU_MANAGER_REGISTER_FAILED: refusing untracked launch on {state['node']}: {err or output}")

    try:
        with pending.open("x", encoding="utf-8") as handle:
            json.dump(state, handle)
    except Exception:
        _finish_registration(state, "failed", "cannot persist reservation before launch")
        raise


def _finish_registration(state, status, note):
    if state.get("registration_state") == "unregistered_override":
        return
    # Reservations written by older runners only stored task and node.
    target = (["--id", state["manager_id"]] if state.get("manager_id") else
              ["--task", state["task"], "--node", state["node"]])
    ok, _, _ = _gpu_manager_call(["finish", *target, "--status", status, "--note", note])
    if not ok:
        print(f"GPU_MANAGER_FINISH_FAILED attempt={state['attempt']} target={target}", file=sys.stderr)


def _l40s_effective_resource(args) -> str:
    resource = getattr(args, "l40s_resource", "auto")
    if resource == "auto" and getattr(args, "share_ok", False) and 0 < args.vram_mib <= 4096:
        return "light"
    return resource


SSH_BLOB_CACHE_DIR = "/tmp/auto_research/.blob_cache"
L40S_BLOB_CACHE_DIR = "/workspace/auto_queue/.blob_cache"
SSH_LARGE_FILE_BYTES = 1024 * 1024  # >= 1 MiB uses Hugging Face public transfer hub + remote content-addressed cache
HF_TRANSFER_REPO = (os.environ.get("AUTO_RESEARCH_HF_TRANSFER_REPO") or "Lei9999/large-file-transfer").strip()
HF_TRANSFER_REPO_TYPE = "dataset"
HF_PUBLIC_SAFE_SUFFIXES = {
    ".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".npz", ".npy", ".bin",
    ".h5", ".hdf5", ".obj", ".stl", ".glb", ".gltf", ".urdf", ".mjcf",
}
HF_ARCHIVE_SUFFIXES = {".tar", ".tgz", ".gz", ".zip"}
HF_SENSITIVE_NAME_TOKENS = (
    "secret", "token", "key", "cred", "passwd", "password", "auth",
    "private", "id_rsa", "id_ed25519", ".env", ".pem", ".p12", ".cookie", ".session",
)


def _hf_transfer_enabled() -> bool:
    return (os.environ.get("AUTO_RESEARCH_DISABLE_HF_TRANSFER") or "").strip().lower() not in ("1", "true", "yes")


def _load_public_hf_manifest() -> set[str] | None:
    manifest = (os.environ.get("AUTO_RESEARCH_HF_PUBLIC_MANIFEST") or "").strip()
    if not manifest:
        return None
    p = Path(manifest)
    if not p.is_file():
        return set()
    allowed: set[str] = set()
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        tok = line.strip()
        if tok and not tok.startswith("#"):
            allowed.add(tok.lower())
    return allowed


def _is_safe_for_public_hf(src: Path) -> bool:
    """Allow only non-sensitive binary model/tensor/mesh payloads onto the public HF transfer hub.

    - Any sensitive filename token or multi-suffix archive/secret chain (e.g. .tar.gz, .env.bin) is rejected.
    - Archives (.zip/.tar/.gz/.tgz) are rejected by default unless AUTO_RESEARCH_HF_ALLOW_ARCHIVES=1 is set.
    - If AUTO_RESEARCH_HF_PUBLIC_MANIFEST is set, only files explicitly listed by filename or sha256 are allowed.
    """
    low = src.name.lower()
    if any(tok in low for tok in HF_SENSITIVE_NAME_TOKENS):
        return False
    suffixes = [s.lower() for s in src.suffixes]
    if not suffixes:
        return False
    if any(s in {".env", ".pem", ".p12", ".key", ".cookie", ".session"} for s in suffixes):
        return False
    manifest = _load_public_hf_manifest()
    if manifest is not None:
        if low not in manifest:
            if not src.is_file():
                return False
            digest = hashlib.sha256(src.read_bytes()).hexdigest().lower()
            if digest not in manifest:
                return False
    if any(s in HF_ARCHIVE_SUFFIXES for s in suffixes):
        return (os.environ.get("AUTO_RESEARCH_HF_ALLOW_ARCHIVES") or "").strip().lower() in ("1", "true", "yes")
    return suffixes[-1] in HF_PUBLIC_SAFE_SUFFIXES


def _ssh_transfer_timeout(num_bytes: int) -> int:
    """Scale SSH/SCP transfer timeout by payload size (min 180s, ~150 KB/s conservative floor, max 1800s)."""
    return max(180, min(1800, int(num_bytes / (150 * 1024)) + 150))


def _ensure_hf_large_blobs(large_files: list[Path], expected_hashes: dict[str, str]) -> list[tuple[str, str, str]]:
    """Ensure every approved >=1 MiB binary asset exists in public HF dataset repo under blobs/<sha256>/<filename>.

    Content-addressed: each unique binary is uploaded once globally and pulled directly by all remote GPU nodes.
    Compatible with both huggingface_hub 0.x and 1.x.
    """
    import huggingface_hub

    try:
        import httpx
        from huggingface_hub.utils import set_client_factory
        set_client_factory(lambda: httpx.Client(timeout=httpx.Timeout(300.0, connect=30.0), follow_redirects=True))
    except (ImportError, AttributeError):
        pass
    api = huggingface_hub.HfApi()
    ensured: list[tuple[str, str, str]] = []
    seen_rel: set[str] = set()
    for src in large_files:
        sha = expected_hashes[src.name].lower()
        rel_path = f"blobs/{sha}/{src.name}"
        ensured.append((src.name, sha, rel_path))
        if rel_path in seen_rel:
            continue
        seen_rel.add(rel_path)
        exists = False
        for try_i in range(1, 4):
            try:
                exists = bool(api.file_exists(repo_id=HF_TRANSFER_REPO, filename=rel_path, repo_type=HF_TRANSFER_REPO_TYPE))
                break
            except Exception as exc:
                if try_i == 3:
                    raise RuntimeError(f"HF_LARGE_TRANSFER_CHECK_FAILED ({HF_TRANSFER_REPO}/{rel_path}): {type(exc).__name__}: {exc}") from exc
                time.sleep(2.0 * try_i)
        if exists:
            continue
        last_exc: Exception | None = None
        for try_i in range(1, 4):
            try:
                api.upload_file(
                    path_or_fileobj=str(src),
                    path_in_repo=rel_path,
                    repo_id=HF_TRANSFER_REPO,
                    repo_type=HF_TRANSFER_REPO_TYPE,
                    commit_message=f"blob: {src.name} ({sha[:12]})",
                )
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                if try_i < 3:
                    time.sleep(3.0 * try_i)
        if last_exc is not None:
            raise RuntimeError(
                f"HF_LARGE_TRANSFER_UPLOAD_FAILED ({src.name}, {src.stat().st_size}B -> {HF_TRANSFER_REPO}/{rel_path}): "
                f"{type(last_exc).__name__}: {last_exc}"
            ) from last_exc
    return ensured


def _build_remote_hf_fetch_script(
    repo_id: str,
    items: list[tuple[str, str, str]],
    cache_dir: str,
    rdir: str,
    *,
    prefer_mirror: bool = True,
) -> str:
    """Self-contained zero-dependency remote Python script to pull content-addressed blobs from public HF hub."""
    bases = (
        ["https://hf-mirror.com", "https://huggingface.co"]
        if prefer_mirror
        else ["https://huggingface.co", "https://hf-mirror.com"]
    )
    return "\n".join([
        "import hashlib, os, pathlib, shutil, socket, subprocess, sys, time, urllib.parse, urllib.request, uuid",
        "from urllib.parse import urlsplit",
        f"REPO = {repo_id!r}",
        f"ITEMS = {items!r}",
        f"CACHE = pathlib.Path({cache_dir!r})",
        f"RDIR = pathlib.Path({rdir!r})",
        f"BASES = {bases!r}",
        "CACHE.mkdir(parents=True, exist_ok=True)",
        "RDIR.mkdir(parents=True, exist_ok=True)",
        "for _k in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):",
        "    _v = (os.environ.get(_k) or '').strip()",
        "    if not _v: continue",
        "    try:",
        "        _u = urlsplit(_v if '://' in _v else 'http://' + _v)",
        "        _h, _p = (_u.hostname or '').lower(), _u.port",
        "    except ValueError:",
        "        continue",
        "    if _h in ('127.0.0.1','localhost','::1') and _p:",
        "        try:",
        "            with socket.create_connection((_h, int(_p)), timeout=0.5): pass",
        "        except OSError:",
        "            os.environ.pop(_k, None)",
        "def _sha256_file(p):",
        "    h = hashlib.sha256()",
        "    with open(p, 'rb') as f:",
        "        while True:",
        "            b = f.read(1024 * 1024)",
        "            if not b: break",
        "            h.update(b)",
        "    return h.hexdigest()",
        "def _stage(blob, dst):",
        "    if dst.exists() or dst.is_symlink(): dst.unlink()",
        "    try: os.link(blob, dst)",
        "    except OSError: shutil.copy2(blob, dst)",
        "curl_bin = shutil.which('curl')",
        "for name, exp_sha, rel_path in ITEMS:",
        "    blob = CACHE / exp_sha",
        "    dst = RDIR / name",
        "    if blob.is_file() and _sha256_file(blob) == exp_sha:",
        "        _stage(blob, dst)",
        "        continue",
        "    ok = False",
        "    last_err = ''",
        "    qrel = urllib.parse.quote(rel_path, safe='/')",
        "    for attempt_idx in range(1, 4):",
        "        for base in BASES:",
        "            url = f'{base}/datasets/{REPO}/resolve/main/{qrel}'",
        "            part = CACHE / f'{exp_sha}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part'",
        "            try:",
        "                if curl_bin:",
        "                    r = subprocess.run([curl_bin, '-fsSL', '--retry', '2', '--connect-timeout', '20', '--max-time', '600', '-o', str(part), url], capture_output=True, text=True)",
        "                    if r.returncode != 0:",
        "                        raise RuntimeError((r.stderr or r.stdout or f'curl rc={r.returncode}').strip()[:160])",
        "                else:",
        "                    req = urllib.request.Request(url, headers={'User-Agent': 'auto-research-hf-pull/1.0'})",
        "                    with urllib.request.urlopen(req, timeout=60) as resp, open(part, 'wb') as out:",
        "                        shutil.copyfileobj(resp, out, length=1024 * 1024)",
        "                got = _sha256_file(part)",
        "                if got != exp_sha:",
        "                    raise RuntimeError(f'sha mismatch got={got[:12]} exp={exp_sha[:12]}')",
        "                os.replace(part, blob)",
        "                _stage(blob, dst)",
        "                ok = True",
        "                break",
        "            except Exception as exc:",
        "                last_err = f'{base}: {type(exc).__name__}: {exc}'",
        "                try: part.unlink(missing_ok=True)",
        "                except OSError: pass",
        "        if ok: break",
        "        time.sleep(2.0 * attempt_idx)",
        "    if not ok:",
        "        raise RuntimeError(f'HF_REMOTE_PULL_FAILED {name}: {last_err[:220]}')",
        "print('HF_PULL_OK', len(ITEMS))",
    ])


def _upload_ssh_assets(ssh: list[str], node: str, rdir: str, uploads: list[Path], expected_hashes: dict[str, str]) -> None:
    """Pre-reservation resilient SSH asset staging: HF public transfer hub for >=1 MiB blobs, single-RTT tar for small files, and full SHA-256 verification."""
    import io
    import tarfile

    no_win = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.run(
        [*ssh, f"mkdir -p {shlex.quote(rdir)} {shlex.quote(SSH_BLOB_CACHE_DIR)}"],
        creationflags=no_win, check=True, timeout=25,
    )
    large: list[Path] = []
    small: list[Path] = []
    for src in uploads:
        if src.stat().st_size >= SSH_LARGE_FILE_BYTES:
            large.append(src)
        else:
            small.append(src)

    # 1) Large assets (>=1 MiB): check remote content-addressed blob cache first; on miss, sync via public HF hub & pull from hf-mirror/huggingface.
    cached_ok: set[str] = set()
    if large:
        cache_paths = [f"{SSH_BLOB_CACHE_DIR}/{expected_hashes[s.name]}" for s in large]
        probe_cmd = "for p in " + " ".join(shlex.quote(p) for p in cache_paths) + "; do [ -f \"$p\" ] && sha256sum \"$p\" || true; done"
        pr = subprocess.run(
            [*ssh, probe_cmd], creationflags=no_win, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45
        )
        if pr.returncode == 0:
            for line in pr.stdout.splitlines():
                parts = line.strip().split(None, 1)
                if len(parts) == 2:
                    got_sha, got_path = parts[0].lower(), parts[1].strip()
                    if got_path.endswith("/" + got_sha):
                        cached_ok.add(got_sha)

        link_cmds: list[str] = []
        missing_large: list[Path] = []
        for src in large:
            sha = expected_hashes[src.name]
            blob = f"{SSH_BLOB_CACHE_DIR}/{sha}"
            dst = f"{rdir}/{src.name}"
            if sha in cached_ok:
                link_cmds.append(f"(ln -f {shlex.quote(blob)} {shlex.quote(dst)} 2>/dev/null || cp -f {shlex.quote(blob)} {shlex.quote(dst)})")
            else:
                missing_large.append(src)
        if link_cmds:
            subprocess.run([*ssh, " && ".join(link_cmds)], creationflags=no_win, check=True, timeout=30)

        if missing_large:
            hf_eligible = [s for s in missing_large if _is_safe_for_public_hf(s)] if _hf_transfer_enabled() else []
            direct_large = [s for s in missing_large if s not in hf_eligible]
            if hf_eligible:
                try:
                    items = _ensure_hf_large_blobs(hf_eligible, expected_hashes)
                    py_fetch = _build_remote_hf_fetch_script(
                        HF_TRANSFER_REPO, items, SSH_BLOB_CACHE_DIR, rdir, prefer_mirror=True
                    )
                    total_bytes = sum(s.stat().st_size for s in hf_eligible)
                    pull_timeout = max(300, min(1800, int(total_bytes / (250 * 1024)) + 240))
                    r_pull = subprocess.run(
                        [*ssh, f"python3 -u -c {shlex.quote(py_fetch)}"],
                        creationflags=no_win, capture_output=True, text=True, encoding="utf-8", errors="replace",
                        timeout=pull_timeout,
                    )
                    if r_pull.returncode != 0 or "HF_PULL_OK" not in (r_pull.stdout or ""):
                        err_detail = (r_pull.stderr or r_pull.stdout or f"rc={r_pull.returncode}").strip()[-260:]
                        raise RuntimeError(f"pre-launch HF pull failed on {node}: {err_detail}")
                except Exception as exc:
                    print(
                        f"HF_TRANSFER_FALLBACK node={node} files={len(hf_eligible)} reason={str(exc)[:220]} -> falling back to direct scp",
                        file=sys.stderr,
                    )
                    direct_large = [*hf_eligible, *direct_large]
            if direct_large:
                for src in direct_large:
                    sha = expected_hashes[src.name]
                    blob = f"{SSH_BLOB_CACHE_DIR}/{sha}"
                    dst = f"{rdir}/{src.name}"
                    part = f"{blob}.{os.getpid()}.{uuid.uuid4().hex[:8]}.part"
                    t_out = _ssh_transfer_timeout(src.stat().st_size)
                    last_exc: Exception | None = None
                    for attempt_idx in range(1, 4):
                        try:
                            subprocess.run(
                                ["scp", *SSH_BASE_OPTS, str(src), f"{node}:{part}"],
                                creationflags=no_win, check=True, timeout=t_out,
                            )
                            promote_cmd = (
                                f"got=$(sha256sum {shlex.quote(part)} | awk '{{print $1}}'); "
                                f"if [ \"$got\" = {shlex.quote(sha)} ]; then "
                                f"mv -f {shlex.quote(part)} {shlex.quote(blob)} && "
                                f"(ln -f {shlex.quote(blob)} {shlex.quote(dst)} 2>/dev/null || cp -f {shlex.quote(blob)} {shlex.quote(dst)}); "
                                f"else rm -f {shlex.quote(part)}; echo HASH_MISMATCH; exit 1; fi"
                            )
                            subprocess.run([*ssh, promote_cmd], creationflags=no_win, check=True, timeout=45)
                            last_exc = None
                            break
                        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                            last_exc = exc
                            subprocess.run([*ssh, f"rm -f {shlex.quote(part)}"], creationflags=no_win, timeout=20, check=False)
                            if attempt_idx < 3:
                                time.sleep(3.0 * attempt_idx)
                    if last_exc is not None:
                        raise RuntimeError(f"pre-launch SSH upload failed for {src.name} ({src.stat().st_size}B) after 3 attempts: {type(last_exc).__name__}") from last_exc

    # 2) Small assets (<1 MiB): single-RTT tar.gz stream over ssh first, fallback to batched scp on failure.
    if small:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for src in small:
                tf.add(src, arcname=src.name)
        tar_bytes = buf.getvalue()
        small_bytes = sum(s.stat().st_size for s in small)
        t_out = _ssh_transfer_timeout(small_bytes)
        streamed = False
        try:
            r_tar = subprocess.run(
                ["ssh", *SSH_BASE_OPTS, node, f"tar -xzf - -C {shlex.quote(rdir)}"],
                input=tar_bytes, creationflags=no_win, capture_output=True, timeout=min(120, t_out),
            )
            streamed = (r_tar.returncode == 0)
        except subprocess.TimeoutExpired:
            streamed = False
        if not streamed:
            last_exc = None
            for attempt_idx in range(1, 4):
                try:
                    subprocess.run(
                        ["scp", *SSH_BASE_OPTS, *map(str, small), f"{node}:{rdir}/"],
                        creationflags=no_win, check=True, timeout=t_out,
                    )
                    last_exc = None
                    break
                except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                    last_exc = exc
                    if attempt_idx < 3:
                        time.sleep(2.0 * attempt_idx)
            if last_exc is not None:
                raise RuntimeError(f"pre-launch SSH small-asset upload failed after 3 attempts: {type(last_exc).__name__}") from last_exc

    # 3) Final remote SHA-256 verification of EVERY staged file before _reserve() allocates GPU accounting.
    verify_paths = " ".join(shlex.quote(f"{rdir}/{s.name}") for s in uploads)
    vr = subprocess.run(
        [*ssh, f"sha256sum {verify_paths}"],
        creationflags=no_win, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
    )
    if vr.returncode != 0:
        raise RuntimeError(f"pre-launch remote checksum check failed on {node}: {vr.stderr.strip()[:160]}")
    remote_hashes: dict[str, str] = {}
    for line in vr.stdout.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2:
            remote_hashes[Path(parts[1].strip()).name] = parts[0].lower()
    mismatched = [name for name, exp in expected_hashes.items() if remote_hashes.get(name) != exp.lower()]
    if mismatched:
        raise RuntimeError(f"pre-launch remote upload checksum mismatch on {node}: {', '.join(mismatched[:5])}")


def _launch(args, state, pending, uploads, command):
    """Reserve just before the first operation that might start remote work."""
    import wait_job_done as watcher

    node, rdir = state["node"], state["rdir"]
    rlog = f"{rdir}/run.log"
    expected_hashes = {src.name: hashlib.sha256(src.read_bytes()).hexdigest() for src in uploads}
    if node == "colab":
        import colab_sync as sync
        large_cb = [s for s in uploads if s.stat().st_size >= SSH_LARGE_FILE_BYTES and _is_safe_for_public_hf(s)] if _hf_transfer_enabled() else []
        small_cb = [s for s in uploads if s not in large_cb]
        if large_cb:
            try:
                items = _ensure_hf_large_blobs(large_cb, expected_hashes)
                py_fetch = _build_remote_hf_fetch_script(
                    HF_TRANSFER_REPO, items, SSH_BLOB_CACHE_DIR, rdir, prefer_mirror=False
                )
                out_cb = sync.run_cell0(py_fetch, timeout_s=600)
                if "HF_PULL_OK" not in (out_cb or ""):
                    raise RuntimeError(f"colab HF large-file pull failed: {(out_cb or '')[-200:]}")
            except Exception as exc:
                print(
                    f"HF_TRANSFER_FALLBACK node=colab files={len(large_cb)} reason={str(exc)[:220]} -> falling back to direct upload",
                    file=sys.stderr,
                )
                small_cb = [*large_cb, *small_cb]
        for src in small_cb:
            ok_up = False
            for attempt_idx in range(1, 3):
                if sync.cmd_upload(argparse.Namespace(local_path=src, remote_path=f"{rdir}/{src.name}")) == 0:
                    ok_up = True
                    break
                if attempt_idx < 2:
                    time.sleep(2.0)
            if not ok_up:
                raise RuntimeError(f"upload failed: {src.name}")
    elif node == "l40s-1":
        import l40s_exec as queue
        large_l40 = [s for s in uploads if s.stat().st_size >= SSH_LARGE_FILE_BYTES and _is_safe_for_public_hf(s)] if _hf_transfer_enabled() else []
        small_l40 = [s for s in uploads if s not in large_l40]
        if large_l40:
            try:
                items = _ensure_hf_large_blobs(large_l40, expected_hashes)
                py_fetch = _build_remote_hf_fetch_script(
                    HF_TRANSFER_REPO, items, L40S_BLOB_CACHE_DIR, rdir, prefer_mirror=True
                )
                out_l40 = queue.run_remote(f"python3 -u -c {shlex.quote(py_fetch)}", timeout=900)
                if "HF_PULL_OK" not in (out_l40 or ""):
                    raise RuntimeError(f"l40s HF large-file pull failed: {(out_l40 or '')[-200:]}")
            except Exception as exc:
                print(
                    f"HF_TRANSFER_FALLBACK node=l40s-1 files={len(large_l40)} reason={str(exc)[:220]} -> falling back to direct upload",
                    file=sys.stderr,
                )
                small_l40 = [*large_l40, *small_l40]
        for src in small_l40:
            last_exc = None
            for attempt_idx in range(1, 3):
                try:
                    queue.upload_file(src, f"{rdir}/{src.name}")
                    last_exc = None
                    break
                except Exception as exc:
                    last_exc = exc
                    if attempt_idx < 2:
                        time.sleep(2.0)
            if last_exc is not None:
                raise RuntimeError(f"l40s upload failed for {src.name}: {type(last_exc).__name__}") from last_exc
        slot = watcher.alloc_l40s_slot(args.task + "_" + state["attempt"][:12])
        job = state["job"] = slot["job_id"]
        rlog = f"/workspace/auto_queue/logs/{job}.log"
        # gpu_queue_runner.py refuses `add` outside explore mode; the login shell on l40s does not inherit ours.
        # Pass ONLY arguments supported by experiments/common/gpu_queue_runner.py `add`; inner _remote_run enforces
        # explicit --remote-timeout / --remote-cpu-limit and PGID cleanup.
        resource = _l40s_effective_resource(args)
        state["l40s_resource"] = resource
        if args.remote_timeout > 0:
            state["remote_timeout_s"] = int(args.remote_timeout)
        if args.remote_cpu_limit > 0:
            state["remote_cpu_limit_s"] = int(args.remote_cpu_limit)
        add_argv = ["env", "AUTO_RESEARCH_MODE=explore", NODE_PYTHON[node], "/workspace/auto_queue/gpu_queue_runner.py",
                    "--work_dir", "/workspace/auto_queue", "add", "--id", job,
                    "--name", args.task, "--cmd", command, "--cwd", rdir,
                    "--priority", str(slot["priority"]), "--resource", resource]
        add = shlex.join(add_argv)
    else:
        ssh = ["ssh", "-n", *SSH_BASE_OPTS, node]
        _upload_ssh_assets(ssh, node, rdir, uploads, expected_hashes)

    _reserve(args, state, pending, rlog)
    # A lost response can follow a successful launch. Keep the same marker and never launch twice.
    try:
        if node == "colab":
            out = sync.run_cell0(f"""
import subprocess
with open({rlog!r}, 'xb') as _log:
    _p = subprocess.Popen(['bash', '-c', {command!r}], cwd={rdir!r},
                          stdout=_log, stderr=subprocess.STDOUT, start_new_session=True)
print('REMOTE_PID=' + str(_p.pid))
""", timeout_s=60)
        elif node == "l40s-1":
            if f"Queued {job} " not in queue.run_remote(add, timeout=45):
                raise RuntimeError("missing queue acknowledgement")
            if state.get("manager_id"):
                state["registration_state"] = "registered"
            tmp = pending.with_suffix(".pending.tmp")
            tmp.write_text(json.dumps(state), encoding="utf-8")
            tmp.replace(pending)
            return
        else:
            launch = f"cd {rdir} || exit 1; nohup bash -c {shlex.quote(command)} >run.log 2>&1 </dev/null & echo REMOTE_PID=$!"
            out = subprocess.run([*ssh, launch], creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=True, capture_output=True, text=True,
                                 timeout=25).stdout
        match = re.fullmatch(r"REMOTE_PID=([1-9]\d*)", out.strip())
        if not match:
            raise RuntimeError("missing remote PID")
        state["pid"] = int(match.group(1))
        if state.get("manager_id"):
            upd_ok, _, _ = _gpu_manager_call([
                "update", "--id", state["manager_id"], "--pid", str(state["pid"]),
                "--note", f"attempt={state['attempt']} state=running",
            ])
            state["registration_state"] = "registered" if upd_ok else "uncertain"
        tmp = pending.with_suffix(".pending.tmp")
        tmp.write_text(json.dumps(state), encoding="utf-8")
        tmp.replace(pending)
    except Exception:
        if state.get("manager_id"):
            state["registration_state"] = "uncertain"
        try:
            tmp = pending.with_suffix(".pending.tmp")
            tmp.write_text(json.dumps(state), encoding="utf-8")
            tmp.replace(pending)
        except OSError:
            pass
        raise


def _harvest(args, state, pending, rjson, local):
    import wait_job_done as watcher

    node, rdir, attempt = state["node"], state["rdir"], state["attempt"]
    pid, job = state["pid"], state["job"]
    if node == "colab":
        import colab_sync as sync
    elif node == "l40s-1":
        import l40s_exec as queue
    rlog = f"{rdir}/run.log"
    marker = f"{rdir}/.done"
    terminal = False
    status = "failed"
    with tempfile.TemporaryDirectory(dir=local.parent) as scratch:
        receipt = Path(scratch) / "receipt"
        result = Path(scratch) / "result"
        try:
            # The old watchers also return zero for PID death/failed queue jobs.
            # Watch the wrapper's terminal receipt, never an experiment checkpoint.
            interval = max(20, args.interval)
            l40s_terminal_failed = False
            if node == "colab":
                log = local.with_name(f"{local.name}.{attempt}.log")
                # Keep colab_active_job marker asserted until final large JSON pull + SHA-256 verification finish below.
                rc = watcher.wait_colab_job(pid, marker, rlog, str(receipt), str(log),
                                           interval, 180, args.max_wait, log_tail_bytes=8192,
                                           keep_active_on_finish=True)
            elif node == "l40s-1":
                rc = watcher.wait_l40s_job(job, max(30, interval), args.max_wait)
                if rc == 4:
                    l40s_terminal_failed = True
                    rc = 0
            else:
                rc = watcher.wait_ssh_job(node, pid, marker, rlog, interval, args.max_wait)
            if rc:
                print(f"REMOTE_WAIT_FAILED attempt={attempt} wait_rc={rc} dir={rdir}", file=sys.stderr)
                return rc

            def pull(src, dst):
                if node == "colab":
                    if sync.cmd_pull(argparse.Namespace(remote_path=src, local_path=dst)):
                        raise RuntimeError("Colab download failed")
                elif node == "l40s-1":
                    queue.download_file(src, dst)
                else:
                    subprocess.run(["scp", *SSH_BASE_OPTS, f"{node}:{src}", str(dst)],
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                   check=True, timeout=90)

            if node != "colab":
                try:
                    pull(marker, receipt)
                except FileNotFoundError:
                    if l40s_terminal_failed:
                        terminal = True
                        raise RuntimeError(
                            f"l40s-1 job terminally failed before writing .done "
                            f"(job={job}, log=/workspace/auto_queue/logs/{job}.log)"
                        )
                    raise
            receipt_vals = json.loads(receipt.read_text(encoding="utf-8"))
            if not isinstance(receipt_vals, list) or len(receipt_vals) not in (3, 4):
                raise RuntimeError("wrong completion receipt")
            identity, exit_code, digest = receipt_vals[0], receipt_vals[1], receipt_vals[2]
            cleanup_confirmed = True if len(receipt_vals) == 3 else bool(receipt_vals[3])
            if identity != attempt or type(exit_code) is not int:
                raise RuntimeError("wrong completion receipt")
            if not cleanup_confirmed:
                # Never release GPU registration or unlink .pending when process-group cleanup was unconfirmed (P0-1a).
                raise RuntimeError(
                    f"REMOTE_GROUP_CLEANUP_INCOMPLETE (exit={exit_code}): process group cleanup unconfirmed; "
                    "reservation retained for reconciliation"
                )
            if exit_code != 0 or not digest:
                terminal = True
                raise RuntimeError(f"missing/failed completion receipt (exit={exit_code})")
            pull(rjson, result)
            raw = result.read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise RuntimeError("result digest mismatch")
            terminal = True
            payload = json.loads(raw.decode("utf-8"), parse_constant=_invalid_number)
            if not isinstance(payload, (dict, list)) or not payload:
                raise ValueError("empty or invalid result")
            for key in args.require_key:
                if not isinstance(payload, dict) or payload.get(key) is None:
                    raise ValueError(f"missing final field: {key}")
            if args.summarizer:
                summary = args.summarizer(result, max_depth=2)
                print(summary if len(summary.encode("utf-8")) <= 1800 else "Summary exceeds 1800 bytes; see result file")
            result.replace(local)
            status = "completed"
            print(f"REMOTE_JOB_HARVESTED node={node} task={args.task} attempt={attempt} "
                  f"sha256={digest} bytes={len(raw)} local_json={local}")
            return 0
        finally:
            if node == "colab":
                watcher._clear_colab_active_marker("harvested" if status == "completed" else status)
            if terminal:
                _finish_registration(state, status, f"attempt={attempt} wait_rc={rc}")
                pending.unlink()
                if status != "completed":
                    print(f"REMOTE_JOB_TERMINAL_RELEASED node={node} attempt={attempt} status={status}",
                          file=sys.stderr)


def _invalid_number(value):
    raise ValueError(f"invalid JSON number {value}")


def _build_g1_run_cmd(script_rel: str, script_args: list[str], out_rel: str,
                      wall_timeout_s: int = 0, cpu_limit_s: int = 0) -> str:
    py_body = "\n".join([
        "import os, pathlib, signal, socket, subprocess, sys, time",
        "from urllib.parse import urlsplit",
        f"out = str(pathlib.Path(os.environ['OUT_DIR']) / {out_rel!r})",
        "pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)",
        f"argv = [{script_rel!r}, *{script_args!r}]",
        "argv = [a.replace('{out}', out) for a in argv]",
        "sep = os.pathsep",
        "_cwd = pathlib.Path.cwd().resolve()",
        "_sdir = pathlib.Path(argv[0]).resolve().parent",
        "_pp_items = [str(_cwd), str(_cwd / 'experiments' / 'common'), str(_sdir)]",
        "if (_sdir / 'scripts').is_dir(): _pp_items.append(str(_sdir / 'scripts'))",
        "if os.environ.get('PYTHONPATH'): _pp_items.append(os.environ['PYTHONPATH'])",
        "pp = sep.join(dict.fromkeys(_pp_items))",
        "env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONPATH=pp)",
        "for _k in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY'):",
        "    _v = (env.get(_k) or '').strip()",
        "    if not _v: continue",
        "    try:",
        "        _u = urlsplit(_v if '://' in _v else 'http://' + _v)",
        "        _h, _p = (_u.hostname or '').lower(), _u.port",
        "    except ValueError:",
        "        continue",
        "    if _h in ('127.0.0.1','localhost','::1') and _p:",
        "        try:",
        "            with socket.create_connection((_h, int(_p)), timeout=0.5): pass",
        "        except OSError:",
        "            env.pop(_k, None)",
        "if not (env.get('COLAB_RELEASE_TAG') or pathlib.Path('/content').is_dir()) and not any((env.get(_k) or '').strip() for _k in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY','all_proxy','ALL_PROXY')):",
        "    env.setdefault('PIP_INDEX_URL', 'https://pypi.tuna.tsinghua.edu.cn/simple')",
        "    env.setdefault('PIP_EXTRA_INDEX_URL', 'https://mirrors.aliyun.com/pypi/simple')",
        "    env.setdefault('PIP_TRUSTED_HOST', 'pypi.tuna.tsinghua.edu.cn mirrors.aliyun.com')",
        "    env.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')",
        f"_wlim, _clim = {int(wall_timeout_s or 0)}, {int(cpu_limit_s or 0)}",
        "_kw = dict(env=env)",
        "if os.name == 'posix':",
        "    _kw['start_new_session'] = True",
        "    if _clim > 0:",
        "        def _rl():",
        "            try:",
        "                import resource; resource.setrlimit(resource.RLIMIT_CPU, (_clim, _clim + 5))",
        "            except Exception as _e: print(f'[remote-hard-stop] warn: RLIMIT_CPU failed: {_e}', file=sys.stderr, flush=True)",
        "        _kw['preexec_fn'] = _rl",
        "_csig = [0]",
        "def _on_sig(sn, _fr): _csig[0] = sn",
        "for _sn in ('SIGTERM','SIGINT'):",
        "    _sg = getattr(signal, _sn, None)",
        "    if _sg is not None:",
        "        try: signal.signal(_sg, _on_sig)",
        "        except Exception: pass",
        "_p = subprocess.Popen([sys.executable, '-u', *argv], **_kw)",
        "_t0, _pg, _seen = time.monotonic(), (_p.pid if os.name == 'posix' else None), {}",
        "def _alive():",
        "    if os.name != 'posix' or not _pg: return False",
        "    try: os.killpg(_pg, 0); return True",
        "    except ProcessLookupError: return False",
        "    except PermissionError: return True",
        "    except OSError: return False",
        "def _kg():",
        "    if os.name == 'posix' and _pg:",
        "        try: os.killpg(_pg, signal.SIGTERM)",
        "        except OSError: pass",
        "        _dl = time.monotonic() + 3.0",
        "        while _alive() and time.monotonic() < _dl: _p.poll(); time.sleep(0.1)",
        "        if _alive():",
        "            try: os.killpg(_pg, signal.SIGKILL)",
        "            except OSError: pass",
        "            _dl2 = time.monotonic() + 2.0",
        "            while _alive() and time.monotonic() < _dl2: _p.poll(); time.sleep(0.1)",
        "        try: _p.wait(timeout=1.0)",
        "        except Exception: pass",
        "        return not _alive()",
        "    try: _p.terminate(); _p.wait(timeout=3.0)",
        "    except Exception:",
        "        try: _p.kill(); _p.wait(timeout=2.0)",
        "        except Exception: pass",
        "    return _p.poll() is not None",
        "def _pcpu():",
        "    if os.name != 'posix' or not pathlib.Path('/proc').is_dir(): return 0.0",
        "    _clk = os.sysconf('SC_CLK_TCK') if hasattr(os, 'sysconf') else 100",
        "    _lc = 0",
        "    for _e in pathlib.Path('/proc').iterdir():",
        "        if not _e.name.isdigit(): continue",
        "        try:",
        "            _s = (_e / 'stat').read_text(encoding='ascii', errors='ignore'); _r = _s.rfind(')')",
        "            if _r == -1: continue",
        "            _f = _s[_r+2:].split()",
        "            if len(_f) >= 20 and int(_f[2]) == _pg:",
        "                _k = (int(_e.name), int(_f[19])); _st = int(_f[11]) + int(_f[12])",
        "                if _st > _seen.get(_k, 0): _seen[_k] = _st",
        "                _lc += _st + int(_f[13]) + int(_f[14])",
        "        except (OSError, ValueError): continue",
        "    return max(sum(_seen.values()), _lc) / float(_clk or 100)",
        "def _poll4():",
        "    if os.name == 'posix' and hasattr(os, 'wait4'):",
        "        try: _wp, _ws, _ru = os.wait4(_p.pid, os.WNOHANG)",
        "        except ChildProcessError: return _p.poll(), 0.0",
        "        if _wp == 0: return None, 0.0",
        "        _rc = (-os.WTERMSIG(_ws) if os.WIFSIGNALED(_ws) else (os.WEXITSTATUS(_ws) if os.WIFEXITED(_ws) else 1))",
        "        _p.returncode = _rc",
        "        return _rc, float(getattr(_ru, 'ru_utime', 0.0)) + float(getattr(_ru, 'ru_stime', 0.0))",
        "    return _p.poll(), 0.0",
        "while True:",
        "    if _csig[0]:",
        "        print(f'[remote-hard-stop] wrapper signal={_csig[0]}; killing process group', file=sys.stderr, flush=True)",
        "        if not _kg(): print('[remote-hard-stop] group_cleanup_incomplete', file=sys.stderr, flush=True); sys.exit(142)",
        "        sys.exit(128 + _csig[0])",
        "    _rc, _ru_cpu = _poll4()",
        "    if _rc is not None:",
        "        if _rc < 0: print(f'[remote-hard-stop] child terminated by signal {-_rc}', file=sys.stderr, flush=True)",
        "        if _clim > 0:",
        "            _fcpu = max(_ru_cpu, _pcpu() if _pg is not None else 0.0)",
        "            if _fcpu >= _clim: print(f'[remote-hard-stop] cpu_limit_s={_clim} exceeded on exit (final_cpu={_fcpu:.2f}s)', file=sys.stderr, flush=True); _rc = 137",
        "        if _alive():",
        "            print('[remote-hard-stop] sweeping lingering child process group', file=sys.stderr, flush=True)",
        "            if not _kg(): print('[remote-hard-stop] group_cleanup_incomplete', file=sys.stderr, flush=True); sys.exit(142)",
        "        sys.exit(_rc)",
        "    if _wlim > 0 and (time.monotonic() - _t0) >= _wlim:",
        "        print(f'[remote-hard-stop] wall_timeout_s={_wlim} exceeded; killing process group', file=sys.stderr, flush=True)",
        "        if not _kg(): print('[remote-hard-stop] group_cleanup_incomplete', file=sys.stderr, flush=True); sys.exit(142)",
        "        sys.exit(124)",
        "    if _clim > 0 and _pg is not None and _pcpu() >= _clim:",
        "        print(f'[remote-hard-stop] cpu_limit_s={_clim} exceeded; killing process group', file=sys.stderr, flush=True)",
        "        if not _kg(): print('[remote-hard-stop] group_cleanup_incomplete', file=sys.stderr, flush=True); sys.exit(142)",
        "        sys.exit(137)",
        "    time.sleep(0.5)",
    ])
    return f"python3 -u -c {shlex.quote(py_body)}"


def _run_g1_remote(args, node: str, exp_dir: Path, script_path: Path, uploads: list[Path],
                   explicit_extra: list[Path], script_args: list[str], out_rel: str, local: Path, pending: Path,
                   state: dict | None, attempt: str, request: str, legacy_requests: tuple[str, ...] = ()) -> int:
    import colab_remote as g1

    gpu_tier, fallbacks = G1_REMOTE_NODES[node]
    fallbacks = list(fallbacks)
    explicit_env = (getattr(args, "remote_env", "") or "").strip()
    # boden's system Python has no torch: any job that may land there names the sim311 env (Colab ignores it).
    remote_env = explicit_env or ("sim311" if "boden-4090d" in (gpu_tier, *fallbacks) else "")
    if state and not explicit_env and isinstance(state.get("env"), str):
        # A reservation made before this default changed keeps its recorded env, so it still resumes.
        remote_env = state["env"]
    exp_rel = exp_dir.relative_to(REPO_ROOT).as_posix()
    script_rel = script_path.relative_to(REPO_ROOT).as_posix()
    # --remote-timeout 0 means unlimited for the inner watchdog (never kill long jobs at local --max-wait).
    remote_timeout_s = int(args.remote_timeout) if args.remote_timeout > 0 else 0
    remote_cpu_limit_s = int(args.remote_cpu_limit) if args.remote_cpu_limit > 0 else 0
    run_cmd = _build_g1_run_cmd(script_rel, script_args, out_rel,
                                wall_timeout_s=remote_timeout_s, cpu_limit_s=remote_cpu_limit_s)
    # Decouple G1 job.json timeout_min completely from local --max-wait:
    # when remote_timeout=0 (unlimited), use AUTO_RESEARCH_G1_DEFAULT_TIMEOUT_MIN (default 1440 min = 24h).
    default_g1_timeout_min = max(720, int(os.environ.get("AUTO_RESEARCH_G1_DEFAULT_TIMEOUT_MIN") or 1440))
    timeout_min = (
        max(5, (remote_timeout_s + 59) // 60)
        if remote_timeout_s > 0
        else default_g1_timeout_min
    )

    if args.dry_run:
        files = {src.name: hashlib.sha256(src.read_bytes()).hexdigest() for src in uploads}
        print(json.dumps(dict(
            preflight="PASS_STRICT", stage=args.stage, node=node, task=args.task,
            gpu=gpu_tier, gpu_fallback=fallbacks, env=remote_env, remote_cmd=run_cmd,
            remote_dir=f"colab_bridge/{args.task}", remote_json=out_rel,
            remote_timeout_s=remote_timeout_s,
            remote_cpu_limit_s=remote_cpu_limit_s if remote_cpu_limit_s > 0 else None,
            remote_hard_stop=True,
            local_json=str(local), uploads=list(files), require_key=args.require_key,
        )))
        return 0

    local.parent.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", args.task).strip("_")[:36] or "job"
    job_id = state["job"] if state else f"{slug}_{attempt[:12]}"
    rdir = f"colab_bridge/{job_id}"

    setup_cmd = getattr(args, "setup_cmd", "") or ""
    share_ok = bool(getattr(args, "share_ok", False))

    def inputs_changed() -> bool:
        """A harvest must answer the inputs that were dispatched (checked on resume and again before harvest).
        A reservation that did not record them cannot be checked and is left for a person."""
        if not all(k in state for k in ("source_sha", "env", "setup", "script")):
            changed = ["reservation-without-recorded-inputs"]
        else:
            changed = [k for k, now in (("env", remote_env), ("setup", setup_cmd), ("script", script_rel))
                       if state[k] != now]
            # A packed run is not an exclusive one (timing results differ): the flag is part of the job. Older
            # reservations never set it, so they count as exclusive.
            if bool(state.get("share_ok", False)) != share_ok:
                changed.append("share_ok")
            g1._git(REPO_ROOT, ["fetch", "--no-tags", G1_REMOTE_ORIGIN,
                                f"+refs/heads/colab-jobs/{job_id}:refs/colab_remote/jobs/{job_id}"],
                    remote_op=True, check=False)
            changed += g1.snapshot_drift(REPO_ROOT, state["source_sha"], exp_rel,
                                         [e.relative_to(REPO_ROOT).as_posix() for e in explicit_extra])
        if changed:
            print(f"REMOTE_JOB_INPUT_CHANGED job_id={job_id} changed={','.join(changed[:5])}: the dispatched job is "
                  f"kept; restore the inputs to resume, or cancel it (colab_remote.py cancel --job-id {job_id}) "
                  f"and remove {pending} before dispatching again", file=sys.stderr)
        return bool(changed)

    if state is not None:
        sv = int(state.get("request_schema_version") or 1)
        is_legacy = sv < 3
        req_ok = (state["request"] == request) or (is_legacy and bool(args.resume_attempt) and state["request"] in legacy_requests)
        same_target = (state["task"], state["node"], state["rdir"]) == (args.task, node, rdir)
        if not req_ok or not same_target:
            if same_target and inputs_changed():
                return 2
            print(f"destination reserved by another request: {pending}", file=sys.stderr)
            return 2
        if is_legacy:
            print(f"REMOTE_JOB_LEGACY_RESUME schema=v{sv} node={node} attempt={attempt} job_id={job_id}")
        if inputs_changed():
            return 2
        print(f"REMOTE_JOB_RESUMED node={node} attempt={attempt} job_id={job_id}")
    else:
        source_sha = g1.stage_experiment_snapshot(
            REPO_ROOT, G1_REMOTE_ORIGIN, exp_dir, exp_rel, job_id, extra_files=explicit_extra, push_if_needed=True
        )
        ns = argparse.Namespace(
            gpu=gpu_tier, gpu_fallback=list(fallbacks), timeout_min=timeout_min,
            required_env=[], env=remote_env, setup_cmd=setup_cmd,
            smoke_cmd="nvidia-smi -L", run_cmd=run_cmd,
            artifact=[out_rel], done_file=out_rel, require_key=list(args.require_key),
            done_criteria="", share_ok=share_ok,
        )
        payload = g1._build_job_payload(ns, job_id, source_sha, exp_rel)
        job_bytes = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        commit_sha = g1._commit_single_added_file(
            REPO_ROOT,
            parent_sha=source_sha,
            rel_posix_path=f"colab_bridge/jobs/{job_id}/job.json",
            content_bytes=job_bytes,
            message=f"chore(colab-job): dispatch {job_id}",
        )
        state = dict(task=args.task, node=node, attempt=attempt, rdir=rdir, request=request, request_schema_version=3,
                     pid=None, job=job_id,
                     source_sha=source_sha, env=remote_env, setup=setup_cmd, script=script_rel, share_ok=share_ok)
        _reserve(args, state, pending, f"colab-results/{job_id}")
        g1._git(REPO_ROOT, ["push", G1_REMOTE_ORIGIN, f"{commit_sha}:refs/heads/colab-jobs/{job_id}"], remote_op=True)

    # Reconcile interrupted push if reservation existed before branch landed on remote
    chk_ls = g1._git(REPO_ROOT, ["ls-remote", G1_REMOTE_ORIGIN, f"refs/heads/colab-jobs/{job_id}"], remote_op=True, check=False)
    if chk_ls.returncode == 0 and not chk_ls.stdout.strip():
        raise RuntimeError(f"pending reservation {job_id} missing colab-jobs/{job_id} on remote; inspect before removing {pending}")

    terminal = False
    fin_status = "failed"
    poll_sec = float(min(60, max(1, int(args.interval))))
    wait_rc = g1.cmd_wait(argparse.Namespace(
        repo=REPO_ROOT, remote=G1_REMOTE_ORIGIN, job_id=job_id,
        timeout_sec=float(args.max_wait), poll_sec=poll_sec,
    ))
    try:
        if wait_rc:
            print(f"REMOTE_WAIT_FAILED attempt={attempt} wait_rc={wait_rc} job_id={job_id}", file=sys.stderr)
            return wait_rc
        if inputs_changed():  # edited while the job ran: keep the reservation, harvest nothing
            return 2

        try:
            info = g1.collect_job(REPO_ROOT, G1_REMOTE_ORIGIN, job_id, dest_overrides={out_rel: local},
                                  expected_source_sha=state.get("source_sha", ""))
        except (ValueError, RuntimeError, FileNotFoundError) as exc:
            # Result branch landed on remote; inspect structured status.json/result.json in addition to exception text
            # so exit_code=142 or cleanup_confirmed=False NEVER releases registration or deletes .pending (P1).
            msg = str(exc)
            cleanup_unconfirmed = (
                "group_cleanup_incomplete" in msg
                or "exit_code=142" in msg
                or "rc=142" in msg
                or "code 142" in msg
                or "exit 142" in msg
            )
            if not cleanup_unconfirmed:
                for rel_meta in (f"colab_bridge/results/{job_id}/status.json", f"colab_bridge/results/{job_id}/result.json"):
                    sh = g1._git(REPO_ROOT, ["show", f"refs/colab_remote/results/{job_id}:{rel_meta}"], check=False)
                    if sh.returncode == 0:
                        try:
                            meta = json.loads(sh.stdout.decode("utf-8", "replace"))
                            if isinstance(meta, dict):
                                ec = meta.get("exit_code", meta.get("rc", meta.get("returncode")))
                                if ec == 142 or meta.get("cleanup_confirmed") is False:
                                    cleanup_unconfirmed = True
                                    break
                        except ValueError:
                            pass
            if not cleanup_unconfirmed and "not found on remote" not in msg and "git fetch" not in msg:
                terminal = True
            raise

        terminal = True
        raw = info["artifacts_bytes"][out_rel]
        digest = hashlib.sha256(raw).hexdigest()
        if args.summarizer:
            summary = args.summarizer(local, max_depth=2)
            print(summary if len(summary.encode("utf-8")) <= 1800 else "Summary exceeds 1800 bytes; see result file")
        fin_status = "completed"
        print(f"REMOTE_JOB_HARVESTED node={node} task={args.task} attempt={attempt} "
              f"job_id={job_id} sha256={digest} bytes={len(raw)} local_json={local}")
        return 0
    finally:
        if terminal and pending.exists():
            _finish_registration(state, fin_status, f"job_id={job_id} attempt={attempt} wait_rc={wait_rc}")
            pending.unlink()


def main() -> int:
    ap = argparse.ArgumentParser(description="Dispatch a single experiment and verify its result")
    ap.add_argument("--dir", required=True, help="Experiment directory relative to repo (e.g. experiments/nv8_05_...)")
    ap.add_argument("--script", required=True, help="Local Python script to upload and run")
    ap.add_argument("--script-args", default="", help="CLI arguments passed to the remote Python script")
    ap.add_argument("--node", default="auto", help="auto | " + " | ".join(sorted({*NODE_PYTHON, *G1_REMOTE_NODES})))
    ap.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES index on target node (default 0)")
    ap.add_argument("--task", required=True, help="Unique task name for GPU Manager & queue slot")
    ap.add_argument("--stage", choices=("probe", "tier1", "confirm"), default="confirm",
                    help="Only the initial probe may start before its results manifest exists")
    ap.add_argument("--resume-attempt", help="Only collect this existing attempt; never launch new work")
    ap.add_argument("--allow-unregistered", action="store_true",
                    help="Debug override: allow launching even if GPU Manager pre-registration fails")
    ap.add_argument("--remote-dir", default="", help="Parent directory for isolated attempts")
    ap.add_argument("--remote-json", required=True, help="Expected remote output JSON path (or filename under remote-dir)")
    ap.add_argument("--local-json", default="", help="Local destination JSON path (defaults to <dir>/results/<remote-json-name>)")
    ap.add_argument("--vram-mib", type=int, default=6000)
    ap.add_argument("--interval", type=int, default=45)
    ap.add_argument("--max-wait", type=int, default=14400)
    ap.add_argument("--remote-timeout", type=int, default=0,
                    help="Explicit remote hard wall-clock timeout in seconds (0 = unlimited on SSH/L40S/Colab; "
                         "on G1 remote nodes boden-4090d/colab-g1 defaults to 24h=1440m with 12h floor; never reuses local --max-wait)")
    ap.add_argument("--remote-cpu-limit", type=int, default=0,
                    help="Explicit remote hard process-group CPU seconds cap (0 = unlimited)")
    ap.add_argument("--extra-upload", action="append", default=[], help="Additional local files to upload into remote-dir")
    ap.add_argument("--remote-env", default="", help="Optional shared venv name on remote g1 nodes (boden-4090d defaults to 'sim311')")
    ap.add_argument("--setup-cmd", default="", help="Optional setup shell command for remote g1 nodes (boden-4090d / colab-g1)")
    ap.add_argument("--l40s-resource", choices=("auto", "cpu", "exclusive"), default="auto",
                    help="L40S only: cpu for verified CPU-only jobs, exclusive for timing, auto otherwise")
    ap.add_argument("--share-ok", action="store_true",
                    help="g1 nodes: the executor may pack this job with others on one GPU (ordinary training only; "
                         "never for wall-clock/FPS/latency measurements). Default: exclusive GPU")
    ap.add_argument("--dry-run", action="store_true", help="Run strict preflight and print the plan without SSH")
    ap.add_argument("--summarize", action="store_true", help="Include a short tier1_harness summary (requires NumPy)")
    ap.add_argument("--require-key", action="append", default=[], help="Required final JSON field (repeatable)")
    args = ap.parse_args()

    if os.environ.get("AUTO_RESEARCH_MODE") != "explore":
        ap.error("remote experiment dispatch requires AUTO_RESEARCH_MODE=explore")

    exp_dir = (REPO_ROOT / args.dir).resolve()
    script_path = (REPO_ROOT / args.script).resolve()
    if not script_path.is_file():
        script_path = (exp_dir / args.script).resolve()
    if not exp_dir.is_dir() or not script_path.is_file():
        ap.error(f"missing experiment dir ({exp_dir}) or script ({script_path})")

    if not script_path.is_relative_to(exp_dir):
        ap.error("--script must belong to the preflight directory")
    if args.node == "auto" and args.gpu != "0":
        ap.error("auto mode checks GPU 0 only; use an explicit node for other GPUs")

    _run_preflight_strict(exp_dir, args.stage)

    local = (Path(args.local_json) if args.local_json else exp_dir / "results" / Path(args.remote_json).name).resolve()
    pending = local.with_name(local.name + ".pending")
    if args.dry_run:
        return _dispatch(ap, args, script_path, local, pending, None)

    # The OS releases this short-lived ownership on crash. The durable reservation
    # survives until a matching remote receipt, including between CLI invocations.
    key = hashlib.sha256(os.fsencode(os.path.normcase(str(local)))).hexdigest()
    with (Path(tempfile.gettempdir()) / f"auto-research-{key}.lock").open("a+b") as guard:
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print(f"destination busy: {local}", file=sys.stderr)
            return 2
        state = None
        if pending.exists():
            try:
                state = json.loads(pending.read_text(encoding="utf-8"))
                if (not isinstance(state, dict) or (state.get("node") not in NODE_PYTHON and state.get("node") not in G1_REMOTE_NODES)
                        or not re.fullmatch(r"[0-9a-f]{32}", state.get("attempt", ""))
                        or not {"pid", "job", "request", "rdir", "task"} <= state.keys()
                        or (state["pid"] is not None and (type(state["pid"]) is not int or state["pid"] <= 0))
                        or (state["node"] == "l40s-1" and not re.fullmatch(r"[a-z0-9_]+", state["job"] or ""))
                        or (state["node"] in G1_REMOTE_NODES and not re.fullmatch(r"[A-Za-z0-9_-]+", state["job"] or ""))):
                    raise ValueError
            except (ValueError, TypeError, OSError):
                print(f"unrecognized reservation: {pending}", file=sys.stderr)
                return 2
        if args.resume_attempt and (not state or state["attempt"] != args.resume_attempt):
            print(f"remote reservation missing or changed: {pending}", file=sys.stderr)
            return 2
        return _dispatch(ap, args, script_path, local, pending, state)


def _dispatch(ap, args, script_path, local, pending, state):
    node = args.node.strip()
    if node == "auto":
        node = state["node"] if state else _select_auto_node()
    if node in BANNED_NODES:
        ap.error(f"node '{node}' is strictly banned by governance rules")
    if node not in NODE_PYTHON and node not in G1_REMOTE_NODES:
        ap.error(f"unsupported node '{node}'; expected one of {sorted({*NODE_PYTHON, *G1_REMOTE_NODES})}")

    args.summarizer = None
    if args.summarize:
        from experiments.common.tier1_harness import summarize_result_json
        args.summarizer = summarize_result_json
    if not re.fullmatch(r"\d+", args.gpu) or args.max_wait <= 0:
        ap.error("expected a single GPU index and a positive wait timeout")
    attempt = state["attempt"] if state else uuid.uuid4().hex
    base = args.remote_dir.rstrip("/") or ("/workspace/auto_queue/jobs" if node == "l40s-1" else "/tmp/auto_research")
    if not re.fullmatch(r"/[a-zA-Z0-9_./-]+", base) or ".." in base.split("/"):
        ap.error("unsafe remote root")
    rdir = f"{base}/{attempt}"
    name = args.remote_json
    if name.startswith("/"):
        if not args.remote_dir or not name.startswith(base + "/"):
            ap.error("absolute --remote-json requires its --remote-dir prefix")
        name = name[len(base) + 1:]
    if not re.fullmatch(r"[A-Za-z0-9_./-]+\.json", name) or name.startswith("/") or ".." in name.split("/"):
        ap.error("expected an output .json under the attempt directory")
    rjson = f"{rdir}/{name}"
    explicit_extra = [(REPO_ROOT / path).resolve() for path in args.extra_upload]
    uploads = [script_path, *explicit_extra]
    g1_extra = list(explicit_extra)
    if len({src.name for src in uploads}) != len(uploads):
        ap.error("missing, duplicate, unsafe or conflicting input/output path")
    repo_res = REPO_ROOT.resolve()
    for common in ("tier1_harness.py", "stage0_3d_runners.py"):
        raw_common = repo_res / "experiments" / "common" / common
        if not os.path.lexists(raw_common):
            continue
        path = raw_common.resolve()
        if path != raw_common or not path.is_file():
            ap.error(f"redirected or invalid shared common helper path: {raw_common}")
        # Always include canonical experiments/common helper in G1 snapshot & drift list
        # even when a same-SHA copy exists in the workdir (G1 preserves repo-relative paths).
        if path not in g1_extra:
            g1_extra.append(path)
        same_name = [u for u in uploads if u.name == path.name]
        if not same_name:
            uploads.append(path)
        else:
            existing = same_name[0]
            if existing != path:
                if not existing.is_file():
                    ap.error("missing, duplicate, unsafe or conflicting input/output path")
                if hashlib.sha256(existing.read_bytes()).hexdigest() != hashlib.sha256(path.read_bytes()).hexdigest():
                    ap.error(f"conflicting override of shared common helper {path.name}: sha256 mismatch with experiments/common/{path.name}")
    if (len({src.name for src in uploads}) != len(uploads) or
            any(not src.is_file() or not re.fullmatch(r"[\w.-]+", src.name)
                or src.name in {".done", ".done.tmp", "run.log", name} for src in uploads)
            or local in uploads or local.suffix != ".json"):
        ap.error("missing, duplicate, unsafe or conflicting input/output path")
    files = {src.name: hashlib.sha256(src.read_bytes()).hexdigest() for src in uploads}
    if node in G1_REMOTE_NODES:
        exp_dir = (REPO_ROOT / args.dir).resolve()
        if not exp_dir.is_relative_to(REPO_ROOT) or any(not u.is_relative_to(REPO_ROOT) for u in uploads):
            ap.error(f"node '{node}' requires --dir and uploads to reside inside {REPO_ROOT}")
        g1_args: list[str] = []
        for arg in shlex.split(args.script_args):
            if args.remote_json.startswith("/") and (arg == args.remote_json or arg.endswith("=" + args.remote_json)):
                arg = arg.removesuffix(args.remote_json) + "{out}"
            g1_args.append(arg)
        remote_timeout_s = int(args.remote_timeout) if args.remote_timeout > 0 else 0
        remote_cpu_limit_s = int(args.remote_cpu_limit) if args.remote_cpu_limit > 0 else 0
        inputs = [args.task, args.stage, args.gpu, node, name, files, g1_args, sorted(args.require_key),
                  remote_timeout_s, remote_cpu_limit_s, bool(args.share_ok)]
        legacy_inputs_v1 = [args.task, args.stage, args.gpu, node, name, files, g1_args, sorted(args.require_key)]
        # v2 (484fd72) mistakenly hashed max_wait when remote_timeout==0; allow pure --resume-attempt collection only.
        legacy_inputs_v2 = [args.task, args.stage, args.gpu, node, name, files, g1_args, sorted(args.require_key),
                            (args.remote_timeout if args.remote_timeout > 0 else args.max_wait), remote_cpu_limit_s, bool(args.share_ok)]
        request = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
        legacy_requests = (
            hashlib.sha256(json.dumps(legacy_inputs_v1, sort_keys=True).encode()).hexdigest(),
            hashlib.sha256(json.dumps(legacy_inputs_v2, sort_keys=True).encode()).hexdigest(),
        )
        try:
            return _run_g1_remote(args, node, exp_dir, script_path, uploads, g1_extra, g1_args, name, local, pending, state, attempt, request, legacy_requests=legacy_requests)
        except Exception as exc:
            reason = type(exc).__name__ if isinstance(exc, subprocess.SubprocessError) else str(exc)
            event = "REMOTE_JOB_PENDING" if pending.exists() else "REMOTE_JOB_FAILED"
            print(f"{event} node={node} task={args.task}: {reason[:300]}", file=sys.stderr)
            return 1

    argv = [script_path.name]
    for arg in shlex.split(args.script_args):
        if args.remote_json.startswith("/") and (arg == args.remote_json or arg.endswith("=" + args.remote_json)):
            arg = arg.removesuffix(args.remote_json) + rjson
        argv.append(arg.replace("{out}", rjson))
    # --remote-timeout 0 means unlimited (never hard-kill remote jobs when local --max-wait expires).
    remote_timeout_s = int(args.remote_timeout) if args.remote_timeout > 0 else 0
    remote_cpu_limit_s = int(args.remote_cpu_limit) if args.remote_cpu_limit > 0 else 0
    call = (attempt, files, argv, name, remote_timeout_s, remote_cpu_limit_s)
    source = inspect.getsource(_remote_run) + f"\n_remote_run(*{call!r})"
    prefix = ["taskset", "-c", "0-11,14-31"] if node == "4090-D" else []
    env = ["env", f"CUDA_VISIBLE_DEVICES={args.gpu}", "PYTHONUNBUFFERED=1", *NODE_EXTRA_ENV.get(node, ())]
    if node in NODE_PYTHONPATH:
        env.append(f"PYTHONPATH={NODE_PYTHONPATH[node]}")
    if node == "l40s-1" and state is None and not args.dry_run:
        counts = _probe_l40s_counts()
        if counts is not None and counts[1] >= 1:
            print(
                f"L40S_CONGESTION_NOTICE running={counts[0]} pending={counts[1]}: "
                "prefer `--node auto`, which sends work to boden-4090d or platform Colab while l40s-1 has a backlog",
                file=sys.stderr,
            )
    command = shlex.join([*env, *prefix, NODE_PYTHON[node], "-c", source])
    if args.dry_run:
        print(json.dumps(dict(preflight="PASS_STRICT", stage=args.stage, node=node, task=args.task,
                              remote_cmd=shlex.join([*env, *prefix, NODE_PYTHON[node], "-u", *argv]),
                              remote_dir=rdir, remote_json=rjson,
                              remote_timeout_s=remote_timeout_s if remote_timeout_s > 0 else None,
                              remote_cpu_limit_s=remote_cpu_limit_s if remote_cpu_limit_s > 0 else None,
                              remote_hard_stop=True,
                              local_json=str(local), uploads=list(files), require_key=args.require_key)))
        return 0

    local.parent.mkdir(parents=True, exist_ok=True)
    eff_res = _l40s_effective_resource(args) if node == "l40s-1" else ""
    inputs = [args.task, args.stage, args.gpu, node, rjson, files, argv, sorted(args.require_key),
              remote_timeout_s, remote_cpu_limit_s, eff_res, bool(args.share_ok)]
    legacy_inputs_v1 = [args.task, args.stage, args.gpu, node, rjson, files, argv, sorted(args.require_key)]
    legacy_inputs_v2 = [args.task, args.stage, args.gpu, node, rjson, files, argv, sorted(args.require_key),
                        (args.remote_timeout if args.remote_timeout > 0 else args.max_wait), remote_cpu_limit_s, eff_res, bool(args.share_ok)]
    request = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    legacy_requests = (
        hashlib.sha256(json.dumps(legacy_inputs_v1, sort_keys=True).encode()).hexdigest(),
        hashlib.sha256(json.dumps(legacy_inputs_v2, sort_keys=True).encode()).hexdigest(),
    )
    try:
        if state is None:
            state = dict(task=args.task, node=node, attempt=attempt, rdir=rdir,
                         request=request, request_schema_version=3, pid=None, job=None)
            if node == "l40s-1":
                state["l40s_resource"] = _l40s_effective_resource(args)
            _launch(args, state, pending, uploads, command)
        else:
            if node == "l40s-1" and (state["task"], state["node"], state["rdir"]) == (args.task, node, rdir):
                req_res = _l40s_effective_resource(args)
                prev_res = state.get("l40s_resource")
                if (req_res == "exclusive" and prev_res != "exclusive") or (prev_res is not None and prev_res != req_res):
                    print(
                        f"destination L40S resource mode mismatch (requested={req_res}, reserved={prev_res or 'unproven'}): {pending}",
                        file=sys.stderr,
                    )
                    return 2
            sv = int(state.get("request_schema_version") or 1)
            is_legacy = sv < 3
            req_ok = (state["request"] == request) or (is_legacy and bool(args.resume_attempt) and state["request"] in legacy_requests)
            if not req_ok or (state["task"], state["node"], state["rdir"]) != (args.task, node, rdir):
                print(f"destination reserved by another request: {pending}", file=sys.stderr)
                return 2
            if is_legacy:
                print(f"REMOTE_JOB_LEGACY_RESUME schema=v{sv} node={node} attempt={attempt}")
            else:
                print(f"REMOTE_JOB_RESUMED node={node} attempt={attempt}")
        return _harvest(args, state, pending, rjson, local)
    except Exception as exc:
        # A subprocess exception may include the entire command or notebook cell.
        reason = type(exc).__name__ if isinstance(exc, subprocess.SubprocessError) else str(exc)
        event = "REMOTE_JOB_PENDING" if pending.exists() else "REMOTE_JOB_FAILED"
        print(f"{event} node={node} dir={rdir}: {reason[:300]}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
