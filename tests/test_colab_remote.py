"""Offline end-to-end tests for remote Colab (g1) Git-branch bridge using a local bare repo."""
from __future__ import annotations

import contextlib
import datetime
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts/offline_queue") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts/offline_queue"))

import colab_remote as cr


def _git(cwd: Path, *args: str, input_bytes: bytes | None = None) -> str:
    env = os.environ.copy()
    env.update(
        GIT_AUTHOR_NAME="Lei Qian",
        GIT_AUTHOR_EMAIL="qlei34151@gmail.com",
        GIT_COMMITTER_NAME="Lei Qian",
        GIT_COMMITTER_EMAIL="qlei34151@gmail.com",
        GIT_TERMINAL_PROMPT="0",
    )
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        input=input_bytes,
        stdin=subprocess.DEVNULL if input_bytes is None else None,
        capture_output=True,
        env=env,
        check=True,
    )
    return proc.stdout.decode("utf-8", errors="replace").strip()


class TestColabRemoteBridge(unittest.TestCase):
    def setUp(self) -> None:
        td = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(td.cleanup)
        self.base = Path(td.name).resolve()
        self.bare = self.base / "remote.git"
        self.work = self.base / "work"
        self.bare.mkdir()
        self.work.mkdir()

        _git(self.bare, "init", "--bare")
        _git(self.work, "init", "-b", "main")
        _git(self.work, "config", "user.name", "Lei Qian")
        _git(self.work, "config", "user.email", "qlei34151@gmail.com")
        _git(self.work, "remote", "add", "origin", str(self.bare))

        self.exp_rel = "experiments/demo_probe"
        self.exp_dir = self.work / self.exp_rel
        self.exp_dir.mkdir(parents=True)
        novelty = {
            "stage": "gateA",
            "date": str(datetime.date.today()),
            "openreview_attribution_clean": True,
            "searchers": [
                {"id": "sA", "queries": ["q1", "q2", "q3", "q4", "q5"]},
                {"id": "sB", "queries": ["q6", "q7", "q8", "q9", "q10"]},
            ],
        }
        (self.exp_dir / "novelty_audit_log.json").write_text(
            json.dumps(novelty, indent=2) + "\n", encoding="utf-8"
        )
        (self.exp_dir / "run_probe.py").write_text(
            "import json, os, pathlib\n"
            "out = pathlib.Path(os.environ['OUT_DIR']) / 'result.json'\n"
            "out.write_text(json.dumps({'comparison': {'delta_pp': 6.5}}), encoding='utf-8')\n",
            encoding="utf-8",
        )
        _git(self.work, "add", "--", f"{self.exp_rel}/novelty_audit_log.json", f"{self.exp_rel}/run_probe.py")
        _git(self.work, "commit", "-m", "init probe experiment")
        _git(self.work, "push", "-u", "origin", "main")
        self.source_sha = _git(self.work, "rev-parse", "HEAD")

    def _run_cli(self, *argv: str, mode: str | None = "explore") -> tuple[int, str, str]:
        env_patch = {"AUTO_RESEARCH_MODE": mode} if mode is not None else {}
        out_buf, err_buf = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, env_patch, clear=False):
            if mode is None:
                os.environ.pop("AUTO_RESEARCH_MODE", None)
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                rc = cr.main(["--repo", str(self.work), "--remote", "origin", *argv]) if False else cr.main(list(argv))
        return rc, out_buf.getvalue(), err_buf.getvalue()

    def _submit(self, job_id: str, *extra: str, mode: str | None = "explore") -> tuple[int, str, str]:
        return self._run_cli(
            "submit",
            "--repo", str(self.work),
            "--remote", "origin",
            "--job-id", job_id,
            "--dir", self.exp_rel,
            "--stage", "probe",
            "--gpu", "L4",
            "--gpu-fallback", "G4,T4",
            "--timeout-min", "45",
            "--required-env", "WANDB_MODE",
            "--setup-cmd", "pip --version",
            "--smoke-cmd", "nvidia-smi -L",
            "--run-cmd", 'python -u experiments/demo_probe/run_probe.py --out "$OUT_DIR/result.json"',
            "--done-file", "result.json",
            "--require-key", "comparison",
            *extra,
            mode=mode,
        )

    def _push_remote_result(
        self,
        job_id: str,
        *,
        status: str = "completed",
        source_sha: str | None = None,
        result_obj: dict | None = None,
        extra_outside_file: tuple[str, bytes] | None = None,
        orphan: bool = True,
        requested_gpu: str = "L4",
        actual_gpu: str | None = "NVIDIA L4",
        fallback_used: bool = False,
    ) -> str:
        """Simulate remote g1 pushing colab-results/<job_id> to the bare repository."""
        prefix = f"colab_bridge/results/{job_id}"
        status_payload = {
            "job_id": job_id,
            "source_sha": self.source_sha if source_sha is None else source_sha,
            "status": status,
            "requested_gpu": requested_gpu,
            "fallback_used": fallback_used,
            "finished_at": "2026-12-16T09:30:00Z",
        }
        if actual_gpu is not None:
            status_payload["actual_gpu"] = actual_gpu
        files: dict[str, bytes] = {
            f"{prefix}/status.json": (json.dumps(status_payload, indent=2) + "\n").encode("utf-8"),
            f"{prefix}/setup.log": b"setup ok\n",
            f"{prefix}/smoke.log": b"GPU 0: NVIDIA L4\n",
            f"{prefix}/run.log": b"trial finished\n",
        }
        if result_obj is not None:
            files[f"{prefix}/result.json"] = (json.dumps(result_obj, indent=2) + "\n").encode("utf-8")
        if extra_outside_file is not None:
            files[extra_outside_file[0]] = extra_outside_file[1]

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as idx_dir:
            env = os.environ.copy()
            env.update(
                GIT_INDEX_FILE=str(Path(idx_dir) / "index"),
                GIT_AUTHOR_NAME="g1-runner",
                GIT_AUTHOR_EMAIL="g1@remote.local",
                GIT_COMMITTER_NAME="g1-runner",
                GIT_COMMITTER_EMAIL="g1@remote.local",
            )
            if not orphan:
                subprocess.run(["git", "read-tree", self.source_sha], cwd=str(self.bare), env=env, check=True)
            for rel_path, content in files.items():
                blob = subprocess.run(
                    ["git", "hash-object", "-w", "--stdin"],
                    cwd=str(self.bare), input=content, capture_output=True, env=env, check=True,
                ).stdout.decode("utf-8").strip()
                subprocess.run(
                    ["git", "update-index", "--add", "--cacheinfo", f"100644,{blob},{rel_path}"],
                    cwd=str(self.bare), env=env, check=True,
                )
            tree = subprocess.run(
                ["git", "write-tree"], cwd=str(self.bare), capture_output=True, env=env, check=True,
            ).stdout.decode("utf-8").strip()
            parent_args = [] if orphan else ["-p", self.source_sha]
            commit = subprocess.run(
                ["git", "commit-tree", tree, *parent_args, "-m", f"result {job_id}"],
                cwd=str(self.bare), capture_output=True, env=env, check=True,
            ).stdout.decode("utf-8").strip()
            subprocess.run(
                ["git", "update-ref", f"refs/heads/colab-results/{job_id}", commit],
                cwd=str(self.bare), env=env, check=True,
            )
            return commit

    def test_submit_wait_collect_roundtrip_and_guards(self) -> None:
        jid = "DEMO_probe_202612161715"

        # 1) Guard: AUTO_RESEARCH_MODE != explore is rejected before touching remote
        for bad_mode in (None, "review", "survey", "write"):
            rc, _, err = self._submit(jid, mode=bad_mode)
            self.assertEqual(rc, 2)
            self.assertIn("AUTO_RESEARCH_MODE=explore", err)
        self.assertEqual(_git(self.bare, "for-each-ref", "refs/heads/colab-jobs"), "")

        # 2) Guard: secret values in --required-env or dirty worktree or unpushed commit are rejected
        rc_env, _, err_env = self._submit(jid, "--required-env", "HF_TOKEN=secret_val")
        self.assertEqual(rc_env, 2)
        self.assertIn("required-env", err_env)

        dirty_file = self.exp_dir / "uncommitted.txt"
        dirty_file.write_text("dirty", encoding="utf-8")
        rc_dirty, _, err_dirty = self._submit(jid)
        self.assertEqual(rc_dirty, 2)
        self.assertIn("not clean", err_dirty)
        dirty_file.unlink()

        # Commit locally without pushing -> source_sha not pushed must be blocked
        (self.exp_dir / "local_only.py").write_text("X = 1\n", encoding="utf-8")
        _git(self.work, "add", "--", f"{self.exp_rel}/local_only.py")
        _git(self.work, "commit", "-m", "unpushed local commit")
        rc_unpushed, _, err_unpushed = self._submit(jid)
        self.assertEqual(rc_unpushed, 2)
        self.assertIn("has not been pushed", err_unpushed)
        _git(self.work, "push", "origin", "main")
        self.source_sha = _git(self.work, "rev-parse", "HEAD")

        # 3) Submit succeeds: single commit on top of source_sha, author Lei Qian, ONLY job.json added
        rc_sub, out_sub, err_sub = self._submit(jid)
        self.assertEqual(rc_sub, 0, err_sub)
        self.assertIn("COLAB_REMOTE_SUBMITTED", out_sub)
        self.assertEqual(_git(self.work, "rev-parse", "HEAD"), self.source_sha)  # local HEAD untouched

        job_sha = _git(self.bare, "rev-parse", f"refs/heads/colab-jobs/{jid}")
        parents = _git(self.bare, "rev-list", "--parents", "-n", "1", job_sha).split()
        self.assertEqual(parents, [job_sha, self.source_sha])
        author = _git(self.bare, "show", "-s", "--format=%an <%ae>", job_sha)
        self.assertEqual(author, "Lei Qian <qlei34151@gmail.com>")
        diff = _git(self.bare, "diff-tree", "--no-commit-id", "--name-status", "-r", self.source_sha, job_sha)
        self.assertEqual(diff, f"A\tcolab_bridge/jobs/{jid}/job.json")

        job_json = json.loads(_git(self.bare, "show", f"{job_sha}:colab_bridge/jobs/{jid}/job.json"))
        self.assertEqual(
            set(job_json.keys()),
            {
                "job_id", "source_sha", "experiment_dir", "gpu", "gpu_fallback",
                "timeout_min", "required_env", "setup_cmd", "smoke_cmd",
                "run_cmd", "artifacts", "done_criteria",
            },
        )
        self.assertEqual(job_json["source_sha"], self.source_sha)
        self.assertEqual(job_json["gpu_fallback"], ["G4", "T4"])
        self.assertEqual(job_json["done_criteria"], {"file": "result.json", "require_keys": ["comparison"]})

        # 4) Wait times out with exit code 3 before result branch appears, deleting nothing
        rc_wait_to, _, _ = self._run_cli(
            "wait", "--repo", str(self.work), "--remote", "origin",
            "--job-id", jid, "--timeout-sec", "0.08", "--poll-sec", "0.03",
            mode=None,
        )
        self.assertEqual(rc_wait_to, 3)
        self.assertEqual(_git(self.bare, "rev-parse", f"refs/heads/colab-jobs/{jid}"), job_sha)

        # 5) Remote pushes colab-results/<job_id> -> wait returns 0 -> collect harvests artifacts + status.json
        expected_result = {"comparison": {"ours_sr": 0.78, "dsal_sr": 0.61, "delta_pp": 17.0}}
        res_sha = self._push_remote_result(jid, status="completed", result_obj=expected_result)

        rc_wait_ok, out_wait, _ = self._run_cli(
            "wait", "--repo", str(self.work), "--remote", "origin",
            "--job-id", jid, "--timeout-sec", "2", "--poll-sec", "0.02",
            mode=None,
        )
        self.assertEqual(rc_wait_ok, 0)
        self.assertIn(res_sha, out_wait)

        rc_col, out_col, err_col = self._run_cli(
            "collect", "--repo", str(self.work), "--remote", "origin", "--job-id", jid, mode=None
        )
        self.assertEqual(rc_col, 0, err_col)
        self.assertIn("COLAB_REMOTE_COLLECTED", out_col)

        harvested = self.exp_dir / "results" / "result.json"
        status_receipt = self.exp_dir / "results" / "colab_remote" / jid / "status.json"
        smoke_log = self.exp_dir / "results" / "colab_remote" / jid / "smoke.log"
        self.assertTrue(harvested.is_file())
        self.assertEqual(json.loads(harvested.read_text(encoding="utf-8")), expected_result)
        self.assertTrue(status_receipt.is_file())
        self.assertEqual(json.loads(status_receipt.read_text(encoding="utf-8"))["status"], "completed")
        self.assertIn("NVIDIA L4", smoke_log.read_text(encoding="utf-8"))

    def test_duplicate_job_id_rejected(self) -> None:
        jid = "DUP_probe_202612161716"
        self.assertEqual(self._submit(jid)[0], 0)
        first_sha = _git(self.bare, "rev-parse", f"refs/heads/colab-jobs/{jid}")
        rc_dup, _, err_dup = self._submit(jid)
        self.assertEqual(rc_dup, 2)
        self.assertIn("duplicate job_id", err_dup)
        self.assertEqual(_git(self.bare, "rev-parse", f"refs/heads/colab-jobs/{jid}"), first_sha)

    def test_non_completed_statuses_and_missing_done_keys_never_succeed(self) -> None:
        sentinel = self.exp_dir / "results" / "result.json"
        sentinel.parent.mkdir(parents=True, exist_ok=True)
        sentinel.write_text('{"preserved": true}\n', encoding="utf-8")
        _git(self.work, "add", "--", f"{self.exp_rel}/results/result.json")
        _git(self.work, "commit", "-m", "seed existing result")
        _git(self.work, "push", "origin", "main")
        self.source_sha = _git(self.work, "rev-parse", "HEAD")

        for st in ("blocked", "failed", "timeout"):
            jid = f"NONOK_{st}_20261216"
            self.assertEqual(self._submit(jid)[0], 0)
            self._push_remote_result(jid, status=st, result_obj={"comparison": {"fake": 1}})
            rc, _, err = self._run_cli("collect", "--repo", str(self.work), "--remote", "origin", "--job-id", jid)
            self.assertNotEqual(rc, 0)
            self.assertIn(st, err)
            self.assertEqual(json.loads(sentinel.read_text(encoding="utf-8")), {"preserved": True})

        # status=completed, but done_criteria required key 'comparison' is missing -> must fail
        jid_missing = "MISSING_KEY_20261216"
        self.assertEqual(self._submit(jid_missing)[0], 0)
        self._push_remote_result(jid_missing, status="completed", result_obj={"partial_only": 123})
        rc_m, _, err_m = self._run_cli("collect", "--repo", str(self.work), "--remote", "origin", "--job-id", jid_missing)
        self.assertNotEqual(rc_m, 0)
        self.assertIn("comparison", err_m)
        self.assertEqual(json.loads(sentinel.read_text(encoding="utf-8")), {"preserved": True})

    def test_source_sha_mismatch_and_boundary_escape_rejected(self) -> None:
        jid_sha = "BADSHA_probe_20261216"
        self.assertEqual(self._submit(jid_sha)[0], 0)
        wrong_sha = "a" * 40 if self.source_sha != "a" * 40 else "b" * 40
        self._push_remote_result(
            jid_sha, status="completed", source_sha=wrong_sha, result_obj={"comparison": {"ok": 1}}
        )
        rc, _, err = self._run_cli("collect", "--repo", str(self.work), "--remote", "origin", "--job-id", jid_sha)
        self.assertEqual(rc, 2)
        self.assertIn("source_sha mismatch", err)
        self.assertFalse((self.exp_dir / "results" / "result.json").exists())

        # Result branch tries to smuggle a file outside colab_bridge/results/<job_id>/
        jid_esc = "ESCAPE_probe_20261216"
        self.assertEqual(self._submit(jid_esc)[0], 0)
        self._push_remote_result(
            jid_esc,
            status="completed",
            result_obj={"comparison": {"ok": 1}},
            extra_outside_file=("scripts/injected.py", b"print('oops')\n"),
            orphan=False,
        )
        rc_e, _, err_e = self._run_cli("collect", "--repo", str(self.work), "--remote", "origin", "--job-id", jid_esc)
        self.assertEqual(rc_e, 2)
        self.assertIn("outside", err_e)
        self.assertFalse((self.exp_dir / "results" / "result.json").exists())

    def test_cancel_appends_marker_and_blocks_collect(self) -> None:
        jid = "CANCEL_probe_20261216"
        self.assertEqual(self._submit(jid)[0], 0)
        dispatch_sha = _git(self.bare, "rev-parse", f"refs/heads/colab-jobs/{jid}")

        # Cancel requires AUTO_RESEARCH_MODE=explore
        self.assertEqual(
            self._run_cli("cancel", "--repo", str(self.work), "--remote", "origin", "--job-id", jid, mode="review")[0],
            2,
        )

        rc_can, out_can, err_can = self._run_cli(
            "cancel", "--repo", str(self.work), "--remote", "origin", "--job-id", jid, "--reason", "budget stop"
        )
        self.assertEqual(rc_can, 0, err_can)
        self.assertIn("COLAB_REMOTE_CANCELLED", out_can)

        cancel_sha = _git(self.bare, "rev-parse", f"refs/heads/colab-jobs/{jid}")
        self.assertNotEqual(cancel_sha, dispatch_sha)
        parents = _git(self.bare, "rev-list", "--parents", "-n", "1", cancel_sha).split()
        self.assertEqual(parents, [cancel_sha, dispatch_sha])
        diff = _git(self.bare, "diff-tree", "--no-commit-id", "--name-status", "-r", dispatch_sha, cancel_sha)
        self.assertEqual(diff, f"A\tcolab_bridge/jobs/{jid}/CANCEL")
        # Original job.json is still intact on the branch
        self.assertEqual(
            json.loads(_git(self.bare, "show", f"{cancel_sha}:colab_bridge/jobs/{jid}/job.json"))["job_id"],
            jid,
        )
        # Idempotent second cancel returns 0 without adding a third commit
        self.assertEqual(
            self._run_cli("cancel", "--repo", str(self.work), "--remote", "origin", "--job-id", jid)[0],
            0,
        )
        self.assertEqual(_git(self.bare, "rev-parse", f"refs/heads/colab-jobs/{jid}"), cancel_sha)

        # Even if a late result lands after CANCEL, collect must refuse it
        self._push_remote_result(jid, status="completed", result_obj={"comparison": {"late": 1}})
        rc_col, _, err_col = self._run_cli("collect", "--repo", str(self.work), "--remote", "origin", "--job-id", jid)
        self.assertNotEqual(rc_col, 0)
        self.assertIn("cancelled", err_col)
        self.assertFalse((self.exp_dir / "results" / "result.json").exists())

    def test_status_and_dedicated_boden_4090d_target(self) -> None:
        jid_boden = "NV1_probe_boden_20261216"
        rc_sub, _, err_sub = self._run_cli(
            "submit",
            "--repo", str(self.work),
            "--remote", "origin",
            "--job-id", jid_boden,
            "--dir", self.exp_rel,
            "--stage", "probe",
            "--gpu", "boden-4090d",
            "--timeout-min", "30",
            "--run-cmd", 'python -u experiments/demo_probe/run_probe.py --out "$OUT_DIR/result.json"',
            "--done-file", "result.json",
            "--require-key", "comparison",
            "--share-ok",
        )
        self.assertEqual(rc_sub, 0, err_sub)
        job_sha = _git(self.bare, "rev-parse", f"refs/heads/colab-jobs/{jid_boden}")
        job_json = json.loads(_git(self.bare, "show", f"{job_sha}:colab_bridge/jobs/{jid_boden}/job.json"))
        self.assertEqual(job_json["gpu"], "boden-4090d")
        self.assertEqual(job_json["gpu_fallback"], [])
        self.assertIs(job_json["share_ok"], True)  # opt-in packing; absent (exclusive GPU) by default

        # Read-only status works without AUTO_RESEARCH_MODE=explore
        rc_st1, out_st1, _ = self._run_cli(
            "status", "--repo", str(self.work), "--remote", "origin", "--json", mode=None
        )
        self.assertEqual(rc_st1, 0)
        st1 = json.loads(out_st1)
        self.assertEqual((st1["in_flight_count"], st1["ready_count"]), (1, 0))
        self.assertEqual(st1["in_flight"][0]["job_id"], jid_boden)

        self._push_remote_result(jid_boden, status="completed", result_obj={"comparison": {"gpu": "RTX 4090 D"}})
        rc_st2, out_st2, _ = self._run_cli(
            "status", "--repo", str(self.work), "--remote", "origin", mode="review"
        )
        self.assertEqual(rc_st2, 0)
        self.assertIn("in_flight=0 ready=1", out_st2)

    def test_path_a_unified_runner_dirty_worktree_resume_and_auto_fallback(self) -> None:
        import run_remote_experiment as runner

        # Dirty unrelated directory + brand-new uncommitted script in target experiment_dir
        unrelated = self.work / "experiments/other_parallel_idea"
        unrelated.mkdir(parents=True)
        (unrelated / "dirty_scratch.txt").write_text("unrelated work in progress", encoding="utf-8")

        new_script = self.exp_dir / "run_uncommitted_probe.py"
        new_script.write_text(
            "import json, sys\n"
            "with open(sys.argv[1], 'w', encoding='utf-8') as f:\n"
            "    json.dump({'comparison': {'delta_pp': 9.2}}, f)\n",
            encoding="utf-8",
        )
        out_local = self.exp_dir / "results" / "auto_boden.json"
        pending_p = self.exp_dir / "results" / "auto_boden.json.pending"

        argv = [
            "run_remote_experiment.py",
            "--dir", self.exp_rel,
            "--script", "run_uncommitted_probe.py",
            "--stage", "probe",
            "--script-args", "{out}",
            "--remote-json", "auto_boden.json",
            "--local-json", str(out_local),
            "--require-key", "comparison",
            "--task", "AR27_boden_probe",
            "--node", "auto",
            "--interval", "1",
            "--max-wait", "1",
            "--share-ok",
        ]

        # Force _select_auto_node() to see no readable l40s-1 queue and no local CDP Colab -> falls back to boden-4090d
        with (
            patch.dict(os.environ, AUTO_RESEARCH_MODE="explore"),
            patch.object(runner, "REPO_ROOT", self.work),
            patch.object(runner, "G1_REMOTE_ORIGIN", str(self.bare)),
            patch.object(runner, "COLAB_GRABBER_CLI", self.work / "nonexistent_grabber.py"),
            patch.object(runner, "_gpu_manager_call") as gm_mock,
            patch.object(runner, "_probe_l40s_counts", return_value=None),
            patch.object(cr.time, "sleep"),
            patch.object(cr.time, "monotonic", side_effect=[0.0, 2.0]),
        ):
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc1 = runner.main()

        # 1) First call times out waiting (rc=3), preserving .pending and leaving local HEAD untouched
        self.assertEqual(rc1, 3)
        self.assertEqual(_git(self.work, "rev-parse", "HEAD"), self.source_sha)
        self.assertTrue(pending_p.is_file())
        p_state = json.loads(pending_p.read_text(encoding="utf-8"))
        self.assertEqual(p_state["node"], "boden-4090d")
        job_id = p_state["job"]
        self.assertEqual(gm_mock.call_count, 1)
        self.assertEqual(gm_mock.call_args.args[0][0], "start")

        # Verify staged snapshot on remote contains our uncommitted script, NOT the unrelated dirty directory
        job_tip = _git(self.bare, "rev-parse", f"refs/heads/colab-jobs/{job_id}")
        dispatched_job = json.loads(_git(self.bare, "show", f"{job_tip}:colab_bridge/jobs/{job_id}/job.json"))
        staged_sha = dispatched_job["source_sha"]
        self.assertEqual(dispatched_job["gpu"], "boden-4090d")
        self.assertEqual(dispatched_job.get("env"), "sim311")
        self.assertIs(dispatched_job.get("share_ok"), True)
        self.assertIn("run_uncommitted_probe.py", _git(self.bare, "ls-tree", "-r", "--name-only", staged_sha))
        self.assertNotIn("other_parallel_idea", _git(self.bare, "ls-tree", "-r", "--name-only", staged_sha))

        # 2) Simulate remote boden-4090d pushing colab-results/<job_id> for that staged_sha
        prefix = f"colab_bridge/results/{job_id}"
        expected_payload = {"comparison": {"delta_pp": 9.2, "gpu": "NVIDIA GeForce RTX 4090 D"}}
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as idx_dir:
            env = dict(os.environ, GIT_INDEX_FILE=str(Path(idx_dir) / "index"),
                       GIT_AUTHOR_NAME="g1", GIT_AUTHOR_EMAIL="g1@local",
                       GIT_COMMITTER_NAME="g1", GIT_COMMITTER_EMAIL="g1@local")
            for rpath, raw in {
                f"{prefix}/status.json": json.dumps({"job_id": job_id, "source_sha": staged_sha, "status": "completed",
                                                     "requested_gpu": "boden-4090d", "fallback_used": False,
                                                     "actual_gpu": "NVIDIA GeForce RTX 4090 D"}).encode(),
                f"{prefix}/auto_boden.json": json.dumps(expected_payload).encode(),
                f"{prefix}/run.log": b"ok\n",
            }.items():
                b = subprocess.run(["git", "hash-object", "-w", "--stdin"], cwd=str(self.bare), input=raw, capture_output=True, env=env, check=True).stdout.decode().strip()
                subprocess.run(["git", "update-index", "--add", "--cacheinfo", f"100644,{b},{rpath}"], cwd=str(self.bare), env=env, check=True)
            t = subprocess.run(["git", "write-tree"], cwd=str(self.bare), capture_output=True, env=env, check=True).stdout.decode().strip()
            c = subprocess.run(["git", "commit-tree", t, "-m", "done"], cwd=str(self.bare), capture_output=True, env=env, check=True).stdout.decode().strip()
            subprocess.run(["git", "update-ref", f"refs/heads/colab-results/{job_id}", c], cwd=str(self.bare), env=env, check=True)

        # 2b) The packing permission is part of the job: a retry without --share-ok must not harvest a packed run
        self.assertIs(json.loads(pending_p.read_text(encoding="utf-8"))["share_ok"], True)
        err_flip = io.StringIO()
        with (
            patch.dict(os.environ, AUTO_RESEARCH_MODE="explore"),
            patch.object(runner, "REPO_ROOT", self.work),
            patch.object(runner, "G1_REMOTE_ORIGIN", str(self.bare)),
            patch.object(runner, "_gpu_manager_call"),
            patch.object(sys, "argv", [a for a in argv if a != "--share-ok"]),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(err_flip),
        ):
            self.assertEqual(runner.main(), 2)
        self.assertIn("changed=share_ok", err_flip.getvalue())
        self.assertTrue(pending_p.is_file())
        self.assertFalse(out_local.exists())

        # 3) Retry exact same command -> resumes existing job_id without re-dispatching, harvests result, clears .pending
        out_buf = io.StringIO()
        with (
            patch.dict(os.environ, AUTO_RESEARCH_MODE="explore"),
            patch.object(runner, "REPO_ROOT", self.work),
            patch.object(runner, "G1_REMOTE_ORIGIN", str(self.bare)),
            patch.object(runner, "_gpu_manager_call") as gm_mock2,
            patch.object(sys, "argv", argv),
            contextlib.redirect_stdout(out_buf),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            rc2 = runner.main()

        self.assertEqual(rc2, 0)
        self.assertIn("REMOTE_JOB_RESUMED", out_buf.getvalue())
        self.assertIn("REMOTE_JOB_HARVESTED", out_buf.getvalue())
        self.assertFalse(pending_p.exists())
        self.assertEqual(json.loads(out_local.read_text(encoding="utf-8")), expected_payload)
        self.assertEqual(gm_mock2.call_args.args[0][0], "finish")

    def test_auto_node_respects_boden_3_card_cap_and_leaves_colab_uncapped(self) -> None:
        import run_remote_experiment as runner

        self.assertNotIn("colab-a100", runner.G1_REMOTE_NODES)
        for _, (tier, fb) in runner.G1_REMOTE_NODES.items():
            self.assertNotEqual(tier, "A100")
            self.assertNotIn("A100", fb)

        def pick_auto() -> str:
            with (
                patch.object(runner, "REPO_ROOT", self.work),
                patch.object(runner, "G1_REMOTE_ORIGIN", str(self.bare)),
                patch.object(runner, "COLAB_GRABBER_CLI", self.work / "nonexistent_grabber.py"),
                patch.object(runner, "_probe_l40s_counts", return_value=None),
            ):
                return runner._select_auto_node()

        # 2 boden jobs + 1 L4 job in flight -> boden has 2 (< 3) so auto still selects boden-4090d
        for i in (1, 2):
            self.assertEqual(self._submit(f"BODEN_CAP_{i}", "--gpu", "boden-4090d", "--gpu-fallback", "")[0], 0)
        self.assertEqual(self._submit("COLAB_CAP_1", "--gpu", "L4", "--gpu-fallback", "G4,T4")[0], 0)
        self.assertEqual(pick_auto(), "boden-4090d")

        # 3rd boden job arrives -> boden reaches 3-card personal quota, auto MUST NOT select boden-4090d
        self.assertEqual(self._submit("BODEN_CAP_3", "--gpu", "boden-4090d", "--gpu-fallback", "")[0], 0)
        self.assertEqual(pick_auto(), "colab-g1")

        # More Colab jobs do not close Colab: the platform pool has no per-user cap, the executor queues instead.
        self.assertEqual(self._submit("COLAB_CAP_2", "--gpu", "G4", "--gpu-fallback", "T4")[0], 0)
        self.assertEqual(pick_auto(), "colab-g1")

        # Cancelling one boden job frees one boden slot -> auto selects boden-4090d again
        self.assertEqual(
            self._run_cli("cancel", "--repo", str(self.work), "--remote", "origin", "--job-id", "BODEN_CAP_3")[0],
            0,
        )
        self.assertEqual(pick_auto(), "boden-4090d")
        rc_st, out_st, _ = self._run_cli("status", "--repo", str(self.work), "--remote", "origin", mode=None)
        self.assertEqual(rc_st, 0)
        self.assertIn("in_flight=4 ready=0 boden=2 colab=2 cancelled=1", out_st)

        # A job whose spec cannot be read may be a boden job: it fills the last boden slot.
        self._bare_commit("refs/heads/colab-jobs/UNREADABLE_1", {"colab_bridge/jobs/UNREADABLE_1/job.json": b"{not json"})
        st = cr.query_remote_status(self.work, "origin", inspect_in_flight=True)
        self.assertEqual((st["boden_in_flight_count"], st["colab_in_flight_count"]), (3, 3))
        self.assertEqual(pick_auto(), "colab-g1")

        # Only an unreadable remote status leaves auto without a verified node.
        with patch.object(cr, "query_remote_status", side_effect=OSError("offline")):
            with self.assertRaisesRegex(RuntimeError, "no verified idle node"):
                pick_auto()

    def _bare_commit(self, ref: str, files: dict[str, bytes]) -> str:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as idx_dir:
            env = dict(os.environ, GIT_INDEX_FILE=str(Path(idx_dir) / "index"), GIT_AUTHOR_NAME="t",
                       GIT_AUTHOR_EMAIL="t@local", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@local")
            subprocess.run(["git", "read-tree", self.source_sha], cwd=str(self.bare), env=env, check=True)
            for rel, raw in files.items():
                blob = subprocess.run(["git", "hash-object", "-w", "--stdin"], cwd=str(self.bare), input=raw,
                                      capture_output=True, env=env, check=True).stdout.decode().strip()
                subprocess.run(["git", "update-index", "--add", "--cacheinfo", f"100644,{blob},{rel}"],
                               cwd=str(self.bare), env=env, check=True)
            tree = subprocess.run(["git", "write-tree"], cwd=str(self.bare), capture_output=True, env=env,
                                  check=True).stdout.decode().strip()
            commit = subprocess.run(["git", "commit-tree", tree, "-p", self.source_sha, "-m", "t"], cwd=str(self.bare),
                                    capture_output=True, env=env, check=True).stdout.decode().strip()
            subprocess.run(["git", "update-ref", ref, commit], cwd=str(self.bare), env=env, check=True)
            return commit

    def _submit_boden(self, jid: str) -> tuple[int, str, str]:
        return self._run_cli(
            "submit", "--repo", str(self.work), "--remote", "origin", "--job-id", jid, "--dir", self.exp_rel,
            "--stage", "probe", "--gpu", "boden-4090d", "--timeout-min", "30",
            "--run-cmd", 'python -u experiments/demo_probe/run_probe.py --out "$OUT_DIR/result.json"',
            "--done-file", "result.json", "--require-key", "comparison",
        )

    def _collect(self, jid: str) -> tuple[int, str, str]:
        return self._run_cli("collect", "--repo", str(self.work), "--remote", "origin", "--job-id", jid)

    def test_collect_accepts_only_the_dispatched_card(self) -> None:
        res, ok = {"comparison": {"delta_pp": 6.5}}, "NVIDIA GeForce RTX 4090 D"
        boden = dict(requested_gpu="boden-4090d", result_obj=res)
        bad = {
            "BODEN_ON_L4": dict(boden, actual_gpu="NVIDIA L4"),
            "BODEN_FALLBACK": dict(boden, actual_gpu="NVIDIA L4", fallback_used=True),
            "BODEN_NO_CARD": dict(boden, actual_gpu=None),
            "BODEN_WRONG_ECHO": dict(boden, requested_gpu="L4", actual_gpu=ok),
        }
        # Fallback list G4,T4: a known other card, or a card no tier names, is refused.
        bad["L4_FB_A100"] = dict(result_obj=res, actual_gpu="NVIDIA A100-SXM4-40GB", fallback_used=True)
        bad["L4_FB_L40S"] = dict(result_obj=res, actual_gpu="NVIDIA L40S", fallback_used=True)  # no tier's name
        # Submit everything first: a harvest leaves results/ untracked and submit needs a clean tree.
        for jid in [*bad, "BODEN_OK"]:
            if jid.startswith("L4_"):
                self.assertEqual(self._submit(jid)[0], 0)
            else:
                self.assertEqual(self._submit_boden(jid)[0], 0)
        self.assertEqual(self._submit("L4_FALLBACK")[0], 0)
        self.assertEqual(self._submit("L4_FB_G4")[0], 0)
        self.assertEqual(self._submit("ODD_TIER", "--gpu", "g4")[0], 0)
        for jid, kw in bad.items():
            self._push_remote_result(jid, **kw)
            rc, _, err = self._collect(jid)
            self.assertEqual(rc, 2, jid)
            self.assertIn("COLAB_REMOTE_REJECTED subcmd=collect", err)
            self.assertFalse((self.exp_dir / "results" / "result.json").exists(), jid)
            self.assertFalse((self.exp_dir / "results" / "colab_remote" / jid).exists(), jid)

        self._push_remote_result("BODEN_OK", **dict(boden, actual_gpu=ok))
        self.assertEqual(self._collect("BODEN_OK")[0], 0)
        # A dispatched fallback is fine: L4 job, fallback G4,T4, ran on T4.
        self._push_remote_result("L4_FALLBACK", actual_gpu="Tesla T4", fallback_used=True, result_obj=res)
        self.assertEqual(self._collect("L4_FALLBACK")[0], 0)
        # A tier with no card-name rule (a direct submit's free-form --gpu) is never matched.
        self._push_remote_result("ODD_TIER", requested_gpu="g4", actual_gpu="NVIDIA H100 80GB HBM3", result_obj=res)
        self.assertEqual(self._collect("ODD_TIER")[0], 2)
        # Colab G4 reports the RTX PRO 6000.
        self._push_remote_result("L4_FB_G4", actual_gpu="NVIDIA RTX PRO 6000 Blackwell Server Edition",
                                 fallback_used=True, result_obj=res)
        self.assertEqual(self._collect("L4_FB_G4")[0], 0)

    def test_snapshot_follows_git_add_rules(self) -> None:
        gone = self.exp_dir / "gone.py"
        gone.write_text("OLD\n", encoding="utf-8")
        _git(self.work, "add", "--", f"{self.exp_rel}/gone.py")
        _git(self.work, "commit", "-m", "tracked file deleted later")
        _git(self.work, "push", "origin", "main")
        gone.unlink()
        index_before = _git(self.work, "ls-files", "-s")
        outside = self.base / "outside_fixture.txt"
        outside.write_text("OUTSIDE_CONTENT", encoding="utf-8")
        link = self.exp_dir / "link.txt"
        try:
            link.symlink_to(outside)
        except OSError:  # Windows without symlink privilege
            link = None
        (self.exp_dir / ".gitignore").write_text("*.pt\n", encoding="utf-8")  # .env is skipped without a rule
        (self.exp_dir / ".env").write_text("PLACEHOLDER_ONLY", encoding="utf-8")
        (self.exp_dir / "toy.pt").write_bytes(b"tiny")
        (self.exp_dir / "kept.py").write_text("print(1)\n", encoding="utf-8")

        snap = cr.stage_experiment_snapshot(self.work, "origin", self.exp_dir, self.exp_rel, "SNAP_RULES",
                                            push_if_needed=False)
        files = set(_git(self.work, "ls-tree", "-r", "--name-only", snap).splitlines())
        self.assertTrue({f"{self.exp_rel}/kept.py", f"{self.exp_rel}/.gitignore"} <= files)
        for name in ("gone.py", ".env", "toy.pt"):
            self.assertNotIn(f"{self.exp_rel}/{name}", files)
        if link is not None:
            self.assertTrue(_git(self.work, "ls-tree", snap, "--", f"{self.exp_rel}/link.txt").startswith("120000 "))
            self.assertNotIn("OUTSIDE_CONTENT", _git(self.work, "show", f"{snap}:{self.exp_rel}/link.txt"))
        self.assertEqual(_git(self.work, "ls-files", "-s"), index_before)

        # An explicit extra upload is shipped even when ignored.
        snap2 = cr.stage_experiment_snapshot(self.work, "origin", self.exp_dir, self.exp_rel, "SNAP_EXTRA",
                                             extra_files=[self.exp_dir / "toy.pt"], push_if_needed=False)
        self.assertIn(f"{self.exp_rel}/toy.pt", _git(self.work, "ls-tree", "-r", "--name-only", snap2).splitlines())

    def _runner(self, name: str, *extra: str, wait_rc: int = 3, wait=None) -> tuple[int, str, str]:
        import run_remote_experiment as runner

        dest = self.exp_dir / "results" / f"{name}.json"
        argv = ["run_remote_experiment.py", "--dir", self.exp_rel, "--script", "run_probe.py", "--stage", "probe",
                "--task", name, "--remote-json", "result.json", "--local-json", str(dest),
                "--require-key", "comparison", "--node", "boden-4090d", *extra]
        out, err = io.StringIO(), io.StringIO()
        with (
            patch.dict(os.environ, AUTO_RESEARCH_MODE="explore"),
            patch.object(runner, "REPO_ROOT", self.work),
            patch.object(runner, "G1_REMOTE_ORIGIN", str(self.bare)),
            patch.object(runner, "_gpu_manager_call"),
            patch.object(cr, "cmd_wait", **({"side_effect": wait} if wait else {"return_value": wait_rc})),
            patch.object(sys, "argv", argv),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            rc = runner.main()
        return rc, out.getvalue(), err.getvalue()

    def test_noninteractive_denial_never_stages_or_retries(self) -> None:
        real_git = cr._git
        probes = []

        def deny(repo, args, **kwargs):
            if args[0] == "push":
                self.assertIn("--dry-run", args)
                self.assertEqual(kwargs["extra_env"]["GIT_TERMINAL_PROMPT"], "0")
                probes.append(args)
                return subprocess.CompletedProcess(args, 128, b"", b"could not read Username: private-test-string")
            return real_git(repo, args, **kwargs)

        before = _git(self.bare, "for-each-ref")
        with patch.object(cr, "_git", side_effect=deny), patch.object(cr, "stage_experiment_snapshot") as stage:
            rc, _, err = self._runner("denied")
            self.assertEqual(rc, 2)
            self.assertIn("REMOTE_NOT_DISPATCHED", err)
            self.assertNotIn("private-test-string", err)
            self.assertEqual(self._runner("denied", "--node", "auto")[0], 2)
            self.assertEqual(self._runner("unknown", "--resume-only")[0], 2)
            stage.assert_not_called()
        self.assertEqual(len(probes), 1)
        journal = self.exp_dir / "results/denied.json.dispatch"
        self.assertEqual(json.loads(journal.read_bytes())["phase"], "NOT_DISPATCHED")
        self.assertNotIn("private-test-string", journal.read_text())
        self.assertFalse(journal.with_suffix(".pending").exists())
        self.assertEqual(_git(self.bare, "for-each-ref"), before)

    def test_push_check_cannot_treat_unknown_as_authorized(self) -> None:
        with patch.object(cr, "_git", return_value=subprocess.CompletedProcess([], 0, b"", b"")):
            self.assertRaisesRegex(cr.DispatchUnavailable, "UNVERIFIED_PUSH_PLAN",
                                   cr.preflight_dispatch, self.work, "origin", "no_plan", stage_source=True)
        with patch.object(cr, "_git", side_effect=subprocess.TimeoutExpired("git", 30)):
            self.assertRaisesRegex(cr.DispatchUnavailable, "UNAVAILABLE",
                                   cr.preflight_dispatch, self.work, "origin", "timeout", stage_source=True)

    def test_source_rejection_and_lost_job_ack_never_redispatch(self) -> None:
        with patch.object(cr, "stage_experiment_snapshot", side_effect=RuntimeError("source unknown")) as stage:
            self.assertEqual(self._runner("source")[0], 1)
            self.assertEqual(self._runner("source")[0], 2)
            self.assertEqual(stage.call_count, 1)
        out = self.exp_dir / "results"
        self.assertEqual(json.loads((out / "source.json.dispatch").read_bytes())["phase"], "SOURCE_UNCONFIRMED")
        self.assertFalse((out / "source.json.pending").exists())
        push = cr._git
        calls = []

        def lose_ack(repo, args, **kwargs):
            result = push(repo, args, **kwargs)
            if args[0] == "push" and "--dry-run" not in args and ":refs/heads/colab-jobs/" in args[-1]:
                calls.append(args[-1])
                raise subprocess.TimeoutExpired("git", 30)
            return result

        with patch.object(cr, "_git", side_effect=lose_ack):
            self.assertEqual(self._runner("lost")[0], 1)
            pending = out / "lost.json.pending"
            saved = pending.read_bytes()
            with patch.object(cr, "preflight_dispatch", side_effect=AssertionError("resume must skip new push checks")):
                self.assertEqual(self._runner("lost", "--resume-only")[0], 3)
                with patch.object(cr, "collect_job", side_effect=ValueError("unverified result")):
                    self.assertEqual(self._runner("lost", wait_rc=0)[0], 1)
            self.assertEqual(saved, pending.read_bytes())
            self.assertEqual(len(calls), 1)
            self.assertEqual(json.loads((out / "lost.json.dispatch").read_bytes())["phase"], "JOB_UNCONFIRMED")

    def test_resume_harvests_only_for_the_dispatched_inputs(self) -> None:
        cfg = self.exp_dir / "config.json"
        cfg.write_text('{"seed": 1}', encoding="utf-8")
        self.assertEqual(self._runner("resume")[0], 3)
        pending = self.exp_dir / "results" / "resume.json.pending"
        jid = json.loads(pending.read_text(encoding="utf-8"))["job"]
        job = json.loads(_git(self.bare, "show", f"refs/heads/colab-jobs/{jid}:colab_bridge/jobs/{jid}/job.json"))
        self._push_remote_result(jid, source_sha=job["source_sha"], requested_gpu="boden-4090d",
                                 actual_gpu="NVIDIA GeForce RTX 4090 D", result_obj={"comparison": "seed=1"})

        for extra, what in ((["--remote-env", "sim312"], "env"), (["--setup-cmd", "echo NEW"], "setup")):
            rc, _, err = self._runner("resume", *extra, wait_rc=0)
            self.assertEqual(rc, 2, what)
            self.assertIn("REMOTE_JOB_INPUT_CHANGED", err)
            self.assertIn(what, err)
        cfg.write_text('{"seed": 2}', encoding="utf-8")
        rc, _, err = self._runner("resume", wait_rc=0)
        self.assertEqual(rc, 2)
        self.assertIn("config.json", err)
        self.assertTrue(pending.is_file())
        self.assertFalse((self.exp_dir / "results" / "resume.json").exists())

        # Restored inputs resume; another harvest landing in results/ is output, not input.
        cfg.write_text('{"seed": 1}', encoding="utf-8")
        (self.exp_dir / "results" / "other_job.json").write_text('{"x": 1}', encoding="utf-8")
        rc, out, _ = self._runner("resume", wait_rc=0)
        self.assertEqual(rc, 0)
        self.assertIn("REMOTE_JOB_HARVESTED", out)
        self.assertFalse(pending.exists())
        self.assertEqual(json.loads((self.exp_dir / "results" / "resume.json").read_text(encoding="utf-8")),
                         {"comparison": "seed=1"})
        with patch.object(cr, "preflight_dispatch") as check:
            self.assertEqual(self._runner("resume")[0], 2)
            check.assert_not_called()
        self.assertEqual(json.loads((self.exp_dir / "results/resume.json.dispatch").read_bytes())["phase"], "HARVESTED")

    def test_inputs_edited_while_waiting_are_not_harvested(self) -> None:
        import run_remote_experiment as runner

        cfg = self.exp_dir / "config.json"
        cfg.write_text('{"seed": 1}', encoding="utf-8")
        def wait_then_edit(ns):  # the job finishes while the agent edits its config
            jid = ns.job_id
            job = json.loads(_git(self.bare, "show", f"refs/heads/colab-jobs/{jid}:colab_bridge/jobs/{jid}/job.json"))
            self._push_remote_result(jid, source_sha=job["source_sha"], requested_gpu="boden-4090d",
                                     actual_gpu="NVIDIA GeForce RTX 4090 D", result_obj={"comparison": "seed=1"})
            cfg.write_text('{"seed": 2}', encoding="utf-8")
            return 0

        rc, _, err = self._runner("midwait", wait=wait_then_edit)
        self.assertEqual(rc, 2)
        self.assertIn("config.json", err)
        cfg.write_text('{"seed": 1}', encoding="utf-8")

        # A reservation written before inputs were recorded cannot be checked: it is left for a person.
        pending = self.exp_dir / "results" / "midwait.json.pending"
        old = {k: v for k, v in json.loads(pending.read_text(encoding="utf-8")).items()
               if k not in ("source_sha", "env", "setup", "script")}
        pending.write_text(json.dumps(old), encoding="utf-8")
        rc, _, err = self._runner("midwait", wait_rc=0)
        self.assertEqual(rc, 2)
        self.assertIn("reservation-without-recorded-inputs", err)
        self.assertTrue((self.exp_dir / "results" / "midwait.json.pending").is_file())
        self.assertFalse((self.exp_dir / "results" / "midwait.json").exists())

    def test_extra_upload_edited_while_waiting_is_not_harvested(self) -> None:
        extra = self.work / "shared.json"  # outside the experiment directory
        extra.write_text('{"seed": 1}', encoding="utf-8")

        def wait_then_edit(ns):
            jid = ns.job_id
            job = json.loads(_git(self.bare, "show", f"refs/heads/colab-jobs/{jid}:colab_bridge/jobs/{jid}/job.json"))
            self._push_remote_result(jid, source_sha=job["source_sha"], requested_gpu="boden-4090d",
                                     actual_gpu="NVIDIA GeForce RTX 4090 D", result_obj={"comparison": "seed=1"})
            extra.write_text('{"seed": 2}', encoding="utf-8")
            return 0

        rc, _, err = self._runner("extra", "--extra-upload", "shared.json", wait=wait_then_edit)
        self.assertEqual(rc, 2)
        self.assertIn("shared.json", err)
        self.assertTrue((self.exp_dir / "results" / "extra.json.pending").is_file())
        self.assertFalse((self.exp_dir / "results" / "extra.json").exists())

        # An explicitly uploaded input under results/ is an input, not harvest output.
        prior = self.exp_dir / "results" / "prior.json"
        prior.write_text('{"seed": 1}', encoding="utf-8")

        def wait_then_edit_prior(ns):
            wait_then_edit(ns)
            prior.write_text('{"seed": 2}', encoding="utf-8")
            return 0

        rel = f"{self.exp_rel}/results/prior.json"
        rc, _, err = self._runner("next_stage", "--extra-upload", rel, wait=wait_then_edit_prior)
        self.assertEqual(rc, 2)
        self.assertIn("prior.json", err)
        self.assertFalse((self.exp_dir / "results" / "next_stage.json").exists())

    def test_windows_crlf_worktree_snapshot_normalizes_lf_and_enforces_scope_and_size_caps(self) -> None:
        # Ensure .gitattributes enforces LF normalization as in the production repository
        gitattr = self.work / ".gitattributes"
        gitattr.write_bytes(b"* text=auto eol=lf\n")
        common_dir = self.work / "experiments" / "common"
        common_dir.mkdir(parents=True, exist_ok=True)
        common_py = common_dir / "tier1_harness.py"
        common_py.write_bytes(b"# shared harness line 1\nDEF = 42\n")
        extra_py = self.work / "scripts" / "helper_util.py"
        extra_py.parent.mkdir(parents=True, exist_ok=True)
        extra_py.write_bytes(b"HELPER = 1\n")
        _git(self.work, "add", "--", ".gitattributes", "experiments/common/tier1_harness.py", "scripts/helper_util.py")
        _git(self.work, "commit", "-m", "add gitattributes and common")
        _git(self.work, "push", "origin", "main")
        base_sha = _git(self.work, "rev-parse", "HEAD")

        # Simulate Windows CRLF checkout on untouched files + local modification to common_py (outside exp_dir)
        for untouched in (self.exp_dir / "run_probe.py", self.exp_dir / "novelty_audit_log.json"):
            lf_bytes = untouched.read_bytes().replace(b"\r\n", b"\n")
            untouched.write_bytes(lf_bytes.replace(b"\n", b"\r\n"))
        common_py.write_bytes(b"# shared harness line 1\r\nDEF = 999\r\n")  # outside exp_dir & not in extra_files!

        # Populate ignored files inside exp_dir
        (self.exp_dir / "scratch").mkdir(exist_ok=True)
        (self.exp_dir / "scratch" / "temp.bin").write_bytes(b"scratch")
        (self.exp_dir / "debug.log").write_bytes(b"log")
        (self.exp_dir / "novelty_prefetched_digest.md").write_bytes(b"digest")
        (self.exp_dir / "results").mkdir(exist_ok=True)
        (self.exp_dir / "results" / "out.json.pending").write_bytes(b"{}")

        # Add ONE genuinely changed CRLF file inside exp_dir
        changed_script = self.exp_dir / "new_crlf_probe.py"
        changed_script.write_bytes(b"import sys\r\nprint('hello')\r\n")

        snap_sha = cr.stage_experiment_snapshot(
            self.work, "origin", self.exp_dir, self.exp_rel, "CRLF_SNAP_01", push_if_needed=False
        )
        self.assertNotEqual(snap_sha, base_sha)
        diff_lines = _git(self.work, "diff-tree", "--no-commit-id", "--name-status", "-r", base_sha, snap_sha).splitlines()
        # ONLY the genuinely added file appears in git diff vs base_sha! Untouched CRLF files, common_py, and skipped files do NOT appear.
        self.assertEqual(diff_lines, [f"A\t{self.exp_rel}/new_crlf_probe.py"])

        # Verify stored blob in snapshot is pure LF (no CR bytes)
        # Windows patch.dict restores empty GIT_CONFIG_VALUE_n in os.environ but can drop it
        # from the native process environment. Pass the full mapping, as in _git above.
        raw_blob = subprocess.run(
            ["git", "cat-file", "blob", f"{snap_sha}:{self.exp_rel}/new_crlf_probe.py"],
            cwd=str(self.work), capture_output=True, check=True, env=os.environ.copy(),
        ).stdout
        self.assertNotIn(b"\r", raw_blob)
        self.assertEqual(raw_blob, b"import sys\nprint('hello')\n")

        # Verify >20 MiB single-file cap and >50 MiB total cap
        big_single = self.exp_dir / "oversize_single.bin"
        big_single.write_bytes(b"x" * (20 * 1024 * 1024 + 1))
        with self.assertRaisesRegex(ValueError, "20 MiB"):
            cr.stage_experiment_snapshot(self.work, "origin", self.exp_dir, self.exp_rel, "BIG_1", push_if_needed=False)
        big_single.unlink()

        part_files = []
        for idx in range(3):
            pf = self.exp_dir / f"chunk_{idx}.bin"
            pf.write_bytes(b"y" * (18 * 1024 * 1024))
            part_files.append(pf)
        with self.assertRaisesRegex(ValueError, "50 MiB"):
            cr.stage_experiment_snapshot(self.work, "origin", self.exp_dir, self.exp_rel, "BIG_TOT", push_if_needed=False)
        for pf in part_files:
            pf.unlink()


    def test_auto_feeds_l40s_then_boden_and_skips_other_office_gpus(self) -> None:
        import run_remote_experiment as runner
        import wait_job_done as watcher

        # Office nodes run their benchmark interpreters, not a bare python3 without torch/mujoco.
        for host in ("4090_first_use", "qianlei-2", "4090-A", "4090-B", "4090-C", "4090-D", "l40s-1"):
            self.assertNotEqual(runner.NODE_PYTHON[host], "python3", host)
            self.assertTrue(runner.NODE_PYTHONPATH.get(host), f"missing PYTHONPATH for {host}")
        self.assertIn("pydeps_mw", runner.NODE_PYTHONPATH["l40s-1"])

        # Counts come from a fresh, untruncated `status` (gpu_queue_runner.show_status format): finished jobs do not
        # count, active jobs listed above many finished ones still do, and each routing decision reads the queue anew.
        def status(daemon, *states, alive=True):
            rows = [f"  [{st:10s}] P{i} {'job_' + str(i):24s} | {'-':>8s} | item" for i, st in enumerate(states)]
            lines = [f"Daemon PID: {daemon} | Updated: 2026-12-16T22:00:00", *(rows or ["(queue empty)"])]
            return "\r\n".join([*lines, *(["L40S_DAEMON_ALIVE"] if alive else [])])

        busy = status(7, "running", "pending", *["done"] * 25, "failed")
        with patch.object(watcher, "_exec_l40s", return_value=busy) as remote:
            self.assertEqual(runner._probe_l40s_counts(), (1, 1))
            self.assertEqual(runner._probe_l40s_counts(), (1, 1))
            self.assertEqual(remote.call_count, 2)
            self.assertNotIn("tail", remote.call_args.args[0])
            self.assertIn("/proc/$pid/cmdline", remote.call_args.args[0])
        with patch.object(watcher, "_exec_l40s", return_value=status(7)):
            self.assertEqual(runner._probe_l40s_counts(), (0, 0))
        # A daemon that exited leaves its PID in queue_state.json; queued work would never start.
        with (patch.object(watcher, "_exec_l40s", return_value=status(64, "pending", alive=False)),
              contextlib.redirect_stderr(io.StringIO()) as err):
            self.assertIsNone(runner._probe_l40s_counts())
        self.assertIn("L40S_DAEMON_DOWN", err.getvalue())
        with patch.object(watcher, "_exec_l40s", return_value=status(None, alive=False)):
            self.assertIsNone(runner._probe_l40s_counts())
        with patch.object(watcher, "_exec_l40s", side_effect=RuntimeError("L40S jump failed: timeout")):
            self.assertIsNone(runner._probe_l40s_counts())

        def pick_auto(l40s):
            with (
                patch.object(runner, "REPO_ROOT", self.work),
                patch.object(runner, "G1_REMOTE_ORIGIN", str(self.bare)),
                patch.object(runner, "COLAB_GRABBER_CLI", self.work / "nonexistent_grabber.py"),
                patch.object(runner, "_probe_l40s_counts", return_value=l40s),
                patch("urllib.request.build_opener", side_effect=AssertionError("auto must not pick office SSH GPUs")),
            ):
                return runner._select_auto_node()

        # l40s-1 is fed while nothing waits there (idle, or one job running); a backlog sends work on to boden.
        self.assertEqual(pick_auto((0, 0)), "l40s-1")
        self.assertEqual(pick_auto((1, 0)), "l40s-1")
        self.assertEqual(pick_auto((1, 1)), "boden-4090d")
        self.assertEqual(pick_auto(None), "boden-4090d")


def _lock_tree_read_only(root: Path) -> list[tuple[Path, int]]:
    saved = []
    for p in [root, *root.rglob("*")]:
        saved.append((p, p.stat().st_mode))
    for p, mode in reversed(saved):
        os.chmod(p, mode & ~0o222)
    return saved


class TestBridgeWithReadOnlyGitDir(unittest.TestCase):
    """Codex `--sandbox workspace-write` keeps `.git` read-only, so `git fetch` could not write FETCH_HEAD and no
    boden/Colab job left the office machine (PR #37 follow-up). The bridge must then work from its private git dir
    under the git-ignored `_scratch/` without writing anything into the real `.git`."""

    setUp_base = TestColabRemoteBridge.setUp
    _run_cli = TestColabRemoteBridge._run_cli
    _submit = TestColabRemoteBridge._submit
    _push_remote_result = TestColabRemoteBridge._push_remote_result

    def setUp(self) -> None:
        self.setUp_base()
        (self.work / ".gitignore").write_text("_scratch/\n", encoding="utf-8")
        _git(self.work, "add", "--", ".gitignore")
        _git(self.work, "commit", "-m", "ignore scratch")
        _git(self.work, "push", "origin", "main")
        self.source_sha = _git(self.work, "rev-parse", "HEAD")
        self.git_dir = self.work / ".git"
        self.real_refs_before = _git(self.work, "for-each-ref")
        cr._BRIDGE_ENV_CACHE.clear()
        self.addCleanup(cr._BRIDGE_ENV_CACHE.clear)
        if os.name != "nt" and os.geteuid() != 0:
            saved = _lock_tree_read_only(self.git_dir)
            self.addCleanup(lambda: [os.chmod(p, m) for p, m in saved])
            self.auto_detected = True
        else:  # chmod does not stop writes here: force the private git dir instead
            env = patch.dict(os.environ, {"AR_GIT_BRIDGE": "1"})
            env.start()
            self.addCleanup(env.stop)
            self.auto_detected = False

    def _bridge_git(self, *args: str) -> str:
        bridge = self.work / cr.BRIDGE_GIT_DIR_REL
        return subprocess.run(["git", "--git-dir", str(bridge), *args], capture_output=True, check=True,
                              stdin=subprocess.DEVNULL, env=os.environ.copy()).stdout.decode("utf-8").strip()

    def test_submit_cancel_collect_and_snapshot_never_write_real_git_dir(self) -> None:
        if self.auto_detected:
            self.assertEqual(set(cr._bridge_env(self.work)), {"GIT_DIR", "GIT_WORK_TREE"})
        jid = "RO_probe_202612170900"
        rc_sub, out_sub, err_sub = self._submit(jid)
        self.assertEqual(rc_sub, 0, err_sub)
        self.assertIn("COLAB_REMOTE_SUBMITTED", out_sub)
        job_sha = _git(self.bare, "rev-parse", f"refs/heads/colab-jobs/{jid}")
        self.assertEqual(_git(self.bare, "rev-list", "--parents", "-n", "1", job_sha).split(), [job_sha, self.source_sha])
        self.assertEqual(_git(self.bare, "show", "-s", "--format=%an <%ae>", job_sha), "Lei Qian <qlei34151@gmail.com>")

        jid2 = "RO_cancel_202612170901"
        self.assertEqual(self._submit(jid2)[0], 0)  # before collect: harvested results make the worktree dirty

        expected = {"comparison": {"delta_pp": 6.5}}
        self._push_remote_result(jid, result_obj=expected)
        rc_col, out_col, err_col = self._run_cli("collect", "--repo", str(self.work), "--remote", "origin",
                                                 "--job-id", jid, mode=None)
        self.assertEqual(rc_col, 0, err_col)
        self.assertEqual(json.loads((self.exp_dir / "results" / "result.json").read_text(encoding="utf-8")), expected)

        rc_can, out_can, err_can = self._run_cli("cancel", "--repo", str(self.work), "--remote", "origin",
                                                 "--job-id", jid2)
        self.assertEqual(rc_can, 0, err_can)
        tip = _git(self.bare, "rev-parse", f"refs/heads/colab-jobs/{jid2}")
        self.assertEqual(_git(self.bare, "diff-tree", "--no-commit-id", "--name-status", "-r", f"{tip}^", tip),
                         f"A\tcolab_bridge/jobs/{jid2}/CANCEL")

        # Path A: snapshot of a dirty experiment dir (git add into a temporary index) also needs object writes.
        (self.exp_dir / "kept.py").write_text("print(1)\n", encoding="utf-8")
        snap = cr.stage_experiment_snapshot(self.work, "origin", self.exp_dir, self.exp_rel, "RO_SNAP")
        self.assertEqual(_git(self.bare, "rev-parse", "refs/heads/colab-src/RO_SNAP"), snap)
        self.assertIn(f"{self.exp_rel}/kept.py", _git(self.bare, "ls-tree", "-r", "--name-only", snap).splitlines())

        # Nothing was written into the real git dir; the private one borrows its objects.
        self.assertEqual(_git(self.work, "for-each-ref"), self.real_refs_before)
        self.assertFalse((self.git_dir / "FETCH_HEAD").exists())
        self.assertNotIn("_scratch", _git(self.work, "status", "--porcelain", "--untracked-files=all"))
        self.assertIn((self.git_dir / "objects").resolve().as_posix(),
                      (self.work / cr.BRIDGE_GIT_DIR_REL / "objects/info/alternates").read_text(encoding="utf-8"))
        self.assertEqual(self._bridge_git("cat-file", "-t", self.source_sha), "commit")

    def test_writable_git_dir_keeps_using_it(self) -> None:
        cr._BRIDGE_ENV_CACHE.clear()
        other = self.base / "plain"
        other.mkdir()
        _git(other, "init", "-b", "main")
        with patch.dict(os.environ, {"AR_GIT_BRIDGE": ""}):
            self.assertEqual(cr._bridge_env(other), {})
        self.assertFalse((other / cr.BRIDGE_GIT_DIR_REL).exists())

    def test_denied_git_dir_probe_returns_once_and_selects_bridge(self) -> None:
        """Windows deny-ACL case (chmod cannot simulate it): one refused create must mean read-only, no retries."""
        cr._BRIDGE_ENV_CACHE.clear()
        other = self.base / "denied"
        other.mkdir()
        _git(other, "init", "-b", "main")
        real_open, calls = os.open, []
        git_dir = str((other / ".git").resolve())

        def deny(path, *a, **k):
            if str(path).startswith(git_dir):
                calls.append(path)
                raise PermissionError(13, "Access is denied", str(path))
            return real_open(path, *a, **k)

        with patch.dict(os.environ, {"AR_GIT_BRIDGE": ""}), patch.object(cr.os, "open", deny):
            env = cr._bridge_env(other)
        self.assertEqual(Path(env["GIT_DIR"]), (other / cr.BRIDGE_GIT_DIR_REL).resolve())
        self.assertEqual(len(calls), 1)  # one refused create is enough: no retries, no further probes
        self.assertTrue((other / cr.BRIDGE_GIT_DIR_REL / "HEAD").is_file())


if __name__ == "__main__":
    unittest.main()
