import argparse
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "offline_queue"))
sys.path.insert(0, str(REPO / "scripts"))

import audit_preflight as apf
import colab_remote as g1mod
import context_watermarks as cw
import gpu_queue as gq
import make_evidence as me
import run_remote_experiment as rre


class TestIdeaFirstWatermarksAndTransfer(unittest.TestCase):
    def test_watermarks_policy_defaults(self):
        with tempfile.TemporaryDirectory() as td:
            pol = cw.load_policy(Path(td))
            self.assertEqual(pol["roles"]["direction"]["soft"], 720_000)
            self.assertEqual(pol["roles"]["direction"]["hard"], 820_000)
            self.assertEqual(pol["roles"]["idea_manager"]["soft"], 720_000)
            self.assertEqual(pol["roles"]["idea_manager"]["hard"], 820_000)
            self.assertEqual(pol["roles"]["monitor"]["soft"], 500_000)
            self.assertEqual(pol["roles"]["monitor"]["hard"], 600_000)
            self.assertEqual(pol["roles"]["controller"]["soft"], 500_000)
            self.assertEqual(pol["roles"]["controller"]["hard"], 600_000)
            self.assertEqual(pol["roles"]["auditor"]["soft"], 220_000)
            self.assertEqual(pol["roles"]["auditor"]["hard"], 300_000)
            self.assertTrue(pol["roles"]["upgrade"].get("disabled"))

    def test_probe_versions_max_default_4_and_cancelled_reconcile_slot(self):
        self.assertEqual(gq.DEFAULT_CONFIG["probe_versions_max"], 4)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td).resolve()
            rows = [
                {"id": f"T{i}", "topic": "NV9", "stage": "probe", "plan_version": f"v{i}",
                 "argv_task": f"v{i}", "status": "done", "argv": ["--local-json", str(td_p / f"x{i}.json")]}
                for i in (1, 2, 3)
            ]
            # 4th version allowed when cap=4
            reached_3, cnt_3 = gq._probe_cap_reached(rows, "NV9", "v4", {"probe_versions_max": 4})
            self.assertFalse(reached_3)
            self.assertEqual(cnt_3, 3)
            # Cancelled with reconcile_needed=True still holds slot -> 5th blocked
            rows.append({
                "id": "T4", "topic": "NV9", "stage": "probe", "plan_version": "v4", "argv_task": "v4",
                "status": "cancelled", "reconcile_needed": True, "argv": ["--local-json", str(td_p / "x4.json")],
            })
            reached_4, cnt_4 = gq._probe_cap_reached(rows, "NV9", "v5", {"probe_versions_max": 4})
            self.assertTrue(reached_4)
            self.assertEqual(cnt_4, 4)

    def test_p0_1a_harvest_retains_reservation_when_cleanup_unconfirmed(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td).resolve()
            pend = td_p / "out.json.pending"
            state = {
                "node": "4090-A", "attempt": "a" * 32, "rdir": "/tmp/x",
                "pid": 123, "job": None, "task": "t1", "request": "r", "manager_id": "m1",
            }
            pend.write_text(json.dumps(state), encoding="utf-8")
            local_out = td_p / "out.json"
            args = argparse.Namespace(task="t1", interval=20, max_wait=60, require_key=[], summarizer=None)
            fin_called = []

            def fake_run(cmd, **kw):
                Path(cmd[-1]).write_text(json.dumps(["a" * 32, 124, None, False]), encoding="utf-8")
                return mock.Mock(returncode=0, stdout="", stderr="")

            with mock.patch("wait_job_done.wait_ssh_job", return_value=0), \
                 mock.patch.object(rre.subprocess, "run", side_effect=fake_run), \
                 mock.patch.object(rre, "_finish_registration", side_effect=lambda *a: fin_called.append(a)):
                with self.assertRaises(RuntimeError) as ctx:
                    rre._harvest(args, state, pend, "/tmp/x/out.json", local_out)
                self.assertIn("REMOTE_GROUP_CLEANUP_INCOMPLETE", str(ctx.exception))
            self.assertTrue(pend.exists())
            self.assertEqual(fin_called, [])

    def test_p0_1b_stop_remote_structured_confirmation(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td).resolve()
            local_out = td_p / "out.json"
            pend = td_p / "out.json.pending"
            pend.write_text(json.dumps({"node": "4090-A", "attempt": "a" * 32, "rdir": "/tmp/x", "pid": 123}), encoding="utf-8")
            t_ssh = {"id": "T1", "status": "running", "attempts": 1, "node": "4090-A", "argv": ["--local-json", str(local_out)]}
            with mock.patch.object(gq.subprocess, "run", return_value=mock.Mock(returncode=255, stdout="", stderr="reset")):
                ok_s, note_s = gq._stop_remote(t_ssh)
                self.assertFalse(ok_s)
                self.assertIn("rc=255", note_s)
            with mock.patch.object(gq.subprocess, "run", return_value=mock.Mock(returncode=0, stdout="STOPPED\n", stderr="")):
                ok_s2, note_s2 = gq._stop_remote(t_ssh)
                self.assertTrue(ok_s2)
                self.assertIn("STOPPED", note_s2)

    def test_p1_4a_and_p1_4b_gpu_index_timing_cap_and_boden_cancel_occupancy(self):
        cfg = dict(gq.DEFAULT_CONFIG)
        cfg["idle_used_mib"] = 5000
        cfg["boden_max"] = 4
        with mock.patch.object(gq, "_gpu_overview", return_value={
            "4090-D": {
                "state": "online", "ok": True, "telemetry_ok": True, "util": 0.0, "used": 2600.0, "free": 20000.0, "active": [],
                "gpus": {
                    0: {"telemetry_ok": True, "util": 0.0, "used": 2600.0, "free": 20000.0, "active": []},
                    1: {"telemetry_ok": True, "util": 90.0, "used": 18000.0, "free": 4000.0, "active": []},
                },
            }
        }):
            pool = gq._Pool({"tasks": []}, cfg)
            self.assertFalse(pool.ssh_ok("4090-D", {"vram_mib": 4000, "timing_exclusive": True, "share_ok": False, "argv": ["--gpu", "0"]}))
            self.assertFalse(pool.ssh_ok("4090-D", {"vram_mib": 4000, "timing_exclusive": False, "share_ok": False, "argv": ["--gpu", "1"]}))
            self.assertFalse(pool.ssh_ok("4090-D", {"vram_mib": 4000, "timing_exclusive": False, "share_ok": False, "argv": ["--gpu", "2"]}))

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td).resolve()
            d_boden = {"tasks": [
                {"id": "T10", "status": "cancelled", "node": "boden-4090d", "reconcile_needed": True, "argv": ["--local-json", str(td_p / "b10.json")]},
                {"id": "T11", "status": "running", "node": "boden-4090d", "argv": ["--local-json", str(td_p / "b11.json")]},
                {"id": "T12", "status": "running", "node": "boden-4090d", "argv": ["--local-json", str(td_p / "b12.json")]},
                {"id": "T13", "status": "running", "node": "boden-4090d", "argv": ["--local-json", str(td_p / "b13.json")]},
            ]}
            with mock.patch.object(gq, "_gpu_overview", return_value={}):
                pool2 = gq._Pool(d_boden, cfg)
                pool2._remote = {"colab": False, "boden": 0, "boden_ids": set(), "g1": True}
                self.assertFalse(pool2._boden_has_capacity())

    def test_hf_transfer_repo_default_and_make_evidence_idea_first_view(self):
        self.assertEqual(rre.HF_TRANSFER_REPO, "Lei9999/large-file-transfer")
        # Public HF safety allowlist / sensitive filename blocklist
        self.assertTrue(rre._is_safe_for_public_hf(Path("ckpt_step1000.pt")))
        self.assertTrue(rre._is_safe_for_public_hf(Path("rollouts.npz")))
        self.assertFalse(rre._is_safe_for_public_hf(Path("api_token.pt")))
        self.assertFalse(rre._is_safe_for_public_hf(Path("secret_weights.bin")))
        self.assertFalse(rre._is_safe_for_public_hf(Path("results.json")))
        self.assertFalse(rre._is_safe_for_public_hf(Path("script.py")))

        v1 = me.render_views_from_scope({
            "id": "NV_IDEA",
            "brief": {
                "upstream_lineage": "Builds on GPU MAS + GCRO-DR by fusing contact-aware coarse spaces",
                "independent_flaw_analysis": "Table 2 averages hide 3.4x slowdown on high-stiffness contact switches",
                "hero_concept": "Curvature-Gated Preconditioning",
                "ac_champion_pitch": "Resolves high-stiffness contact stalls with 3 decisive curves.",
                "science_question": "Can learned local coarse spaces beat GPU MAS?",
            },
            "plan": {
                "axis": "wall_clock_speedup",
                "decisive_figures": ["Fig1: Scaling", "Fig2: Pareto"],
            },
        })
        self.assertIn("上游谱系与融合", v1["idea_card_md"])
        self.assertIn("独立实验/上游漏洞解剖", v1["idea_card_md"])
        self.assertIn("后期成文包装", v1["idea_card_md"])
        self.assertEqual(v1["comparison_row"]["hero_concept"], "Curvature-Gated Preconditioning")
        self.assertIn("Table 2 averages", v1["comparison_row"]["independent_flaw"])
        v_legacy = me.render_views_from_scope({"id": "LEGACY", "brief": {"loss": "x"}, "plan": {"axis": "sr"}})
        self.assertNotIn("后期成文包装", v_legacy["idea_card_md"])

    def test_l40s_add_cmd_parsed_by_real_gpu_queue_runner_argparse(self):
        import shlex
        sys.path.insert(0, str(REPO))
        from experiments.common import gpu_queue_runner as gqr

        captured = []
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td).resolve()
            src = td_p / "run.py"
            src.write_text("print('ok')\n", encoding="utf-8")
            pend = td_p / "out.json.pending"
            state = {"node": "l40s-1", "rdir": "/workspace/auto_queue/jobs/a", "attempt": "a" * 32,
                     "task": "t1", "request": "r", "pid": None, "job": None}
            args = argparse.Namespace(
                task="t1", gpu="0", vram_mib=4096, share_ok=False, l40s_resource="auto",
                remote_timeout=0, remote_cpu_limit=0, max_wait=14400, allow_unregistered=True,
            )
            fake_queue = mock.Mock()
            fake_queue.upload_file = mock.Mock()
            fake_queue.run_remote = mock.Mock(side_effect=lambda cmd, timeout=45: (captured.append(cmd), "Queued p100_t1 ")[1])
            fake_watcher = mock.Mock()
            fake_watcher.alloc_l40s_slot = mock.Mock(return_value={"job_id": "p100_t1", "priority": 100})
            with mock.patch.dict(sys.modules, {"l40s_exec": fake_queue, "wait_job_done": fake_watcher}), \
                 mock.patch.object(rre, "_reserve"):
                rre._launch(args, state, pend, [src], "python3 run.py")
            self.assertEqual(len(captured), 1)
            toks = shlex.split(captured[0])
            idx = toks.index("/workspace/auto_queue/gpu_queue_runner.py")
            runner_args = toks[idx + 1:]
            self.assertNotIn("--timeout-s", runner_args)
            self.assertNotIn("--max-cpu-s", runner_args)
            # Validate with the real gpu_queue_runner argparse grammar!
            ap = argparse.ArgumentParser()
            ap.add_argument("--work_dir", default="/root/auto_queue")
            sub = ap.add_subparsers(dest="subcmd", required=True)
            p_add = sub.add_parser("add")
            p_add.add_argument("--id", required=True)
            p_add.add_argument("--name", default="")
            p_add.add_argument("--cmd", required=True)
            p_add.add_argument("--cwd", default="")
            p_add.add_argument("--priority", type=int, default=10)
            p_add.add_argument("--replace", action="store_true")
            p_add.add_argument("--resource", choices=["auto", "cpu", "gpu", "light", "exclusive"], default="auto")
            parsed = ap.parse_args(runner_args)
            self.assertEqual(parsed.subcmd, "add")
            self.assertEqual(parsed.cmd, "python3 run.py")
            self.assertEqual(parsed.id, "p100_t1")
            self.assertTrue(hasattr(gqr, "add_job"))

    def test_remote_timeout_zero_unlimited_and_reconcile_clears_without_requeue(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td).resolve()
            # 1) Boden cancelled job whose job_id landed in remote ready_ids frees boden_max slot
            p10 = td_p / "b10.json.pending"
            p10.write_text(json.dumps({"job": "job_done_10"}), encoding="utf-8")
            d_boden = {"tasks": [
                {"id": "T10", "status": "cancelled", "node": "boden-4090d", "reconcile_needed": True,
                 "argv": ["--local-json", str(td_p / "b10.json")]},
                {"id": "T11", "status": "running", "node": "boden-4090d", "argv": ["--local-json", str(td_p / "b11.json")]},
                {"id": "T12", "status": "running", "node": "boden-4090d", "argv": ["--local-json", str(td_p / "b12.json")]},
                {"id": "T13", "status": "running", "node": "boden-4090d", "argv": ["--local-json", str(td_p / "b13.json")]},
            ]}
            cfg = dict(gq.DEFAULT_CONFIG, boden_max=4)
            with mock.patch.object(gq, "_gpu_overview", return_value={}):
                pool = gq._Pool(d_boden, cfg)
                pool._remote = {"colab": False, "boden": 0, "boden_ids": set(), "boden_done_ids": {"job_done_10"}, "g1": True}
                self.assertTrue(pool._boden_has_capacity())

            # 2) gpu_queue.py reconcile clears reconcile_needed without re-queuing cancelled task
            with mock.patch.object(gq, "QUEUE_DIR", td_p), \
                 mock.patch.dict("os.environ", {"AUTO_RESEARCH_MODE": "explore"}):
                gq._atomic_write(td_p / gq.STORE, {"next": 2, "tasks": [
                    {"id": "T0001", "status": "cancelled", "node": "boden-4090d", "reconcile_needed": True,
                     "argv": ["--local-json", str(td_p / "c1.json")], "history": [], "note": "cancelled"},
                ]})
                rc = gq.main(["reconcile", "--id", "T0001", "--by", "monitor", "--note", "verified stopped"])
                self.assertEqual(rc, 0)
                row = gq.load()["tasks"][0]
                self.assertEqual(row["status"], "cancelled")
                self.assertFalse(row["reconcile_needed"])

    def test_public_hf_policy_blocks_archives_double_suffix_sensitive_and_honors_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td).resolve()
            p_ok = td_p / "weights.pt"
            p_ok.write_bytes(b"pt-data")
            p_zip = td_p / "bundle.zip"
            p_zip.write_bytes(b"zip-data")
            p_tgz = td_p / "bundle.tar.gz"
            p_tgz.write_bytes(b"tgz-data")
            p_env = td_p / "dump.env.pt"
            p_env.write_bytes(b"env-data")
            p_key = td_p / "api_key_model.pt"
            p_key.write_bytes(b"key-data")
            p_cred = td_p / "cred_store.bin"
            p_cred.write_bytes(b"cred-data")
            with mock.patch.dict(os.environ, {"AUTO_RESEARCH_HF_ALLOW_ARCHIVES": "", "AUTO_RESEARCH_HF_PUBLIC_MANIFEST": ""}, clear=False):
                self.assertTrue(rre._is_safe_for_public_hf(p_ok))
                self.assertFalse(rre._is_safe_for_public_hf(p_zip))
                self.assertFalse(rre._is_safe_for_public_hf(p_tgz))
                self.assertFalse(rre._is_safe_for_public_hf(p_env))
                self.assertFalse(rre._is_safe_for_public_hf(p_key))
                self.assertFalse(rre._is_safe_for_public_hf(p_cred))
            manifest = td_p / "public_allow.txt"
            manifest.write_text("# approved public hashes\n" + hashlib.sha256(b"pt-data").hexdigest() + "\n", encoding="utf-8")
            p_other = td_p / "other.pt"
            p_other.write_bytes(b"other-data")
            with mock.patch.dict(os.environ, {"AUTO_RESEARCH_HF_PUBLIC_MANIFEST": str(manifest)}, clear=False):
                self.assertTrue(rre._is_safe_for_public_hf(p_ok))
                self.assertFalse(rre._is_safe_for_public_hf(p_other))

    def test_g1_timeout_min_decoupled_and_structured_142_preserves_pending(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td).resolve()
            exp_dir = td_p / "experiments" / "nv_test"
            exp_dir.mkdir(parents=True)
            script = exp_dir / "run.py"
            script.write_text("print('ok')\n", encoding="utf-8")
            local = exp_dir / "results" / "out.json"
            pend = exp_dir / "results" / "out.json.pending"
            captured_timeout = []

            def fake_build_payload(ns, job_id, source_sha, exp_rel):
                captured_timeout.append(ns.timeout_min)
                return {"job_id": job_id, "timeout_min": ns.timeout_min}

            args = argparse.Namespace(
                task="t_g1", gpu="0", stage="probe", remote_env="sim311", setup_cmd="",
                share_ok=False, remote_timeout=0, remote_cpu_limit=0, max_wait=1800,
                interval=10, dry_run=False, require_key=[], summarizer=None, resume_attempt=None,
            )

            def fake_git(repo, cmd, **kw):
                if cmd and cmd[0] == "ls-remote":
                    return mock.Mock(returncode=0, stdout=b"abc refs/heads/colab-jobs/j1\n")
                if cmd and cmd[0] == "show" and "status.json" in cmd[1]:
                    return mock.Mock(returncode=0, stdout=json.dumps({"status": "failed", "exit_code": 142}).encode("utf-8"))
                return mock.Mock(returncode=0, stdout=b"")

            fin_calls = []
            with mock.patch.object(rre, "REPO_ROOT", td_p), \
                 mock.patch.object(g1mod, "stage_experiment_snapshot", return_value="a" * 40), \
                 mock.patch.object(g1mod, "_build_job_payload", side_effect=fake_build_payload), \
                 mock.patch.object(g1mod, "_commit_single_added_file", return_value="b" * 40), \
                 mock.patch.object(g1mod, "_git", side_effect=fake_git), \
                 mock.patch.object(g1mod, "snapshot_drift", return_value=[]), \
                 mock.patch.object(g1mod, "cmd_wait", return_value=0), \
                 mock.patch.object(g1mod, "collect_job", side_effect=RuntimeError("remote job status is 'failed'")), \
                 mock.patch.object(rre, "_reserve", side_effect=lambda a, st, p, log: p.write_text(json.dumps(st), encoding="utf-8")), \
                 mock.patch.object(rre, "_finish_registration", side_effect=lambda *a: fin_calls.append(a)):
                with self.assertRaises(RuntimeError):
                    rre._run_g1_remote(args, "boden-4090d", exp_dir, script, [script], [], [], "out.json",
                                       local, pend, None, "c" * 32, "r" * 64)
            # Decoupled from max_wait=1800 (30 min): default is 1440 min (24h)
            self.assertEqual(captured_timeout, [1440])
            # Structured exit_code=142 in status.json preserves .pending and skips finish registration
            self.assertTrue(pend.exists())
            self.assertEqual(fin_calls, [])

    def test_legacy_v2_resume_allowed_only_with_explicit_resume_attempt(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td).resolve()
            exp_dir = td_p / "experiments" / "nv_v2"
            exp_dir.mkdir(parents=True)
            script = exp_dir / "run.py"
            script.write_text("print('v2')\n", encoding="utf-8")
            local = exp_dir / "results" / "out.json"
            local.parent.mkdir(parents=True)
            pend = local.with_name("out.json.pending")
            attempt = "d" * 32
            rdir = f"/tmp/auto_research/{attempt}"
            rjson = f"{rdir}/out.json"
            files = {script.name: hashlib.sha256(script.read_bytes()).hexdigest()}
            legacy_v2 = hashlib.sha256(json.dumps(
                ["t_v2", "probe", "0", "4090-D", rjson, files, ["run.py"], [], 14400, 0, "", False],
                sort_keys=True,
            ).encode()).hexdigest()
            state = dict(task="t_v2", node="4090-D", attempt=attempt, rdir=rdir,
                         request=legacy_v2, request_schema_version=2, pid=99, job=None)
            pend.write_text(json.dumps(state), encoding="utf-8")
            ap = argparse.ArgumentParser()
            args_no_resume = argparse.Namespace(
                dir="experiments/nv_v2", script="run.py", script_args="", node="4090-D", gpu="0",
                task="t_v2", stage="probe", resume_attempt=None, allow_unregistered=True,
                remote_dir="", remote_json="out.json", local_json=str(local), vram_mib=4000,
                interval=10, max_wait=14400, remote_timeout=0, remote_cpu_limit=0,
                extra_upload=[], remote_env="", setup_cmd="", l40s_resource="auto",
                share_ok=False, dry_run=False, summarize=False, require_key=[],
            )
            with mock.patch.object(rre, "REPO_ROOT", td_p), \
                 mock.patch.object(rre, "_harvest", return_value=0) as m_harv:
                rc_block = rre._dispatch(ap, args_no_resume, script, local, pend, state)
                self.assertEqual(rc_block, 2)
                m_harv.assert_not_called()
                args_resume = argparse.Namespace(**vars(args_no_resume))
                args_resume.resume_attempt = attempt
                rc_ok = rre._dispatch(ap, args_resume, script, local, pend, state)
                self.assertEqual(rc_ok, 0)
                m_harv.assert_called_once()

    def test_probe_remote_extracts_boden_ready_dict_job_ids_and_no_blind_timer(self):
        fake_status = {
            "running": [],
            "queued": [],
            "ready": [{"job_id": "job_done_10", "status": "completed"}],
            "orphan_results": ["job_orphan_11"],
        }
        fake_cr = SimpleNamespace(query_remote_status=lambda *a, **kw: fake_status)
        with mock.patch.dict(sys.modules, {"colab_remote": fake_cr}), \
             mock.patch.object(gq, "_gpu_overview", return_value={}), \
             mock.patch.object(gq.subprocess, "run", return_value=mock.Mock(returncode=1, stdout="", stderr="")):
            pool0 = gq._Pool({"tasks": []}, dict(gq.DEFAULT_CONFIG, boden_max=4))
            info = pool0._probe_remote()
        self.assertIn("job_done_10", info["boden_done_ids"])
        self.assertIn("job_orphan_11", info["boden_done_ids"])

        # Unknown job_id on cancelled Boden row MUST remain occupied even long after ended_at (no blind 15m timer)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td).resolve()
            d_boden = {"tasks": [
                {"id": "T10", "status": "cancelled", "node": "boden-4090d", "reconcile_needed": True,
                 "ended_at": 1, "argv": ["--local-json", str(td_p / "missing_pending.json")]},
                {"id": "T11", "status": "running", "node": "boden-4090d", "argv": ["--local-json", str(td_p / "b11.json")]},
                {"id": "T12", "status": "running", "node": "boden-4090d", "argv": ["--local-json", str(td_p / "b12.json")]},
                {"id": "T13", "status": "running", "node": "boden-4090d", "argv": ["--local-json", str(td_p / "b13.json")]},
            ]}
            with mock.patch.object(gq, "_gpu_overview", return_value={}), \
                 mock.patch.object(gq, "_now", return_value=999_999):
                pool = gq._Pool(d_boden, dict(gq.DEFAULT_CONFIG, boden_max=4))
                pool._remote = {"colab": False, "boden": 0, "boden_ids": set(), "boden_done_ids": set(), "g1": True}
                self.assertFalse(pool._boden_has_capacity())

    def test_reconcile_drop_pending_requires_terminal_and_matching_identity(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td).resolve()
            out = td_p / "shared.json"
            pend = td_p / "shared.json.pending"
            other_state = {"task": "OTHER_TASK", "node": "4090-D", "attempt": "1" * 32, "pid": 12}
            pend.write_text(json.dumps(other_state), encoding="utf-8")
            with mock.patch.object(gq, "QUEUE_DIR", td_p), \
                 mock.patch.dict(os.environ, {"AUTO_RESEARCH_MODE": "explore"}):
                # 1) Refuses done task
                gq._atomic_write(td_p / gq.STORE, {"next": 3, "tasks": [
                    {"id": "T0001", "status": "done", "node": "4090-D", "argv_task": "MY_TASK",
                     "reconcile_needed": True, "argv": ["--local-json", str(out)], "history": [], "attempt_records": []},
                    {"id": "T0002", "status": "cancelled", "node": "4090-D", "argv_task": "MY_TASK",
                     "reconcile_needed": True, "argv": ["--local-json", str(out)], "history": [],
                     "attempt_records": [{"remote_attempt": "2" * 32, "node": "4090-D"}]},
                ]})
                self.assertEqual(gq.main(["reconcile", "--id", "T0001", "--by", "monitor", "--drop-pending"]), 3)
                self.assertTrue(pend.exists())
                # 2) Refuses mismatched .pending belonging to OTHER_TASK
                self.assertEqual(gq.main(["reconcile", "--id", "T0002", "--by", "monitor", "--drop-pending"]), 3)
                self.assertTrue(pend.exists())
                # 3) Matching task+node+attempt drops .pending cleanly
                pend.write_text(json.dumps({"task": "MY_TASK", "node": "4090-D", "attempt": "2" * 32, "pid": 12}), encoding="utf-8")
                self.assertEqual(gq.main(["reconcile", "--id", "T0002", "--by", "monitor", "--drop-pending"]), 0)
                self.assertFalse(pend.exists())
                self.assertFalse(gq.load()["tasks"][1]["reconcile_needed"])

    def test_ssh_stop_remote_checks_pgid_and_cleanup_confirmed(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td).resolve()
            local_out = td_p / "out.json"
            pend = td_p / "out.json.pending"
            pend.write_text(json.dumps({"node": "4090-A", "attempt": "e" * 32, "rdir": "/tmp/x", "pid": 321}), encoding="utf-8")
            t_ssh = {"id": "T1", "status": "running", "attempts": 1, "node": "4090-A", "argv": ["--local-json", str(local_out)]}
            with mock.patch.object(gq.subprocess, "run", return_value=mock.Mock(returncode=0, stdout="CLEANUP_UNCONFIRMED\n", stderr="")):
                ok, note = gq._stop_remote(t_ssh)
                self.assertFalse(ok)
                self.assertIn("CLEANUP_UNCONFIRMED", note)

    def test_context_watermarks_rejects_mismatched_ready_and_locks_stall_check(self):
        with tempfile.TemporaryDirectory() as td:
            qdir = Path(td)
            (qdir / cw.ROTATIONS_DIR).mkdir(parents=True)
            cw._atomic_json(qdir / cw.ROTATION_STATE_FILE, {
                "rotations": {
                    "NV1:from-aaa": {
                        "role": "direction", "target": "NV1", "from_cid": "from-aaa",
                        "new_cid": "new-bbb", "status": "pending", "created_ts": 100.0,
                    }
                }
            })
            # Wrong target or from_cid must be rejected by ack_ready
            with self.assertRaises(ValueError):
                cw.ack_ready("direction", "NV2", "from-aaa", "new-bbb", qdir=qdir)
            with self.assertRaises(ValueError):
                cw.ack_ready("direction", "NV1", "wrong-from", "new-bbb", qdir=qdir)
            # Forged ready marker with wrong target is ignored by _is_successor_ready
            cw._atomic_json(cw._ready_marker_path(qdir, "new-bbb"), {
                "role": "direction", "target": "NV999", "from_cid": "from-aaa", "new_cid": "new-bbb"
            })
            ok_bad, _ = cw._is_successor_ready("direction", "NV1", "new-bbb", qdir, from_cid="from-aaa")
            self.assertFalse(ok_bad)
            # Matching ack_ready succeeds and marks rotation completed
            cw.ack_ready("direction", "NV1", "from-aaa", "new-bbb", qdir=qdir)
            ok_good, via = cw._is_successor_ready("direction", "NV1", "new-bbb", qdir, from_cid="from-aaa")
            self.assertTrue(ok_good)
            self.assertEqual(via, "ready_marker")
            self.assertEqual(cw.check_stalled_rotations(qdir=qdir, stall_s=1.0), [])

    def test_audit_preflight_g14_blocks_pre_dec2026_concurrent_flag(self):
        import datetime as _dt
        with tempfile.TemporaryDirectory() as td:
            idir = Path(td)
            today = _dt.date.today().isoformat()
            base_log = {
                "stage": "ideation",
                "date": today,
                "openreview_attribution_clean": True,
                "searchers": [
                    {"id": "s1", "queries": ["q1", "q2", "q3", "q4", "q5"]},
                    {"id": "s2", "queries": ["q6", "q7", "q8", "q9", "q10"]},
                ],
                "hits": [
                    {"title": "Old Paper Pretending Concurrent", "arxiv_id": "2611.12345",
                     "overlap_level": "high", "concurrent": True, "cited": False, "delta_boundary": ""},
                ],
            }
            (idir / "novelty_audit_log.json").write_text(json.dumps(base_log), encoding="utf-8")
            rep1 = apf.Report(str(idir))
            apf.check_novelty(idir, rep1, required=True)
            self.assertTrue(any("[G14]" in e for e in rep1.errors))

            # Genuine verifiable 2026-12 concurrent preprint is exempted from G14 mandatory cite
            base_log["hits"] = [
                {"title": "Genuine Dec 2026 Concurrent", "arxiv_id": "2612.01234",
                 "overlap_level": "high", "concurrent": True, "cited": False, "delta_boundary": ""},
            ]
            (idir / "novelty_audit_log.json").write_text(json.dumps(base_log), encoding="utf-8")
            rep2 = apf.Report(str(idir))
            apf.check_novelty(idir, rep2, required=True)
            self.assertFalse(any("[G14]" in e for e in rep2.errors))

    def test_restart_1224_gpt_general_queue_idempotency_and_reservation_guard(self):
        req = "NV504-09-general-execution-0010-674d5eb2d2"
        att = "8" * 32
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td).resolve()
            out = td_p / "result.json"
            pend = td_p / "result.json.pending"
            argv = ["--dir", td_p.as_posix(), "--script", "runner.py", "--task", req,
                    "--remote-json", "result.json", f"--local-json={out.as_posix()}"]
            stored_argv = [*argv, "--stage", "probe", "--vram-mib", "6000"]
            row = dict(id="T0001", argv_task=req, argv=stored_argv, topic="NV504-09", lane="gpt", stage="probe",
                       status="running", node="4090-D", node_pref="4090-D", attempts=4, priority=30,
                       est_gpuh=1.5, created_at=1, started_at=2, ended_at=None, runner_pid=404, rc=None,
                       reconcile_needed=False, run_token="tok1", history=[],
                       attempt_records=[dict(remote_attempt=att, node="4090-D")])
            runner_mock = mock.Mock(return_value=400)
            real_cfg = gq.config
            with mock.patch.dict(os.environ, {"AUTO_RESEARCH_MODE": "explore"}), \
                 mock.patch.multiple(gq, QUEUE_DIR=td_p, REPO_ROOT=td_p, _now=lambda: 20_000,
                                     _gpu_overview=lambda: {}, _pid_alive=lambda _: False, _spawn_runner=runner_mock), \
                 mock.patch.object(gq, "config", side_effect=lambda: dict(real_cfg(), order=[], max_attempts=2)):
                # 1) runner_lost without .pending quarantines instead of re-queueing
                gq._atomic_write(td_p / gq.STORE, dict(version=1, next=2, tasks=[row]))
                gq.dispatch_pass()
                r1 = gq.load()["tasks"][0]
                self.assertEqual(r1["status"], "failed")
                self.assertTrue(r1["reconcile_needed"])
                runner_mock.assert_not_called()
                # 2) Resubmitting same gpt key reuses original ID, conflict returns 3 without adding row
                args = ["submit", "--lane", "gpt", "--topic", "NV504-09", "--est-gpuh", "1.5", "--no-check", "--", *argv]
                self.assertEqual(gq.main(args), 0)
                self.assertEqual(gq.main([*args, "--remote-timeout", "40"]), 3)
                self.assertEqual(gq.load()["next"], 2)
                # 3) Matching .pending continues exact attempt on original node over max_attempts
                pend.write_text(json.dumps(dict(task=req, node="4090-D", attempt=att, pid=121,
                                                job=None, rdir=f"/tmp/auto_research/{att}", request="f" * 64)), encoding="utf-8")
                gq._atomic_write(td_p / gq.STORE, dict(version=1, next=2, tasks=[row]))
                gq.dispatch_pass()
                r2 = gq.load()["tasks"][0]
                self.assertEqual((r2["status"], r2["node"], r2["resume_attempt"]), ("running", "4090-D", att))
                runner_mock.assert_called_once()

    def test_tier1_harness_dedup_tamper_guard_and_g1_absolute_pythonpath(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td).resolve()
            common_dir = td_p / "experiments" / "common"
            common_dir.mkdir(parents=True)
            common_h = common_dir / "tier1_harness.py"
            common_h.write_text("# official tier1 harness\nVALUE = 1\n", encoding="utf-8")

            exp_dir = td_p / "experiments" / "nv_demo"
            (exp_dir / "scripts").mkdir(parents=True)
            script = exp_dir / "entry.py"
            script.write_text("print('hi')\n", encoding="utf-8")
            same_copy = exp_dir / "scripts" / "tier1_harness.py"
            same_copy.write_bytes(common_h.read_bytes())
            local = exp_dir / "results" / "out.json"

            def make_args(extra_list, node="4090-D"):
                return argparse.Namespace(
                    dir="experiments/nv_demo", script="entry.py", script_args="{out}", node=node, gpu="0",
                    task="t_dedup", stage="probe", resume_attempt=None, allow_unregistered=True,
                    remote_dir="", remote_json="out.json", local_json=str(local), vram_mib=4000,
                    interval=10, max_wait=600, remote_timeout=600, remote_cpu_limit=600,
                    extra_upload=extra_list, remote_env="", setup_cmd="", l40s_resource="auto",
                    share_ok=False, dry_run=True, summarize=False, require_key=[],
                )

            ap = argparse.ArgumentParser()
            with mock.patch.object(rre, "REPO_ROOT", td_p):
                # 1) Same-SHA workdir copy deduplicates cleanly on both SSH and G1,
                #    while G1 STILL passes canonical experiments/common/tier1_harness.py to _run_g1_remote
                rc1 = rre._dispatch(ap, make_args(["experiments/nv_demo/scripts/tier1_harness.py"]), script, local, local.with_name("out.json.pending"), None)
                self.assertEqual(rc1, 0)
                captured_g1_extra = []
                with mock.patch.object(rre, "_run_g1_remote", side_effect=lambda *a, **kw: (captured_g1_extra.append(list(a[5])), 0)[1]):
                    rc_g1_same = rre._dispatch(ap, make_args(["experiments/nv_demo/scripts/tier1_harness.py"], node="colab-g1"), script, local, local.with_name("out.json.pending"), None)
                self.assertEqual(rc_g1_same, 0)
                self.assertIn(common_h.resolve(), captured_g1_extra[0])
                # 2) Explicit experiments/common/tier1_harness.py passes cleanly
                rc2 = rre._dispatch(ap, make_args(["experiments/common/tier1_harness.py"], node="colab-g1"), script, local, local.with_name("out.json.pending"), None)
                self.assertEqual(rc2, 0)
                # 3) Tampered workdir copy with different SHA-256 is rejected
                same_copy.write_text("# tampered\nVALUE = 999\n", encoding="utf-8")
                with self.assertRaises(SystemExit):
                    rre._dispatch(ap, make_args(["experiments/nv_demo/scripts/tier1_harness.py"]), script, local, local.with_name("out.json.pending"), None)

            # 4) G1 run_cmd uses resolved absolute PYTHONPATH entries for cwd, experiments/common, script_dir, and scripts/
            import shlex as _shlex
            cmd = rre._build_g1_run_cmd("experiments/nv_demo/entry.py", ["{out}"], "out.json", wall_timeout_s=60, cpu_limit_s=60)
            body = _shlex.split(cmd)[-1]
            self.assertIn("pathlib.Path.cwd().resolve()", body)
            self.assertIn("'experiments' / 'common'", body)
            self.assertIn("_sdir / 'scripts'", body)

    def test_p_accept_subagent_runner_atomic_cache_resume_and_corrupt_recovery(self):
        import p_accept_subagent_runner as par
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td).resolve()
            scratch = td_p / "cache"
            # 1) Atomic cache write + reload hit + corrupt file recovery
            self.assertIsNone(par.load_cached_response(scratch, "stageA", "ck_001"))
            fp = par.save_cached_response(scratch, "stageA", "ck_001", {"rank": [1, 2], "score": 0.9})
            self.assertTrue(fp.is_file())
            hit = par.load_cached_response(scratch, "stageA", "ck_001")
            self.assertEqual(hit, {"rank": [1, 2], "score": 0.9})
            # Simulated truncated write on crash -> ignored cleanly (returns None so task re-runs)
            fp.write_text("{corrupt_half_json", encoding="utf-8")
            self.assertIsNone(par.load_cached_response(scratch, "stageA", "ck_001"))
            # 2) extract_json_obj handles plain JSON, fenced JSON, and wrapped JSON
            self.assertEqual(par.extract_json_obj('{"ok": true}'), {"ok": True})
            self.assertEqual(par.extract_json_obj("Result:\n```json\n{\"a\": 1}\n```"), {"a": 1})
            self.assertEqual(par.extract_json_obj("prefix {\"b\": 2} suffix"), {"b": 2})
            # 3) prepare_wave_items chunks long prompts and copies blind images
            img = td_p / "src_img.png"
            img.write_bytes(b"\x89PNGfake")
            tasks_p = td_p / "tasks.json"
            tasks_p.write_text(json.dumps({
                "stage": "stageB",
                "tasks": [{"task_id": "t0", "cache_key": "k0", "system_prompt": "SYS", "user_prompt": "U" * 40000, "image_paths": [str(img)]}],
            }), encoding="utf-8")
            stage, items = par.prepare_wave_items(tasks_p, scratch, 1)
            self.assertEqual(stage, "stageB")
            self.assertEqual(len(items), 1)
            self.assertGreaterEqual(len(items[0]["part_files"]), 2)
            self.assertEqual(len(items[0]["blind_imgs"]), 1)
            self.assertTrue(Path(items[0]["blind_imgs"][0]).is_file())
            cmd = par.build_eval_cmd(td_p, target="experiments/demo", auth="DEMO@abc", venue="ICML", year=2027,
                                     k=10, permutations=3, track="position", lang="zh", out_dir=td_p / "out")
            self.assertIn("--authorize-evaluate", cmd)
            self.assertIn("position", cmd)
            # 4) run_workflow entrypoint compiles cleanly with PyCF_ALLOW_TOP_LEVEL_AWAIT
            import ast as _ast
            import asyncio as _asyncio
            wf_src = (REPO / "scripts" / "p_accept_workflow.py").read_text(encoding="utf-8")
            compile(wf_src, "p_accept_workflow.py", "exec", flags=_ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
            # 5) End-to-end resumable workflow skips cached task and runs only uncached task
            out_dir = td_p / "out_wf"
            sub_dir = out_dir / ".p_accept_subagent"
            sub_dir.mkdir(parents=True)
            wf_cache = sub_dir / "workflow_cache"
            par.save_cached_response(wf_cache, "stageA", "ck_done", {"score": 8.5, "from_cache": True})
            (sub_dir / "tasks.json").write_text(json.dumps({
                "stage": "stageA",
                "tasks": [
                    {"task_id": "t0", "cache_key": "ck_done", "system_prompt": "S", "user_prompt": "U0", "image_paths": []},
                    {"task_id": "t1", "cache_key": "ck_todo", "system_prompt": "S", "user_prompt": "U1", "image_paths": []},
                ],
            }), encoding="utf-8")
            agent_roles = []
            submitted = {}

            async def fake_agent(prompt, schema=None, role="", type_name="research", model="inherit"):
                agent_roles.append(role)
                return '{"score": 7.0, "fresh": true}'

            async def fake_parallel(items, fn):
                return [await fn(it) for it in items]

            def fake_submit(t_p, r_p):
                submitted.update(json.loads(r_p.read_text(encoding="utf-8")))
                return 0, "submitted 2", ""

            def fake_eval():
                (out_dir / "p_accept_icml2027_zh.md").write_text("# P-Accept Report\nOK\n", encoding="utf-8")
                return 0, "done", ""

            res = _asyncio.run(par.execute_resumable_workflow(
                {"repo_root": str(td_p), "target": "experiments/demo", "auth": "DEMO@abc",
                 "venue": "ICML", "year": 2027, "k": 10, "permutations": 3, "track": "main",
                 "lang": "zh", "out_dir": str(out_dir)},
                agent=fake_agent, parallel=fake_parallel, eval_runner=fake_eval, submit_runner=fake_submit,
            ))
            self.assertEqual(res["cache_hits"], 1)
            self.assertEqual(res["executed"], 1)
            self.assertEqual(len(agent_roles), 1)
            self.assertEqual(submitted["ck_done"], {"score": 8.5, "from_cache": True})
            self.assertEqual(submitted["ck_todo"], {"score": 7.0, "fresh": True})

    def test_gpu_stalled_cpu_wait_two_strike_non_blocking_alert(self):
        import auto_monitor_daemon as amd
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td).resolve()
            run = [{
                "id": "T999", "lane": "NV504", "topic": "NV504-10", "node": "4090-D",
                "status": "running", "vram_mib": 4000, "started_at": 1000.0,
                "argv": ["--gpu", "0", "--local-json", str(td_p / "o.json")],
            }]
            cfg = dict(gq.DEFAULT_CONFIG)
            with mock.patch.object(gq, "QUEUE_DIR", td_p):
                # 1) <10m runtime: no alert
                with mock.patch.object(gq, "_gpu_overview", return_value={"4090-D": {"ok": True, "gpus": {0: {"telemetry_ok": True, "util": 0.0, "used": 200.0}}}}):
                    self.assertEqual(gq._check_stalled_cpu_wait(run, 1500.0, cfg), [])
                # 2) >=10m first strike: record baseline, no alert yet
                with mock.patch.object(gq, "_gpu_overview", return_value={"4090-D": {"ok": True, "gpus": {0: {"telemetry_ok": True, "util": 0.0, "used": 200.0}}}}):
                    self.assertEqual(gq._check_stalled_cpu_wait(run, 1700.0, cfg), [])
                # 3) VRAM ramped up (+500 MiB, loading model): resets baseline, no alert
                with mock.patch.object(gq, "_gpu_overview", return_value={"4090-D": {"ok": True, "gpus": {0: {"telemetry_ok": True, "util": 0.0, "used": 700.0}}}}):
                    self.assertEqual(gq._check_stalled_cpu_wait(run, 2100.0, cfg), [])
                # 4) >=5m later still util=0% and flat VRAM: emits non-blocking GPUQ_TASK_STALLED_CPU_WAIT
                with mock.patch.object(gq, "_gpu_overview", return_value={"4090-D": {"ok": True, "gpus": {0: {"telemetry_ok": True, "util": 0.0, "used": 710.0}}}}):
                    alerts = gq._check_stalled_cpu_wait(run, 2450.0, cfg)
                    self.assertEqual(len(alerts), 1)
                    self.assertIn("GPUQ_TASK_STALLED_CPU_WAIT T999", alerts[0])
                    self.assertEqual(run[0]["status"], "running")  # never auto-cancelled
                    self.assertEqual(len(amd._extract_alert_lines(alerts[0])), 1)
                # 5) GPU utilization recovers -> clears alert & sample
                with mock.patch.object(gq, "_gpu_overview", return_value={"4090-D": {"ok": True, "gpus": {0: {"telemetry_ok": True, "util": 65.0, "used": 5000.0}}}}):
                    self.assertEqual(gq._check_stalled_cpu_wait(run, 2500.0, cfg), [])

class TestColabG1BodenFallback(unittest.TestCase):
    def _dry(self, state, remote_env=""):
        import contextlib, io
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            exp = root / "experiments" / "nv_demo"
            exp.mkdir(parents=True)
            script = exp / "entry.py"
            script.write_text("print('hi')\n", encoding="utf-8")
            local = exp / "results" / "out.json"
            args = argparse.Namespace(remote_env=remote_env, remote_timeout=600, remote_cpu_limit=600,
                                      dry_run=True, stage="probe", task="t_bf", require_key=[])
            buf = io.StringIO()
            with mock.patch.object(rre, "REPO_ROOT", root), contextlib.redirect_stdout(buf):
                rc = rre._run_g1_remote(args, "colab-g1", exp, script, [script], [], ["{out}"], "out.json",
                                        local, local.with_name("out.json.pending"), state, "a" * 32, "req")
            self.assertEqual(rc, 0)
            return json.loads(buf.getvalue().strip().splitlines()[-1])

    def test_colab_g1_lists_boden_fallback_with_sim311(self):
        out = self._dry(None)
        self.assertEqual(out["gpu"], "L4")
        self.assertEqual(out["gpu_fallback"], ["G4", "T4", "boden-4090d"])
        self.assertEqual(out["env"], "sim311")
        # an explicit env still wins
        self.assertEqual(self._dry(None, remote_env="custom")["env"], "custom")

    def test_colab_g1_reservation_before_change_keeps_recorded_env(self):
        # in-flight jobs reserved with env="" must still resume (inputs_changed compares env)
        self.assertEqual(self._dry({"env": ""})["env"], "")
        self.assertEqual(rre.G1_REMOTE_NODES["colab-l4"], ("L4", ["G4", "T4"]))


class TestPr62AuditFixesRegression(unittest.TestCase):
    """Targeted regressions for PR #56/#58/#59/#60 review follow-ups."""

    def test_60_1_zero_reconcile_checks_gpu_tasks_even_with_zero_receipt(self):
        import gpt_bridge_host as gbh

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td).resolve()
            req_dir = td_p / "req"
            att_dir = req_dir / "attempts" / "a1"
            att_dir.mkdir(parents=True)
            req_p = req_dir / "request.md"
            req_p.write_text("---\nid: NV1-01-r1\nkind: branch_run\ntopic: NV1-01\nfrom: NV1\n---\nbody\n", encoding="utf-8")
            rep = {
                "id": "NV1-01-r1", "kind": "branch_run", "attempt_id": "a1", "evidence_digest": "d" * 64,
                "verdict": "BLOCKED", "summary": "infra", "gpuh": 0.0,
                "general": {"role": "execution", "outcome": "infrastructure"},
            }
            (att_dir / "reply.json").write_text(json.dumps(rep), encoding="utf-8")
            (td_p / "gpu_tasks.json").write_text(json.dumps({
                "tasks": [{"id": "T0099", "status": "done", "argv_task": "NV1-01-r1", "note": "NV1-01-r1", "actual_gpuh": 1.2}]
            }), encoding="utf-8")
            st = {
                "by_request_key": {
                    "NV1-01-r1": {
                        "primary_mail": "m1", "status": "reconcile_needed", "attempt_id": "a1",
                        "evidence_digest": "d" * 64, "kind": "branch_run", "topic": "NV1-01", "budget_gpuh": 1.0,
                    }
                },
                "jobs": {
                    "m1": {
                        "status": "reconcile_needed", "attempt_id": "a1", "request": str(req_p),
                        "contract": {"id": "NV1-01-r1", "evidence_digest": "d" * 64, "topic": "NV1-01"},
                    }
                },
            }
            with mock.patch.object(gbh, "QUEUE_DIR", td_p):
                with self.assertRaisesRegex(ValueError, "gpu_tasks.json"):
                    gbh._verify_zero_cost_candidate(st, "NV1-01-r1")

                # Cancelled row missing explicit est_gpuh / vram_mib or with positive attempt wall_s MUST be rejected
                for bad_task in (
                    {"id": "T0101", "status": "cancelled", "argv_task": "NV1-01-r1", "note": "NV1-01-r1",
                     "reconcile_needed": False, "actual_gpuh": 0.0, "vram_mib": 0},
                    {"id": "T0102", "status": "cancelled", "argv_task": "NV1-01-r1", "note": "NV1-01-r1",
                     "reconcile_needed": False, "actual_gpuh": 0.0, "est_gpuh": 0.0},
                    {"id": "T0103", "status": "cancelled", "argv_task": "NV1-01-r1", "note": "NV1-01-r1",
                     "reconcile_needed": False, "actual_gpuh": 0.0, "est_gpuh": 0.0, "vram_mib": 0,
                     "attempt_records": [{"attempt": 1, "wall_s": 12.5}]},
                ):
                    (td_p / "gpu_tasks.json").write_text(json.dumps({"tasks": [bad_task]}), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "gpu_tasks.json", msg=f"should reject {bad_task}"):
                        gbh._verify_zero_cost_candidate(st, "NV1-01-r1")

                # Explicit 0-GPU cancelled preflight row with no positive wall_s IS allowed alongside a signed 0-cost receipt
                (td_p / "gpu_tasks.json").write_text(json.dumps({"tasks": [{
                    "id": "T0104", "status": "cancelled", "argv_task": "NV1-01-r1", "note": "NV1-01-r1",
                    "reconcile_needed": False, "actual_gpuh": 0.0, "est_gpuh": 0.0, "vram_mib": 0,
                    "attempts": 1, "attempt_records": [{"attempt": 1, "node": "l40s-1"}],
                }]}), encoding="utf-8")
                gbh._verify_zero_cost_candidate(st, "NV1-01-r1")

                # Without a signed receipt and with allow_gpu=True + missing gpu_tasks.json, MUST reject with unknown actual_gpuh
                (att_dir / "reply.json").unlink()
                (td_p / "gpu_tasks.json").unlink()
                st_gpu = {
                    "by_request_key": dict(st["by_request_key"]),
                    "jobs": {"m1": {**st["jobs"]["m1"], "contract": {**st["jobs"]["m1"]["contract"], "allow_gpu": True}}},
                }
                with self.assertRaisesRegex(ValueError, "unknown actual_gpuh"):
                    gbh._verify_zero_cost_candidate(st_gpu, "NV1-01-r1", allow_unknown_without_reply=True)

    def test_60_2_finish_local_and_budget_guard_reject_invalid_gpuh(self):
        import gpt_bridge_host as gbh

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td).resolve()
            repo = td_p / "repo"
            exp = repo / "experiments" / "nv1_01_demo" / "gpt" / "b1"
            exp.mkdir(parents=True)
            req_p = exp / "request.md"
            req_p.write_text("---\nid: NV1-01-b2\nkind: branch_run\ntopic: NV1-01\nfrom: NV1\nbranch: gpt/NV1-01-b2\nbudget_gpuh: 1.0\n---\nbody\n", encoding="utf-8")
            (td_p / "nv_lanes.json").write_text(json.dumps({"lanes": [{"name": "NV1", "active": True}]}), encoding="utf-8")
            bad_state = {
                "by_request_key": {
                    "NV1-01-b1": {"topic": "NV1-01", "kind": "branch_run", "status": "done", "budget_gpuh": 2.5, "actual_gpuh": "bad_str"},
                },
                "jobs": {},
            }
            cfg = {"repo": str(repo), "workdir": str(td_p), "topic_branch_budget_cap_gpuh": 3.0}
            with mock.patch.object(gbh, "QUEUE_DIR", td_p):
                ok, errs, _ = gbh.validate_contract(req_p, gbh.parse_request(req_p), {"from": "NV1"}, cfg, bad_state)
            self.assertFalse(ok)
            self.assertTrue(any("cumulative topic budget exceeded" in e for e in errs), errs)

            # _finish_local sanitizes non-numeric/negative/bool gpuh to None before _release_slot
            captured = []
            att = req_p.parent / "attempts" / "a1"
            att.mkdir(parents=True)
            job = {
                "request": str(req_p), "attempt_id": "a1", "status": "running", "worker_pid": 11,
                "recovery_generation": 0, "contract": {"id": "NV1-01-b2", "allow_write": False, "allow_gpu": False},
            }
            for bad_gpuh in ("not_a_num", -1.0, float("nan"), float("inf"), float("-inf"), True):
                captured.clear()
                with mock.patch.object(gbh, "_local_completion", return_value=(None, {"verdict": "OK", "gpuh": bad_gpuh}, None)), \
                     mock.patch.object(gbh, "_state", return_value={"jobs": {"m1": dict(job)}}), \
                     mock.patch.object(gbh, "_publish_reply", return_value="sha1"), \
                     mock.patch.object(gbh, "_release_slot", side_effect=lambda *a, **kw: captured.append(kw.get("actual_gpuh"))):
                    gbh._finish_local("m1", job, 0)
                self.assertEqual(captured, [None], f"_finish_local bad_gpuh={bad_gpuh!r}")

            # _finish ALSO sanitizes Inf / -Inf / NaN / negative / bool / non-numeric gpuh to None
            for bad_gpuh in ("not_a_num", -0.5, float("nan"), float("inf"), float("-inf"), True):
                captured.clear()
                with mock.patch.object(gbh, "config", return_value=cfg), \
                     mock.patch.object(gbh, "_valid_attempt_reply", return_value={"verdict": "OK", "gpuh": bad_gpuh}), \
                     mock.patch.object(gbh, "_state", return_value={"jobs": {"m1": dict(job)}}), \
                     mock.patch.object(gbh, "_publish_reply", return_value="sha1"), \
                     mock.patch.object(gbh, "_release_slot", side_effect=lambda *a, **kw: (captured.append(kw.get("actual_gpuh")), False)[1]):
                    gbh._finish("m1", 0)
                self.assertEqual(captured, [None], f"_finish bad_gpuh={bad_gpuh!r}")
            captured.clear()
            with mock.patch.object(gbh, "config", return_value=cfg), \
                 mock.patch.object(gbh, "_valid_attempt_reply", return_value={"verdict": "OK", "gpuh": 0.25}), \
                 mock.patch.object(gbh, "_state", return_value={"jobs": {"m1": dict(job)}}), \
                 mock.patch.object(gbh, "_publish_reply", return_value="sha1"), \
                 mock.patch.object(gbh, "_release_slot", side_effect=lambda *a, **kw: (captured.append(kw.get("actual_gpuh")), False)[1]):
                gbh._finish("m1", 0)
            self.assertEqual(captured, [0.25])

    def test_60_3_isolated_workdir_rejects_absolute_and_escape_paths(self):
        import gpt_bridge_host as gbh

        with tempfile.TemporaryDirectory() as td:
            td_root = Path(td).resolve()
            repo = td_root / "repo"
            outside = td_root / "outside_dir"
            repo.mkdir()
            outside.mkdir()
            for bad in (
                "/tmp/escape",
                "C:\\Windows\\System32",
                "C:x",
                "\\\\host\\share\\x",
                "a\\..\\..\\x",
                "../outside",
                "a/../../outside",
                ".git",
                ".git/x",
                "main",
                "origin/main",
                "",
            ):
                ok, _, _ = gbh._safe_isolated_workdir(repo, bad)
                self.assertFalse(ok, f"should reject {bad!r}")
            # Single-segment top-level path must be rejected when require_nested=True (would expose repo root as parent)
            self.assertFalse(gbh._safe_isolated_workdir(repo, "top_only", require_nested=True)[0])
            ok_good, resolved, _ = gbh._safe_isolated_workdir(repo, "gpt/NV1-01-w1", require_nested=True)
            self.assertTrue(ok_good)
            self.assertTrue(resolved.is_relative_to(repo))

            # Symlink inside repo pointing outside repo MUST be rejected
            link_path = repo / "gpt" / "escape_link"
            link_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.symlink(outside, link_path, target_is_directory=True)
            except OSError:
                # Windows without Developer Mode/SeCreateSymbolicLinkPrivilege: simulate resolved target outside repo
                real_resolve = Path.resolve
                with mock.patch.object(Path, "resolve", lambda p: outside if p.name == "escape_link" else real_resolve(p)):
                    self.assertFalse(gbh._safe_isolated_workdir(repo, "gpt/escape_link")[0])
            else:
                self.assertFalse(gbh._safe_isolated_workdir(repo, "gpt/escape_link")[0])

            # _build_codex_argv refuses absolute and single-segment isolated_workdir in workspace-write mode
            for bad_iso in (str(repo.parent / "abs_out"), "C:x", "\\\\host\\x", "single_seg"):
                contract = {
                    "id": "NV1-01-abs", "kind": "branch_run", "topic": "NV1-01",
                    "sandbox_mode": "workspace-write", "network_access": False, "allow_gpu": False,
                    "local_topic_dir": str(repo / "t"), "isolated_workdir": bad_iso,
                }
                with self.assertRaises(ValueError, msg=f"build_codex_argv must reject {bad_iso!r}"):
                    gbh.build_codex_argv({"codex": "codex", "repo": str(repo), "workdir": str(repo)},
                                         contract, {"model": "m", "effort": "high"},
                                         repo / "req.md", repo / "att", repo / "att" / "last.txt")

    def test_60_suggestions_mother_log_corrupt_and_readonly_retry_cas_and_harvest_atomic(self):
        import gpt_bridge_host as gbh

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td).resolve()
            # 1) _mother_log_telemetry safely handles truncated JSON line
            log_p = td_p / "m.log"
            log_p.write_text(
                "=== 2026-12-25 attempt 1 (att1) profile=astra_high_analysis model=gpt-6.3-astra effort=high sandbox=read-only ===\n"
                '{"type":"thread.started","thread_id":"broken_truncated\n',
                encoding="utf-8",
            )
            self.assertEqual(gbh._mother_log_telemetry(log_p, "att1"), {})

            # 2) _set_local_readonly_retry succeeds even when job['pid'] changed/cleared
            st = {
                "jobs": {"m1": {"attempt_id": "a1", "status": "running", "worker_pid": 55, "pid": 999, "recovery_generation": 0,
                                "contract": {"id": "NV1-01-r"}}},
                "by_request_key": {"NV1-01-r": {"primary_mail": "m1", "attempt_id": "a1", "status": "running"}},
            }
            prev = {"attempt_id": "a1", "status": "running", "worker_pid": 55, "pid": None, "recovery_generation": 0,
                    "contract": {"id": "NV1-01-r"}}
            with mock.patch.object(gbh, "_mutate", side_effect=lambda fn: fn(st)):
                self.assertTrue(gbh._set_local_readonly_retry("m1", prev, 1, "transient"))
            self.assertEqual(st["jobs"]["m1"]["status"], "local_retry")

            # 3) _verify_harvest_actual_cost_candidate sums prior attempts by attempt number (not position)
            #    AND reconcile_harvest_actual_cost does not mutate bridge state if queue row has conflicting actual_gpuh
            hpath = td_p / "harvest.json"
            hbytes = json.dumps({"request": "NV1-01-h1", "status": "failed", "wall_seconds": 60.0}).encode("utf-8")
            hpath.write_bytes(hbytes)
            hsha = hashlib.sha256(hbytes).hexdigest()
            qdata = {"tasks": [{
                "id": "T0100", "status": "done", "argv_task": "NV1-01-h1", "note": "NV1-01-h1",
                "argv": ["--local-json", str(hpath)], "result_sha256": hsha, "node": "4090-D",
                "reconcile_needed": False, "attempts": 2,
                "attempt_records": [{"attempt": 1, "wall_s": 120.0}, {"attempt": 2, "wall_s": 180.0}],
            }]}
            (td_p / "gpu_tasks.json").write_text(json.dumps(qdata), encoding="utf-8")
            bst = {
                "jobs": {"m1": {"status": "reconcile_needed", "attempt_id": "a1", "contract": {"id": "NV1-01-h1"}}},
                "by_request_key": {"NV1-01-h1": {"primary_mail": "m1", "status": "reconcile_needed", "attempt_id": "a1"}},
            }
            (td_p / gbh.STATE).write_text(json.dumps(bst), encoding="utf-8")
            with mock.patch.object(gbh, "QUEUE_DIR", td_p):
                _, _, proof = gbh._verify_harvest_actual_cost_candidate(bst, "NV1-01-h1", td_p, qdata)
                # Prior failed attempt (attempt=1, 120s) + verified final execution wall_seconds (60s) = 180s
                self.assertEqual(proof["billed_seconds"], 180.0)
                # Missing cpu_seconds falls back conservatively to billed_seconds (never silently 0.0)
                self.assertEqual(proof["cpu_seconds"], 180.0)
                self.assertEqual(proof["cpu_seconds_source"], "wall_clock_fallback")
                # Runner lost on attempt=2 (no attempt=2 record written): attempts=2, only attempt=1 (3600s) + wall_seconds=60s -> 3660s
                q_lost = {"tasks": [dict(qdata["tasks"][0], attempts=2, attempt_records=[{"attempt": 1, "wall_s": 3600.0}])]}
                _, _, proof_lost = gbh._verify_harvest_actual_cost_candidate(bst, "NV1-01-h1", td_p, q_lost)
                self.assertEqual(proof_lost["billed_seconds"], 3660.0)
                # Attempt=2 record with wall_s=0 must NOT drop attempt=1 (120s)
                q_zero_last = {"tasks": [dict(qdata["tasks"][0], attempts=2, attempt_records=[{"attempt": 1, "wall_s": 120.0}, {"attempt": 2, "wall_s": 0.0}])]}
                _, _, proof_zero_last = gbh._verify_harvest_actual_cost_candidate(bst, "NV1-01-h1", td_p, q_zero_last)
                self.assertEqual(proof_zero_last["billed_seconds"], 180.0)
                # Record missing `attempt` field is conservatively treated as non-final and summed (100s + 60s = 160s)
                q_no_att = {"tasks": [dict(qdata["tasks"][0], attempts=1, attempt_records=[{"wall_s": 100.0}])]}
                _, _, proof_no_att = gbh._verify_harvest_actual_cost_candidate(bst, "NV1-01-h1", td_p, q_no_att)
                self.assertEqual(proof_no_att["billed_seconds"], 160.0)
                # Single attempt (attempts=1, attempt=1) with long local queue-wait (4500s) trusts verified wall_seconds (60s)
                q_single = {"tasks": [dict(qdata["tasks"][0], attempts=1, attempt_records=[{"attempt": 1, "wall_s": 4500.0}])]}
                _, _, proof_single = gbh._verify_harvest_actual_cost_candidate(bst, "NV1-01-h1", td_p, q_single)
                self.assertEqual(proof_single["billed_seconds"], 60.0)
                # Inject queue-row sha mismatch inside _verify_harvest_actual_cost_candidate proof -> pre-validation aborts BEFORE bridge mutation
                bad_proof = dict(proof, tasks=[dict(proof["tasks"][0], harvest_sha256="0" * 64)])
                with mock.patch.object(gbh, "_verify_harvest_actual_cost_candidate", return_value=(bst["by_request_key"]["NV1-01-h1"], bst["jobs"]["m1"], bad_proof)):
                    with self.assertRaisesRegex(ValueError, "sha256 mismatch"):
                        gbh.reconcile_harvest_actual_cost("NV1-01-h1", td_p, apply=True)
                # Bridge state remains untouched (no split-brain)
                after = json.loads((td_p / gbh.STATE).read_text(encoding="utf-8"))
                self.assertEqual(after["by_request_key"]["NV1-01-h1"]["status"], "reconcile_needed")

    def test_59_1_corrupt_stall_samples_readonly_list_and_dedup_key(self):
        import auto_monitor_daemon as amd

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td).resolve()
            (td_p / gq.STALL_SAMPLES_FILE).write_text("{corrupt json", encoding="utf-8")
            run = [{"id": "T777", "lane": "NV1", "topic": "NV1-01", "node": "4090-D", "status": "running",
                    "vram_mib": 4000, "started_at": 100.0, "argv": ["--gpu", "0"]}]
            with mock.patch.object(gq, "QUEUE_DIR", td_p):
                # Corrupt samples file + bad telemetry string must NOT raise SystemExit or ValueError
                with mock.patch.object(gq, "_gpu_overview", return_value={"4090-D": {"ok": True, "gpus": {0: {"telemetry_ok": True, "util": "bad", "used": None}}}}):
                    self.assertEqual(gq._check_stalled_cpu_wait(run, 1000.0, dict(gq.DEFAULT_CONFIG)), [])
                # status_lines(..., check_stall=False) never calls _check_stalled_cpu_wait
                gq._atomic_write(td_p / gq.STORE, {"next": 2, "tasks": run})
                with mock.patch.object(gq, "_check_stalled_cpu_wait", side_effect=AssertionError("must skip on check_stall=False")):
                    gq.status_lines(gq.load(), check_stall=False)
            # Monitor alert dedup key ignores fluctuating run/util/used/idle_span
            a1 = "GPUQ_TASK_STALLED_CPU_WAIT T777 NV1/NV1-01 @4090-D:gpu0 run=12m util=0% used=200MiB idle_span=5m (hint)"
            a2 = "GPUQ_TASK_STALLED_CPU_WAIT T777 NV1/NV1-01 @4090-D:gpu0 run=48m util=1% used=205MiB idle_span=41m (hint)"
            self.assertEqual(amd._parse_alert_keys(a1), amd._parse_alert_keys(a2))

    def test_59_2_l40s_auto_rewrite_before_gpu_check_and_explicit_lock_respected(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td).resolve()
            with mock.patch.object(gq, "QUEUE_DIR", td_p), \
                 mock.patch.dict(os.environ, {"AUTO_RESEARCH_MODE": "explore"}):
                rc = gq.main([
                    "submit", "--lane", "NV1", "--topic", "NV1-01", "--node", "l40s-1", "--no-check", "--",
                    "--dir", "experiments/d", "--script", "s.py", "--task", "t1", "--remote-json", "o.json", "--gpu", "1",
                ])
                self.assertEqual(rc, 2)
            # _Pool.pick respects explicit node_pref="l40s-1" (e.g. after `move --node l40s-1`) without silent fallback
            cfg = dict(gq.DEFAULT_CONFIG, order=["l40s-1", "4090-D"])
            with mock.patch.object(gq, "_gpu_overview", return_value={"4090-D": {"ok": True, "state": "online", "telemetry_ok": True, "util": 0.0, "used": 100.0, "free": 20000.0, "active": []}}):
                pool = gq._Pool({"tasks": []}, cfg)
                with mock.patch.object(pool, "check_candidate", side_effect=lambda n, t, explicit=False: n == "4090-D"):
                    picked = pool.pick({"id": "T1", "node_pref": "l40s-1", "override": "", "same_node_as": ""}, {"tasks": []})
                    self.assertIsNone(picked)

    def test_59_3_p_accept_utf8_chunk_limit_and_noncompliant_report_guard(self):
        import asyncio as _asyncio
        import p_accept_subagent_runner as par

        cjk_txt = ("中文测试句子带换行\n" * 600) + ("😀" * 1000)
        parts = par.chunk_prompt_text(cjk_txt, max_bytes=1024)
        self.assertEqual("".join(parts), cjk_txt)
        for p in parts:
            self.assertLessEqual(len(p.encode("utf-8")), 1024)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td).resolve()
            out_dir = td_p / "out_nc"
            out_dir.mkdir()
            (out_dir / "p_accept_icml2027_zh.md").write_text("# Old Report\n", encoding="utf-8")
            (out_dir / "p_accept_icml2027_zh.json").write_text(json.dumps({"protocol_audit": {"compliant": False}}), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "protocol compliance"):
                _asyncio.run(par.execute_resumable_workflow(
                    {"repo_root": str(td_p), "target": "experiments/demo", "auth": "D@a",
                     "venue": "ICML", "year": 2027, "k": 10, "permutations": 3, "track": "main",
                     "lang": "zh", "out_dir": str(out_dir)},
                    agent=mock.AsyncMock(), parallel=mock.AsyncMock(),
                ))

    def test_56_b2_hf_transfer_failure_falls_back_to_direct_upload(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td).resolve()
            big = td_p / "weights.pt"
            big.write_bytes(b"W" * 16)
            sha = hashlib.sha256(b"W" * 16).hexdigest()

            # 1) SSH fallback to scp
            scp_calls = []
            def fake_ssh_run(cmd, **kw):
                if cmd[0] == "scp":
                    scp_calls.append(cmd)
                    return mock.Mock(returncode=0, stdout="", stderr="")
                cmd_s = " ".join(cmd)
                if "sha256sum" in cmd_s and "weights.pt" in cmd_s:
                    return mock.Mock(returncode=0, stdout=f"{sha}  /tmp/r/weights.pt\n", stderr="")
                return mock.Mock(returncode=0, stdout="", stderr="")

            with mock.patch.object(rre, "SSH_LARGE_FILE_BYTES", 8), \
                 mock.patch.object(rre, "_hf_transfer_enabled", return_value=True), \
                 mock.patch.object(rre, "_ensure_hf_large_blobs", side_effect=RuntimeError("HF 503")), \
                 mock.patch.object(rre.subprocess, "run", side_effect=fake_ssh_run):
                rre._upload_ssh_assets(["ssh", "4090-D"], "4090-D", "/tmp/r", [big], {"weights.pt": sha})
            self.assertEqual(len(scp_calls), 1)

            # 2) L40S fallback to queue.upload_file
            uploaded_l40 = []
            fake_queue = mock.Mock()
            fake_queue.upload_file = mock.Mock(side_effect=lambda s, d: uploaded_l40.append((s.name, d)))
            fake_queue.run_remote = mock.Mock(return_value="Queued p1_t1 ")
            fake_watcher = mock.Mock()
            fake_watcher.alloc_l40s_slot = mock.Mock(return_value={"job_id": "p1_t1", "priority": 100})
            args_l40 = argparse.Namespace(task="t1", gpu="0", vram_mib=4096, share_ok=False, l40s_resource="auto",
                                          remote_timeout=0, remote_cpu_limit=0, max_wait=600, allow_unregistered=True)
            state_l40 = {"node": "l40s-1", "rdir": "/workspace/auto_queue/jobs/a", "attempt": "a" * 32,
                         "task": "t1", "request": "r", "pid": None, "job": None}
            with mock.patch.object(rre, "SSH_LARGE_FILE_BYTES", 8), \
                 mock.patch.object(rre, "_hf_transfer_enabled", return_value=True), \
                 mock.patch.object(rre, "_ensure_hf_large_blobs", side_effect=RuntimeError("HF down")), \
                 mock.patch.dict(sys.modules, {"l40s_exec": fake_queue, "wait_job_done": fake_watcher}), \
                 mock.patch.object(rre, "_reserve"):
                rre._launch(args_l40, state_l40, td_p / "l40.pending", [big], "python3 run.py")
            self.assertEqual(uploaded_l40, [("weights.pt", "/workspace/auto_queue/jobs/a/weights.pt")])

            # 3) Colab fallback to sync.cmd_upload
            uploaded_cb = []
            fake_sync = mock.Mock()
            fake_sync.cmd_upload = mock.Mock(side_effect=lambda ns: (uploaded_cb.append(ns.local_path.name), 0)[1])
            fake_sync.run_cell0 = mock.Mock(return_value="REMOTE_PID=12345\n")
            state_cb = {"node": "colab", "rdir": "/tmp/cb/a", "attempt": "b" * 32,
                        "task": "t2", "request": "r", "pid": None, "job": None}
            with mock.patch.object(rre, "SSH_LARGE_FILE_BYTES", 8), \
                 mock.patch.object(rre, "_hf_transfer_enabled", return_value=True), \
                 mock.patch.object(rre, "_ensure_hf_large_blobs", side_effect=RuntimeError("HF down")), \
                 mock.patch.dict(sys.modules, {"colab_sync": fake_sync, "wait_job_done": fake_watcher}), \
                 mock.patch.object(rre, "_reserve"), \
                 mock.patch.object(rre, "_gpu_manager_call", return_value=(True, "", "")):
                rre._launch(args_l40, state_cb, td_p / "cb.pending", [big], "python3 run.py")
            self.assertEqual(uploaded_cb, ["weights.pt"])

    def test_review_outbox_follows_redirected_review_queue_file(self):
        import wait_job_done as wjd

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td).resolve()
            fake_state = td_p / "prod_state"
            iso_dir = td_p / "iso_test"
            fake_state.mkdir()
            iso_dir.mkdir()
            with mock.patch.object(wjd, "STATE_DIR", fake_state), \
                 mock.patch.object(wjd, "REVIEW_QUEUE_FILE", iso_dir / "review_queue.json"):
                self.assertEqual(wjd.manage_review_queue("enqueue", "NV9-01", "auditor", version="v1"), 0)
                self.assertEqual(wjd.manage_review_queue("resolve", "NV9-01", "auditor", version="v1", verdict="PASS"), 0)
            self.assertTrue((iso_dir / "review_outbox.json").is_file())
            self.assertFalse((fake_state / "review_outbox.json").exists())

    def test_controller_v14_code_and_runtime_dir_decoupling(self):
        import gpt_bridge_host as gbh

        self.assertEqual(gbh.GENERAL_CONTROLLER_DIR, Path("scripts", "controller_v14"))
        self.assertEqual(gbh.GENERAL_RUNTIME_DIR, Path("_scratch", "codex_a2r_physics_20261218", "controller_v14"))
        self.assertNotEqual(gbh.GENERAL_CONTROLLER_DIR, gbh.GENERAL_RUNTIME_DIR)
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td).resolve()
            # Prefers tracked scripts/controller_v14 when present
            tracked = repo / gbh.GENERAL_CONTROLLER_DIR
            tracked.mkdir(parents=True)
            (tracked / "general_local.py").write_text("# tracked\n", encoding="utf-8")
            self.assertEqual(gbh._controller_code_dir(repo), tracked)
            # Falls back to legacy runtime dir only if tracked code dir lacks general_local.py
            (tracked / "general_local.py").unlink()
            legacy = repo / gbh.GENERAL_RUNTIME_DIR
            legacy.mkdir(parents=True)
            (legacy / "general_local.py").write_text("# legacy\n", encoding="utf-8")
            self.assertEqual(gbh._controller_code_dir(repo), legacy)


if __name__ == "__main__":
    unittest.main()
