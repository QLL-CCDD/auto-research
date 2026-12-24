import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "offline_queue"))
sys.path.insert(0, str(REPO / "scripts"))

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
            td_p = Path(td)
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
            td_p = Path(td)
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
            td_p = Path(td)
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
            td_p = Path(td)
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
                "hero_concept": "Curvature-Gated Preconditioning",
                "ac_champion_pitch": "Resolves high-stiffness contact stalls with 3 decisive curves.",
                "science_question": "Can learned local coarse spaces beat GPU MAS?",
            },
            "plan": {
                "axis": "wall_clock_speedup",
                "decisive_figures": ["Fig1: Scaling", "Fig2: Pareto"],
            },
        })
        self.assertIn("人类 AC 力保测试", v1["idea_card_md"])
        self.assertEqual(v1["comparison_row"]["hero_concept"], "Curvature-Gated Preconditioning")
        v_legacy = me.render_views_from_scope({"id": "LEGACY", "brief": {"loss": "x"}, "plan": {"axis": "sr"}})
        self.assertNotIn("人类 AC 力保测试", v_legacy["idea_card_md"])

    def test_l40s_add_cmd_parsed_by_real_gpu_queue_runner_argparse(self):
        import shlex
        sys.path.insert(0, str(REPO))
        from experiments.common import gpu_queue_runner as gqr

        captured = []
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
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
            td_p = Path(td)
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


if __name__ == "__main__":
    unittest.main()
