"""Offline transport replay. Only a fixture-copying Python process runs locally."""
import contextlib
import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

MANAGER_OK = (True, '{"ok":true,"record":{"id":"rec-test"}}', "")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/offline_queue"))
import colab_exec
import colab_sync as sync
import l40s_exec
import run_remote_experiment as runner
import wait_job_done as watcher

P81 = ROOT / "experiments/vlarl01_cikl_semantic/results/p81_frontier03_vlarl_cf.json"
P83 = ROOT / "experiments/w201_asym_cam_kv/results/p83_w201_asym_cam_kv.json"


def execute(code, timeout_s=60):
    with contextlib.redirect_stdout(io.StringIO()) as output:
        exec(code, {})
    return output.getvalue().strip()


class Bridge(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.output = self.root / "result.json"
        self.pending = self.root / "result.json.pending"
        self.output.write_bytes(b'{"old":1}')
        self.src = self.root / "copy.py"
        self.src.write_text("import shutil, sys\nshutil.copyfile('sample.dat', sys.argv[1])\n")
        self.sample = self.root / "sample.dat"
        self.sample.write_bytes(P81.read_bytes())
        self.manager = stack.enter_context(patch.object(runner, "_gpu_manager_call", return_value=MANAGER_OK))
        self.real_preflight = runner._run_preflight_strict
        self.preflight = stack.enter_context(patch.object(runner, "_run_preflight_strict"))
        stack.enter_context(patch.dict(os.environ, AUTO_RESEARCH_MODE="explore"))
        stack.enter_context(patch.object(watcher, "COLAB_ACTIVE_JOB_FILE", self.root / "active"))
        stack.enter_context(patch.dict(runner.NODE_PYTHON, colab=sys.executable))

    def dispatch(self, node="colab", *extra):
        argv = ["bridge", "--dir", str(self.root), "--script", str(self.src), "--node", node,
                "--task", "test", "--remote-dir", self.root.as_posix() if os.name != "nt" else "/tmp/test", "--remote-json", "result.json",
                "--script-args", "{out}", "--local-json", str(self.output),
                "--extra-upload", str(self.sample), "--require-key", "comparison", *extra]
        with (patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()) as out,
              contextlib.redirect_stderr(io.StringIO()) as err):
            rc = runner.main()
        if "--dry-run" in extra:
            return rc, json.loads(out.getvalue())
        if rc:
            self.assertNotIn("HARVESTED", out.getvalue())
            self.assertEqual(self.output.read_bytes(), b'{"old":1}')
        else:
            self.assertIn("HARVESTED", out.getvalue())
        return rc, err.getvalue()

    def replay(self):
        # Execute the generated upload, launch, watcher and pull code in an isolated directory.
        def cell(code, timeout_s=60):
            env = {}
            with contextlib.redirect_stdout(io.StringIO()) as out:
                exec(code, env)
                if "_p" in env and hasattr(env["_p"], "wait"):
                    env["_p"].wait(timeout=10)
            return out.getvalue().strip()

        with (patch.object(sync, "run_cell0", side_effect=cell),
              patch.object(watcher, "_colab_safe_probe", side_effect=lambda code, **kw: (True, execute(code)))):
            return self.dispatch("colab", "--max-wait", "3")

    @unittest.skipIf(os.name == "nt", "local stand-in for remote bash")
    def test_real_p81_negative_result_round_trip(self):
        self.assertEqual(self.replay(), (0, ""))
        self.assertEqual(self.output.read_bytes(), P81.read_bytes())
        self.assertIn(b"STOP_FALSIFIED", self.output.read_bytes())
        self.assertIn("completed", self.manager.call_args.args[0])

    @unittest.skipIf(os.name == "nt", "local stand-in for remote bash")
    def test_p83_interrupted_snapshot_is_not_a_complete_comparison(self):
        self.sample.write_bytes(P83.read_bytes())
        self.assertIn("missing final field", self.replay()[1])

    @unittest.skipIf(os.name == "nt", "local stand-in for remote bash")
    def test_nonzero_after_json_and_invalid_json(self):
        self.sample.write_bytes(b'{"comparison":')
        self.assertNotEqual(self.replay()[0], 0)
        self.sample.write_bytes(P81.read_bytes())
        self.src.write_text(self.src.read_text() + "sys.exit(7)\n")
        self.assertIn("exit=7", self.replay()[1])
        self.assertEqual(len(list(self.root.glob("*/.done"))), 2)

    @unittest.skipIf(os.name == "nt", "local stand-in for remote bash")
    def test_flat_and_package_share_verified_module(self):
        # A dependency-free common module exercises both imports without NumPy.
        repo = self.root / "repo"
        common = repo / "experiments/common"
        common.mkdir(parents=True)
        (common / "tier1_harness.py").write_text("VALUE = 42")
        (common / "stage0_3d_runners.py").write_text("from experiments.common.tier1_harness import VALUE")
        self.src.write_text(
            "import os, stage0_3d_runners as flat\n"
            "from experiments.common import stage0_3d_runners as pkg\n"
            "assert pkg.VALUE == flat.VALUE == 42\n"
            "assert os.path.samefile(pkg.__file__, flat.__file__)\n" + self.src.read_text())
        with patch.object(runner, "REPO_ROOT", repo), patch.dict(os.environ, PYTHONPATH=""):
            self.assertEqual(self.replay(), (0, ""))

    def test_timeout_resume_and_late_receipt(self):
        def complete(pid, marker, log, receipt, *args, **kwargs):
            self.assertEqual((pid, Path(marker).parent.name), (42, state["attempt"]))
            digest = hashlib.sha256(P81.read_bytes()).hexdigest()
            Path(receipt).write_text(json.dumps([state["attempt"], 0, digest]))
            return 0

        def pull(args):
            args.local_path.write_bytes(P81.read_bytes())
            return 0

        with (patch.object(sync, "cmd_upload", return_value=0) as upload,
              patch.object(sync, "run_cell0", return_value="REMOTE_PID=42") as launch,
              patch.object(watcher, "wait_colab_job", return_value=3) as wait,
              patch.object(runner, "_select_auto_node", return_value="colab") as select,
              patch.object(sync, "cmd_pull", side_effect=pull) as download):
            self.assertEqual(self.dispatch("auto")[0], 3)
            state = json.loads(self.pending.read_text())
            self.assertEqual((state["pid"], state["node"]), (42, "colab"))
            upload.reset_mock()
            self.assertEqual(self.dispatch("auto")[0], 3)
            self.assertEqual([c.args[0][0] for c in self.manager.call_args_list], ["start", "update"])
            self.assertEqual(state["manager_id"], "rec-test")
            self.assertEqual(self.manager.call_args.args[0][1:5], ["--id", "rec-test", "--pid", "42"])
            download.assert_not_called()
            self.assertEqual(self.dispatch("4090-A")[0], 2)
            self.sample.write_bytes(b"changed")
            self.assertEqual(self.dispatch()[0], 2)
            self.sample.write_bytes(P81.read_bytes())
            wait.side_effect = complete
            self.assertEqual(self.dispatch("auto", "--max-wait", "60")[0], 0)
            self.assertEqual(self.output.read_bytes(), P81.read_bytes())
            self.assertFalse(self.pending.exists())
            self.assertEqual([c.args[0][0] for c in self.manager.call_args_list], ["start", "update", "finish"])
            self.assertEqual(self.manager.call_args.args[0][1:3], ["--id", "rec-test"])
            select.assert_called_once()
            launch.assert_called_once()
            upload.assert_not_called()

    def test_launch_ack_lost_waits_for_same_marker(self):
        with (patch.object(sync, "cmd_upload", return_value=0),
              patch.object(sync, "run_cell0", side_effect=TimeoutError) as launch,
              patch.object(watcher, "wait_colab_job", return_value=3) as wait):
            self.assertEqual(self.dispatch()[0], 1)
            state = json.loads(self.pending.read_text())
            self.assertIsNone(state["pid"])
            self.assertEqual(self.dispatch()[0], 3)
            self.assertEqual(wait.call_args.args[:2], (None, state["rdir"] + "/.done"))
            launch.assert_called_once()
            self.assertEqual(self.manager.call_count, 1)
            self.assertTrue(self.pending.exists())

    def test_resume_only_never_launches_after_lost_or_replaced_reservation(self):
        with patch.object(runner, "_launch") as launch:
            self.assertEqual(self.dispatch("4090-A", "--resume-attempt", "a" * 32)[0], 2)
            self.pending.write_text(json.dumps(dict(attempt="b" * 32, pid=42, job=None, task="test",
                                                    request="r", node="4090-A", rdir="/tmp/test")))
            self.assertEqual(self.dispatch("4090-A", "--resume-attempt", "a" * 32)[0], 2)
            launch.assert_not_called()
            self.manager.assert_not_called()

    def test_ssh_lost_ack_preserves_the_reservation(self):
        with (patch.object(runner, "_upload_ssh_assets") as up,
              patch.object(runner.subprocess, "run", side_effect=TimeoutError()) as run,
              patch.object(watcher, "wait_ssh_job", return_value=3) as wait):
            self.assertEqual(self.dispatch("4090-D")[0], 1)
            state = json.loads(self.pending.read_text())
            self.assertEqual(state["registration_state"], "uncertain")
            self.assertEqual(self.dispatch("4090-D", "--resume-attempt", state["attempt"])[0], 3)
            self.assertEqual(up.call_count, 1)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(wait.call_args.args[:3], ("4090-D", None, state["rdir"] + "/.done"))
            self.manager.assert_called_once()

    def test_queue_ack_lost_reuses_job(self):
        with (patch.object(l40s_exec, "upload_file"),
              patch.object(l40s_exec, "run_remote", return_value="") as add,
              patch.object(watcher, "alloc_l40s_slot", return_value=dict(job_id="p7_test", priority=7)) as alloc,
              patch.object(watcher, "wait_l40s_job", return_value=2) as wait):
            self.assertIn("REMOTE_JOB_PENDING", self.dispatch("l40s-1")[1])
            self.assertEqual(self.dispatch("l40s-1")[0], 2)
            self.assertEqual(wait.call_args.args[0], "p7_test")
            alloc.assert_called_once()
            add.assert_called_once()
            self.assertEqual(self.manager.call_count, 1)
            self.assertTrue(self.pending.exists())

    def test_concurrent_reconcile_refused(self):
        def wait(*args, **kwargs):
            self.assertEqual(self.dispatch()[0], 2)
            return 3

        with (patch.object(sync, "cmd_upload", return_value=0),
              patch.object(sync, "run_cell0", return_value="REMOTE_PID=42") as launch,
              patch.object(watcher, "wait_colab_job", side_effect=wait) as watcher_call):
            self.assertEqual(self.dispatch()[0], 3)
            launch.assert_called_once()
            watcher_call.assert_called_once()

    def test_wrong_receipt_and_corrupt_pull(self):
        def wait(pid, marker, log, local, *args, **kwargs):
            attempt = Path(marker).parent.name
            Path(local).write_text(json.dumps([attempt if correct else "old", 0, "bad"]))
            return 0

        def pull(args):
            args.local_path.write_bytes(P81.read_bytes())
            return 0

        with (patch.object(sync, "cmd_upload", return_value=0),
              patch.object(sync, "run_cell0", return_value="REMOTE_PID=42"),
              patch.object(watcher, "wait_colab_job", side_effect=wait),
              patch.object(sync, "cmd_pull", side_effect=pull) as download):
            correct = False
            self.assertIn("receipt", self.dispatch()[1])
            download.assert_not_called()
            correct = True
            self.assertIn("digest mismatch", self.dispatch()[1])

    def test_bad_upload_never_launches(self):
        with patch.object(sync, "run_cell0", return_value="OSError: upload failed") as cell:
            self.assertEqual(self.dispatch()[0], 1)
            self.assertEqual(cell.call_count, 2)  # 1 initial upload + 1 pre-launch retry, never launches
            self.assertFalse(self.pending.exists())
            self.manager.assert_not_called()

    def test_empty_and_multiframe_integrity(self):
        dest = self.root / "remote"
        for raw in (b"", P81.read_bytes()):
            self.sample.write_bytes(raw)
            args = NS(local_path=self.sample, remote_path=dest)
            with patch.object(sync, "run_cell0", side_effect=execute):
                self.assertEqual(sync.cmd_upload(args), 0)
                self.assertEqual(dest.read_bytes(), raw)
                self.assertEqual(sync.cmd_pull(NS(local_path=self.output, remote_path=dest)), 0)
                self.assertEqual(self.output.read_bytes(), raw)
        with patch.object(sync, "run_cell0", side_effect=lambda code, **kw: execute(code)[:-2]):
            self.assertNotEqual(sync.cmd_upload(args), 0)
            self.assertEqual(dest.read_bytes(), P81.read_bytes())

    def test_probe_module_and_busy_cell(self):
        page = Mock()
        target = dict(type="page", url="https://colab.research.google.com", webSocketDebuggerUrl="mock")
        client = NS(CDPPage=Mock(return_value=page), list_targets=lambda *a: [target])
        with patch.dict(sys.modules, cdp_client=client), patch.object(colab_exec.time, "sleep"):
            page.evaluate.side_effect = [{"state": "connected"}, "OK", 0, "ACK"]
            self.assertEqual(watcher._colab_safe_probe("print('ACK')"), (True, "ACK"))
            page.evaluate.side_effect = [{"state": "connected"}, "CELL_IN_USE"]
            self.assertFalse(watcher._colab_safe_probe("never")[0])
            js = page.evaluate.call_args.args[0]
            self.assertLess(js.index("CELL_IN_USE"), js.index("clearOutputs"))
            page.evaluate.side_effect = [{"state": "disconnected"}]
            self.assertFalse(watcher._colab_safe_probe("never")[0])
            client.list_targets = lambda *a: []
            self.assertFalse(watcher._colab_safe_probe("never")[0])

    def test_plan_and_preflight_before_transport(self):
        rc, plan = self.dispatch("4090-D", "--dry-run")
        self.assertEqual((rc, plan["preflight"]), (0, "PASS_STRICT"))
        self.assertIn("taskset -c 0-11,14-31", plan["remote_cmd"])
        with self.assertRaises(SystemExit):
            self.dispatch("4090_youxian1", "--dry-run")
        self.preflight.side_effect = RuntimeError("blocked")
        with self.assertRaisesRegex(RuntimeError, "blocked"):
            self.dispatch()
        self.manager.assert_not_called()

    def test_first_probe_does_not_require_invented_results(self):
        self.preflight.side_effect = self.real_preflight
        with self.assertRaisesRegex(RuntimeError, "G18"):
            self.dispatch("colab", "--stage", "probe", "--dry-run")
        novelty = dict(stage="gateA", date=str(datetime.date.today()), openreview_attribution_clean=True,
                       searchers=[dict(id=i, queries=list(range(5))) for i in ("A", "B")])
        (self.root / "novelty_audit_log.json").write_text(json.dumps(novelty))
        self.assertEqual(self.dispatch("colab", "--stage", "probe", "--dry-run")[1]["stage"], "probe")
        with self.assertRaisesRegex(RuntimeError, "G24"):
            self.dispatch("colab", "--dry-run")
        (self.root / "audit_manifest.json").write_text("{")
        with self.assertRaisesRegex(RuntimeError, "PREFLIGHT_BLOCKED"):
            self.dispatch("colab", "--stage", "probe", "--dry-run")
        self.manager.assert_not_called()

    def test_checkpoint_while_alive(self):
        statuses = []
        def probe(code, **kwargs):
            self.assertIn("os.kill(int(pid), 0)", code)
            if os.name == "nt":
                # probe_script runs on Linux Colab (POSIX sig 0); on Windows 0 is CTRL_C_EVENT.
                code = code.replace(
                    "os.kill(int(pid), 0)",
                    f"0 if int(pid) == {os.getpid()} else (_ for _ in ()).throw(OSError())",
                )
            payload = execute(code)
            if "__COLAB_PROBE_BEGIN__" in payload:
                raw_json = payload.split("__COLAB_PROBE_BEGIN__", 1)[1].split("__COLAB_PROBE_END__", 1)[0]
                statuses.append(json.loads(raw_json)["finished"])
            elif "__COLAB_PROBE__" in payload:
                statuses.append(json.loads(payload.split("__COLAB_PROBE__")[1])["finished"])
            return True, payload
        with (patch.object(watcher, "_colab_safe_probe", side_effect=probe) as call,
              patch.object(watcher.time, "monotonic", side_effect=[0, 1, 1, 10]),
              patch.object(watcher.time, "sleep")):
            self.assertEqual(watcher.wait_colab_job(os.getpid(), str(self.output), None, None, None, 1, 30, 5), 3)
            self.assertEqual(call.call_count, 1)
            self.assertEqual(statuses, [False])

    def test_ssh_timeout(self):
        proc = NS(stdout="REMOTE_PID=42")
        with (patch.object(runner, "_upload_ssh_assets") as up,
              patch.object(runner.subprocess, "run", return_value=proc) as run,
              patch.object(watcher, "wait_ssh_job", return_value=3)):
            self.assertEqual(self.dispatch("4090-A")[0], 3)
            self.assertEqual(self.dispatch("4090-A")[0], 3)
            self.assertEqual(json.loads(self.pending.read_text())["pid"], 42)
            self.assertEqual(up.call_count, 1)
            self.assertEqual(run.call_count, 1)

    def test_failed_queue_job(self):
        with (patch.object(l40s_exec, "upload_file"), patch.object(l40s_exec, "run_remote", return_value="Queued j ") as add,
              patch.object(watcher, "alloc_l40s_slot", return_value=dict(job_id="j", priority=3)),
              patch.object(watcher, "wait_l40s_job", side_effect=[3, 0]) as wait,
              patch.object(l40s_exec, "download_file", side_effect=RuntimeError("missing receipt"))):
            self.assertEqual(self.dispatch("l40s-1")[0], 3)
            self.assertEqual(json.loads(self.pending.read_text())["job"], "j")
            self.assertIn("missing receipt", self.dispatch("l40s-1")[1])
            self.assertEqual([c.args[0] for c in wait.call_args_list], ["j", "j"])
            add.assert_called_once()
            self.assertTrue(add.call_args.args[0].startswith("env AUTO_RESEARCH_MODE=explore "))
            self.assertTrue(self.pending.exists())

    def test_read_only_and_duplicate_target(self):
        with patch.dict(os.environ, AUTO_RESEARCH_MODE="review"), self.assertRaises(SystemExit):
            self.dispatch()
        self.preflight.assert_not_called()
        self.output.with_name("result.json.pending").touch()
        self.assertEqual(self.dispatch()[0], 2)
        self.manager.assert_not_called()

    def test_l40s_direct_ssh_first_and_jump_fallback_aggregates_errors(self):
        # 1) l40s_exec: direct paramiko succeeds without invoking ssh jump subprocess
        with (patch.object(l40s_exec, "_run_remote_direct", return_value="DIRECT_OK\n") as direct,
              patch.object(l40s_exec.subprocess, "run") as jump_run):
            self.assertEqual(l40s_exec.run_remote("echo hi"), "DIRECT_OK\n")
            direct.assert_called_once()
            jump_run.assert_not_called()

        # 2) l40s_exec: direct failure falls back to jumps; all failures aggregated (not masked by last jump)
        fail_proc = NS(returncode=255, stdout="", stderr="ssh: connect timed out")
        with (patch.object(l40s_exec, "_load_l40s_pw", return_value="pw"),
              patch.object(l40s_exec, "_run_remote_direct", side_effect=OSError("direct reset")),
              patch.object(l40s_exec.subprocess, "run", return_value=fail_proc) as jump_run):
            with self.assertRaises(RuntimeError) as ctx:
                l40s_exec.run_remote("echo hi")
            msg = str(ctx.exception)
            self.assertIn("[direct]", msg)
            self.assertIn("[4090-A", msg)
            self.assertIn("[4090-D", msg)
            self.assertIn("[4090-C", msg)
            self.assertIn("ConnectTimeout=20", jump_run.call_args_list[0].args[0])

        # 3) l40s_exec upload/download prefer direct SFTP; ENOENT does not trigger jump fallback
        src_f = self.root / "payload.txt"
        src_f.write_text("hello", encoding="utf-8")
        dst_f = self.root / "pulled.txt"
        with (patch.object(l40s_exec, "_upload_file_direct", return_value="UPLOADED ok") as up_d,
              patch.object(l40s_exec, "run_remote") as rr):
            self.assertEqual(l40s_exec.upload_file(src_f, "/tmp/p.txt"), "UPLOADED ok")
            up_d.assert_called_once()
            rr.assert_not_called()
        with (patch.object(l40s_exec, "_download_file_direct", side_effect=FileNotFoundError("no such file")),
              patch.object(l40s_exec, "run_remote") as rr):
            with self.assertRaises(FileNotFoundError):
                l40s_exec.download_file("/tmp/missing.txt", dst_f)
            rr.assert_not_called()

        # 4) wait_job_done._exec_l40s: direct first, jump fallback with ConnectTimeout=20 and full error list
        with (patch.object(watcher, "_exec_l40s_direct", return_value="Daemon PID: 9\n(queue empty)\n") as w_dir,
              patch.object(watcher.subprocess, "run") as w_jump):
            self.assertIn("Daemon PID: 9", watcher._exec_l40s("status"))
            w_dir.assert_called_once()
            w_jump.assert_not_called()
        with (patch.object(watcher, "_load_l40s_pw", return_value="pw"),
              patch.object(watcher, "_exec_l40s_direct", side_effect=TimeoutError("direct timeout")),
              patch.object(watcher.subprocess, "run", return_value=fail_proc) as w_jump):
            with self.assertRaises(RuntimeError) as ctx:
                watcher._exec_l40s("status")
            msg = str(ctx.exception)
            self.assertIn("[direct]", msg)
            self.assertIn("[4090-A", msg)
            self.assertIn("[4090-D", msg)
            self.assertIn("[4090-C", msg)
            self.assertIn("ConnectTimeout=20", w_jump.call_args_list[0].args[0])

    def test_l40s_no_jump_fallback_after_dispatch_and_nonzero_exit(self):
        # 1) Post-dispatch receipt loss MUST NOT fall back to jump hosts (prevents double queue add)
        with (patch.object(l40s_exec, "_run_remote_direct",
                           side_effect=l40s_exec.CommandDispatchedError("lost receipt")),
              patch.object(l40s_exec.subprocess, "run") as jump_run):
            with self.assertRaises(l40s_exec.CommandDispatchedError):
                l40s_exec.run_remote("gpu_queue_runner.py add ...")
            jump_run.assert_not_called()

        # 2) Direct non-zero remote exit code raises RemoteCommandError and MUST NOT fall back to jump
        with (patch.object(l40s_exec, "_run_remote_direct",
                           side_effect=l40s_exec.RemoteCommandError(7, "out", "boom")),
              patch.object(l40s_exec.subprocess, "run") as jump_run):
            with self.assertRaises(l40s_exec.RemoteCommandError) as ctx:
                l40s_exec.run_remote("false")
            self.assertEqual(ctx.exception.returncode, 7)
            jump_run.assert_not_called()

        # 3) Jump fallback preserves remote non-zero exit code via marker and stops without trying next jump
        rc_proc = NS(returncode=0, stdout="partial\n__L40S_EXIT_CODE__=3\n", stderr="err")
        with (patch.object(l40s_exec, "_load_l40s_pw", return_value="pw"),
              patch.object(l40s_exec, "_run_remote_direct", side_effect=OSError("connect refused")),
              patch.object(l40s_exec.subprocess, "run", return_value=rc_proc) as jump_run):
            with self.assertRaises(l40s_exec.RemoteCommandError) as ctx:
                l40s_exec.run_remote("false")
            self.assertEqual(ctx.exception.returncode, 3)
            self.assertEqual(jump_run.call_count, 1)

        # 4) wait_job_done._exec_l40s does not mask remote non-zero exit via jump retries
        with (patch.object(watcher, "_exec_l40s_direct",
                           side_effect=watcher._L40SRemoteExitError("direct remote rc=2")),
              patch.object(watcher.subprocess, "run") as w_jump):
            with self.assertRaises(watcher._L40SRemoteExitError):
                watcher._exec_l40s("status")
            w_jump.assert_not_called()

        # 5) Direct _exec_channel_output marks dispatched BEFORE exec_command (mid-exec drop -> CommandDispatchedError)
        fake_chan = Mock()
        fake_chan.exec_command.side_effect = RuntimeError("SSHException during exec reply")
        fake_transport = Mock(is_active=Mock(return_value=True), open_session=Mock(return_value=fake_chan))
        fake_cli = Mock(get_transport=Mock(return_value=fake_transport))
        with (patch.object(l40s_exec, "_connect_direct", return_value=fake_cli),
              patch.object(l40s_exec.subprocess, "run") as jump_run):
            with self.assertRaises(l40s_exec.CommandDispatchedError):
                l40s_exec.run_remote("gpu_queue_runner.py add ...")
            jump_run.assert_not_called()

        # 6) Jump path: SENT without EXIT marker (rc=0) MUST NOT replay on next jump
        sent_no_exit = NS(returncode=0, stdout="__L40S_SENT__\npartial output", stderr="")
        with (patch.object(l40s_exec, "_load_l40s_pw", return_value="pw"),
              patch.object(l40s_exec, "_run_remote_direct", side_effect=OSError("direct down")),
              patch.object(l40s_exec.subprocess, "run", return_value=sent_no_exit) as jump_run):
            with self.assertRaises(l40s_exec.CommandDispatchedError):
                l40s_exec.run_remote("gpu_queue_runner.py add ...")
            self.assertEqual(jump_run.call_count, 1)

        # 7) Jump path: TimeoutExpired AFTER SENT MUST NOT replay on next jump
        t_exc = subprocess.TimeoutExpired(cmd="ssh", timeout=30, output="__L40S_SENT__\n")
        with (patch.object(l40s_exec, "_load_l40s_pw", return_value="pw"),
              patch.object(l40s_exec, "_run_remote_direct", side_effect=OSError("direct down")),
              patch.object(l40s_exec.subprocess, "run", side_effect=t_exc) as jump_run):
            with self.assertRaises(l40s_exec.CommandDispatchedError):
                l40s_exec.run_remote("gpu_queue_runner.py add ...")
            self.assertEqual(jump_run.call_count, 1)

        # 8) Jump path: missing marker BEFORE SENT (never authenticated) DOES fall back to next jump
        pre_auth_fail = NS(returncode=0, stdout="Connection closed by remote host", stderr="")
        ok_proc = NS(returncode=0, stdout="__L40S_SENT__\nOK\n__L40S_EXIT_CODE__=0\n", stderr="")
        with (patch.object(l40s_exec, "_load_l40s_pw", return_value="pw"),
              patch.object(l40s_exec, "_run_remote_direct", side_effect=OSError("direct down")),
              patch.object(l40s_exec.subprocess, "run", side_effect=[pre_auth_fail, ok_proc]) as jump_run):
            self.assertEqual(l40s_exec.run_remote("echo ok").strip(), "OK")
            self.assertEqual(jump_run.call_count, 2)

        # 9) _download_file_direct: local ENOENT during sftp.get after sftp.stat succeeds is RuntimeError, not remote FileNotFoundError
        fake_sftp = Mock()
        fake_sftp.stat.return_value = object()
        fake_sftp.get.side_effect = FileNotFoundError("local tmp vanished")
        fake_cli2 = Mock(open_sftp=Mock(return_value=fake_sftp))
        with patch.object(l40s_exec, "_connect_direct", return_value=fake_cli2):
            with self.assertRaises(RuntimeError) as ctx:
                l40s_exec._download_file_direct("/remote/.done", self.root / "local.done")
            self.assertNotIsInstance(ctx.exception, FileNotFoundError)

    def test_l40s_terminal_failed_without_done_releases_pending(self):
        # wait_l40s_job prefers exact job_id match over same-prefix older job and distinguishes failed (4) vs done (0)
        with patch.object(watcher, "get_l40s_status", return_value={
            "jobs": [
                {"job_id": "p1011_x_old", "priority": "P1010", "state": "done", "elapsed": "5s"},
                {"job_id": "p1011_x", "priority": "P1011", "state": "failed", "elapsed": "0.5s"},
            ]
        }):
            self.assertEqual(watcher.wait_l40s_job("p1011_x", 30, 60), 4)
        with patch.object(watcher, "get_l40s_status", return_value={
            "jobs": [{"job_id": "p1011_x", "priority": "P1011", "state": "done", "elapsed": "12s"}]
        }):
            self.assertEqual(watcher.wait_l40s_job("p1011_x", 30, 60), 0)

        # _harvest: wait_l40s_job=4 + missing .done (FileNotFoundError) -> terminal failure, unlink .pending
        pending = self.output.with_name(self.output.name + ".pending")
        state = {"node": "l40s-1", "task": "t1", "rdir": "/workspace/auto_queue/jobs/abc", "attempt": "abc", "pid": None, "job": "p1011_x"}
        pending.write_text(json.dumps(state), encoding="utf-8")
        args = NS(task="t1", interval=30, max_wait=60, require_key=[], summarizer=None)
        with (patch.object(watcher, "wait_l40s_job", return_value=4),
              patch.object(l40s_exec, "download_file", side_effect=FileNotFoundError("no .done")),
              patch.object(runner, "_gpu_manager_call", return_value=(True, "", "")) as gm):
            with self.assertRaisesRegex(RuntimeError, "terminally failed before writing .done"):
                runner._harvest(args, state, pending, "/workspace/auto_queue/jobs/abc/out.json", self.output)
            self.assertFalse(pending.exists())
            gm.assert_called_once()
            self.assertIn("failed", gm.call_args.args[0])

        # Contrast: wait_l40s_job=3 (still running) keeps .pending untouched
        pending.write_text(json.dumps(state), encoding="utf-8")
        with (patch.object(watcher, "wait_l40s_job", return_value=3),
              patch.object(runner, "_gpu_manager_call", return_value=(True, "", "")) as gm):
            self.assertEqual(runner._harvest(args, state, pending, "/workspace/auto_queue/jobs/abc/out.json", self.output), 3)
            self.assertTrue(pending.exists())
            gm.assert_not_called()

    def test_l40s_exclusive_refuses_non_exclusive_or_unproven_reservation(self):
        # 1) First launch with --share-ok persists l40s_resource='light' and returns rc=3 (still running)
        def fake_launch(args, state, pend, uploads, command):
            state["l40s_resource"] = runner._l40s_effective_resource(args)
            state["job"] = "p1099_t_res"
            pend.write_text(json.dumps(state), encoding="utf-8")

        with (patch.object(runner, "_probe_l40s_counts", return_value=(0, 0)),
              patch.object(runner, "_launch", side_effect=fake_launch) as launch_m,
              patch.object(runner, "_harvest", return_value=3) as harvest_m):
            rc1, _ = self.dispatch("l40s-1", "--vram-mib", "2048", "--share-ok")
            self.assertEqual(rc1, 3)
            self.assertEqual(launch_m.call_count, 1)
            self.assertEqual(harvest_m.call_count, 1)
            saved = json.loads(self.pending.read_text(encoding="utf-8"))
            self.assertEqual(saved["l40s_resource"], "light")

            # 2) Exclusive request MUST refuse resuming the 'light' reservation (rc=2, no harvest/launch)
            rc2, err2 = self.dispatch("l40s-1", "--vram-mib", "2048", "--l40s-resource", "exclusive")
            self.assertEqual(rc2, 2)
            self.assertIn("resource mode mismatch", err2)
            self.assertEqual(launch_m.call_count, 1)
            self.assertEqual(harvest_m.call_count, 1)

            # 3) Legacy reservation without l40s_resource MUST also be refused by exclusive request (rc=2)
            saved.pop("l40s_resource", None)
            self.pending.write_text(json.dumps(saved), encoding="utf-8")
            rc3, err3 = self.dispatch("l40s-1", "--vram-mib", "2048", "--l40s-resource", "exclusive")
            self.assertEqual(rc3, 2)
            self.assertIn("unproven", err3)
            self.assertEqual(harvest_m.call_count, 1)

            # 4) Exclusive reservation created under matching exclusive request resumes cleanly
            self.pending.unlink(missing_ok=True)
            rc4_init, _ = self.dispatch("l40s-1", "--vram-mib", "2048", "--l40s-resource", "exclusive")
            self.assertEqual(rc4_init, 3)
            rc4, _ = self.dispatch("l40s-1", "--vram-mib", "2048", "--l40s-resource", "exclusive")
            self.assertEqual(rc4, 3)
            self.assertEqual(harvest_m.call_count, 3)


if __name__ == "__main__":
    unittest.main()
