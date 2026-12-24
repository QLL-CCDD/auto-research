"""Isolated regression tests for GPT bridge host: P0-07, P0-08 (4 kinds pos/neg), P0-09."""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
OQ = REPO / "scripts" / "offline_queue"
sys.path.insert(0, str(OQ))


def _write_req(path: Path, front: dict, body: str = "请核查并按协议返回 JSON。") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["---"]
    for k, v in front.items():
        if isinstance(v, list):
            lines.append(f"{k}: {json.dumps(v, ensure_ascii=False)}")
        elif isinstance(v, bool):
            lines.append(f"{k}: {'true' if v else 'false'}")
        else:
            lines.append(f"{k}: {v}")
    lines.append("---")
    lines.append(body)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class GptBridgeHardenedTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.q = self.root / "q"
        self.repo = self.root / "repo"
        self.q.mkdir(parents=True)
        (self.repo / "experiments" / "nv12_03_demo" / "results").mkdir(parents=True)
        (self.repo / "experiments" / "nv12_03_demo" / "results" / "stage0.json").write_text('{"sr": 0.6}', encoding="utf-8")
        assert "offline-queue" not in str(self.q).lower()
        self.env = mock.patch.dict(os.environ, {"AUTO_RESEARCH_QUEUE_DIR": str(self.q), "AUTO_RESEARCH_MODE": "explore"})
        self.env.start()
        import ar_mail
        import gpt_bridge_host
        self.mail = importlib.reload(ar_mail)
        self.gb = importlib.reload(gpt_bridge_host)
        # Point repo/workdir in isolated config
        (self.q / self.gb.CONFIG_FILE).write_text(json.dumps({
            "enabled": True,
            "model": "custom-astra-test",
            "effort": "medium",
            "repo": str(self.repo),
            "workdir": str(self.root),
            "max_parallel": 2,
            "max_attempts": 2,
            "topic_branch_budget_cap_gpuh": 3.0,
        }, indent=2), encoding="utf-8")
        # Enroll active lane NV12
        (self.q / "nv_lanes.json").write_text(json.dumps({
            "lanes": [{"name": "NV12", "tag": "nv12", "cid": "lane12", "track": "demo", "active": True}]
        }), encoding="utf-8")

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def _run_tick_with_fake(self, fake_run):
        def fake_popen(argv, **kw):
            stdin = kw.get("stdin")
            prompt_bytes = stdin.read() if stdin is not None and hasattr(stdin, "read") else b""
            call_kw = {**kw, "input": prompt_bytes}
            try:
                res = fake_run(argv, **call_kw)
            except self.gb.subprocess.TimeoutExpired:
                class _TimeoutProc:
                    pid = 4242
                    def __init__(self):
                        self._killed = False
                    def wait(self, timeout=None):
                        if self._killed:
                            return -9
                        raise self.gb.subprocess.TimeoutExpired(argv, timeout or 1)
                    def poll(self):
                        return -9 if self._killed else None
                    def kill(self):
                        self._killed = True
                return _TimeoutProc()
            stdout = kw.get("stdout")
            if stdout is not None and hasattr(stdout, "flush"):
                stdout.flush()
            rc = getattr(res, "returncode", 0)
            class _DoneProc:
                pid = 4242
                def wait(self, timeout=None):
                    return rc
                def poll(self):
                    return rc
                def kill(self):
                    pass
            return _DoneProc()

        def spawn(mid):
            with mock.patch.object(self.gb.subprocess, "Popen", side_effect=fake_popen), \
                 mock.patch.object(self.gb, "resolve_codex", return_value="codex.exe"):
                self.gb.main(["run", "--mail", mid])
            return 4242
        return self.gb.tick(spawn=spawn)

    # ---------------- P0-07 ----------------
    def test_p007_config_preserved_disabled_and_corrupt(self):
        cfg_p = self.q / self.gb.CONFIG_FILE
        before_bytes = cfg_p.read_bytes()
        # Two consecutive ticks must leave config byte-identical and write heartbeat separately
        self.gb.tick(spawn=lambda mid: self.fail("no jobs"))
        self.gb.tick(spawn=lambda mid: self.fail("no jobs"))
        self.assertEqual(cfg_p.read_bytes(), before_bytes)
        self.assertTrue((self.q / self.gb.HEARTBEAT_FILE).is_file())
        self.assertIn("up(", self.gb.status_line())

        # Disabled -> zero dispatch, status reports DISABLED
        cfg_p.write_text(json.dumps({"enabled": False, "model": "custom"}), encoding="utf-8")
        req = _write_req(self.repo / "experiments" / "nv12_03_demo" / "gpt" / "cc_dis" / "request.md",
                         {"id": "NV12-03-dis", "kind": "analyze", "topic": "NV12-03", "from": "NV12", "budget_gpuh": 0})
        self.mail.send("NV12", "gpt", "[GPT委托][analyze] NV12-03", refs=[str(req)], push=False, qdir=self.q)
        ev = self.gb.tick(spawn=lambda mid: self.fail("disabled must not spawn"))
        self.assertEqual(ev, ["DISABLED"])
        self.assertIn("DISABLED", self.gb.status_line())

        # Corrupt config -> zero dispatch, status reports CONFIG_ERROR
        cfg_p.write_text("{broken json", encoding="utf-8")
        ev2 = self.gb.tick(spawn=lambda mid: self.fail("corrupt must not spawn"))
        self.assertTrue(ev2[0].startswith("CONFIG_CORRUPT"))
        self.assertIn("CONFIG_ERROR", self.gb.status_line())

    # ---------------- P0-08 ----------------
    def test_p008_four_kinds_pos_neg_and_security_guards(self):
        # Verify # locator preservation in parse_request
        req_loc = _write_req(self.repo / "experiments" / "nv12_03_demo" / "gpt" / "loc" / "request.md", {
            "id": "NV12-03-loc", "kind": "analyze", "topic": "NV12-03", "from": "NV12",
            "evidence": ["experiments/nv12_03_demo/results/stage0.json#sr"], "budget_gpuh": 0,
        })
        parsed = self.gb.parse_request(req_loc)
        self.assertEqual(parsed["meta"]["evidence"], ["experiments/nv12_03_demo/results/stage0.json#sr"])

        def _extract_contract_fields(kw: dict) -> tuple[str, str]:
            raw = (kw.get("input") or b"").decode("utf-8", "replace")
            m_att = re.search(r"attempt_id=([A-Za-z0-9_]+)", raw)
            m_dig = re.search(r'"evidence_digest":\s*"([0-9a-fA-F]+)"', raw)
            return (m_att.group(1) if m_att else ""), (m_dig.group(1) if m_dig else "")

        # 1) cross_check positive (read-only sandbox enforced, host writes reply from last_message.txt)
        req_cc = _write_req(self.repo / "experiments" / "nv12_03_demo" / "gpt" / "cc1" / "request.md", {
            "id": "NV12-03-cc1", "kind": "cross_check", "topic": "NV12-03", "from": "auditor",
            "evidence": ["experiments/nv12_03_demo/results/stage0.json#sr"], "budget_gpuh": 0,
        })
        self.mail.send("auditor", "gpt", "[GPT委托][cross_check] NV12-03", refs=[str(req_cc)], push=False, qdir=self.q)
        captured_argv = []
        def fake_ro(argv, **kw):
            captured_argv.append(list(argv))
            att_id, ev_dig = _extract_contract_fields(kw)
            lm = Path(argv[argv.index("--output-last-message") + 1])
            lm.write_text(json.dumps({"id": "NV12-03-cc1", "kind": "cross_check", "attempt_id": att_id,
                                      "evidence_digest": ev_dig, "verdict": "OK",
                                      "summary": "verified", "findings": [], "gpuh": 0.0}), encoding="utf-8")
            return mock.Mock(returncode=0)
        ev = self._run_tick_with_fake(fake_ro)
        self.assertTrue(any("sandbox=read-only" in e for e in ev), ev)
        self.assertIn("read-only", captured_argv[0])
        self.assertEqual(len(self.mail.inbox("auditor", qdir=self.q)), 1)

        # 1b) cross_check negative: budget_gpuh > 0 AND self-review -> zero spawn, BLOCKED
        req_cc_bad = _write_req(self.repo / "experiments" / "nv12_03_demo" / "gpt" / "cc_bad" / "request.md", {
            "id": "NV12-03-ccbad", "kind": "cross_check", "topic": "NV12-03", "from": "NV12",
            "executor": "NV12", "budget_gpuh": 1.0,
        })
        self.mail.send("NV12", "gpt", "[GPT委托][cross_check] NV12-03 bad", refs=[str(req_cc_bad)], push=False, qdir=self.q)
        ev_bad = self.gb.tick(spawn=lambda mid: self.fail("must not spawn unauthorized cross_check"))
        self.assertTrue(any("CONTRACT_BLOCKED" in e for e in ev_bad))

        # 2) analyze positive & negative (allow_write=true rejected)
        req_an_bad = _write_req(self.repo / "experiments" / "nv12_03_demo" / "gpt" / "an_bad" / "request.md", {
            "id": "NV12-03-anbad", "kind": "analyze", "topic": "NV12-03", "from": "NV12",
            "budget_gpuh": 0, "allow_write": True,
        })
        self.mail.send("NV12", "gpt", "[GPT委托][analyze] NV12-03 bad", refs=[str(req_an_bad)], push=False, qdir=self.q)
        self.gb.tick(spawn=lambda mid: self.fail("analyze with allow_write must be blocked"))

        # 3) validate negative: confirm without auditor PASS, zero budget, holdout modification
        req_val_bad = _write_req(self.repo / "experiments" / "nv12_03_demo" / "gpt" / "val_bad" / "request.md", {
            "id": "NV12-03-valbad", "kind": "validate", "topic": "NV12-03", "from": "NV12",
            "stage": "confirm", "budget_gpuh": 0, "allow_gpu": True,
        }, body="请改留出切分并重跑。")
        self.mail.send("NV12", "gpt", "[GPT委托][validate] NV12-03 bad", refs=[str(req_val_bad)], push=False, qdir=self.q)
        self.gb.tick(spawn=lambda mid: self.fail("unauthorized validate must be blocked"))
        rep_vb = json.loads((req_val_bad.parent / "reply.json").read_text(encoding="utf-8"))
        self.assertEqual(rep_vb["verdict"], "BLOCKED")
        self.assertIn("auditor PASS", rep_vb["summary"])

        # 3b) validate positive: stage=probe with budget > 0
        req_val_ok = _write_req(self.repo / "experiments" / "nv12_03_demo" / "gpt" / "val_ok" / "request.md", {
            "id": "NV12-03-valok", "kind": "validate", "topic": "NV12-03", "from": "NV12",
            "stage": "probe", "budget_gpuh": 0.5,
        })
        self.mail.send("NV12", "gpt", "[GPT委托][validate] NV12-03 ok", refs=[str(req_val_ok)], push=False, qdir=self.q)
        def fake_rw(argv, **kw):
            att_id, ev_dig = _extract_contract_fields(kw)
            lm = Path(argv[argv.index("--output-last-message") + 1])
            att_dir = lm.parent
            (att_dir / "reply.json").write_text(json.dumps({
                "id": "NV12-03-valok", "kind": "validate", "attempt_id": att_id,
                "evidence_digest": ev_dig, "verdict": "DONE", "summary": "reproduced", "gpuh": 0.4,
            }), encoding="utf-8")
            return mock.Mock(returncode=0)
        ev_vok = self._run_tick_with_fake(fake_rw)
        self.assertTrue(any("kind=validate" in e for e in ev_vok))

        # 4) branch_run positive + cumulative budget cap exceeded + path traversal + cross-topic path
        req_br1 = _write_req(self.repo / "experiments" / "nv12_03_demo" / "gpt" / "br1" / "request.md", {
            "id": "NV12-03-br1", "kind": "branch_run", "topic": "NV12-03", "from": "NV12",
            "branch": "gpt/NV12-03-opt1", "budget_gpuh": 2.0,
        })
        self.mail.send("NV12", "gpt", "[GPT委托][branch_run] NV12-03 br1", refs=[str(req_br1)], push=False, qdir=self.q)
        def fake_br1(argv, **kw):
            att_id, ev_dig = _extract_contract_fields(kw)
            att_dir = Path(argv[argv.index("--output-last-message") + 1]).parent
            (att_dir / "reply.json").write_text(json.dumps({
                "id": "NV12-03-br1", "kind": "branch_run", "attempt_id": att_id,
                "evidence_digest": ev_dig, "verdict": "DONE", "summary": "br1 done", "gpuh": 1.8,
            }), encoding="utf-8")
            return mock.Mock(returncode=0)
        self._run_tick_with_fake(fake_br1)

        # Second branch wants 2.0 more -> 2.0 + 2.0 > 3.0 cap -> BLOCKED zero spawn!
        req_br2 = _write_req(self.repo / "experiments" / "nv12_03_demo" / "gpt" / "br2" / "request.md", {
            "id": "NV12-03-br2", "kind": "branch_run", "topic": "NV12-03", "from": "NV12",
            "branch": "gpt/NV12-03-opt2", "budget_gpuh": 2.0,
        })
        self.mail.send("NV12", "gpt", "[GPT委托][branch_run] NV12-03 br2", refs=[str(req_br2)], push=False, qdir=self.q)
        self.gb.tick(spawn=lambda mid: self.fail("over-cap branch_run must be blocked"))
        self.assertIn("cumulative topic budget", json.loads((req_br2.parent / "reply.json").read_text(encoding="utf-8"))["summary"])

        # Path traversal & cross-topic path -> BLOCKED zero spawn
        req_esc = _write_req(self.repo / "experiments" / "nv12_03_demo" / "gpt" / "esc" / "request.md", {
            "id": "NV12-03-esc", "kind": "analyze", "topic": "NV12-03", "from": "NV12",
            "evidence": ["../../Windows/System32/drivers/etc/hosts"],
            "allowed_dirs": ["experiments/nv99_other_topic"], "budget_gpuh": 0,
        })
        self.mail.send("NV12", "gpt", "[GPT委托][analyze] NV12-03 esc", refs=[str(req_esc)], push=False, qdir=self.q)
        self.gb.tick(spawn=lambda mid: self.fail("path traversal must be blocked"))

    # ---------------- P0-09 ----------------
    def test_p009_stale_reply_ignored_nonzero_rc_dedup_timeout_reconcile_and_late_fatal(self):
        # 1) Pre-existing stale reply.json in parent dir MUST NOT be accepted as this attempt's success
        req = _write_req(self.repo / "experiments" / "nv12_03_demo" / "gpt" / "p9" / "request.md", {
            "id": "NV12-03-p9", "kind": "analyze", "topic": "NV12-03", "from": "NV12", "budget_gpuh": 0,
        })
        (req.parent / "reply.json").write_text(json.dumps({
            "id": "NV12-03-p9", "kind": "analyze", "verdict": "OK", "summary": "STALE OLD REPLY"
        }), encoding="utf-8")
        # Send TWO duplicate mails with same request key -> must run only once!
        self.mail.send("NV12", "gpt", "[GPT委托][analyze] NV12-03 p9a", refs=[str(req)], push=False, qdir=self.q)
        self.mail.send("NV12", "gpt", "[GPT委托][analyze] NV12-03 p9b", refs=[str(req)], push=False, qdir=self.q)

        # First attempt exits rc=1 even if it writes a reply -> MUST NOT succeed, enters retry
        def fake_fail_rc1(argv, **kw):
            lm = Path(argv[argv.index("--output-last-message") + 1])
            lm.write_text(json.dumps({"id": "NV12-03-p9", "kind": "analyze", "verdict": "OK", "summary": "bad rc"}), encoding="utf-8")
            return mock.Mock(returncode=1)
        self._run_tick_with_fake(fake_fail_rc1)
        st1 = self.gb._state()
        self.assertEqual(st1["by_request_key"]["NV12-03-p9"]["status"], "retry")
        # Second attempt fails again -> BLOCKED with gpuh=None (unknown, NEVER 0.0!)
        self.gb._mutate(lambda s: [j.update(not_before=0) for j in s["jobs"].values()])
        self._run_tick_with_fake(lambda argv, **kw: mock.Mock(returncode=2))
        rep_blk = json.loads((req.parent / "reply.json").read_text(encoding="utf-8"))
        self.assertEqual(rep_blk["verdict"], "BLOCKED")
        self.assertIsNone(rep_blk["gpuh"])
        self.assertEqual(rep_blk["gpuh_status"], "unknown")

        # 2) Same request key with DIFFERENT content -> rejected immediately
        req_diff = _write_req(self.repo / "experiments" / "nv12_03_demo" / "gpt" / "p9_diff" / "request.md", {
            "id": "NV12-03-p9", "kind": "analyze", "topic": "NV12-03", "from": "NV12", "budget_gpuh": 0,
        }, body="修改了内容但复用同一个 id")
        self.mail.send("NV12", "gpt", "[GPT委托][analyze] NV12-03 dupdiff", refs=[str(req_diff)], push=False, qdir=self.q)
        ev_dd = self.gb.tick(spawn=lambda mid: self.fail("same key different content must be blocked"))
        self.assertTrue(any("CONTRACT_BLOCKED" in e for e in ev_dd))

        # 3) Timeout while GPU task still running in gpu_tasks.json -> reconcile_needed, NO second dispatch!
        (self.q / "gpu_tasks.json").write_text(json.dumps({
            "version": 1, "next": 2,
            "tasks": [{"id": "T0001", "status": "running", "lane": "gpt", "topic": "NV12-03", "note": "NV12-03-to"}]
        }), encoding="utf-8")
        req_to = _write_req(self.repo / "experiments" / "nv12_03_demo" / "gpt" / "to" / "request.md", {
            "id": "NV12-03-to", "kind": "validate", "topic": "NV12-03", "from": "NV12", "stage": "probe", "budget_gpuh": 1.0,
        })
        self.mail.send("NV12", "gpt", "[GPT委托][validate] NV12-03 timeout", refs=[str(req_to)], push=False, qdir=self.q)
        def fake_timeout(argv, **kw):
            raise self.gb.subprocess.TimeoutExpired(argv, 1)
        cfg_p = self.q / self.gb.CONFIG_FILE
        saved_cfg = cfg_p.read_text(encoding="utf-8")
        cfg_obj = json.loads(saved_cfg)
        cfg_obj["timeout_s"] = 0
        cfg_p.write_text(json.dumps(cfg_obj, indent=2), encoding="utf-8")
        try:
            self._run_tick_with_fake(fake_timeout)
        finally:
            cfg_p.write_text(saved_cfg, encoding="utf-8")
        self.assertEqual(self.gb._state()["by_request_key"]["NV12-03-to"]["status"], "reconcile_needed")
        # Next tick MUST NOT re-dispatch while reconcile_needed
        self.gb.tick(spawn=lambda mid: self.fail("reconcile_needed must not re-dispatch"))

        # 4) Late fatal finding escalates to auditor & monitor (and handles retired lane gracefully)
        (self.q / "nv_lanes.json").write_text(json.dumps({"lanes": []}), encoding="utf-8")  # NV12 retired
        req_fat = _write_req(self.repo / "experiments" / "nv12_03_demo" / "gpt" / "fat" / "request.md", {
            "id": "NV12-03-fat", "kind": "analyze", "topic": "NV12-03", "from": "NV12", "budget_gpuh": 0,
        })
        self.mail.send("NV12", "gpt", "[GPT委托][analyze] NV12-03 fatal", refs=[str(req_fat)], push=False, qdir=self.q)
        def fake_fatal(argv, **kw):
            lm = Path(argv[argv.index("--output-last-message") + 1])
            lm.write_text(json.dumps({
                "id": "NV12-03-fat", "verdict": "ISSUES", "summary": "leakage detected",
                "findings": [{"claim": "t0 leak", "evidence": "results/stage0.json#t0", "severity": "fatal"}],
                "gpuh": 0.0,
            }), encoding="utf-8")
            return mock.Mock(returncode=0)
        self._run_tick_with_fake(fake_fatal)
        aud_mails = self.mail.inbox("auditor", qdir=self.q)
        mon_mails = self.mail.inbox("monitor", qdir=self.q)
        self.assertTrue(any("LATE_FATAL_REAUDIT" in m["subject"] for m in aud_mails), aud_mails)
        self.assertTrue(any("已退役" in m["subject"] or "LATE_FATAL_REAUDIT" in m["subject"] for m in mon_mails), mon_mails)

    # ---------------- Codex PR #45 review regression fixes (items 1, 2, 3) ----------------
    def test_confirm_reuses_real_review_queue(self):
        import wait_job_done as q
        ticket = self.q / "review_queue.json"
        with mock.patch.multiple(q, STATE_DIR=self.q, REVIEW_QUEUE_FILE=ticket,
                                 NV_LANES_FILE=self.q / "nv_lanes.json"):
            fields = dict(idea_id="NV12-03", role="auditor", sender_lane="NV12", sender_cid="lane12")
            # 0) Unregistered auditor (missing early_auditor_id.txt) resolving even with resolver_cid MUST NOT verify/pass confirm
            self.assertEqual(q.manage_review_queue("enqueue", version="v0", **fields), 0)
            self.assertEqual(q.manage_review_queue("resolve", version="v0", resolver_cid="other-01",
                                                    verdict="PASS", **fields), 0)
            def accepted(**meta):
                return self.gb._verify_auditor_pass_proof(topic="NV12-03", meta=meta, sender_meta="NV12",
                                                          sender_mail="NV12", allowed_roots=[self.q])[0]
            self.assertFalse(accepted(evidence_version="v0"))
            self.assertFalse(accepted())

            # 1) Registered active auditor resolving with matching resolver_cid sets resolver_verified=True and passes confirm
            (self.q / "early_auditor_id.txt").write_text("reviewer-01", encoding="utf-8")
            self.assertEqual(q.manage_review_queue("enqueue", version="v1", **fields), 0)
            self.assertEqual(q.manage_review_queue("resolve", version="v1", resolver_cid="reviewer-01",
                                                    verdict="PASS", **fields), 0)

            self.assertTrue(accepted())
            self.assertTrue(accepted(evidence_version="v1"))
            self.assertTrue(accepted(auditor_pass_ref=str(ticket)))
            self.assertFalse(accepted(evidence_version="wrong"))
            self.assertFalse(accepted(executor="reviewer-01"))
            rec = [it for it in json.loads(ticket.read_text(encoding="utf-8"))["items"] if it["version"] == "v1"][0]
            for extra in (
                {"evidence_version": "wrong"},
                {"reviewer": "other"},
                {"version": "legacy", "evidence_version": None},
                {"version": ["v1"]},
                {"resolved_by": {"id": "lane12"}},
                {"status": None},
            ):
                alt = self.q / "conflict.json"
                alt.write_text(json.dumps(dict(rec, **extra)), encoding="utf-8")
                self.assertFalse(accepted(auditor_pass_ref=str(alt)), extra)
            # Legacy queue record missing resolver_verified (even with resolver_cid or reviewer) MUST be rejected
            for legacy_row in (
                {"idea_id": "NV12-03", "role": "auditor", "status": "RESOLVED", "verdict": "PASS",
                 "version": "v1", "resolved_by": "reviewer-01"},
                {"idea_id": "NV12-03", "role": "auditor", "status": "RESOLVED", "verdict": "PASS",
                 "version": "v1", "resolver_cid": "reviewer-01"},
                {"idea_id": "NV12-03", "role": "auditor", "status": "RESOLVED", "verdict": "PASS",
                 "version": "v1", "reviewer": "reviewer-01"},
            ):
                unv_q = self.q / "unverified_queue.json"
                unv_q.write_text(json.dumps({"items": [legacy_row]}), encoding="utf-8")
                self.assertFalse(accepted(auditor_pass_ref=str(unv_q)), legacy_row)
            # Explicit review_queue.json with non-envelope shapes (single object / list / items=None) MUST be rejected
            saved_q_txt = ticket.read_text(encoding="utf-8")
            try:
                base_row = {"idea_id": "NV12-03", "role": "auditor", "status": "RESOLVED", "verdict": "PASS",
                            "version": "v1", "resolver_cid": "reviewer-01"}
                for bad_shape in (base_row, [base_row], dict(base_row, items=None)):
                    ticket.write_text(json.dumps(bad_shape), encoding="utf-8")
                    self.assertFalse(accepted(auditor_pass_ref=str(ticket)), bad_shape)
            finally:
                ticket.write_text(saved_q_txt, encoding="utf-8")
            # Resolving without resolver_cid even when an active auditor id file exists MUST NOT satisfy confirm
            self.assertEqual(q.manage_review_queue("enqueue", version="v2", **fields), 0)
            self.assertFalse(accepted(evidence_version="v1"))
            self.assertEqual(q.manage_review_queue("resolve", version="v2", verdict="PASS", **fields), 0)
            self.assertFalse(accepted(evidence_version="v2"))
            self.assertFalse(accepted())

    def test_codex_review_validate_confirm_auditor_pass_verification(self):
        exp_gpt = self.repo / "experiments" / "nv12_03_demo" / "gpt"
        ev_ver = "sha256:ev-v1-20261220"

        # 1a) Non-existent auditor_pass_ref MUST be rejected
        req_missing = _write_req(exp_gpt / "vc_missing" / "request.md", {
            "id": "NV12-03-vcmiss", "kind": "validate", "topic": "NV12-03", "from": "NV12",
            "stage": "confirm", "evidence_version": ev_ver, "budget_gpuh": 1.0,
            "auditor_pass_ref": "experiments/nv12_03_demo/review/does_not_exist.json",
        })
        self.mail.send("NV12", "gpt", "[GPT委托][validate] missing ref", refs=[str(req_missing)], push=False, qdir=self.q)
        self.gb.tick(spawn=lambda mid: self.fail("non-existent auditor_pass_ref must be blocked"))
        rep = json.loads((req_missing.parent / "reply.json").read_text(encoding="utf-8"))
        self.assertEqual(rep["verdict"], "BLOCKED")
        self.assertIn("file not found", rep["summary"])

        # 1b) Wrong topic in auditor_pass_ref MUST be rejected
        wrong_topic = self.repo / "experiments" / "nv12_03_demo" / "review" / "pass_wrong_topic.json"
        wrong_topic.parent.mkdir(parents=True, exist_ok=True)
        wrong_topic.write_text(json.dumps({
            "idea_id": "NV99-01", "role": "auditor", "status": "RESOLVED", "verdict": "PASS",
            "evidence_version": ev_ver, "resolver_cid": "auditor-real-01", "submitter_cid": "lane12",
        }), encoding="utf-8")
        req_wt = _write_req(exp_gpt / "vc_wt" / "request.md", {
            "id": "NV12-03-vcwt", "kind": "validate", "topic": "NV12-03", "from": "NV12",
            "stage": "confirm", "evidence_version": ev_ver, "budget_gpuh": 1.0,
            "auditor_pass_ref": str(wrong_topic),
        })
        self.mail.send("NV12", "gpt", "[GPT委托][validate] wrong topic", refs=[str(req_wt)], push=False, qdir=self.q)
        self.gb.tick(spawn=lambda mid: self.fail("wrong topic pass_ref must be blocked"))
        self.assertIn("topic mismatch", json.loads((req_wt.parent / "reply.json").read_text(encoding="utf-8"))["summary"])

        # 1c) Wrong evidence_version in auditor_pass_ref MUST be rejected
        wrong_ver = self.repo / "experiments" / "nv12_03_demo" / "review" / "pass_wrong_ver.json"
        wrong_ver.write_text(json.dumps({
            "idea_id": "NV12-03", "role": "auditor", "status": "RESOLVED", "verdict": "PASS",
            "evidence_version": "sha256:stale-old-version", "resolver_cid": "auditor-real-01",
        }), encoding="utf-8")
        req_wv = _write_req(exp_gpt / "vc_wv" / "request.md", {
            "id": "NV12-03-vcwv", "kind": "validate", "topic": "NV12-03", "from": "NV12",
            "stage": "confirm", "evidence_version": ev_ver, "budget_gpuh": 1.0,
            "auditor_pass_ref": str(wrong_ver),
        })
        self.mail.send("NV12", "gpt", "[GPT委托][validate] wrong ver", refs=[str(req_wv)], push=False, qdir=self.q)
        self.gb.tick(spawn=lambda mid: self.fail("wrong evidence_version pass_ref must be blocked"))
        self.assertIn("evidence_version mismatch", json.loads((req_wv.parent / "reply.json").read_text(encoding="utf-8"))["summary"])

        # 1d) Non-independent reviewer (same as submitter/sender) or non-auditor role MUST be rejected
        self_signed = self.repo / "experiments" / "nv12_03_demo" / "review" / "pass_self.json"
        self_signed.write_text(json.dumps({
            "idea_id": "NV12-03", "role": "auditor", "status": "RESOLVED", "verdict": "PASS",
            "evidence_version": ev_ver, "resolver_cid": "NV12", "submitter_cid": "NV12",
        }), encoding="utf-8")
        req_ss = _write_req(exp_gpt / "vc_ss" / "request.md", {
            "id": "NV12-03-vcss", "kind": "validate", "topic": "NV12-03", "from": "NV12",
            "stage": "confirm", "evidence_version": ev_ver, "budget_gpuh": 1.0,
            "auditor_pass_ref": str(self_signed),
        })
        self.mail.send("NV12", "gpt", "[GPT委托][validate] self-signed", refs=[str(req_ss)], push=False, qdir=self.q)
        self.gb.tick(spawn=lambda mid: self.fail("self-signed pass_ref must be blocked"))
        self.assertIn("not independent", json.loads((req_ss.parent / "reply.json").read_text(encoding="utf-8"))["summary"])

        # 1e) Valid real independent auditor PASS file -> ACCEPTED
        valid_pass = self.repo / "experiments" / "nv12_03_demo" / "review" / "pass_valid.json"
        valid_pass.write_text(json.dumps({
            "idea_id": "NV12-03", "role": "auditor", "status": "RESOLVED", "verdict": "PASS",
            "evidence_version": ev_ver, "resolver_cid": "49fc7a6c-auditor-independent", "submitter_cid": "lane12",
        }), encoding="utf-8")
        req_ok = _write_req(exp_gpt / "vc_ok" / "request.md", {
            "id": "NV12-03-vcok", "kind": "validate", "topic": "NV12-03", "from": "NV12",
            "stage": "confirm", "evidence_version": ev_ver, "budget_gpuh": 1.0,
            "auditor_pass_ref": str(valid_pass),
        })
        parsed = self.gb.parse_request(req_ok)
        ok, errs, contract = self.gb.validate_contract(
            req_ok, parsed, {"from": "NV12"}, self.gb.config(), self.gb._state()
        )
        self.assertTrue(ok, errs)
        self.assertEqual(contract["sandbox_mode"], "workspace-write")
        # 1f) Reuse existing valid review_queue.json auditor PASS directly (no extra proof file or hash copy needed)
        (self.q / "review_queue.json").write_text(json.dumps({
            "items": [{
                "idea_id": "NV12-03", "role": "auditor", "status": "RESOLVED", "verdict": "PASS",
                "evidence_version": ev_ver, "resolver_cid": "49fc7a6c-auditor-independent",
                "resolver_verified": True, "submitter_cid": "lane12",
            }]
        }), encoding="utf-8")
        req_reuse = _write_req(exp_gpt / "vc_reuse" / "request.md", {
            "id": "NV12-03-vcreuse", "kind": "validate", "topic": "NV12-03", "from": "NV12",
            "stage": "confirm", "budget_gpuh": 1.0,
        })
        ok_r, errs_r, _ = self.gb.validate_contract(
            req_reuse, self.gb.parse_request(req_reuse), {"from": "NV12"}, self.gb.config(), self.gb._state()
        )
        self.assertTrue(ok_r, errs_r)

    def test_codex_review_branch_run_allow_write_false_enforces_readonly_sandbox(self):
        exp_gpt = self.repo / "experiments" / "nv12_03_demo" / "gpt"
        # 2a) branch_run allow_write=false + budget_gpuh > 0 -> blocked (cannot dispatch GPU without write)
        req_conflict = _write_req(exp_gpt / "br_ro_gpu" / "request.md", {
            "id": "NV12-03-brrogpu", "kind": "branch_run", "topic": "NV12-03", "from": "NV12",
            "branch": "gpt/NV12-03-ro", "allow_write": False, "budget_gpuh": 0.5,
        })
        self.mail.send("NV12", "gpt", "[GPT委托][branch_run] ro+gpu conflict", refs=[str(req_conflict)], push=False, qdir=self.q)
        self.gb.tick(spawn=lambda mid: self.fail("branch_run allow_write=false + budget>0 must be blocked"))
        self.assertIn("read-only sandbox", json.loads((req_conflict.parent / "reply.json").read_text(encoding="utf-8"))["summary"])

        # 2b) branch_run allow_write=false + budget_gpuh=0 -> MUST pass --sandbox read-only (NOT workspace-write!)
        req_ro = _write_req(exp_gpt / "br_ro_ok" / "request.md", {
            "id": "NV12-03-brrook", "kind": "branch_run", "topic": "NV12-03", "from": "NV12",
            "branch": "gpt/NV12-03-ro", "allow_write": False, "budget_gpuh": 0,
        })
        self.mail.send("NV12", "gpt", "[GPT委托][branch_run] ro dryrun", refs=[str(req_ro)], push=False, qdir=self.q)
        captured_argv = []
        def fake_br_ro(argv, **kw):
            captured_argv.append(list(argv))
            lm = Path(argv[argv.index("--output-last-message") + 1])
            lm.write_text(json.dumps({
                "id": "NV12-03-brrook",
                "verdict": "OK", "summary": "read-only dryrun verified", "gpuh": 0.0,
            }), encoding="utf-8")
            return mock.Mock(returncode=0)
        ev = self._run_tick_with_fake(fake_br_ro)
        self.assertTrue(any("sandbox=read-only" in e for e in ev), ev)
        self.assertEqual(len(captured_argv), 1)
        sb_idx = captured_argv[0].index("--sandbox")
        self.assertEqual(captured_argv[0][sb_idx + 1], "read-only")
        self.assertNotIn("workspace-write", captured_argv[0])
        self.assertNotIn(str(self.q), captured_argv[0])
        self.assertFalse(any("sandbox_workspace_write" in tok for tok in captured_argv[0]))
        rep = json.loads((req_ro.parent / "reply.json").read_text(encoding="utf-8"))
        self.assertEqual(rep["verdict"], "OK")

    def test_codex_review_valid_attempt_reply_binds_missing_and_rejects_conflicts(self):
        att_dir = self.root / "att_strict"
        att_dir.mkdir(parents=True)
        contract = {
            "id": "NV12-03-strict",
            "kind": "analyze",
            "sandbox_mode": "read-only",
            "evidence_digest": "a" * 64,
        }
        attempt_id = "a1_12345678"
        base = {
            "id": "NV12-03-strict",
            "kind": "analyze",
            "attempt_id": attempt_id,
            "evidence_digest": "a" * 64,
            "verdict": "OK",
            "summary": "all present",
            "gpuh": 0.0,
        }
        # Omitting machine fields (kind / attempt_id / evidence_digest) -> host safely binds from isolated attempt
        for drop_key in ("kind", "attempt_id", "evidence_digest"):
            omitted = dict(base)
            omitted.pop(drop_key)
            (att_dir / "reply.json").write_text(json.dumps(omitted), encoding="utf-8")
            bound = self.gb._valid_attempt_reply(att_dir, contract, attempt_id)
            self.assertIsNotNone(bound, f"omitted {drop_key} should be host-bound")
            self.assertEqual(bound["kind"], "analyze")
            self.assertEqual(bound["attempt_id"], attempt_id)
            self.assertEqual(bound["evidence_digest"], "a" * 64)
        # Explicitly provided conflicting value or wrong type -> MUST still be rejected
        for bad_key, bad_val in (("kind", "cross_check"), ("attempt_id", "a1_wrong"), ("evidence_digest", "b" * 64), ("kind", 123)):
            bad = dict(base)
            bad[bad_key] = bad_val
            (att_dir / "reply.json").write_text(json.dumps(bad), encoding="utf-8")
            self.assertIsNone(self.gb._valid_attempt_reply(att_dir, contract, attempt_id), f"conflict {bad_key}={bad_val} must fail")

    def test_submanager_scoped_delegation_and_ledger_exact_dir_matching(self):
        # Register two sub-managers via existing ID file convention + legacy & explicit owned lanes
        (self.q / "idea_manager_im_iclr_id.txt").write_text("cid-iclr", encoding="utf-8")
        (self.q / "idea_manager_im_jepa_id.txt").write_text("cid-jepa", encoding="utf-8")
        (self.q / "nv_lanes.json").write_text(json.dumps({"lanes": [
            {"name": "NV101", "tag": "nv101", "cid": "c101", "track": "[im-iclr] legacy track", "active": True},
            {"name": "NV105", "tag": "nv105", "cid": "c105", "track": "explicit owner", "owner": "im-iclr", "active": True},
            {"name": "NV201", "tag": "nv201", "cid": "c201", "track": "[im-jepa] jepa lane", "active": True},
            {"name": "NV302", "tag": "nv302", "cid": "c302", "track": "unowned lane", "active": True},
        ]}), encoding="utf-8")

        # Register NV302-01 in master_idea_ledger.json pointing to experiments/nv302_physprobe_debug/
        ledger_p = self.repo / "docs" / "ideas" / "master_idea_ledger.json"
        ledger_p.parent.mkdir(parents=True, exist_ok=True)
        ledger_p.write_text(json.dumps({"ideas": [
            {"id": "NV302-01", "artifacts": ["experiments/nv302_physprobe_debug/"]},
        ]}), encoding="utf-8")

        cfg = self.gb.load_config_info()["config"]
        state = {"by_request_key": {}, "jobs": {}}

        # 1) Positive: sub-manager delegating for its own legacy-track lane (NV101) and explicit-owner lane (NV105)
        for lane_name, tid in (("NV101", "NV101-01"), ("NV105", "NV105-01")):
            req = _write_req(self.repo / "experiments" / f"{tid.lower().replace('-', '_')}_demo" / "gpt" / "ok1" / "request.md", {
                "id": f"{tid}-an1", "kind": "analyze", "topic": tid, "from": lane_name, "budget_gpuh": 0,
            })
            ok, errs, _ = self.gb.validate_contract(req, self.gb.parse_request(req), {"from": "im-iclr"}, cfg, state)
            self.assertTrue(ok, f"expected owned lane {lane_name} allowed, got {errs}")

        # 2) Negative: sub-manager im-iclr MUST NOT delegate for im-jepa's lane (NV201) or unowned lane (NV302)
        for foreign_lane, tid in (("NV201", "NV201-01"), ("NV302", "NV302-01")):
            exp_name = "nv302_physprobe_debug" if tid == "NV302-01" else "nv201_01_demo"
            req = _write_req(self.repo / "experiments" / exp_name / "gpt" / "bad1" / "request.md", {
                "id": f"{tid}-bad", "kind": "analyze", "topic": tid, "from": foreign_lane, "budget_gpuh": 0,
            })
            ok, errs, _ = self.gb.validate_contract(req, self.gb.parse_request(req), {"from": "im-iclr"}, cfg, state)
            self.assertFalse(ok)
            self.assertTrue(any("not the owner" in e for e in errs), errs)

        # 3) Positive: registered topic NV302-01 matches its exact ledger dir experiments/nv302_physprobe_debug
        req_reg = _write_req(self.repo / "experiments" / "nv302_physprobe_debug" / "gpt" / "reg_ok" / "request.md", {
            "id": "NV302-01-an1", "kind": "analyze", "topic": "NV302-01", "from": "NV302",
            "allowed_dirs": ["experiments/nv302_physprobe_debug"], "budget_gpuh": 0,
        })
        ok, errs, _ = self.gb.validate_contract(req_reg, self.gb.parse_request(req_reg), {"from": "NV302"}, cfg, state)
        self.assertTrue(ok, errs)

        # 4) Negative: registered topic NV302-01 MUST reject any other dir (even nv302_01_other or nv302_010)
        for bad_dir in ("nv302_01_other", "nv302_010"):
            req_bad = _write_req(self.repo / "experiments" / bad_dir / "gpt" / "reg_bad" / "request.md", {
                "id": f"NV302-01-bad-{bad_dir}", "kind": "analyze", "topic": "NV302-01", "from": "NV302", "budget_gpuh": 0,
            })
            ok, errs, _ = self.gb.validate_contract(req_bad, self.gb.parse_request(req_bad), {"from": "NV302"}, cfg, state)
            self.assertFalse(ok, f"registered topic must reject {bad_dir}")

        # 5) Unregistered topic boundary match: NV302-02 matches nv302_02_demo, MUST NOT match nv302_020 or nv302_020_foo
        req_unreg_ok = _write_req(self.repo / "experiments" / "nv302_02_demo" / "gpt" / "u_ok" / "request.md", {
            "id": "NV302-02-an1", "kind": "analyze", "topic": "NV302-02", "from": "NV302", "budget_gpuh": 0,
        })
        ok, errs, _ = self.gb.validate_contract(req_unreg_ok, self.gb.parse_request(req_unreg_ok), {"from": "NV302"}, cfg, state)
        self.assertTrue(ok, errs)
        for prefix_trap in ("nv302_020", "nv302_020_other"):
            req_trap = _write_req(self.repo / "experiments" / prefix_trap / "gpt" / "u_trap" / "request.md", {
                "id": f"NV302-02-trap-{prefix_trap}", "kind": "analyze", "topic": "NV302-02", "from": "NV302", "budget_gpuh": 0,
            })
            ok, errs, _ = self.gb.validate_contract(req_trap, self.gb.parse_request(req_trap), {"from": "NV302"}, cfg, state)
            self.assertFalse(ok, f"unregistered NV302-02 must NOT match {prefix_trap}")


if __name__ == "__main__":
    unittest.main()
