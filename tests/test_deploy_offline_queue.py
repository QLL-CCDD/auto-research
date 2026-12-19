#!/usr/bin/env python3
"""Isolated regression tests for P0-01 controlled manifest deployment & rollback."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "offline_queue"))

import deploy_offline_queue as dq  # noqa: E402
import find_idle_gpu  # noqa: E402
import gpu_queue  # noqa: E402
import l40s_exec  # noqa: E402
import run_remote_experiment  # noqa: E402
import wait_job_done  # noqa: E402


class TestDeployOfflineQueue(unittest.TestCase):
    def setUp(self):
        self.manifest = dq.load_manifest(REPO / "scripts" / "offline_queue" / "deploy_manifest.json")

    def test_empty_target_full_deploy_verify_and_idempotent_second_deploy(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "offline-queue"
            res1 = dq.deploy(REPO, target, self.manifest, tag="first")
            self.assertTrue(res1["ok"], res1)
            self.assertEqual(res1["status"], "DEPLOYED")
            self.assertGreater(res1["written"], 10)

            ver = dq.verify_deploy(REPO, target, self.manifest, check_imports=True)
            self.assertTrue(ver["ok"], ver)
            self.assertEqual(ver["mismatches"], [])
            self.assertEqual(ver["import_errors"], {})

            # Second deploy must be a no-op (zero writes)
            res2 = dq.deploy(REPO, target, self.manifest, tag="second")
            self.assertTrue(res2["ok"], res2)
            self.assertEqual(res2["status"], "NO_CHANGES")
            self.assertEqual(res2["written"], 0)

    def test_missing_source_aborts_without_modifying_target(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "q"
            bad = copy.deepcopy(self.manifest)
            bad["files"].append({"src": "scripts/offline_queue/nonexistent_file.py", "dst": "nonexistent_file.py"})
            res = dq.deploy(REPO, target, bad, tag="miss")
            self.assertFalse(res["ok"])
            self.assertEqual(res["status"], "MISSING_SOURCE")
            self.assertFalse(target.exists())

    def test_protected_path_in_manifest_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "q"
            bad = copy.deepcopy(self.manifest)
            bad["files"].append({"src": "docs/GPU_QUEUE.md", "dst": "early_auditor_id.txt"})
            res = dq.deploy(REPO, target, bad, tag="prot")
            self.assertFalse(res["ok"])
            self.assertEqual(res["status"], "PROTECTED_VIOLATION")
            self.assertIn("early_auditor_id.txt", res["plan"]["protected_violations"])

    def test_target_drift_aborts_unless_forced(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "q"
            self.assertTrue(dq.deploy(REPO, target, self.manifest, tag="init")["ok"])
            # Simulate local manual modification of a deployed file
            gpuq = target / "gpu_queue.py"
            gpuq.write_text(gpuq.read_text(encoding="utf-8") + "\n# local hotfix\n", encoding="utf-8")

            blocked = dq.deploy(REPO, target, self.manifest, tag="drift")
            self.assertFalse(blocked["ok"])
            self.assertEqual(blocked["status"], "TARGET_DRIFT")
            self.assertIn("gpu_queue.py", blocked["drifted"])

            forced = dq.deploy(REPO, target, self.manifest, tag="forced", force_overwrite=True)
            self.assertTrue(forced["ok"], forced)
            self.assertEqual(forced["status"], "DEPLOYED")

    def test_inflight_guard_blocks_hot_swap(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "q"
            self.assertTrue(dq.deploy(REPO, target, self.manifest, tag="init")["ok"])
            (target / "gpu_tasks.json").write_text(
                json.dumps({"tasks": [{"id": "T0001", "status": "running"}]}), encoding="utf-8"
            )
            res = dq.deploy(REPO, target, self.manifest, tag="hot")
            self.assertFalse(res["ok"])
            self.assertEqual(res["status"], "INFLIGHT_ACTIVE")

    def test_mid_deploy_failure_rolls_back_and_preserves_state_samples(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "q"
            self.assertTrue(dq.deploy(REPO, target, self.manifest, tag="init")["ok"])
            # Place protected runtime state samples
            (target / "mail" / "inbox").mkdir(parents=True)
            mail_sample = target / "mail" / "inbox" / "sample.json"
            mail_sample.write_text('{"id":"m1","body":"keep"}', encoding="utf-8")
            auditor_id = target / "early_auditor_id.txt"
            auditor_id.write_text("49fc7a6c-2155-495c-a73a-c54107ae8b39", encoding="utf-8")
            gpt_cfg = target / "gpt_bridge_config.json"
            gpt_cfg.write_text('{"enabled": true, "model": "custom"}', encoding="utf-8")

            # Modify two deployed files so deployment has >=4 files to update
            f1 = target / "ar_mail.py"
            f2 = target / "find_idle_gpu.py"
            f3 = target / "gpu_queue.py"
            f4 = target / "wait_job_done.py"
            for f in (f1, f2, f3, f4):
                f.write_text(f.read_text(encoding="utf-8") + "\n# sentinel-before\n", encoding="utf-8")
            before_hashes = {f.name: dq.sha256_file(f) for f in (f1, f2, f3, f4)}

            res = dq.deploy(REPO, target, self.manifest, tag="fail", force_overwrite=True, inject_fail_after=2)
            self.assertFalse(res["ok"])
            self.assertEqual(res["status"], "ROLLED_BACK")
            # All modified files must be rolled back to pre-deploy content
            for f in (f1, f2, f3, f4):
                self.assertEqual(dq.sha256_file(f), before_hashes[f.name], f"not rolled back: {f.name}")
            # All protected state samples untouched
            self.assertEqual(mail_sample.read_text(encoding="utf-8"), '{"id":"m1","body":"keep"}')
            self.assertEqual(auditor_id.read_text(encoding="utf-8"), "49fc7a6c-2155-495c-a73a-c54107ae8b39")
            self.assertEqual(gpt_cfg.read_text(encoding="utf-8"), '{"enabled": true, "model": "custom"}')

    def test_no_decommissioned_autodl_in_executable_candidates(self):
        removed = {"4090_first_use", "qianlei", "qianlei-1", "qianlei-2", "4090_youxian1", "4090_youxian2"}
        self.assertTrue(removed.isdisjoint(set(gpu_queue.DEFAULT_CONFIG["order"])))
        self.assertTrue(removed.isdisjoint(set(gpu_queue.DEFAULT_CONFIG["capabilities"].keys())))
        self.assertTrue(removed.issubset(gpu_queue.BANNED))
        self.assertTrue(removed.isdisjoint(set(run_remote_experiment.NODE_PYTHON.keys())))
        self.assertTrue(removed.isdisjoint(set(run_remote_experiment.NODE_PYTHONPATH.keys())))
        self.assertTrue(removed.issubset(run_remote_experiment.BANNED_NODES))
        self.assertTrue(removed.isdisjoint({c[0] for c in find_idle_gpu.CANDIDATES}))
        self.assertTrue(removed.isdisjoint({j[0] for j in wait_job_done.JUMPS}))
        # l40s_exec jumps check
        src_l40s = (REPO / "scripts" / "offline_queue" / "l40s_exec.py").read_text(encoding="utf-8")
        for bad in ("4090_first_use", "qianlei-2"):
            self.assertNotIn(bad, src_l40s)

    def test_deployed_make_evidence_isolated_from_stale_main_repo(self):
        import shutil
        import subprocess
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            target = root / "offline-queue"
            stale_repo = root / "auto-research"
            (stale_repo / "scripts").mkdir(parents=True)
            (stale_repo / "experiments" / "common").mkdir(parents=True)
            shutil.copy2(REPO / "experiments" / "common" / "tier1_harness.py",
                         stale_repo / "experiments" / "common" / "tier1_harness.py")
            # Simulate an older main-repo research_batch.py missing diagnose_probe
            (stale_repo / "scripts" / "research_batch.py").write_text(
                "BRIEF = ('loss',)\nPLAN = ('axis',)\n"
                "def screen(x): return {'missing': []}\n"
                "def ready(p): return True\n",
                encoding="utf-8",
            )
            self.assertTrue(dq.deploy(REPO, target, self.manifest, tag="init")["ok"])
            # 1) Deployed verify must pass using co-deployed research_batch.py & audit_preflight.py
            ver = dq.verify_deploy(REPO, target, self.manifest, check_imports=True)
            self.assertTrue(ver["ok"], ver)
            # 2) Direct CLI invocation of deployed make_evidence.py check with probe must NOT hit AttributeError
            scope_p = root / "scope.json"
            probe_p = root / "probe.json"
            scope_p.write_text(json.dumps({
                "brief": {"loss": "a", "prior": "b", "gap": "c", "baseline": "d", "falsifier": "e", "covered": False},
                "plan": {"axis": "sr", "unit": "ep", "guard": "g", "stop": "s", "split": "seed",
                         "target": 0.2, "minimum": 0.05, "cost_cap": 10.0, "experiment": "experiments/demo"},
            }), encoding="utf-8")
            probe_p.write_text(json.dumps({
                "inputs": {
                    "oracle_or_nominal_sr": 0.85,
                    "baseline_srs": {"b1": 0.50, "b2": 0.45},
                    "probe_seeds": [1, 2, 3],
                    "tier1_holdout_seeds": [11, 12, 13],
                    "probe_state_ids": ["ps1", "ps2", "ps3"],
                    "holdout_state_ids": ["hs1", "hs2", "hs3"],
                },
                "source": "results/stage0_probe.json",
                "duel_passed": True,
                "ours_sr": 0.65,
                "ablation_sr": 0.55,
            }), encoding="utf-8")
            r = subprocess.run(
                [sys.executable, "-X", "utf8", str(target / "make_evidence.py"), "check",
                 "--scope", str(scope_p), "--probe", str(probe_p)],
                cwd=str(root), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
            )
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertNotIn("AttributeError", r.stderr)
            # 3) Negative: if co-deployed research_batch.py is removed and falls back to stale repo,
            #    make_evidence MUST fail loudly on version mismatch (and verify_deploy catches it).
            (target / "research_batch.py").unlink()
            r_bad = subprocess.run(
                [sys.executable, "-X", "utf8", str(target / "make_evidence.py"), "check",
                 "--scope", str(scope_p), "--probe", str(probe_p)],
                cwd=str(root), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
            )
            self.assertNotEqual(r_bad.returncode, 0)
            self.assertIn("version mismatch", r_bad.stderr)
            ver_bad = dq.verify_deploy(REPO, target, self.manifest, check_imports=True)
            self.assertFalse(ver_bad["ok"])


if __name__ == "__main__":
    unittest.main()
