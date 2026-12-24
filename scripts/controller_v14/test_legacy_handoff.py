"""Replay the archived v710 succession with isolated counterexamples."""

import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import plan_gate
import plan_science
import pulse


class LegacyHandoff(unittest.TestCase):
    def test_archived_migration_requires_exact_anchor_and_contiguous_rotations(self):
        root = pulse.M
        draft = root / "plans" / "history" / "CPL-20261223-0225"
        if not (draft / "current-plan.json").is_file():
            self.skipTest("local archived A2R migration fixture not present in clean checkout")
        read = plan_gate.read_object
        plan = read((draft / "current-plan.json").read_bytes())
        event = plan["previous_acceptance"]["event"]
        prepare, latest = plan_gate.delivery_states(list(pulse.receipts()), "CPL")[event]
        self.assertEqual(latest["action"], "accepted")
        renewal = "renewal_20261219/"
        archive = f"plans/acceptance/{event}.json"
        paths = [archive, renewal + "transfer.md", renewal + "events.jsonl"]
        for generation in ("CONTROL-20261222-2010", "CONTROL-20261223-0110"):
            paths.extend(renewal + generation + "/" + name for name in ("manual.json", "prior-bindings.json"))

        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp).resolve()
            for name in paths:
                target = work / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(root / name, target)
            target = plan["generation"]
            takeover = read((work / renewal / target / "manual.json").read_bytes())
            prior = read((work / renewal / target / "prior-bindings.json").read_bytes())
            transfer = work / renewal / "transfer.md"
            handed = next(line.split()[0] for line in transfer.read_text(encoding="utf-8").splitlines()
                          if target + " 完成交棒" in line)
            binding = dict(prior, generation=target, controller=plan["hub"])
            (work / "bindings.json").write_text(json.dumps(binding), encoding="utf-8")
            generation = dict(batch=takeover["batch"], state=binding["state"], controller=binding["controller"],
                              generation=target, heartbeat=binding["heartbeat"], handover_at=handed,
                              predecessor=takeover["predecessor"], handoff_turn=takeover["previous_turn"],
                              lanes={key: data["id"] for key, data in binding["lanes"].items()})
            (work / renewal / "generation.json").write_text(json.dumps(generation), encoding="utf-8")
            directory = work / "plans" / "acceptance"
            record = plan_science.read_acceptance(directory, read, plan, event, prepare)
            self.assertIsNone(record["generation"])
            self.assertEqual(record["paths"], {})
            with self.assertRaisesRegex(ValueError, "verified current HUB"):
                predecessor = read((draft / "historical-plan.json").read_bytes())
                plan_science.read_acceptance(directory, read, predecessor, event, prepare)
            for name, edit in (
                (archive, lambda data: dict(data, hub=plan["hub"])),
                (renewal + "CONTROL-20261222-2010/prior-bindings.json", lambda data: dict(data, generation="CONTROL-20261223-0110")),
                (renewal + "CONTROL-20261223-0110/manual.json", lambda data: dict(data, previous_turn=data["controller"])),
            ):
                with self.subTest(name=name):
                    target = work / name
                    original = target.read_bytes()
                    altered = json.dumps(edit(read(original))).encode()
                    target.write_bytes(altered)
                    candidate = plan
                    if name == archive:
                        candidate = dict(plan, previous_acceptance=dict(plan["previous_acceptance"],
                                                                       sha256=hashlib.sha256(altered).hexdigest()))
                    with self.assertRaises(ValueError):
                        plan_science.read_acceptance(directory, read, candidate, event, prepare)
                    target.write_bytes(original)
            original = transfer.read_text(encoding="utf-8")
            transfer.write_text("\n".join(line for line in original.splitlines()
                                           if "CONTROL-20261222-2010 完成交棒" not in line), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "original transfer entry"):
                plan_science.read_acceptance(directory, read, plan, event, prepare)
