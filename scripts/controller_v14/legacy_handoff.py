"""Verify archived v1 migrations against the original HUB succession records."""

from datetime import datetime
import re


UUID = r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
CONTROL = re.compile(r"CONTROL-\d{8}-\d{4}\Z")


def verify(root, read, plan, event, checksum, hub):
    renewal = root / "renewal_20261219"
    log = renewal / "events.jsonl"
    source = f"plans/acceptance/{event}.json"
    anchors = []
    if log.is_file():
        for line in log.read_bytes().splitlines():
            if source.encode() not in line:
                continue
            row = read(line)
            migration = row.get("migration")
            if isinstance(migration, dict) and migration.get("source") == source:
                anchors.append(row)
    if not anchors and plan["hub"] == hub:
        # An immediate v1 migration can still be read by its signing HUB.
        return
    if not anchors or any(row.get("controller") != hub or row["migration"].get("sha256") != checksum
                          for row in anchors):
        raise ValueError("legacy acceptance lacks its matching original migration ledger entry")

    def load(path):
        if path.resolve() != path:
            raise ValueError("redirected HUB succession evidence")
        return read(path.read_bytes())

    binding = load(root / "bindings.json")
    active = load(renewal / "generation.json")
    fields = ("controller", "generation", "heartbeat")
    if (any(binding[key] != active[key] for key in fields)
            or binding["state"] != active["state"] or active["state"] != "active"
            or active["lanes"] != {key: slot["id"] for key, slot in binding["lanes"].items()}
            or (plan["hub"], plan["generation"]) != (active["controller"], active["generation"])):
        raise ValueError("archived migration must be read under the verified current HUB binding")
    origins = {(row.get("generation"), row.get("batch"), row.get("automation")) for row in anchors}
    if len(origins) != 1:
        raise ValueError("conflicting archived migration origins")
    origin, batch, heartbeat = origins.pop()
    if (batch, heartbeat) != (active["batch"], active["heartbeat"]):
        raise ValueError("legacy acceptance belongs to a different HUB succession")

    transfer = renewal / "transfer.md"
    if transfer.resolve() != transfer:
        raise ValueError("redirected HUB transfer ledger")
    lines = transfer.read_text(encoding="utf-8-sig").splitlines()
    generation, controller = active["generation"], active["controller"]
    seen = set()
    before = None
    while (generation, controller) != (origin, hub):
        if not CONTROL.fullmatch(generation) or generation in seen:
            raise ValueError("missing or cyclic HUB succession")
        seen.add(generation)
        folder = renewal / generation
        manual = load(folder / "manual.json")
        prior = load(folder / "prior-bindings.json")
        previous, turn = manual["predecessor"], manual["previous_turn"]
        if (not all(re.fullmatch(UUID, value) for value in (controller, previous, turn))
                or previous == controller
                or (manual["generation"], manual["controller"], manual["batch"], manual["automation"],
                    manual["event"], manual["status"], manual["source"])
                != (generation, controller, batch, heartbeat, "manual_takeover", "ACTIVE",
                    f"{generation}/manual.json")
                or (prior["controller"], prior["heartbeat"], prior["state"]) != (previous, heartbeat, "active")):
            raise ValueError("HUB takeover disagrees with its preceding binding")
        prefix = f"{batch} · {generation} "
        commit = [line for line in lines if prefix in line and f"({generation}/接续.md)" in line
                  and f"({generation}/status.md)" in line and ("完成交棒" in line or "交接完成" in line)]
        if (len(commit) != 1
                or not all(re.search(r"(?<![0-9a-f-])" + value + r"(?![0-9a-f-])", commit[0])
                           for value in (previous, controller, turn))):
            raise ValueError("HUB takeover has no unique matching original transfer entry")
        handed = datetime.fromisoformat(commit[0].split()[0])
        manual_at = datetime.fromisoformat(manual["at"])
        if (handed.tzinfo is None or manual_at.tzinfo is None or handed > manual_at
                or (before is not None and manual_at >= before)):
            raise ValueError("HUB succession timestamps are inconsistent")
        if before is None and (active["predecessor"], active["handoff_turn"], active["handover_at"]) != (
                previous, turn, commit[0].split()[0]):
            raise ValueError("current generation disagrees with its original transfer entry")
        before = handed
        generation, controller = prior["generation"], previous
    if before is not None and any(datetime.fromisoformat(row["at"]) >= before for row in anchors):
        raise ValueError("archived migration was not recorded before handing over")
