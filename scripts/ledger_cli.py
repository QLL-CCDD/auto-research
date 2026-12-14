#!/usr/bin/env python3
"""
Auto-Research Four-Way Ledger Atomic CLI (`ledger_cli.py`, PLAYBOOK v4.0)

目的：消除各对话反复 `read_file` 读取 >120KB 四份大台账的高额 Token 消耗与并发写冲突。
通过 `docs/ideas/.ledger.lock` 跨进程原子锁，一行命令完成对四份权威台账的查询、立项注册、状态更新与止损冻结，
并以无 BOM UTF-8 原子落盘后自动调用 `scripts/lint_repo_hygiene.py` 验证 100% 同步。

同步的四份台账：
  1. docs/ideas/master_idea_ledger.json
  2. dashboard/idea_tags.json
  3. docs/MASTER_IDEA_LEDGER.md
  4. docs/IDEA_TAXONOMY_AND_AUDIT_INDEX.md

用法示例：
  python scripts/ledger_cli.py status --active
  python scripts/ledger_cli.py status --id NV3-01
  python scripts/ledger_cli.py register --id NV1-09 --name "标题" --pool "NV1接触操控" \
      --primary-tag contact_ctrl --venue "RSS 2027 / IROS 2027" \
      --dir "experiments/nv1_xxx" --thesis "一句话核心命题" --conv 611b2586
  python scripts/ledger_cli.py update --id NV3-01 --level L2_PILOT_PASS --status PILOT_PASS_ACTIVE \
      --metrics "Tier-1 4090-C FP32: Ours 68.2% vs Veto1 54.1% (+14.1 pp)"
  python scripts/ledger_cli.py stop --id NV3-01 --reason "Tier-1 3D 闭环 48.0% <= Veto1 51.2% (-3.2 pp)" \
      --failure-code VETO1_TRIVIAL_BEATEN --fals-id FALS-37
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER_JSON = ROOT / "docs" / "ideas" / "master_idea_ledger.json"
TAGS_JSON = ROOT / "dashboard" / "idea_tags.json"
LEDGER_MD = ROOT / "docs" / "MASTER_IDEA_LEDGER.md"
TAXONOMY_MD = ROOT / "docs" / "IDEA_TAXONOMY_AND_AUDIT_INDEX.md"
LOCK_FILE = ROOT / "docs" / "ideas" / ".ledger.lock"

ALLOWED_ID_RE = re.compile(r"^(?:VLA|VAL|WILD|REF|BENCH|RUA|FRONTIER|W2|CA|BD|NV[0-9]+|RSS|IROS)-[0-9]+$")

TAG_TO_LABEL = {
    "noise_flow": "🌀噪声与流场",
    "perf_sys": "⚡性能与系统",
    "vision": "👁️视觉与感知",
    "contact_ctrl": "🤏接触与控制",
    "eval_safety": "🛡️安全与评测",
    "memory": "🧠记忆与长程",
    "rua_agent": "🤖代码代理RUA",
}
LABEL_TO_TAG = {v: k for k, v in TAG_TO_LABEL.items()}
CATEGORY_ORDER = [
    "noise_flow",
    "perf_sys",
    "vision",
    "contact_ctrl",
    "eval_safety",
    "memory",
    "rua_agent",
]


def _now_cst() -> str:
    tz = dt.timezone(dt.timedelta(hours=8))
    return dt.datetime.now(tz).strftime("%Y-%m-%d %H:%M CST")


def _clean_cell(text: str) -> str:
    """清理 Markdown 表格单元格中的换行与竖线，防止破坏表格列结构。"""
    s = str(text or "").replace("\r", " ").replace("\n", " ").replace("|", "/")
    return re.sub(r"\s+", " ", s).strip()


def _atomic_write_text(path: Path, content: str) -> None:
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, obj: dict) -> None:
    text = json.dumps(obj, ensure_ascii=False, indent=2) + "\n"
    _atomic_write_text(path, text)


@contextlib.contextmanager
def _ledger_lock(timeout_s: float = 20.0):
    LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_s
    acquired = False
    while time.monotonic() < deadline:
        try:
            fd = os.open(str(LOCK_FILE), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(f"pid={os.getpid()} ts={time.time()}\n")
            acquired = True
            break
        except FileExistsError:
            try:
                age = time.time() - LOCK_FILE.stat().st_mtime
                if age > 60.0:
                    LOCK_FILE.unlink(missing_ok=True)
                    continue
            except OSError:
                pass
            time.sleep(0.25)
    if not acquired:
        raise TimeoutError(f"无法在 {timeout_s}s 内获取四表锁: {LOCK_FILE}")
    try:
        yield
    finally:
        try:
            LOCK_FILE.unlink(missing_ok=True)
        except OSError:
            pass


def _resolve_tag(raw: str) -> str:
    s = raw.strip()
    if s in TAG_TO_LABEL:
        return s
    if s in LABEL_TO_TAG:
        return LABEL_TO_TAG[s]
    for k, label in TAG_TO_LABEL.items():
        if s in label:
            return k
    raise ValueError(f"未知分类标签 '{raw}'，可选: {', '.join(TAG_TO_LABEL.keys())}")


def _check_no_banned_terms(ledger: dict, *texts: str) -> None:
    banned = ledger.get("governance_policy", {}).get("banned_overclaim_terms", [])
    blob = "\n".join(str(t or "") for t in texts)
    for b in banned:
        if b and b in blob:
            raise ValueError(f"检测到违禁浮夸词 '{b}'（违反 PLAYBOOK v4.0 G25），拒绝写入台账")


def _tier_bucket(level: str) -> str:
    lv = str(level or "").upper()
    if lv.startswith("L5"):
        return "L5"
    if lv.startswith(("L3", "L4")):
        return "L3"
    if lv.startswith(("L1", "L2")):
        return "L1"
    return "L0"


def _format_master_md_row(idea: dict) -> str:
    lvl = _clean_cell(idea.get("evidence_level") or "L1_STAGED")
    iid = _clean_cell(idea["id"])
    name = _clean_cell(idea.get("name") or iid)
    conv = _clean_cell(idea.get("source_conv") or "auto")
    pool = _clean_cell(idea.get("pool") or "新前沿")
    cat = _clean_cell(idea.get("category") or "🤏接触与控制")
    verdict = _clean_cell(idea.get("sac_verdict") or idea.get("verdict") or lvl)
    live = _clean_cell(idea.get("live_status") or "")
    km = _clean_cell(idea.get("key_metrics") or "")
    metrics_col = f"{live} — {km}" if (live and km and km not in live) else (live or km or "待实测")
    flags = idea.get("sac_flags")
    if isinstance(flags, list):
        flags_str = "; ".join(str(x) for x in flags)
    else:
        flags_str = str(flags or "")
    fix_str = _clean_cell(idea.get("minimal_fix") or "按 PLAYBOOK v4.0 门禁推进")
    flags_clean = _clean_cell(flags_str) or "严守 PLAYBOOK v4.0 双路查重与冷水四问"
    audit_col = f"{flags_clean} **→ 处置**：{fix_str}"
    budget = _clean_cell(idea.get("budget_cny") or "¥0")
    return f"| `{lvl}` | **`{iid}`** | {name} | `{conv}` / {pool} | {cat} | **{verdict}** | {metrics_col} | {audit_col} | {budget} |"


def _sync_master_md(idea: dict) -> None:
    md_text = LEDGER_MD.read_text(encoding="utf-8")
    lines = md_text.splitlines()
    new_row = _format_master_md_row(idea)
    row_re = re.compile(rf"^\|\s*`L[0-5][^`]*`\s*\|\s*\*\*`{re.escape(idea['id'])}`\*\*\s*\|")

    replaced = False
    last_active_idx = None
    last_table_idx = None
    any_row_re = re.compile(r"^\|\s*`(L[0-5][^`]*)`\s*\|\s*\*\*`([A-Z0-9-]+)`\*\*\s*\|")

    for idx, line in enumerate(lines):
        if row_re.match(line):
            lines[idx] = new_row
            replaced = True
            break
        m = any_row_re.match(line)
        if m:
            last_table_idx = idx
            if not m.group(1).upper().startswith("L0"):
                last_active_idx = idx

    if not replaced:
        if last_table_idx is None:
            raise RuntimeError("docs/MASTER_IDEA_LEDGER.md 未找到台账表格行，无法安全插入")
        insert_after = (
            last_active_idx
            if (_tier_bucket(idea.get("evidence_level", "")) != "L0" and last_active_idx is not None)
            else last_table_idx
        )
        lines.insert(insert_after + 1, new_row)

    _atomic_write_text(LEDGER_MD, "\n".join(lines) + "\n")


def _sync_taxonomy_sec2(ledger: dict, tags: dict) -> None:
    """根据权威 JSON 重建 IDEA_TAXONOMY_AND_AUDIT_INDEX.md 第二节 7 大方向分布表的计数与反引号 ID 列表。"""
    md_text = TAXONOMY_MD.read_text(encoding="utf-8")
    if "## 二、" not in md_text or "## 三、" not in md_text:
        raise RuntimeError("docs/IDEA_TAXONOMY_AND_AUDIT_INDEX.md 缺少 '## 二、' 或 '## 三、' 锚点")

    assignments = tags.get("assignments", {})
    by_cat: dict[str, dict[str, list[str]]] = {
        c: {"L5": [], "L3": [], "L1": [], "L0": []} for c in CATEGORY_ORDER
    }
    for it in ledger.get("ideas", []):
        iid = it["id"]
        tinfo = assignments.get(iid, {})
        cat_key = tinfo.get("primary") or LABEL_TO_TAG.get(it.get("category", ""), "contact_ctrl")
        if cat_key not in by_cat:
            cat_key = "contact_ctrl"
        b = _tier_bucket(it.get("evidence_level", "L0"))
        by_cat[cat_key][b].append(iid)

    for c in CATEGORY_ORDER:
        for b in ("L5", "L3", "L1", "L0"):
            by_cat[c][b].sort()

    def _fmt_bucket(ids: list[str], bold_count: bool = True) -> str:
        if not ids:
            return "0"
        id_list = ", ".join(f"`{x}`" for x in ids)
        cnt = f"**{len(ids)}**" if bold_count else str(len(ids))
        return f"{cnt} ({id_list})"

    pre, rest = md_text.split("## 二、", 1)
    sec2, post = rest.split("## 三、", 1)
    sec2_lines = sec2.splitlines()

    total_all = sum(len(it_list) for c in by_cat.values() for it_list in c.values())
    tot_l5 = sum(len(by_cat[c]["L5"]) for c in CATEGORY_ORDER)
    tot_l3 = sum(len(by_cat[c]["L3"]) for c in CATEGORY_ORDER)
    tot_l1 = sum(len(by_cat[c]["L1"]) for c in CATEGORY_ORDER)
    tot_l0 = sum(len(by_cat[c]["L0"]) for c in CATEGORY_ORDER)

    new_sec2_lines = []
    for line in sec2_lines:
        stripped = line.strip()
        matched_cat = None
        for c in CATEGORY_ORDER:
            label = TAG_TO_LABEL[c]
            if stripped.startswith(f"| **{label}**"):
                matched_cat = c
                break
        if matched_cat is not None:
            parts = [p.strip() for p in stripped.strip("|").split("|")]
            note_col = parts[6] if len(parts) >= 7 else "保持 PLAYBOOK v4.0 门禁纳管。"
            buckets = by_cat[matched_cat]
            cat_total = sum(len(v) for v in buckets.values())
            label = TAG_TO_LABEL[matched_cat]
            rebuilt = (
                f"| **{label}** | **{cat_total}** | {_fmt_bucket(buckets['L5'])} | "
                f"{_fmt_bucket(buckets['L3'])} | {_fmt_bucket(buckets['L1'])} | "
                f"{_fmt_bucket(buckets['L0'])} | {note_col} |"
            )
            new_sec2_lines.append(rebuilt)
        elif stripped.startswith("| **全仓合计**"):
            parts = [p.strip() for p in stripped.strip("|").split("|")]
            note_col = parts[6] if len(parts) >= 7 else "100% 物理目录四表同步纳管"
            rebuilt = (
                f"| **全仓合计** | **{total_all}** | **{tot_l5}** (`sealed_vault={len(ledger.get('sealed_vault', []))}`) | "
                f"**{tot_l3}** | **{tot_l1}** | **{tot_l0}** | {note_col} |"
            )
            new_sec2_lines.append(rebuilt)
        else:
            new_sec2_lines.append(line)

    rebuilt_md = pre + "## 二、" + "\n".join(new_sec2_lines) + "\n## 三、" + post
    # 防止产生多余空行紧贴分隔线
    rebuilt_md = re.sub(r"\n{3,}## 三、", "\n\n## 三、", rebuilt_md)
    _atomic_write_text(TAXONOMY_MD, rebuilt_md if rebuilt_md.endswith("\n") else rebuilt_md + "\n")


def _refresh_tag_category_rates(ledger: dict, tags: dict) -> None:
    assignments = tags.get("assignments", {})
    idea_by_id = {it["id"]: it for it in ledger.get("ideas", [])}
    for cat in tags.get("categories", []):
        cid = cat.get("id")
        c_ids = [iid for iid, a in assignments.items() if a.get("primary") == cid and iid in idea_by_id]
        total = len(c_ids)
        active = sum(1 for iid in c_ids if _tier_bucket(idea_by_id[iid].get("evidence_level", "L0")) != "L0")
        l5 = sum(1 for iid in c_ids if _tier_bucket(idea_by_id[iid].get("evidence_level", "L0")) == "L5")
        pct = (100.0 * active / total) if total else 0.0
        cat["survival_rate"] = f"{active}/{total} active ({pct:.1f}%, L5={l5})"


def _run_linter(full_lint: bool = False) -> tuple[int, str]:
    cmd = [sys.executable, str(ROOT / "scripts" / "lint_repo_hygiene.py")]
    if not full_lint:
        cmd.append("--fast")
    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    out = (res.stdout + "\n" + res.stderr).strip()
    return res.returncode, out


def cmd_status(args: argparse.Namespace) -> int:
    ledger = json.loads(LEDGER_JSON.read_text(encoding="utf-8"))
    ideas = ledger.get("ideas", [])
    if args.id:
        target = next((x for x in ideas if x["id"] == args.id), None)
        if not target:
            print(f"NOT_FOUND: {args.id}")
            return 1
        if args.json:
            print(json.dumps(target, ensure_ascii=False, indent=2))
        else:
            print(
                f"[{target['id']}] {target.get('evidence_level')} | status={target.get('status')} | "
                f"cat={target.get('category')} | venue={target.get('target_venue')}\n"
                f"  name: {target.get('name')}\n"
                f"  verdict: {target.get('verdict') or target.get('sac_verdict')}\n"
                f"  metrics: {str(target.get('latest_metrics') or target.get('key_metrics') or '')[:240]}\n"
                f"  artifacts: {', '.join(target.get('artifacts', []))}"
            )
        return 0

    counts = {"L5": 0, "L3": 0, "L1": 0, "L0": 0}
    active_rows = []
    for it in ideas:
        b = _tier_bucket(it.get("evidence_level", "L0"))
        counts[b] += 1
        if b != "L0" or not args.active:
            if b != "L0":
                active_rows.append(
                    f"  - {it['id']:<8} [{it.get('evidence_level'):<10}] ({it.get('source_conv','?')}) {str(it.get('name',''))[:68]}"
                )
    print(
        f"LEDGER_SUMMARY total={len(ideas)} | L5={counts['L5']} L3/L4={counts['L3']} "
        f"L1/L2={counts['L1']} L0={counts['L0']} | updated={ledger.get('updated_at')}"
    )
    for r in active_rows:
        print(r)
    return 0


def cmd_register(args: argparse.Namespace) -> int:
    iid = args.id.strip()
    if not ALLOWED_ID_RE.match(iid):
        print(f"ERROR: 非法 ID '{iid}'，必须匹配 {ALLOWED_ID_RE.pattern}", file=sys.stderr)
        return 2
    primary_tag = _resolve_tag(args.primary_tag)
    sec_tags = [_resolve_tag(x) for x in args.sec_tags.split(",") if x.strip()] if args.sec_tags else []
    now = _now_cst()

    with _ledger_lock():
        ledger = json.loads(LEDGER_JSON.read_text(encoding="utf-8"))
        tags = json.loads(TAGS_JSON.read_text(encoding="utf-8"))
        _check_no_banned_terms(ledger, args.name, args.thesis, args.metrics, args.flags, args.verdict)

        existing = next((x for x in ledger["ideas"] if x["id"] == iid), None)
        if existing and not args.upsert:
            print(f"ERROR: ID '{iid}' 已存在于台账中（如需覆盖请用 update 或加 --upsert）", file=sys.stderr)
            return 1

        exp_dir = args.dir.strip().replace("\\", "/").rstrip("/")
        artifacts = []
        if exp_dir:
            artifacts.append(f"{exp_dir}/")
            if (ROOT / exp_dir / "novelty_audit_log.json").exists():
                artifacts.append(f"{exp_dir}/novelty_audit_log.json")
        if args.extra_artifacts:
            for a in args.extra_artifacts.split(","):
                a_clean = a.strip().replace("\\", "/")
                if a_clean and a_clean not in artifacts:
                    artifacts.append(a_clean)

        verdict_str = args.verdict or f"🟠 {args.level} ({args.status} · {args.venue})"
        metrics_str = args.metrics or "尚未上卡实测（零提前正向结果宣称）；已完成双路查重与 0-GPU 前置核验"
        idea_obj = {
            "id": iid,
            "name": args.name.strip(),
            "pool": args.pool.strip(),
            "category": TAG_TO_LABEL[primary_tag],
            "sub_categories": [TAG_TO_LABEL[s] for s in sec_tags],
            "source_conv": (args.conv or "auto")[:8],
            "target_venue": args.venue.strip(),
            "icml_fit": args.icml_fit,
            "icml_5wk": args.icml_5wk,
            "live_status": f"🟠 {args.level}（{metrics_str}）",
            "sac_verdict": verdict_str,
            "verdict": verdict_str,
            "status": args.status,
            "sac_status": args.status,
            "evidence_level": args.level,
            "core_thesis": args.thesis.strip(),
            "key_metrics": metrics_str,
            "latest_metrics": metrics_str,
            "sac_flags": args.flags or "严守 PLAYBOOK v4.0 双路查重、严格 FP32、同卡全臂配对与冷水四问披露",
            "minimal_fix": args.fix or f"在 {exp_dir or 'experiments/'} 完成严格 FP32 Tier-1 脚本过 audit_preflight (0 ERROR) 后上卡验证",
            "budget_cny": args.budget or "¥0（待跑 Tier-1）",
            "artifacts": artifacts,
        }

        if existing:
            idx = ledger["ideas"].index(existing)
            ledger["ideas"][idx] = idea_obj
        else:
            ledger["ideas"].append(idea_obj)
        ledger["updated_at"] = now

        kw = [x.strip() for x in (args.keywords or args.name[:24]).split(",") if x.strip()][:5]
        tags.setdefault("assignments", {})[iid] = {
            "primary": primary_tag,
            "secondary": sec_tags,
            "keywords": kw,
            "evidence_tier": "L0" if _tier_bucket(args.level) == "L0" else args.level,
            "paradigm_type": args.paradigm,
            "failure_code": args.failure_code,
        }
        tags["updated_at"] = now
        _refresh_tag_category_rates(ledger, tags)

        _atomic_write_json(LEDGER_JSON, ledger)
        _atomic_write_json(TAGS_JSON, tags)
        _sync_master_md(idea_obj)
        _sync_taxonomy_sec2(ledger, tags)

        rc, lint_out = _run_linter(full_lint=bool(getattr(args, "full_lint", False)))

    print(f"LEDGER_REGISTERED id={iid} total={len(ledger['ideas'])} lint_rc={rc}")
    for line in lint_out.splitlines():
        if line.startswith(("LINT_PASS", "LINT_FAIL", "  -")):
            print(line)
    return rc


def cmd_update(args: argparse.Namespace) -> int:
    iid = args.id.strip()
    now = _now_cst()
    with _ledger_lock():
        ledger = json.loads(LEDGER_JSON.read_text(encoding="utf-8"))
        tags = json.loads(TAGS_JSON.read_text(encoding="utf-8"))
        _check_no_banned_terms(
            ledger, args.verdict, args.live_status, args.metrics, args.latest_metrics, args.flags, args.fix
        )

        idea_obj = next((x for x in ledger["ideas"] if x["id"] == iid), None)
        if not idea_obj:
            print(f"ERROR: 未找到 ID '{iid}'", file=sys.stderr)
            return 1

        if args.level:
            idea_obj["evidence_level"] = args.level
        if args.status:
            idea_obj["status"] = args.status
            idea_obj["sac_status"] = args.status
        if args.verdict:
            idea_obj["verdict"] = args.verdict
            idea_obj["sac_verdict"] = args.verdict
        if args.live_status:
            idea_obj["live_status"] = args.live_status
        if args.metrics:
            idea_obj["key_metrics"] = args.metrics
            if not args.latest_metrics:
                idea_obj["latest_metrics"] = args.metrics
        if args.latest_metrics:
            idea_obj["latest_metrics"] = args.latest_metrics
        if args.flags:
            idea_obj["sac_flags"] = args.flags
        if args.fix:
            idea_obj["minimal_fix"] = args.fix
        if args.budget:
            idea_obj["budget_cny"] = args.budget
        if args.venue:
            idea_obj["target_venue"] = args.venue
        if args.add_artifact:
            for a in args.add_artifact.split(","):
                ac = a.strip().replace("\\", "/")
                if ac and ac not in idea_obj.setdefault("artifacts", []):
                    idea_obj["artifacts"].append(ac)

        t_entry = tags.setdefault("assignments", {}).setdefault(
            iid,
            {
                "primary": LABEL_TO_TAG.get(idea_obj.get("category", ""), "contact_ctrl"),
                "secondary": [],
                "keywords": [iid],
                "evidence_tier": idea_obj.get("evidence_level", "L1_STAGED"),
                "paradigm_type": "T1_THEORY_ZERO_TRAIN",
                "failure_code": "NONE",
            },
        )
        if args.level:
            t_entry["evidence_tier"] = "L0" if _tier_bucket(args.level) == "L0" else args.level
        if args.failure_code:
            t_entry["failure_code"] = args.failure_code

        ledger["updated_at"] = now
        tags["updated_at"] = now
        _refresh_tag_category_rates(ledger, tags)

        _atomic_write_json(LEDGER_JSON, ledger)
        _atomic_write_json(TAGS_JSON, tags)
        _sync_master_md(idea_obj)
        _sync_taxonomy_sec2(ledger, tags)

        rc, lint_out = _run_linter(full_lint=bool(getattr(args, "full_lint", False)))

    print(f"LEDGER_UPDATED id={iid} level={idea_obj.get('evidence_level')} lint_rc={rc}")
    for line in lint_out.splitlines():
        if line.startswith(("LINT_PASS", "LINT_FAIL", "  -")):
            print(line)
    return rc


def cmd_stop(args: argparse.Namespace) -> int:
    iid = args.id.strip()
    now = _now_cst()
    fals_suffix = f" ({args.fals_id})" if args.fals_id else ""
    reason = args.reason.strip()

    with _ledger_lock():
        ledger = json.loads(LEDGER_JSON.read_text(encoding="utf-8"))
        tags = json.loads(TAGS_JSON.read_text(encoding="utf-8"))
        _check_no_banned_terms(ledger, reason)

        idea_obj = next((x for x in ledger["ideas"] if x["id"] == iid), None)
        if not idea_obj:
            print(f"ERROR: 未找到 ID '{iid}'", file=sys.stderr)
            return 1

        lvl = args.level or "L0_FALSIFIED"
        idea_obj["evidence_level"] = lvl
        idea_obj["status"] = "FALSIFIED_STOPPED"
        idea_obj["sac_status"] = lvl
        stop_headline = f"⛔ {lvl} 诚实止损{fals_suffix}：{reason}"
        idea_obj["live_status"] = stop_headline
        idea_obj["verdict"] = f"④彻底止损 ({lvl}{fals_suffix} · {args.failure_code})"
        idea_obj["sac_verdict"] = idea_obj["verdict"]
        idea_obj["latest_metrics"] = stop_headline
        if args.metrics:
            idea_obj["key_metrics"] = args.metrics
        idea_obj["minimal_fix"] = f"已诚实止损结案{fals_suffix}，严禁继续扩跑耗卡"
        if args.budget:
            idea_obj["budget_cny"] = args.budget

        # 自动在绑定的物理实验目录补齐合规 STOP_NOTE.md（如尚未创建）
        for art in list(idea_obj.get("artifacts", [])):
            parts = str(art).replace("\\", "/").split("/")
            if len(parts) >= 2 and parts[0] in ("experiments", "ideas"):
                d_rel = f"{parts[0]}/{parts[1]}"
                d_abs = ROOT / d_rel
                if d_abs.is_dir():
                    sn = d_abs / "STOP_NOTE.md"
                    if not sn.exists():
                        sn_body = (
                            f"> **[SAC 审计状态声明 · {lvl} 科学止损冻结]** 本课题 `{iid}` 已于 `{now}` 止损结案{fals_suffix}，严禁重启耗卡。\n\n"
                            f"# `{iid}` 止损归档说明\n\n"
                            f"- **止损等级**：`{lvl}` (`{args.failure_code}`)\n"
                            f"- **核心铁证**：{reason}\n"
                        )
                        _atomic_write_text(sn, sn_body)
                    sn_rel = f"{d_rel}/STOP_NOTE.md"
                    if sn_rel not in idea_obj["artifacts"]:
                        idea_obj["artifacts"].append(sn_rel)

        t_entry = tags.setdefault("assignments", {}).setdefault(
            iid,
            {
                "primary": LABEL_TO_TAG.get(idea_obj.get("category", ""), "contact_ctrl"),
                "secondary": [],
                "keywords": [iid],
                "evidence_tier": "L0",
                "paradigm_type": "T1_THEORY_ZERO_TRAIN",
                "failure_code": args.failure_code,
            },
        )
        t_entry["evidence_tier"] = "L0"
        t_entry["failure_code"] = args.failure_code

        ledger["updated_at"] = now
        tags["updated_at"] = now
        _refresh_tag_category_rates(ledger, tags)

        _atomic_write_json(LEDGER_JSON, ledger)
        _atomic_write_json(TAGS_JSON, tags)
        _sync_master_md(idea_obj)
        _sync_taxonomy_sec2(ledger, tags)

        rc, lint_out = _run_linter(full_lint=bool(getattr(args, "full_lint", False)))

    print(f"LEDGER_STOPPED id={iid} level={lvl} code={args.failure_code} lint_rc={rc}")
    for line in lint_out.splitlines():
        if line.startswith(("LINT_PASS", "LINT_FAIL", "  -")):
            print(line)
    return rc


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Auto-Research 四表原子同步 CLI（免读 120KB 大台账）")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("status", help="单屏查询全仓现役摘要或单个 ID 详情（<500 字符）")
    ps.add_argument("--id", help="指定查询的课题 ID（如 NV3-01）")
    ps.add_argument("--active", action="store_true", help="仅列出非 L0 的现役/排队课题")
    ps.add_argument("--json", action="store_true", help="以 JSON 输出单条记录")
    ps.set_defaults(func=cmd_status)

    pr = sub.add_parser("register", help="原子注册新课题并同步四表 + 运行 lint_repo_hygiene")
    pr.add_argument("--id", required=True, help="新课题编号，如 NV1-09 / NV3-02 / RSS-01")
    pr.add_argument("--name", required=True, help="课题中英文简称与标题")
    pr.add_argument("--pool", required=True, help="来源池名称，如 NV1接触操控蓝海")
    pr.add_argument("--primary-tag", required=True, help="主分类: noise_flow|perf_sys|vision|contact_ctrl|eval_safety|memory|rua_agent")
    pr.add_argument("--sec-tags", default="", help="副分类逗号分隔（可选）")
    pr.add_argument("--venue", default="ICML 2027 / RSS 2027 / IROS 2027", help="目标顶会")
    pr.add_argument("--dir", required=True, help="绑定物理目录，如 experiments/nv1_xxx")
    pr.add_argument("--thesis", required=True, help="一句话核心命题")
    pr.add_argument("--metrics", default="", help="0-GPU/CPU 前置验算指标摘要")
    pr.add_argument("--flags", default="", help="必引近邻与必配对照护栏")
    pr.add_argument("--fix", default="", help="下一步最小验证动作")
    pr.add_argument("--verdict", default="", help="当前裁决简述")
    pr.add_argument("--budget", default="¥0（待跑 Tier-1）", help="算力预算说明")
    pr.add_argument("--conv", default="auto", help="所属对话前 8 位 ID")
    pr.add_argument("--level", default="L1_STAGED", help="证据等级，默认 L1_STAGED")
    pr.add_argument("--status", default="L1_STAGED", help="状态码，默认 L1_STAGED")
    pr.add_argument("--paradigm", default="T1_THEORY_ZERO_TRAIN", help="范式类型")
    pr.add_argument("--failure-code", default="NONE", help="标签库状态码，默认 NONE")
    pr.add_argument("--keywords", default="", help="逗号分隔关键词（最多5个）")
    pr.add_argument("--extra-artifacts", default="", help="额外绑定文件路径，逗号分隔")
    pr.add_argument("--icml-fit", type=int, default=4)
    pr.add_argument("--icml-5wk", type=int, default=4)
    pr.add_argument("--upsert", action="store_true", help="若 ID 已存在则覆盖")
    pr.add_argument("--full-lint", action="store_true", help="强制跑全仓慢速完整 lint（默认跑 <0.5s --fast 四表+黑户校验）")
    pr.set_defaults(func=cmd_register)

    pu = sub.add_parser("update", help="原子更新已有课题的等级/指标/状态并同步四表")
    pu.add_argument("--id", required=True)
    pu.add_argument("--level", default="")
    pu.add_argument("--status", default="")
    pu.add_argument("--verdict", default="")
    pu.add_argument("--live-status", default="")
    pu.add_argument("--metrics", default="")
    pu.add_argument("--latest-metrics", default="")
    pu.add_argument("--flags", default="")
    pu.add_argument("--fix", default="")
    pu.add_argument("--budget", default="")
    pu.add_argument("--venue", default="")
    pu.add_argument("--add-artifact", default="")
    pu.add_argument("--failure-code", default="")
    pu.add_argument("--full-lint", action="store_true", help="强制跑全仓慢速完整 lint")
    pu.set_defaults(func=cmd_update)

    px = sub.add_parser("stop", help="原子止损冻结课题（自动置 L0 + 补 STOP_NOTE.md + 同步四表）")
    px.add_argument("--id", required=True)
    px.add_argument("--reason", required=True, help="一句话止损实测铁证")
    px.add_argument("--failure-code", default="VETO4_NO_VANILLA_GAIN", help="死因归因码")
    px.add_argument("--fals-id", default="", help="关联证伪编号，如 FALS-37")
    px.add_argument("--level", default="L0_FALSIFIED", help="L0_FALSIFIED 或 L0_STOPPED")
    px.add_argument("--metrics", default="", help="可选补充详细实验数据")
    px.add_argument("--budget", default="", help="已消耗算力说明")
    px.add_argument("--full-lint", action="store_true", help="强制跑全仓慢速完整 lint")
    px.set_defaults(func=cmd_stop)

    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
