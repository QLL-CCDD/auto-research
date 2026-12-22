"""Auto-Research Visual Supervision & Idea Review Server (127.0.0.1:8768)."""
from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib
import json
import mimetypes
from pathlib import Path
import sys
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

DASH_DIR = Path(__file__).resolve().parent
REPO_ROOT = DASH_DIR.parent
STATIC_DIR = DASH_DIR / "static"
DB_PATH = DASH_DIR / "reviews.db"

sys.path.insert(0, str(DASH_DIR))
import parser as repo_parser  # noqa: E402
from reviews_db import ReviewStore  # noqa: E402
from good_papers_api import GoodPapersIndex  # noqa: E402

_PARSER_MTIME = (DASH_DIR / "parser.py").stat().st_mtime if (DASH_DIR / "parser.py").exists() else 0.0
GOOD_PAPERS = GoodPapersIndex(REPO_ROOT)

ALLOWED_EXTS = {
    ".pdf", ".png", ".jpg", ".jpeg", ".svg", ".webp",
    ".md", ".txt", ".json", ".tex", ".bib", ".py", ".sh", ".yaml", ".yml", ".html",
}

STORE = ReviewStore(DB_PATH)


def _safe_repo_path(rel_path: str) -> Path | None:
    if not rel_path:
        return None
    clean = rel_path.replace("\\", "/").lstrip("/")
    try:
        candidate = (REPO_ROOT / clean).resolve()
        candidate.relative_to(REPO_ROOT.resolve())
    except Exception:
        return None
    if not candidate.exists() or not candidate.is_file():
        return None
    if candidate.suffix.lower() not in ALLOWED_EXTS:
        return None
    return candidate


def _summarize_json(data: Any, depth: int = 0) -> Any:
    if depth >= 3:
        if isinstance(data, list):
            return f"<List len={len(data)}>"
        if isinstance(data, dict):
            return f"<Dict keys={len(data)}>"
        return data
    if isinstance(data, dict):
        out = {}
        for idx, (k, v) in enumerate(data.items()):
            if idx >= 40:
                out["..."] = f"({len(data) - 40} more keys)"
                break
            if k == "episodes" and isinstance(v, list):
                out[k] = f"<{len(v)} episode records>"
            elif k in {"raw", "raw_records"} and isinstance(v, (list, dict)):
                out[k] = f"<{type(v).__name__} len={len(v)}>"
            else:
                out[k] = _summarize_json(v, depth + 1)
        return out
    if isinstance(data, list):
        if len(data) > 12:
            return [_summarize_json(x, depth + 1) for x in data[:8]] + [f"... ({len(data) - 8} more items)"]
        return [_summarize_json(x, depth + 1) for x in data]
    return data


class DashboardHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Quiet logging for clean console output
        pass

    def _send_bytes(self, body: bytes, content_type: str, status: int = 200, extra_headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, payload: Any, status: int = 200) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(raw, "application/json; charset=utf-8", status=status)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0 or length > 2_000_000:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        qs = parse_qs(parsed.query)

        if path == "/api/health":
            self._send_json({"ok": True, "repo_root": str(REPO_ROOT)})
            return

        if path == "/api/good-papers/stats":
            try:
                self._send_json(GOOD_PAPERS.get_stats())
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=500)
            return

        if path == "/api/good-papers/list":
            try:
                scope = (qs.get("scope") or ["all"])[0]
                area = (qs.get("area") or [""])[0]
                sub_domain = (qs.get("sub_domain") or [""])[0]
                min_score = float((qs.get("min_score") or ["3.0"])[0])
                q = (qs.get("q") or [""])[0]
                sort = (qs.get("sort") or ["curated_score"])[0]
                page = int((qs.get("page") or ["1"])[0])
                page_size = int((qs.get("page_size") or ["24"])[0])
                ids_raw = (qs.get("ids") or [None])[0]
                ids = [x for x in ids_raw.split(",") if x] if ids_raw is not None else None
                res = GOOD_PAPERS.query_list(
                    scope=scope,
                    area=area,
                    sub_domain=sub_domain,
                    min_score=min_score,
                    q=q,
                    sort=sort,
                    ids=ids,
                    page=page,
                    page_size=page_size,
                )
                self._send_json(res)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=500)
            return

        if path == "/api/good-papers/detail":
            pid = (qs.get("id") or [""])[0].strip()
            paper = GOOD_PAPERS.get_detail(pid) if pid else None
            if not paper:
                self._send_json({"ok": False, "error": "Paper not found"}, status=404)
                return
            self._send_json({"ok": True, "paper": paper})
            return

        if path == "/api/snapshot":
            try:
                global _PARSER_MTIME
                p_file = DASH_DIR / "parser.py"
                if p_file.exists():
                    cur_m = p_file.stat().st_mtime
                    if cur_m != _PARSER_MTIME:
                        importlib.reload(repo_parser)
                        _PARSER_MTIME = cur_m
                reviews = STORE.get_all()
                snap = repo_parser.build_snapshot(REPO_ROOT, reviews)
                self._send_json(snap)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=500)
            return

        if path == "/api/review-logs":
            item_id = (qs.get("item_id") or [None])[0]
            limit = int((qs.get("limit") or ["40"])[0])
            self._send_json({"ok": True, "logs": STORE.get_logs(item_id=item_id, limit=min(limit, 200))})
            return

        if path == "/api/json-preview":
            rel = (qs.get("path") or [""])[0]
            fp = _safe_repo_path(rel)
            if not fp or fp.suffix.lower() != ".json":
                self._send_json({"ok": False, "error": "Invalid or missing JSON file"}, status=404)
                return
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
                self._send_json(
                    {
                        "ok": True,
                        "path": rel,
                        "size_kb": round(fp.stat().st_size / 1024, 1),
                        "summary": _summarize_json(data),
                    }
                )
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=500)
            return

        if path == "/api/file":
            rel = (qs.get("path") or [""])[0]
            fp = _safe_repo_path(rel)
            if not fp:
                self._send_json({"ok": False, "error": "File not found or not allowed"}, status=404)
                return
            ctype, _ = mimetypes.guess_type(str(fp))
            if fp.suffix.lower() in {".md", ".tex", ".bib", ".py", ".sh", ".yaml", ".yml", ".txt"}:
                ctype = "text/plain; charset=utf-8"
            elif fp.suffix.lower() == ".json":
                ctype = "application/json; charset=utf-8"
            elif not ctype:
                ctype = "application/octet-stream"
            data = fp.read_bytes()
            extra = {"Content-Disposition": f'inline; filename="{fp.name}"'} if fp.suffix.lower() == ".pdf" else None
            self._send_bytes(data, ctype, extra_headers=extra)
            return

        if path == "/api/transit":
            name = (qs.get("name") or [""])[0]
            if not name or "/" in name or "\\" in name or not name.endswith(".html"):
                self._send_json({"ok": False, "error": "Invalid report name"}, status=400)
                return
            fp = repo_parser.REPORT_TRANSIT_DIR / name
            if not fp.exists() or not fp.is_file():
                self._send_json({"ok": False, "error": "Transit report not found"}, status=404)
                return
            self._send_bytes(fp.read_bytes(), "text/html; charset=utf-8")
            return

        # Static files
        if path in {"/", "/index.html"}:
            target = STATIC_DIR / "index.html"
        elif path.startswith("/static/"):
            rel_s = path[len("/static/"):]
            target = (STATIC_DIR / rel_s).resolve()
            try:
                target.relative_to(STATIC_DIR.resolve())
            except Exception:
                self._send_json({"ok": False, "error": "Forbidden"}, status=403)
                return
        else:
            self._send_json({"ok": False, "error": "Not found"}, status=404)
            return

        if not target.exists() or not target.is_file():
            self._send_json({"ok": False, "error": "Static asset missing"}, status=404)
            return
        ctype, _ = mimetypes.guess_type(str(target))
        if target.suffix == ".js":
            ctype = "application/javascript; charset=utf-8"
        elif target.suffix == ".css":
            ctype = "text/css; charset=utf-8"
        elif target.suffix == ".html":
            ctype = "text/html; charset=utf-8"
        self._send_bytes(target.read_bytes(), ctype or "application/octet-stream")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path == "/api/review":
            try:
                body = self._read_json_body()
                saved = STORE.upsert(
                    item_id=str(body.get("item_id", "")),
                    item_type=str(body.get("item_type", "idea")),
                    decision=str(body.get("decision", "pending")),
                    priority=str(body.get("priority", "")),
                    comment=str(body.get("comment", "")),
                )
                logs = STORE.get_logs(item_id=saved["item_id"], limit=10)
                self._send_json({"ok": True, "review": saved, "logs": logs})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)
            return

        if path == "/api/tags":
            try:
                body = self._read_json_body()
                item_id = str(body.get("item_id", "")).strip()
                primary = str(body.get("primary", "")).strip()
                secondary = body.get("secondary") or []
                if not item_id:
                    raise ValueError("item_id is required")
                tags_path = DASH_DIR / "idea_tags.json"
                data = json.loads(tags_path.read_text(encoding="utf-8")) if tags_path.exists() else {"categories": [], "assignments": {}}
                valid_ids = {c["id"] for c in data.get("categories") or []}
                if primary and primary not in valid_ids:
                    raise ValueError(f"Unknown primary category: {primary}")
                clean_sec = [s for s in secondary if isinstance(s, str) and s in valid_ids and s != primary]
                prev = (data.get("assignments") or {}).get(item_id, {})
                data.setdefault("assignments", {})[item_id] = {
                    "primary": primary,
                    "secondary": clean_sec,
                    "keywords": prev.get("keywords") or [],
                }
                tags_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                self._send_json({"ok": True, "item_id": item_id, "assignment": data["assignments"][item_id]})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)
            return

        if path == "/api/good-papers/delete":
            try:
                body = self._read_json_body()
                pid = str(body.get("id", "")).strip()
                if not pid:
                    raise ValueError("id is required")
                res = GOOD_PAPERS.delete_paper(pid)
                self._send_json(res, status=200 if res.get("ok") else 404)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)
            return

        if path == "/api/good-papers/restore":
            try:
                body = self._read_json_body()
                pid = str(body.get("id", "")).strip() or None
                restore_all = bool(body.get("all", False))
                res = GOOD_PAPERS.restore_paper(paper_id=pid, restore_all=restore_all)
                self._send_json(res)
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)
            return

        self._send_json({"ok": False, "error": "Not found"}, status=HTTPStatus.NOT_FOUND)


def main() -> None:
    ap = argparse.ArgumentParser(description="Auto-Research Visual Supervision Dashboard")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8768)
    args = ap.parse_args()

    ThreadingHTTPServer.allow_reuse_address = False
    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    print(f"Auto-Research Dashboard running at http://{args.host}:{args.port} (repo: {REPO_ROOT})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
