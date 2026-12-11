"""SQLite persistence for Auto-Research Dashboard reviews & annotations."""
from __future__ import annotations

from datetime import datetime, timezone, timedelta
from pathlib import Path
import sqlite3
from typing import Any

TZ_CST = timezone(timedelta(hours=8))
VALID_DECISIONS = {"pending", "approved", "revision", "hold", "rejected"}
VALID_PRIORITIES = {"", "P0", "P1", "P2"}


def now_cst() -> str:
    return datetime.now(TZ_CST).strftime("%Y-%m-%d %H:%M:%S")


class ReviewStore:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS reviews (
                    item_id TEXT PRIMARY KEY,
                    item_type TEXT NOT NULL DEFAULT 'idea',
                    decision TEXT NOT NULL DEFAULT 'pending',
                    priority TEXT NOT NULL DEFAULT '',
                    comment TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS review_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    item_id TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    priority TEXT NOT NULL DEFAULT '',
                    comment TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_review_logs_item ON review_logs(item_id, id DESC);
                """
            )

    def get_all(self) -> dict[str, dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM reviews ORDER BY updated_at DESC").fetchall()
            result: dict[str, dict[str, Any]] = {}
            for r in rows:
                result[r["item_id"]] = dict(r)
            return result

    def get_logs(self, item_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if item_id:
                rows = conn.execute(
                    "SELECT * FROM review_logs WHERE item_id = ? ORDER BY id DESC LIMIT ?",
                    (item_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM review_logs ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def upsert(
        self,
        item_id: str,
        item_type: str = "idea",
        decision: str = "pending",
        priority: str = "",
        comment: str = "",
    ) -> dict[str, Any]:
        item_id = item_id.strip()
        if not item_id:
            raise ValueError("item_id is required")
        decision = decision if decision in VALID_DECISIONS else "pending"
        priority = priority if priority in VALID_PRIORITIES else ""
        comment = (comment or "").strip()
        ts = now_cst()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO reviews (item_id, item_type, decision, priority, comment, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(item_id) DO UPDATE SET
                    item_type = excluded.item_type,
                    decision = excluded.decision,
                    priority = excluded.priority,
                    comment = excluded.comment,
                    updated_at = excluded.updated_at
                """,
                (item_id, item_type, decision, priority, comment, ts),
            )
            conn.execute(
                """
                INSERT INTO review_logs (item_id, decision, priority, comment, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (item_id, decision, priority, comment, ts),
            )
        return {
            "item_id": item_id,
            "item_type": item_type,
            "decision": decision,
            "priority": priority,
            "comment": comment,
            "updated_at": ts,
        }
