"""SQLite persistence for the audit log, approval queue and run history.

SQLite keeps the project dependency-free; the interface is small so it can be swapped for Postgres.
Writes are write-through: in-memory objects stay the source of truth for speed, the DB makes
a restart survivable (pending approvals and the audit trail are not lost).
"""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS audit (id INTEGER PRIMARY KEY AUTOINCREMENT, entry TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS approvals (id TEXT PRIMARY KEY, item TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, summary TEXT NOT NULL);
"""


class SQLiteStore:
    def __init__(self, path: str | Path):
        self.path = str(path)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def _exec(self, sql: str, params: tuple = ()) -> None:
        with self._lock:
            self._conn.execute(sql, params)
            self._conn.commit()

    def _all(self, sql: str) -> list[tuple]:
        with self._lock:
            return self._conn.execute(sql).fetchall()

    # audit
    def add_audit(self, entry: dict[str, Any]) -> None:
        self._exec("INSERT INTO audit(entry) VALUES (?)", (json.dumps(entry, ensure_ascii=False, default=str),))

    def load_audit(self) -> list[dict[str, Any]]:
        return [json.loads(r[0]) for r in self._all("SELECT entry FROM audit ORDER BY id")]

    # approvals
    def save_approval(self, item: dict[str, Any]) -> None:
        self._exec("INSERT OR REPLACE INTO approvals(id, item) VALUES (?, ?)",
                   (item["id"], json.dumps(item, ensure_ascii=False, default=str)))

    def load_approvals(self) -> list[dict[str, Any]]:
        return [json.loads(r[0]) for r in self._all("SELECT item FROM approvals")]

    # runs
    def save_run(self, summary: dict[str, Any]) -> None:
        self._exec("INSERT OR REPLACE INTO runs(id, summary) VALUES (?, ?)",
                   (summary["id"], json.dumps(summary, ensure_ascii=False, default=str)))

    def load_runs(self) -> list[dict[str, Any]]:
        return [json.loads(r[0]) for r in self._all("SELECT summary FROM runs")]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
