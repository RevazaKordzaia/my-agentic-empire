"""Append-only audit trail. Every decision the control plane makes lands here."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any


class AuditLog:
    def __init__(self, path: str | Path | None = None, store=None):
        self.path = Path(path) if path else None
        self.store = store
        self.events: list[dict[str, Any]] = store.load_audit() if store else []
        self._lock = threading.Lock()

    def record(self, run_id: str, event: str, **data: Any) -> dict[str, Any]:
        entry = {"ts": round(time.time(), 3), "run_id": run_id, "event": event, **data}
        with self._lock:
            self.events.append(entry)
            if self.store:
                self.store.add_audit(entry)
            if self.path:
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        return entry

    def for_run(self, run_id: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e["run_id"] == run_id]

    def count(self, event: str, run_id: str | None = None) -> int:
        return sum(1 for e in self.events if e["event"] == event and (run_id is None or e["run_id"] == run_id))
