"""User feedback on answers (thumbs up/down + comment). Negative feedback is raw material for new eval cases."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path


class FeedbackLog:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.items: list[dict] = []
        self._lock = threading.Lock()
        if self.path and self.path.exists():
            self.items = [json.loads(l) for l in self.path.read_text(encoding="utf-8").splitlines() if l.strip()]

    def add(self, record: dict) -> dict:
        record = {"ts": round(time.time(), 3), **record}
        with self._lock:
            self.items.append(record)
            if self.path:
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def stats(self) -> dict:
        up = sum(1 for i in self.items if i["helpful"])
        down = len(self.items) - up
        return {"total": len(self.items), "helpful": up, "not_helpful": down,
                "helpful_rate": round(up / len(self.items), 3) if self.items else None,
                "recent_negative": [{"question": i.get("question"), "answer": i.get("answer"),
                                     "comment": i.get("comment", "")} for i in self.items if not i["helpful"]][-5:]}
