"""Tracing hooks. JsonlTracer works offline; LangfuseTracer activates only if configured.

LangfuseTracer is a thin, import-guarded adapter and is NOT exercised by the offline tests.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any


class JsonlTracer:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _write(self, obj: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")

    def span(self, run_id: str, name: str, data: dict[str, Any]) -> None:
        self._write({"ts": round(time.time(), 3), "run_id": run_id, "span": name, **data})

    def finish(self, run) -> None:
        self._write({"ts": round(time.time(), 3), "run_id": run.id, "span": "run", **run.summary()})


class LangfuseTracer:
    """Sends one trace per run to Langfuse (needs `pip install langfuse` and LANGFUSE_* env vars)."""

    def __init__(self):
        from langfuse import Langfuse  # type: ignore

        self.client = Langfuse()

    def span(self, run_id: str, name: str, data: dict[str, Any]) -> None:
        pass  # per-step spans omitted for brevity; the run summary carries step counts

    def finish(self, run) -> None:
        self.client.trace(id=run.id, name="agent_run", input=run.task, output=run.final_text,
                          metadata=run.summary())
        self.client.flush()


def tracer_from_env():
    if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        try:
            return LangfuseTracer()
        except ImportError:
            return None
    path = os.getenv("TRACE_FILE")
    return JsonlTracer(path) if path else None
