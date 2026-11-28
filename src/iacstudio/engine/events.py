"""Structured progress events (JSON Lines). Consumed by the GUI, locally or over SSH."""

from __future__ import annotations

import json
import math
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np


def _clean(obj: Any):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if math.isnan(v) or math.isinf(v) else v
    if isinstance(obj, np.integer):
        return int(obj)
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return _clean(obj.item())
        except (ValueError, RuntimeError):
            pass
    return obj


class EventLogger:
    def __init__(self, path: str | Path | None = None, echo: bool = True, context: dict | None = None):
        self.path = Path(path) if path else None
        self.echo = echo
        self.context = dict(context or {})
        self._lock = threading.Lock()
        self._fh = None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(self.path, "a", buffering=1)

    def child(self, **context) -> EventLogger:
        other = EventLogger.__new__(EventLogger)
        other.path, other.echo, other._lock, other._fh = self.path, self.echo, self._lock, self._fh
        other.context = {**self.context, **context}
        return other

    def emit(self, type: str, **data) -> None:  # noqa: A002
        record = {"time": time.time(), "type": type, **self.context, **_clean(data)}
        line = json.dumps(record)
        with self._lock:
            if self._fh:
                self._fh.write(line + "\n")
        if self.echo:
            if type == "log":
                print(f"[{record.get('variant', '-')}] {data.get('message', '')}", file=sys.stderr, flush=True)
            elif type in ("epoch", "stage_start", "stage_end", "error", "prune", "study_end"):
                short = {k: v for k, v in record.items() if k not in ("time", "importance", "alpha_mask", "beta_mask", "edges")}
                print(json.dumps(short)[:400], file=sys.stderr, flush=True)

    def log(self, message: str, **data) -> None:
        self.emit("log", message=message, **data)

    def close(self) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None


def read_events(path: str | Path) -> list[dict]:
    out = []
    p = Path(path)
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out
