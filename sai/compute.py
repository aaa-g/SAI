"""Persist local inference benchmark results and compare them to the first run."""

from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import sqlite3
import sys
from typing import Optional


BENCHMARK_VERSION = "decode-v1"


@dataclass(frozen=True)
class BenchmarkRun:
    backend: str
    prompt_tokens: int
    prefill_seconds: float
    generated_tokens: int
    tokens_per_second: Optional[float]
    input_digest: str
    output_digest: str


def _history_path():
    if os.name == "nt":
        root = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        root = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
    return root / "sai" / "compute.sqlite3"


def _units(row, baseline):
    if (row["input_digest"], row["output_digest"]) != (
        baseline["input_digest"], baseline["output_digest"]
    ):
        return None
    return row["tps"] / baseline["tps"]


class ComputeTracker:
    def __init__(self, path=None):
        self.path = Path(path) if path is not None else _history_path()

    def _open(self):
        db = sqlite3.connect(str(self.path), timeout=5)
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def _baseline(db, version, profile):
        return db.execute(
            "SELECT * FROM runs WHERE version = ? AND profile = ? ORDER BY id LIMIT 1",
            (version, profile),
        ).fetchone()

    def record(self, run, label=""):
        if run.tokens_per_second is None:
            raise ValueError("A measurable decode rate is required.")
        if len(label) > 80 or (label and not label.isprintable()):
            raise ValueError("Use a benchmark label of up to 80 printable characters.")
        profile = " / ".join((run.backend, platform.system(), platform.machine(),
                              f"{platform.python_implementation()} {platform.python_version()}"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._open()) as db, db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS runs (
                    id INTEGER PRIMARY KEY,
                    version TEXT NOT NULL,
                    profile TEXT NOT NULL,
                    backend TEXT NOT NULL,
                    measured_at TEXT NOT NULL,
                    label TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL,
                    prefill_seconds REAL NOT NULL,
                    generated_tokens INTEGER NOT NULL,
                    tps REAL NOT NULL CHECK(tps > 0),
                    input_digest TEXT NOT NULL,
                    output_digest TEXT NOT NULL
                )
            """)
            cursor = db.execute("""
                INSERT INTO runs (
                    version, profile, backend, measured_at, label, prompt_tokens,
                    prefill_seconds, generated_tokens, tps, input_digest, output_digest
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (BENCHMARK_VERSION, profile, run.backend,
                  datetime.now(timezone.utc).isoformat(timespec="seconds"), label,
                  run.prompt_tokens, run.prefill_seconds, run.generated_tokens,
                  run.tokens_per_second, run.input_digest, run.output_digest))
            row = db.execute("SELECT * FROM runs WHERE id = ?", (cursor.lastrowid,)).fetchone()
            baseline = self._baseline(db, BENCHMARK_VERSION, profile)
            return _units(row, baseline), baseline["tps"], row["id"] == baseline["id"]

    def recent(self):
        if not self.path.is_file():
            return []
        with closing(self._open()) as db:
            rows = db.execute("SELECT * FROM runs ORDER BY id DESC LIMIT 10").fetchall()
            return [(row, _units(row, self._baseline(db, row["version"], row["profile"])))
                    for row in rows]
