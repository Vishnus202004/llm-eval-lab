"""SQLite storage: the call cache, runs, answers, scores and baselines."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .types import Generation

SCHEMA = """
CREATE TABLE IF NOT EXISTS cache (
  key TEXT PRIMARY KEY, text TEXT, latency_s REAL,
  input_tokens INTEGER, output_tokens INTEGER, created_at TEXT
);
CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY, created_at TEXT, status TEXT, is_demo INTEGER,
  dataset TEXT, dataset_hash TEXT, prompt TEXT, prompt_hash TEXT,
  judge TEXT, judge_id TEXT, models TEXT
);
CREATE TABLE IF NOT EXISTS answers (
  run_id TEXT, model TEXT, question_id TEXT, answer TEXT, contexts TEXT,
  latency_s REAL, input_tokens INTEGER, output_tokens INTEGER, cost_usd REAL,
  cached INTEGER, error TEXT, PRIMARY KEY (run_id, model, question_id)
);
CREATE TABLE IF NOT EXISTS scores (
  run_id TEXT, model TEXT, question_id TEXT, metric TEXT,
  value REAL, reason TEXT, error TEXT, PRIMARY KEY (run_id, model, question_id, metric)
);
CREATE TABLE IF NOT EXISTS baselines (dataset TEXT PRIMARY KEY, run_id TEXT);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """A new connection each time, so any thread can use the store.

        If another process is writing, SQLite waits for up to 30 seconds.
        """
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:  # commits on success, rolls back on error
                yield db
        finally:
            db.close()

    def _insert(self, table: str, row: dict[str, Any]) -> None:
        columns, marks = ", ".join(row), ", ".join("?" * len(row))
        with self._connect() as db:
            db.execute(f"INSERT OR REPLACE INTO {table} ({columns}) VALUES ({marks})", list(row.values()))

    def _rows(self, sql: str, *args: Any) -> list[dict[str, Any]]:
        with self._connect() as db:
            return [dict(row) for row in db.execute(sql, args)]

    # Cache
    def get_cached(self, key: str) -> Generation | None:
        rows = self._rows(
            "SELECT text, latency_s, input_tokens, output_tokens FROM cache WHERE key = ?", key
        )
        return Generation(**rows[0], cached=True) if rows else None

    def put_cached(self, key: str, result: Generation) -> None:
        self._insert("cache", {
            "key": key, "text": result.text, "latency_s": result.latency_s,
            "input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
            "created_at": now(),
        })

    # Runs
    def create_run(self, run: dict[str, Any]) -> None:
        self._insert("runs", run | {"models": json.dumps(run["models"]), "created_at": now()})

    def set_status(self, run_id: str, status: str) -> None:
        with self._connect() as db:
            db.execute("UPDATE runs SET status = ? WHERE id = ?", (status, run_id))

    def save_answer(self, row: dict[str, Any]) -> None:
        self._insert("answers", row | {"contexts": json.dumps(row["contexts"])})

    def save_score(self, row: dict[str, Any]) -> None:
        self._insert("scores", row)

    def list_runs(self) -> list[dict[str, Any]]:
        runs = self._rows("SELECT * FROM runs ORDER BY created_at DESC, rowid DESC")
        return [self._decode_run(run) for run in runs]

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        runs = self._rows("SELECT * FROM runs WHERE id = ?", run_id)
        return self._decode_run(runs[0]) if runs else None

    @staticmethod
    def _decode_run(run: dict[str, Any]) -> dict[str, Any]:
        return run | {"models": json.loads(run["models"]), "is_demo": bool(run["is_demo"])}

    def get_answers(self, run_id: str) -> list[dict[str, Any]]:
        rows = self._rows("SELECT * FROM answers WHERE run_id = ? ORDER BY rowid", run_id)
        return [r | {"contexts": json.loads(r["contexts"]), "cached": bool(r["cached"])} for r in rows]

    def get_scores(self, run_id: str) -> list[dict[str, Any]]:
        return self._rows("SELECT * FROM scores WHERE run_id = ? ORDER BY rowid", run_id)

    # Baselines
    def set_baseline(self, dataset: str, run_id: str) -> None:
        self._insert("baselines", {"dataset": dataset, "run_id": run_id})

    def get_baseline(self, dataset: str) -> str | None:
        rows = self._rows("SELECT run_id FROM baselines WHERE dataset = ?", dataset)
        return rows[0]["run_id"] if rows else None
