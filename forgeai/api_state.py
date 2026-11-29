"""Durable storage for FastAPI factory runs."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class FactoryRunStore:
    def __init__(self, database_path: Path) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS factory_runs (
                    id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    brief TEXT NOT NULL,
                    documents_dir TEXT NOT NULL,
                    output_dir TEXT NOT NULL,
                    questions_json TEXT NOT NULL DEFAULT '[]',
                    answers_json TEXT,
                    result_json TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def create(self, run_id: str, brief: str, documents_dir: Path, output_dir: Path) -> None:
        timestamp = utc_now()
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO factory_runs (
                    id, status, brief, documents_dir, output_dir, created_at, updated_at
                ) VALUES (?, 'preparing', ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    brief,
                    str(documents_dir),
                    str(output_dir),
                    timestamp,
                    timestamp,
                ),
            )

    def get(self, run_id: str) -> dict | None:
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM factory_runs WHERE id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        record = dict(row)
        for field in ("questions_json", "answers_json", "result_json"):
            raw = record.pop(field)
            key = field.removesuffix("_json")
            record[key] = json.loads(raw) if raw is not None else None
        return record

    def set_intake(self, run_id: str, questions: list[str]) -> None:
        if not self._update(
            "UPDATE factory_runs SET questions_json = ?, status = 'awaiting_answers', updated_at = ? "
            "WHERE id = ? AND status = 'preparing'",
            (json.dumps(questions), utc_now(), run_id),
        ):
            raise RuntimeError("Factory run intake state could not be saved.")

    def start_without_questions(self, run_id: str) -> bool:
        return self._update(
            "UPDATE factory_runs SET status = 'running', answers_json = '{}', updated_at = ? "
            "WHERE id = ? AND status = 'preparing'",
            (utc_now(), run_id),
        )

    def claim_answers(self, run_id: str, answers: dict | list) -> bool:
        return self._update(
            "UPDATE factory_runs SET status = 'running', answers_json = ?, updated_at = ? "
            "WHERE id = ? AND status = 'awaiting_answers'",
            (json.dumps(answers), utc_now(), run_id),
        )

    def complete(self, run_id: str, result: dict) -> None:
        if not self._update(
            "UPDATE factory_runs SET status = 'completed', result_json = ?, error = NULL, updated_at = ? "
            "WHERE id = ?",
            (json.dumps(result), utc_now(), run_id),
        ):
            raise RuntimeError("Factory run result could not be saved.")

    def fail(self, run_id: str, message: str) -> None:
        if not self._update(
            "UPDATE factory_runs SET status = 'failed', error = ?, updated_at = ? WHERE id = ?",
            (message, utc_now(), run_id),
        ):
            raise RuntimeError("Factory run failure state could not be saved.")

    def _update(self, statement: str, parameters: tuple) -> bool:
        with self._connection() as connection:
            cursor = connection.execute(statement, parameters)
            return cursor.rowcount == 1

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 30000")
        try:
            with connection:
                yield connection
        finally:
            connection.close()
