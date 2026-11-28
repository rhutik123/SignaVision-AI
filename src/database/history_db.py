"""Parameterized SQLite storage for SignaVision AI prediction history."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from config.settings import get_settings


class PredictionHistoryDB:
    """Manages local SQLite prediction history without storing uploaded image bytes."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path else get_settings().database_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_utc TEXT NOT NULL,
                    predicted_class_id INTEGER NOT NULL,
                    predicted_class_name TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    top_3_json TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    image_dimensions TEXT
                )
                """
            )

    def insert_prediction(
        self,
        prediction: dict[str, Any],
        model_version: str = "0.1.0",
        image_dimensions: str | None = None,
    ) -> int:
        """Insert a genuine prediction record and return its new row ID."""
        top_3_json = json.dumps(prediction.get("top_3", []))
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO predictions (
                    timestamp_utc,
                    predicted_class_id,
                    predicted_class_name,
                    confidence,
                    top_3_json,
                    model_name,
                    model_version,
                    image_dimensions
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(prediction["timestamp_utc"]),
                    int(prediction["predicted_class_id"]),
                    str(prediction["predicted_class_name"]),
                    float(prediction["confidence"]),
                    top_3_json,
                    str(prediction.get("model_id", "SignaVision_Custom_CNN")),
                    str(model_version),
                    image_dimensions,
                ),
            )
            return int(cursor.lastrowid)

    def get_history(
        self,
        search_query: str = "",
        class_id: int | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Retrieve prediction records sorted newest-first with optional filters."""
        clauses: list[str] = []
        params: list[Any] = []

        if search_query.strip():
            q = f"%{search_query.strip()}%"
            clauses.append("(predicted_class_name LIKE ? OR model_name LIKE ?)")
            params.extend([q, q])

        if class_id is not None:
            clauses.append("predicted_class_id = ?")
            params.append(int(class_id))

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            f"SELECT * FROM predictions {where_sql} "
            "ORDER BY id DESC LIMIT ?"
        )
        params.append(max(1, int(limit)))

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            try:
                item["top_3"] = json.loads(item.get("top_3_json", "[]"))
            except Exception:
                item["top_3"] = []
            results.append(item)
        return results

    def get_total_count(self) -> int:
        """Return total number of stored prediction records."""
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM predictions").fetchone()
        return int(row["cnt"]) if row else 0

    def clear_history(self) -> int:
        """Delete all prediction records and return number of rows removed."""
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM predictions")
            return int(cursor.rowcount)
