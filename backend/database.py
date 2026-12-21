"""Thread-safe SQLite storage layer for OralGuard screening records.

Stores operational screening metadata only — avoids unnecessary PII.
Designed for safe concurrent access from FastAPI worker threads.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

try:
    from .inference import map_class_to_risk
except ImportError:
    from inference import map_class_to_risk


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS screening_records (
    request_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    timestamp_utc TEXT NOT NULL,
    image_ref TEXT,
    predicted_class TEXT NOT NULL,
    confidence REAL NOT NULL,
    probabilities_json TEXT NOT NULL,
    model_name TEXT NOT NULL,
    processing_time_ms REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'completed'
);

CREATE INDEX IF NOT EXISTS idx_screening_session
    ON screening_records (session_id, timestamp_utc DESC);

CREATE INDEX IF NOT EXISTS idx_screening_timestamp
    ON screening_records (timestamp_utc DESC);
"""


class ScreeningDatabase:
    """Thread-safe SQLite wrapper using WAL mode and per-operation connections."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.Lock()
        self.init_db()

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            yield conn
        finally:
            conn.close()

    def init_db(self) -> None:
        with self._write_lock, self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def insert_record(
        self,
        *,
        request_id: str,
        session_id: str,
        image_ref: Optional[str],
        predicted_class: str,
        probabilities: Dict[str, float],
        model_name: str,
        processing_time_ms: float,
        status: str = "completed",
        timestamp_utc: Optional[str] = None,
    ) -> Dict[str, Any]:
        ts = timestamp_utc or datetime.now(timezone.utc).isoformat()
        confidence = float(max(probabilities.values())) if probabilities else 0.0
        probs_json = json.dumps(probabilities, sort_keys=True)

        with self._write_lock, self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                conn.execute(
                    """
                    INSERT INTO screening_records (
                        request_id, session_id, timestamp_utc, image_ref,
                        predicted_class, confidence, probabilities_json,
                        model_name, processing_time_ms, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        request_id,
                        session_id,
                        ts,
                        image_ref,
                        predicted_class,
                        round(confidence, 6),
                        probs_json,
                        model_name,
                        round(float(processing_time_ms), 3),
                        status,
                    ),
                )
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise

        risk_info = map_class_to_risk(predicted_class, probabilities)
        return {
            "request_id": request_id,
            "session_id": session_id,
            "timestamp_utc": ts,
            "image_ref": image_ref,
            "predicted_class": predicted_class,
            "confidence": round(confidence, 6),
            "probabilities": probabilities,
            **risk_info,
            "model_name": model_name,
            "processing_time_ms": round(float(processing_time_ms), 3),
            "status": status,
        }

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        probs = json.loads(row["probabilities_json"])
        predicted_class = row["predicted_class"]
        risk_info = map_class_to_risk(predicted_class, probs)
        return {
            "request_id": row["request_id"],
            "session_id": row["session_id"],
            "timestamp_utc": row["timestamp_utc"],
            "image_ref": row["image_ref"],
            "predicted_class": predicted_class,
            "confidence": float(row["confidence"]),
            "probabilities": probs,
            **risk_info,
            "model_name": row["model_name"],
            "processing_time_ms": float(row["processing_time_ms"]),
            "status": row["status"],
        }

    def get_record(self, request_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM screening_records WHERE request_id = ?",
                (request_id,),
            ).fetchone()
        return self._row_to_dict(row) if row is not None else None

    def list_history(
        self,
        *,
        session_id: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        safe_limit = max(1, min(int(limit), 500))
        with self._connect() as conn:
            if session_id:
                rows = conn.execute(
                    """
                    SELECT * FROM screening_records
                    WHERE session_id = ?
                    ORDER BY timestamp_utc DESC
                    LIMIT ?
                    """,
                    (session_id, safe_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM screening_records
                    ORDER BY timestamp_utc DESC
                    LIMIT ?
                    """,
                    (safe_limit,),
                ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_dashboard_stats(self) -> Dict[str, Any]:
        with self._connect() as conn:
            summary = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_requests,
                    COUNT(DISTINCT session_id) AS unique_sessions,
                    AVG(processing_time_ms) AS avg_time_ms,
                    MIN(processing_time_ms) AS min_time_ms,
                    MAX(processing_time_ms) AS max_time_ms
                FROM screening_records
                """
            ).fetchone()

            class_rows = conn.execute(
                """
                SELECT predicted_class, COUNT(*) AS cnt
                FROM screening_records
                GROUP BY predicted_class
                ORDER BY cnt DESC
                """
            ).fetchall()

            status_rows = conn.execute(
                """
                SELECT status, COUNT(*) AS cnt
                FROM screening_records
                GROUP BY status
                """
            ).fetchall()

            model_rows = conn.execute(
                """
                SELECT model_name, COUNT(*) AS cnt
                FROM screening_records
                GROUP BY model_name
                """
            ).fetchall()

        class_distribution = {r["predicted_class"]: int(r["cnt"]) for r in class_rows}
        risk_distribution: Dict[str, int] = {
            "LOW RISK": 0,
            "MEDIUM RISK": 0,
            "HIGH RISK": 0,
        }
        binary_risk_distribution: Dict[str, int] = {
            "LOW RISK": 0,
            "HIGHER RISK": 0,
        }
        for cls_name, cnt in class_distribution.items():
            risk = map_class_to_risk(cls_name)
            risk_distribution[risk["risk_level"]] = (
                risk_distribution.get(risk["risk_level"], 0) + cnt
            )
            binary_risk_distribution[risk["binary_risk_group"]] = (
                binary_risk_distribution.get(risk["binary_risk_group"], 0) + cnt
            )

        return {
            "total_requests": int(summary["total_requests"] or 0),
            "unique_sessions": int(summary["unique_sessions"] or 0),
            "avg_processing_time_ms": round(float(summary["avg_time_ms"] or 0.0), 2),
            "min_processing_time_ms": round(float(summary["min_time_ms"] or 0.0), 2),
            "max_processing_time_ms": round(float(summary["max_time_ms"] or 0.0), 2),
            "class_distribution": class_distribution,
            "risk_distribution": risk_distribution,
            "binary_risk_distribution": binary_risk_distribution,
            "status_distribution": {r["status"]: int(r["cnt"]) for r in status_rows},
            "model_usage": {r["model_name"]: int(r["cnt"]) for r in model_rows},
        }
