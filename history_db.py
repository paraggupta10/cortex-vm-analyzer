"""
history_db.py

SQLite-backed history of past analyses. Every completed run (single-VM or
comparative) is recorded so it can be browsed later from the "History" tab.
The database lives at `.data/analyzer_history.db` (gitignored) and is
created automatically on first use.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

DATA_DIR = Path(".data")
DB_PATH = DATA_DIR / "analyzer_history.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    hostname TEXT NOT NULL,
    window TEXT NOT NULL,
    run_type TEXT NOT NULL DEFAULT 'single',
    created_at TEXT NOT NULL,
    summary_text TEXT,
    result_json TEXT NOT NULL
);
"""


def _ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


@contextmanager
def _connection():
    _ensure_data_dir()
    conn = sqlite3.connect(str(DB_PATH))
    try:
        conn.execute(SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    """Create the database/table if they don't already exist."""
    with _connection():
        pass


def record_analysis(hostname: str, window: str, result: Dict, run_type: str = "single") -> int:
    """
    Persist a completed analysis. `hostname` may be a single host or a
    comma-joined list of hosts for comparative runs. Returns the new row id.
    """
    created_at = datetime.now(timezone.utc).isoformat()
    summary_text = result.get("summary", "")
    result_json = json.dumps(result, default=str)

    with _connection() as conn:
        cursor = conn.execute(
            "INSERT INTO analyses (hostname, window, run_type, created_at, summary_text, result_json) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (hostname, window, run_type, created_at, summary_text, result_json),
        )
        return cursor.lastrowid


def list_analyses(hostname: Optional[str] = None, limit: int = 50) -> List[Dict]:
    """
    Return recent analyses, most recent first, optionally filtered by a
    hostname substring match.
    """
    with _connection() as conn:
        conn.row_factory = sqlite3.Row
        if hostname:
            rows = conn.execute(
                "SELECT * FROM analyses WHERE hostname LIKE ? ORDER BY created_at DESC LIMIT ?",
                (f"%{hostname}%", limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM analyses ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()

    results = []
    for row in rows:
        record = dict(row)
        try:
            record["result"] = json.loads(record["result_json"])
        except (json.JSONDecodeError, TypeError):
            record["result"] = {}
        results.append(record)
    return results


def get_analysis(analysis_id: int) -> Optional[Dict]:
    with _connection() as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
    if row is None:
        return None
    record = dict(row)
    try:
        record["result"] = json.loads(record["result_json"])
    except (json.JSONDecodeError, TypeError):
        record["result"] = {}
    return record


def clear_history() -> int:
    """Delete all history rows. Returns the number of rows removed."""
    with _connection() as conn:
        cursor = conn.execute("SELECT COUNT(*) FROM analyses")
        count = cursor.fetchone()[0]
        conn.execute("DELETE FROM analyses")
    return count
