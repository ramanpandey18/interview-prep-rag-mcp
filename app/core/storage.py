"""SQLite storage for asked questions. File: app/core/storage.py:1"""
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from app.core.config import settings

DB_PATH = Path(settings.db_path)

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS questions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    citations TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_questions_created_at ON questions(created_at DESC);
"""


def get_conn():
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = get_conn()
    try:
        conn.executescript(CREATE_TABLE_SQL)
        conn.commit()
    finally:
        conn.close()


def save_question(question: str, answer: str, citations: List[Dict]) -> int:
    conn = get_conn()
    try:
        now = datetime.now(timezone.utc).isoformat()
        cur = conn.execute(
            "INSERT INTO questions (question, answer, citations, created_at) VALUES (?, ?, ?, ?)",
            (question, answer, json.dumps(citations, ensure_ascii=False), now),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def _row_to_dict(r) -> Dict:
    return {
        "id": r["id"],
        "question": r["question"],
        "answer": r["answer"],
        "citations": json.loads(r["citations"]),
        "created_at": r["created_at"],
    }


def get_history(limit: int = 50, offset: int = 0) -> List[Dict]:
    conn = get_conn()
    try:
        rows = conn.execute(
            "SELECT id, question, answer, citations, created_at FROM questions ORDER BY id DESC LIMIT ? OFFSET ?",
            (limit, offset),
        ).fetchall()
        return [_row_to_dict(r) for r in rows]
    finally:
        conn.close()


def get_by_id(question_id: int) -> Optional[Dict]:
    conn = get_conn()
    try:
        r = conn.execute(
            "SELECT id, question, answer, citations, created_at FROM questions WHERE id = ?",
            (question_id,),
        ).fetchone()
        return _row_to_dict(r) if r else None
    finally:
        conn.close()


def delete_by_id(question_id: int) -> bool:
    conn = get_conn()
    try:
        cur = conn.execute("DELETE FROM questions WHERE id = ?", (question_id,))
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def clear_all() -> None:
    conn = get_conn()
    try:
        conn.execute("DELETE FROM questions")
        conn.commit()
    finally:
        conn.close()


def count_all() -> int:
    conn = get_conn()
    try:
        row = conn.execute("SELECT COUNT(*) as c FROM questions").fetchone()
        return row["c"] if row else 0
    finally:
        conn.close()
