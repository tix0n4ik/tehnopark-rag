import json
import os
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from functools import cache
from pathlib import Path
from threading import Lock
from uuid import uuid4

STORAGE = Path(os.environ.get("RAG_STORAGE_DIR") or Path(__file__).resolve().parents[1] / ".rag-storage")
DATABASE = STORAGE / "chats.sqlite3"
locks = tuple(Lock() for _ in range(32))


def chat_lock(chat_id: str) -> Lock:
    return locks[hash(chat_id) % len(locks)]


@cache
def initialize() -> None:
    STORAGE.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DATABASE, timeout=10)) as db, db:
        db.executescript("""
            PRAGMA journal_mode = WAL;
            CREATE TABLE IF NOT EXISTS chats (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                search_mode TEXT,
                model_choice TEXT,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS turns (
                id INTEGER PRIMARY KEY,
                chat_id TEXT NOT NULL REFERENCES chats(id),
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                sources TEXT NOT NULL,
                model TEXT,
                source_revision TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS turns_chat_revision
                ON turns(chat_id, source_revision, id);
        """)
        db.execute("BEGIN IMMEDIATE")
        if "model_choice" not in {row[1] for row in db.execute("PRAGMA table_info(chats)")}:
            db.execute("ALTER TABLE chats ADD COLUMN model_choice TEXT")
        if "model" not in {row[1] for row in db.execute("PRAGMA table_info(turns)")}:
            db.execute("ALTER TABLE turns ADD COLUMN model TEXT")


@contextmanager
def connection():
    initialize()
    with closing(sqlite3.connect(DATABASE, timeout=10)) as db, db:
        db.row_factory = sqlite3.Row
        yield db


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def list_chats() -> list[dict]:
    with connection() as db:
        return [dict(row) for row in db.execute("SELECT * FROM chats ORDER BY updated_at DESC, id")]


def create_chat(search_mode: str | None, model_choice: str | None) -> dict:
    chat = dict(id=str(uuid4()), title="Новый чат", search_mode=search_mode, model_choice=model_choice, updated_at=now())
    with connection() as db:
        db.execute(
            """INSERT INTO chats(id, title, search_mode, model_choice, updated_at)
               VALUES (:id, :title, :search_mode, :model_choice, :updated_at)""",
            chat,
        )
    return chat


def get_chat(chat_id: str) -> dict | None:
    with connection() as db:
        row = db.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
    return dict(row) if row else None


def update_settings(chat_id: str, search_mode: str | None, model_choice: str | None) -> None:
    with connection() as db:
        db.execute(
            "UPDATE chats SET search_mode = coalesce(?, search_mode), model_choice = coalesce(?, model_choice) WHERE id = ?",
            (search_mode, model_choice, chat_id),
        )


def list_turns(chat_id: str) -> list[dict]:
    with connection() as db:
        rows = db.execute("SELECT id, question, answer, sources, model FROM turns WHERE chat_id = ? ORDER BY id", (chat_id,))
        return [dict(row) | {"sources": json.loads(row["sources"])} for row in rows]


def get_citation(chat_id: str, turn_id: int, index: int) -> dict | None:
    with connection() as db:
        row = db.execute(
            "SELECT question, sources, source_revision FROM turns WHERE chat_id = ? AND id = ?",
            (chat_id, turn_id),
        ).fetchone()
    if row:
        sources = json.loads(row["sources"])
        if 0 <= index < len(sources):
            return {"title": sources[index], "question": row["question"], "revision": row["source_revision"]}
    return None


def recent_history(chat_id: str, revision: str) -> list[dict]:
    with connection() as db:
        rows = db.execute(
            "SELECT question, answer FROM turns WHERE chat_id = ? AND source_revision = ? ORDER BY id DESC LIMIT 4",
            (chat_id, revision),
        ).fetchall()
    return [{"question": row["question"][:1000], "answer": row["answer"][:2000]} for row in reversed(rows)]


def save_turn(chat_id: str, question: str, answer: str, sources: list[str], revision: str, model: str | None) -> dict:
    updated_at = now()
    title = " ".join(question.split())
    if len(title) > 68:
        title = title[:67].rstrip() + "…"
    with connection() as db:
        first = db.execute("SELECT 1 FROM turns WHERE chat_id = ? LIMIT 1", (chat_id,)).fetchone() is None
        db.execute(
            "UPDATE chats SET title = CASE WHEN ? THEN ? ELSE title END, updated_at = ? WHERE id = ?",
            (first, title, updated_at, chat_id),
        )
        turn = db.execute(
            "INSERT INTO turns(chat_id, question, answer, sources, source_revision, model) VALUES (?, ?, ?, ?, ?, ?)",
            (chat_id, question, answer, json.dumps(sources, ensure_ascii=False), revision, model),
        )
        return dict(id=turn.lastrowid, question=question, answer=answer, sources=sources, model=model)
