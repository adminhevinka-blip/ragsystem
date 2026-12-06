"""SQL for chat sessions and their question-and-answer turns."""

from __future__ import annotations

from typing import Any

from psycopg.types.json import Jsonb

from app.vectorstore.database import Database
from app.vectorstore.models import ChatTurn, NewChatTurn

_TURN_COLUMNS = "id, session_id, question, retrieval_query, answer, answered, sources, created_at"


def _to_turn(row: dict[str, Any]) -> ChatTurn:
    return ChatTurn(**row)


class ChatRepository:
    def __init__(self, database: Database) -> None:
        self._db = database

    def recent_turns(self, session_id: str, limit: int) -> list[ChatTurn]:
        """The latest ``limit`` turns of a session, oldest first."""
        if limit < 1:
            return []
        with self._db.connection() as conn:
            rows = conn.execute(
                f"""
                SELECT {_TURN_COLUMNS} FROM (
                    SELECT {_TURN_COLUMNS} FROM chat_messages
                    WHERE session_id = %s ORDER BY id DESC LIMIT %s
                ) latest
                ORDER BY id
                """,
                [session_id, limit],
            ).fetchall()
        return [_to_turn(r) for r in rows]

    def list_turns(self, session_id: str, *, limit: int = 100, offset: int = 0) -> list[ChatTurn] | None:
        """Turns oldest first, or ``None`` if the session does not exist."""
        with self._db.connection() as conn:
            exists = conn.execute("SELECT 1 FROM chat_sessions WHERE id = %s", [session_id]).fetchone()
            if not exists:
                return None
            rows = conn.execute(
                f"SELECT {_TURN_COLUMNS} FROM chat_messages WHERE session_id = %s ORDER BY id LIMIT %s OFFSET %s",
                [session_id, limit, offset],
            ).fetchall()
        return [_to_turn(r) for r in rows]

    def count_turns(self, session_id: str) -> int:
        with self._db.connection() as conn:
            row = conn.execute("SELECT count(*) AS n FROM chat_messages WHERE session_id = %s", [session_id]).fetchone()
        return int(row["n"]) if row else 0

    def append_turn(self, session_id: str, turn: NewChatTurn) -> int:
        """Create the session if needed and add a turn. Returns the turn id."""
        with self._db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO chat_sessions (id) VALUES (%s)
                ON CONFLICT (id) DO UPDATE SET updated_at = now()
                """,
                [session_id],
            )
            row = conn.execute(
                """
                INSERT INTO chat_messages (session_id, question, retrieval_query, answer, answered, sources)
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                [session_id, turn.question, turn.retrieval_query, turn.answer, turn.answered, Jsonb(turn.sources)],
            ).fetchone()
        return int(row["id"])

    def delete_session(self, session_id: str) -> bool:
        with self._db.transaction() as conn:
            cur = conn.execute("DELETE FROM chat_sessions WHERE id = %s", [session_id])  # turns cascade
            return cur.rowcount == 1
