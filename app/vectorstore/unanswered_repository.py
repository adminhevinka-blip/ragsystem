"""SQL for the unanswered-question log and its similarity groups.

Grouping is online nearest-centroid clustering inside PostgreSQL:

1. Find the group whose centroid is closest to the new question's embedding
   (cosine distance, HNSW index).
2. If it is at least ``threshold`` similar, the question joins it; otherwise
   the question starts a new group.
3. The group's centroid is recomputed as the mean of its members' embeddings,
   and its representative question becomes the member closest to that mean.

A transaction-level advisory lock serialises step 1-3 so two concurrent
requests about a new topic can't create two separate groups for it.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID

from app.vectorstore.database import Database
from app.vectorstore.models import NewUnansweredQuery, UnansweredGroup, UnansweredQuery

_GROUPING_LOCK_ID = 7_310_003  # advisory-lock key; distinct from migration and ingestion locks

_QUERY_COLUMNS = "id, group_id, session_id, question, retrieval_query, reason, best_similarity, created_at"


def _to_query(row: dict[str, Any]) -> UnansweredQuery:
    return UnansweredQuery(**row)


class UnansweredRepository:
    def __init__(self, database: Database) -> None:
        self._db = database

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------

    def record(self, query: NewUnansweredQuery, *, threshold: float) -> UUID:
        """Store an unanswered question and assign it to a group. Returns the group id."""
        embedding = list(query.embedding)
        with self._db.transaction() as conn:
            conn.execute("SELECT pg_advisory_xact_lock(%s)", [_GROUPING_LOCK_ID])
            nearest = conn.execute(
                """
                SELECT id, 1 - (centroid <=> %(e)s::vector) AS similarity
                FROM unanswered_query_groups
                ORDER BY centroid <=> %(e)s::vector
                LIMIT 1
                """,
                {"e": embedding},
            ).fetchone()

            if nearest and float(nearest["similarity"]) >= threshold:
                group_id: UUID = nearest["id"]
            else:
                group_id = conn.execute(
                    """
                    INSERT INTO unanswered_query_groups (representative_question, centroid)
                    VALUES (%s, %s::vector)
                    RETURNING id
                    """,
                    [query.retrieval_query, embedding],
                ).fetchone()["id"]

            conn.execute(
                """
                INSERT INTO unanswered_queries
                    (group_id, session_id, question, retrieval_query, reason, best_similarity, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s::vector)
                """,
                [
                    group_id,
                    query.session_id,
                    query.question,
                    query.retrieval_query,
                    query.reason,
                    query.best_similarity,
                    embedding,
                ],
            )
            conn.execute(
                """
                UPDATE unanswered_query_groups AS g
                SET query_count = s.n, centroid = s.centroid, last_seen_at = now()
                FROM (
                    SELECT count(*) AS n, avg(embedding) AS centroid
                    FROM unanswered_queries
                    WHERE group_id = %(g)s AND embedding IS NOT NULL
                ) AS s
                WHERE g.id = %(g)s
                """,
                {"g": group_id},
            )
            conn.execute(
                """
                UPDATE unanswered_query_groups AS g
                SET representative_question = (
                    SELECT q.retrieval_query FROM unanswered_queries AS q
                    WHERE q.group_id = g.id AND q.embedding IS NOT NULL
                    ORDER BY q.embedding <=> g.centroid, q.created_at
                    LIMIT 1
                )
                WHERE g.id = %s
                """,
                [group_id],
            )
        return group_id

    def delete_group(self, group_id: UUID) -> bool:
        """Delete a group and its questions (e.g. once the missing content was added)."""
        with self._db.transaction() as conn:
            conn.execute("DELETE FROM unanswered_queries WHERE group_id = %s", [group_id])
            cur = conn.execute("DELETE FROM unanswered_query_groups WHERE id = %s", [group_id])
            return cur.rowcount == 1

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------

    def list_groups(self, *, limit: int = 50, offset: int = 0, examples: int = 5) -> list[UnansweredGroup]:
        """Groups with the most questions first, each with distinct recent example questions."""
        with self._db.connection() as conn:
            rows = conn.execute(
                """
                SELECT g.id, g.representative_question, g.query_count, g.first_seen_at, g.last_seen_at,
                       ARRAY(
                           SELECT x.retrieval_query FROM (
                               SELECT q.retrieval_query, max(q.created_at) AS last_asked
                               FROM unanswered_queries AS q
                               WHERE q.group_id = g.id
                               GROUP BY q.retrieval_query
                               ORDER BY last_asked DESC
                               LIMIT %(examples)s
                           ) AS x
                           ORDER BY x.last_asked DESC
                       ) AS examples
                FROM unanswered_query_groups AS g
                ORDER BY g.query_count DESC, g.last_seen_at DESC, g.id
                LIMIT %(limit)s OFFSET %(offset)s
                """,
                {"limit": limit, "offset": offset, "examples": examples},
            ).fetchall()
        return [UnansweredGroup(**r) for r in rows]

    def count_groups(self) -> int:
        with self._db.connection() as conn:
            row = conn.execute("SELECT count(*) AS n FROM unanswered_query_groups").fetchone()
        return int(row["n"]) if row else 0

    def group_exists(self, group_id: UUID) -> bool:
        with self._db.connection() as conn:
            return conn.execute("SELECT 1 FROM unanswered_query_groups WHERE id = %s", [group_id]).fetchone() is not None

    def list_queries(
        self, *, group_id: UUID | None = None, limit: int = 100, offset: int = 0
    ) -> list[UnansweredQuery]:
        """Questions newest first; all of them, or only one group's."""
        where = "WHERE group_id = %(g)s" if group_id is not None else ""
        with self._db.connection() as conn:
            rows = conn.execute(
                f"""
                SELECT {_QUERY_COLUMNS} FROM unanswered_queries {where}
                ORDER BY created_at DESC, id
                LIMIT %(limit)s OFFSET %(offset)s
                """,
                {"g": group_id, "limit": limit, "offset": offset},
            ).fetchall()
        return [_to_query(r) for r in rows]

    def count_queries(self, *, group_id: UUID | None = None) -> int:
        with self._db.connection() as conn:
            if group_id is None:
                row = conn.execute("SELECT count(*) AS n FROM unanswered_queries").fetchone()
            else:
                row = conn.execute(
                    "SELECT count(*) AS n FROM unanswered_queries WHERE group_id = %s", [group_id]
                ).fetchone()
        return int(row["n"]) if row else 0
