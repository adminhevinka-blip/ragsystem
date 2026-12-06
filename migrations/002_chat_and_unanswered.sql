-- 002_chat_and_unanswered.sql
-- Conversation history for /rag/query sessions, and a log of questions the
-- documents could not answer, grouped by embedding similarity.

-- ---------------------------------------------------------------------------
-- chat_sessions / chat_messages: one row per question-and-answer turn
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS chat_sessions (
    id          TEXT        PRIMARY KEY,           -- client-supplied or server-generated UUID
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now(),  -- time of the latest turn

    CONSTRAINT chat_sessions_id_format CHECK (id ~ '^[A-Za-z0-9._:-]{1,128}$')
);

CREATE TABLE IF NOT EXISTS chat_messages (
    id              BIGINT      GENERATED ALWAYS AS IDENTITY PRIMARY KEY,  -- also the turn order
    session_id      TEXT        NOT NULL REFERENCES chat_sessions (id) ON DELETE CASCADE,
    question        TEXT        NOT NULL,          -- as the user asked it
    retrieval_query TEXT        NOT NULL,          -- standalone question used for vector search
    answer          TEXT        NOT NULL,
    answered        BOOLEAN     NOT NULL,          -- false when the documents had no answer
    sources         JSONB       NOT NULL DEFAULT '[]'::jsonb,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS chat_messages_session_idx ON chat_messages (session_id, id DESC);
CREATE INDEX IF NOT EXISTS chat_sessions_updated_at_idx ON chat_sessions (updated_at DESC);

-- ---------------------------------------------------------------------------
-- unanswered_query_groups / unanswered_queries
--
-- The vector columns must have the same dimension as document_chunks.embedding
-- (which may have been resized), so they are created with dynamic SQL.
-- ---------------------------------------------------------------------------
DO $migration$
DECLARE
    dims integer;
BEGIN
    SELECT a.atttypmod INTO dims
    FROM pg_attribute a
    WHERE a.attrelid = to_regclass('public.document_chunks')
      AND a.attname = 'embedding'
      AND NOT a.attisdropped;
    IF dims IS NULL OR dims < 1 THEN
        dims := 1536;
    END IF;

    EXECUTE format($sql$
        CREATE TABLE IF NOT EXISTS unanswered_query_groups (
            id                      UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
            representative_question TEXT        NOT NULL,     -- member closest to the centroid
            centroid                VECTOR(%s)  NOT NULL,     -- mean of member embeddings
            query_count             INTEGER     NOT NULL DEFAULT 0,
            first_seen_at           TIMESTAMPTZ NOT NULL DEFAULT now(),
            last_seen_at            TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    $sql$, dims);

    EXECUTE format($sql$
        CREATE TABLE IF NOT EXISTS unanswered_queries (
            id              UUID        PRIMARY KEY DEFAULT gen_random_uuid(),
            group_id        UUID        REFERENCES unanswered_query_groups (id) ON DELETE SET NULL,
            session_id      TEXT,                   -- no FK: the log outlives deleted chats
            question        TEXT        NOT NULL,
            retrieval_query TEXT        NOT NULL,
            reason          TEXT        NOT NULL,
            best_similarity REAL,                   -- best chunk score, even if below threshold
            embedding       VECTOR(%s),             -- NULL after an embedding-dimension change
            created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),

            CONSTRAINT unanswered_queries_reason_check
                CHECK (reason IN ('no_relevant_chunks', 'llm_not_found'))
        )
    $sql$, dims);
END
$migration$;

CREATE INDEX IF NOT EXISTS unanswered_query_groups_centroid_hnsw_idx
    ON unanswered_query_groups USING hnsw (centroid vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS unanswered_query_groups_count_idx
    ON unanswered_query_groups (query_count DESC, last_seen_at DESC);

CREATE INDEX IF NOT EXISTS unanswered_queries_group_idx
    ON unanswered_queries (group_id, created_at DESC);

CREATE INDEX IF NOT EXISTS unanswered_queries_created_at_idx
    ON unanswered_queries (created_at DESC);
