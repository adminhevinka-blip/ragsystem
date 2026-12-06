-- 003_chunk_embedding_metadata.sql
-- Record on every chunk which embedding provider, model and dimension produced
-- its vector. Searches with a client-supplied query vector compare it only with
-- chunks made by the same provider and model.

ALTER TABLE document_chunks
    ADD COLUMN IF NOT EXISTS embedding_provider   TEXT,     -- e.g. openai, ollama
    ADD COLUMN IF NOT EXISTS embedding_model      TEXT,     -- e.g. text-embedding-3-small
    ADD COLUMN IF NOT EXISTS embedding_dimensions INTEGER;  -- length of the embedding vector

-- Existing chunks: the model comes from their document and the dimension from
-- the vector itself. The provider was never stored; `python -m scripts.migrate`
-- fills it in from EMBEDDING_PROVIDER for chunks made with EMBEDDING_MODEL.
UPDATE document_chunks AS c
SET embedding_model      = d.embedding_model,
    embedding_dimensions = vector_dims(c.embedding)
FROM documents AS d
WHERE d.id = c.document_id
  AND (c.embedding_model IS NULL OR c.embedding_dimensions IS NULL);

ALTER TABLE document_chunks
    ALTER COLUMN embedding_model SET NOT NULL,
    ALTER COLUMN embedding_dimensions SET NOT NULL,
    ADD CONSTRAINT document_chunks_embedding_dimensions_match
        CHECK (embedding_dimensions = vector_dims(embedding));
