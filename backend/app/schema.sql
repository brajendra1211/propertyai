-- Applied automatically on startup (idempotent).
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id            BIGSERIAL PRIMARY KEY,
    tenant_id     TEXT,                  -- NULL = shared law corpus
    title         TEXT NOT NULL,
    doc_type      TEXT NOT NULL,         -- act | rules | judgment | circular | agreement | deed | other
    act_name      TEXT,
    state         TEXT,                  -- NULL = central / all-India
    valid_from    DATE,
    valid_to      DATE,                  -- NULL = still in force
    source_url    TEXT,
    file_path     TEXT,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id            BIGSERIAL PRIMARY KEY,
    document_id   BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    tenant_id     TEXT,                  -- denormalised for fast isolation filter
    chunk_index   INT NOT NULL,
    section_ref   TEXT,                  -- "Section 18", "Clause 5", "Rule 4"
    heading       TEXT,
    text          TEXT NOT NULL,
    page_start    INT,
    page_end      INT,
    embedding     vector(__EMBEDDING_DIM__) NOT NULL,
    tsv           tsvector GENERATED ALWAYS AS (
                      to_tsvector('simple', coalesce(section_ref, '') || ' ' ||
                                            coalesce(heading, '') || ' ' || text)
                  ) STORED
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin       ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_tenant_idx    ON chunks (tenant_id);
CREATE INDEX IF NOT EXISTS documents_state_idx  ON documents (state);

-- Agreement risk reviews (one row per run).
CREATE TABLE IF NOT EXISTS reviews (
    id            BIGSERIAL PRIMARY KEY,
    document_id   BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    tenant_id     TEXT NOT NULL,
    report        JSONB NOT NULL,
    model         TEXT,
    input_tokens  INT,
    output_tokens INT,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS reviews_doc_idx ON reviews (document_id, created_at DESC);

-- Audit trail: who asked what, which sources were used.
CREATE TABLE IF NOT EXISTS query_log (
    id            BIGSERIAL PRIMARY KEY,
    tenant_id     TEXT NOT NULL,
    question      TEXT NOT NULL,
    filters       JSONB,
    chunk_ids     BIGINT[],
    model         TEXT,
    stop_reason   TEXT,
    input_tokens  INT,
    output_tokens INT,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
