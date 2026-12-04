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

-- API keys issued from the admin panel. Only a SHA-256 hash is stored; the key is shown once.
CREATE TABLE IF NOT EXISTS api_keys (
    id            BIGSERIAL PRIMARY KEY,
    name          TEXT NOT NULL,         -- who it is for ("Sharma & Associates")
    tenant_id     TEXT NOT NULL,         -- whose documents the key can see
    key_hash      TEXT NOT NULL UNIQUE,
    key_prefix    TEXT NOT NULL,         -- first characters, to recognise a key in the list
    daily_limit   INT,                   -- questions + reviews per day; NULL = unlimited
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_used_at  TIMESTAMPTZ,
    revoked_at    TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS admin_sessions (
    token_hash    TEXT PRIMARY KEY,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at    TIMESTAMPTZ NOT NULL
);

-- Settings changed from the admin panel; they override .env until removed.
CREATE TABLE IF NOT EXISTS app_settings (
    key           TEXT PRIMARY KEY,
    value         JSONB NOT NULL,
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS query_log_tenant_time_idx ON query_log (tenant_id, created_at DESC);

-- People who sign in to the website. Created by the admin; no self sign-up.
CREATE TABLE IF NOT EXISTS users (
    id                    BIGSERIAL PRIMARY KEY,
    email                 TEXT NOT NULL UNIQUE,      -- stored lower-case
    name                  TEXT NOT NULL,
    password_hash         TEXT NOT NULL,             -- scrypt
    tenant_id             TEXT NOT NULL,             -- users of one firm can share a tenant
    daily_limit           INT,                       -- questions + reviews per day for the tenant; NULL = unlimited
    must_change_password  BOOLEAN NOT NULL DEFAULT TRUE,
    created_at            TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_login_at         TIMESTAMPTZ,
    disabled_at           TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS user_sessions (
    token_hash    TEXT PRIMARY KEY,
    user_id       BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at    TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS user_sessions_user_idx ON user_sessions (user_id);

-- Sign-in by mobile number + OTP (replaces email/password for the website).
ALTER TABLE users ADD COLUMN IF NOT EXISTS phone TEXT;
ALTER TABLE users ALTER COLUMN email DROP NOT NULL;
ALTER TABLE users ALTER COLUMN password_hash DROP NOT NULL;
ALTER TABLE users ALTER COLUMN must_change_password SET DEFAULT FALSE;
ALTER TABLE users ADD COLUMN IF NOT EXISTS signed_up_self BOOLEAN NOT NULL DEFAULT FALSE;
CREATE UNIQUE INDEX IF NOT EXISTS users_phone_uniq ON users (phone);

-- One row per OTP sent. Only an HMAC of the code is stored.
CREATE TABLE IF NOT EXISTS otp_requests (
    id                 BIGSERIAL PRIMARY KEY,
    phone              TEXT NOT NULL,             -- +91XXXXXXXXXX
    code_hash          TEXT NOT NULL,
    salt               TEXT NOT NULL,
    ip                 TEXT,
    attempts           INT NOT NULL DEFAULT 0,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at         TIMESTAMPTZ NOT NULL,
    verified_at        TIMESTAMPTZ,
    registration_hash  TEXT,                      -- set when a new number verified and must give a name
    consumed_at        TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS otp_requests_phone_idx ON otp_requests (phone, created_at DESC);
CREATE INDEX IF NOT EXISTS otp_requests_ip_idx ON otp_requests (ip, created_at DESC);

-- Answers reused for the same question with the same sources (saves Claude credits).
CREATE TABLE IF NOT EXISTS answer_cache (
    key         TEXT PRIMARY KEY,
    result      JSONB NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    hits        INT NOT NULL DEFAULT 0
);
