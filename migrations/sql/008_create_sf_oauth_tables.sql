-- Migration 008: Salesforce OAuth 2.0 + PKCE BFF state and encrypted session tables

CREATE TABLE IF NOT EXISTS sf_oauth_pkce_states (
    state_hash     TEXT PRIMARY KEY,
    code_verifier  BYTEA NOT NULL,
    expires_at     TIMESTAMPTZ NOT NULL,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_sf_oauth_pkce_states_expires
    ON sf_oauth_pkce_states (expires_at);

CREATE TABLE IF NOT EXISTS sf_oauth_sessions (
    session_hash   TEXT PRIMARY KEY,
    sf_user_id     TEXT NOT NULL,
    sf_username    TEXT NOT NULL,
    sf_org_id      TEXT NOT NULL,
    tenant_id      TEXT NOT NULL,
    encrypted_blob BYTEA NOT NULL,
    expires_at     TIMESTAMPTZ NOT NULL,
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_sf_oauth_sessions_expires
    ON sf_oauth_sessions (expires_at);
