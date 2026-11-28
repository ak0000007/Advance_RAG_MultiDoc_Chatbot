-- Migration 007: Distributed sliding-window rate limit events for multi-worker deployments
CREATE TABLE IF NOT EXISTS rate_limit_events (
    id BIGSERIAL PRIMARY KEY,
    rate_key TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_rate_limit_events_key_created
    ON rate_limit_events (rate_key, created_at);
