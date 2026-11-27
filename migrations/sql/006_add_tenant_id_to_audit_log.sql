-- Migration 006: Add tenant_id column and index to write_audit_log for multi-tenant isolation
ALTER TABLE write_audit_log ADD COLUMN IF NOT EXISTS tenant_id TEXT NOT NULL DEFAULT 'default';
CREATE INDEX IF NOT EXISTS idx_audit_tenant ON write_audit_log(tenant_id);
