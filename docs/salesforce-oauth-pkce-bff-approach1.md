# Approach 1: Salesforce OAuth 2.0 Authorization Code + PKCE (BFF Pattern)

> **Goal:** Eliminate manual `sf_username` entry and server-side JWT Bearer impersonation in `Advance_RAG_Chatbot` by authenticating every user directly with Salesforce (with Salesforce MFA) and executing CRM reads/writes using **that user's own delegated OAuth token**, stored encrypted server-side behind an `HttpOnly` session cookie.

---

## 1. Why This Approach

### Current Vulnerability
- When `DEV_MODE=true`, the UI (`src/ui/static/index.html`, `src/ui/static/app.js`) exposes `#sf-username` and sends `request.sf_username` to `POST /chat/stream`.
- `src/api/routes.py` accepts `request.sf_username` and passes it to `SalesforceAsyncClient.get_access_token(username)` (`src/clients/salesforce_client.py`).
- Because JWT Bearer Flow trusts the server's `server.key` for any `"sub": username`, **anyone who knows another user's Salesforce username can read and mutate their records without password or MFA**.

### How Approach 1 Fixes It Completely
- **Zero manual username input:** Removed from UI (`index.html`, `app.js`) and API schema (`ChatRequest`).
- **Zero god-mode impersonation:** Backend no longer needs `server.key` to mint tokens for arbitrary users in Web UI mode.
- **Native Salesforce governance:** Salesforce login, MFA, Profiles, Permission Sets, OWD, Sharing Rules, and Field-Level Security (FLS) apply automatically to every tool call.
- **XSS-safe tokens (BFF pattern):** Salesforce `access_token` and `refresh_token` never leave the backend or touch `localStorage`. The browser holds only an opaque `HttpOnly; Secure; SameSite=Lax` session cookie.

---

## 2. Architecture & Sequence Flow

```mermaid
sequenceDiagram
    actor User as Browser (Nexus UI)
    participant API as FastAPI BFF (/auth/salesforce/* & /chat/*)
    participant DB as PostgreSQL (Encrypted Sessions + Checkpointer)
    participant Graph as LangGraph + HITL Approval
    participant SF as Salesforce Org

    User->>API: 1. GET /auth/salesforce/login
    API->>DB: 2. Store {state, code_verifier, expires_at} (5 min TTL)
    API-->>User: 3. 302 Redirect to SF /services/oauth2/authorize (PKCE S256)

    User->>SF: 4. Login with own Salesforce password + MFA
    SF-->>User: 5. 302 Redirect to /auth/salesforce/callback?code=...&state=...
    User->>API: 6. GET /auth/salesforce/callback

    API->>DB: 7. Consume state & load code_verifier (single-use)
    API->>SF: 8. POST /services/oauth2/token (code + code_verifier + client_secret)
    SF-->>API: 9. {access_token, refresh_token, instance_url}
    API->>SF: 10. GET /services/oauth2/userinfo (Bearer access_token)
    SF-->>API: 11. Verified {preferred_username, user_id, organization_id}

    API->>DB: 12. Save Fernet-encrypted session (sf_oauth_sessions)
    API-->>User: 13. 302 /ui/ + Set-Cookie: nexus_sf_sid (HttpOnly, Secure, SameSite=Lax)

    User->>API: 14. POST /chat/stream (Cookie only, no sf_username)
    API->>DB: 15. Decrypt session -> AuthUser + user's own access_token
    API->>Graph: 16. Inject verified identity + token into config["configurable"]
    Graph->>SF: 17. GET/PATCH using user's own Bearer access_token
    Graph-->>User: 18. SSE stream (or HITL interrupt -> /chat/resume/stream)
```

---

## 3. Prerequisites: Salesforce Connected App Setup

Create (or update) a Salesforce Connected App (or External Client App) in Salesforce Setup:

| Setting | Value |
|---|---|
| **Enable OAuth Settings** | `Checked` |
| **Callback URL** | `http://localhost:8000/auth/salesforce/callback` (local) / `https://<your-domain>/auth/salesforce/callback` (prod) |
| **Selected OAuth Scopes** | `Manage user data via APIs (api)`, `Perform requests at any time (refresh_token, offline_access)`, `Access unique user identifiers (openid)`, `Access basic information (profile, email)` |
| **Require Proof Key for Code Exchange (PKCE)** | `Checked` (Mandatory) |
| **Require Secret for Web Server Flow** | `Checked` |
| **Require Secret for Refresh Token Flow** | `Checked` |
| **Permitted Users** | `Admin approved users are pre-authorized` → assign a dedicated Permission Set (`RAG_Copilot_Users`) |
| **Refresh Token Policy** | `Expire refresh token if not used for 8 hours` (or per company security policy) |
| **IP Relaxation** | Enforce IP restrictions or standard policy per org requirements |

Generate a Fernet encryption key for server-side token storage:

```bash
python3 -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

---

## 4. Files to Create & Modify

```
Advance_RAG_Chatbot/
├── .env.example                          [MODIFIED] Add OAuth2 PKCE + session encryption vars; set DEV_MODE=false
├── src/
│   ├── config.py                         [MODIFIED] Add sf_oauth_* and session_* settings
│   ├── startup_validation.py             [MODIFIED] Recognize sf_oauth_enabled; hard-fail prod + DEV_MODE=true
│   ├── audit/
│   │   └── migrations.py                 [MODIFIED] Add sf_oauth_pkce_states & sf_oauth_sessions tables
│   ├── api/
│   │   ├── auth_salesforce.py            [NEW]      OAuth2+PKCE login, callback, /me, logout, encrypted store, refresh lock
│   │   ├── app.py                        [MODIFIED] Mount auth_router
│   │   ├── schemas.py                    [MODIFIED] Remove sf_username from ChatRequest
│   │   └── routes.py                     [MODIFIED] Resolve AuthUser from HttpOnly session cookie; pass delegated token
│   ├── clients/
│   │   └── salesforce_client.py          [MODIFIED] Support user-delegated access_token + instance_url + refresh callback
│   ├── tools/
│   │   ├── salesforce_tools.py           [MODIFIED] Forward delegated access_token & instance_url from RunnableConfig
│   │   ├── travel_tools.py               [MODIFIED] Forward delegated access_token & instance_url from RunnableConfig
│   │   └── invocable_tools.py            [MODIFIED] Forward delegated access_token & instance_url (if enabled)
│   ├── graph/
│   │   └── approval.py                   [MODIFIED] Execute approved DML with live verified caller's delegated token
│   └── ui/static/
│       ├── index.html                    [MODIFIED] Remove #sf-username input; add "Sign in with Salesforce" + user pill
│       └── app.js                        [MODIFIED] Remove localStorage token prompts; send credentials:'include'
└── tests/
    └── test_salesforce_oauth_bff.py      [NEW]      PKCE, state CSRF, spoofing rejection, refresh lock, logout revocation tests
```

---

## 5. Step-by-Step Implementation Plan

### Step 1: Configuration (`src/config.py` & `.env.example`)

Add OAuth 2.0 PKCE BFF settings to `Settings` in `src/config.py`:

```python
# Salesforce OAuth 2.0 Authorization Code + PKCE (BFF Session Auth)
sf_oauth_enabled: bool = False
sf_oauth_client_id: str | None = None          # falls back to sf_client_id if unset
sf_oauth_client_secret: SecretStr | None = None
sf_oauth_redirect_uri: str = "http://localhost:8000/auth/salesforce/callback"
sf_oauth_scopes: str = "api refresh_token openid profile email"
session_encryption_key: SecretStr | None = None  # Fernet key (base64 32-byte)
session_cookie_name: str = "nexus_sf_sid"
session_ttl_seconds: int = 28800               # 8 hours
```

Update `parse_bool_env` validator to include `"sf_oauth_enabled"`.

Update `.env.example`:

```dotenv
ENVIRONMENT="development"
DEV_MODE=false

# Salesforce OAuth 2.0 + PKCE (Approach 1 — Recommended for Web UI)
SF_OAUTH_ENABLED=true
SF_OAUTH_CLIENT_ID="your_connected_app_consumer_key"
SF_OAUTH_CLIENT_SECRET="your_connected_app_consumer_secret"
SF_OAUTH_REDIRECT_URI="http://localhost:8000/auth/salesforce/callback"
SF_LOGIN_URL="https://login.salesforce.com"
SESSION_ENCRYPTION_KEY="generate_with_Fernet_generate_key"
SESSION_TTL_SECONDS=28800
```

Update `src/startup_validation.py`:
- Hard-fail if `settings.environment == "production" and settings.dev_mode`.
- Include `settings.sf_oauth_enabled` in `has_auth`.
- If `sf_oauth_enabled=True`: require `sf_oauth_client_id` (or `sf_client_id`), `sf_oauth_client_secret`, `sf_oauth_redirect_uri`, `session_encryption_key`, and (in multi-worker/production) `postgres_url`.
- In `sf_oauth_enabled=True`, do **not** require `sf_private_key_path` (`server.key` is unnecessary in user-delegated OAuth mode!).

---

### Step 2: Database Tables (`src/audit/migrations.py`)

Store PKCE states and encrypted sessions in PostgreSQL so multi-worker Uvicorn (`--workers N`) and restarts work cleanly:

```sql
CREATE TABLE IF NOT EXISTS sf_oauth_pkce_states (
    state_hash     TEXT PRIMARY KEY,
    code_verifier  BYTEA NOT NULL,      -- Fernet-encrypted PKCE verifier
    expires_at     TIMESTAMPTZ NOT NULL,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS sf_oauth_sessions (
    session_hash   TEXT PRIMARY KEY,    -- SHA-256(raw_cookie_sid)
    sf_user_id     TEXT NOT NULL,
    sf_username    TEXT NOT NULL,
    sf_org_id      TEXT NOT NULL,
    tenant_id      TEXT NOT NULL,
    encrypted_blob BYTEA NOT NULL,      -- Fernet-encrypted JSON {access_token, refresh_token, instance_url, display_name, email}
    expires_at     TIMESTAMPTZ NOT NULL,
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_sf_oauth_sessions_expires ON sf_oauth_sessions (expires_at);
```

> **Security detail:** Never store raw `session_id` in the DB—store `SHA-256(session_id)` as the primary key, and encrypt the token payload with `Fernet` (`session_encryption_key`). Even a read-only SQL dump cannot hijack active sessions.

---

### Step 3: BFF Auth Router (`src/api/auth_salesforce.py`)

Implement 4 endpoints + session helper:

1. **`GET /auth/salesforce/login`**
   - Generates random `state` (32 bytes URL-safe) and PKCE `code_verifier` (64 bytes URL-safe).
   - Computes `code_challenge = base64url_no_pad(sha256(code_verifier))`.
   - Saves `{SHA-256(state), encrypt(code_verifier), now + 300s}` in `sf_oauth_pkce_states`.
   - Redirects (`302`) to `{sf_login_url}/services/oauth2/authorize` with `response_type=code`, `code_challenge`, `code_challenge_method=S256`, `state`, `scope`.

2. **`GET /auth/salesforce/callback?code=...&state=...`**
   - Atomically deletes and returns the row matching `SHA-256(state)` (`DELETE ... RETURNING` — guarantees single-use CSRF protection). Rejects missing/expired state with `400`.
   - Exchanges `code` + decrypted `code_verifier` + `client_secret` at `{sf_login_url}/services/oauth2/token`.
   - Calls `{instance_url}/services/oauth2/userinfo` with the returned `access_token` to obtain Salesforce-verified `preferred_username`, `user_id`, `organization_id`, `name`, `email`.
   - Generates opaque `sid = secrets.token_urlsafe(32)`, encrypts token payload with `Fernet`, inserts into `sf_oauth_sessions` keyed by `SHA-256(sid)`.
   - Returns `RedirectResponse("/ui/", status_code=302)` with:
     ```python
     response.set_cookie(
         key=settings.session_cookie_name,
         value=sid,
         httponly=True,
         secure=(settings.environment == "production"),
         samesite="lax",
         max_age=settings.session_ttl_seconds,
         path="/",
     )
     ```

3. **`GET /auth/salesforce/me`**
   - Reads `nexus_sf_sid` cookie, loads session metadata.
   - Returns ONLY safe display fields: `{"authenticated": True, "display_name": ..., "sf_username": ..., "sf_org_id": ...}` (never returns `access_token` or `refresh_token`).

4. **`POST /auth/salesforce/logout`**
   - Reads `nexus_sf_sid` cookie, decrypts `refresh_token`/`access_token`, calls Salesforce `POST {instance_url}/services/oauth2/revoke` (best-effort), deletes row from `sf_oauth_sessions`, and clears cookie (`delete_cookie`).

5. **Token Refresh with Per-Session `asyncio.Lock`**
   - Helper `refresh_session_access_token(session_hash, pool)` acquires a per-session `asyncio.Lock` (prevents concurrent 401 refresh races), exchanges `refresh_token` at `{sf_login_url}/services/oauth2/token`, re-encrypts updated `access_token` (and rotated `refresh_token` if returned) into `sf_oauth_sessions`, and returns the fresh token.
   - If Salesforce returns `invalid_grant` (user deactivated or token revoked), deletes the session immediately and raises HTTP `401`.

Mount `auth_router` in `src/api/app.py`:

```python
from src.api.auth_salesforce import auth_router
app.include_router(auth_router)
```

---

### Step 4: Schema & Route Auth Integration (`src/api/schemas.py`, `src/api/routes.py`)

1. **`src/api/schemas.py`:**
   - Remove `sf_username` from `ChatRequest` (or set `model_config = ConfigDict(extra="forbid")` if you want spoofed fields to fail loudly with `422`).

2. **`src/api/routes.py`:**
   - Extend `AuthUser` with optional runtime-only attributes (never serialized to logs/checkpoints):
     - `sf_access_token: Optional[str] = None`
     - `sf_instance_url: Optional[str] = None`
     - `session_hash: Optional[str] = None`
   - Update `_verify_auth_and_get_user(request: Request, ...)`:
     - When `settings.sf_oauth_enabled is True`, read `request.cookies.get(settings.session_cookie_name)` and load the decrypted session from `sf_oauth_sessions`.
     - If missing or expired → raise `401 Unauthorized` (`"Authentication required. Please sign in with Salesforce."`).
     - Return `AuthUser(username=sess["sf_username"], tenant_id=sess["sf_org_id"], sf_user_id=sess["sf_user_id"], sf_org_id=sess["sf_org_id"], sf_access_token=sess["access_token"], sf_instance_url=sess["instance_url"], session_hash=session_hash)`.
   - Remove the `if settings.dev_mode and request.sf_username:` override block in `_prepare_chat_context()`.
   - In `_build_config()`, place `sf_access_token`, `sf_instance_url`, and `sf_refresh_cb` inside `configurable` ONLY (never in `metadata`, `tags`, `langfuse_context`, or LangGraph `inputs`/`RAGState` — so tokens are **never written to Postgres checkpoints or Langfuse traces**!).
   - On `/chat/resume` and `/chat/resume/stream`, build `config` strictly from the live resuming caller's cookie session (same `_verify_auth_and_get_user` dependency).

---

### Step 5: Delegated Token Mode in Salesforce Client, Tools & Approval Node

1. **`src/clients/salesforce_client.py`:**
   - Make `private_key_path` optional when `sf_oauth_enabled=True` (skip `_load_private_key()` if unset).
   - Update `_authed_request(...)` to accept `access_token: Optional[str] = None`, `instance_url: Optional[str] = None`, and `refresh_cb: Optional[Callable[[], Awaitable[str]]] = None`:
     - When `access_token` is supplied, send `Authorization: Bearer {access_token}` to `{instance_url or self.domain}` directly.
     - On HTTP `401`, invoke `await refresh_cb()` once and retry the request.
     - Never fall back to `get_access_token(username)` when in OAuth delegated mode.

2. **`src/tools/salesforce_tools.py`, `src/tools/travel_tools.py`, `src/tools/invocable_tools.py`:**
   - Extract `sf_access_token`, `sf_instance_url`, and `sf_refresh_cb` from `config.get("configurable", {})` and pass them into `salesforce_client.*` read calls.

3. **`src/graph/approval.py`:**
   - Inside `human_approval_node` on `decision == "Approve"`:
     - Extract live `exec_access_token`, `exec_instance_url`, `exec_refresh_cb`, and `exec_username` from `config["configurable"]`.
     - Execute `_execute_update(...)` using the caller's delegated token.
     - Keep `write_audit_log` recording verified `sf_username`, `approver`, `idempotency_key`, and PII-scrubbed payload (never store tokens in audit logs).

---

### Step 6: Frontend UI (`src/ui/static/index.html` & `src/ui/static/app.js`)

1. **`src/ui/static/index.html`:**
   - Delete `#sf-override-container` and `#sf-username` input completely.
   - Replace the `#btn-auth` prompt button with:
     - Authenticated user pill (`#user-pill`) showing verified name + Salesforce username.
     - **"Sign in with Salesforce"** link/button (`href="/auth/salesforce/login"`).
     - **"Logout"** button calling `POST /auth/salesforce/logout`.

2. **`src/ui/static/app.js`:**
   - Delete `sfUsernameEl`, `applyDevModeUI()`, `localStorage.getItem('authToken')`, and `window.prompt(...)`.
   - Add `initAuthUI()` calling `fetch('/auth/salesforce/me', { credentials: 'include' })` on load.
   - Add `credentials: 'include'` to all API calls (`/chat/stream`, `/chat/resume/stream`, `/threads`, `/threads/:id`).
   - On any `401` response, show a clean sign-in prompt banner linking to `/auth/salesforce/login`.

---

## 6. Mandatory Defense-in-Depth Checklist

Even with OAuth 2.0 + PKCE BFF in place, enforce these guardrails together:

- [ ] **No Tokens in Checkpoints / Logs / Traces:** `sf_access_token` lives only in `config["configurable"]` (in-memory per request), never in `RAGState`, `metadata`, `write_audit_log`, or Langfuse/LangSmith spans.
- [ ] **CORS Lockdown:** `CORS_ORIGINS` must list exact frontend origins (never `"*"`) when `allow_credentials=True`.
- [ ] **CSRF Protection:** `SameSite=Lax` cookie + verify `Origin`/`Referer` header on state-changing `POST` endpoints (`/chat`, `/chat/stream`, `/chat/resume`, `/auth/salesforce/logout`).
- [ ] **Salesforce Apex Enforcement:** All custom Apex REST & `@InvocableMethod` classes declare `public with sharing class` and use `WITH USER_MODE` / `Security.stripInaccessible`.
- [ ] **Write Guards + HITL + Maker-Checker:** Keep all 3 Python write guards (`single_record_guard`, `bulk_intent_guard`, `session_write_cap`) + `interrupt()` + optional `APPROVER_ROLES` for high-value actions.

---

## 7. Verification & Negative Security Tests (`tests/test_salesforce_oauth_bff.py`)

Run after implementation:

```bash
PYTHONPATH=. pytest tests/test_salesforce_oauth_bff.py -v
PYTHONPATH=. pytest tests/ -k "auth or thread or salesforce or approval" -v
```

Required test cases:
1. `test_login_redirects_with_pkce_s256_and_state`: verifies `code_challenge_method=S256`, non-empty `state`, and persisted encrypted verifier.
2. `test_callback_rejects_missing_or_replayed_state`: second callback with same `state` returns `400`.
3. `test_callback_sets_httponly_cookie_and_encrypts_tokens`: verifies `HttpOnly`, `SameSite=Lax`, no raw session ID or plaintext token stored in DB.
4. `test_spoofed_sf_username_in_body_rejected_or_ignored`: authenticated User A sending `sf_username=userB@corp.com` cannot access or mutate User B's records.
5. `test_unauthenticated_chat_returns_401`: request without session cookie fails closed with `401`.
6. `test_expired_token_refreshes_once_under_concurrent_401`: two parallel calls hitting `401` trigger exactly **1** refresh request via per-session lock.
7. `test_revoked_refresh_token_destroys_session_and_returns_401`: deactivated Salesforce user is immediately locked out.
8. `test_logout_revokes_and_deletes_session`: subsequent call with old cookie returns `401`.
9. `test_access_token_never_persisted_in_checkpoint_or_audit`: verifies Postgres checkpointer state and `write_audit_log` contain zero access/refresh token strings.
10. `test_prod_refuses_dev_mode_startup`: `validate_runtime_config()` returns fatal error when `ENVIRONMENT=production` and `DEV_MODE=true`.
