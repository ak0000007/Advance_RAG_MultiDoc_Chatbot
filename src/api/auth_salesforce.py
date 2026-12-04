"""
Salesforce OAuth 2.0 Authorization Code + PKCE Backend-for-Frontend (BFF) Router.

Eliminates manual sf_username input and server-side JWT impersonation by:
  1. Redirecting browsers to Salesforce /services/oauth2/authorize with PKCE S256 + state.
  2. Atomically consuming single-use state + encrypted code_verifier on callback.
  3. Exchanging code for user-scoped tokens and verifying identity via /services/oauth2/userinfo.
  4. Storing Fernet-encrypted token blobs in PostgreSQL (keyed by SHA-256(session_id)).
  5. Issuing an opaque HttpOnly; SameSite=Lax session cookie (tokens never reach browser JS).
  6. Providing per-session asyncio.Lock token refresh with double-checked locking.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
from urllib.parse import urlencode, urlparse

import httpx
from cryptography.fernet import Fernet, InvalidToken
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse, RedirectResponse

from src.api.dependencies import get_db_pool
from src.audit.log import _get_conn
from src.config import settings

logger = logging.getLogger(__name__)

auth_router = APIRouter(prefix="/auth/salesforce", tags=["auth"])

_PKCE_TTL_SECONDS = 300

# In-memory fallback stores for unit tests / dev mode when POSTGRES_URL is unset.
# Production startup_validation enforces POSTGRES_URL when sf_oauth_enabled=True.
_MEMORY_PKCE_STATES: dict[str, tuple[bytes, datetime]] = {}
_MEMORY_OAUTH_SESSIONS: dict[str, dict[str, Any]] = {}

# Per-session refresh locks (double-checked locking prevents concurrent 401 refresh storms)
_REFRESH_LOCKS: dict[str, asyncio.Lock] = {}
_REFRESH_LOCKS_GUARD = asyncio.Lock()


def _create_http_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=httpx.Timeout(10.0))


def _hash_token(raw_value: str) -> str:
    return hashlib.sha256(raw_value.encode("utf-8")).hexdigest()


def _get_fernet() -> Fernet:
    raw_key = settings.session_encryption_key
    key_str = (
        raw_key.get_secret_value()
        if hasattr(raw_key, "get_secret_value")
        else (raw_key or "")
    )
    key_str = str(key_str).strip()
    if not key_str:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Session encryption key (SESSION_ENCRYPTION_KEY) is not configured.",
        )
    try:
        return Fernet(key_str.encode("utf-8"))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Invalid SESSION_ENCRYPTION_KEY configuration.",
        ) from exc


def _get_oauth_client_credentials() -> tuple[str, str]:
    client_id = (settings.sf_oauth_client_id or settings.sf_client_id or "").strip()
    raw_secret = settings.sf_oauth_client_secret
    client_secret = (
        raw_secret.get_secret_value()
        if hasattr(raw_secret, "get_secret_value")
        else (raw_secret or "")
    )
    client_secret = str(client_secret).strip()
    if not client_id or not client_secret:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Salesforce OAuth client credentials are not configured.",
        )
    return client_id, client_secret


def _compute_pkce_challenge(code_verifier: str) -> str:
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def _extract_origin(url_value: str) -> str:
    parsed = urlparse(url_value.strip())
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"
    return ""


def verify_csrf_origin(request: Request) -> None:
    """
    Defense-in-depth CSRF check for state-changing POST endpoints alongside SameSite=Lax cookies.
    Validates Origin (or Referer fallback) against configured CORS origins and request host.
    """
    allowed = {
        origin
        for item in (getattr(settings, "cors_origins", []) or [])
        if item != "*" and (origin := _extract_origin(item))
    }
    req_origin = _extract_origin(str(request.base_url))
    if req_origin:
        allowed.add(req_origin)
    redirect_origin = _extract_origin(getattr(settings, "sf_oauth_redirect_uri", "") or "")
    if redirect_origin:
        allowed.add(redirect_origin)

    origin_hdr = request.headers.get("origin")
    if origin_hdr:
        if _extract_origin(origin_hdr) not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="CSRF validation failed: Origin not allowed.",
            )
        return

    referer_hdr = request.headers.get("referer")
    if referer_hdr:
        if _extract_origin(referer_hdr) not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="CSRF validation failed: Referer not allowed.",
            )


async def _store_pkce_state(pool: Any, state: str, code_verifier: str, ttl_seconds: int = _PKCE_TTL_SECONDS) -> None:
    fernet = _get_fernet()
    state_hash = _hash_token(state)
    encrypted_verifier = fernet.encrypt(code_verifier.encode("utf-8"))
    expires_at = datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)

    if pool is not None:
        async with _get_conn(pool) as conn:
            await conn.execute(
                """
                INSERT INTO sf_oauth_pkce_states (state_hash, code_verifier, expires_at)
                VALUES (%(state_hash)s, %(code_verifier)s, %(expires_at)s)
                ON CONFLICT (state_hash) DO UPDATE SET
                    code_verifier = EXCLUDED.code_verifier,
                    expires_at = EXCLUDED.expires_at;
                """,
                {
                    "state_hash": state_hash,
                    "code_verifier": encrypted_verifier,
                    "expires_at": expires_at,
                },
            )
    else:
        _MEMORY_PKCE_STATES[state_hash] = (encrypted_verifier, expires_at)


async def _consume_pkce_state(pool: Any, state: str) -> Optional[str]:
    fernet = _get_fernet()
    state_hash = _hash_token(state)
    now = datetime.now(timezone.utc)

    if pool is not None:
        async with _get_conn(pool) as conn:
            cursor = await conn.execute(
                """
                DELETE FROM sf_oauth_pkce_states
                WHERE state_hash = %(state_hash)s
                RETURNING code_verifier, expires_at;
                """,
                {"state_hash": state_hash},
            )
            row = await cursor.fetchone()
        if not row:
            return None
        encrypted_verifier, expires_at = bytes(row[0]), row[1]
    else:
        entry = _MEMORY_PKCE_STATES.pop(state_hash, None)
        if not entry:
            return None
        encrypted_verifier, expires_at = entry

    if expires_at is None or expires_at <= now:
        return None
    try:
        return fernet.decrypt(encrypted_verifier).decode("utf-8")
    except InvalidToken:
        return None


async def save_oauth_session(
    pool: Any,
    sid: str,
    *,
    sf_user_id: str,
    sf_username: str,
    sf_org_id: str,
    tenant_id: str,
    payload: dict[str, Any],
    ttl_seconds: Optional[int] = None,
) -> str:
    fernet = _get_fernet()
    session_hash = _hash_token(sid)
    ttl = ttl_seconds if ttl_seconds is not None else int(getattr(settings, "session_ttl_seconds", 28800))
    expires_at = datetime.now(timezone.utc) + timedelta(seconds=ttl)
    encrypted_blob = fernet.encrypt(json.dumps(payload).encode("utf-8"))

    if pool is not None:
        async with _get_conn(pool) as conn:
            await conn.execute(
                """
                INSERT INTO sf_oauth_sessions (
                    session_hash, sf_user_id, sf_username, sf_org_id, tenant_id,
                    encrypted_blob, expires_at, updated_at
                ) VALUES (
                    %(session_hash)s, %(sf_user_id)s, %(sf_username)s, %(sf_org_id)s, %(tenant_id)s,
                    %(encrypted_blob)s, %(expires_at)s, now()
                )
                ON CONFLICT (session_hash) DO UPDATE SET
                    sf_user_id = EXCLUDED.sf_user_id,
                    sf_username = EXCLUDED.sf_username,
                    sf_org_id = EXCLUDED.sf_org_id,
                    tenant_id = EXCLUDED.tenant_id,
                    encrypted_blob = EXCLUDED.encrypted_blob,
                    expires_at = EXCLUDED.expires_at,
                    updated_at = now();
                """,
                {
                    "session_hash": session_hash,
                    "sf_user_id": sf_user_id,
                    "sf_username": sf_username,
                    "sf_org_id": sf_org_id,
                    "tenant_id": tenant_id,
                    "encrypted_blob": encrypted_blob,
                    "expires_at": expires_at,
                },
            )
    else:
        _MEMORY_OAUTH_SESSIONS[session_hash] = {
            "session_hash": session_hash,
            "sf_user_id": sf_user_id,
            "sf_username": sf_username,
            "sf_org_id": sf_org_id,
            "tenant_id": tenant_id,
            "encrypted_blob": encrypted_blob,
            "expires_at": expires_at,
        }
    return session_hash


async def load_oauth_session_by_hash(session_hash: str, pool: Any = None) -> Optional[dict[str, Any]]:
    if not session_hash:
        return None
    fernet = _get_fernet()
    now = datetime.now(timezone.utc)

    if pool is not None:
        async with _get_conn(pool) as conn:
            cursor = await conn.execute(
                """
                SELECT sf_user_id, sf_username, sf_org_id, tenant_id, encrypted_blob, expires_at
                FROM sf_oauth_sessions
                WHERE session_hash = %(session_hash)s;
                """,
                {"session_hash": session_hash},
            )
            row = await cursor.fetchone()
        if not row:
            return None
        sf_user_id, sf_username, sf_org_id, tenant_id, encrypted_blob, expires_at = (
            row[0],
            row[1],
            row[2],
            row[3],
            bytes(row[4]),
            row[5],
        )
    else:
        entry = _MEMORY_OAUTH_SESSIONS.get(session_hash)
        if not entry:
            return None
        sf_user_id = entry["sf_user_id"]
        sf_username = entry["sf_username"]
        sf_org_id = entry["sf_org_id"]
        tenant_id = entry["tenant_id"]
        encrypted_blob = bytes(entry["encrypted_blob"])
        expires_at = entry["expires_at"]

    if expires_at is None or expires_at <= now:
        await delete_oauth_session(session_hash, pool=pool)
        return None

    try:
        secret_payload = json.loads(fernet.decrypt(encrypted_blob).decode("utf-8"))
    except (InvalidToken, json.JSONDecodeError, TypeError):
        await delete_oauth_session(session_hash, pool=pool)
        return None

    return {
        "session_hash": session_hash,
        "sf_user_id": sf_user_id,
        "sf_username": sf_username,
        "sf_org_id": sf_org_id,
        "tenant_id": tenant_id,
        "access_token": secret_payload.get("access_token", ""),
        "refresh_token": secret_payload.get("refresh_token", ""),
        "instance_url": secret_payload.get("instance_url", ""),
        "display_name": secret_payload.get("display_name", sf_username),
        "email": secret_payload.get("email", ""),
        "expires_at": expires_at,
    }


async def load_oauth_session(sid: str, pool: Any = None) -> Optional[dict[str, Any]]:
    if not sid:
        return None
    return await load_oauth_session_by_hash(_hash_token(sid), pool=pool)


async def delete_oauth_session(session_hash: str, pool: Any = None) -> None:
    if not session_hash:
        return
    if pool is not None:
        async with _get_conn(pool) as conn:
            await conn.execute(
                "DELETE FROM sf_oauth_sessions WHERE session_hash = %(session_hash)s;",
                {"session_hash": session_hash},
            )
    else:
        _MEMORY_OAUTH_SESSIONS.pop(session_hash, None)


async def _update_session_tokens(
    session_hash: str,
    pool: Any,
    sess: dict[str, Any],
    *,
    access_token: str,
    refresh_token: Optional[str] = None,
    instance_url: Optional[str] = None,
) -> None:
    fernet = _get_fernet()
    updated_payload = {
        "access_token": access_token,
        "refresh_token": refresh_token or sess.get("refresh_token", ""),
        "instance_url": instance_url or sess.get("instance_url", ""),
        "display_name": sess.get("display_name", sess["sf_username"]),
        "email": sess.get("email", ""),
    }
    encrypted_blob = fernet.encrypt(json.dumps(updated_payload).encode("utf-8"))
    new_expires_at = datetime.now(timezone.utc) + timedelta(
        seconds=int(getattr(settings, "session_ttl_seconds", 28800))
    )

    if pool is not None:
        async with _get_conn(pool) as conn:
            await conn.execute(
                """
                UPDATE sf_oauth_sessions
                SET encrypted_blob = %(encrypted_blob)s,
                    expires_at = %(expires_at)s,
                    updated_at = now()
                WHERE session_hash = %(session_hash)s;
                """,
                {
                    "session_hash": session_hash,
                    "encrypted_blob": encrypted_blob,
                    "expires_at": new_expires_at,
                },
            )
    else:
        if session_hash in _MEMORY_OAUTH_SESSIONS:
            _MEMORY_OAUTH_SESSIONS[session_hash]["encrypted_blob"] = encrypted_blob
            _MEMORY_OAUTH_SESSIONS[session_hash]["expires_at"] = new_expires_at


async def _get_session_refresh_lock(session_hash: str) -> asyncio.Lock:
    async with _REFRESH_LOCKS_GUARD:
        lock = _REFRESH_LOCKS.get(session_hash)
        if lock is None:
            lock = asyncio.Lock()
            _REFRESH_LOCKS[session_hash] = lock
        return lock


async def refresh_session_access_token(
    session_hash: str,
    pool: Any = None,
    failed_token: Optional[str] = None,
) -> str:
    """
    Refresh the user's Salesforce access_token using a per-session asyncio.Lock.
    Uses double-checked locking so concurrent 401 responses trigger at most 1 refresh call.
    Destroys the session and raises HTTP 401 if Salesforce rejects the refresh token.
    """
    lock = await _get_session_refresh_lock(session_hash)
    async with lock:
        sess = await load_oauth_session_by_hash(session_hash, pool=pool)
        if not sess:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Salesforce session expired. Please sign in again.",
            )

        # Double-check: another concurrent request may have already rotated the token
        current_token = sess.get("access_token") or ""
        if failed_token and current_token and current_token != failed_token:
            return current_token

        refresh_token = sess.get("refresh_token") or ""
        if not refresh_token:
            await delete_oauth_session(session_hash, pool=pool)
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Salesforce refresh token unavailable. Please sign in again.",
            )

        client_id, client_secret = _get_oauth_client_credentials()
        token_url = f"{settings.sf_login_url.rstrip('/')}/services/oauth2/token"

        async with _create_http_client() as client:
            resp = await client.post(
                token_url,
                data={
                    "grant_type": "refresh_token",
                    "refresh_token": refresh_token,
                    "client_id": client_id,
                    "client_secret": client_secret,
                },
            )

        if resp.status_code >= 400:
            # invalid_grant / revoked / user deactivated -> destroy session immediately
            await delete_oauth_session(session_hash, pool=pool)
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Salesforce session revoked or expired. Please sign in again.",
            )

        try:
            token_data = resp.json()
            new_access_token = token_data["access_token"]
        except (ValueError, KeyError, TypeError) as exc:
            await delete_oauth_session(session_hash, pool=pool)
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid token refresh response from Salesforce.",
            ) from exc

        await _update_session_tokens(
            session_hash,
            pool,
            sess,
            access_token=new_access_token,
            refresh_token=token_data.get("refresh_token") or refresh_token,
            instance_url=token_data.get("instance_url") or sess.get("instance_url"),
        )
        return new_access_token


def build_session_refresh_callback(session_hash: str, pool: Any, initial_token: str):
    """Build an async callback invoked by SalesforceAsyncClient on HTTP 401."""
    current = {"token": initial_token}

    async def _refresh_cb() -> str:
        fresh = await refresh_session_access_token(
            session_hash=session_hash,
            pool=pool,
            failed_token=current["token"],
        )
        current["token"] = fresh
        return fresh

    return _refresh_cb


@auth_router.get("/login")
async def salesforce_login(pool: Any = Depends(get_db_pool)):
    if not getattr(settings, "sf_oauth_enabled", False):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Salesforce OAuth PKCE login is not enabled.",
        )

    client_id, _ = _get_oauth_client_credentials()
    state = secrets.token_urlsafe(32)
    code_verifier = secrets.token_urlsafe(64)
    code_challenge = _compute_pkce_challenge(code_verifier)

    await _store_pkce_state(pool, state, code_verifier, ttl_seconds=_PKCE_TTL_SECONDS)

    params = urlencode({
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": settings.sf_oauth_redirect_uri,
        "scope": settings.sf_oauth_scopes,
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
    })
    authorize_url = f"{settings.sf_login_url.rstrip('/')}/services/oauth2/authorize?{params}"
    return RedirectResponse(
        url=authorize_url,
        status_code=status.HTTP_302_FOUND,
        headers={"Cache-Control": "no-store"},
    )


@auth_router.get("/callback")
async def salesforce_callback(
    code: Optional[str] = None,
    state: Optional[str] = None,
    error: Optional[str] = None,
    error_description: Optional[str] = None,
    pool: Any = Depends(get_db_pool),
):
    if not getattr(settings, "sf_oauth_enabled", False):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Salesforce OAuth PKCE login is not enabled.",
        )

    if error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Salesforce OAuth error: {error_description or error}",
        )
    if not code or not state:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing authorization code or state parameter.",
        )

    code_verifier = await _consume_pkce_state(pool, state)
    if not code_verifier:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid, expired, or replayed OAuth state.",
        )

    client_id, client_secret = _get_oauth_client_credentials()
    token_url = f"{settings.sf_login_url.rstrip('/')}/services/oauth2/token"

    async with _create_http_client() as client:
        token_resp = await client.post(
            token_url,
            data={
                "grant_type": "authorization_code",
                "code": code,
                "client_id": client_id,
                "client_secret": client_secret,
                "redirect_uri": settings.sf_oauth_redirect_uri,
                "code_verifier": code_verifier,
            },
        )
        if token_resp.status_code >= 400:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Salesforce token exchange failed.",
            )
        try:
            token_data = token_resp.json()
            access_token = token_data["access_token"]
            instance_url = token_data["instance_url"]
        except (ValueError, KeyError, TypeError) as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid token response from Salesforce.",
            ) from exc

        parsed_inst = urlparse(str(instance_url))
        if parsed_inst.scheme not in ("https", "http") or not parsed_inst.netloc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid Salesforce instance_url returned.",
            )

        userinfo_url = f"{str(instance_url).rstrip('/')}/services/oauth2/userinfo"
        ui_resp = await client.get(
            userinfo_url,
            headers={"Authorization": f"Bearer {access_token}"},
        )
        if ui_resp.status_code >= 400:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Failed to verify Salesforce user identity.",
            )
        try:
            userinfo = ui_resp.json()
        except (ValueError, TypeError) as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid userinfo response from Salesforce.",
            ) from exc

    sf_user_id = str(userinfo.get("user_id") or userinfo.get("sub") or "").strip()
    sf_username = str(
        userinfo.get("preferred_username") or userinfo.get("email") or sf_user_id
    ).strip()
    sf_org_id = str(userinfo.get("organization_id") or "default").strip()
    display_name = str(userinfo.get("name") or sf_username).strip()
    email = str(userinfo.get("email") or "").strip()

    if not sf_user_id or not sf_username:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Salesforce userinfo missing required identity fields.",
        )

    sid = secrets.token_urlsafe(32)
    await save_oauth_session(
        pool,
        sid,
        sf_user_id=sf_user_id,
        sf_username=sf_username,
        sf_org_id=sf_org_id,
        tenant_id=sf_org_id,
        payload={
            "access_token": access_token,
            "refresh_token": token_data.get("refresh_token", ""),
            "instance_url": str(instance_url).rstrip("/"),
            "display_name": display_name,
            "email": email,
        },
    )

    resp = RedirectResponse(
        url="/ui/",
        status_code=status.HTTP_302_FOUND,
        headers={"Cache-Control": "no-store"},
    )
    resp.set_cookie(
        key=settings.session_cookie_name,
        value=sid,
        httponly=True,
        secure=(settings.environment == "production"),
        samesite="lax",
        max_age=int(getattr(settings, "session_ttl_seconds", 28800)),
        path="/",
    )
    return resp


@auth_router.get("/me")
async def salesforce_me(request: Request, pool: Any = Depends(get_db_pool)):
    oauth_enabled = bool(getattr(settings, "sf_oauth_enabled", False))
    if not oauth_enabled:
        return {"authenticated": False, "oauth_enabled": False}

    sid = request.cookies.get(settings.session_cookie_name)
    if not sid:
        return {"authenticated": False, "oauth_enabled": True}

    sess = await load_oauth_session(sid, pool=pool)
    if not sess:
        return {"authenticated": False, "oauth_enabled": True}

    # Never expose access_token or refresh_token to browser JS
    return {
        "authenticated": True,
        "oauth_enabled": True,
        "display_name": sess["display_name"],
        "sf_username": sess["sf_username"],
        "sf_user_id": sess["sf_user_id"],
        "sf_org_id": sess["sf_org_id"],
        "email": sess["email"],
    }


@auth_router.post("/logout")
async def salesforce_logout(request: Request, pool: Any = Depends(get_db_pool)):
    verify_csrf_origin(request)
    sid = request.cookies.get(settings.session_cookie_name)
    if sid:
        sess = await load_oauth_session(sid, pool=pool)
        if sess:
            revoke_token = sess.get("refresh_token") or sess.get("access_token")
            instance_url = (sess.get("instance_url") or settings.sf_login_url).rstrip("/")
            if revoke_token:
                try:
                    async with _create_http_client() as client:
                        await client.post(
                            f"{instance_url}/services/oauth2/revoke",
                            data={"token": revoke_token},
                        )
                except Exception as exc:
                    logger.warning("Best-effort Salesforce token revocation failed: %s", exc)
            await delete_oauth_session(sess["session_hash"], pool=pool)
        else:
            await delete_oauth_session(_hash_token(sid), pool=pool)

    resp = JSONResponse(
        {"authenticated": False, "logged_out": True},
        headers={"Cache-Control": "no-store"},
    )
    resp.delete_cookie(
        key=settings.session_cookie_name,
        path="/",
        httponly=True,
        secure=(settings.environment == "production"),
        samesite="lax",
    )
    return resp
