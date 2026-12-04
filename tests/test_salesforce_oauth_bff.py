"""
Negative Security & Functional Tests for Approach 1:
Salesforce OAuth 2.0 Authorization Code + PKCE (BFF Pattern).

Covers all 10 required test cases + CSRF origin check:
  1. test_login_redirects_with_pkce_s256_and_state
  2. test_callback_rejects_missing_or_replayed_state
  3. test_callback_sets_httponly_cookie_and_encrypts_tokens
  4. test_spoofed_sf_username_in_body_rejected_or_ignored
  5. test_unauthenticated_chat_returns_401
  6. test_expired_token_refreshes_once_under_concurrent_401
  7. test_revoked_refresh_token_destroys_session_and_returns_401
  8. test_logout_revokes_and_deletes_session
  9. test_access_token_never_persisted_in_checkpoint_or_audit
 10. test_prod_refuses_dev_mode_startup
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import uuid
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from cryptography.fernet import Fernet
from fastapi import HTTPException
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from src.api import auth_salesforce
from src.api.app import app
from src.api.dependencies import get_active_graph, get_db_pool
from src.clients.salesforce_client import SalesforceAsyncClient
from src.config import Settings
from src.graph.approval import build_human_approval_node
from src.graph.state import RAGState
from src.startup_validation import validate_runtime_config


@pytest.fixture
def fernet_key() -> str:
    return Fernet.generate_key().decode()


@pytest.fixture
def oauth_settings(fernet_key: str) -> Settings:
    return Settings(
        environment="development",
        dev_mode=False,
        sf_oauth_enabled=True,
        sf_oauth_client_id="sf-connected-app-cid",
        sf_oauth_client_secret="sf-connected-app-secret",
        sf_oauth_redirect_uri="http://localhost:8000/auth/salesforce/callback",
        sf_login_url="https://login.salesforce.com",
        session_encryption_key=fernet_key,
        session_cookie_name="nexus_sf_sid",
        session_ttl_seconds=28800,
        cors_origins=["http://localhost:8000"],
        postgres_url=None,
    )


@pytest.fixture(autouse=True)
def clean_oauth_memory():
    auth_salesforce._MEMORY_PKCE_STATES.clear()
    auth_salesforce._MEMORY_OAUTH_SESSIONS.clear()
    auth_salesforce._REFRESH_LOCKS.clear()
    app.dependency_overrides.clear()
    yield
    auth_salesforce._MEMORY_PKCE_STATES.clear()
    auth_salesforce._MEMORY_OAUTH_SESSIONS.clear()
    auth_salesforce._REFRESH_LOCKS.clear()
    app.dependency_overrides.clear()


def _patch_oauth_settings(monkeypatch, oauth_settings: Settings):
    monkeypatch.setattr(auth_salesforce, "settings", oauth_settings)
    monkeypatch.setattr("src.api.routes.settings", oauth_settings)
    app.dependency_overrides[get_db_pool] = lambda: None


class _FakeAsyncHttpClient:
    """Minimal async HTTP client mock supporting context manager + post/get."""

    def __init__(self, handler):
        self._handler = handler

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def post(self, url: str, **kwargs) -> httpx.Response:
        return await self._handler("POST", url, **kwargs)

    async def get(self, url: str, **kwargs) -> httpx.Response:
        return await self._handler("GET", url, **kwargs)


def test_login_redirects_with_pkce_s256_and_state(monkeypatch, oauth_settings):
    _patch_oauth_settings(monkeypatch, oauth_settings)
    client = TestClient(app, raise_server_exceptions=False)

    resp = client.get("/auth/salesforce/login", follow_redirects=False)
    assert resp.status_code == 302

    location = resp.headers["location"]
    parsed = urlparse(location)
    assert f"{parsed.scheme}://{parsed.netloc}{parsed.path}" == "https://login.salesforce.com/services/oauth2/authorize"

    qs = parse_qs(parsed.query)
    assert qs["code_challenge_method"] == ["S256"]
    assert qs["response_type"] == ["code"]
    assert qs["client_id"] == ["sf-connected-app-cid"]
    assert qs["redirect_uri"] == ["http://localhost:8000/auth/salesforce/callback"]
    assert len(qs["state"][0]) >= 20
    assert len(qs["code_challenge"][0]) >= 32

    state_hash = hashlib.sha256(qs["state"][0].encode("utf-8")).hexdigest()
    assert state_hash in auth_salesforce._MEMORY_PKCE_STATES
    encrypted_verifier, _ = auth_salesforce._MEMORY_PKCE_STATES[state_hash]

    # Verifier stored encrypted, never plaintext, and matches S256 challenge
    fernet = Fernet(oauth_settings.session_encryption_key.get_secret_value().encode("utf-8"))
    verifier = fernet.decrypt(encrypted_verifier).decode("utf-8")
    assert verifier.encode("utf-8") not in encrypted_verifier
    expected_challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).rstrip(b"=").decode("ascii")
    assert qs["code_challenge"][0] == expected_challenge


def test_callback_rejects_missing_or_replayed_state(monkeypatch, oauth_settings):
    _patch_oauth_settings(monkeypatch, oauth_settings)

    async def sf_handler(method: str, url: str, **kwargs):
        if url.endswith("/services/oauth2/token"):
            return httpx.Response(
                200,
                json={
                    "access_token": "sf_tok_replay_test",
                    "refresh_token": "sf_ref_replay_test",
                    "instance_url": "https://acme.my.salesforce.com",
                },
            )
        if url.endswith("/services/oauth2/userinfo"):
            return httpx.Response(
                200,
                json={
                    "user_id": "005xx000001USERA",
                    "preferred_username": "alice@acme.com",
                    "organization_id": "00Dxx000000ORG1",
                    "name": "Alice",
                    "email": "alice@acme.com",
                },
            )
        return httpx.Response(404)

    monkeypatch.setattr(auth_salesforce, "_create_http_client", lambda: _FakeAsyncHttpClient(sf_handler))
    client = TestClient(app, raise_server_exceptions=False)

    # Missing state / code
    assert client.get("/auth/salesforce/callback?code=abc", follow_redirects=False).status_code == 400
    assert client.get("/auth/salesforce/callback?state=bogus", follow_redirects=False).status_code == 400
    assert client.get("/auth/salesforce/callback?code=abc&state=unknown-state", follow_redirects=False).status_code == 400

    # Valid login -> first callback succeeds, second replay with same state fails 400
    login_resp = client.get("/auth/salesforce/login", follow_redirects=False)
    state = parse_qs(urlparse(login_resp.headers["location"]).query)["state"][0]

    first_cb = client.get(f"/auth/salesforce/callback?code=auth-code-1&state={state}", follow_redirects=False)
    assert first_cb.status_code == 302

    replay_cb = client.get(f"/auth/salesforce/callback?code=auth-code-1&state={state}", follow_redirects=False)
    assert replay_cb.status_code == 400


def test_callback_sets_httponly_cookie_and_encrypts_tokens(monkeypatch, oauth_settings):
    _patch_oauth_settings(monkeypatch, oauth_settings)
    secret_access = "00DxxSECRET_ACCESS_TOKEN_VALUE"
    secret_refresh = "5AepSECRET_REFRESH_TOKEN_VALUE"

    async def sf_handler(method: str, url: str, **kwargs):
        if url.endswith("/services/oauth2/token"):
            return httpx.Response(
                200,
                json={
                    "access_token": secret_access,
                    "refresh_token": secret_refresh,
                    "instance_url": "https://acme.my.salesforce.com",
                },
            )
        if url.endswith("/services/oauth2/userinfo"):
            return httpx.Response(
                200,
                json={
                    "user_id": "005xx000001USERA",
                    "preferred_username": "alice@acme.com",
                    "organization_id": "00Dxx000000ORG1",
                    "name": "Alice Smith",
                    "email": "alice@acme.com",
                },
            )
        return httpx.Response(404)

    monkeypatch.setattr(auth_salesforce, "_create_http_client", lambda: _FakeAsyncHttpClient(sf_handler))
    client = TestClient(app, raise_server_exceptions=False)

    login_resp = client.get("/auth/salesforce/login", follow_redirects=False)
    state = parse_qs(urlparse(login_resp.headers["location"]).query)["state"][0]

    cb_resp = client.get(f"/auth/salesforce/callback?code=code123&state={state}", follow_redirects=False)
    assert cb_resp.status_code == 302
    assert cb_resp.headers["location"] == "/ui/"

    set_cookie = cb_resp.headers.get("set-cookie", "")
    assert "nexus_sf_sid=" in set_cookie
    assert "httponly" in set_cookie.lower()
    assert "samesite=lax" in set_cookie.lower()

    raw_sid = cb_resp.cookies.get("nexus_sf_sid")
    assert raw_sid
    # Raw SID must NEVER be the DB key
    assert raw_sid not in auth_salesforce._MEMORY_OAUTH_SESSIONS

    expected_hash = hashlib.sha256(raw_sid.encode("utf-8")).hexdigest()
    assert expected_hash in auth_salesforce._MEMORY_OAUTH_SESSIONS
    row = auth_salesforce._MEMORY_OAUTH_SESSIONS[expected_hash]
    assert secret_access.encode("utf-8") not in row["encrypted_blob"]
    assert secret_refresh.encode("utf-8") not in row["encrypted_blob"]

    # /me returns only safe display metadata, zero tokens
    me_resp = client.get("/auth/salesforce/me", cookies={"nexus_sf_sid": raw_sid})
    assert me_resp.status_code == 200
    me_json = me_resp.json()
    assert me_json["authenticated"] is True
    assert me_json["sf_username"] == "alice@acme.com"
    assert secret_access not in json.dumps(me_json)
    assert secret_refresh not in json.dumps(me_json)


def test_spoofed_sf_username_in_body_rejected_or_ignored(monkeypatch, oauth_settings):
    # Even if dev_mode=True, OAuth BFF ignores any body sf_username completely
    oauth_settings.dev_mode = True
    _patch_oauth_settings(monkeypatch, oauth_settings)

    captured = []

    class CaptureGraph:
        async def aget_state(self, config):
            class Snap:
                values = {}
                next = ()
                tasks = []
            return Snap()

        async def astream(self, inputs, config, stream_mode="values"):
            captured.append((inputs, config))
            yield {"answer": "ok"}

    app.dependency_overrides[get_active_graph] = lambda: CaptureGraph()

    sid = "sid-user-a-token"
    asyncio.run(
        auth_salesforce.save_oauth_session(
            None,
            sid,
            sf_user_id="005xxUSERA",
            sf_username="userA@corp.com",
            sf_org_id="00DxxORG1",
            tenant_id="00DxxORG1",
            payload={
                "access_token": "tok-userA",
                "refresh_token": "ref-userA",
                "instance_url": "https://acme.my.salesforce.com",
                "display_name": "User A",
                "email": "userA@corp.com",
            },
        )
    )

    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post(
        "/chat",
        cookies={"nexus_sf_sid": sid},
        json={
            "question": "Show bookings",
            "thread_id": f"thr-{uuid.uuid4().hex[:12]}",
            "sf_username": "userB@corp.com",
        },
    )
    assert resp.status_code == 200
    inputs, cfg = captured[-1]
    assert inputs["sf_username"] == "userA@corp.com"
    assert cfg["configurable"]["sf_username"] == "userA@corp.com"
    assert cfg["configurable"]["__sf_delegated__"].access_token == "tok-userA"
    assert "sf_access_token" not in cfg["configurable"]
    assert "userB@corp.com" not in json.dumps(inputs, default=str)


def test_unauthenticated_chat_returns_401(monkeypatch, oauth_settings):
    _patch_oauth_settings(monkeypatch, oauth_settings)
    client = TestClient(app, raise_server_exceptions=False)

    assert client.post("/chat", json={"question": "Hello"}).status_code == 401
    assert client.post("/chat/stream", json={"question": "Hello"}).status_code == 401
    assert client.post("/chat/resume", json={"thread_id": "thread-12345678", "decision": "Approve"}).status_code == 401
    assert client.get("/threads").status_code == 401
    # Invalid cookie also fails closed
    assert client.post("/chat", cookies={"nexus_sf_sid": "forged-sid"}, json={"question": "Hello"}).status_code == 401


@pytest.mark.asyncio
async def test_expired_token_refreshes_once_under_concurrent_401(monkeypatch, oauth_settings):
    monkeypatch.setattr(auth_salesforce, "settings", oauth_settings)
    sid = "sid-concurrent-refresh"
    session_hash = await auth_salesforce.save_oauth_session(
        None,
        sid,
        sf_user_id="005xxUSERA",
        sf_username="alice@acme.com",
        sf_org_id="00DxxORG1",
        tenant_id="00DxxORG1",
        payload={
            "access_token": "test-expired-token-1",
            "refresh_token": "test-refresh-token-1",
            "instance_url": "https://acme.my.salesforce.com",
            "display_name": "Alice",
            "email": "alice@acme.com",
        },
    )

    refresh_call_count = 0

    async def oauth_http_handler(method: str, url: str, **kwargs):
        nonlocal refresh_call_count
        if url.endswith("/services/oauth2/token"):
            refresh_call_count += 1
            await asyncio.sleep(0.05)  # force both concurrent 401s to collide on the lock
            return httpx.Response(
                200,
                json={
                    "access_token": "test-fresh-token-2",
                    "refresh_token": "test-refresh-token-2",
                    "instance_url": "https://acme.my.salesforce.com",
                },
            )
        return httpx.Response(404)

    monkeypatch.setattr(auth_salesforce, "_create_http_client", lambda: _FakeAsyncHttpClient(oauth_http_handler))

    async def api_handler(request: httpx.Request) -> httpx.Response:
        auth_hdr = request.headers.get("Authorization", "")
        if auth_hdr == "Bearer test-expired-token-1":
            return httpx.Response(401, json=[{"errorCode": "INVALID_SESSION_ID", "message": "Session expired"}])
        if auth_hdr == "Bearer test-fresh-token-2":
            return httpx.Response(200, json={"success": True, "data": [{"id": "006123", "name": "Deal 1"}]})
        return httpx.Response(403)

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(api_handler))
    sf_client = SalesforceAsyncClient(
        client_id="sf-connected-app-cid",
        login_url="https://login.salesforce.com",
        private_key_path=None,
        domain="https://acme.my.salesforce.com",
        http_client=mock_http,
    )
    refresh_cb = auth_salesforce.build_session_refresh_callback(session_hash, None, "test-expired-token-1")

    res1, res2 = await asyncio.gather(
        sf_client.get_opportunities("alice@acme.com", access_token="test-expired-token-1", instance_url="https://acme.my.salesforce.com", refresh_cb=refresh_cb),
        sf_client.get_opportunities("alice@acme.com", access_token="test-expired-token-1", instance_url="https://acme.my.salesforce.com", refresh_cb=refresh_cb),
    )
    await mock_http.aclose()

    assert refresh_call_count == 1
    assert res1["success"] is True
    assert res2["success"] is True


@pytest.mark.asyncio
async def test_revoked_refresh_token_destroys_session_and_returns_401(monkeypatch, oauth_settings):
    monkeypatch.setattr(auth_salesforce, "settings", oauth_settings)
    monkeypatch.setattr("src.api.routes.settings", oauth_settings)

    sid = "sid-revoked-test"
    session_hash = await auth_salesforce.save_oauth_session(
        None,
        sid,
        sf_user_id="005xxDEACTIVATED",
        sf_username="deactivated@acme.com",
        sf_org_id="00DxxORG1",
        tenant_id="00DxxORG1",
        payload={
            "access_token": "expired-tok",
            "refresh_token": "revoked-refresh-tok",
            "instance_url": "https://acme.my.salesforce.com",
            "display_name": "Deactivated User",
            "email": "deactivated@acme.com",
        },
    )

    async def revoked_handler(method: str, url: str, **kwargs):
        return httpx.Response(400, json={"error": "invalid_grant", "error_description": "expired access/refresh token"})

    monkeypatch.setattr(auth_salesforce, "_create_http_client", lambda: _FakeAsyncHttpClient(revoked_handler))

    with pytest.raises(HTTPException) as exc_info:
        await auth_salesforce.refresh_session_access_token(session_hash, pool=None, failed_token="expired-tok")
    assert exc_info.value.status_code == 401
    assert session_hash not in auth_salesforce._MEMORY_OAUTH_SESSIONS

    # Subsequent API call with the old cookie fails closed with 401
    app.dependency_overrides[get_db_pool] = lambda: None
    client = TestClient(app, raise_server_exceptions=False)
    assert client.post("/chat", cookies={"nexus_sf_sid": sid}, json={"question": "Hello"}).status_code == 401


def test_logout_revokes_and_deletes_session(monkeypatch, oauth_settings):
    _patch_oauth_settings(monkeypatch, oauth_settings)
    revoked_tokens = []

    async def sf_handler(method: str, url: str, **kwargs):
        if url.endswith("/services/oauth2/revoke"):
            revoked_tokens.append(kwargs.get("data", {}).get("token"))
            return httpx.Response(200, text="ok")
        return httpx.Response(404)

    monkeypatch.setattr(auth_salesforce, "_create_http_client", lambda: _FakeAsyncHttpClient(sf_handler))

    sid = "sid-logout-test"
    session_hash = asyncio.run(
        auth_salesforce.save_oauth_session(
            None,
            sid,
            sf_user_id="005xxUSERA",
            sf_username="alice@acme.com",
            sf_org_id="00DxxORG1",
            tenant_id="00DxxORG1",
            payload={
                "access_token": "tok-logout",
                "refresh_token": "ref-logout",
                "instance_url": "https://acme.my.salesforce.com",
                "display_name": "Alice",
                "email": "alice@acme.com",
            },
        )
    )

    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post("/auth/salesforce/logout", cookies={"nexus_sf_sid": sid})
    assert resp.status_code == 200
    assert resp.json()["logged_out"] is True
    assert "ref-logout" in revoked_tokens
    assert session_hash not in auth_salesforce._MEMORY_OAUTH_SESSIONS

    # Old cookie is now rejected
    assert client.post("/chat", cookies={"nexus_sf_sid": sid}, json={"question": "Hello"}).status_code == 401
    assert client.get("/threads", cookies={"nexus_sf_sid": sid}).status_code == 401


def test_access_token_never_persisted_in_checkpoint_or_audit(monkeypatch, oauth_settings):
    _patch_oauth_settings(monkeypatch, oauth_settings)
    secret_access = "00DxxSUPER_SECRET_DELEGATED_ACCESS_TOKEN"
    secret_refresh = "5AepSUPER_SECRET_DELEGATED_REFRESH_TOKEN"

    sid = "sid-hitl-leak-check"
    asyncio.run(
        auth_salesforce.save_oauth_session(
            None,
            sid,
            sf_user_id="005xxUSERA",
            sf_username="alice@acme.com",
            sf_org_id="00DxxORG1",
            tenant_id="00DxxORG1",
            payload={
                "access_token": secret_access,
                "refresh_token": secret_refresh,
                "instance_url": "https://acme.my.salesforce.com",
                "display_name": "Alice",
                "email": "alice@acme.com",
            },
        )
    )

    # Mock Salesforce client capturing delegated token passed from approval node
    observed_sf_calls = []

    class FakeSFClient:
        async def update_booking(self, username, booking_id, update_fields, idempotency_key=None, **kwargs):
            observed_sf_calls.append({"username": username, "booking_id": booking_id, **kwargs})
            return {"isSuccess": True, "statusCode": 200, "message": "Booking updated"}

    audit_calls = []

    async def fake_record_proposed(**kwargs):
        audit_calls.append(("proposed", kwargs))

    async def fake_record_decision(**kwargs):
        audit_calls.append(("decision", kwargs))

    async def fake_record_outcome(**kwargs):
        audit_calls.append(("outcome", kwargs))

    monkeypatch.setattr("src.graph.approval.record_proposed", fake_record_proposed)
    monkeypatch.setattr("src.graph.approval.record_decision", fake_record_decision)
    monkeypatch.setattr("src.graph.approval.record_outcome", fake_record_outcome)

    # Build a minimal LangGraph with MemorySaver + human_approval_node
    from langgraph.graph import StateGraph, END
    from langchain_core.messages import ToolMessage

    approval_node = build_human_approval_node(FakeSFClient(), pool=MagicMock())

    async def agent_stub(state: RAGState):
        # First pass: emit pending approval ToolMessage; second pass (after resume): finalize answer
        msgs = state.get("messages", [])
        if any(isinstance(m, ToolMessage) and "Success:" in str(m.content) for m in msgs):
            return {"answer": "Booking updated successfully."}
        return {
            "messages": [
                AIMessage(content="", tool_calls=[{"id": "tc-1", "name": "update_booking", "args": {}}]),
                ToolMessage(
                    id="tm-1",
                    tool_call_id="tc-1",
                    content=json.dumps({
                        "__requires_approval__": True,
                        "action_type": "booking_update",
                        "sf_username": "alice@acme.com",
                        "record_id": "a005g000001CCCCCC1",
                        "record_name": "BK-000001",
                        "update_fields": {"status": "Confirmed"},
                        "message": "Confirm BK-000001?",
                    }),
                ),
            ]
        }

    def route_after_agent(state: RAGState):
        msgs = state.get("messages", [])
        if msgs and isinstance(msgs[-1], ToolMessage) and "__requires_approval__" in str(msgs[-1].content):
            return "human_approval"
        return END

    saver = MemorySaver()
    builder = StateGraph(RAGState)
    builder.add_node("agent", agent_stub)
    builder.add_node("human_approval", approval_node)
    builder.set_entry_point("agent")
    builder.add_conditional_edges("agent", route_after_agent, {"human_approval": "human_approval", END: END})
    builder.add_edge("human_approval", "agent")
    test_graph = builder.compile(checkpointer=saver)

    app.dependency_overrides[get_active_graph] = lambda: test_graph
    client = TestClient(app, raise_server_exceptions=False)
    tid = f"thr-hitl-{uuid.uuid4().hex[:10]}"

    r1 = client.post("/chat", cookies={"nexus_sf_sid": sid}, json={"question": "Confirm BK-000001", "thread_id": tid})
    assert r1.status_code == 200
    assert r1.json()["interrupted"] is True

    r2 = client.post("/chat/resume", cookies={"nexus_sf_sid": sid}, json={"thread_id": tid, "decision": "Approve"})
    assert r2.status_code == 200
    assert r2.json()["interrupted"] is False
    assert "Booking updated" in r2.json()["answer"]

    # Delegated access_token WAS used for live execution
    assert len(observed_sf_calls) == 1
    assert observed_sf_calls[0]["access_token"] == secret_access
    assert observed_sf_calls[0]["instance_url"] == "https://acme.my.salesforce.com"

    # Zero tokens persisted in MemorySaver checkpoints or audit log payloads
    checkpoints_dump = repr(list(saver.storage.values()))
    audit_dump = json.dumps(audit_calls, default=str)
    assert secret_access not in checkpoints_dump
    assert secret_refresh not in checkpoints_dump
    assert secret_access not in audit_dump
    assert secret_refresh not in audit_dump


def test_prod_refuses_dev_mode_startup(fernet_key):
    bad_settings = Settings(
        environment="production",
        dev_mode=True,
        sf_oauth_enabled=True,
        sf_oauth_client_id="cid",
        sf_oauth_client_secret="csec",
        sf_oauth_redirect_uri="https://app.corp.com/auth/salesforce/callback",
        session_encryption_key=fernet_key,
        postgres_url="postgresql://test_user:test_pass@localhost:5432/test_db",
    )
    fatals, _ = validate_runtime_config(bad_settings)
    assert any("DEV_MODE=true is forbidden when ENVIRONMENT=production" in f for f in fatals)

    # Valid production OAuth PKCE config WITHOUT server.key (sf_private_key_path=None) succeeds cleanly!
    good_settings = Settings(
        environment="production",
        dev_mode=False,
        sf_oauth_enabled=True,
        sf_oauth_client_id="cid",
        sf_oauth_client_secret="csec",
        sf_oauth_redirect_uri="https://app.corp.com/auth/salesforce/callback",
        session_encryption_key=fernet_key,
        sf_private_key_path=None,
        postgres_url="postgresql://test_user:test_pass@localhost:5432/test_db",
    )
    good_fatals, _ = validate_runtime_config(good_settings)
    assert good_fatals == []


def test_csrf_rejects_cross_origin_post(monkeypatch, oauth_settings):
    _patch_oauth_settings(monkeypatch, oauth_settings)
    client = TestClient(app, raise_server_exceptions=False)

    resp = client.post(
        "/auth/salesforce/logout",
        headers={"Origin": "https://evil-attacker.example.com"},
    )
    assert resp.status_code == 403
    assert "CSRF" in resp.json()["detail"]
