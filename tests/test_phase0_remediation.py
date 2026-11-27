"""
Phase 0 Remediation Regression Suite (P0.1 – P0.10).
Verifies both positive (expected pass) and negative (attack/failure rejected) behaviors.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import HTTPException
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, ToolMessage

from evals.mock_salesforce import MockSalesforceAsyncClient
from src.api.app import app
from src.api.dependencies import get_db_pool
from src.api.routes import (
    AuthUser,
    _check_and_store_jti,
    _prepare_chat_context,
    _seen_jtis,
    _verify_auth_and_get_user,
    _verify_salesforce_jwt,
    get_active_graph,
    get_graph_for_request,
)
from src.api.schemas import ChatRequest
from src.clients.salesforce_client import SalesforceAsyncClient
from src.config import Settings
from src.graph.approval import _build_idempotency_key, build_human_approval_node
from src.retrieval.bm25_store import BM25Store
from src.retrieval.citations import format_document_citation
from src.security.pii import MASK_EMAIL, MASK_PAN, PIIDetectedError, scrub_data
from src.security.sf_access import AccessResolver
from src.startup_validation import validate_runtime_config
from src.tools.document_search import build_document_search_tool
from src.tools.salesforce_tools import build_salesforce_opportunities_tool
from src.tools.travel_tools import _fmt_booking, _fmt_package, _fmt_payment
from src.vector_stores.qdrant_store import QdrantStore


# ---------------------------------------------------------------------------
# P0.1 — Auth Bypass in API_KEY_MAPPING-Only Mode
# ---------------------------------------------------------------------------


def test_p01_api_key_mapping_only_rejects_missing_and_wrong_keys(monkeypatch):
    test_settings = Settings(
        _env_file=None,
        api_secret_key=None,
        sf_auth_enabled=False,
        sf_default_username="fallback_user",
        api_key_mapping={
            "dummy-tenant-a-token": {"username": "alice@acme.com", "tenant_id": "acme"},
        },
    )
    monkeypatch.setattr("src.api.routes.settings", test_settings)

    # Positive: valid mapped key works
    user = _verify_auth_and_get_user(auth_bearer=None, api_key="dummy-tenant-a-token")
    assert user is not None
    assert user.username == "alice@acme.com"
    assert user.tenant_id == "acme"

    # Negative: missing key raises 401 (no fallthrough to default)
    with pytest.raises(HTTPException) as exc_missing:
        _verify_auth_and_get_user(auth_bearer=None, api_key=None)
    assert exc_missing.value.status_code == 401

    # Negative: wrong key raises 401
    with pytest.raises(HTTPException) as exc_wrong:
        _verify_auth_and_get_user(auth_bearer=None, api_key="dummy-wrong-token")
    assert exc_wrong.value.status_code == 401


def test_p01_http_endpoints_return_401_in_api_key_mapping_only_mode(monkeypatch):
    test_settings = Settings(
        _env_file=None,
        api_secret_key=None,
        sf_auth_enabled=False,
        api_key_mapping={
            "dummy-http-token": {"username": "alice@acme.com", "tenant_id": "acme"},
        },
    )
    monkeypatch.setattr("src.api.routes.settings", test_settings)
    app.dependency_overrides[get_active_graph] = lambda: MagicMock()
    app.dependency_overrides[get_db_pool] = lambda: None
    try:
        client = TestClient(app)
        endpoints = [
            ("POST", "/chat", {"question": "hello"}),
            ("POST", "/chat/stream", {"question": "hello"}),
            ("GET", "/threads", None),
            ("GET", "/audit/thread-12345678", None),
            ("GET", "/metrics", None),
        ]
        for method, path, body in endpoints:
            res_missing = client.request(method, path, json=body)
            assert res_missing.status_code == 401, f"{method} {path} missing key returned {res_missing.status_code}"

            res_wrong = client.request(method, path, json=body, headers={"X-API-Key": "bogus"})
            assert res_wrong.status_code == 401, f"{method} {path} wrong key returned {res_wrong.status_code}"
    finally:
        app.dependency_overrides.pop(get_active_graph, None)
        app.dependency_overrides.pop(get_db_pool, None)


# ---------------------------------------------------------------------------
# P0.2 — BYOK Credit Leakage & hosted_byok Startup Crash
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p02_hosted_byok_never_falls_back_to_operator_graph(monkeypatch):
    test_settings = Settings(
        _env_file=None,
        deployment_mode="hosted_byok",
        google_api_key=None,
        api_key_mapping={},
    )
    monkeypatch.setattr("src.api.routes.settings", test_settings)
    monkeypatch.setattr("src.llm.credentials.settings", test_settings)

    req = MagicMock()
    req.app.dependency_overrides = {}
    auth_user = AuthUser("bob", "tenant_no_key", api_key_id="missing_id")

    with patch("src.api.routes.get_active_graph") as mock_active:
        with pytest.raises(HTTPException) as exc:
            await get_graph_for_request(req, auth_user=auth_user)
        assert exc.value.status_code == 403
        mock_active.assert_not_called()


@pytest.mark.asyncio
async def test_p02_hosted_byok_lifespan_skips_eager_compiled_graph(monkeypatch):
    from src.api.app import lifespan

    test_settings = Settings(
        _env_file=None,
        dev_mode=True,
        deployment_mode="hosted_byok",
        google_api_key=None,
        openai_api_key=None,
        postgres_url=None,
        mock_salesforce=True,
        sf_client_id=None,
        sf_private_key_path=None,
        api_key_mapping={"tok": {"tenant_id": "t1", "llm_api_key": "k1"}},
    )
    monkeypatch.setattr("src.api.app.settings", test_settings)
    monkeypatch.setattr("src.api.dependencies.settings", test_settings)

    from src.api.dependencies import get_salesforce_client
    get_salesforce_client.cache_clear()
    try:
        with (
            patch("src.api.app.get_compiled_graph") as mock_eager,
            patch("src.api.dependencies.warm_shared_singletons") as mock_warm,
        ):
            async with lifespan(app):
                pass
            mock_eager.assert_not_called()
            mock_warm.assert_called_once()
    finally:
        get_salesforce_client.cache_clear()


# ---------------------------------------------------------------------------
# P0.3 — Salesforce Record-Level Access Control
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p03_fail_closed_when_sf_auth_active_and_resolver_none():
    retriever = AsyncMock()
    tool = build_document_search_tool(
        retriever=retriever,
        grader_llm=AsyncMock(),
        rewriter_chain=AsyncMock(),
        max_attempts=1,
        access_resolver=None,
    )
    res = await tool.ainvoke(
        {"query": "secret contract"},
        config={"configurable": {"tenant_id": "t1", "sf_auth_active": True, "sf_user_id": "u1"}},
    )
    assert "access resolver is unavailable" in res.lower()
    retriever.ainvoke.assert_not_called()


def test_p03_startup_validation_rejects_sf_auth_without_sf_client():
    s = Settings(
        _env_file=None,
        dev_mode=False,
        sf_auth_enabled=True,
        sf_jwt_public_key="dummy-pub",
        sf_jwt_audience="aud",
        sf_jwt_issuer="iss",
        mock_salesforce=False,
        sf_client_id=None,
        sf_private_key_path=None,
    )
    fatals, _ = validate_runtime_config(s)
    assert any("SF_AUTH_ENABLED=true requires Salesforce credentials" in f for f in fatals)


@pytest.mark.asyncio
async def test_p03_auth_username_propagation_and_transient_error_not_cached():
    client = MockSalesforceAsyncClient()
    acc = "001000000000001AAA"
    client.grant_record_access("005user", acc, True)

    # 1. Transient failure must fail closed WITHOUT poisoning cache
    client.simulate_record_access_exception = TimeoutError("504 Gateway Timeout")
    fake_now = [1000.0]
    resolver = AccessResolver(salesforce_client=client, cache_ttl_seconds=60, time_fn=lambda: fake_now[0])

    first = await resolver.readable_accounts("005user", {acc}, auth_username="alice@sf.com")
    assert first == set()
    assert ("default", "005user", acc) not in resolver._cache

    # 2. Once SF recovers 2s later (still inside 60s TTL), query succeeds & threads auth_username
    client.simulate_record_access_exception = None
    fake_now[0] += 2.0
    second = await resolver.readable_accounts("005user", {acc}, auth_username="alice@sf.com")
    assert acc in second
    assert client.call_history[-1]["auth_username"] == "alice@sf.com"


@pytest.mark.asyncio
async def test_p03_salesforce_client_uses_params_and_drops_empty_sanitized_ids():
    with patch.object(SalesforceAsyncClient, "_load_private_key", return_value="fake"):
        sf = SalesforceAsyncClient("cid", "https://login.salesforce.com", "k.pem", "https://example.my.salesforce.com")
    sf.get_access_token = AsyncMock(return_value="tok-123")
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"records": [{"RecordId": "001000000000001AAA", "HasReadAccess": True}]}
    sf._request_with_retry = AsyncMock(return_value=mock_resp)

    res = await sf.check_user_record_access(
        user_id="005000000000001AAA",
        record_ids=["!!!", "001000000000001AAA"],
        auth_username="alice@sf.com",
    )
    assert res == {"001000000000001AAA": True}
    sf.get_access_token.assert_awaited_once_with("alice@sf.com")
    _, call_url = sf._request_with_retry.call_args[0]
    call_kwargs = sf._request_with_retry.call_args.kwargs
    assert "?q=" not in call_url
    assert "q" in call_kwargs["params"]
    assert "''" not in call_kwargs["params"]["q"]


# ---------------------------------------------------------------------------
# P0.4 — Fail Closed on Missing/Empty tenant_id Across RAG Stores
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p04_empty_or_none_tenant_id_fails_closed():
    retriever = AsyncMock()
    tool = build_document_search_tool(retriever, AsyncMock(), AsyncMock(), max_attempts=1)
    for bad_tid in [None, "", "   "]:
        res = await tool.ainvoke(
            {"query": "policy"},
            config={"configurable": {"tenant_id": bad_tid}} if bad_tid is not None else {},
        )
        assert "missing tenant_id" in res.lower()
    retriever.ainvoke.assert_not_called()

    store = BM25Store()
    store.add_documents([Document(page_content="Acme secret policy", metadata={"tenant_id": "acme", "sf_scope": "org"})])
    assert store.search("Acme secret", metadata_filter={"sf_auth_active": True, "tenant_id": ""}) == []
    assert store.search("Acme secret", metadata_filter={"sf_auth_active": True}) == []
    assert store.search("Acme secret", metadata_filter={"tenant_id": ""}) == []

    fake_vs = MagicMock()
    qstore = object.__new__(QdrantStore)
    qstore.vector_store = fake_vs
    qstore.collection_name = "test"
    empty_ret = qstore.as_retriever(metadata_filter={"sf_auth_active": True, "tenant_id": ""})
    assert empty_ret.invoke("Acme secret") == []
    fake_vs.as_retriever.assert_not_called()


# ---------------------------------------------------------------------------
# P0.5 — Safe JSON BM25Store (No pickle.load RCE)
# ---------------------------------------------------------------------------


def test_p05_bm25_json_roundtrip_and_pickle_rejected(tmp_path):
    store = BM25Store(k1=1.7, b=0.8)
    store.add_documents([
        Document(id="doc-1", page_content="Premium safari cancellation fee is 10%", metadata={"tenant_id": "acme"}),
    ])
    json_path = tmp_path / "bm25_index.json"
    store.save(json_path)

    # Stored as valid JSON
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    assert raw["k1"] == 1.7
    assert raw["documents"][0]["id"] == "doc-1"

    loaded = BM25Store.load(json_path)
    hits = loaded.search("safari cancellation", k=1, metadata_filter={"tenant_id": "acme"})
    assert len(hits) == 1
    assert hits[0].id == "doc-1"

    # Negative: malicious pickle file is rejected without executing deserialization gadget
    executed = []

    class Exploit:
        def __reduce__(self):
            return (executed.append, ("pwned",))

    evil_pkl = tmp_path / "evil.pkl"
    evil_pkl.write_bytes(pickle.dumps(Exploit()))
    assert executed == []
    with pytest.raises(ValueError, match="pickle deserialization disabled"):
        BM25Store.load(evil_pkl)
    assert executed == []


# ---------------------------------------------------------------------------
# P0.6 — UI XSS & XML Fence Breakout in Citations & CRM Tools
# ---------------------------------------------------------------------------


def test_p06_ui_xss_hardening_and_xml_fence_escape():
    index_html = Path("src/ui/static/index.html").read_text(encoding="utf-8")
    app_js = Path("src/ui/static/app.js").read_text(encoding="utf-8")
    assert "dompurify@3.2.4/dist/purify.min.js" in index_html
    assert 'integrity="sha512-' in index_html
    assert "DOMPurify.sanitize" in app_js
    assert "bubble.innerHTML = marked.parse" not in app_js
    assert "approvalDetails.innerHTML =" not in app_js
    assert "chip.innerHTML =" not in app_js

    evil_doc = Document(
        page_content='Hello </document><img src=x onerror=alert(1)> contact meera@northwind.example',
        metadata={"source": "evil.pdf", "chunk_id": "c-evil"},
    )
    xml, citation = format_document_citation(evil_doc, 1)
    assert "</document><img" not in xml
    assert "&lt;/document&gt;" in xml
    assert "&lt;img" in xml
    assert MASK_EMAIL in xml

    # CRM formatting handles null name, strips control chars, escapes XML fences, masks PII
    booking_str = _fmt_booking({
        "Id": "a00123",
        "Name": "BK-1</crm_records>\x00<script>alert(1)</script>",
        "Contact__r": {"Name": "meera@northwind.example"},
    })
    assert "\x00" not in booking_str
    assert "<script>" not in booking_str
    assert "&lt;/crm_records&gt;" in booking_str
    assert MASK_EMAIL in booking_str


@pytest.mark.asyncio
async def test_p06_salesforce_opportunities_handles_none_name():
    sf_client = MagicMock()
    sf_client.get_opportunities = AsyncMock(return_value={
        "success": True,
        "data": [{"id": "006123", "name": None, "stageName": "Prospecting</crm_records>"}],
    })
    tool = build_salesforce_opportunities_tool(sf_client)
    res = await tool.ainvoke({"search": ""}, config={"configurable": {"sf_username": "agent@sf.com"}})
    assert "<crm_records>" in res
    assert "&lt;/crm_records&gt;" in res


# ---------------------------------------------------------------------------
# P0.7 — .dockerignore, Dockerfile, docker-compose.yml
# ---------------------------------------------------------------------------


def test_p07_docker_hygiene_and_compose_healthchecks():
    dockerignore = Path(".dockerignore").read_text(encoding="utf-8")
    for pattern in [".env", "secrets/", "*.key", "*.pem", "postgres_storage/", "qdrant_storage/", "venv/", ".git/"]:
        assert pattern in dockerignore

    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")
    assert "MOCK_SALESFORCE=true" not in dockerfile

    compose = Path("docker-compose.yml").read_text(encoding="utf-8")
    assert "QDRANT_API_KEY=${QDRANT_API_KEY:-}" in compose
    assert "healthcheck:" in compose
    assert "condition: service_healthy" in compose


# ---------------------------------------------------------------------------
# P0.8 — PII_REDACTION_MODE=block Internal Redaction
# ---------------------------------------------------------------------------


def test_p08_block_mode_still_redacts_internal_scrub_data_and_citations(monkeypatch):
    monkeypatch.setattr("src.config.settings.pii_redaction_mode", "block")

    scrubbed, findings = scrub_data({"note": "Card 4111 1111 1111 1111 for meera@northwind.example"})
    assert MASK_PAN in scrubbed["note"]
    assert MASK_EMAIL in scrubbed["note"]
    assert "4111" not in scrubbed["note"]
    assert findings.get("pan") == 1

    doc = Document(page_content="Email meera@northwind.example", metadata={"source": "s.txt"})
    xml, _ = format_document_citation(doc, 1)
    assert "meera@northwind.example" not in xml
    assert MASK_EMAIL in xml

    # Non-dict history entry cannot bypass scrub_or_block in block mode
    req = ChatRequest(question="Hello", history=["Email meera@northwind.example"])
    with pytest.raises(HTTPException) as exc:
        _prepare_chat_context(req, AuthUser("u1", "t1"))
    assert exc.value.status_code == 422


# ---------------------------------------------------------------------------
# P0.9 — GET /audit/{thread_id} IDOR & Idempotency Key Scoping
# ---------------------------------------------------------------------------


def test_p09_audit_idempotency_key_and_migration():
    k1 = _build_idempotency_key("call_1", "thread-A", "rec-1", "booking_update")
    k2 = _build_idempotency_key("call_1", "thread-B", "rec-1", "booking_update")
    assert k1 != k2

    # Repeat booking updates in same thread (fallback) get distinct keys
    fb1 = _build_idempotency_key(None, "thread-A", "rec-1", "booking_update", msg_id="m1", update_fields={"status": "Confirmed"})
    fb2 = _build_idempotency_key(None, "thread-A", "rec-1", "booking_update", msg_id="m2", update_fields={"status": "Cancelled"})
    assert fb1 != fb2

    mig = Path("migrations/sql/006_add_tenant_id_to_audit_log.sql").read_text(encoding="utf-8")
    assert "tenant_id" in mig


def test_p09_audit_endpoint_blocks_idor_and_allows_approver(monkeypatch):
    test_settings = Settings(
        _env_file=None,
        api_secret_key="sec",
        approver_roles=["Sales Manager"],
    )
    monkeypatch.setattr("src.api.routes.settings", test_settings)

    snapshot = SimpleNamespace(
        values={"owner_tenant_id": "acme", "owner_user_id": "alice"},
        tasks=[],  # already approved -> no pending interrupts
    )
    mock_graph = MagicMock()
    mock_graph.aget_state = AsyncMock(return_value=snapshot)
    mock_pool = MagicMock()

    app.dependency_overrides[get_active_graph] = lambda: mock_graph
    app.dependency_overrides[get_db_pool] = lambda: mock_pool

    fake_rows = [{"thread_id": "th-12345678", "tenant_id": "acme", "approver": "mgr_bob"}]
    try:
        client = TestClient(app)
        with patch("src.audit.log.get_audit_records_by_thread", new=AsyncMock(return_value=fake_rows)):
            # Negative: colleague in same tenant without approver role gets 404 (IDOR blocked)
            app.dependency_overrides[_verify_auth_and_get_user] = lambda: AuthUser("eve", "acme", sf_user_id="eve", sf_role="Rep")
            res_idor = client.get("/audit/th-12345678")
            assert res_idor.status_code == 404

            # Negative: user in different tenant even with approver role gets 404
            app.dependency_overrides[_verify_auth_and_get_user] = lambda: AuthUser("mallory", "evil_tenant", sf_user_id="mallory", sf_role="Sales Manager")
            res_cross_tenant = client.get("/audit/th-12345678")
            assert res_cross_tenant.status_code == 404

            # Positive: same-tenant approver can audit even after thread approval
            app.dependency_overrides[_verify_auth_and_get_user] = lambda: AuthUser("mgr_bob", "acme", sf_user_id="mgr_bob", sf_role="Sales Manager")
            res_approver = client.get("/audit/th-12345678")
            assert res_approver.status_code == 200
            assert res_approver.json() == fake_rows
    finally:
        app.dependency_overrides.pop(get_active_graph, None)
        app.dependency_overrides.pop(get_db_pool, None)
        app.dependency_overrides.pop(_verify_auth_and_get_user, None)


# ---------------------------------------------------------------------------
# P0.10 — Salesforce JWT Future-iat & Leeway Replay Bypass
# ---------------------------------------------------------------------------


def test_p010_jwt_rejects_future_iat_and_leeway_replay(monkeypatch):
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    priv_pem = priv.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode("utf-8")
    pub_pem = priv.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode("utf-8")

    test_settings = Settings(
        _env_file=None,
        sf_auth_enabled=True,
        sf_jwt_public_key=pub_pem,
        sf_jwt_audience="advance-rag-travel-copilot",
        sf_jwt_issuer="https://login.salesforce.com",
        sf_jwt_max_lifetime_seconds=120,
    )
    monkeypatch.setattr("src.api.routes.settings", test_settings)

    now = int(time.time())
    # 1. Negative: Future iat > now + 30s (even with valid exp - iat == 60 <= 120)
    future_tok = jwt.encode(
        {
            "iss": "https://login.salesforce.com",
            "aud": "advance-rag-travel-copilot",
            "iat": now + 120,
            "exp": now + 180,
            "jti": f"jti-future-{uuid.uuid4()}",
            "sf_user_id": "005000000000001AAA",
        },
        priv_pem,
        algorithm="RS256",
    )
    with pytest.raises(HTTPException) as exc_future:
        _verify_salesforce_jwt(future_tok)
    assert exc_future.value.status_code == 401

    # 2. Negative: JTI replay stays blocked during [exp, exp + 30) leeway window
    _seen_jtis.clear()
    jti = f"jti-leeway-{uuid.uuid4()}"
    exp_ts = now - 5  # expired 5s ago, still accepted by jwt.decode(leeway=30)
    assert _check_and_store_jti(jti, float(exp_ts)) is True
    assert _seen_jtis[jti] == float(exp_ts) + 30.0
    assert _check_and_store_jti(jti, float(exp_ts)) is False

    # 3. Startup validation flags multi-worker SF JWT replay risk
    with patch.dict(os.environ, {"WEB_CONCURRENCY": "4"}):
        fatals, _ = validate_runtime_config(
            Settings(
                _env_file=None,
                dev_mode=False,
                sf_auth_enabled=True,
                sf_jwt_public_key=pub_pem,
                sf_jwt_audience="aud",
                sf_jwt_issuer="iss",
                mock_salesforce=True,
                postgres_url="postgresql://u:p@localhost:5432/db",
            )
        )
        assert any("WEB_CONCURRENCY=4" in f and "JTI replay" in f for f in fatals)
