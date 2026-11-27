"""
Phase 1 Remediation Regression Suite (P1.1 – P1.7).
Verifies both positive (expected behavior) and negative (failure/bypass prevented) paths.
"""

from __future__ import annotations

import json
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from evals.mock_salesforce import MockSalesforceAsyncClient
from src.api.app import app, lifespan
from src.api.dependencies import get_active_graph, get_db_pool, get_graph_for_tenant
from src.api.routes import AuthUser, _prepare_chat_context, _verify_auth_and_get_user
from src.api.schemas import ChatRequest
from src.audit.migrations import run_migrations
from src.clients.salesforce_client import SalesforceAsyncClient, _parse_api_response
from src.config import Settings
from src.graph.approval import build_human_approval_node
from src.graph.graph import build_rag_graph
from src.graph.memory import close_postgres_pool, get_postgres_pool
from src.graph.orchestrator import build_orchestrator_graph
from src.graph.state import RAGState
from src.llm.provider import ModelRateLimitError
from src.vector_stores.qdrant_store import QdrantStore


# ---------------------------------------------------------------------------
# P1.1 — Parallel Mutating Tool Calls Enforce Live write_count & Resolve All
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p11_parallel_mutating_tool_calls_resolved_sequentially_and_capped():
    sf = MockSalesforceAsyncClient()

    @tool
    async def update_booking(booking_id: str, status: str) -> str:
        """Update booking."""
        return json.dumps({
            "__requires_approval__": True,
            "action_type": "booking_update",
            "sf_username": "priya@acme.com",
            "record_id": booking_id,
            "record_name": booking_id,
            "update_fields": {"status": status},
            "message": f"Update {booking_id}?",
        })

    class FakeParallelLLM:
        def __init__(self):
            self.calls = 0

        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages, config=None):
            self.calls += 1
            if self.calls == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "update_booking", "args": {"booking_id": "a005g000001CCCCCC1", "status": "Confirmed"}, "id": "tc-1"},
                        {"name": "update_booking", "args": {"booking_id": "a005g000002DDDDDD1", "status": "Cancelled"}, "id": "tc-2"},
                    ],
                )
            return AIMessage(content="Done processing requests.")

    approval_node = build_human_approval_node(sf, pool=None, max_writes_per_session=1)
    graph = build_rag_graph(
        llm=FakeParallelLLM(),
        tools=[update_booking],
        checkpointer=MemorySaver(),
        human_approval_node=approval_node,
    )
    cfg = {"configurable": {"thread_id": "p11-parallel-thread", "sf_username": "priya@acme.com"}}

    # First interrupt fires for tc-2 (last ToolMessage); approve -> write_count becomes 1,
    # then _after_tool_router loops back to human_approval for tc-1, which hits write cap (1/1)!
    with patch("src.graph.approval.interrupt", return_value="Approve"):
        final_state = await graph.ainvoke(
            {"messages": [HumanMessage(content="Update both bookings")], "write_count": 0},
            config=cfg,
        )

    # Exactly 1 Salesforce mutation executed (second was blocked by live write_count cap!)
    assert len(sf.mutation_history) == 1
    assert final_state["write_count"] == 1
    assert final_state["answer"] == "Done processing requests."
    # Zero unresolved __requires_approval__ ToolMessages remain in history
    for msg in final_state["messages"]:
        if isinstance(msg, ToolMessage):
            assert "__requires_approval__" not in str(msg.content)


# ---------------------------------------------------------------------------
# P1.2 — Singleton Retrieval Models Across Tenants & Qdrant Fail-Fast
# ---------------------------------------------------------------------------


def test_p12_shared_retrieval_singletons_and_qdrant_fail_fast(monkeypatch):
    from src.api import dependencies as deps

    deps.get_graph_for_tenant.cache_clear()
    deps.get_shared_embeddings.cache_clear()
    deps.get_shared_qdrant_store.cache_clear()
    deps.get_shared_bm25_store.cache_clear()
    deps._ACCESS_RESOLVER_CACHE.clear()

    test_settings = Settings(
        _env_file=None,
        deployment_mode="hosted_byok",
        qdrant_url=None,
        use_reranker=False,
        mock_salesforce=True,
        api_key_mapping={
            "tok_a": {"tenant_id": "t_alpha", "llm_api_key": "key_a", "llm_provider": "google"},
            "tok_b": {"tenant_id": "t_beta", "llm_api_key": "key_b", "llm_provider": "google"},
        },
    )
    monkeypatch.setattr("src.api.dependencies.settings", test_settings)
    monkeypatch.setattr("src.llm.credentials.settings", test_settings)

    fake_qdrant_instance = MagicMock()
    fake_embed_instance = MagicMock()
    with (
        patch("src.api.dependencies.BGEEmbeddings", return_value=MagicMock(get_embeddings=MagicMock(return_value=fake_embed_instance))) as mock_bge,
        patch("src.api.dependencies.QdrantStore", return_value=fake_qdrant_instance) as mock_qstore,
        patch("src.api.dependencies._build_llm", return_value=MagicMock(bind_tools=MagicMock(return_value=MagicMock()))),
    ):
        g_a = get_graph_for_tenant("t_alpha", "google", None, "fp_a", "tok_a")
        g_b = get_graph_for_tenant("t_beta", "google", None, "fp_b", "tok_b")
        assert g_a is not g_b
        assert mock_bge.call_count == 1
        assert mock_qstore.call_count == 1

    # Negative: configured Qdrant URL unreachable fails fast instead of falling back to ./qdrant_data
    with pytest.raises(RuntimeError, match="Configured Qdrant URL .* is unreachable"):
        QdrantStore(embeddings=MagicMock(), url="http://127.0.0.1:59999", path=None)


# ---------------------------------------------------------------------------
# P1.3 — Orchestrator Classifier Parsing, Multi-Turn, Errors & Subgraphs
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p13_orchestrator_parses_aimessage_uses_history_propagates_429_and_routes_multi():
    class AIMessageClassifier(Runnable):
        def __init__(self, content: str, exc: Exception | None = None):
            self.content = content
            self.exc = exc
            self.seen_questions: list[str] = []

        def with_structured_output(self, schema):
            return self

        def invoke(self, inp, config=None, **kwargs):
            return self.ainvoke(inp, config=config)

        async def ainvoke(self, inp, config=None, **kwargs):
            self.seen_questions.append(inp.get("question", "") if isinstance(inp, dict) else str(inp))
            if self.exc:
                raise self.exc
            # Include decoy "crm" inside response_metadata to prove we do NOT substring-scan str(res)
            return AIMessage(content=self.content, response_metadata={"note": "crm decoy"})

    def _spec(name: str):
        b = StateGraph(RAGState)
        b.add_node("agent", lambda s: {"answer": name})
        b.add_edge(START, "agent")
        b.add_edge("agent", END)
        return b.compile()

    # 1. Parses AIMessage JSON content cleanly without matching metadata decoy, and includes prior turns
    clf = AIMessageClassifier('{"domain": "docs", "reason": "policy follow-up"}')
    orch = build_orchestrator_graph(_spec("crm"), _spec("travel"), _spec("docs"), llm=clf, multi_graph=_spec("multi"))
    out = await orch.ainvoke({
        "question": "What about international trips?",
        "messages": [
            HumanMessage(content="Explain the travel reimbursement policy"),
            AIMessage(content="Domestic meals are $75/day."),
            HumanMessage(content="What about international trips?"),
        ],
    })
    assert out["classified_domain"] == "docs"
    assert out["answer"] == "docs"
    assert "Explain the travel reimbursement policy" in clf.seen_questions[-1]

    # 2. "multi" routes to combined multi_graph when wired
    clf_multi = AIMessageClassifier('{"domain": "multi", "reason": "both booking and policy"}')
    orch_multi = build_orchestrator_graph(_spec("crm"), _spec("travel"), _spec("docs"), llm=clf_multi, multi_graph=_spec("multi"))
    out_multi = await orch_multi.ainvoke({"messages": [HumanMessage(content="Check BK-1 and policy")]})
    assert out_multi["classified_domain"] == "multi"
    assert out_multi["answer"] == "multi"

    # 3. 429 rate-limit error propagates instead of silently routing to "travel"
    clf_429 = AIMessageClassifier("", exc=ModelRateLimitError("429 Too Many Requests"))
    orch_429 = build_orchestrator_graph(_spec("crm"), _spec("travel"), _spec("docs"), llm=clf_429)
    with pytest.raises(ModelRateLimitError):
        await orch_429.ainvoke({"messages": [HumanMessage(content="Hello")]})


def test_p13_get_thread_passes_subgraphs_true_and_extracts_nested_interrupt():
    class SubgraphMock:
        def __init__(self):
            self.called_subgraphs = None

        async def aget_state(self, config, subgraphs: bool = False):
            self.called_subgraphs = subgraphs
            nested = SimpleNamespace(
                tasks=[SimpleNamespace(interrupts=[SimpleNamespace(value={"action": "update_booking"})])]
            )
            return SimpleNamespace(
                values={
                    "messages": [HumanMessage(content="Update BK-1")],
                    "owner_tenant_id": "acme",
                    "owner_user_id": "alice",
                },
                tasks=[SimpleNamespace(interrupts=[], state=nested)],
                next=("travel_agent",),
            )

    sg = SubgraphMock()
    app.dependency_overrides[get_active_graph] = lambda: sg
    app.dependency_overrides[get_db_pool] = lambda: None
    app.dependency_overrides[_verify_auth_and_get_user] = lambda: AuthUser("alice", "acme")
    try:
        client = TestClient(app)
        resp = client.get("/threads/th-subgraph-1234")
        assert resp.status_code == 200
        assert sg.called_subgraphs is True
        body = resp.json()
        assert body["interrupted"] is True
        assert body["approval_request"] == {"action": "update_booking"}
    finally:
        app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# P1.4 — Salesforce 4xx JSON Arrays, 401 Token Retry & Mock __c Sync
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p14_sf_4xx_array_normalization_401_retry_and_mock_sync():
    # 1. 4xx list payload normalized cleanly
    resp_list = httpx.Response(
        status_code=400,
        json=[{"message": "Session expired or invalid", "errorCode": "INVALID_SESSION_ID"}],
        request=httpx.Request("PATCH", "https://example.my.salesforce.com"),
    )
    parsed = _parse_api_response(resp_list)
    assert isinstance(parsed, dict)
    assert parsed["isSuccess"] is False
    assert parsed["statusCode"] == 400
    assert parsed["errorCode"] == "INVALID_SESSION_ID"
    assert "Session expired" in parsed["message"]

    # 2. 401 triggers cache eviction + single token refresh retry
    with patch.object(SalesforceAsyncClient, "_load_private_key", return_value="fake"):
        sf = SalesforceAsyncClient("cid", "https://login.salesforce.com", "k.pem", "https://example.my.salesforce.com")
    sf._token_cache["alice@sf.com"] = ("stale-tok", 9999999999.0)
    sf.get_access_token = AsyncMock(side_effect=["stale-tok", "fresh-tok"])
    r401 = httpx.Response(401, json=[{"message": "Unauthorized", "errorCode": "INVALID_SESSION_ID"}], request=httpx.Request("GET", "https://example.my.salesforce.com"))
    r200 = httpx.Response(200, json={"isSuccess": True, "data": []}, request=httpx.Request("GET", "https://example.my.salesforce.com"))
    sf._request_with_retry = AsyncMock(side_effect=[r401, r200])

    out = await sf.get_travel_packages("alice@sf.com")
    assert out["isSuccess"] is True
    assert sf._request_with_retry.await_count == 2
    assert sf.get_access_token.await_args_list[1].kwargs.get("force_refresh") is True

    # 3. MockSalesforceAsyncClient syncs __c PascalCase fields on update
    mock_sf = MockSalesforceAsyncClient()
    res = await mock_sf.update_booking(
        "alice@sf.com",
        "a005g000001CCCCCC1",
        {"specialRequests": "Window seat", "numberOfTravelers": 5},
    )
    assert res["data"]["Special_Requests__c"] == "Window seat"
    assert res["data"]["Number_of_Travelers__c"] == 5


# ---------------------------------------------------------------------------
# P1.5 — Approver Execution Identity & Non-Interrupted Resume Rejection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p15_approver_executes_under_verified_caller_and_resume_rejects_empty_interrupts():
    sf = MockSalesforceAsyncClient()
    node = build_human_approval_node(sf, pool=None)
    msg = ToolMessage(
        content=json.dumps({
            "__requires_approval__": True,
            "action_type": "booking_update",
            "sf_username": "requester@acme.com",
            "record_id": "a005g000001CCCCCC1",
            "record_name": "BK-000001",
            "update_fields": {"status": "Confirmed"},
        }),
        tool_call_id="tc-p15",
        id="m-p15",
    )
    with patch("src.graph.approval.interrupt", return_value="Approve"):
        await node(
            {"messages": [msg], "write_count": 0},
            config={"configurable": {"thread_id": "th-p15", "sf_username": "approver@acme.com"}},
        )
    assert sf.mutation_history[-1]["username"] == "approver@acme.com"

    # Negative: snapshot with next_tasks != () but empty interrupt_values MUST return 404 on /chat/resume
    fake_graph = MagicMock()
    fake_graph.aget_state = AsyncMock(
        return_value=SimpleNamespace(
            values={"owner_tenant_id": "acme", "owner_user_id": "alice"},
            next=("human_approval",),
            tasks=[],  # No live interrupt() payload!
        )
    )
    fake_graph.astream = MagicMock()
    app.dependency_overrides[get_active_graph] = lambda: fake_graph
    app.dependency_overrides[get_db_pool] = lambda: None
    app.dependency_overrides[_verify_auth_and_get_user] = lambda: AuthUser("alice", "acme")
    try:
        client = TestClient(app)
        resp = client.post("/chat/resume", json={"thread_id": "th-not-interrupted", "decision": "Approve"})
        assert resp.status_code == 404
        fake_graph.astream.assert_not_called()
    finally:
        app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# P1.6 — Migration Advisory Lock, Pool Reopen & Mock aclose()
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p16_migration_advisory_lock_and_double_lifespan(monkeypatch):
    executed_sql: list[str] = []

    class FakeTx:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

    class FakeConn:
        async def execute(self, sql, params=None):
            executed_sql.append(sql)
            return SimpleNamespace(fetchall=AsyncMock(return_value=[]))

        def transaction(self):
            return FakeTx()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

    class FakePool:
        def connection(self):
            return FakeConn()

    await run_migrations(FakePool())
    assert any("pg_advisory_lock" in q for q in executed_sql)
    assert any("pg_advisory_unlock" in q for q in executed_sql)
    assert any("ON CONFLICT (version) DO NOTHING" in q for q in executed_sql)

    # Double ASGI lifespan enter/exit with MOCK_SALESFORCE=true + pool reset
    test_settings = Settings(
        _env_file=None,
        dev_mode=True,
        deployment_mode="solo",
        mock_salesforce=True,
        postgres_url=None,
        google_api_key="dummy-key",
    )
    monkeypatch.setattr("src.api.app.settings", test_settings)
    monkeypatch.setattr("src.api.dependencies.settings", test_settings)

    from src.api.dependencies import get_salesforce_client
    get_salesforce_client.cache_clear()
    with patch("src.api.app.get_compiled_graph", return_value=MagicMock(checkpointer=None)):
        async with lifespan(app):
            pass
        async with lifespan(app):
            pass

    # Pool close evicts singleton so subsequent get_postgres_pool returns a fresh instance
    with patch("psycopg_pool.AsyncConnectionPool") as mock_pool_cls:
        p1 = MagicMock()
        p1.close = AsyncMock()
        p2 = MagicMock()
        p2.close = AsyncMock()
        mock_pool_cls.side_effect = [p1, p2]
        a = get_postgres_pool("postgresql://u:p@localhost:5432/db_p16")
        await close_postgres_pool("postgresql://u:p@localhost:5432/db_p16")
        b = get_postgres_pool("postgresql://u:p@localhost:5432/db_p16")
        assert a is not b
        await close_postgres_pool("postgresql://u:p@localhost:5432/db_p16")


# ---------------------------------------------------------------------------
# P1.7 — Stale answer/citation_verification Reset & tool_node Context
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_p17_stale_state_reset_and_tool_node_forwards_tenant_context():
    # 1. _prepare_chat_context resets answer, citations, citation_verification
    inputs, _, _ = _prepare_chat_context(ChatRequest(question="Check BK-1"), AuthUser("alice", "acme"))
    assert inputs["answer"] == ""
    assert inputs["citations"] == []
    assert inputs["citation_verification"] is None

    # 2. tool_node forwards tenant_id, sf_user_id, sf_role, sf_org_id from state,
    #    and agent_node clears citation_verification when current_citations is empty
    captured_conf = {}

    @tool
    async def check_ctx(query: str, config: RunnableConfig) -> str:
        """Check ctx."""
        captured_conf.update(config.get("configurable", {}))
        return "BK-000001 Confirmed"

    class FakeTwoStepLLM:
        def __init__(self):
            self.step = 0

        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages, config=None):
            self.step += 1
            if self.step == 1:
                return AIMessage(content="", tool_calls=[{"name": "check_ctx", "args": {"query": "BK-1"}, "id": "tc-ctx"}])
            return AIMessage(content="Your booking is confirmed.")

    g = build_rag_graph(llm=FakeTwoStepLLM(), tools=[check_ctx], checkpointer=MemorySaver())
    out = await g.ainvoke(
        {
            "messages": [HumanMessage(content="Check BK-1")],
            "tenant_id": "acme",
            "sf_user_id": "005xx000001",
            "sf_role": "Ops",
            "sf_org_id": "00Dxx000001",
            "citation_verification": {"status": "stale_from_turn_1"},
            "citations": [],
        },
        config={"configurable": {"thread_id": "th-p17-state"}},
    )
    assert captured_conf["tenant_id"] == "acme"
    assert captured_conf["sf_user_id"] == "005xx000001"
    assert captured_conf["sf_role"] == "Ops"
    assert captured_conf["sf_org_id"] == "00Dxx000001"
    assert captured_conf["sf_auth_active"] is True
    assert out["citation_verification"] is None
