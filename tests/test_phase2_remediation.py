"""Phase 2 Remediation regression tests (P2.1 through P2.6)."""

from __future__ import annotations

import asyncio
import inspect
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from langchain_core.documents import Document
from langchain_core.messages import ToolMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.messages import AIMessage

from ingest import generate_chunk_id, load_sf_manifest
from src.ingestion.loader import MultiDocumentLoader
from src.llm.pricing import _normalize_model_name, get_model_pricing
from src.llm.provider import DEFAULT_DEEPSEEK_MODEL, _create_single_llm, list_providers
from src.llm.usage import TokenUsageCallbackHandler, check_tenant_quota
from src.reranking.reranker import CrossEncoderReranker
from src.retrieval.citations import (
    extract_citations_from_messages,
    verify_and_filter_inline_citations,
)
from src.retrieval.hybrid_retriever import reciprocal_rank_fusion
from src.tools.document_search import build_document_search_tool


# ---------------------------------------------------------------------------
# P2.1: Ingestion Sync, Manifest Validation, Sorted Loading & README
# ---------------------------------------------------------------------------

def test_p2_1_loader_returns_sorted_paths(tmp_path):
    (tmp_path / "z_last.txt").write_text("z content", encoding="utf-8")
    (tmp_path / "a_first.txt").write_text("a content", encoding="utf-8")
    (tmp_path / "m_mid.txt").write_text("m content", encoding="utf-8")

    docs = MultiDocumentLoader(str(tmp_path)).load_directory()
    names = [Path(d.metadata["source"]).name for d in docs]
    assert names == sorted(names)


def test_p2_1_manifest_accepts_scope_none_and_rejects_duplicate_basenames(tmp_path):
    ok_manifest = tmp_path / "ok.json"
    ok_manifest.write_text(
        json.dumps([
            {"file": "sub/public.txt", "scope": "none"},
            {"file": "org.txt", "scope": "org"},
        ]),
        encoding="utf-8",
    )
    parsed = load_sf_manifest(ok_manifest)
    assert parsed["sub/public.txt"]["sf_scope"] == "none"
    assert parsed["org.txt"]["sf_scope"] == "org"

    dup_manifest = tmp_path / "dup.json"
    dup_manifest.write_text(
        json.dumps([
            {"file": "folder_a/policy.txt", "scope": "org"},
            {"file": "folder_b/policy.txt", "scope": "org"},
        ]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Ambiguous duplicate basename"):
        load_sf_manifest(dup_manifest)


def test_p2_1_per_file_chunk_id_deterministic():
    doc = Document(page_content="Refund within 14 days.", metadata={"source": "policy.txt"})
    cid_a = generate_chunk_id(doc, 0, tenant_id="acme", sf_account_id=None)
    cid_b = generate_chunk_id(doc, 0, tenant_id="acme", sf_account_id=None)
    cid_other_idx = generate_chunk_id(doc, 1, tenant_id="acme", sf_account_id=None)
    assert cid_a == cid_b
    assert cid_a != cid_other_idx


def test_p2_1_readme_does_not_pass_eval_manifest_to_sf_manifest():
    readme_text = Path("README.md").read_text(encoding="utf-8")
    assert "--sf-manifest data/manifest.json" not in readme_text


# ---------------------------------------------------------------------------
# P2.2: Grader Schema Mismatch
# ---------------------------------------------------------------------------

def test_p2_2_dependencies_binds_chunk_grade():
    import src.api.dependencies as deps
    src_code = inspect.getsource(deps._prepare_core_dependencies)
    assert "structured_output=ChunkGrade" in src_code
    assert "structured_output=RetrievalGrade" not in src_code


# ---------------------------------------------------------------------------
# P2.3: Retrieval Depth, RRF Dedup & Reranker Concurrency
# ---------------------------------------------------------------------------

def test_p2_3_retrievers_configure_k20():
    import evals.rag.runner as runner
    import src.api.dependencies as deps

    assert 'base_search_kwargs={"k": 20}' in inspect.getsource(deps._prepare_core_dependencies)
    assert 'base_search_kwargs={"k": 20}' in inspect.getsource(runner)


def test_p2_3_rrf_does_not_collide_identical_text_across_tenants_or_chunks():
    d1 = Document(
        page_content="Standard terms apply.",
        metadata={"chunk_id": "c1", "tenant_id": "t1", "source": "a.txt"},
    )
    d2 = Document(
        page_content="Standard terms apply.",
        metadata={"chunk_id": "c2", "tenant_id": "t2", "source": "b.txt"},
    )
    fused = reciprocal_rank_fusion([[d1], [d2]], k=60)
    assert len(fused) == 2


def test_p2_3_reranker_no_metadata_mutation_and_multi_loop_safe():
    reranker = CrossEncoderReranker()
    reranker._model = MagicMock()
    reranker._model.predict.return_value = [0.91]

    original = Document(page_content="Travel refund policy", metadata={"source": "policy.txt"})
    out = reranker.rerank("refund", [original], top_k=1)

    assert len(out) == 1
    assert out[0].metadata["rerank_score"] == pytest.approx(0.91)
    assert "rerank_score" not in original.metadata  # original BM25 doc untouched

    async def _touch_lock():
        async with reranker.async_lock:
            empty = await reranker.arerank("refund", [], top_k=5)
            assert empty == []

    # Must succeed across two separate event loops
    asyncio.run(_touch_lock())
    asyncio.run(_touch_lock())


# ---------------------------------------------------------------------------
# P2.4: Inline Citation Verifier Hardening
# ---------------------------------------------------------------------------

def test_p2_4_exempts_redacted_and_enforces_exact_match_and_page():
    retrieved = [
        {"source": "company_policy.pdf", "title": "Company Policy", "chunk_id": "c1", "page": None}
    ]
    # Positive: redacted token stays untouched, exact match stays verified
    ok_text, verified, summary = verify_and_filter_inline_citations(
        "Contact [REDACTED_EMAIL] per [company_policy.pdf].",
        retrieved,
        mode="flag",
    )
    assert "[REDACTED_EMAIL]" in ok_text
    assert "[UNVERIFIED" not in ok_text
    assert len(verified) == 1
    assert summary["verified_count"] == 1

    # Negative 1: substring match ('policy.pdf' != 'company_policy.pdf') rejected
    sub_text, _, sub_summary = verify_and_filter_inline_citations(
        "See [policy.pdf] for details.",
        retrieved,
        mode="flag",
    )
    assert "[UNVERIFIED CITATION: policy.pdf]" in sub_text
    assert sub_summary["unverified_count"] == 1

    # Negative 2: fabricated page when chunk page is None rejected
    page_text, _, page_summary = verify_and_filter_inline_citations(
        "See [company_policy.pdf, p. 4] for details.",
        retrieved,
        mode="flag",
    )
    assert "[UNVERIFIED CITATION: company_policy.pdf, page 4]" in page_text
    assert page_summary["unverified_count"] == 1

    # Negative 3: unretrieved citations when current_citations == [] still flagged
    empty_text, _, empty_summary = verify_and_filter_inline_citations(
        "Invented [phantom_doc.pdf] claim.",
        [],
        mode="flag",
    )
    assert "[UNVERIFIED CITATION: phantom_doc.pdf]" in empty_text
    assert empty_summary["unverified_count"] == 1


def test_p2_4_extract_citations_excludes_unverified_retrieval_banner():
    msg = ToolMessage(
        content='[UNVERIFIED RETRIEVAL - Partial Grader Evaluation Failed]\n\n<document index="1" source="a.txt" chunk_id="c1">hi</document>',
        tool_call_id="tc1",
    )
    assert extract_citations_from_messages([msg]) == []


# ---------------------------------------------------------------------------
# P2.5: CRAG Retry Loop Accumulation, Zero-Hit Rewrite & Config Forwarding
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_p2_5_accumulates_relevant_across_attempts_and_forwards_config():
    doc1 = Document(page_content="Valid chunk 1", metadata={"source": "a.txt", "chunk_id": "c1"})
    doc2 = Document(page_content="Bad chunk", metadata={"source": "b.txt", "chunk_id": "c2"})
    doc3 = Document(page_content="Bad chunk 2", metadata={"source": "c.txt", "chunk_id": "c3"})

    retriever = AsyncMock()
    retriever.ainvoke = AsyncMock(side_effect=[[doc1, doc2], [doc3]])

    class _Grade:
        def __init__(self, rel: bool, reason: str = ""):
            self.is_relevant = rel
            self.reason = reason

    grader = AsyncMock()
    grader.ainvoke = AsyncMock(side_effect=[_Grade(True), _Grade(False, "off-topic"), _Grade(False, "still bad")])

    seen_configs = []

    class _Rewriter:
        async def ainvoke(self, inp, config=None):
            seen_configs.append(config)
            return "rewritten query"

    tool = build_document_search_tool(retriever, grader, _Rewriter(), max_attempts=2, irrelevance_threshold=0.5)
    cfg = {"configurable": {"tenant_id": "default", "trace_id": "tr-123"}}
    result = await tool.ainvoke({"query": "flight rules"}, config=cfg)

    assert "Valid chunk 1" in result
    assert "Bad chunk" not in result
    assert len(seen_configs) == 1 and seen_configs[0]["configurable"]["trace_id"] == "tr-123"


@pytest.mark.asyncio
async def test_p2_5_zero_initial_hits_triggers_rewrite_and_partial_exception_retries():
    doc_ok = Document(page_content="Recovered chunk", metadata={"source": "ok.txt", "chunk_id": "ok1"})
    retriever = AsyncMock()
    retriever.ainvoke = AsyncMock(side_effect=[[], [doc_ok]])

    class _Grade:
        is_relevant = True
        reason = ""

    grader = AsyncMock()
    grader.ainvoke = AsyncMock(return_value=_Grade())

    rewriter = AsyncMock()
    rewriter.ainvoke = AsyncMock(return_value="better query")

    tool = build_document_search_tool(retriever, grader, rewriter, max_attempts=2)
    res = await tool.ainvoke({"query": "missing"}, config={"configurable": {"tenant_id": "default"}})
    assert "Recovered chunk" in res
    assert rewriter.ainvoke.await_count == 1

    # Partial grader exception must NOT suppress retry or omit [UNVERIFIED RETRIEVAL]
    d_err = Document(page_content="Errored", metadata={"source": "e.txt", "chunk_id": "e1"})
    d_bad = Document(page_content="Bad", metadata={"source": "b.txt", "chunk_id": "b1"})
    ret2 = AsyncMock()
    ret2.ainvoke = AsyncMock(side_effect=[[d_err, d_bad], [d_err, d_bad]])

    class _BadGrade:
        is_relevant = False
        reason = "nope"

    grad2 = AsyncMock()
    grad2.ainvoke = AsyncMock(side_effect=[RuntimeError("boom"), _BadGrade(), RuntimeError("boom"), _BadGrade()])
    rew2 = AsyncMock()
    rew2.ainvoke = AsyncMock(return_value="retry")

    tool2 = build_document_search_tool(ret2, grad2, rew2, max_attempts=2)
    res2 = await tool2.ainvoke({"query": "q"}, config={"configurable": {"tenant_id": "default"}})
    assert "[UNVERIFIED RETRIEVAL" in res2
    assert rew2.ainvoke.await_count == 1


# ---------------------------------------------------------------------------
# P2.6: Pricing, Provider Routing, Quota Fail-Closed & Stream Disconnect Usage
# ---------------------------------------------------------------------------

def test_p2_6_pricing_longest_prefix_and_none_guard():
    assert _normalize_model_name(None) == ""
    assert _normalize_model_name("openai/gpt-4o-mini-2024-07-18") == "gpt-4o-mini"
    inp, out, known = get_model_pricing("gpt-4o-mini-2024-07-18")
    assert known is True
    assert inp == pytest.approx(0.15)
    assert out == pytest.approx(0.60)


def test_p2_6_deepseek_default_and_openrouter_provider():
    assert DEFAULT_DEEPSEEK_MODEL == "deepseek-chat"
    assert "openrouter" in list_providers()
    llm = _create_single_llm(provider="openrouter", model="openai/gpt-4o-mini", api_key="test-key")
    assert getattr(llm, "openai_api_base", None) == "https://openrouter.ai/api/v1" or "openrouter.ai" in str(getattr(llm, "openai_api_base", ""))


def test_p2_6_callback_uses_resolved_default_model():
    handler = TokenUsageCallbackHandler(default_provider="openai", default_model="gpt-4o-mini")
    res = LLMResult(generations=[[ChatGeneration(message=AIMessage(content="hello"))]])
    handler._process_llm_result(res)
    assert handler.turn_usage.by_stage[0].model == "gpt-4o-mini"
    assert handler.turn_usage.by_stage[0].provider == "openai"

    handler_none = TokenUsageCallbackHandler(default_provider="google", default_model=None)  # type: ignore[arg-type]
    assert handler_none.default_model == "gemini-3.6-flash"


@pytest.mark.asyncio
async def test_p2_6_quota_fails_closed_503_in_hosted_shared():
    broken_pool = MagicMock()
    with patch("src.audit.log._get_conn", side_effect=RuntimeError("DB down")):
        with pytest.raises(HTTPException) as exc_info:
            await check_tenant_quota(
                broken_pool,
                tenant_id="t1",
                quota_daily=1000,
                quota_monthly=None,
                deployment_mode="hosted_shared",
            )
        assert exc_info.value.status_code == 503

        allowed, _ = await check_tenant_quota(
            broken_pool,
            tenant_id="t1",
            quota_daily=1000,
            quota_monthly=None,
            deployment_mode="self_hosted",
        )
        assert allowed is True


@pytest.mark.asyncio
async def test_p2_6_stream_persists_usage_on_early_client_disconnect():
    from src.api.routes import _build_config, _stream_graph_events

    class _FakeGraph:
        async def astream_events(self, inputs, config=None, version="v2"):
            yield {"event": "on_tool_start", "name": "search_documents", "metadata": {"langgraph_node": "tools"}}
            yield {"event": "on_chat_model_end", "metadata": {"langgraph_node": "agent"}, "data": {"output": AIMessage(content="Hi")}}
            yield {"event": "on_tool_end", "name": "search_documents", "metadata": {"langgraph_node": "tools"}}

        async def aget_state(self, config):
            snap = MagicMock()
            snap.tasks = []
            snap.values = {"answer": "Hi there", "messages": []}
            return snap

    cfg = _build_config("thread-disconnect", tenant_id="acme", provider="openai", model="gpt-4o-mini")
    mock_record = AsyncMock()
    mock_upsert = AsyncMock()
    mock_sync = AsyncMock()

    with patch("src.api.routes.record_turn_usage", mock_record), \
         patch("src.api.routes.upsert_thread_record", mock_upsert), \
         patch("src.api.routes._sync_thread_interrupted", mock_sync):
        gen = _stream_graph_events(_FakeGraph(), {"question": "hello"}, cfg, "thread-disconnect", pool=MagicMock())
        first_event = await gen.__anext__()
        assert "event: status" in first_event
        # Client disconnects mid-stream before astream_events finishes!
        assert mock_record.await_count == 0
        await gen.aclose()

    assert mock_record.await_count == 1
    assert mock_upsert.await_count == 1
