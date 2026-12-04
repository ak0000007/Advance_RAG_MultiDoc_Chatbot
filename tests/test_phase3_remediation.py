"""Phase 3 Remediation regression tests (P3.1 through P3.5)."""

from __future__ import annotations

import inspect
import json
import os
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from evals.rag.metrics import is_chunk_relevant, recall_at_k
from src.api.rate_limiter import SlidingWindowRateLimiter
from src.ingestion.loader import MultiDocumentLoader
from src.retrieval.bm25_store import BM25Store
from src.tools.salesforce_tools import build_salesforce_update_tool
from src.tools.travel_tools import (
    _fmt_booking,
    _fmt_package,
    _fmt_payment,
    build_update_booking_tool,
    build_update_payment_tool,
    build_update_travel_package_tool,
)
from src.write_guards import bulk_intent_guard


# ---------------------------------------------------------------------------
# P3.1: UI Auth Headers, DEV_MODE Gating, Approval Retry & SSE Parsing
# ---------------------------------------------------------------------------

def test_p3_1_health_exposes_dev_mode_and_ui_hardening():
    from src.api.app import app
    from src.config import settings

    client = TestClient(app)
    with patch.object(settings, "dev_mode", False):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["dev_mode"] is False
    with patch.object(settings, "dev_mode", True):
        resp_dev = client.get("/health")
        assert resp_dev.status_code == 200
        assert resp_dev.json()["dev_mode"] is True

    app_js = Path("src/ui/static/app.js").read_text(encoding="utf-8")
    style_css = Path("src/ui/static/style.css").read_text(encoding="utf-8")
    index_html = Path("src/ui/static/index.html").read_text(encoding="utf-8")

    # Approach 1 OAuth BFF UI hardening: cookie credentials + no manual sf_username or localStorage token prompts
    assert "initAuthUI" in app_js
    assert "credentials: 'include'" in app_js
    assert "localStorage.getItem('authToken')" not in app_js
    assert 'id="sf-override-container"' not in index_html
    assert 'id="sf-username"' not in index_html
    assert 'id="btn-sf-login"' in index_html
    assert 'id="user-pill"' in index_html

    # Approval panel stays visible on !r.ok / onError and hides only inside onDone
    resume_section = app_js.split("async function sendResume")[1].split("// ── Loading states")[0]
    before_ok_check = resume_section.split("if (!r.ok)")[0]
    assert "hideApproval()" not in before_ok_check
    assert "hideApproval()" in resume_section.split("// onDone")[1]

    # SSE parser fixes
    sse_section = app_js.split("async function consumeSSEStream")[1].split("// ── Core API calls")[0]
    assert "replace(/\\r\\n/g, '\\n')" in sse_section
    assert "let eventType = '';" in sse_section
    assert "dataLines.push" in sse_section
    assert "ev === 'usage'" in sse_section
    assert "decoder.decode()" in sse_section

    # Hash validation & responsive sidebar
    assert "THREAD_ID_RE = /^[A-Za-z0-9_-]{8,64}$/" in app_js
    mobile_css = style_css.split("@media (max-width: 768px)")[1]
    assert ".history-sidebar" in mobile_css


# ---------------------------------------------------------------------------
# P3.2: Rate Limiter Memory Leak, Epoch Header & Telemetry Double-Counting
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_p3_2_rate_limiter_rpm_guard_pruning_and_epoch_reset():
    with pytest.raises(ValueError, match="requests_per_minute must be >= 1"):
        SlidingWindowRateLimiter(requests_per_minute=0, enabled=True)

    limiter = SlidingWindowRateLimiter(requests_per_minute=1, enabled=True)
    await limiter.acquire("tenantA:user1")

    with pytest.raises(HTTPException) as exc_info:
        await limiter.acquire("tenantA:user1")
    assert exc_info.value.status_code == 429
    reset_val = int(exc_info.value.headers["X-RateLimit-Reset"])
    # Unix epoch (must be near current epoch, never small monotonic uptime)
    assert abs(reset_val - int(time.time())) < 120

    # Inject stale key expired >60s ago and verify acquire() prunes it
    limiter._windows["stale:user"].append(time.monotonic() - 120.0)
    await limiter.acquire("fresh:user")
    assert "stale:user" not in limiter._windows


def test_p3_2_telemetry_no_duplicate_tool_count_and_startup_otel():
    import src.graph.graph as graph_mod
    import src.telemetry as telemetry_mod

    graph_src = inspect.getsource(graph_mod.build_rag_graph)
    assert "record_tool_call" not in graph_src

    callbacks_src = inspect.getsource(telemetry_mod.get_tracer_callbacks)
    setup_src = inspect.getsource(telemetry_mod.setup_telemetry)
    assert "LangChainInstrumentor" not in callbacks_src
    assert "LangChainInstrumentor" in setup_src


# ---------------------------------------------------------------------------
# P3.3: Write-Guard Coverage & Numeric Zero Formatting
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_p3_3_all_write_tools_enforce_bulk_guard_and_zero_formatting():
    # Object label parameterization
    err = bulk_intent_guard("all records", object_label="travel package")
    assert err is not None and "travel package" in err

    sf_client = MagicMock()
    pkg_tool = build_update_travel_package_tool(sf_client)
    bk_tool = build_update_booking_tool(sf_client)
    pay_tool = build_update_payment_tool(sf_client)
    opp_tool = build_salesforce_update_tool(sf_client)

    cfg_clean = {"configurable": {"sf_username": "alice@example.com", "write_count": 0}}
    cfg_bulk_msg = {
        "configurable": {
            "sf_username": "alice@example.com",
            "write_count": 0,
            "raw_user_message": "Update every item right now",
        }
    }

    # Bulk phrasing in optional string arg rejected on travel package & booking
    res_pkg = await pkg_tool.ainvoke(
        {"package_id": "a01000000000001AAA", "inclusions": "Include all meals"},
        config=cfg_clean,
    )
    assert "Hard cap: bulk operations are not allowed" in res_pkg
    assert "travel package" in res_pkg

    # Bulk phrasing in user message rejected across all 4 write tools
    for tool_fn, args in [
        (pkg_tool, {"package_id": "a01000000000001AAA", "base_price": 100.0}),
        (bk_tool, {"booking_id": "a00000000000001AAA", "status": "Confirmed"}),
        (pay_tool, {"payment_id": "a02000000000001AAA", "status": "Completed"}),
        (opp_tool, {"opportunity_id": "006000000000001AAA", "new_status": "Closed Won"}),
    ]:
        out = await tool_fn.ainvoke(args, config=cfg_bulk_msg)
        assert "Hard cap: bulk operations are not allowed" in out

    # Numeric zero values formatted (not dropped by falsy check)
    assert "Balance: ₹0" in _fmt_booking({"Id": "a001", "Balance_Due__c": 0, "Total_Amount__c": 0})
    pkg_str = _fmt_package({"Id": "a011", "Base_Price__c": 0.0, "Rating__c": 0, "Is_Active__c": False})
    assert "Price: ₹0.0" in pkg_str and "Rating: 0" in pkg_str and "Active: False" in pkg_str
    assert "Amount: ₹0" in _fmt_payment({"Id": "a021", "Amount__c": 0})


# ---------------------------------------------------------------------------
# P3.4: Eval Harness Integrity & CI/Pytest Configuration
# ---------------------------------------------------------------------------

def test_p3_4_recall_enforces_distractors_and_dataset_reconciled():
    distractor_doc = Document(
        page_content="Per diem was $50 USD per calendar day.",
        metadata={"source": "legacy_2021_expense_and_lodging_policy.txt"},
    )
    # Negative: default manifest distractors rejected by recall_at_k
    assert recall_at_k([distractor_doc], ["legacy_2021_expense_and_lodging_policy.txt"], k=5) == 0.0
    # Positive: explicit disallowed_distractors=[] allows targeted historical retrieval check
    assert recall_at_k(
        [distractor_doc],
        ["legacy_2021_expense_and_lodging_policy.txt"],
        k=5,
        disallowed_distractors=[],
    ) == 1.0

    # Reconciled dataset: every answerable case's relevant_sources must be scorable
    cases = [
        json.loads(line)
        for line in Path("evals/rag/rag_dataset.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for c in cases:
        if c.get("is_unanswerable"):
            continue
        first_src = c["relevant_sources"][0]
        doc = Document(page_content=" ".join(c.get("contains", [])), metadata={"source": first_src})
        assert is_chunk_relevant(
            doc,
            c["relevant_sources"],
            c.get("contains"),
            disallowed_distractors=c.get("disallowed_distractors"),
        ), f"Case {c['id']} is impossible to satisfy under manifest distractors!"

    cal_src = Path("scripts/calibrate_threshold.py").read_text(encoding="utf-8")
    assert "similarity_search_with_score_by_vector" in cal_src or "vector_search_with_score" in cal_src
    assert "0.75 if not is_unans else 0.30" not in cal_src

    ci_yml = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "scripts/check_readme_sync.py" in ci_yml
    assert os.environ.get("LANGCHAIN_TRACING_V2") == "false"


# ---------------------------------------------------------------------------
# P3.5: Packaging & Low-Severity Fixes
# ---------------------------------------------------------------------------

def test_p3_5_relative_loader_paths_bm25_tokenizer_model_sampling_and_pyjwt(tmp_path):
    sub = tmp_path / "nested"
    sub.mkdir()
    f = sub / "policy.txt"
    f.write_text("Refunds, exchanges, and credits apply within 14 days.", encoding="utf-8")

    docs = MultiDocumentLoader(str(tmp_path)).load_directory()
    assert len(docs) == 1
    assert docs[0].metadata["source"] == "nested/policy.txt"

    store = BM25Store()
    store.add_documents(docs)
    # Punctuation-stripped regex tokenizer matches 'refunds' cleanly even with trailing comma
    assert store.search("refunds", k=1)

    # Deterministic SHA-256 doc key fallback when IDs absent
    doc_no_id = Document(page_content="Same text", metadata={})
    store2 = BM25Store()
    store2.add_documents([doc_no_id])
    store2.add_documents([Document(page_content="Same text", metadata={})])
    assert len(store2._documents) == 1

    model_src = Path("src/llm/model.py").read_text(encoding="utf-8")
    assert "do_sample = self.temperature > 0" in model_src

    assert "pyjwt[crypto]>=2.8.0" in Path("requirements.txt").read_text(encoding="utf-8")
    assert "pyjwt[crypto]>=2.8.0" in Path("pyproject.toml").read_text(encoding="utf-8")
