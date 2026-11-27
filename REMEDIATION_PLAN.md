# Advance_RAG_Chatbot — Audit Analysis & Phased Remediation Plan

> **Generated:** 2026-11-27  
> **Baseline Test Run:** `./venv/bin/pytest -q` → **353 passed, 7 skipped** (6 Postgres audit tests + 1 routing benchmark skipped)  
> **Current Rating:** **6.8 / 10** *(Strong Architecture & Engineering Ambition; Not Yet Production-Safe)*  
> **Projected Post-Fix Rating:** **8.8 – 9.2 / 10** *(Production-Grade Multi-Tenant Enterprise Copilot)*

---

## 1. Project Assessment & Dimension Ratings

| Dimension | Score | Summary |
| --- | :---: | --- |
| **Architecture & Design** | **8.5 / 10** | Clean separation across `routes`, `dependencies`, `graph`, `tools`, `security`, `audit`, and `llm`. Strong HITL idempotency/audit lifecycle, `safe_trim_messages` context trimming, and composable dynamic retrievers. |
| **RAG & Evaluation Maturity** | **7.0 / 10** | Strong eval metrics design (source+phrase matching, CIs, significance tests) and CRAG pipeline, undercut by `k=4` Qdrant cap, `RetrievalGrade`/`ChunkGrade` schema mismatch, RRF MD5 dedup collisions, BM25/Qdrant drift, and mock CI eval blind spots. |
| **Security & Multi-Tenancy** | **4.5 / 10** | Good primitives (`secrets.compare_digest`, uniform 404 thread IDOR checks, Luhn PII checks), but broken by critical fail-open auth, BYOK fallback leakage, inverted `block` PII redaction, `pickle.load` RCE, `/audit` IDOR, missing `.dockerignore`, and UI XSS. |
| **Reliability & Concurrency** | **6.0 / 10** | Parallel retrieval and connection pooling exist, but per-tenant model duplication causes OOM/local-Qdrant lock crashes, parallel write calls corrupt HITL state, migrations race across workers, and `MockSalesforceAsyncClient` crashes on shutdown. |
| **Testing & CI Hygiene** | **7.5 / 10** | 353 passing tests, but heavy mocking hid real-Salesforce contract mismatches, auth bypasses, and container boot failures. Local pytest also attempts live LangSmith uploads from `.env`. |

---

## 2. Execution Order Overview

Fix strictly in **Phase 0 → Phase 1 → Phase 2 → Phase 3** order:

1. **Phase 0 — Critical Security & Data-Isolation Stoppers:** Close auth bypasses, BYOK credit leakage, cross-tenant/cross-account RAG leaks, `pickle.load` RCE, UI XSS, Docker secret leakage, PII `block`-mode bypass, and `/audit` IDOR.
2. **Phase 1 — Core Runtime, HITL State & Multi-Tenant Stability:** Fix parallel mutating tool calls, per-tenant ML model duplication (OOM/Qdrant lock), multi-agent orchestrator classifier, Salesforce 4xx error array crashes, approver execution identity, and DB migration/pool lifecycle bugs.
3. **Phase 2 — RAG Quality, Ingestion Integrity & Cost Governance:** Fix BM25/Qdrant drift, `ChunkGrade` schema mismatch, `k=4` Qdrant cap, RRF dedup collisions, inline citation verifier (PII mask corruption + spoofing), CRAG retry loop, and token quota/pricing bugs.
4. **Phase 3 — Frontend Contract, Operational Hardening & Eval Integrity:** Fix UI auth headers, trapped approval panel, SSE EOF/CRLF parser, rate-limiter memory leak/epoch, telemetry double-counting, write-guard gaps, eval label leakage, and local Qwen crashes.

---

## 3. Detailed Remediation Plan

### Phase 0 — Critical Security & Data-Isolation Stoppers

#### P0.1 — Fix Complete Auth Bypass in `API_KEY_MAPPING`-Only Mode
- **Severity:** CRITICAL
- **Files:** `src/api/routes.py:256-289` (`_verify_auth_and_get_user`), `src/startup_validation.py:38-41`
- **Root Cause:** `_verify_auth_and_get_user` checks `if settings.api_key_mapping and token:` and falls through to lines 287-289 (`"default"` user / `None`) when `token` is missing or invalid and `api_secret_key` is unset.
- **Fix Steps:**
  1. Change `if settings.api_key_mapping and token:` to `if settings.api_key_mapping:`.
  2. If `token` is missing or fails `secrets.compare_digest` against all mapped keys (and no valid `api_secret_key` fallback matches), raise `HTTPException(status_code=401, ...)`.
- **Verification:** Add/run tests verifying missing/wrong `X-API-Key` and `Bearer` headers return `401` across `/chat`, `/chat/stream`, `/threads`, `/audit/{thread_id}`, and `/metrics` when only `API_KEY_MAPPING` is configured.

#### P0.2 — Eliminate BYOK Credit Leakage & `hosted_byok` Startup Crash
- **Severity:** CRITICAL
- **Files:** `src/api/routes.py:336-347` (`get_graph_for_request`), `src/api/app.py:92` (`lifespan`), `src/api/dependencies.py:94-112` (`_prepare_core_dependencies`)
- **Root Cause:** `get_graph_for_request` catches all `Exception`s and falls back to `get_active_graph()` (using operator or `"default"` tenant keys). `app.py:92` eagerly calls `get_compiled_graph()` at startup, crashing `hosted_byok` where global LLM keys are forbidden.
- **Fix Steps:**
  1. Remove the `except Exception: return get_active_graph()` fallback in `get_graph_for_request` (never catch `MissingCredentialError`; return HTTP `403`/`500` when `deployment_mode == "hosted_byok"` or `not settings.operator_fallback_allowed`).
  2. In `app.py:92`, skip eager `get_compiled_graph()` when `settings.deployment_mode == "hosted_byok"` (warm shared retrieval singletons separately from per-tenant LLMs).
- **Verification:** Test `hosted_byok` boot without global LLM keys and verify missing/invalid tenant credentials return `403`/`500` without invoking operator keys.

#### P0.3 — Fix Salesforce Record-Level Access Control (Fail-Open & 100% Real-SF Failure)
- **Severity:** CRITICAL
- **Files:** `src/tools/document_search.py:114-158`, `src/security/sf_access.py:108-136`, `src/clients/salesforce_client.py:395-425`, `evals/mock_salesforce.py:400-404`, `src/startup_validation.py`
- **Root Cause:**
  1. `search_documents` falls through to unfiltered retrieval when `sf_auth_active=True` and `access_resolver is None`.
  2. `AccessResolver._query_batch` omits `auth_username`, causing `check_user_record_access` to request JWT exchange for literal `"default_user"`.
  3. `salesforce_client.py:422` embeds unencoded `soql` in `?q={soql}` and filters `safe_ids` before stripping non-alphanumerics.
  4. `AccessResolver.readable_accounts` caches transient SF exceptions as `False` for the full 60s TTL.
- **Fix Steps:**
  1. Fail closed in `search_documents` if `sf_auth_active and access_resolver is None`, and reject `SF_AUTH_ENABLED=true` without SF client/mock in `validate_runtime_config`.
  2. Thread verified `sf_username` (or configured service username) into `AccessResolver.readable_accounts(..., auth_username=...)` → `check_user_record_access(..., auth_username=...)`; add `auth_username: Optional[str] = None` to `MockSalesforceAsyncClient`.
  3. Use `params={"q": soql}` in `salesforce_client.py:422` and drop empty strings *after* regex sanitization.
  4. In `AccessResolver`, distinguish failed batches from valid `False` results so transient SF outages are not written to `self._cache`.
- **Verification:** Test `sf_auth_active=True` with `access_resolver=None` (fails closed), test `auth_username` propagation, and test transient error non-caching.

#### P0.4 — Fail Closed on Missing/Empty `tenant_id` Across RAG Stores
- **Severity:** CRITICAL
- **Files:** `src/tools/document_search.py:67-79`, `src/vector_stores/qdrant_store.py:88-95,124-133`, `src/retrieval/bm25_store.py:188-194`
- **Root Cause:** Falsy `tenant_id` skips the tenant metadata filter instead of rejecting/returning `[]`.
- **Fix Steps:**
  1. Require non-empty `tenant_id` in `search_documents` (fail closed if missing/empty).
  2. In `QdrantStore.as_retriever` and `BM25Store.search`, return empty results (or raise) whenever `sf_auth_active=True` (or multi-tenant mode) and `tenant_id` is missing/empty.
- **Verification:** Unit test empty/None `tenant_id` across `search_documents`, `QdrantStore`, and `BM25Store`.

#### P0.5 — Replace Unsafe `pickle.load` in `BM25Store` with JSON/JSONL
- **Severity:** CRITICAL
- **Files:** `src/retrieval/bm25_store.py:73-107`, `src/api/dependencies.py:142-145`, `ingest.py`
- **Root Cause:** `BM25Store.load()` calls `pickle.load(f)`, allowing arbitrary code execution if `bm25_index.pkl` is tampered with.
- **Fix Steps:**
  1. Serialize `BM25Store` documents (`page_content`, `metadata`, `id`) and parameters (`k1`, `b`) as JSON/JSONL (defaulting to `.json` path with migration/deprecation warning if `.pkl` exists, or pure JSON).
  2. Rebuild `_doc_freqs` / `_inverted_index` via `_build_index()` on load.
- **Verification:** Test save/load round-trip via JSON without `pickle`.

#### P0.6 — Fix Stored/Reflected XSS in UI & XML Fence Breakout in Citations/CRM Tools
- **Severity:** CRITICAL
- **Files:** `src/ui/static/index.html:14`, `src/ui/static/app.js:278,356-363,390-399,491,503,529,589,602,626`, `src/retrieval/citations.py:63-115`, `src/tools/travel_tools.py:23-73`, `src/tools/salesforce_tools.py:55-56`
- **Root Cause:** Unsanitized `marked.parse()` output and unescaped citation/approval/status strings are assigned to `.innerHTML`; `format_document_citation` does not escape `</document>` inside chunk content; `travel_tools.py` performs no sanitization on CRM fields.
- **Fix Steps:**
  1. Add DOMPurify (pinned with SRI hash) in `index.html` and wrap all `marked.parse(...)` outputs in `DOMPurify.sanitize(...)`.
  2. Refactor `renderCitations`, `showApproval`, and `onStatus` in `app.js` to build DOM nodes with `createElement` + `textContent` instead of `.innerHTML`.
  3. Escape `</?document\b` (or `<` / `>`) inside `safe_content` in `format_document_citation`.
  4. Add a shared `_sanitize_field(val, max_len)` helper (`re.sub` control chars + `scrub_text(..., mode="redact")` + truncate + XML fence) in `travel_tools.py` and `salesforce_tools.py` (fixing `item.get("name") or ""` for `null` names).
- **Verification:** Test `<img src=x onerror=alert(1)>` and `</document>` injection payloads in docs, CRM fields, and UI rendering.

#### P0.7 — Add `.dockerignore` & Fix `docker-compose.yml` Qdrant/Auth Wiring
- **Severity:** CRITICAL
- **Files:** `.dockerignore` (new), `Dockerfile:7,17`, `docker-compose.yml:6,30-40`
- **Root Cause:** Missing `.dockerignore` bakes `.env`, `*.key`/`*.pem`, `.git/`, `venv/`, and DB storage into Docker images. `docker-compose.yml` sets `QDRANT__SERVICE__API_KEY` on Qdrant without passing `QDRANT_API_KEY` or auth env vars to `app`, and lacks `healthcheck`s.
- **Fix Steps:**
  1. Create `.dockerignore` excluding `.env*`, `secrets/`, `*.key`, `*.pem`, `postgres_storage/`, `qdrant_storage/`, `qdrant_data/`, `.git/`, `venv/`, `__pycache__/`, `.pytest_cache/`.
  2. Remove hardcoded `MOCK_SALESFORCE=true` from `Dockerfile` (keep it in compose/env).
  3. Pass `QDRANT_API_KEY=${QDRANT_API_KEY:-}` and required auth/dev env vars in `docker-compose.yml`, and add `healthcheck` + `condition: service_healthy` on `postgres` and `qdrant`.
- **Verification:** Verify `docker build` context excludes secrets and `docker compose config` validates cleanly.

#### P0.8 — Fix `PII_REDACTION_MODE=block` Bypassing Internal Redaction
- **Severity:** HIGH
- **Files:** `src/security/pii.py:207-245`, `src/graph/approval.py:159,233,246`, `src/tools/document_search.py:170,174,249`, `src/retrieval/citations.py:64`, `src/api/routes.py:604-605`
- **Root Cause:** In `block` mode, `scrub_text` returns raw unredacted text, and `scrub_data` / internal callers read `.text` without forcing `mode="redact"`.
- **Fix Steps:**
  1. Force `mode="redact"` inside `scrub_data` (or whenever `mode != "off"` for internal/outbound sanitization) and pass `mode="redact"` explicitly in `approval.py`, `document_search.py`, and `citations.py`.
  2. Scrub `query` and `reason_summary` before `rewriter_chain.ainvoke` in `document_search.py:249`.
  3. Coerce/reject non-dict `history` entries in `_prepare_chat_context` (`routes.py:604-605`) so PII in history cannot bypass `scrub_or_block`.
- **Verification:** Test `PII_REDACTION_MODE=block` ensures audit payloads, grader/rewriter prompts, and citations are still masked.

#### P0.9 — Fix `GET /audit/{thread_id}` IDOR & Audit Row `idempotency_key` Collisions
- **Severity:** HIGH
- **Files:** `src/api/routes.py:1368-1384`, `src/audit/log.py:41-58,146-177`, `src/graph/approval.py:38-47,130-161`, `migrations/sql/` (new migration)
- **Root Cause:** `/audit/{thread_id}` skips `_assert_thread_access` and lacks `tenant_id` scoping. `idempotency_key` is unscoped by `thread_id` (and lacks update-field/turn uniqueness on fallback), while `record_proposed` overwrites `thread_id`/`sf_username` on conflict.
- **Fix Steps:**
  1. Enforce `_assert_thread_access(graph, thread_id, auth_user, endpoint="get_audit", pool=pool)` in `get_thread_audit_log`.
  2. Add `tenant_id` column to `write_audit_log` via a new SQL migration, scope queries by `tenant_id`, and include `approver` in `get_audit_records_by_thread`.
  3. Scope `_build_idempotency_key` with `thread_id` (plus message/turn nonce + `update_fields` hash on fallback) and restrict `record_proposed`'s `ON CONFLICT DO UPDATE` with `WHERE write_audit_log.status = 'proposed' AND write_audit_log.thread_id = EXCLUDED.thread_id`.
- **Verification:** Test cross-key `/audit/{thread_id}` returns `404`, approver can read approved thread audit, and repeat booking updates get distinct `idempotency_key`s.

#### P0.10 — Fix Salesforce JWT Future-`iat` & Leeway Replay Bypass
- **Severity:** HIGH
- **Files:** `src/api/routes.py:85-99,173-195`, `src/startup_validation.py`
- **Root Cause:** Future `iat` passes `(exp - iat) <= 120`, and `_seen_jtis` evicts at `exp` despite `leeway=30` on `jwt.decode`.
- **Fix Steps:**
  1. Enforce `iat <= now + 30` and `exp > iat` in `_verify_salesforce_jwt`.
  2. Store `exp + 30` in `_seen_jtis` with bounded max capacity.
  3. Warn/fail in `startup_validation.py` if `sf_auth_enabled=True` with `WEB_CONCURRENCY > 1` unless backed by a shared JTI store.
- **Verification:** Unit test future `iat` rejection and JTI replay rejection during `[exp, exp+30)`.

---

### Phase 1 — Core Runtime, HITL State & Multi-Tenant Stability

#### P1.1 — Fix Parallel Mutating Tool Calls Bypassing Approval, Audit & `session_write_cap`
- **Severity:** CRITICAL
- **Files:** `src/graph/graph.py:74-90,285-296,332`, `src/graph/approval.py:102-118,260-271`
- **Fix Steps:**
  1. In `human_approval_node`, enforce `session_write_cap` against live `state.get("write_count", 0)` before `_execute_update`, and route `human_approval -> _after_tool_router` so all pending `__requires_approval__` `ToolMessage`s in the turn are resolved sequentially before returning to `agent` (or reject >1 mutating tool call per turn in `tool_node`).
- **Verification:** Test a turn where the LLM emits 2 update tool calls and verify `write_count` cap and state cleanup.

#### P1.2 — Singleton-Share Heavy Retrieval Models Across Tenants
- **Severity:** HIGH
- **Files:** `src/api/dependencies.py:125-214,369-387`, `src/vector_stores/qdrant_store.py:28-60`
- **Fix Steps:**
  1. Cache tenant-agnostic singletons (`BGEEmbeddings`, `QdrantStore`, `BM25Store`, `CrossEncoderReranker`, `AccessResolver`) once at module/startup level and pass them into per-tenant `StateGraph` builds.
  2. Fail fast (or retry) when `QDRANT_URL` is configured rather than silently falling back to `./qdrant_data`.
- **Verification:** Test `get_graph_for_tenant` across multiple tenants shares the same `BGEEmbeddings`/`QdrantStore` instance without local Qdrant lock errors.

#### P1.3 — Fix Multi-Agent Orchestrator Classifier & Lifespan Wiring
- **Severity:** CRITICAL
- **Files:** `src/graph/orchestrator.py:22-33,76-174`, `src/api/app.py:92`, `src/api/routes.py:1564`
- **Fix Steps:**
  1. Parse `AIMessage.content` using `parser.parse(...)` (with JSON fallback) instead of substring-scanning `str(res)`.
  2. Derive `user_question` from the latest `HumanMessage` in `messages` and include recent conversation turns in classification context.
  3. Re-raise rate-limit (`429`) and auth errors instead of catching all `Exception`s to `"travel"`.
  4. Handle `"multi"` by routing to a combined/fallback toolset rather than dropping one domain, initialize `get_active_graph()` in `app.py:92`, and pass `subgraphs=True` to `aget_state` in `GET /threads/{thread_id}` when needed.
- **Verification:** Test `RunnableWithFallbacks` classifier parsing, multi-turn follow-up routing, and `429` propagation.

#### P1.4 — Normalize Salesforce 4xx JSON Error Arrays & Align Client Contracts
- **Severity:** HIGH
- **Files:** `src/clients/salesforce_client.py:44-60,130-167,304,351-352`, `evals/mock_salesforce.py:255-379`
- **Fix Steps:**
  1. In `_parse_api_response`, normalize `list` payloads (e.g., `[{"message": ..., "errorCode": ...}]`) into `{"isSuccess": False, "success": False, "statusCode": resp.status_code, "message": ..., "data": None}`.
  2. Add 401 token-cache eviction + single retry, use per-username locks in `get_access_token`, catch `httpx.TimeoutException`, and call `_resolve_id_by_name` in `get_payments`/`get_travel_packages`.
  3. Sync `__c` PascalCase keys on updates in `MockSalesforceAsyncClient`.
- **Verification:** Unit test 4xx list error normalization and 401 token refresh retry.

#### P1.5 — Fix Approver Execution Identity & Resume Interrupt Check
- **Severity:** HIGH
- **Files:** `src/graph/approval.py:56-59,144-149`, `src/api/routes.py:1240-1278,1316`
- **Fix Steps:**
  1. Use verified caller `config["configurable"].get("sf_username")` (or explicitly audit/bind requester vs executor) in `_execute_update` without bare `approval_data["sf_username"]` indexing.
  2. In `/chat/resume*`, verify `interrupt_values` is non-empty before calling `Command(resume=...)`.
- **Verification:** Test approver resume execution principal and non-interrupted thread rejection.

#### P1.6 — Fix Migration Race Condition, Pool Reopen Crash & Mock `aclose()`
- **Severity:** HIGH
- **Files:** `src/audit/migrations.py:24-64`, `src/api/app.py:80-111`, `src/graph/memory.py:11-35`, `evals/mock_salesforce.py`
- **Fix Steps:**
  1. Wrap `run_migrations` in `pg_advisory_lock` + explicit per-file transaction + `INSERT ... ON CONFLICT DO NOTHING`.
  2. Guard `await pool.open()` inside the `dev_mode` `try/except`, and reset `_SHARED_POOL = None` when closing the pool (also key `_SHARED_POOL` by `postgres_url`).
  3. Add `async def aclose(self) -> None: pass` to `MockSalesforceAsyncClient` and guard `hasattr(sf_client, "aclose")` in `app.py:110`.
- **Verification:** Test ASGI lifespan enter/exit twice with `MOCK_SALESFORCE=true`.

#### P1.7 — Fix Stale `answer`/`citation_verification` & `GET /threads/{id}` `NameError`
- **Severity:** MEDIUM
- **Files:** `src/graph/graph.py:214-248,307-310`, `src/api/routes.py:645-650,1084-1093,1549-1628`
- **Fix Steps:**
  1. Reset `"answer": ""`, `"citations": []`, and `"citation_verification": None` at turn start in `_prepare_chat_context` and clear `citation_verification: None` in `agent_node` when `current_citations` is empty.
  2. Import `TurnUsage` from `src.llm.usage` in `routes.py` and pass `pool=pool` to `_assert_thread_access` in `get_thread`.
  3. Forward `tenant_id`, `sf_user_id`, `sf_role`, `sf_org_id` from `state` in `tool_node` (`graph.py:285-295`).
- **Verification:** Test Turn 1 RAG → Turn 2 CRM does not leak `citation_verification` or Turn 1 `answer`; test `get_thread` self-healing backfill.

---

### Phase 2 — RAG Quality, Ingestion Integrity & Cost Governance

#### P2.1 — Synchronize Qdrant & BM25 Ingestion, Deterministic Chunk IDs & Manifests
- **Severity:** CRITICAL
- **Files:** `ingest.py:96-235`, `src/ingestion/loader.py:77`, `README.md:213`
- **Fix Steps:**
  1. Sort `rglob("*")` deterministically in `loader.py:77` and compute `chunk_idx` per source file rather than globally across the corpus.
  2. Make `--recreate` delete/recreate both Qdrant and BM25 (or delete/replace strictly by `(tenant_id, source)` in both stores).
  3. Key `load_sf_manifest` by relative path (failing on ambiguous duplicate basenames), accept `"scope": "none"`, and fix `README.md:213` to reference a valid SF manifest example.
- **Verification:** Test incremental re-ingestion preserves IDs for unchanged files and `--recreate` syncs both stores.

#### P2.2 — Fix `ChunkGrade` vs `RetrievalGrade` Schema Mismatch in DI
- **Severity:** HIGH
- **Files:** `src/api/dependencies.py:114-123,167`, `src/rag/grading.py:40-91`
- **Fix Steps:** Bind `structured_output=ChunkGrade` in `_prepare_core_dependencies` (or pass unbound `llm` to `build_chunk_grader`).
- **Verification:** Verify `grader_chain` output schema matches `ChunkGrade` (`is_relevant`, `reason`).

#### P2.3 — Fix Qdrant `k=4` Cap, RRF Dedup Collisions & Reranker Mutation Race
- **Severity:** HIGH
- **Files:** `src/vector_stores/qdrant_store.py:83`, `src/api/dependencies.py:149`, `evals/rag/runner.py:210`, `src/retrieval/hybrid_retriever.py:38-47`, `src/reranking/reranker.py:70-75,143-146,267`
- **Fix Steps:**
  1. Pass `base_search_kwargs={"k": 20}` to `qdrant_store.as_dynamic_retriever()`.
  2. Key `reciprocal_rank_fusion` on `chunk_id` (fallback `(tenant_id, sf_account_id, source, sha256(page_content))`).
  3. Clone `Document` objects in `CrossEncoderReranker.rerank` before setting `rerank_score`, defer `_load_model_async()` until `docs` is non-empty, and avoid binding `_async_lock` to a single event loop.
- **Verification:** Test identical-text chunks under Account A and Account B both survive RRF; verify `BM25Store._documents` metadata is not mutated.

#### P2.4 — Fix Inline Citation Verifier (PII Mask Corruption, Spoofing & Unverified Promotion)
- **Severity:** HIGH
- **Files:** `src/retrieval/citations.py:208,223-226,299-318`, `src/graph/graph.py:236-246,303`
- **Fix Steps:**
  1. Exempt `REDACTED_*` tokens from `_INLINE_CITATION_RE` / verification.
  2. Require exact normalized filename/stem/ID equality instead of `source_norm in item["src_norm"]`, and reject cited page numbers when `item["page"] is None`.
  3. Always run `verify_and_filter_inline_citations` even when `current_citations == []`.
  4. Exclude `[UNVERIFIED RETRIEVAL` outputs in `graph.py:303` and `citations.py:208`.
- **Verification:** Unit test `[REDACTED_EMAIL]`, `[a]` spoofing, fabricated page numbers, and `[UNVERIFIED RETRIEVAL]` exclusion.

#### P2.5 — Fix CRAG Retry Loop & Empty-Retrieval Rewrite
- **Severity:** HIGH
- **Files:** `src/tools/document_search.py:150-262`
- **Fix Steps:**
  1. Preserve/accumulate valid `relevant_entries` across attempts instead of resetting on Attempt 2.
  2. Allow query rewriting on 0 initial hits when `attempt < max_attempts`.
  3. Pass `config=config` to `rewriter_chain.ainvoke` and exclude grader-exception chunks from suppressing retries or omitting `[UNVERIFIED]`.
- **Verification:** Test Attempt 1 partial hit + Attempt 2 empty/fail retains Attempt 1 hit.

#### P2.6 — Fix Token Quota Bypasses & Billing/Pricing Bugs
- **Severity:** HIGH
- **Files:** `src/llm/usage.py:215-225,277,311,398-456`, `src/api/routes.py:440-442,1039-1068`, `src/llm/pricing.py:18-58`, `src/llm/provider.py:15,266-307`
- **Fix Steps:**
  1. Fail closed (`503`) in `hosted_shared` mode on quota DB errors; move `record_turn_usage` + `upsert_thread_record` into an `asyncio.shield`ed `finally` block in `_stream_graph_events`; add per-tenant reservation/lock for concurrent bursts.
  2. Guard `default_model = getattr(settings, "llm_model", None) or "gemini-3.6-flash"`, handle `None` in `_normalize_model_name`, and pass resolved `cred.provider`/`cred.model` into `_build_config`.
  3. Match `PRICING` keys longest-prefix-first (stripping `-YYYY-MM-DD`/`-latest`), set `DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"`, and wire `"openrouter"` in `_create_single_llm` (or reject in `startup_validation.py`).
- **Verification:** Test `gpt-4o-mini-2024-07-18` pricing, `llm_model=None` SSE completion, and streaming disconnect usage persistence.

---

### Phase 3 — Frontend Contract, Operational Hardening & Eval Integrity

#### P3.1 — Fix UI Auth Headers, Trapped Approval Panel & SSE Parser
- **Severity:** HIGH
- **Files:** `src/ui/static/app.js:133-191,411-454,466-578,613-616,702-706`, `src/ui/static/style.css:323-334,1109-1126`
- **Fix Steps:**
  1. Add auth token/API-key support sent via `Authorization`/`X-API-Key` across all `fetch()` calls, and hide/disable `#sf-username` override when `DEV_MODE=false`.
  2. Move `hideApproval()` to `onDone` (keeping panel visible & `interrupted = true` on `!r.ok` or `onError`).
  3. Fix `consumeSSEStream`: normalize `\r\n`, flush trailing buffer on EOF, concatenate multi-line `data:` lines, initialize `eventType = ''`, and handle `event: usage`.
  4. Validate `window.location.hash` thread IDs (`^[A-Za-z0-9_-]{8,64}$`), surface non-404 errors in `loadThread`, show interrupt notice on resume re-interrupt, and collapse `.history-sidebar` below `768px`.

#### P3.2 — Fix Rate Limiter Memory Leak, Epoch Header & Telemetry Double-Counting
- **Severity:** MEDIUM
- **Files:** `src/api/rate_limiter.py:39-80`, `src/graph/graph.py:281`, `src/telemetry.py:189,272-277`
- **Fix Steps:**
  1. Prune expired keys in `SlidingWindowRateLimiter`, compute `X-RateLimit-Reset` with `time.time()`, and enforce `requests_per_minute >= 1`.
  2. Remove duplicate `record_tool_call` in `graph.py:281` (keep in `ObservabilityCallbackHandler.on_tool_start`), and move `LangChainInstrumentor().instrument()` to startup `setup_telemetry()`.

#### P3.3 — Fix Remaining Write-Guard & CRM Formatting Gaps
- **Severity:** MEDIUM
- **Files:** `src/tools/travel_tools.py:30-64,276,363-366,451`, `src/write_guards.py:93-127`
- **Fix Steps:** Add `bulk_intent_guard` to `update_travel_package`, pass user message + all string fields to `bulk_intent_guard` across all 4 write tools, parameterize object label in `bulk_intent_guard`, and use `is not None` for numeric fields in `_fmt_*`.

#### P3.4 — Fix Eval Harness Integrity & Local Pytest LangSmith Noise
- **Severity:** MEDIUM
- **Files:** `scripts/calibrate_threshold.py:115-127`, `evals/rag/metrics.py:146-171`, `evals/rag/rag_dataset.jsonl`, `evals/rag/runner.py:422-466`, `.github/workflows/ci.yml:56-67`, `tests/conftest.py`
- **Fix Steps:**
  1. Use `similarity_search_with_score_by_vector` in `calibrate_threshold.py` (remove ground-truth label leakage).
  2. Enforce `disallowed_distractors` in `recall_at_k`, reconcile distractor-only `rag_dataset.jsonl` cases with `data/manifest.json`, and measure latency on the same pipeline callable as quality.
  3. Run `scripts/check_readme_sync.py` in CI and disable LangSmith network uploads in `tests/conftest.py` (`LANGCHAIN_TRACING_V2=false`).

#### P3.5 — Low-Severity Cleanup & Packaging Fixes
- **Severity:** LOW
- **Files:** `src/llm/model.py:136-143`, `src/ingestion/loader.py:41-57`, `src/retrieval/bm25_store.py:52,111`, `requirements.txt:9`, `pyproject.toml`
- **Fix Steps:** Set `do_sample=self.temperature > 0` in `Qwen3ChatModel`, store relative paths in `metadata["source"]`, use regex tokenization + `hashlib.sha256` fallback in `BM25Store`, and use `pyjwt[crypto]>=2.8.0`.

---

## 4. Expected Post-Fix Behavior

| Area | Current State | Post-Fix State |
| --- | --- | --- |
| **Auth & Multi-Tenancy** | Missing/bad keys bypass `API_KEY_MAPPING`; failed BYOK falls back to operator keys; empty `tenant_id` leaks across tenants; `/audit/{id}` IDOR. | Strict fail-closed `401` on all auth modes; zero operator/cross-tenant credit leakage in `hosted_byok`; strict `tenant_id` scoping across Qdrant, BM25, threads, and `/audit`. |
| **Salesforce Record-Level RAG** | Docs-only SF JWT leaks account docs; real SF fails 100% (`"default_user"`) and caches outages for 60s. | Works reliably against real SF with caller/service OAuth, fails closed if SF client is absent, never caches transient outages, and preserves authorized chunks across RRF. |
| **PII & Prompt/UI Security** | `block` mode writes raw PII to audit logs & prompts; XML fences break; UI vulnerable to XSS. | `block` refuses at ingress (`422`) and always masks internal/outbound data; XML fences are escaped; UI uses DOMPurify + `textContent`. |
| **HITL Workflows** | Parallel writes bypass `write_count` cap & corrupt state; SF 4xx arrays crash with `AttributeError`. | Multi-write turns enforce live `write_count` and resolve cleanly; collision-free audit rows; SF 4xx errors surface cleanly; UI approval panel stays retryable. |
| **RAG, Scaling & Ops** | `k=4` dense cap; schema mismatch; `[REDACTED_*]` mangled; 16× 1.5GB OOM; Docker leaks `.env`. | Full `k=20` hybrid+rerank; aligned `ChunkGrade`; synchronized Qdrant+BM25 ingestion; shared ML singletons; clean `.dockerignore` + healthchecked compose stack. |

---

## 5. Verification Checklist (After Each Phase)

- [ ] Run `./venv/bin/pytest -q` (all existing tests + new regression tests passing, 0 regressions).
- [ ] Run `./venv/bin/python scripts/check_readme_sync.py`.
- [ ] Verify `docker build` (no `.env`/keys in image) and `docker compose config`.
- [ ] Update `PROGRESS.md` with verified completion state per `AGENTS.md` §4.8.
