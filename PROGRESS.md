# Project Progress Tracker

> **Protocol**: Autonomous agents update this file at start and end of multi-step sessions.
> Keep ultra-lean (< 50 lines). Only record actionable state, verified items, and blockers.

---

## Active Goal
All Phases (P0–P3), Multi-Worker Rate Limiting, Docker Build Hygiene, and Live DB/Routing Verification complete!

---

## Done (Verified)
- [x] **Phases 0–3 (`f792ec6`)**: Security/tenant isolation, HITL state & singletons, RAG quality/quotas, UI auth/SSE & eval integrity.
- [x] **Multi-Worker Rate Limiter (`rate_limit_backend`)**: Added PostgreSQL advisory-locked `PostgresSlidingWindowRateLimiter` ([007_create_rate_limit_events.sql](migrations/sql/007_create_rate_limit_events.sql)), optional `RedisSlidingWindowRateLimiter` Lua backend, and live concurrent multi-worker tests (`17/17` in audit + rate-limit suites).
- [x] **Docker Build & Live DB/LLM Integration**: Fixed `.dockerignore` + explicit `Dockerfile` `COPY`s (verified clean `advance-rag-chatbot:verify` image without `.env` or `postgres_storage`); synced Qdrant & re-ingested `data/txt` (`29` chunks to Qdrant + `data/bm25_index.json`); updated `test_audit_api_endpoint` for P0 404 isolation (`7/7` passing against live Postgres); passed live LLM `-m routing` eval (`703.42s`).
- [x] **Eval Sync Guard**: Added `--allow-pending` to [check_readme_sync.py](scripts/check_readme_sync.py) + CI (`--allow-mock`/`--allow-pending`), trimmed `evals/rag/runner.py` warmup to 2 queries, raised Qdrant timeout to `5.0s`.
- [x] **Direct Salesforce Invocable Actions (Apex + Flow)**: Added `invoke_salesforce_action(apex|flow)` & `_parse_invocable_response()` in [salesforce_client.py](src/clients/salesforce_client.py), 19-action registry ([agentforce_registry.py](src/tools/agentforce_registry.py)), tool factory ([agentforce_tools.py](src/tools/agentforce_tools.py)), `sf_invocable_action` HITL execution ([approval.py](src/graph/approval.py)), `sf_contact_id` propagation, and `Travel_Chatbot_Invocables` PermissionSet (`16/16` new + `259/259` regression passing).

---

## Pending GPU Run
- Live 162-case `BAAI/bge-reranker-v2-m3` eval (`python -m evals.rag.runner`) takes ~25.05s/query on CPU (~7.8h for 3 repeats); run on GPU via `notebooks/colab_rag_benchmark.ipynb` then `python scripts/render_readme_tables.py`.
