# Project Progress Tracker

> **Protocol**: Autonomous agents update this file at start and end of multi-step sessions.
> Keep ultra-lean (< 50 lines). Only record actionable state, verified items, and blockers.

---

## Active Goal
Phase 1 (Core Runtime, HITL State & Multi-Tenant Stability) completed & verified; proceed to Phase 2 from [`REMEDIATION_PLAN.md`](REMEDIATION_PLAN.md).

---

## Done (Verified)
- [x] **Core ReAct + HITL, C1-C4, H1-H15, Multi-Agent, Streaming, Observability, RAG Evals, Thread Ownership, PII, BYOK**: Verified baseline (`353 passed, 7 skipped`).
- [x] **Phase 0 Security & Data-Isolation Stoppers (P0.1–P0.10)**: Verified `370 passed, 7 skipped` (`17/17` in [`tests/test_phase0_remediation.py`](tests/test_phase0_remediation.py)) and `docker compose config OK`.
- [x] **Phase 1 Core Runtime, HITL State & Multi-Tenant Stability (P1.1–P1.7)**: Sequentialized parallel mutating tool approvals with live `write_count` cap, singleton-shared retrieval models + Qdrant fail-fast, hardened multi-agent orchestrator & subgraph state inspection, normalized SF 4xx JSON arrays + 401 refresh + mock `__c` sync, enforced verified caller execution identity & live `interrupt_values` on resume, added migration `pg_advisory_lock` + pool eviction + mock `aclose()`, and reset stale turn state + imported `TurnUsage`; verified `378 passed, 7 skipped` (`8/8` in [`tests/test_phase1_remediation.py`](tests/test_phase1_remediation.py)).

---

## In Progress / Pending (Phase 2 RAG Quality, Ingestion & Cost Governance)
- [ ] **Phase 2 (P2.1–P2.6)**: Qdrant/BM25 ingestion sync, `ChunkGrade` schema alignment, `k=20` cap + RRF collision + reranker race, inline citation verifier, CRAG retry loop, token quota & pricing fixes.

---

## Next Immediate Action
0. Full suite verified at `378 passed, 7 skipped` (`tests/test_phase1_remediation.py`: `8/8` passed). Note: `scripts/check_readme_sync.py` reports pre-existing dataset mismatch (`35` vs `162` cases).
1. Begin Phase 2 (`P2.1` deterministic ingestion sync in [`ingest.py`](ingest.py) and [`src/ingestion/loader.py`](src/ingestion/loader.py)).
