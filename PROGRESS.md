# Project Progress Tracker

> **Protocol**: Autonomous agents update this file at start and end of multi-step sessions.
> Keep ultra-lean (< 50 lines). Only record actionable state, verified items, and blockers.

---

## Active Goal
All phases (Phase 0–3) from [`REMEDIATION_PLAN.md`](REMEDIATION_PLAN.md) completed & verified!

---

## Done (Verified)
- [x] **Core ReAct + HITL, C1-C4, H1-H15, Multi-Agent, Streaming, Observability, RAG Evals, Thread Ownership, PII, BYOK**: Baseline verified (`353 passed, 7 skipped`).
- [x] **Phase 0 (P0.1–P0.10)**: Auth/tenant fail-closed enforcement, PII redaction, XML escaping, UI XSS defense; verified (`17/17` in [`tests/test_phase0_remediation.py`](tests/test_phase0_remediation.py)).
- [x] **Phase 1 (P1.1–P1.7)**: HITL write serialization, singleton ML models, SF 4xx/401 handling, verified caller identity, migration advisory locks; verified (`8/8` in [`tests/test_phase1_remediation.py`](tests/test_phase1_remediation.py)).
- [x] **Phase 2 (P2.1–P2.6)**: Synchronized Qdrant/BM25 ingestion, `ChunkGrade`, `k=20`, non-mutating reranker, exact citations, CRAG retry memory, fail-closed quota/pricing; verified (`17/17` in [`tests/test_phase2_remediation.py`](tests/test_phase2_remediation.py)).
- [x] **Phase 3 (P3.1–P3.5)**: UI auth headers, `dev_mode`-gated `#sf-username`, SSE `\r\n`/EOF/multiline/`usage` fixes, retry-safe approval panel, hash validation, mobile sidebar, rate-limiter pruning + epoch reset, startup OTEL + deduped tool metric, full 4-tool bulk guards + zero formatting, `recall_at_k` distractor enforcement + dataset reconciliation, relative loader paths, SHA-256 BM25 fallback + regex tokenizer, `do_sample=self.temperature > 0`, `pyjwt[crypto]`, and offline mock eval gate PASS (`hit@3=0.4737`, `ndcg@5=0.2913`); verified `401 passed, 7 skipped` (`6/6` in [`tests/test_phase3_remediation.py`](tests/test_phase3_remediation.py)).

---

## Blockers / Pending Ops
- `scripts/check_readme_sync.py` reports live `rag_report.json` (`35` cases) behind `rag_dataset.jsonl` (`162` cases); re-run `python -m evals.rag.runner` against live Qdrant when convenient.

---

## Next Immediate Action
0. Full remediation roadmap P0–P3 complete (`401 passed, 7 skipped`).
