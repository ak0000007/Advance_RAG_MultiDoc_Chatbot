"""
LangChain tools backed by the project's existing
retrieval infrastructure.
"""

import asyncio
import logging
import re
from typing import Optional, Any
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig
from langchain_core.output_parsers import PydanticOutputParser
from src.clients.salesforce_client import extract_delegated_sf_kwargs
from src.rag.grading import ChunkGrade, RetrievalGrade
from src.retrieval.citations import format_document_citation
from src.security.pii import scrub_for_log, scrub_text

logger = logging.getLogger(__name__)

def build_document_search_tool(
    retriever,
    grader_llm,
    rewriter_chain,
    max_attempts: int,
    irrelevance_threshold: float = 0.8,
    access_resolver: Optional[Any] = None,
    reranker: Optional[Any] = None,
    base_retriever: Optional[Any] = None,
    k: int = 5,
    overfetch_factor: int = 4,
):
    """
    Create a LangChain Tool backed by the project's
    existing hybrid + reranking retriever.
    Includes parallel per-chunk grading, filtering, self-correcting retrieval logic,
    tenant metadata isolation, and Salesforce record-level access filtering.
    """

    @tool
    async def search_documents(query: str, config: RunnableConfig) -> str:
        """
        Search the internal knowledge base for company policies, employee guidelines,
        travel insurance terms, FAQs, and general reference documents.

        CRITICAL USAGE RESTRICTION:
        DO NOT use this tool for Salesforce CRM operations or CRM record data (Opportunities,
        Bookings, Travel Packages, Payments, deals). For any CRM record lookup or update,
        you MUST use the dedicated Salesforce tools instead.
        """
        current_query = query

        # Resolve tenant/user metadata filter and SF auth context
        conf = (
            config.get("configurable", {})
            if isinstance(config, dict)
            else (getattr(config, "configurable", {}) or {})
        )
        tenant_id = conf.get("tenant_id")
        tenant_id_str = str(tenant_id).strip() if tenant_id is not None else ""
        sf_auth_active = bool(conf.get("sf_auth_active", False))
        sf_user_id = conf.get("sf_user_id")
        sf_username = conf.get("sf_username") or sf_user_id
        sf_role = conf.get("sf_role")
        sf_org_id = conf.get("sf_org_id", "default")
        trace_id = conf.get("trace_id")

        # P0.4: Fail closed if tenant_id is missing or empty
        if not tenant_id_str:
            logger.warning("search_documents called without tenant_id; failing closed (trace_id=%s).", trace_id)
            return "Access control error: missing tenant_id in request context."

        # P0.3: Fail closed if SF record-level auth is active without an AccessResolver
        if sf_auth_active and access_resolver is None:
            logger.error("SF_AUTH active but access_resolver is None; failing closed (trace_id=%s).", trace_id)
            return "Access control error: Salesforce record-level access resolver is unavailable."

        raw_filter = conf.get("metadata_filter")
        metadata_filter = dict(raw_filter) if isinstance(raw_filter, dict) else {}

        if sf_auth_active:
            metadata_filter["sf_auth_active"] = True
            metadata_filter["tenant_id"] = tenant_id_str
            if sf_role:
                metadata_filter["sf_role"] = str(sf_role)
            if sf_user_id:
                metadata_filter["sf_user_id"] = str(sf_user_id)
        else:
            if "tenant_id" not in metadata_filter or not str(metadata_filter.get("tenant_id") or "").strip():
                metadata_filter["tenant_id"] = tenant_id_str

        active_filter = metadata_filter
        parser = PydanticOutputParser(pydantic_object=ChunkGrade)

        active_base = base_retriever or getattr(retriever, "base_retriever", retriever)

        async def _filter_by_sf_access(candidates: list[Any]) -> list[Any]:
            surviving = []
            account_docs = []
            for doc in candidates:
                meta = getattr(doc, "metadata", {}) or {}
                scope = meta.get("sf_scope")
                if scope == "none":
                    continue
                elif scope == "org":
                    surviving.append(doc)
                else:
                    aid = meta.get("sf_account_id")
                    if aid:
                        account_docs.append((doc, aid))

            if account_docs:
                distinct_accounts = {aid for _, aid in account_docs}
                delegated = extract_delegated_sf_kwargs(config)
                ra_kwargs: dict[str, Any] = {
                    "user_id": sf_user_id,
                    "account_ids": distinct_accounts,
                    "org_id": sf_org_id,
                    "trace_id": trace_id,
                    "auth_username": sf_username,
                }
                if delegated:
                    ra_kwargs["delegated_kwargs"] = delegated
                readable = await access_resolver.readable_accounts(**ra_kwargs)
                for doc, aid in account_docs:
                    if aid in readable:
                        surviving.append(doc)

            return surviving

        accumulated_relevant: list[tuple[Any, str]] = []
        seen_relevant_keys: set[str] = set()
        last_documents: list[Any] = []
        last_unverified_exceptions: list[tuple[Any, str]] = []

        for attempt in range(1, max_attempts + 1):
            if sf_auth_active and access_resolver:
                # 1. Over-fetch candidates with factor (k * overfetch_factor)
                initial_k = k * overfetch_factor
                raw_candidates = await active_base.ainvoke(
                    {
                        "question": current_query,
                        "metadata_filter": active_filter,
                        "k": initial_k,
                    }
                )
                surviving = await _filter_by_sf_access(raw_candidates)

                # 2. If fewer than k remain, widen once (fetch k * 8) before giving up
                if len(surviving) < k:
                    widen_k = k * overfetch_factor * 2
                    wider_candidates = await active_base.ainvoke(
                        {
                            "question": current_query,
                            "metadata_filter": active_filter,
                            "k": widen_k,
                        }
                    )
                    surviving = await _filter_by_sf_access(wider_candidates)

                # 3. Rerank surviving documents to top k
                if surviving:
                    if reranker and hasattr(reranker, "arerank"):
                        documents = await reranker.arerank(current_query, surviving, top_k=k)
                    elif reranker and hasattr(reranker, "rerank"):
                        documents = await asyncio.to_thread(reranker.rerank, current_query, surviving, top_k=k)
                    else:
                        documents = surviving[:k]
                else:
                    documents = []

                # 4. If zero chunks survive, retry with query rewrite if attempts remain
                if not documents:
                    if attempt < max_attempts and rewriter_chain is not None:
                        current_query = await rewriter_chain.ainvoke(
                            {
                                "question": scrub_text(query, mode="redact").text,
                                "reason": "No accessible documents found for the previous query.",
                            },
                            config=config,
                        )
                        continue
                    if accumulated_relevant:
                        break
                    return "No accessible documents found for this query."
            else:
                documents = await retriever.ainvoke(
                    {
                        "question": current_query,
                        "metadata_filter": active_filter,
                    }
                )
                if not documents:
                    if attempt < max_attempts and rewriter_chain is not None:
                        current_query = await rewriter_chain.ainvoke(
                            {
                                "question": scrub_text(query, mode="redact").text,
                                "reason": "No relevant documents were found for the previous query.",
                            },
                            config=config,
                        )
                        continue
                    if accumulated_relevant:
                        break
                    return (
                        "No relevant documents were found "
                        "for this query."
                    )

            last_documents = documents

            # Grade each chunk in parallel using asyncio.gather
            async def _grade_single_chunk(document, idx: int):
                xml_entry, _ = format_document_citation(document, idx)
                chunk_text = getattr(document, "page_content", "") or str(document)
                # Grader calls go to a third-party model provider: always mask PII even in block mode.
                chunk_text = scrub_text(chunk_text, mode="redact").text
                try:
                    grade = await grader_llm.ainvoke(
                        {
                            "question": scrub_text(query, mode="redact").text,
                            "chunk": chunk_text,
                            "context": chunk_text,
                            "format_instructions": parser.get_format_instructions(),
                        },
                        config=config,
                    )
                    return document, grade, xml_entry, None
                except Exception as exc:
                    return document, None, xml_entry, exc

            graded_results = await asyncio.gather(
                *[_grade_single_chunk(doc, idx) for idx, doc in enumerate(documents, start=1)]
            )

            # If all grader calls threw exceptions, fail-safe return with loud unverified banner
            failed_exceptions = [exc for _, _, _, exc in graded_results if exc is not None]
            if len(failed_exceptions) == len(graded_results) and failed_exceptions:
                all_context = "\n\n".join([xml for _, _, xml, _ in graded_results])
                first_exc = failed_exceptions[0]
                logger.error(
                    f"CRITICAL: Retrieval grading failed on attempt {attempt}: {first_exc}. "
                    f"Returning retrieval context with unverified flag to prevent silent failure.",
                    exc_info=True,
                )
                return f"[UNVERIFIED RETRIEVAL - Grader Evaluation Failed: {first_exc}]\n\n{all_context}"

            attempt_relevant: list[tuple[Any, str]] = []
            unverified_exception_entries: list[tuple[Any, str]] = []
            irrelevant_entries: list[tuple[Any, Any]] = []

            for doc, grade, xml_entry, exc in graded_results:
                if exc is not None:
                    logger.warning(
                        f"Per-chunk grader threw exception on attempt {attempt}: {exc}. Marking chunk as unverified.",
                        exc_info=False,
                    )
                    unverified_exception_entries.append((doc, xml_entry))
                    continue

                is_rel = getattr(grade, "is_relevant", getattr(grade, "relevant", True))
                if is_rel:
                    attempt_relevant.append((doc, xml_entry))
                    dedup_key = str(getattr(doc, "metadata", {}).get("chunk_id") or xml_entry)
                    if dedup_key not in seen_relevant_keys:
                        seen_relevant_keys.add(dedup_key)
                        accumulated_relevant.append((doc, xml_entry))
                else:
                    irrelevant_entries.append((doc, grade))

            if unverified_exception_entries:
                last_unverified_exceptions = unverified_exception_entries

            total_count = len(documents)
            irrelevant_count = len(irrelevant_entries)
            irrelevance_ratio = (irrelevant_count / total_count) if total_count > 0 else 1.0

            logger.info(
                f"Retrieval Attempt {attempt} | Query: {scrub_for_log(current_query)} | "
                f"Total: {total_count} | Relevant: {len(attempt_relevant)} | "
                f"Accumulated: {len(accumulated_relevant)} | "
                f"Irrelevant: {irrelevant_count} (ratio: {irrelevance_ratio:.2f}) | "
                f"Threshold: {irrelevance_threshold}"
            )

            # Determine whether to trigger corrective retry (grader-exception chunks never suppress retries)
            should_retry = (len(attempt_relevant) == 0) or (irrelevance_ratio >= irrelevance_threshold)

            if not should_retry and accumulated_relevant:
                # Pass ONLY the filtered relevant chunks to generation
                filtered_context = "\n\n".join([xml for _, xml in accumulated_relevant])
                return filtered_context

            # If retry condition met and attempts remain, rewrite query and search again
            if attempt < max_attempts and rewriter_chain is not None:
                reasons = [
                    getattr(g, "reason", "")
                    for _, g in irrelevant_entries
                    if getattr(g, "reason", "")
                ]
                reason_summary = "; ".join(reasons[:3]) or "Retrieved chunks did not contain relevant information to answer the question."
                current_query = await rewriter_chain.ainvoke(
                    {
                        "question": scrub_text(query, mode="redact").text,
                        "reason": scrub_text(reason_summary, mode="redact").text,
                    },
                    config=config,
                )

        # Max attempts reached without satisfying relevance threshold
        if accumulated_relevant:
            # Return accumulated verified relevant chunks across all attempts
            return "\n\n".join([xml for _, xml in accumulated_relevant])

        if last_unverified_exceptions:
            unverified_context = "\n\n".join([xml for _, xml in last_unverified_exceptions])
            return f"[UNVERIFIED RETRIEVAL - Partial Grader Evaluation Failed]\n\n{unverified_context}"

        # If zero chunks were verified as relevant across all attempts, return last attempt with warning note
        all_last_xml = [format_document_citation(d, i)[0] for i, d in enumerate(last_documents, start=1)]
        fallback_context = "\n\n".join(all_last_xml)
        return "Note: Relevance of these documents could not be fully confirmed.\n\n" + fallback_context

    return search_documents
