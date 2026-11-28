"""
Hybrid retriever — merges results from multiple retrieval sources.

Combines vector (dense) and keyword (sparse) retrieval via
Reciprocal Rank Fusion (RRF). Depends on abstractions
(LangChain Runnables), not concrete stores — DIP satisfied.

Adding/removing retrieval sources requires no code change to
existing stores — OCP satisfied.
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import hashlib
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda


def reciprocal_rank_fusion(
    ranked_lists: list[list[Document]],
    k: int = 60,
    weights: list[float] | None = None,
    min_score: float | None = None,
) -> list[Document]:
    """
    Merge multiple ranked document lists using (weighted) RRF.

    RRF score = sum( w_i / (k + rank) ) across all lists.
    k=60 is the standard constant from the original RRF paper.
    If weights is None, default w_i = 1.0 (equal weighting).
    If min_score is provided, chunks with score < min_score are filtered out.
    """
    scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}

    for list_idx, ranked_docs in enumerate(ranked_lists):
        w = float(weights[list_idx]) if weights and list_idx < len(weights) else 1.0
        for rank, doc in enumerate(ranked_docs):
            chunk_id = doc.metadata.get("chunk_id") or getattr(doc, "id", None)
            if chunk_id:
                doc_key = str(chunk_id)
            else:
                content_hash = hashlib.sha256(doc.page_content.encode("utf-8")).hexdigest()
                doc_key = (
                    f"{doc.metadata.get('tenant_id', '')}|"
                    f"{doc.metadata.get('sf_account_id', '')}|"
                    f"{doc.metadata.get('source', '')}|"
                    f"{content_hash}"
                )

            if doc_key not in doc_map:
                doc_map[doc_key] = doc
                scores[doc_key] = 0.0

            scores[doc_key] += w / (k + rank + 1)

    sorted_keys = sorted(
        scores.keys(), key=lambda x: scores[x], reverse=True
    )
    if min_score is not None:
        sorted_keys = [key for key in sorted_keys if scores[key] >= min_score]

    return [doc_map[key] for key in sorted_keys]


class HybridRetriever:
    """
    Combines N retrieval sources via RRF.

    Constructor receives retrieval callables — any function
    (query: str) -> list[Document] works. This means:
    - QdrantStore.as_retriever().invoke
    - BM25Store.search
    - Any future MCP/agentic source
    ...all plug in without modifying this class (OCP).

    Usage:
        hybrid = HybridRetriever(
            retrievers=[
                qdrant_store.as_retriever(search_kwargs={"k": 30}),
                bm25_store.as_retriever(search_kwargs={"k": 30}),
            ],
            final_k=10,
        )
        chain_retriever = hybrid.as_dynamic_retriever()
    """

    def __init__(
        self,
        retrievers: list,
        final_k: int = 10,
        rrf_k: int = 60,
        weights: list[float] | None = None,
        min_score: float | None = None,
    ):
        """
        Args:
            retrievers: List of LangChain Runnables or callables
                        that accept a query string and return list[Document].
            final_k:    Number of documents to return after fusion.
            rrf_k:      RRF constant (default 60, per original paper).
            weights:    Optional list of positive weights for each retriever.
                        Defaults to None (uniform weight 1.0 for each source).
            min_score:  Optional minimum fusion score threshold. Chunks below
                        this score are excluded. Defaults to None.
        """
        if not retrievers:
            raise ValueError("At least one retriever required.")
        self.retrievers = retrievers
        self.final_k = final_k
        self.rrf_k = rrf_k
        self.weights = weights
        self.min_score = min_score

    @staticmethod
    def _invoke_retriever_sync(retriever, q):
        try:
            if hasattr(retriever, "invoke"):
                return retriever.invoke(q)
            return retriever(q)
        except (AttributeError, TypeError) as e:
            if isinstance(q, dict) and "question" in q and ("'dict' object" in str(e) or "expected string" in str(e) or "str" in str(e)):
                target = q["question"]
                if hasattr(retriever, "invoke"):
                    return retriever.invoke(target)
                return retriever(target)
            elif isinstance(q, str) and ("'str' object has no attribute 'get'" in str(e) or "object has no attribute 'get'" in str(e)):
                target = {"question": q}
                if hasattr(retriever, "invoke"):
                    return retriever.invoke(target)
                return retriever(target)
            raise

    @staticmethod
    async def _invoke_retriever_async(retriever, q):
        try:
            if hasattr(retriever, "ainvoke"):
                return await retriever.ainvoke(q)
            elif hasattr(retriever, "invoke"):
                return await asyncio.to_thread(retriever.invoke, q)
            return await asyncio.to_thread(retriever, q)
        except (AttributeError, TypeError) as e:
            if isinstance(q, dict) and "question" in q and ("'dict' object" in str(e) or "expected string" in str(e) or "str" in str(e)):
                target = q["question"]
                if hasattr(retriever, "ainvoke"):
                    return await retriever.ainvoke(target)
                elif hasattr(retriever, "invoke"):
                    return await asyncio.to_thread(retriever.invoke, target)
                return await asyncio.to_thread(retriever, target)
            elif isinstance(q, str) and ("'str' object has no attribute 'get'" in str(e) or "object has no attribute 'get'" in str(e)):
                target = {"question": q}
                if hasattr(retriever, "ainvoke"):
                    return await retriever.ainvoke(target)
                elif hasattr(retriever, "invoke"):
                    return await asyncio.to_thread(retriever.invoke, target)
                return await asyncio.to_thread(retriever, target)
            raise

    def search(self, query: str | dict) -> list[Document]:
        """Run all retrievers concurrently in a thread pool, fuse results via RRF."""
        if len(self.retrievers) == 1:
            all_results = [self._invoke_retriever_sync(self.retrievers[0], query)]
        else:
            with ThreadPoolExecutor(max_workers=len(self.retrievers)) as executor:
                all_results = list(executor.map(lambda r: self._invoke_retriever_sync(r, query), self.retrievers))

        fused = reciprocal_rank_fusion(
            all_results,
            k=self.rrf_k,
            weights=self.weights,
            min_score=self.min_score,
        )
        limit = query.get("k", self.final_k) if isinstance(query, dict) else self.final_k
        return fused[:limit]

    async def asearch(self, query: str | dict) -> list[Document]:
        """Run all retrievers concurrently via asyncio.gather, fuse results via RRF."""
        tasks = [self._invoke_retriever_async(r, query) for r in self.retrievers]
        all_results = await asyncio.gather(*tasks)
        fused = reciprocal_rank_fusion(
            list(all_results),
            k=self.rrf_k,
            weights=self.weights,
            min_score=self.min_score,
        )
        limit = query.get("k", self.final_k) if isinstance(query, dict) else self.final_k
        return fused[:limit]

    # ------------------------------------------------------------------
    # LangChain integration — same interface as QdrantStore / BM25Store
    # ------------------------------------------------------------------

    def as_retriever(self):
        """Return a Runnable that takes a query string."""

        def _retrieve(query: str) -> list[Document]:
            return self.search(query)

        async def _aretrieve(query: str) -> list[Document]:
            return await self.asearch(query)

        return RunnableLambda(func=_retrieve, afunc=_aretrieve)

    def as_dynamic_retriever(self):
        """
        Return a Runnable that accepts {"question": ..., "metadata_filter": ...}
        Same interface as QdrantStore.as_dynamic_retriever — DIP satisfied.

        Note: metadata_filter is handled inside each individual retriever's
        dynamic retriever. HybridRetriever simply delegates.
        """

        def _retrieve(inputs: dict) -> list[Document]:
            return self.search(inputs)

        async def _aretrieve(inputs: dict) -> list[Document]:
            return await self.asearch(inputs)

        return RunnableLambda(func=_retrieve, afunc=_aretrieve)
