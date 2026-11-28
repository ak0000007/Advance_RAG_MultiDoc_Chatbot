"""
BM25 keyword retriever.

Uses BM25 (Okapi) scoring over pre-chunked LangChain Documents.
Independent of any vector store — satisfies SRP and DIP.
"""

import hashlib
import json
import logging
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class BM25Store:
    """
    In-memory and JSON-persisted BM25 index over LangChain Documents.

    Operates independently of the vector store.
    Consumers interact via `as_retriever()` which returns
    a LangChain-compatible Runnable.
    """

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self.k1 = k1
        self.b = b
        self._documents: list[Document] = []
        self._doc_freqs: list[Counter] = []
        self._avg_dl: float = 0.0
        self._idf: dict[str, float] = {}
        self._inverted_index: dict[str, list[int]] = {}

    # ------------------------------------------------------------------
    # Indexing & Deduplication
    # ------------------------------------------------------------------

    def add_documents(self, documents: list[Document]) -> None:
        """Index documents with deduplication. Appends only unseen documents."""
        if not documents:
            return

        def _doc_key(doc: Document) -> str:
            return (
                getattr(doc, "id", None)
                or doc.metadata.get("chunk_id")
                or doc.metadata.get("document_id")
                or hashlib.sha256(doc.page_content.encode("utf-8")).hexdigest()
            )

        existing_keys = {_doc_key(d) for d in self._documents}
        new_docs = []
        for doc in documents:
            key = _doc_key(doc)
            if key not in existing_keys:
                existing_keys.add(key)
                new_docs.append(doc)

        if not new_docs and self._documents:
            return

        self._documents.extend(new_docs)
        self._build_index()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, filepath: str | Path) -> None:
        """Serialize BM25 index state to disk safely using JSON (no pickle)."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() == ".pkl":
            logger.warning(
                "BM25Store path '%s' uses deprecated .pkl extension; writing safe JSON format instead.",
                path,
            )
        payload = {
            "version": 1,
            "k1": self.k1,
            "b": self.b,
            "documents": [
                {
                    "page_content": doc.page_content,
                    "metadata": doc.metadata,
                    "id": getattr(doc, "id", None),
                }
                for doc in self._documents
            ],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    @classmethod
    def load(cls, filepath: str | Path) -> "BM25Store":
        """Deserialize BM25 index state from JSON and rebuild inverted index."""
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"BM25 index file not found at {path}")

        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"Refusing to load non-JSON BM25 index at '{path}' (pickle deserialization disabled for security). "
                "Re-run 'python ingest.py' to rebuild in JSON format."
            ) from exc

        if not isinstance(payload, dict) or "documents" not in payload:
            raise ValueError(f"Malformed BM25 JSON index at '{path}'.")

        store = cls(k1=payload.get("k1", 1.5), b=payload.get("b", 0.75))
        docs: list[Document] = []
        for entry in payload.get("documents", []):
            if not isinstance(entry, dict):
                continue
            doc_kwargs: dict = {
                "page_content": entry.get("page_content", ""),
                "metadata": entry.get("metadata") or {},
            }
            if entry.get("id") is not None:
                doc_kwargs["id"] = entry["id"]
            docs.append(Document(**doc_kwargs))
        store._documents = docs
        if store._documents:
            store._build_index()
        return store

    def _tokenize(self, text: str) -> list[str]:
        """Regex word tokenizer (strips punctuation while preserving alphanumeric tokens)."""
        return re.findall(r"\b\w+\b", text.lower())

    def _build_index(self) -> None:
        self._doc_freqs = [
            Counter(self._tokenize(doc.page_content))
            for doc in self._documents
        ]

        total_tokens = sum(sum(tf.values()) for tf in self._doc_freqs)
        n_docs = len(self._documents)
        self._avg_dl = total_tokens / n_docs if n_docs else 1.0

        # Build inverted index & IDF
        inverted: dict[str, list[int]] = defaultdict(list)
        df_counts: Counter = Counter()
        for idx, tf in enumerate(self._doc_freqs):
            for term in tf.keys():
                inverted[term].append(idx)
                df_counts[term] += 1

        self._inverted_index = dict(inverted)
        self._idf = {}
        for term, df in df_counts.items():
            self._idf[term] = math.log(
                (n_docs - df + 0.5) / (df + 0.5) + 1
            )

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def _score(self, query_tokens: list[str], doc_idx: int) -> float:
        tf = self._doc_freqs[doc_idx]
        dl = sum(tf.values())
        score = 0.0
        for token in query_tokens:
            if token not in tf:
                continue
            term_freq = tf[token]
            idf = self._idf.get(token, 0.0)
            numerator = term_freq * (self.k1 + 1)
            denominator = term_freq + self.k1 * (
                1 - self.b + self.b * dl / self._avg_dl
            )
            score += idf * (numerator / denominator)
        return score

    def search(
        self,
        query: str,
        k: int = 20,
        metadata_filter: dict | None = None,
    ) -> list[Document]:
        """
        Return top-k documents by BM25 score.
        Uses inverted index for fast sparse candidate filtering.
        Optional metadata_filter for exact-match filtering.
        """
        if not self._documents:
            return []

        from src.config import settings
        is_multi_tenant = getattr(settings, "deployment_mode", "solo") != "solo"
        req_tenant = str((metadata_filter or {}).get("tenant_id") or "").strip()
        if metadata_filter and metadata_filter.get("sf_auth_active"):
            if not req_tenant:
                return []
        elif metadata_filter and "tenant_id" in metadata_filter:
            if not req_tenant:
                return []
        elif is_multi_tenant and not req_tenant:
            return []

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        # Inverted index lookup: only evaluate documents that contain at least one query token
        candidate_indices = set()
        for token in query_tokens:
            if token in self._inverted_index:
                candidate_indices.update(self._inverted_index[token])

        if not candidate_indices:
            return []

        scored: list[tuple[float, int]] = []
        for idx in candidate_indices:
            # Apply metadata filter
            if metadata_filter:
                doc_meta = self._documents[idx].metadata
                if metadata_filter.get("sf_auth_active"):
                    # 1. Tenant pre-filter (req_tenant already validated non-empty above)
                    if doc_meta.get("tenant_id") != req_tenant:
                        continue

                    # 2. Scope & role pre-filter:
                    # - org scope: visible to all users in tenant
                    # - none scope: invisible to all users
                    # - account scope: must match allowed_roles
                    scope = doc_meta.get("sf_scope")
                    if scope == "none":
                        continue
                    elif scope == "org":
                        pass
                    else:
                        sf_role = metadata_filter.get("sf_role")
                        allowed_roles = doc_meta.get("allowed_roles") or []
                        if not sf_role or sf_role not in allowed_roles:
                            continue
                else:
                    if not all(
                        doc_meta.get(key) == value
                        for key, value in metadata_filter.items()
                    ):
                        continue
            s = self._score(query_tokens, idx)
            if s > 0:
                scored.append((s, idx))

        scored.sort(key=lambda x: x[0], reverse=True)

        return [
            self._documents[idx]
            for _, idx in scored[:k]
        ]

    # ------------------------------------------------------------------
    # LangChain integration
    # ------------------------------------------------------------------

    def as_retriever(self, search_kwargs: dict | None = None):
        """Return a LangChain Runnable for use in chains."""
        from langchain_core.runnables import RunnableLambda

        k = (search_kwargs or {}).get("k", 20)

        def _retrieve(query: str) -> list[Document]:
            return self.search(query=query, k=k)

        return RunnableLambda(_retrieve)

    def as_dynamic_retriever(self, base_search_kwargs: dict | None = None):
        """
        Returns a Runnable that accepts {"question": ..., "metadata_filter": ...}
        Same interface as QdrantStore.as_dynamic_retriever — DIP satisfied.
        """
        from langchain_core.runnables import RunnableLambda

        default_k = (base_search_kwargs or {}).get("k", 20)

        def _retrieve(inputs: dict | str) -> list[Document]:
            if isinstance(inputs, str):
                question = inputs
                metadata_filter = None
                k = default_k
            else:
                question = inputs.get("question", "")
                metadata_filter = inputs.get("metadata_filter", None)
                k = inputs.get("k", default_k)
            return self.search(
                query=question, k=k, metadata_filter=metadata_filter
            )

        return RunnableLambda(_retrieve)
