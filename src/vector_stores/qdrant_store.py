from langchain_qdrant import QdrantVectorStore
from langchain_core.embeddings import Embeddings
from qdrant_client.http import models


class QdrantStore:
    """
    Qdrant vector-store wrapper.

    Responsible only for:
    - connecting to Qdrant
    - creating/loading a collection
    - exposing the LangChain VectorStore
    """

    def __init__(
        self,
        embeddings: Embeddings,
        collection_name: str = "multidoc_rag",
        url: str | None = None,
        api_key: str | None = None,
        path: str | None = None,
    ):
        self.embeddings = embeddings
        self.collection_name = collection_name

        # Remote Qdrant: fail fast (with brief retry) when url is configured without explicit fallback path
        if url:
            import time as _time
            last_exc: Exception | None = None
            connected = False
            for attempt in range(2):
                try:
                    self.vector_store = QdrantVectorStore.construct_instance(
                        embedding=embeddings,
                        collection_name=collection_name,
                        client_options={"url": url, "api_key": api_key, "timeout": 5.0},
                    )
                    self.vector_store.client.get_collections()
                    connected = True
                    break
                except Exception as exc:
                    last_exc = exc
                    if attempt == 0:
                        _time.sleep(0.2)

            if not connected:
                if path:
                    self.vector_store = QdrantVectorStore.construct_instance(
                        embedding=embeddings,
                        collection_name=collection_name,
                        client_options={"path": path},
                    )
                else:
                    raise RuntimeError(
                        f"Configured Qdrant URL '{url}' is unreachable: {last_exc}"
                    ) from last_exc

        # Local persistent Qdrant
        elif path:
            self.vector_store = QdrantVectorStore.construct_instance(
                embedding=embeddings,
                collection_name=collection_name,
                client_options={"path": path},
            )

        else:
            raise ValueError(
                "Provide either 'url' or 'path'."
            )

    def as_retriever(
        self,
        search_kwargs: dict | None = None,
        metadata_filter: dict | None = None,
    ):
        """
        Return a LangChain retriever.
        Optional metadata_filter applies exact match filtering or permission-aware filtering on document metadata.
        Fails closed (returns empty retriever) when tenant_id is missing/empty in multi-tenant or SF-auth mode.
        """
        from langchain_core.runnables import RunnableLambda
        from src.config import settings

        kwargs = search_kwargs.copy() if search_kwargs else {"k": 4}
        is_multi_tenant = getattr(settings, "deployment_mode", "solo") != "solo"

        if metadata_filter:
            if metadata_filter.get("sf_auth_active"):
                tenant_id = str(metadata_filter.get("tenant_id") or "").strip()
                if not tenant_id:
                    return RunnableLambda(lambda _q: [])

                must_conditions = [
                    models.FieldCondition(
                        key="metadata.tenant_id",
                        match=models.MatchValue(value=tenant_id),
                    )
                ]

                should_conditions = [
                    models.FieldCondition(
                        key="metadata.sf_scope",
                        match=models.MatchValue(value="org"),
                    )
                ]
                sf_role = metadata_filter.get("sf_role")
                if sf_role:
                    should_conditions.append(
                        models.FieldCondition(
                            key="metadata.allowed_roles",
                            match=models.MatchValue(value=sf_role),
                        )
                    )

                must_not_conditions = [
                    models.FieldCondition(
                        key="metadata.sf_scope",
                        match=models.MatchValue(value="none"),
                    )
                ]

                kwargs["filter"] = models.Filter(
                    must=must_conditions,
                    should=should_conditions,
                    must_not=must_not_conditions,
                )
            else:
                if "tenant_id" in metadata_filter and not str(metadata_filter.get("tenant_id") or "").strip():
                    return RunnableLambda(lambda _q: [])
                if is_multi_tenant and not str(metadata_filter.get("tenant_id") or "").strip():
                    return RunnableLambda(lambda _q: [])

                must_conditions = [
                    models.FieldCondition(
                        key=f"metadata.{key}",
                        match=models.MatchValue(value=value)
                    )
                    for key, value in metadata_filter.items()
                ]
                kwargs["filter"] = models.Filter(must=must_conditions)
        elif is_multi_tenant:
            return RunnableLambda(lambda _q: [])

        return self.vector_store.as_retriever(
            search_kwargs=kwargs
        )

    def as_dynamic_retriever(self, base_search_kwargs: dict | None = None):
        """
        Returns a LangChain Runnable that dynamically applies metadata_filter 
        from the input payload at query time.
        """
        from langchain_core.runnables import RunnableLambda

        def _retrieve(inputs: dict | str):
            if isinstance(inputs, str):
                question = inputs
                metadata_filter = None
                search_kwargs = base_search_kwargs
            else:
                question = inputs.get("question", "")
                metadata_filter = inputs.get("metadata_filter", None)
                search_kwargs = dict(base_search_kwargs) if base_search_kwargs else {}
                if "k" in inputs:
                    search_kwargs["k"] = inputs["k"]
            
            # Delegate to the Qdrant-specific retriever builder
            retriever = self.as_retriever(
                search_kwargs=search_kwargs, 
                metadata_filter=metadata_filter
            )
            return retriever.invoke(question)

        return RunnableLambda(_retrieve)