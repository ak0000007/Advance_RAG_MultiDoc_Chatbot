"""
Dependency Injection — builds heavy objects once at startup.

DIP: routes depend on abstractions (compiled graph), not on
concrete store/LLM/retriever construction details.

SRP: this module's only job is object construction.

OCP: swap providers, add retrievers, change reranker — routes
never change.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from src.llm.provider import create_llm
from src.embeddings.embedding import BGEEmbeddings
from src.vector_stores.qdrant_store import QdrantStore
from src.retrieval.bm25_store import BM25Store
from src.retrieval.hybrid_retriever import HybridRetriever
from src.reranking.reranker import CrossEncoderReranker
from src.rag.chain import build_generation_chain
from src.tools.document_search import build_document_search_tool
from src.tools.salesforce_tools import build_salesforce_opportunities_tool, build_salesforce_update_tool
from src.tools.travel_tools import (
    build_get_booking_tool,
    build_get_travel_packages_tool,
    build_get_payments_tool,
    build_update_booking_tool,
    build_update_travel_package_tool,
    build_update_payment_tool,
)
from src.tools.agentforce_tools import build_agentforce_tools
from src.graph.approval import build_human_approval_node
from src.graph.graph import SYSTEM_PROMPT, build_rag_graph
from src.config import settings


from src.clients.salesforce_client import SalesforceAsyncClient

@lru_cache
def get_salesforce_client() -> SalesforceAsyncClient | None:
    if settings.mock_salesforce:
        from src.clients.mock_salesforce import MockSalesforceAsyncClient
        return MockSalesforceAsyncClient()

    oauth_client_id = settings.sf_oauth_client_id or settings.sf_client_id
    if settings.sf_oauth_enabled and oauth_client_id:
        return SalesforceAsyncClient(
            client_id=oauth_client_id,
            login_url=settings.sf_login_url,
            private_key_path=settings.sf_private_key_path,
            domain=settings.sf_domain,
        )

    if not settings.sf_client_id or not settings.sf_private_key_path:
        return None
        
    return SalesforceAsyncClient(
        client_id=settings.sf_client_id,
        login_url=settings.sf_login_url,
        private_key_path=settings.sf_private_key_path,
        domain=settings.sf_domain
    )

_DEFAULT_CLIENT = object()
_DEFAULT_POOL = object()
_ACCESS_RESOLVER_CACHE: dict[tuple[int, int], Any] = {}


@lru_cache(maxsize=2)
def get_shared_embeddings():
    """Singleton BGEEmbeddings shared across all tenant graphs."""
    return BGEEmbeddings().get_embeddings()


@lru_cache(maxsize=4)
def get_shared_qdrant_store(
    qdrant_url: str | None,
    api_key: str | None,
    local_path: str = "./qdrant_data",
) -> QdrantStore:
    """Singleton QdrantStore shared across all tenant graphs (prevents local lock crashes)."""
    embeddings = get_shared_embeddings()
    if qdrant_url:
        return QdrantStore(
            embeddings=embeddings,
            collection_name="multidoc_rag",
            url=qdrant_url,
            api_key=api_key,
        )
    return QdrantStore(
        embeddings=embeddings,
        collection_name="multidoc_rag",
        path=local_path,
    )


@lru_cache(maxsize=4)
def get_shared_bm25_store(bm25_store_path: str) -> BM25Store:
    """Singleton BM25Store shared across all tenant graphs."""
    bm25_path = Path(bm25_store_path)
    if bm25_path.exists():
        try:
            return BM25Store.load(bm25_path)
        except ValueError as exc:
            import logging
            logging.getLogger(__name__).warning("Failed to load BM25Store from %s: %s", bm25_path, exc)
            return BM25Store()
    legacy_pkl = bm25_path.with_suffix(".pkl")
    if legacy_pkl.exists():
        import logging
        logging.getLogger(__name__).warning(
            "Legacy pickle BM25 index found at '%s' while JSON index '%s' is missing. "
            "Pickle loading is disabled; re-run 'python ingest.py' to generate JSON index.",
            legacy_pkl,
            bm25_path,
        )
    return BM25Store()


@lru_cache(maxsize=2)
def get_shared_reranker(model_name: str) -> CrossEncoderReranker:
    """Singleton CrossEncoderReranker shared across all tenant graphs."""
    return CrossEncoderReranker(model_name=model_name)


def get_shared_access_resolver(sf_client: Any, cache_ttl_seconds: int):
    """Return a singleton AccessResolver per Salesforce client instance."""
    if not sf_client:
        return None
    key = (id(sf_client), int(cache_ttl_seconds))
    resolver = _ACCESS_RESOLVER_CACHE.get(key)
    if resolver is None:
        from src.security.sf_access import AccessResolver
        resolver = AccessResolver(
            salesforce_client=sf_client,
            cache_ttl_seconds=cache_ttl_seconds,
        )
        _ACCESS_RESOLVER_CACHE[key] = resolver
    return resolver


def _build_llm(cred: Any, structured_output: type | None = None) -> BaseChatModel:
    """Construct an LLM instance from a CredentialRef."""
    api_key_val = cred.api_key.get_secret_value() if getattr(cred, "api_key", None) else None
    fb_api_key_val = cred.fallback_api_key.get_secret_value() if getattr(cred, "fallback_api_key", None) else None

    return create_llm(
        provider=cred.provider,
        model=cred.model,
        api_key=api_key_val,
        fallback_provider=cred.fallback_provider,
        fallback_api_key=fb_api_key_val,
        temperature=0.0,
        max_tokens=2048,
        structured_output=structured_output,
    )


def _prepare_core_dependencies(
    sf_client=_DEFAULT_CLIENT,
    pool=_DEFAULT_POOL,
    checkpointer=None,
    llm: BaseChatModel | None = None,
    credential: Any = None,
):
    """Internal helper to construct shared LLM, RAG tools, and checkpointer."""
    from src.rag.grading import ChunkGrade, RetrievalGrade, build_chunk_grader, build_retrieval_grader
    from src.rag.rewriter import build_corrective_rewriter

    if hasattr(pool, "get_tuple") or hasattr(pool, "put"):
        checkpointer = pool
        pool = _DEFAULT_POOL

    if credential is None:
        from src.llm.credentials import resolve_credential, MissingCredentialError
        try:
            credential = resolve_credential("default", None)
        except MissingCredentialError:
            if settings.deployment_mode == "hosted_byok" or not settings.operator_fallback_allowed:
                if llm is None:
                    raise
            credential = None
        except Exception:
            credential = None

    if llm is None:
        if credential is not None:
            llm = _build_llm(credential)
        else:
            fallback = "openai" if settings.openai_api_key else None
            llm = create_llm(
                provider=settings.llm_provider or "google",
                fallback_provider=fallback,
                temperature=0.0,
                max_tokens=2048,
            )

    if credential is not None:
        retrieval_grader_llm = _build_llm(credential, structured_output=ChunkGrade)
    else:
        fallback = "openai" if settings.openai_api_key else None
        retrieval_grader_llm = create_llm(
            provider=settings.llm_provider or "google",
            fallback_provider=fallback,
            temperature=0.0,
            max_tokens=2048,
            structured_output=ChunkGrade,
        )

    api_key_val = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
    qdrant_store = get_shared_qdrant_store(
        settings.qdrant_url,
        api_key_val,
        "./qdrant_data",
    )
    bm25_store = get_shared_bm25_store(settings.bm25_store_path)

    hybrid = HybridRetriever(
        retrievers=[
            qdrant_store.as_dynamic_retriever(base_search_kwargs={"k": 20}),
            bm25_store.as_dynamic_retriever(base_search_kwargs={"k": 20}),
        ],
        final_k=20,
    )

    reranker = None
    if settings.use_reranker:
        reranker = get_shared_reranker(settings.reranker_model_name)
        retriever = reranker.wrap_retriever(
            hybrid.as_dynamic_retriever(),
            top_k=5,
        )
    else:
        retriever = hybrid.as_dynamic_retriever()

    grader_chain = build_chunk_grader(retrieval_grader_llm)
    rewriter_chain = build_corrective_rewriter(llm)

    if sf_client is _DEFAULT_CLIENT:
        sf_client = get_salesforce_client()

    access_resolver = get_shared_access_resolver(
        sf_client,
        settings.sf_access_cache_ttl_seconds,
    )

    base_retriever = hybrid.as_dynamic_retriever()

    qdrant_tool = build_document_search_tool(
        retriever=retriever,
        grader_llm=grader_chain,
        rewriter_chain=rewriter_chain,
        max_attempts=settings.max_retrieval_attempts,
        irrelevance_threshold=settings.crag_retry_irrelevance_threshold,
        access_resolver=access_resolver,
        reranker=reranker,
        base_retriever=base_retriever,
        k=5,
        overfetch_factor=settings.sf_access_overfetch_factor,
    )

    if pool is _DEFAULT_POOL:
        if settings.postgres_url:
            try:
                from src.graph.memory import get_postgres_pool
                pool = get_postgres_pool(settings.postgres_url)
            except Exception:
                pool = None
        else:
            pool = None

    if checkpointer is None:
        try:
            from src.graph.memory import get_checkpointer
            checkpointer = get_checkpointer(settings.postgres_url)
        except Exception:
            from langgraph.checkpoint.memory import MemorySaver
            checkpointer = MemorySaver()

    return llm, qdrant_tool, sf_client, pool, checkpointer


def build_graph_with_client(
    sf_client=_DEFAULT_CLIENT,
    checkpointer=None,
    pool=_DEFAULT_POOL,
    force_single_agent: bool = False,
    credential: Any = None,
):
    """
    Build and return compiled LangGraph with injected or default Salesforce client.
    Reuses all construction logic so production and evals share a single code path.
    """
    if not force_single_agent and settings.use_multi_agent_architecture:
        return build_multi_agent_graph(
            sf_client=sf_client,
            pool=pool,
            checkpointer=checkpointer,
            credential=credential,
        )

    llm, qdrant_tool, sf_client, pool, checkpointer = _prepare_core_dependencies(
        sf_client=sf_client,
        pool=pool,
        checkpointer=checkpointer,
        credential=credential,
    )

    tools = [qdrant_tool]
    human_approval_node = None

    if sf_client:
        tools.append(build_salesforce_opportunities_tool(sf_client))
        tools.append(build_get_booking_tool(sf_client))
        tools.append(build_get_travel_packages_tool(sf_client))
        tools.append(build_get_payments_tool(sf_client))

        if settings.writes_enabled:
            tools.append(
                build_salesforce_update_tool(
                    sf_client,
                    max_writes_per_session=settings.max_writes_per_session,
                )
            )
            tools.append(build_update_booking_tool(sf_client, settings.max_writes_per_session))
            tools.append(build_update_travel_package_tool(sf_client, settings.max_writes_per_session))
            tools.append(build_update_payment_tool(sf_client, settings.max_writes_per_session))
            human_approval_node = build_human_approval_node(
                sf_client,
                pool=pool,
                max_writes_per_session=settings.max_writes_per_session,
            )

        if settings.sf_invocable_actions_enabled:
            tools.extend(
                build_agentforce_tools(
                    sf_client,
                    max_writes_per_session=settings.max_writes_per_session,
                    include_writes=settings.writes_enabled,
                )
            )
            if settings.writes_enabled and human_approval_node is None:
                human_approval_node = build_human_approval_node(
                    sf_client,
                    pool=pool,
                    max_writes_per_session=settings.max_writes_per_session,
                )

    effective_prompt = SYSTEM_PROMPT
    if sf_client and settings.sf_invocable_actions_enabled:
        from src.graph.prompts import INVOCABLE_ACTIONS_PROMPT_ADDENDUM
        effective_prompt = SYSTEM_PROMPT + INVOCABLE_ACTIONS_PROMPT_ADDENDUM

    graph = build_rag_graph(
        llm=llm,
        tools=tools,
        checkpointer=checkpointer,
        human_approval_node=human_approval_node,
        system_prompt=effective_prompt,
    )

    return graph


def build_multi_agent_graph(
    sf_client=_DEFAULT_CLIENT,
    pool=_DEFAULT_POOL,
    checkpointer=None,
    credential: Any = None,
    **kwargs,
):
    """
    Build and return compiled multi-agent orchestrator workflow with three domain specialists:
      - crm_agent: search_salesforce_opportunities, update_salesforce_opportunity_status
      - travel_agent: get_booking, update_booking, get_travel_packages, update_travel_package, get_payments, update_payment
      - docs_agent: search_documents (no write tools, no approval node)
    """
    from src.graph.prompts import (
        CRM_SYSTEM_PROMPT,
        TRAVEL_SYSTEM_PROMPT,
        DOCS_SYSTEM_PROMPT,
        INVOCABLE_ACTIONS_PROMPT_ADDENDUM,
    )
    from src.graph.orchestrator import build_orchestrator_graph

    # Handle if checkpointer was passed as 2nd positional argument
    if hasattr(pool, "get_tuple") or hasattr(pool, "put"):
        checkpointer = pool
        pool = _DEFAULT_POOL

    llm, qdrant_tool, sf_client, pool, checkpointer = _prepare_core_dependencies(
        sf_client=sf_client,
        pool=pool,
        checkpointer=checkpointer,
        credential=credential,
    )

    # 1. CRM Specialist Tools
    crm_tools = []
    crm_approval_node = None
    if sf_client:
        crm_tools.append(build_salesforce_opportunities_tool(sf_client))
        if settings.writes_enabled:
            crm_tools.append(
                build_salesforce_update_tool(
                    sf_client,
                    max_writes_per_session=settings.max_writes_per_session,
                )
            )
            crm_approval_node = build_human_approval_node(
                sf_client,
                pool=pool,
                max_writes_per_session=settings.max_writes_per_session,
            )

    # 2. Travel Specialist Tools
    travel_tools = []
    travel_approval_node = None
    if sf_client:
        travel_tools.append(build_get_booking_tool(sf_client))
        travel_tools.append(build_get_travel_packages_tool(sf_client))
        travel_tools.append(build_get_payments_tool(sf_client))
        if settings.writes_enabled:
            travel_tools.append(build_update_booking_tool(sf_client, settings.max_writes_per_session))
            travel_tools.append(build_update_travel_package_tool(sf_client, settings.max_writes_per_session))
            travel_tools.append(build_update_payment_tool(sf_client, settings.max_writes_per_session))
            travel_approval_node = build_human_approval_node(
                sf_client,
                pool=pool,
                max_writes_per_session=settings.max_writes_per_session,
            )

        if settings.sf_invocable_actions_enabled:
            travel_tools.extend(
                build_agentforce_tools(
                    sf_client,
                    max_writes_per_session=settings.max_writes_per_session,
                    domains=("discover", "flights_stays", "booking_ops", "my_trip", "cancel_refund", "support"),
                    include_writes=settings.writes_enabled,
                )
            )
            if settings.writes_enabled and travel_approval_node is None:
                travel_approval_node = build_human_approval_node(
                    sf_client,
                    pool=pool,
                    max_writes_per_session=settings.max_writes_per_session,
                )

    # 3. Docs Specialist Tools
    docs_tools = [qdrant_tool]

    # 4. Combined Multi-Domain Specialist (prevents dropping secondary domain on 'multi')
    multi_tools = docs_tools + crm_tools + travel_tools
    multi_approval_node = (
        build_human_approval_node(
            sf_client,
            pool=pool,
            max_writes_per_session=settings.max_writes_per_session,
        )
        if (sf_client and settings.writes_enabled)
        else None
    )

    # Build the 3 specialist subgraphs + combined multi-domain graph using build_rag_graph
    crm_graph = build_rag_graph(
        llm=llm,
        tools=crm_tools,
        checkpointer=checkpointer,
        human_approval_node=crm_approval_node,
        system_prompt=CRM_SYSTEM_PROMPT,
    )

    effective_travel_prompt = (
        TRAVEL_SYSTEM_PROMPT + INVOCABLE_ACTIONS_PROMPT_ADDENDUM
        if (sf_client and settings.sf_invocable_actions_enabled)
        else TRAVEL_SYSTEM_PROMPT
    )
    effective_multi_prompt = (
        SYSTEM_PROMPT + INVOCABLE_ACTIONS_PROMPT_ADDENDUM
        if (sf_client and settings.sf_invocable_actions_enabled)
        else SYSTEM_PROMPT
    )

    travel_graph = build_rag_graph(
        llm=llm,
        tools=travel_tools,
        checkpointer=checkpointer,
        human_approval_node=travel_approval_node,
        system_prompt=effective_travel_prompt,
    )

    docs_graph = build_rag_graph(
        llm=llm,
        tools=docs_tools,
        checkpointer=checkpointer,
        human_approval_node=None,
        system_prompt=DOCS_SYSTEM_PROMPT,
    )

    multi_graph = build_rag_graph(
        llm=llm,
        tools=multi_tools,
        checkpointer=checkpointer,
        human_approval_node=multi_approval_node,
        system_prompt=effective_multi_prompt,
    )

    return build_orchestrator_graph(
        crm_graph=crm_graph,
        travel_graph=travel_graph,
        docs_graph=docs_graph,
        llm=llm,
        checkpointer=checkpointer,
        multi_graph=multi_graph,
    )


GRAPH_CACHE_MAX_TENANTS = 16


@lru_cache(maxsize=GRAPH_CACHE_MAX_TENANTS)
def get_graph_for_tenant(
    tenant_id: str,
    provider: str,
    model: str | None,
    fingerprint: str,
    api_key_id: str | None = None,
    use_multi_agent: bool = False,
):
    """
    Resolve tenant credential and return cached compiled graph instance.
    Bounded by GRAPH_CACHE_MAX_TENANTS with LRU eviction to prevent memory bloat.
    """
    from src.llm.credentials import resolve_credential
    cred = resolve_credential(tenant_id, api_key_id)
    return build_graph_with_client(
        force_single_agent=not use_multi_agent,
        credential=cred,
    )


def warm_shared_singletons() -> None:
    """
    Warm tenant-agnostic retrieval singletons without constructing an operator LLM.
    Safe to call at startup in hosted_byok mode where global LLM keys are forbidden.
    """
    get_shared_embeddings()
    get_shared_bm25_store(settings.bm25_store_path)
    api_key_val = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
    get_shared_qdrant_store(settings.qdrant_url, api_key_val, "./qdrant_data")
    if settings.use_reranker:
        get_shared_reranker(settings.reranker_model_name)


@lru_cache
def get_compiled_graph():
    """
    Build and return the single-agent compiled LangGraph once.
    Cached — subsequent calls return the same instance.
    """
    return build_graph_with_client(force_single_agent=True)


@lru_cache
def get_compiled_multi_agent_graph():
    """
    Build and return the multi-agent orchestrator LangGraph once.
    Cached — subsequent calls return the same instance.
    """
    return build_multi_agent_graph()


def get_active_graph():
    """
    Return active graph according to settings.use_multi_agent_architecture.
    Provides dependency injection for FastAPI routes.
    """
    if settings.use_multi_agent_architecture:
        return get_compiled_multi_agent_graph()
    return get_compiled_graph()


def get_db_pool():
    """
    Return the shared PostgreSQL connection pool singleton.
    Uses settings.postgres_url.
    Catches only ImportError (missing driver); other exceptions propagate to caller.
    """
    if not settings.postgres_url:
        return None
    try:
        from src.graph.memory import get_postgres_pool
        return get_postgres_pool(settings.postgres_url)
    except ImportError as exc:
        import logging
        logging.getLogger(__name__).error("get_db_pool: driver not installed: %s", exc)
        return None


