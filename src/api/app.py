"""
FastAPI application — the single wiring point.

This file ONLY connects pieces. It does not contain:
- Business logic  (→ graph/nodes)
- Object construction  (→ dependencies)
- Data shapes  (→ schemas)
- Route handlers  (→ routes)

SOLID summary:
    SRP — each module has one reason to change.
    OCP — add routes via new routers, add deps via new factories.
    LSP — graph is a compiled StateGraph; any LangGraph works.
    ISP — schemas are small, purpose-built.
    DIP — routes depend on get_compiled_graph(), not concrete classes.

To extend:
    New endpoint?  → add router in routes.py (or new file), include here.
    New provider?  → change dependencies.py.
    New schema?    → add to schemas.py.

To minimize:
    Remove a router include line. Nothing else breaks.

Run:
    uvicorn src.api.app:app --reload
"""

from contextlib import asynccontextmanager
import asyncio

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

load_dotenv()

from src.config import settings
from src.telemetry import setup_langsmith
setup_langsmith()

from src.api.routes import router
from src.api.auth_salesforce import auth_router
from src.api.dependencies import get_active_graph, get_compiled_graph


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Validate runtime configuration, eagerly build graph, and initialize shared DB pool + audit tables.
    Cleanly shuts down DB connection pool and Salesforce HTTP connection pool on exit.
    """
    import logging
    app_logger = logging.getLogger(__name__)

    from src.startup_validation import validate_runtime_config
    fatals, warnings = validate_runtime_config(settings)
    for w in warnings:
        app_logger.warning("Startup Configuration Warning: %s", w)

    if fatals:
        if settings.dev_mode and getattr(settings, "environment", "development") != "production":
            for f in fatals:
                app_logger.warning("DEV_MODE: ignoring fatal configuration error: %s", f)
        else:
            msg = "Application startup aborted due to configuration errors:\n  - " + "\n  - ".join(fatals)
            app_logger.error(msg)
            raise RuntimeError(msg)

    from src.api.dependencies import get_db_pool, get_salesforce_client
    from src.audit.log import init_audit_table
    from src.api.rate_limiter import configure as configure_rate_limiter

    pool = get_db_pool()
    if pool is not None:
        try:
            await pool.open()
            await asyncio.wait_for(init_audit_table(pool), timeout=3.0)
        except Exception as exc:
            if settings.dev_mode:
                app_logger.warning("DEV_MODE: PostgreSQL connection or migration timed out/failed (%s). Ensure PostgreSQL is running ('docker compose up -d postgres').", exc)
            else:
                raise

    configure_rate_limiter(
        requests_per_minute=settings.rate_limit_requests_per_minute,
        enabled=settings.rate_limit_enabled,
        backend=settings.rate_limit_backend,
        pool=pool,
        redis_url=settings.rate_limit_redis_url,
    )

    sf_client = get_salesforce_client()

    if settings.deployment_mode == "hosted_byok":
        from src.api.dependencies import warm_shared_singletons
        from src.graph.memory import get_checkpointer
        warm_shared_singletons()
        checkpointer = get_checkpointer(settings.postgres_url)
    elif settings.use_multi_agent_architecture:
        graph = get_active_graph()
        checkpointer = getattr(graph, "checkpointer", None)
    else:
        graph = get_compiled_graph()
        checkpointer = getattr(graph, "checkpointer", None)

    if checkpointer is not None and hasattr(checkpointer, "setup"):
        import inspect
        try:
            if inspect.iscoroutinefunction(checkpointer.setup):
                await asyncio.wait_for(checkpointer.setup(), timeout=3.0)
            else:
                checkpointer.setup()
        except Exception as exc:
            if settings.dev_mode:
                app_logger.warning("DEV_MODE: Checkpointer setup timed out/failed (%s). Ensure PostgreSQL is running.", exc)
            else:
                raise
    yield

    if pool is not None:
        from src.graph.memory import close_postgres_pool
        await close_postgres_pool(settings.postgres_url)

    if sf_client is not None and hasattr(sf_client, "aclose"):
        await sf_client.aclose()

    from src.telemetry import shutdown_telemetry
    shutdown_telemetry()



app = FastAPI(
    title="Advanced RAG Chatbot API",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware for cross-origin frontend support (Debt H9)
# Per W3C CORS spec: allow_credentials MUST NOT be True when allow_origins contains "*"
has_wildcard = "*" in settings.cors_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=not has_wildcard,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.include_router(router)
app.mount("/ui", StaticFiles(directory="src/ui/static", html=True), name="ui")
