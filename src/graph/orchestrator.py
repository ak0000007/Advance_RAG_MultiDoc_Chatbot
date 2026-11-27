"""
Orchestrator graph for multi-agent routing.

Classifies incoming user intent into one of three specialist domains:
  - 'crm': Salesforce Opportunities & Deal pipeline
  - 'travel': Bookings, Travel Packages, and Payments
  - 'docs': Internal knowledge base & policy documents
  - 'multi': Requests spanning multiple domains (resolved via priority: crm > travel > docs)
"""

import json
import logging
import re
from typing import Literal
from pydantic import BaseModel, Field
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, START, END

from src.graph.state import RAGState
from src.llm.provider import is_rate_limit_error

logger = logging.getLogger(__name__)

_CRM_KEYWORDS_RE = re.compile(
    r"\b(deal|deals|opportunity|opportunities|pipeline|stage|acme|stark)\b",
    re.IGNORECASE,
)
_TRAVEL_KEYWORDS_RE = re.compile(
    r"\b(booking|bookings|book|package|packages|payment|payments|traveler|travelers|vacation|trip|destination|itinerary|itineraries)\b|bk-\w+|pay-\w+",
    re.IGNORECASE,
)
_DOCS_KEYWORDS_RE = re.compile(
    r"\b(policy|policies|handbook|guideline|guidelines|insurance|reimbursement|reimbursements|document|documents|faq|faqs)\b",
    re.IGNORECASE,
)


class IntentClassification(BaseModel):
    """Structured result produced by the intent classification router."""

    domain: Literal["crm", "travel", "docs", "multi"] = Field(
        description=(
            "The classified domain for routing: "
            "'crm' for Salesforce opportunities/deals/sales pipeline; "
            "'travel' for bookings, travel packages, payments, itineraries, or reservations; "
            "'docs' for company policies, employee handbook, reimbursement guidelines, FAQs, or documentation; "
            "'multi' if the message genuinely spans more than one domain (e.g. both a booking and travel policy inquiry)."
        )
    )
    reason: str = Field(
        default="",
        description="Brief justification for the domain decision."
    )


def resolve_multi_priority(user_text: str) -> Literal["crm", "travel", "docs"]:
    """
    Resolve multi-domain intent to the highest-priority domain.

    Documented scope control: True concurrent execution across multiple subgraphs
    is deferred to future work. In this version, conflicts are resolved using the
    priority hierarchy: crm > travel > docs.
    """
    has_crm = bool(_CRM_KEYWORDS_RE.search(user_text))
    has_travel = bool(_TRAVEL_KEYWORDS_RE.search(user_text))
    has_docs = bool(_DOCS_KEYWORDS_RE.search(user_text))

    if has_crm:
        return "crm"
    if has_travel:
        return "travel"
    if has_docs:
        return "docs"
    # Fallback to top priority
    return "crm"


def build_intent_classifier(llm):
    """Build the intent classification chain with structured output."""
    parser = PydanticOutputParser(pydantic_object=IntentClassification)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """You are an intent classification router for an enterprise travel and CRM system.
Analyze the user's message and categorize it into exactly one of these domains:
- 'crm': Salesforce sales pipeline, deals, opportunities, stages (e.g. Acme deal, Closed Won, opportunity updates).
- 'travel': Travel bookings (BK-xxxxxx), travel packages, destinations/prices, payment transactions (PAY-xxxxxx), receipts, reservation updates.
- 'docs': Internal company travel policies, employee handbook, reimbursement guidelines, insurance coverage, FAQs, documentation.
- 'multi': If the user message genuinely spans more than one of the above domains (e.g. both a booking and a travel policy inquiry).

If the message is general chit-chat (greetings, 'what can you do', jokes) or general inquiries, classify as 'travel'.

{format_instructions}""",
        ),
        (
            "human",
            """User message:

{question}

Classify the domain of this message.""",
        ),
    ]).partial(format_instructions=parser.get_format_instructions())

    try:
        structured_llm = llm.with_structured_output(IntentClassification)
    except AttributeError:
        structured_llm = llm

    return prompt | structured_llm


def _parse_classifier_result(res, parser: PydanticOutputParser) -> str:
    """Parse structured IntentClassification or raw AIMessage content safely without substring leaks."""
    if isinstance(res, IntentClassification):
        return res.domain
    if isinstance(res, dict) and "domain" in res:
        return str(res["domain"])
    if hasattr(res, "domain") and getattr(res, "domain") in ("crm", "travel", "docs", "multi"):
        return str(getattr(res, "domain"))

    raw_content = getattr(res, "content", res)
    if isinstance(raw_content, list):
        raw_content = "".join(
            b.get("text", "") if isinstance(b, dict) else str(b)
            for b in raw_content
        )
    text = str(raw_content or "").strip()
    if not text:
        return "travel"

    try:
        parsed = parser.parse(text)
        return parsed.domain
    except Exception:
        pass

    json_match = re.search(r"\{[\s\S]*\}", text)
    if json_match:
        try:
            obj = json.loads(json_match.group(0))
            if isinstance(obj, dict) and obj.get("domain") in ("crm", "travel", "docs", "multi"):
                return str(obj["domain"])
        except Exception:
            pass

    return "travel"


def _is_non_retryable_auth_or_rate_error(exc: Exception) -> bool:
    """Propagate rate limit (429) and authentication/authorization errors instead of swallowing."""
    if is_rate_limit_error(exc):
        return True
    status_code = getattr(exc, "status_code", None)
    if status_code in (401, 403, 429):
        return True
    name = type(exc).__name__.lower()
    if any(k in name for k in ("authentication", "permission", "unauthorized", "ratelimit", "missingcredential")):
        return True
    msg = str(exc).lower()
    return any(k in msg for k in ("401", "403", "unauthorized", "invalid api key", "api_key"))


def build_orchestrator_graph(
    crm_graph,
    travel_graph,
    docs_graph,
    llm=None,
    checkpointer=None,
    multi_graph=None,
):
    """
    Build and compile the multi-agent orchestrator graph.

    Wires classify_intent as the entry node and routes to whichever compiled
    subgraph was classified, then to END. When `multi_graph` is provided,
    'multi' requests route to the combined-toolset specialist instead of dropping a domain.
    """
    if llm is None:
        from src.llm.provider import create_llm
        from src.config import settings

        fallback = "openai" if settings.openai_api_key else None
        llm = create_llm(
            provider="google",
            fallback_provider=fallback,
            temperature=0.0,
            structured_output=IntentClassification,
        )

    classifier_chain = build_intent_classifier(llm)
    parser = PydanticOutputParser(pydantic_object=IntentClassification)

    async def classify_intent(state: RAGState, config: RunnableConfig = None) -> dict:
        messages = state.get("messages", [])
        latest_human = ""
        recent_turns: list[str] = []
        for m in messages[-8:]:
            mtype = getattr(m, "type", "")
            c = getattr(m, "content", "")
            if isinstance(c, list):
                c = " ".join([b.get("text", "") if isinstance(b, dict) else str(b) for b in c])
            text_val = str(c).strip()
            if not text_val:
                continue
            if mtype in ("human", "user") or isinstance(m, HumanMessage):
                latest_human = text_val
                recent_turns.append(f"User: {text_val[:200]}")
            elif mtype in ("ai", "assistant") or isinstance(m, AIMessage):
                recent_turns.append(f"Assistant: {text_val[:200]}")

        user_question = latest_human or (state.get("question") or "")
        if len(recent_turns) > 1:
            classifier_input = "\n".join(recent_turns[-6:])
        else:
            classifier_input = user_question

        try:
            res = await classifier_chain.ainvoke({"question": classifier_input}, config=config)
            domain = _parse_classifier_result(res, parser)
        except Exception as exc:
            if _is_non_retryable_auth_or_rate_error(exc):
                raise
            logger.warning("Intent classification fallback to 'travel': %s", exc)
            domain = "travel"

        if domain == "multi":
            if multi_graph is not None:
                resolved_domain = "multi"
            else:
                resolved_domain = resolve_multi_priority(user_question)
        else:
            resolved_domain = domain if domain in ("crm", "travel", "docs") else "travel"

        return {"classified_domain": resolved_domain}

    def route_after_classification(
        state: RAGState,
    ) -> Literal["crm_agent", "travel_agent", "docs_agent", "multi_agent"]:
        dom = state.get("classified_domain", "travel")
        if dom == "crm":
            return "crm_agent"
        if dom == "docs":
            return "docs_agent"
        if dom == "multi" and multi_graph is not None:
            return "multi_agent"
        return "travel_agent"

    builder = StateGraph(RAGState)
    builder.add_node("classify_intent", classify_intent)
    builder.add_node("crm_agent", crm_graph)
    builder.add_node("travel_agent", travel_graph)
    builder.add_node("docs_agent", docs_graph)

    edge_map = {
        "crm_agent": "crm_agent",
        "travel_agent": "travel_agent",
        "docs_agent": "docs_agent",
    }
    if multi_graph is not None:
        builder.add_node("multi_agent", multi_graph)
        edge_map["multi_agent"] = "multi_agent"
        builder.add_edge("multi_agent", END)

    builder.add_edge(START, "classify_intent")
    builder.add_conditional_edges(
        "classify_intent",
        route_after_classification,
        edge_map,
    )
    builder.add_edge("crm_agent", END)
    builder.add_edge("travel_agent", END)
    builder.add_edge("docs_agent", END)

    cp = checkpointer or getattr(crm_graph, "checkpointer", None)
    return builder.compile(checkpointer=cp)
