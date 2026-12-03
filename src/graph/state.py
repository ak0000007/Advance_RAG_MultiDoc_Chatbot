"""
State definition for the LangGraph RAG workflow.
"""

from typing import TypedDict, Any, Annotated
from langgraph.graph.message import add_messages


class RAGState(TypedDict, total=False):
    """
    Shared state carried through the LangGraph RAG workflow.
    """

    # -----------------------------------------------------
    # Agent Conversation History
    # -----------------------------------------------------
    messages: Annotated[list[Any], add_messages]

    # -----------------------------------------------------
    # User input
    # -----------------------------------------------------

    question: str

    # Conversation history
    history: list[Any]

    # -----------------------------------------------------
    # Query processing
    # -----------------------------------------------------

    rewritten_query: str

    # -----------------------------------------------------
    # Retrieval
    # -----------------------------------------------------

    documents: list[Any]

    retrieval_attempts: int

    # Citations retrieved during search_documents
    citations: list[dict[str, Any]]

    # -----------------------------------------------------
    # Generation
    # -----------------------------------------------------

    answer: str

    # Write safety: counts approved SF write operations in this session.
    # Incremented by the human_approval node on every successful Approve.
    # Checked by the update tool before initiating any approval flow.
    write_count: int

    # Authenticated user and tenant context: persisted across interrupts and thread turns.
    sf_username: str
    tenant_id: str
    sf_user_id: str
    sf_role: str
    sf_org_id: str
    sf_contact_id: str

    # Immutable thread owner identity (set at thread creation)
    owner_tenant_id: str
    owner_user_id: str

    # Multi-agent architecture: tracks which specialist subgraph handled the turn
    classified_domain: str

    # -----------------------------------------------------
    # Answer evaluation & Verification
    citation_verification: dict[str, Any]

    # -----------------------------------------------------
    # Memory Management
    # Optional rolling summary of prior conversation turns
    summary: str