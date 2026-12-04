"""
LangChain tools backed by the Salesforce Async Client.
SOLID: Receives the client via dependency injection.
"""

import json
import re
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig

from src.clients.salesforce_client import extract_delegated_sf_kwargs
from src.tools.travel_tools import _sanitize_field
from src.write_guards import single_record_guard, bulk_intent_guard, session_write_cap


def build_salesforce_opportunities_tool(salesforce_client):
    """
    Create a LangChain Tool backed by the injected Salesforce client.
    """

    @tool
    async def search_salesforce_opportunities(search: str, config: RunnableConfig) -> str:
        """
        Search Salesforce Opportunities (deals/pipeline).

        Call with search="" to list the most recent deals.
        Call with a company or deal name to filter results.
        If multiple results are returned and the user wants to update one,
        present the list and ask which specific record to proceed with.

        Args:
            search: Company or deal name to filter by (e.g. 'Acme'). Leave blank for recent deals.
        """
        sf_username = config.get("configurable", {}).get("sf_username")

        if not sf_username:
            return "System Error: Missing sf_username in configuration. Cannot execute action on behalf of user."

        try:
            delegated = extract_delegated_sf_kwargs(config)
            response = await salesforce_client.get_opportunities(
                username=sf_username,
                search=search if search else None,
                **delegated,
            )

            if not response.get("success"):
                return f"Salesforce Error: {response.get('errorMessage')}"

            data = response.get("data", [])
            if not data:
                return f"No opportunities found in Salesforce for '{search}'."

            results = []
            for item in data:
                fields = []
                if item.get("id"):        fields.append(f"ID: {_sanitize_field(item['id'], 32)}")
                # Sanitize name: handle None, strip control chars, redact PII, escape XML fences & cap length
                safe_name = _sanitize_field(item.get("name") or "", 120)
                if safe_name:             fields.append(f"Name: {safe_name}")
                if item.get("stageName"): fields.append(f"Stage: {_sanitize_field(item['stageName'], 80)}")
                if item.get("amount") is not None: fields.append(f"Amount: ${_sanitize_field(item['amount'], 32)}")
                if item.get("closeDate"): fields.append(f"Close Date: {_sanitize_field(item['closeDate'], 40)}")
                results.append(" | ".join(fields))

            header = f"Found {len(results)} opportunity(ies)."
            if len(results) > 1:
                header += (
                    " Multiple matches found — if the user wants to update one, "
                    "ask them to confirm which specific opportunity before proceeding."
                )
            return header + "\n<crm_records>\n" + "\n".join(results) + "\n</crm_records>"

        except Exception as e:
            return f"Failed to execute Salesforce query: {str(e)}"

    return search_salesforce_opportunities


def build_salesforce_update_tool(salesforce_client, max_writes_per_session: int = 5):
    """
    Create a LangChain Tool that initiates a Salesforce Opportunity status update.

    Hard caps enforced (in order, before any approval flow):
      1. single_record_guard  — exactly ONE Salesforce ID, no lists or wildcards.
      2. bulk_intent_guard    — rejects bulk phrasing in arguments.
      3. session_write_cap    — rejects if per-session write limit is already reached.

    Does NOT write to Salesforce directly.
    Returns a structured approval-request payload that the human_approval graph node
    intercepts to call interrupt() — freezing the graph until the user responds.

    SRP: This tool only validates input and signals intent.
    The human_approval node owns the interrupt/resume/execute lifecycle.
    """

    @tool
    async def update_salesforce_opportunity_status(
        opportunity_id: str, new_status: str, config: RunnableConfig,
        opportunity_name: str = "",
    ) -> str:
        """
        Request a Salesforce Opportunity stage update for exactly ONE opportunity.
        The system will pause and ask the user to approve before any data is written.

        PRE-CONDITION: Call search_salesforce_opportunities first to resolve the ID —
        unless the user's message already contains a valid-looking Salesforce ID (15 or 18 alphanumeric characters),
        in which case use it directly without this lookup. Never guess or fabricate an ID.
        If multiple opportunities matched, confirm which one with the user before calling this.

        This tool ONLY accepts a single Salesforce Opportunity ID.
        Bulk operations (e.g. "close all deals") are explicitly refused.

        Args:
            opportunity_id: Single 18-character Salesforce Opportunity ID.
            new_status: New stage name (e.g. 'Closed Won', 'Negotiation/Review').
            opportunity_name: Human-readable name of the opportunity (from search results). Optional but preferred.
        """
        sf_username = config.get("configurable", {}).get("sf_username")
        write_count: int = config.get("configurable", {}).get("write_count", 0)
        raw_user_message: str | None = config.get("configurable", {}).get("raw_user_message")

        if not sf_username:
            return "System Error: Missing sf_username in configuration. Cannot execute on behalf of user."

        # ── Hard cap 1: exactly one record ───────────────────────────────────
        if err := single_record_guard(opportunity_id):
            return err

        # ── Hard cap 2: no bulk intent in arguments or user prompt ───────────
        combined_fields = " ".join(filter(None, [new_status, opportunity_name]))
        if err := bulk_intent_guard(combined_fields, raw_user_message=raw_user_message, object_label="opportunity"):
            return err

        # ── Hard cap 3: session write ceiling ────────────────────────────────
        if err := session_write_cap(write_count, max_writes_per_session):
            return err

        # Use human-readable name for display; fall back to ID if not provided.
        display_name = opportunity_name.strip() if opportunity_name.strip() else opportunity_id

        # Return structured payload. The human_approval graph node reads this,
        # calls interrupt(), and executes the real update only on Approve.
        return json.dumps({
            "__requires_approval__": True,
            "sf_username": sf_username,
            "opportunity_id": opportunity_id,
            "opportunity_name": display_name,
            "new_status": new_status,
            "message": f"Change '{display_name}' stage to '{new_status}'?",
        })

    return update_salesforce_opportunity_status
