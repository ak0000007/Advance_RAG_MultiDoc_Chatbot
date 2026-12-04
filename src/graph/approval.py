"""
Human-in-the-loop approval node for Salesforce write operations.

Handles action types dispatched from update tools:
  - opportunity_update  (legacy, default)
  - booking_update
  - travel_package_update
  - payment_update
  - sf_invocable_action (direct Apex @InvocableMethod + Autolaunched Flows)

SRP: Single responsibility — interrupt / resume cycle for SF updates.
DIP: Receives salesforce_client via factory injection.
OCP: New action types → add a branch in _execute_update only.

Idempotency:
  - tool_call_id is stable per LLM decision, unchanged on re-runs.
  - Falls back to SHA-256(thread_id + record_id + action_type).

Write counter:
  - write_count in state incremented ONLY on confirmed successful write.
"""

import hashlib
import json
import logging
from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from src.graph.state import RAGState
from src.audit.log import record_proposed, record_decision, record_outcome
from src.security.pii import scrub_data

logger = logging.getLogger(__name__)

_NO_UPDATE: dict = {}


def _build_idempotency_key(
    tool_call_id: str | None,
    thread_id: str | None,
    record_id: str,
    action_suffix: str,
    msg_id: str | None = None,
    update_fields: dict | None = None,
) -> str:
    if tool_call_id:
        return f"{thread_id}:{tool_call_id}" if thread_id else tool_call_id
    fields_hash = hashlib.sha256(
        json.dumps(update_fields or {}, sort_keys=True, default=str).encode()
    ).hexdigest()[:16]
    raw = f"{thread_id or ''}:{record_id}:{action_suffix}:{msg_id or ''}:{fields_hash}"
    return hashlib.sha256(raw.encode()).hexdigest()


def build_human_approval_node(salesforce_client, pool=None, max_writes_per_session: int | None = None):
    """
    Factory: returns an async graph node with salesforce_client closed over.
    Handles all action types that carry __requires_approval__ in their payload.
    """

    async def _execute_update(
        action_type: str,
        approval_data: dict,
        idempotency_key: str,
        exec_username: str,
        exec_contact_id: str | None = None,
        delegated_kwargs: dict | None = None,
    ) -> dict:
        """Call the correct client method based on action_type using verified caller identity."""
        if not exec_username:
            return {
                "isSuccess": False,
                "statusCode": 401,
                "message": "Missing authenticated Salesforce username for execution.",
            }
        username = exec_username
        action_type = action_type or "opportunity_update"
        extra_sf = delegated_kwargs or {}

        if action_type == "opportunity_update":
            return await salesforce_client.update_opportunity_status(
                username=username,
                opportunity_id=approval_data["opportunity_id"],
                new_status=approval_data["new_status"],
                idempotency_key=idempotency_key,
                **extra_sf,
            )
        elif action_type == "booking_update":
            return await salesforce_client.update_booking(
                username=username,
                booking_id=approval_data["record_id"],
                update_fields=approval_data.get("update_fields", {}),
                idempotency_key=idempotency_key,
                **extra_sf,
            )
        elif action_type == "travel_package_update":
            return await salesforce_client.update_travel_package(
                username=username,
                package_id=approval_data["record_id"],
                update_fields=approval_data.get("update_fields", {}),
                idempotency_key=idempotency_key,
                **extra_sf,
            )
        elif action_type == "payment_update":
            return await salesforce_client.update_payment(
                username=username,
                payment_id=approval_data["record_id"],
                update_fields=approval_data.get("update_fields", {}),
                idempotency_key=idempotency_key,
                **extra_sf,
            )
        elif action_type in ("sf_invocable_action", "agentforce_action"):
            payload = dict(approval_data.get("update_fields", {}))

            # Server-side double-confirmation: injected ONLY after human Approve!
            confirm_param = approval_data.get("confirm_param")
            if confirm_param:
                payload[confirm_param] = True

            # Server-side idempotency key for safe retries (e.g. AgentCreateBookingAction)
            if approval_data.get("supports_idempotency_key"):
                payload["idempotencyKey"] = idempotency_key

            # Server-side verified Contact scoping (never spoofable across interrupts).
            # Only for actions whose Apex Request declares verifiedContactId; others reject unknown inputs.
            if exec_contact_id and approval_data.get("requires_contact_scope"):
                payload["verifiedContactId"] = exec_contact_id

            from src.config import settings
            timeout = (
                settings.sf_invocable_callout_timeout_seconds
                if approval_data.get("has_callout")
                else None
            )
            action_name = approval_data.get("action_name") or approval_data.get("apex_action") or ""
            return await salesforce_client.invoke_salesforce_action(
                username=username,
                action_name=action_name,
                action_kind=approval_data.get("action_kind", "apex"),
                inputs=payload,
                api_version=settings.sf_api_version,
                timeout_seconds=timeout,
                **extra_sf,
            )
        else:
            return {"isSuccess": False, "message": f"Unknown action_type: '{action_type}'."}

    async def human_approval_node(state: RAGState, config: RunnableConfig) -> dict:
        """
        1. Scans messages for the pending approval ToolMessage.
        2. Calls interrupt() — graph freezes, returns payload to the frontend.
        3. On resume: executes or aborts the SF update based on human decision.
        4. Replaces the approval-request ToolMessage with the real outcome.
        5. Increments write_count in state on confirmed successful write.
        """
        messages = state.get("messages", [])

        # ── Find the ToolMessage carrying the approval request ──────────────
        approval_msg = None
        approval_data = None
        resolved_call_ids: set[str] = set()
        for msg in reversed(messages):
            if not hasattr(msg, "tool_call_id"):
                break
            try:
                data = json.loads(msg.content)
                if isinstance(data, dict) and data.get("__requires_approval__"):
                    tc_id = getattr(msg, "tool_call_id", None)
                    if tc_id and tc_id in resolved_call_ids:
                        continue
                    approval_msg = msg
                    approval_data = data
                    break
            except (json.JSONDecodeError, TypeError, AttributeError):
                tc_id = getattr(msg, "tool_call_id", None)
                if tc_id:
                    resolved_call_ids.add(tc_id)
                continue

        if approval_msg is None or approval_data is None:
            return _NO_UPDATE

        # Enforce live session_write_cap before interrupting/executing (guards parallel writes)
        from src.config import settings
        from src.write_guards import session_write_cap

        effective_cap = (
            max_writes_per_session
            if max_writes_per_session is not None
            else getattr(settings, "max_writes_per_session", 5)
        )
        live_write_count = state.get("write_count", 0)
        if cap_err := session_write_cap(live_write_count, effective_cap):
            return {
                "messages": [
                    ToolMessage(
                        content=cap_err,
                        tool_call_id=approval_msg.tool_call_id,
                        id=approval_msg.id,
                    )
                ]
            }

        action_type = approval_data.get("action_type") or "opportunity_update"

        # Resolve generic record_id / record_name (new types) or legacy opportunity_id fields
        record_id = approval_data.get("record_id") or approval_data.get("opportunity_id", "")
        record_name = (
            approval_data.get("record_name")
            or approval_data.get("opportunity_name")
            or record_id
        )
        # action_suffix used for fallback idempotency key
        action_suffix = approval_data.get("new_status") or action_type

        # ── Build idempotency key before interrupt() ─────────────────────────
        thread_id: str | None = config.get("configurable", {}).get("thread_id") if config else None
        fallback_fields = approval_data.get("update_fields")
        if fallback_fields is None and approval_data.get("new_status"):
            fallback_fields = {"new_status": approval_data.get("new_status")}
        msg_nonce = getattr(approval_msg, "id", None) or str(len(messages))
        idempotency_key = _build_idempotency_key(
            tool_call_id=getattr(approval_msg, "tool_call_id", None),
            thread_id=thread_id,
            record_id=record_id,
            action_suffix=action_suffix,
            msg_id=msg_nonce,
            update_fields=fallback_fields,
        )

        # ── Audit: record proposed write before interrupt ───────────────────
        if pool is not None:
            try:
                sf_user = (
                    approval_data.get("sf_username")
                    or (config.get("configurable", {}).get("sf_username") if config else None)
                    or state.get("sf_username")
                    or ""
                )
                tenant_id = (
                    (config.get("configurable", {}).get("tenant_id") if config else None)
                    or state.get("owner_tenant_id")
                    or state.get("tenant_id")
                    or "default"
                )
                await record_proposed(
                    pool=pool,
                    thread_id=thread_id or "",
                    sf_username=sf_user,
                    action_type=action_type,
                    record_id=record_id,
                    record_name=record_name,
                    idempotency_key=idempotency_key,
                    # Audit rows are durable (Postgres JSONB): always mask PII even in block mode.
                    proposed_payload=scrub_data(approval_data, mode="redact")[0],
                    status="proposed",
                    tenant_id=str(tenant_id),
                )
            except Exception as exc:
                logger.warning(f"Audit log record_proposed bypassed: {exc}")

        # ── Freeze graph — returns resume value on second execution ─────────
        decision = interrupt({
            "action": "human_approval",
            "message": approval_data.get("message", "Approve this action?"),
            "record_id": record_id,
            "record_name": record_name,
            # Keep legacy keys for existing frontend/clients
            "opportunity_id": approval_data.get("opportunity_id", record_id),
            "opportunity_name": approval_data.get("opportunity_name", record_name),
            "new_status": approval_data.get("new_status", ""),
            "action_type": action_type,
            "idempotency_key": idempotency_key,
            "options": ["Approve", "Reject"],
        })

        # ── Audit: record decision ──────────────────────────────────────────
        decision_status = "approved" if decision == "Approve" else ("rejected" if decision == "Reject" else "aborted")
        approver = (
            (config.get("configurable", {}).get("sf_user_id") if config else None)
            or (config.get("configurable", {}).get("sf_username") if config else None)
            or state.get("owner_user_id")
            or state.get("sf_username")
            or "anonymous"
        )
        if pool is not None:
            try:
                await record_decision(
                    pool=pool,
                    idempotency_key=idempotency_key,
                    decision=str(decision),
                    status=decision_status,
                    approver=str(approver),
                )
            except Exception as exc:
                logger.warning(f"Audit log record_decision bypassed: {exc}")

        # ── Guard: only accept canonical decision values ─────────────────────
        write_success = False
        result: str

        if decision not in ("Approve", "Reject"):
            result = (
                f"Invalid decision '{decision}'. "
                "Must be 'Approve' or 'Reject'. Action aborted."
            )
            try:
                from src.telemetry_metrics import record_write_attempt
                record_write_attempt(action_type=action_type, status="aborted")
            except Exception:
                pass
        elif decision == "Approve":
            # Re-check live write_count right before executing DML
            live_write_count = state.get("write_count", 0)
            if cap_err := session_write_cap(live_write_count, effective_cap):
                result = cap_err
                if pool is not None:
                    try:
                        await record_outcome(
                            pool=pool,
                            idempotency_key=idempotency_key,
                            result={"error": cap_err},
                            status="failed",
                            action_type=action_type,
                        )
                    except Exception as exc:
                        logger.warning(f"Audit log record_outcome bypassed: {exc}")
            else:
                exec_username = (
                    (config.get("configurable", {}).get("sf_username") if config else None)
                    or approval_data.get("sf_username")
                    or state.get("sf_username")
                    or ""
                )
                exec_contact_id = (
                    (config.get("configurable", {}).get("sf_contact_id") if config else None)
                    or state.get("sf_contact_id")
                    or None
                )
                from src.clients.salesforce_client import extract_delegated_sf_kwargs
                delegated_kwargs = extract_delegated_sf_kwargs(config)
                try:
                    response = await _execute_update(
                        action_type,
                        approval_data,
                        idempotency_key,
                        exec_username=str(exec_username),
                        exec_contact_id=str(exec_contact_id) if exec_contact_id else None,
                        delegated_kwargs=delegated_kwargs,
                    )
                    if response.get("isSuccess"):
                        result = f"Success: {response.get('message')}"
                        write_success = True
                        outcome_status = "executed"
                    else:
                        result = (
                            f"Failed: {response.get('message')} "
                            f"(HTTP {response.get('statusCode')})"
                        )
                        outcome_status = "failed"
                    if pool is not None:
                        try:
                            await record_outcome(
                                pool=pool,
                                idempotency_key=idempotency_key,
                                result=scrub_data(response, mode="redact")[0],
                                status=outcome_status,
                                action_type=action_type,
                            )
                        except Exception as exc:
                            logger.warning(f"Audit log record_outcome bypassed: {exc}")
                except Exception as e:
                    result = f"Failed to execute Salesforce update: {str(e)}"
                    if pool is not None:
                        try:
                            await record_outcome(
                                pool=pool,
                                idempotency_key=idempotency_key,
                                result=scrub_data({"error": str(e)}, mode="redact")[0],
                                status="failed",
                                action_type=action_type,
                            )
                        except Exception as exc:
                            logger.warning(f"Audit log record_outcome error bypassed: {exc}")
        else:  # Reject
            result = f"Action aborted: User rejected — '{record_name}'."
            try:
                from src.telemetry_metrics import record_write_attempt
                record_write_attempt(action_type=action_type, status="rejected")
            except Exception:
                pass

        # ── Replace approval-request msg with real outcome ──────────────────
        updated_msg = ToolMessage(
            content=result,
            tool_call_id=approval_msg.tool_call_id,
            id=approval_msg.id,
        )

        update: dict = {"messages": [updated_msg]}
        if write_success:
            update["write_count"] = state.get("write_count", 0) + 1

        return update

    return human_approval_node
