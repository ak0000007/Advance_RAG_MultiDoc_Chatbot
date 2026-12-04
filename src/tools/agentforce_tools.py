"""
LangChain tool factory for Direct Salesforce Invocable Actions (Apex @InvocableMethod + Flows).

Read tools  -> call SalesforceAsyncClient.invoke_salesforce_action() directly (1x cost, no Agentforce)
               with PII redaction and <crm_records> XML fencing.
Write tools -> pass session_write_cap -> bulk_intent_guard -> single_record_guard/single_reference_guard
               and emit __requires_approval__ JSON for LangGraph human_approval_node.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Optional

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool

from src.clients.salesforce_client import extract_delegated_sf_kwargs
from src.config import settings
from src.security.pii import scrub_data
from src.tools.agentforce_registry import (
    SALESFORCE_INVOCABLE_REGISTRY,
    SalesforceInvocableSpec,
)
from src.write_guards import (
    bulk_intent_guard,
    session_write_cap,
    single_record_guard,
    single_reference_guard,
)


def _fence_crm_output(message: str, data: Any) -> str:
    """Redact PII, escape XML delimiters, and fence external Salesforce payloads (AGENTS.md Rule 6)."""
    safe_msg = scrub_data(message or "", mode="redact")[0]
    safe_data = scrub_data(data, mode="redact")[0] if data is not None else None
    serialized = json.dumps({"message": safe_msg, "data": safe_data}, default=str, ensure_ascii=False)
    serialized = serialized.replace("<", "&lt;").replace(">", "&gt;")[:6000]
    return f"<crm_records>\n{serialized}\n</crm_records>"


def _build_single_tool(
    spec: SalesforceInvocableSpec,
    salesforce_client: Any,
    max_writes_per_session: int,
) -> StructuredTool:
    async def _run(config: RunnableConfig, **kwargs: Any) -> str:
        cfg = (config or {}).get("configurable", {})
        sf_username = cfg.get("sf_username")
        if not sf_username:
            return "System Error: Missing sf_username in configuration."

        action_inputs = {k: v for k, v in kwargs.items() if v is not None and v != ""}

        # Server-side Contact scoping (never accepted from LLM arguments)
        sf_contact_id = cfg.get("sf_contact_id")
        if spec.requires_contact_scope and sf_contact_id:
            action_inputs["verifiedContactId"] = sf_contact_id

        # ── READ PATH: execute direct Apex/Flow call immediately ────────────
        if spec.mode == "read":
            timeout = settings.sf_invocable_callout_timeout_seconds if spec.has_callout else None
            try:
                delegated = extract_delegated_sf_kwargs(config)
                resp = await salesforce_client.invoke_salesforce_action(
                    username=sf_username,
                    action_name=spec.action_name,
                    action_kind=spec.action_kind,
                    inputs=action_inputs,
                    api_version=settings.sf_api_version,
                    timeout_seconds=timeout,
                    **delegated,
                )
            except Exception as exc:
                return f"Failed to execute Salesforce action '{spec.action_name}': {exc}"

            if not resp.get("isSuccess"):
                return f"Salesforce Error ({spec.action_name}): {resp.get('message')}"

            payload_data = resp.get("data")
            if payload_data is None and resp.get("rawOutput"):
                payload_data = resp.get("rawOutput")
            return _fence_crm_output(resp.get("message", ""), payload_data)

        # ── WRITE PATH: run write guards, then propose HITL interrupt ───────
        write_count: int = cfg.get("write_count", 0)
        raw_user_message: Optional[str] = cfg.get("raw_user_message")

        if err := session_write_cap(write_count, max_writes_per_session):
            return err

        if spec.strict_sf_id_field:
            target_id = str(action_inputs.get(spec.strict_sf_id_field, ""))
            if err := single_record_guard(target_id, expected_prefix=None):
                return err
            record_ref = target_id
        elif spec.record_ref_field:
            target_ref = str(action_inputs.get(spec.record_ref_field, ""))
            if err := single_reference_guard(target_ref, label=spec.object_label):
                return err
            record_ref = target_ref
        else:
            record_ref = spec.action_name

        combined = " ".join(str(v) for v in action_inputs.values() if isinstance(v, str))
        if combined or raw_user_message:
            if err := bulk_intent_guard(
                combined,
                raw_user_message=raw_user_message,
                object_label=spec.object_label,
            ):
                return err

        summary = ", ".join(
            f"{k}='{v}'" for k, v in action_inputs.items() if k != "verifiedContactId"
        )
        return json.dumps({
            "__requires_approval__": True,
            "action_type": "sf_invocable_action",
            "action_name": spec.action_name,
            "action_kind": spec.action_kind,
            "confirm_param": spec.confirm_param,
            "supports_idempotency_key": spec.supports_idempotency_key,
            "has_callout": spec.has_callout,
            "requires_contact_scope": spec.requires_contact_scope,
            "sf_username": sf_username,
            "record_id": record_ref,
            "record_name": record_ref,
            "update_fields": action_inputs,
            "message": f"Execute Salesforce {spec.action_kind} '{spec.action_name}' ({summary})?",
        })

    return StructuredTool.from_function(
        coroutine=_run,
        name=spec.tool_name,
        description=spec.description,
        args_schema=spec.args_schema,
    )


def build_agentforce_tools(
    salesforce_client: Any,
    max_writes_per_session: int = 5,
    domains: Optional[Iterable[str]] = None,
    include_writes: bool = True,
) -> list[StructuredTool]:
    """
    Build LangChain StructuredTools for allowlisted Salesforce Invocable Actions
    (Apex @InvocableMethod + Autolaunched Flows).
    """
    domain_set = set(domains) if domains is not None else None
    tools: list[StructuredTool] = []
    for spec in SALESFORCE_INVOCABLE_REGISTRY:
        if domain_set is not None and spec.domain not in domain_set:
            continue
        if spec.mode == "write" and not include_writes:
            continue
        tools.append(_build_single_tool(spec, salesforce_client, max_writes_per_session))
    return tools


async def verify_agentforce_schemas(
    salesforce_client: Any,
    username: str,
    api_version: Optional[str] = None,
) -> list[str]:
    """
    Optional startup schema-drift check comparing local Pydantic input keys against live
    Salesforce Invocable Action describe metadata.
    """
    ver = api_version or settings.sf_api_version
    warnings: list[str] = []
    for spec in SALESFORCE_INVOCABLE_REGISTRY:
        meta = await salesforce_client.describe_invocable_action(
            username,
            spec.action_name,
            action_kind=spec.action_kind,
            api_version=ver,
        )
        sf_inputs = {inp["name"] for inp in (meta.get("inputs") or []) if isinstance(inp, dict) and "name" in inp}
        local_inputs = set(spec.args_schema.model_fields.keys())
        missing = sorted(local_inputs - sf_inputs)
        if missing:
            warnings.append(f"{spec.action_name}: local fields {missing} not found in Salesforce metadata")
    return warnings
