"""
PII detection and redaction at trust boundaries.

Why this module exists
----------------------
This is a travel copilot: itineraries, invoices, and booking notes routinely
contain passports, payment cards, emails, and phone numbers. Those strings
leave the process three ways:

1. Into third-party LLM prompts (document chunks, user questions, grader text).
2. Into durable storage (`write_audit_log.proposed_payload` is JSONB in Postgres).
3. Into application logs.

`src/rag/chain.py` and `src/retrieval/citations.py` already strip control
characters and fence untrusted text in XML, but fencing is an injection defense,
not a confidentiality control. This module is the confidentiality control.

Design rules
------------
- Conservative by default: only patterns that are unambiguous enough to act on.
  A bare 10-digit number is NOT treated as a phone number; digits in dates,
  amounts, and Salesforce IDs are never touched.
- Card candidates are only redacted when they pass Luhn, so order IDs and
  timestamps survive.
- Salesforce record IDs (15/18 alphanumeric), `BK-`/`PAY-` business keys, ISO
  dates, and currency amounts are explicitly preserved.
- Modes:
    off    -> passthrough (explicit opt-out)
    redact -> mask matches in place (default)
    block  -> caller must refuse the request (see `scrub_or_block`)
- Identity fields used for accountability (`sf_username` / approver columns in
  the audit table) are deliberately NOT rewritten: audit integrity requires the
  real principal. Only the free-form payload is scrubbed.

Mask tokens are stable strings so downstream code, tests, and log greps can
assert on them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

REDACTION_MODES = ("off", "redact", "block")

MASK_EMAIL = "[REDACTED_EMAIL]"
MASK_PHONE = "[REDACTED_PHONE]"
MASK_PAN = "[REDACTED_PAN]"
MASK_PASSPORT = "[REDACTED_PASSPORT]"
MASK_AADHAAR = "[REDACTED_AADHAAR]"
MASK_SSN = "[REDACTED_SSN]"

# ---------------------------------------------------------------------------
# Detectors
# ---------------------------------------------------------------------------

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")

# Deliberately conservative. A phone number only matches when it carries an
# explicit country prefix, is parenthesised, or sits behind a label. This keeps
# dates (2026-11-01), amounts (11,596), and bare digit IDs untouched.
_PHONE_RE = re.compile(
    r"\+\d{1,3}[\s.\-]?(?:\d[\s.\-]?){6,14}(?!\d)"
    r"|(?<![\w.])\(\d{2,5}\)[ \-.]?\d{3,5}(?:[ \-.]\d{3,5})?"
    r"|(?i:\b(?:phone|mobile|tel|telephone|contact(?:\s*number)?)\b)\s*[:#]?\s*\+?\d[\d\s.\-]{6,14}\d"
)

# Machine-readable passport line (e.g. "P<INDDOE<<JANE...").
_MRZ_RE = re.compile(r"\bP[<A-Z][A-Z0-9<]{15,}")

# Human-labelled passport: "Passport No: A0000000". Requires a digit in the
# value so prose like "Passport Office" is never mistaken for a number.
_LABELED_PASSPORT_RE = re.compile(
    r"(?i)\bpassport(?:\s*(?:no|number|#))?\s*[:#]?\s*(?=[A-Z0-9]*\d)[A-Z][A-Z0-9]{5,8}\b"
)

_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ \-]?){13,19}(?!\d)")

# 4-4-4 digit grouping alone is ambiguous (order numbers look identical), so a
# label is required. This keeps false positives at zero.
_AADHAAR_RE = re.compile(r"(?i)\baadhaar\b\s*[:#]?\s*\d{4}\s\d{4}\s\d{4}(?!\d)")

_SSN_RE = re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)")


def _luhn_valid(digits: str) -> bool:
    """Standard Luhn checksum used to confirm a card-like digit run."""
    total = 0
    reverse = digits[::-1]
    for index, char in enumerate(reverse):
        value = ord(char) - 48
        if index % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def _redact_card_if_valid(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group(0))
    if 13 <= len(digits) <= 19 and _luhn_valid(digits):
        return MASK_PAN
    return match.group(0)


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


class PIIDetectedError(ValueError):
    """Raised in `block` mode when text contains personal data."""

    def __init__(self, findings: dict[str, int], field_name: str = "input") -> None:
        self.findings = dict(findings)
        self.field_name = field_name
        kinds = ", ".join(sorted(self.findings))
        super().__init__(
            f"PII detected in {field_name} ({kinds}). Remove sensitive data and retry."
        )


@dataclass(frozen=True)
class ScrubResult:
    """Outcome of scrubbing one string."""

    text: str
    findings: dict[str, int]
    mode: str

    @property
    def blocked(self) -> bool:
        return self.mode == "block" and bool(self.findings)


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------


def _active_mode(explicit: str | None) -> str:
    if explicit:
        mode = explicit.strip().lower()
    else:
        # Imported lazily: config is a leaf module, this keeps imports acyclic.
        from src.config import settings

        mode = str(getattr(settings, "pii_redaction_mode", "redact")).strip().lower()
    return mode if mode in REDACTION_MODES else "redact"


def _count(findings: dict[str, int], kind: str, count: int) -> None:
    if count:
        findings[kind] = findings.get(kind, 0) + count


def scrub_text(text: str | None, mode: str | None = None) -> ScrubResult:
    """
    Detect and mask personal data in one string.

    In `block` mode the original text is returned unchanged and `blocked` is
    True; the caller is responsible for refusing the request.
    """
    raw = text or ""
    active = _active_mode(mode)
    if active == "off" or not raw:
        return ScrubResult(raw, {}, active)

    findings: dict[str, int] = {}
    scrubbed = raw

    scrubbed, n = _EMAIL_RE.subn(MASK_EMAIL, scrubbed)
    _count(findings, "email", n)

    # Passport MRZ before the human-labelled form: an MRZ line contains no
    # "passport" keyword, and the labelled pattern must not eat a partial MRZ.
    scrubbed, n = _MRZ_RE.subn(MASK_PASSPORT, scrubbed)
    _count(findings, "passport", n)

    scrubbed, n = _LABELED_PASSPORT_RE.subn(MASK_PASSPORT, scrubbed)
    _count(findings, "passport", n)

    # Cards are validated per candidate, so count via a sentinel comparison.
    card_hits = 0

    def _card_sub(match: re.Match[str]) -> str:
        nonlocal card_hits
        replaced = _redact_card_if_valid(match)
        if replaced != match.group(0):
            card_hits += 1
        return replaced

    scrubbed = _CARD_CANDIDATE_RE.sub(_card_sub, scrubbed)
    _count(findings, "pan", card_hits)

    scrubbed, n = _AADHAAR_RE.subn(MASK_AADHAAR, scrubbed)
    _count(findings, "aadhaar", n)

    scrubbed, n = _SSN_RE.subn(MASK_SSN, scrubbed)
    _count(findings, "ssn", n)

    scrubbed, n = _PHONE_RE.subn(MASK_PHONE, scrubbed)
    _count(findings, "phone", n)

    if active == "block":
        return ScrubResult(raw, findings, active)

    return ScrubResult(scrubbed, findings, active)


def scrub_or_block(text: str | None, *, field_name: str = "input", mode: str | None = None) -> str:
    """
    Scrub `text` or raise `PIIDetectedError` in block mode.

    Intended for request ingress, where the safest response is a refusal.
    """
    result = scrub_text(text, mode=mode)
    if result.blocked:
        raise PIIDetectedError(result.findings, field_name=field_name)
    return result.text


def scrub_data(obj: Any, mode: str | None = None) -> tuple[Any, dict[str, int]]:
    """
    Recursively scrub string values inside dicts/lists (e.g. an audit payload).

    Dict keys are treated as schema and preserved; only values are scrubbed.
    When configured mode is 'block', internal/outbound scrubbing forces 'redact'
    so durable payloads never store or emit raw PII.
    """
    findings: dict[str, int] = {}
    resolved_mode = _active_mode(mode)
    effective_mode = "redact" if resolved_mode == "block" else resolved_mode

    def _walk(value: Any) -> Any:
        if isinstance(value, str):
            result = scrub_text(value, mode=effective_mode)
            for kind, count in result.findings.items():
                _count(findings, kind, count)
            return result.text
        if isinstance(value, dict):
            return {key: _walk(inner) for key, inner in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(_walk(item) for item in value)
        return value

    return _walk(obj), findings


def scrub_for_log(value: Any) -> str:
    """
    Always redact before logging, regardless of the configured mode.

    Logs are shipped to third-party aggregators; they never get the opt-out.
    """
    if value is None:
        return ""
    return scrub_text(str(value), mode="redact").text


def contains_pii(text: str | None) -> bool:
    """Return True when any detector fires (mode-independent)."""
    return bool(scrub_text(text, mode="block").findings)
