"""
Tests for the PII redaction boundary (src/security/pii.py).

Scope:
1. Each detector fires on its own pattern and masks with a stable token.
2. Business identifiers, dates, and amounts survive untouched (no false positives).
3. `off`, `redact`, and `block` modes behave as documented.
4. Wiring: document chunks are scrubbed before they can reach a prompt/citation,
   and audit payloads are scrubbed recursively.
"""

import pytest
from langchain_core.documents import Document

from src.config import settings
from src.retrieval.citations import format_document_citation
from src.security.pii import (
    MASK_AADHAAR,
    MASK_EMAIL,
    MASK_PAN,
    MASK_PASSPORT,
    MASK_PHONE,
    MASK_SSN,
    PIIDetectedError,
    contains_pii,
    scrub_data,
    scrub_for_log,
    scrub_or_block,
    scrub_text,
)


# ---------------------------------------------------------------------------
# Baseline configuration
# ---------------------------------------------------------------------------


def test_default_mode_is_redact():
    assert settings.pii_redaction_mode == "redact"


# ---------------------------------------------------------------------------
# Detectors
# ---------------------------------------------------------------------------


def test_email_is_masked():
    result = scrub_text("Contact meera@northwind.example for the itinerary.")
    assert MASK_EMAIL in result.text
    assert "meera@northwind.example" not in result.text
    assert result.findings == {"email": 1}


def test_international_phone_is_masked():
    result = scrub_text("Call +91 98765 43210 before 6pm.")
    assert MASK_PHONE in result.text
    assert "98765" not in result.text
    assert result.findings.get("phone") == 1


def test_labelled_phone_is_masked():
    result = scrub_text("Contact number: 022-4567-8901")
    assert MASK_PHONE in result.text
    assert "4567" not in result.text


def test_card_passing_luhn_is_masked():
    result = scrub_text("Card 4111 1111 1111 1111 charged.")
    assert MASK_PAN in result.text
    assert "4111" not in result.text
    assert result.findings.get("pan") == 1


def test_digit_run_failing_luhn_is_preserved():
    text = "Order 1234 5678 9012 3456 shipped."
    result = scrub_text(text)
    assert result.text == text
    assert result.findings == {}


def test_passport_mrz_and_labelled_value_are_masked():
    result = scrub_text(
        "P<INDDOE<<JANE<<<<<<<<<<<<<<<<<<<<<<<<<<\nPassport No: A0000000"
    )
    assert "P<IND" not in result.text
    assert "A0000000" not in result.text
    assert MASK_PASSPORT in result.text
    assert result.findings.get("passport", 0) >= 2


def test_prose_mentioning_passport_is_not_masked():
    text = "A valid Passport Office letter is required for the visa."
    assert scrub_text(text).text == text


def test_aadhaar_and_ssn_are_masked():
    result = scrub_text("Aadhaar 1234 5678 9012 and SSN 123-45-6789")
    assert MASK_AADHAAR in result.text
    assert MASK_SSN in result.text


# ---------------------------------------------------------------------------
# No false positives on domain identifiers
# ---------------------------------------------------------------------------


def test_business_identifiers_dates_and_amounts_survive():
    text = (
        "BK-000001 / BK-000002 for record a005g000001CCCCCC1, payment PAY-000001, "
        "opportunity 0065g000001AAAAAA1, 2026-11-01 to 2026-11-08, "
        "INR 11,596, USD 1,499, 48 hours."
    )
    result = scrub_text(text)
    assert result.text == text
    assert result.findings == {}


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------


def test_off_mode_is_passthrough():
    result = scrub_text("mail meera@northwind.example", mode="off")
    assert result.text == "mail meera@northwind.example"
    assert result.findings == {}
    assert result.blocked is False


def test_redact_mode_returns_masked_text():
    result = scrub_text("mail meera@northwind.example", mode="redact")
    assert result.text == "mail [REDACTED_EMAIL]"
    assert result.mode == "redact"


def test_block_mode_returns_original_text_and_raises():
    result = scrub_text("card 4111 1111 1111 1111", mode="block")
    assert result.text == "card 4111 1111 1111 1111"
    assert result.blocked is True

    with pytest.raises(PIIDetectedError) as excinfo:
        scrub_or_block("card 4111 1111 1111 1111", mode="block", field_name="question")
    assert excinfo.value.findings.get("pan") == 1
    assert "question" in str(excinfo.value)


def test_scrub_or_block_passes_clean_text_through():
    assert scrub_or_block("Update BK-000001 to 4 travelers") == "Update BK-000001 to 4 travelers"


# ---------------------------------------------------------------------------
# Recursive data + logging
# ---------------------------------------------------------------------------


def test_scrub_data_recurses_without_touching_keys_or_record_ids():
    payload = {
        "action_type": "booking_update",
        "record_id": "a005g000001CCCCCC1",
        "changes": {
            "status": "Confirmed",
            "special_requests": "reach me at meera@northwind.example",
        },
    }
    scrubbed, findings = scrub_data(payload)
    assert scrubbed["record_id"] == "a005g000001CCCCCC1"
    assert scrubbed["changes"]["status"] == "Confirmed"
    assert MASK_EMAIL in scrubbed["changes"]["special_requests"]
    assert "meera@northwind.example" not in scrubbed["changes"]["special_requests"]
    assert findings.get("email") == 1


def test_scrub_for_log_ignores_settings_opt_out(monkeypatch):
    monkeypatch.setattr(settings, "pii_redaction_mode", "off")
    assert MASK_EMAIL in scrub_for_log("user meera@northwind.example")


# ---------------------------------------------------------------------------
# Wiring: retrieved documents never reach a prompt unmasked
# ---------------------------------------------------------------------------


def test_citation_formatting_masks_document_pii():
    doc = Document(
        page_content="Escalation contact: meera@northwind.example, phone +91 98765 43210",
        metadata={"source": "policy.txt", "chunk_id": "c1"},
    )
    xml, citation = format_document_citation(doc, 1)
    assert "meera@northwind.example" not in xml
    assert "98765" not in xml
    assert MASK_EMAIL in xml
    assert "meera@northwind.example" not in citation["snippet"]


def test_contains_pii_detects_without_redacting():
    assert contains_pii("reach meera@northwind.example") is True
    assert contains_pii("BK-000001 confirmed") is False
