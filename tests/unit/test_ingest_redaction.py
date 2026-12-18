"""Document redaction at ingest: off by default, and precise when it is turned on.

Filing text is the answer. With the old defaults, bare numbers (revenue in dollars),
nine-letter words and executive names were replaced before indexing.
"""

from __future__ import annotations

import sys
from unittest.mock import AsyncMock, MagicMock

import pytest

from filing_qa.components.base import DocumentElement
from filing_qa.components.guardrails import PIIRedactor
from filing_qa.config import get_config, reset_config
from filing_qa.utils.exceptions import ConfigurationError


@pytest.fixture(autouse=True)
def _pdf_files(tmp_path, monkeypatch):
    """Ingest reads each file to derive its document ID, so the named files must exist."""
    monkeypatch.chdir(tmp_path)
    for name in ["filing.pdf"]:
        (tmp_path / name).write_bytes(b"%PDF-1.4 " + name.encode())


FILING_TEXT = "Revenue was 96773000000 in QUARTERLY results. Elon Musk, CEO, signed the report."


def _element(text: str) -> DocumentElement:
    return DocumentElement(
        type="text",
        text=text,
        source_document="filing.pdf",
        page_number=1,
        content_hash="h1",
        tenant_id="t",
    )


@pytest.mark.asyncio
async def test_filing_text_survives_ingest_with_defaults(monkeypatch):
    from filing_qa.pipeline import RAGPipeline

    # conftest turns redaction off for speed; this test is about the real defaults.
    monkeypatch.delenv("SECURITY_CONFIG__ENABLE_PII_REDACTION", raising=False)
    monkeypatch.delenv("SECURITY_CONFIG__ENABLE_FINANCIAL_REDACTION", raising=False)
    reset_config()

    parser = MagicMock()
    parser.name = "fake"
    parser.parse_batch = AsyncMock(return_value=[_element(FILING_TEXT)])
    embedder = MagicMock()
    embedder.embed = AsyncMock(side_effect=lambda texts: [[0.1, 0.2] for _ in texts])
    store = MagicMock()
    store.upsert = AsyncMock()
    version_manager = MagicMock()
    version_manager.is_indexed = MagicMock(return_value=False)

    pipeline = RAGPipeline(
        parser=parser, embedder=embedder, vector_store=store, version_manager=version_manager
    )
    await pipeline.ingest(["filing.pdf"], tenant_id="t", process_vision=False)

    indexed = " ".join(chunk.text for chunk in store.upsert.await_args.args[0])
    for fact in ("96773000000", "QUARTERLY", "Elon Musk, CEO"):
        assert fact in indexed


def test_redaction_is_off_by_default(monkeypatch):
    monkeypatch.delenv("SECURITY_CONFIG__ENABLE_PII_REDACTION", raising=False)
    monkeypatch.delenv("SECURITY_CONFIG__ENABLE_FINANCIAL_REDACTION", raising=False)
    reset_config()
    sec = get_config().security_config
    assert not sec.enable_pii_redaction
    assert not sec.enable_financial_redaction


@pytest.mark.parametrize(
    "flag", ["SECURITY_CONFIG__ENABLE_PII_REDACTION", "SECURITY_CONFIG__ENABLE_FINANCIAL_REDACTION"]
)
def test_enabling_redaction_without_presidio_fails_at_startup(monkeypatch, flag):
    from filing_qa.pipeline import RAGPipeline

    monkeypatch.setitem(sys.modules, "presidio_analyzer", None)
    monkeypatch.setenv(flag, "true")
    reset_config()
    with pytest.raises(ConfigurationError, match="filing-qa\\[pii\\]"):
        RAGPipeline()


# ── Financial patterns, when enabled ─────────────────────────────────────────


def _financial(text: str) -> tuple[str, list[str]]:
    return PIIRedactor(enable_pii=False, enable_financial_patterns=True).redact(text)


@pytest.mark.parametrize(
    "probe",
    [
        "Revenue was 96773000000",
        "QUARTERLY",
        "REVENUES1",  # nine characters with a digit, but the check digit is wrong
        "Net income was 123456789 dollars.",  # nine digits, no routing label
        "Revenue was 037833100 dollars.",  # passes the CUSIP check digit, but no label
        "Call 2025551234 shares",  # ten bare digits
    ],
)
def test_financial_patterns_leave_filing_text_alone(probe):
    redacted, found = _financial(probe)
    assert redacted == probe, found


@pytest.mark.parametrize(
    ("probe", "entity"),
    [
        ("Bond CUSIP 037833100 traded at par.", "CUSIP"),  # Apple, valid check digit
        ("Holding 38259P508 was sold.", "CUSIP"),  # Google class A: letter, valid check
        ("Security ISIN US0378331005 was downgraded.", "ISIN"),
        ("Wire to account 12345678901 by Friday.", "BANK_ACCOUNT_US"),
        ("ABA routing 021000021 for the transfer.", "ROUTING_NUMBER"),
        ("Shares of $AAPL rose.", "TICKER"),
    ],
)
def test_financial_patterns_catch_real_identifiers(probe, entity):
    redacted, found = _financial(probe)
    assert entity in found
    assert f"<{entity}>" in redacted


def test_regex_fallback_phone_needs_separators_and_card_needs_luhn():
    from filing_qa.components.guardrails import _PII_FALLBACK_RULES, _redact_with_rules

    redacted, found = _redact_with_rules(
        "Call 555-123-4567. Total 2025551234. Card 4111 1111 1111 1111. Ref 1234 5678 9012 3456.",
        _PII_FALLBACK_RULES,
    )
    assert "<PHONE_NUMBER>" in redacted and "2025551234" in redacted
    assert found.count("CREDIT_CARD") == 1 and "1234 5678 9012 3456" in redacted
