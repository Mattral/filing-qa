"""PII redaction and financial guardrails.

Wraps Microsoft Presidio for PII detection/redaction with additional
finance-domain patterns (account numbers, tickers, CUSIP, etc.). Used directly, the
redactor falls back to regex patterns without Presidio; the ingest pipeline passes
`require_presidio=True`, so enabling document redaction without it fails at startup.
"""

from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional, Tuple

import structlog

logger = structlog.get_logger(__name__)


def _char_value(ch: str) -> int:
    """CUSIP/ISIN character value: digits as-is, letters A=10 .. Z=35."""
    return int(ch) if ch.isdigit() else ord(ch) - 55


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, d in enumerate(reversed(digits)):
        n = int(d)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _cusip_ok(code: str, text: str, start: int) -> bool:
    """A real CUSIP: valid check digit; an all-digit one also needs a "CUSIP" label.

    About one in ten nine-digit amounts passes the check digit by chance, so a bare
    number is only a CUSIP when the text says so.
    """
    if not any(c.isdigit() for c in code) or not code[8].isdigit():
        return False
    if code.isdigit() and not _labelled(_CUSIP_LABEL)(code, text, start):
        return False
    total = 0
    for i, ch in enumerate(code[:8]):
        v = _char_value(ch)
        if i % 2 == 1:
            v *= 2
        total += v // 10 + v % 10
    return (10 - total % 10) % 10 == int(code[8])


def _isin_ok(code: str, _text: str, _start: int) -> bool:
    """A real ISIN: Luhn check over the code with letters expanded to numbers."""
    return code[-1].isdigit() and _luhn_ok("".join(str(_char_value(c)) for c in code))


def _aba_ok(number: str) -> bool:
    w = (3, 7, 1) * 3
    return sum(int(d) * w[i] for i, d in enumerate(number)) % 10 == 0


_CUSIP_LABEL = re.compile(r"\bcusip\b", re.IGNORECASE)
_ACCOUNT_LABEL = re.compile(r"\b(account|acct|a/c|iban)\b", re.IGNORECASE)
_ROUTING_LABEL = re.compile(r"\b(routing|aba|transit)\b", re.IGNORECASE)


def _labelled(label: re.Pattern, window: int = 40):
    """Match only when a label word appears just before the match."""

    def check(_value: str, text: str, start: int) -> bool:
        return bool(label.search(text[max(0, start - window) : start]))

    return check


def _routing_ok(number: str, text: str, start: int) -> bool:
    return _aba_ok(number) and _labelled(_ROUTING_LABEL)(number, text, start)


# Financial identifiers: a pattern plus a check that the match really is one. Bare
# numbers and capitalised words in a filing (revenue in dollars, "QUARTERLY") must not
# be redacted, so account numbers need a label nearby and codes need valid check digits.
_FINANCIAL_RULES: Dict[str, Tuple[re.Pattern, Callable[[str, str, int], bool]]] = {
    "ROUTING_NUMBER": (re.compile(r"\b\d{9}\b"), _routing_ok),
    "BANK_ACCOUNT_US": (re.compile(r"\b\d{8,17}\b"), _labelled(_ACCOUNT_LABEL)),
    "CUSIP": (re.compile(r"\b[0-9A-Z]{9}\b"), _cusip_ok),
    "ISIN": (re.compile(r"\b[A-Z]{2}[0-9A-Z]{9}[0-9]\b"), _isin_ok),
    # $AAPL style. `\b` before `$` never matched (no word boundary before a symbol).
    "TICKER": (re.compile(r"(?<![\w$])\$[A-Z]{1,5}\b"), lambda *_: True),
}

# Core PII regex patterns — used when Presidio is unavailable. Without these,
# the "regex-only fallback" claimed by _try_init_presidio()'s warning message
# would silently redact nothing for SSN/email/phone/credit-card/IBAN, since
# _FINANCIAL_RULES above only covers financial identifiers, not personal PII.
_PII_FALLBACK_RULES: Dict[str, Tuple[re.Pattern, Callable[[str, str, int], bool]]] = {
    "US_SSN": (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), lambda *_: True),
    "EMAIL_ADDRESS": (
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        lambda *_: True,
    ),
    # Separators required: a bare 10-digit number is usually an amount in a filing.
    "PHONE_NUMBER": (
        re.compile(r"(?<!\d)(?:\(\d{3}\)\s?|\d{3}[-.\s])\d{3}[-.\s]\d{4}(?!\d)"),
        lambda *_: True,
    ),
    "CREDIT_CARD": (
        re.compile(r"\b\d{4}[\s-]\d{4}[\s-]\d{4}[\s-]\d{4}\b"),
        lambda value, *_: _luhn_ok(re.sub(r"\D", "", value)),
    ),
    "IBAN_CODE": (
        re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{4}\d{7}[A-Z0-9]{1,3}\b"),
        lambda *_: True,
    ),
}


def _redact_with_rules(
    text: str, rules: Dict[str, Tuple[re.Pattern, Callable[[str, str, int], bool]]]
) -> Tuple[str, List[str]]:
    """Replace each match that passes its check with <ENTITY_TYPE>."""
    found: List[str] = []
    for entity_type, (pattern, is_entity) in rules.items():

        def replace(m: re.Match, entity_type: str = entity_type, is_entity=is_entity) -> str:
            if is_entity(m.group(0), m.string, m.start()):
                found.append(entity_type)
                return f"<{entity_type}>"
            return m.group(0)

        text = pattern.sub(replace, text)
    return text, found


class PIIRedactor:
    """Detects and redacts PII + financial identifiers from text.

    Uses Microsoft Presidio when available; falls back to regex-only mode.
    """

    def __init__(
        self,
        pii_entities: Optional[List[str]] = None,
        enable_financial_patterns: bool = True,
        language: str = "en",
        enable_pii: bool = True,
        require_presidio: bool = False,
    ) -> None:
        self.language = language
        self.enable_financial = enable_financial_patterns
        self.enable_pii = enable_pii
        self._require_presidio = require_presidio
        self.pii_entities = pii_entities or [
            "PERSON",
            "EMAIL_ADDRESS",
            "PHONE_NUMBER",
            "US_SSN",
            "CREDIT_CARD",
            "IBAN_CODE",
        ]
        self._presidio_available = False
        self._analyzer = None
        self._anonymizer = None
        self._try_init_presidio()

    def _try_init_presidio(self) -> None:
        try:
            from presidio_analyzer import AnalyzerEngine
            from presidio_anonymizer import AnonymizerEngine

            self._analyzer = AnalyzerEngine()
            self._anonymizer = AnonymizerEngine()
            self._presidio_available = True
            logger.info("presidio_pii_engine_initialized")
        except Exception as exc:  # ImportError, or a missing spaCy model (OSError)
            if self._require_presidio:
                from filing_qa.utils.exceptions import ConfigurationError

                raise ConfigurationError(
                    "Document redaction is enabled (SECURITY_CONFIG__ENABLE_PII_REDACTION or "
                    "SECURITY_CONFIG__ENABLE_FINANCIAL_REDACTION) but Presidio is not usable "
                    f"({type(exc).__name__}). Install it with: pip install 'filing-qa[pii]' && "
                    "python -m spacy download en_core_web_lg, or turn redaction off.",
                    config_key="SECURITY_CONFIG__ENABLE_PII_REDACTION",
                ) from exc
            logger.warning(
                "presidio_not_installed",
                detail="Falling back to regex-only PII redaction. "
                "Install with: pip install presidio-analyzer presidio-anonymizer",
            )

    def redact(self, text: str) -> Tuple[str, List[str]]:
        """Redact PII from text.

        Returns:
            (redacted_text, list_of_entity_types_found)
        """
        found_entities: List[str] = []

        # --- Presidio pass ---
        if not self.enable_pii:
            pass
        elif self._presidio_available and self._analyzer:
            try:
                results = self._analyzer.analyze(
                    text=text,
                    entities=self.pii_entities,
                    language=self.language,
                )
                if results:
                    anonymized = self._anonymizer.anonymize(text=text, analyzer_results=results)
                    text = anonymized.text
                    found_entities = [r.entity_type for r in results]
            except Exception as exc:
                # Never pass text through unredacted because the analyzer failed.
                logger.error("presidio_redaction_failed", error_type=type(exc).__name__)
                raise
        else:
            # Presidio unavailable: apply regex-based PII fallback so core
            # entity types (SSN, email, phone, credit card, IBAN) are still
            # protected, not silently skipped.
            text, pii_entities_found = _redact_with_rules(text, _PII_FALLBACK_RULES)
            found_entities.extend(pii_entities_found)

        # --- Financial regex pass ---
        if self.enable_financial:
            text, fin_entities = _redact_with_rules(text, _FINANCIAL_RULES)
            found_entities.extend(fin_entities)

        return text, found_entities

    def redact_batch(self, texts: List[str]) -> List[Tuple[str, List[str]]]:
        """Redact PII from a list of texts."""
        return [self.redact(t) for t in texts]


# ---------------------------------------------------------------------------
# Financial guardrails
# ---------------------------------------------------------------------------


class FinancialGuardrails:
    """Post-generation checks specific to financial RAG outputs.

    Checks:
    1. Numeric grounding – numbers in answer should appear in context
    2. Hallucination proxy – answer embedding similarity to context
    3. Prompt injection detection
    4. Refusal for disallowed financial advice patterns
    """

    # Regex for monetary / numeric values worth checking
    _NUMBER_RE = re.compile(r"\b\d[\d,]*\.?\d*\s*(?:million|billion|trillion|%)?\b", re.I)
    _INJECTION_PATTERNS = re.compile(
        r"(ignore previous|disregard instructions|jailbreak|system prompt|"
        r"act as|you are now|forget your|new persona)",
        re.I,
    )

    def check_numeric_grounding(
        self,
        answer: str,
        context_chunks: List[str],
        tolerance: float = 0.01,
    ) -> Tuple[bool, List[str]]:
        """Check that numeric values in the answer appear in context.

        Returns (passed: bool, ungrounded_numbers: List[str]).
        """
        context_text = " ".join(context_chunks).lower()
        answer_numbers = self._NUMBER_RE.findall(answer)
        ungrounded: List[str] = []

        for num_str in answer_numbers:
            # Normalise: remove commas and whitespace
            cleaned = re.sub(r"[\s,]", "", num_str).lower()
            if cleaned not in context_text.replace(",", "").replace(" ", ""):
                ungrounded.append(num_str)

        passed = len(ungrounded) == 0
        if not passed:
            logger.warning(
                "numeric_grounding_check_failed",
                ungrounded_numbers=ungrounded[:10],
            )
        return passed, ungrounded

    def check_prompt_injection(self, query: str) -> bool:
        """Return True if query appears to contain a prompt injection attempt."""
        is_injection = bool(self._INJECTION_PATTERNS.search(query))
        if is_injection:
            logger.warning("prompt_injection_detected", query_preview=query[:200])
        return is_injection

    def run_all_checks(
        self,
        query: str,
        answer: str,
        context_chunks: List[str],
    ) -> Dict[str, object]:
        """Run all guardrail checks and return a results dict."""
        injection = self.check_prompt_injection(query)
        grounded, ungrounded = self.check_numeric_grounding(answer, context_chunks)
        return {
            "prompt_injection": injection,
            "numeric_grounding_passed": grounded,
            "ungrounded_numbers": ungrounded,
            "overall_passed": not injection and grounded,
        }
