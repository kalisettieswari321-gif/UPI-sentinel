"""Tests for the Phase 1 rule engine."""

import pytest

from src.rules.rule_engine import RuleEngine


@pytest.mark.parametrize(
    ("message", "expected_category"),
    [
        ("Please send your UPI PIN now", "upi_pin_request"),
        ("Share OTP immediately", "otp_request"),
        ("Your KYC is expired and account blocked", "kyc_threat"),
        ("Accept the collect request to receive your reward", "collect_request_manipulation"),
        ("अपना यूपीआई पिन बताएं", "upi_pin_request"),
        ("మీ యూపిఐ పిన్ పంపండి", "upi_pin_request"),
    ],
)
def test_rule_engine_detects_expected_category(
    message: str,
    expected_category: str,
) -> None:
    findings = RuleEngine().analyze(message)
    categories = {finding.category for finding in findings}

    assert expected_category in categories


def test_rule_engine_returns_matched_phrase_evidence() -> None:
    findings = RuleEngine().analyze("Please send your UPI PIN now")
    pin_finding = next(
        finding
        for finding in findings
        if finding.category == "upi_pin_request"
    )

    assert pin_finding.matched_phrases


def test_rule_engine_handles_benign_message() -> None:
    findings = RuleEngine().analyze("Thank you for your payment")

    assert findings == []


def test_rule_engine_ignores_negated_credential_request() -> None:
    findings = RuleEngine().analyze(
        "Never share your UPI PIN or OTP with anyone."
    )

    assert findings == []

