"""Pydantic validation for structured LLM investigation output."""

import json
import re
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Verdict(str, Enum):
    """Allowed qualitative verdict values."""

    likely_scam = "likely_scam"
    likely_legitimate = "likely_legitimate"
    insufficient_evidence = "insufficient_evidence"


class ScamCategory(str, Enum):
    """Allowed scam categories used in investigation output."""

    urgent_payment = "urgent_payment"
    upi_pin_request = "upi_pin_request"
    otp_request = "otp_request"
    kyc_threat = "kyc_threat"
    account_blocking_threat = "account_blocking_threat"
    # Retain the earlier labels for stored results and provider compatibility.
    kyc_update = "kyc_update"
    account_blocking = "account_blocking"
    fake_cashback = "fake_cashback"
    suspicious_link = "suspicious_link"
    remote_access = "remote_access"
    impersonation = "impersonation"
    collect_request_manipulation = "collect_request_manipulation"
    unknown = "unknown"


class InvestigationOutput(BaseModel):
    """Strict, evidence-grounded response returned by the LLM."""

    model_config = ConfigDict(extra="forbid")

    verdict: Verdict
    scam_category: ScamCategory
    explanation: str = Field(min_length=10, max_length=4_000)
    suspicious_phrases: list[str] = Field(default_factory=list)
    risk_indicators: list[str] = Field(default_factory=list)
    supporting_evidence: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(min_length=1)
    limitations: list[str] = Field(min_length=1)

    @field_validator(
        "explanation",
        "recommendations",
        "limitations",
        "suspicious_phrases",
        "risk_indicators",
        "supporting_evidence",
        mode="before",
    )
    @classmethod
    def reject_blank_text(cls, value: Any) -> Any:
        """Reject blank scalar text or blank list entries."""
        if isinstance(value, str):
            if not value.strip():
                raise ValueError("Text fields must not be blank.")
        elif isinstance(value, list):
            if any(not isinstance(item, str) or not item.strip() for item in value):
                raise ValueError("List entries must be non-empty strings.")
        return value


def extract_json_object(response_text: str) -> dict[str, Any]:
    """Extract a JSON object without accepting arbitrary surrounding text."""
    if not isinstance(response_text, str) or not response_text.strip():
        raise ValueError("LLM response is empty.")

    text = response_text.strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ValueError("LLM response is not valid JSON.")
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise ValueError("LLM response contains malformed JSON.") from exc
    if not isinstance(parsed, dict):
        raise ValueError("LLM JSON response must be an object.")
    return parsed


def validate_investigation_output(response_text: str) -> InvestigationOutput:
    """Parse, validate, and return a structured investigation response."""
    return InvestigationOutput.model_validate(
        extract_json_object(response_text)
    )
