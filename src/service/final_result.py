"""Pydantic result model for the unified investigation backend."""

from enum import Enum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class InputType(str, Enum):
    """Supported investigation input types."""

    sms = "sms"
    whatsapp = "whatsapp"
    upi_id = "upi_id"


class FinalVerdict(str, Enum):
    """Validated final verdict values."""

    lower_detected_risk = "Lower detected risk"
    moderate_risk = "Moderate risk"
    high_risk = "High risk"
    very_high_risk = "Very high risk"
    insufficient_evidence = "Insufficient evidence"


class FinalInvestigationResult(BaseModel):
    """Complete, serialized result for a unified investigation."""

    model_config = ConfigDict(extra="forbid")

    investigation_id: UUID
    input_type: InputType
    risk_score: int = Field(ge=0, le=100)
    verdict: FinalVerdict
    scam_category: str = Field(min_length=1, max_length=100)
    rule_findings: list[dict[str, Any]]
    ml_prediction: dict[str, Any]
    ml_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    suspicious_phrases: list[str]
    retrieved_evidence: list[dict[str, Any]]
    ai_explanation: dict[str, Any]
    recommendations: list[str]
    limitations: list[str]
    component_status: dict[str, str]
    scoring_explanation: str = Field(min_length=10)
    scoring_contributions: dict[str, float]

    @field_validator("suspicious_phrases", "recommendations", "limitations")
    @classmethod
    def validate_non_blank_strings(cls, values: list[str]) -> list[str]:
        """Reject blank list entries."""
        if any(not isinstance(value, str) or not value.strip() for value in values):
            raise ValueError("Every string entry must be non-empty.")
        return values
