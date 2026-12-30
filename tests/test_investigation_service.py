"""End-to-end and component-failure tests for the backend service."""

import json
from dataclasses import dataclass

import pytest
from pydantic import ValidationError

from src.service.investigation_service import InvestigationService


@dataclass
class MockChunk:
    text: str
    source: str
    metadata: dict[str, str]
    similarity_score: float


class MockGraph:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def run(self, message: str) -> dict[str, object]:
        if self.fail:
            raise RuntimeError("mock component failure")
        chunk = MockChunk(
            text="Never share a UPI PIN or OTP.",
            source="upi_safety_general.txt",
            metadata={"source": "upi_safety_general.txt"},
            similarity_score=0.85,
        )
        return {
            "rule_findings": [
                {
                    "category": "otp_request",
                    "description": "Request for a one-time password",
                "matched_phrases": ["share the otp"],
                }
            ],
            "ml_prediction": {
                "available": True,
                "predicted_class": "scam",
                "probabilities": {
                    "legitimate": 0.2,
                    "scam": 0.8,
                },
            },
            "rag_evidence": {
                "available": True,
                "chunks": [chunk],
                "source_documents": ["upi_safety_general.txt"],
            },
            "llm_investigation": {
                "verdict": "likely_scam",
                "scam_category": "otp_request",
                "explanation": (
                    "The message asks for an OTP, which is unsafe."
                ),
                "suspicious_phrases": ["share the OTP"],
                "risk_indicators": ["otp_request"],
                "supporting_evidence": ["Never share an OTP."],
                "recommendations": [
                    "Do not share the OTP.",
                    "Verify through an official bank channel.",
                ],
                "limitations": [
                    "The analysis is educational and not bank verification.",
                ],
            },
            "ai_available": True,
            "fallback_reason": "",
        }


def test_complete_sms_investigation_schema() -> None:
    result = InvestigationService(graph=MockGraph()).investigate(
        "Share OTP now",
        "sms",
    )

    assert result.risk_score >= 0
    assert result.risk_score <= 100
    assert result.input_type.value == "sms"
    assert result.scam_category == "otp_request"
    assert result.ml_probability == 0.8
    assert result.component_status["rule_engine"] == "available"
    assert result.retrieved_evidence[0]["source"] == "upi_safety_general.txt"
    assert result.suspicious_phrases == ["share the otp"]


def test_groq_fallback_still_returns_rule_ml_and_rag() -> None:
    graph_result = MockGraph().run("Share OTP now")
    graph_result["ai_available"] = False
    graph_result["fallback_reason"] = "Groq API request failed."

    class MockFallbackGraph:
        def run(self, message: str) -> dict[str, object]:
            return graph_result

    result = InvestigationService(graph=MockFallbackGraph()).investigate(
        "Share OTP now",
        "whatsapp",
    )

    assert result.component_status["groq_llm"] == "fallback"
    assert result.rule_findings
    assert result.ml_prediction["available"]
    assert result.retrieved_evidence


def test_workflow_component_failure_is_preserved() -> None:
    result = InvestigationService(graph=MockGraph(fail=True)).investigate(
        "A legitimate payment confirmation",
        "sms",
    )

    assert result.risk_score == 0
    assert result.verdict.value == "Insufficient evidence"
    assert result.component_status["groq_llm"] == "fallback"


def test_upi_id_format_is_not_used_as_fraud_evidence() -> None:
    result = InvestigationService(graph=MockGraph()).investigate(
        "name@bank",
        "upi_id",
    )

    assert result.component_status["upi_format_check"] == "completed"
    assert any("does not prove" in item for item in result.limitations)


def test_invalid_upi_id_format_is_rejected() -> None:
    with pytest.raises(ValueError):
        InvestigationService(graph=MockGraph()).investigate(
            "not-a-upi-id",
            "upi_id",
        )


@pytest.mark.parametrize("input_type", ["email", "", "phone"])
def test_invalid_input_type_is_rejected(input_type: str) -> None:
    with pytest.raises(ValueError):
        InvestigationService(graph=MockGraph()).investigate(
            "Share OTP now",
            input_type,
        )


def test_short_message_is_rejected() -> None:
    with pytest.raises(ValueError):
        InvestigationService(graph=MockGraph()).investigate("hi", "sms")


def test_non_string_input_is_rejected() -> None:
    with pytest.raises(TypeError):
        InvestigationService(graph=MockGraph()).investigate(
            123,
            "sms",
        )
