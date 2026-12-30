"""Tests for configurable hybrid risk scoring."""

import pytest
from types import SimpleNamespace
from pydantic import ValidationError

from src.scoring.risk_scorer import RiskScorer, RiskWeights
from src.service.final_result import FinalInvestigationResult


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0, "Lower detected risk"),
        (29, "Lower detected risk"),
        (30, "Moderate risk"),
        (59, "Moderate risk"),
        (60, "High risk"),
        (79, "High risk"),
        (80, "Very high risk"),
        (100, "Very high risk"),
    ],
)
def test_score_boundaries(score: int, expected: str) -> None:
    assert RiskScorer.classify(score) == expected


@pytest.mark.parametrize("score", [-1, 101, None, "50", True])
def test_invalid_score_is_rejected(score: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        RiskScorer.classify(score)


def test_duplicate_rule_categories_are_not_double_counted() -> None:
    scorer = RiskScorer()
    duplicated = [
        {"category": "otp_request"},
        {"category": "otp_request"},
        {"category": "otp_request"},
    ]
    result = scorer.calculate(
        rule_findings=duplicated,
        ml_prediction={"available": False, "probabilities": None},
        rag_evidence={"available": False, "chunks": []},
        input_complete=True,
    )

    assert result.contributions["rule_indicators"] == 40.0


def test_otp_threat_case_scores_very_high_with_reference_evidence() -> None:
    result = RiskScorer().calculate(
        rule_findings=[
            {"category": "otp_request"},
            {"category": "account_blocking_threat"},
        ],
        ml_prediction={
            "available": True,
            "probabilities": {"scam": 0.6747411237074414},
        },
        rag_evidence={
            "available": True,
            "chunks": [
                SimpleNamespace(similarity_score=0.618),
                SimpleNamespace(similarity_score=0.618),
            ],
        },
        input_complete=True,
    )

    assert result.contributions["rule_indicators"] == 52.0
    assert result.risk_score == 80
    assert result.verdict == "Very high risk"


def test_safety_warning_scores_17_without_false_positive_rules() -> None:
    result = RiskScorer().calculate(
        rule_findings=[],
        ml_prediction={
            "available": True,
            "probabilities": {"scam": 0.39621702529291636},
        },
        rag_evidence={"available": False, "chunks": []},
        input_complete=True,
    )

    assert result.risk_score == 17
    assert result.verdict == "Lower detected risk"


def test_custom_weights_are_used() -> None:
    scorer = RiskScorer(
        weights=RiskWeights(
            rule_max=80,
            ml_max=10,
            evidence_quality_max=5,
            completeness_max=5,
        )
    )
    result = scorer.calculate(
        rule_findings=[{"category": "otp_request"}],
        ml_prediction={
            "available": True,
            "probabilities": {"legitimate": 0.0, "scam": 1.0},
        },
        rag_evidence={"available": False, "chunks": []},
        input_complete=True,
    )

    assert 0 <= result.risk_score <= 100
    assert result.risk_score > 0


def test_insufficient_evidence_outcome() -> None:
    result = RiskScorer().calculate(
        rule_findings=[],
        ml_prediction={"available": False, "probabilities": None},
        rag_evidence={"available": False, "chunks": []},
        input_complete=True,
    )

    assert result.insufficient_evidence
    assert result.risk_score == 0
    assert result.verdict == "Insufficient evidence"


def test_negative_weight_is_rejected() -> None:
    with pytest.raises(ValueError):
        RiskScorer(
            RiskWeights(
                rule_max=-1,
                ml_max=30,
                evidence_quality_max=5,
                completeness_max=5,
            )
        )
