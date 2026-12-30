"""Determinable risk scoring for the hybrid investigation system."""

from dataclasses import dataclass
from typing import Iterable


# Credential solicitation carries more direct loss risk than generic language
# indicators. Other unique indicators retain the original 12-point baseline.
RULE_CATEGORY_POINTS: dict[str, float] = {
    "otp_request": 40.0,
    "upi_pin_request": 40.0,
}
DEFAULT_RULE_CATEGORY_POINTS = 12.0


@dataclass(frozen=True)
class RiskWeights:
    """Maximum contribution from each independent evidence source."""

    rule_max: float = 60.0
    ml_max: float = 30.0
    evidence_quality_max: float = 5.0
    completeness_max: float = 5.0


@dataclass(frozen=True)
class RiskResult:
    """Explainable numeric score and verdict."""

    risk_score: int
    verdict: str
    insufficient_evidence: bool
    explanation: str
    contributions: dict[str, float]


class RiskScorer:
    """Calculate a bounded score without allowing LLM control."""

    def __init__(self, weights: RiskWeights | None = None) -> None:
        self.weights = weights or RiskWeights()
        values = (
            self.weights.rule_max,
            self.weights.ml_max,
            self.weights.evidence_quality_max,
            self.weights.completeness_max,
        )
        if any(not isinstance(value, (int, float)) for value in values):
            raise TypeError("All risk weights must be numerical.")
        if any(value < 0 for value in values):
            raise ValueError("Risk weights must not be negative.")
        if sum(values) <= 0:
            raise ValueError("At least one positive risk weight is required.")

    @staticmethod
    def classify(risk_score: object) -> str:
        """Classify a numeric score into the documented risk ranges."""
        if isinstance(risk_score, bool) or not isinstance(risk_score, (int, float)):
            raise TypeError("Risk score must be numerical.")
        if not 0 <= float(risk_score) <= 100:
            raise ValueError("Risk score must be between 0 and 100.")

        score = int(round(float(risk_score)))
        if score <= 29:
            return "Lower detected risk"
        if score <= 59:
            return "Moderate risk"
        if score <= 79:
            return "High risk"
        return "Very high risk"

    def calculate(
        self,
        rule_findings: Iterable[dict[str, object]],
        ml_prediction: dict[str, object] | None,
        rag_evidence: dict[str, object] | None,
        input_complete: bool,
    ) -> RiskResult:
        """Combine independent evidence into a score from 0 through 100."""
        unique_categories = {
            str(finding["category"])
            for finding in rule_findings
            if finding.get("category")
        }

        ml_available = bool(
            ml_prediction and ml_prediction.get("available") is True
        )
        probabilities = (
            ml_prediction.get("probabilities")
            if ml_prediction and isinstance(ml_prediction, dict)
            else None
        )
        scam_probability = 0.0
        if ml_available and isinstance(probabilities, dict):
            value = probabilities.get("scam")
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                scam_probability = min(1.0, max(0.0, float(value)))

        rule_points = sum(
            RULE_CATEGORY_POINTS.get(category, DEFAULT_RULE_CATEGORY_POINTS)
            for category in unique_categories
        )
        rule_contribution = min(self.weights.rule_max, rule_points)
        ml_contribution = self.weights.ml_max * scam_probability

        rag_available = bool(
            rag_evidence and rag_evidence.get("available") is True
        )
        chunk_value = rag_evidence.get("chunks", []) if rag_evidence else []
        chunks = (
            chunk_value
            if isinstance(chunk_value, (list, tuple))
            else []
        )
        valid_scores: list[float] = []
        if rag_available:
            for chunk in chunks:
                score = getattr(chunk, "similarity_score", None)
                if isinstance(score, (int, float)) and not isinstance(score, bool):
                    if 0 <= float(score) <= 1:
                        valid_scores.append(float(score))
        evidence_ratio = (
            min(len(valid_scores) / 2.0, 1.0)
            * sum(valid_scores) / len(valid_scores)
            if valid_scores
            else 0.0
        )
        evidence_contribution = (
            self.weights.evidence_quality_max * evidence_ratio
        )
        completeness_contribution = (
            self.weights.completeness_max if input_complete else 0.0
        )

        insufficient = (
            not unique_categories
            and not ml_available
            and (not rag_available or not valid_scores)
        )

        raw_score = (
            rule_contribution
            + ml_contribution
            + evidence_contribution
            + completeness_contribution
        )
        risk_score = int(round(min(100.0, max(0.0, raw_score))))
        if insufficient:
            risk_score = 0
            verdict = "Insufficient evidence"
        else:
            verdict = self.classify(risk_score)

        explanation = (
            "Unique rule categories contributed "
            f"{rule_contribution:.2f} points; the ML scam probability "
            f"{scam_probability:.2f} contributed {ml_contribution:.2f} "
            "points; retrieval quality contributed "
            f"{evidence_contribution:.2f} points; input completeness "
            f"contributed {completeness_contribution:.2f} points."
        )
        if insufficient:
            explanation = (
                "Insufficient evidence: no rule, available ML probability, "
                "or relevant RAG evidence was available."
            )

        return RiskResult(
            risk_score=risk_score,
            verdict=verdict,
            insufficient_evidence=insufficient,
            explanation=explanation,
            contributions={
                "rule_indicators": round(rule_contribution, 2),
                "ml_scam_probability": round(ml_contribution, 2),
                "retrieval_quality": round(evidence_contribution, 2),
                "input_completeness": round(completeness_contribution, 2),
            },
        )
