"""Unified backend service for Phase 5 investigations."""

import logging
import uuid
from typing import Any, Protocol

from src.logging_config import configure_logging
from src.preprocessing import validate_text_input
from src.scoring.risk_scorer import RiskScorer
from src.service.final_result import (
    FinalInvestigationResult,
    FinalVerdict,
    InputType,
)
from src.validation import validate_upi_id
from src.workflow.investigation_graph import InvestigationGraph

configure_logging()
LOGGER = logging.getLogger(__name__)


class InvestigationGraphLike(Protocol):
    """Small graph interface for production and test components."""

    def run(self, message: str) -> dict[str, Any]:
        """Run independent and AI investigation components."""
        ...


class InvestigationService:
    """Combine existing Phase 1–4 components with Phase 5 risk scoring."""

    def __init__(
        self,
        graph: InvestigationGraphLike | None = None,
        scorer: RiskScorer | None = None,
    ) -> None:
        self.graph = graph or InvestigationGraph()
        self.scorer = scorer or RiskScorer()

    def _serialize_evidence(
        self,
        rag_evidence: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Convert retrieved chunk objects into validated result dictionaries."""
        serialized: list[dict[str, Any]] = []
        for chunk in rag_evidence.get("chunks", []):
            if hasattr(chunk, "text"):
                serialized.append(
                    {
                        "text": str(chunk.text),
                        "source": str(chunk.source),
                        "metadata": dict(chunk.metadata),
                        "similarity_score": float(chunk.similarity_score),
                    }
                )
            elif isinstance(chunk, dict):
                serialized.append(chunk)
        return serialized

    def _ml_probability(
        self,
        ml_prediction: dict[str, Any],
    ) -> float | None:
        """Return only a validated scam probability."""
        if ml_prediction.get("available") is not True:
            return None
        probabilities = ml_prediction.get("probabilities")
        if not isinstance(probabilities, dict):
            return None
        value = probabilities.get("scam")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return min(1.0, max(0.0, float(value)))
        return None

    def investigate(
        self,
        input_value: str,
        input_type: str = "sms",
    ) -> FinalInvestigationResult:
        """Run an end-to-end backend investigation."""
        if not isinstance(input_value, str):
            raise TypeError("Investigation input must be a string.")
        try:
            normalized_input_type = InputType(input_type.lower())
        except (AttributeError, ValueError) as exc:
            raise ValueError(
                "input_type must be sms, whatsapp, or upi_id."
            ) from exc

        if normalized_input_type == InputType.upi_id:
            upi_format = validate_upi_id(input_value)
            if not upi_format.is_valid_format:
                raise ValueError(
                    "UPI ID does not match a supported structural format."
                )
            sanitized_message = (
                "An unknown UPI ID requires format and safety verification "
                "without claiming ownership or legitimacy."
            )
            input_complete = True
            upi_limitation = (
                "UPI ID format validation does not prove ownership, "
                "legitimacy, or fraud."
            )
        else:
            sanitized_message = validate_text_input(input_value)
            input_complete = bool(sanitized_message)
            upi_limitation = ""

        try:
            graph_result = self.graph.run(sanitized_message)
        except Exception as exc:
            LOGGER.warning(
                "Investigation workflow failed: %s",
                exc.__class__.__name__,
            )
            graph_result = {
                "rule_findings": [],
                "ml_prediction": {
                    "available": False,
                    "predicted_class": "unknown",
                    "probabilities": None,
                },
                "rag_evidence": {
                    "available": False,
                    "chunks": [],
                    "source_documents": [],
                },
                "llm_investigation": {
                    "verdict": "insufficient_evidence",
                    "scam_category": "unknown",
                    "explanation": "The investigation workflow could not complete.",
                    "suspicious_phrases": [],
                    "risk_indicators": [],
                    "supporting_evidence": [],
                    "recommendations": [
                        "Do not share UPI PINs, OTPs, passwords, or bank details.",
                    ],
                    "limitations": [
                        "An independent investigation component failed.",
                    ],
                },
                "ai_available": False,
                "fallback_reason": "Investigation workflow failed.",
            }

        rule_findings = graph_result.get("rule_findings", [])
        ml_prediction = graph_result.get("ml_prediction", {})
        rag_evidence = graph_result.get("rag_evidence", {})
        llm_output = graph_result.get("llm_investigation", {})

        risk = self.scorer.calculate(
            rule_findings=rule_findings,
            ml_prediction=ml_prediction,
            rag_evidence=rag_evidence,
            input_complete=input_complete,
        )

        suspicious_phrases: list[str] = []
        seen_phrase_keys: set[str] = set()
        phrase_sources = [
            phrase
            for finding in rule_findings
            for phrase in finding.get("matched_phrases", [])
        ] + list(llm_output.get("suspicious_phrases", []))
        for phrase in phrase_sources:
            phrase_text = str(phrase)
            phrase_key = phrase_text.casefold()
            if phrase_key not in seen_phrase_keys:
                suspicious_phrases.append(phrase_text)
                seen_phrase_keys.add(phrase_key)

        recommendations = [
            str(item)
            for item in llm_output.get("recommendations", [])
            if str(item).strip()
        ]
        if not recommendations:
            recommendations = [
                "Do not share UPI PINs, OTPs, passwords, or bank details.",
                "Verify the request through official channels.",
            ]

        limitations = [
            str(item)
            for item in llm_output.get("limitations", [])
            if str(item).strip()
        ]
        if upi_limitation:
            limitations.append(upi_limitation)
        if graph_result.get("fallback_reason"):
            limitations.append(str(graph_result["fallback_reason"]))

        retrieved_evidence = self._serialize_evidence(rag_evidence)
        ai_explanation = {
            "available": bool(graph_result.get("ai_available")),
            "conclusion": llm_output,
        }
        scam_category = str(
            llm_output.get("scam_category", "unknown")
        )
        if not scam_category:
            scam_category = "unknown"

        ml_status = "available" if ml_prediction.get("available") else "unavailable"
        rag_status = "available" if rag_evidence.get("available") else "unavailable"
        ai_status = "available" if graph_result.get("ai_available") else "fallback"
        component_status = {
            "rule_engine": "available",
            "ml_classifier": ml_status,
            "rag_retrieval": rag_status,
            "groq_llm": ai_status,
            "risk_scorer": "available",
            "upi_format_check": (
                "completed" if normalized_input_type == InputType.upi_id
                else "not_applicable"
            ),
        }

        LOGGER.info(
            "Investigation completed: input_type=%s rule_count=%d score=%d",
            normalized_input_type.value,
            len(rule_findings),
            risk.risk_score,
        )

        return FinalInvestigationResult(
            investigation_id=uuid.uuid4(),
            input_type=normalized_input_type,
            risk_score=risk.risk_score,
            verdict=FinalVerdict(
                "Insufficient evidence"
                if risk.insufficient_evidence
                else risk.verdict
            ),
            scam_category=scam_category,
            rule_findings=rule_findings,
            ml_prediction=ml_prediction,
            ml_probability=self._ml_probability(ml_prediction),
            suspicious_phrases=suspicious_phrases,
            retrieved_evidence=retrieved_evidence,
            ai_explanation=ai_explanation,
            recommendations=recommendations,
            limitations=list(dict.fromkeys(limitations)),
            component_status=component_status,
            scoring_explanation=risk.explanation,
            scoring_contributions=risk.contributions,
        )
