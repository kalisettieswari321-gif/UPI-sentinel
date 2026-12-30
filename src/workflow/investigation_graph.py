"""LangGraph investigation workflow combining existing project components."""

import logging
from typing import Any, Protocol, TypedDict

from langgraph.graph import END, StateGraph
from pydantic import ValidationError

from src.llm.groq_client import GroqClient
from src.llm.output_validator import (
    InvestigationOutput,
    ScamCategory,
    Verdict,
    validate_investigation_output,
)
from src.llm.prompts import construct_investigation_prompt
from src.logging_config import configure_logging
from src.ml.predictor import FraudPredictor
from src.preprocessing import validate_text_input
from src.rag.retrieval_pipeline import RagPipeline
from src.rules.rule_engine import RuleEngine

configure_logging()
LOGGER = logging.getLogger(__name__)


class InvestigationState(TypedDict, total=False):
    """Typed graph state passed from one node to the next."""

    original_message: str
    sanitized_message: str
    rule_findings: list[dict[str, Any]]
    ml_prediction: dict[str, Any]
    rag_evidence: dict[str, Any]
    context_payload: dict[str, Any]
    llm_response: str
    validated_output: dict[str, Any]
    ai_available: bool
    fallback_reason: str
    final_result: dict[str, Any]


class GroqLike(Protocol):
    """Protocol for Groq clients and test doubles."""

    def invoke(self, prompt: str) -> str:
        """Return the model response text."""


class InvestigationGraph:
    """Run rule, ML, RAG, and optional Groq analysis as a typed graph."""

    def __init__(
        self,
        rule_engine: RuleEngine | None = None,
        predictor: FraudPredictor | None = None,
        rag_pipeline: RagPipeline | None = None,
        groq_client: GroqLike | None = None,
    ) -> None:
        self.rule_engine = rule_engine or RuleEngine()
        self.predictor = predictor
        self.rag_pipeline = rag_pipeline

        if groq_client is not None:
            self.groq_client = groq_client
        else:
            try:
                self.groq_client = GroqClient()
            except (ValueError, Exception) as exc:
                LOGGER.warning(
                    "Groq client unavailable: %s",
                    exc.__class__.__name__,
                )
                self.groq_client = None

        self.graph = self._build_graph()

    def _build_graph(self):
        """Build the reusable LangGraph state machine."""
        graph = StateGraph(InvestigationState)
        graph.add_node("input_validation", self.input_validation)
        graph.add_node("rule_analysis", self.rule_analysis)
        graph.add_node("ml", self.ml_prediction)
        graph.add_node("rag", self.rag_retrieval)
        graph.add_node("context_preparation", self.context_preparation)
        graph.add_node("llm", self.llm_investigation)
        graph.add_node("validate_output", self.output_validation)
        graph.add_node("finalize", self.final_result)

        graph.set_entry_point("input_validation")
        graph.add_edge("input_validation", "rule_analysis")
        graph.add_edge("rule_analysis", "ml")
        graph.add_edge("ml", "rag")
        graph.add_edge("rag", "context_preparation")
        graph.add_edge("context_preparation", "llm")
        graph.add_edge("llm", "validate_output")
        graph.add_edge("validate_output", "finalize")
        graph.add_edge("finalize", END)
        return graph.compile()

    def input_validation(
        self,
        state: InvestigationState,
    ) -> InvestigationState:
        """Validate and sanitize the user-provided message."""
        sanitized = validate_text_input(state["original_message"])
        return {
            **state,
            "sanitized_message": sanitized,
            "ai_available": True,
            "fallback_reason": "",
        }

    def rule_analysis(
        self,
        state: InvestigationState,
    ) -> InvestigationState:
        """Reuse the independent Phase 1 rule engine."""
        findings = self.rule_engine.analyze(state["sanitized_message"])
        serialized = [
            {
                "category": finding.category,
                "description": finding.description,
                "matched_phrases": list(finding.matched_phrases),
            }
            for finding in findings
        ]
        return {**state, "rule_findings": serialized}

    def ml_prediction(
        self,
        state: InvestigationState,
    ) -> InvestigationState:
        """Reuse the Phase 2 predictor when a model is available."""
        if self.predictor is None:
            try:
                self.predictor = FraudPredictor()
            except (FileNotFoundError, ValueError, OSError):
                LOGGER.warning("ML pipeline unavailable")
                return {
                    **state,
                    "ml_prediction": {
                        "available": False,
                        "predicted_class": "unknown",
                        "probabilities": None,
                    },
                }

        try:
            prediction = self.predictor.predict(state["sanitized_message"])
            return {
                **state,
                "ml_prediction": {
                    "available": True,
                    **prediction,
                },
            }
        except (TypeError, ValueError, OSError):
            LOGGER.warning("ML prediction failed")
            return {
                **state,
                "ml_prediction": {
                    "available": False,
                    "predicted_class": "unknown",
                    "probabilities": None,
                },
            }

    def rag_retrieval(
        self,
        state: InvestigationState,
    ) -> InvestigationState:
        """Reuse the Phase 3 RAG pipeline and preserve source metadata."""
        if self.rag_pipeline is None:
            try:
                self.rag_pipeline = RagPipeline()
            except (ValueError, OSError):
                LOGGER.warning("RAG pipeline could not be initialized")
                return {
                    **state,
                    "rag_evidence": {
                        "available": False,
                        "chunks": [],
                        "source_documents": [],
                    },
                }

        try:
            evidence = self.rag_pipeline.retrieve(
                state["sanitized_message"]
            )
            evidence["available"] = True
            return {**state, "rag_evidence": evidence}
        except (ValueError, OSError, RuntimeError):
            LOGGER.warning("RAG retrieval failed")
            return {
                **state,
                "rag_evidence": {
                    "available": False,
                    "chunks": [],
                    "source_documents": [],
                },
            }

    def context_preparation(
        self,
        state: InvestigationState,
    ) -> InvestigationState:
        """Combine findings into a payload for the prompt."""
        return {
            **state,
            "context_payload": {
                "rule_findings": state["rule_findings"],
                "ml_prediction": state["ml_prediction"],
                "rag_evidence": state["rag_evidence"],
            },
        }

    def llm_investigation(
        self,
        state: InvestigationState,
    ) -> InvestigationState:
        """Invoke Groq or mark AI explanation unavailable."""
        if self.groq_client is None:
            return {
                **state,
                "llm_response": "",
                "ai_available": False,
                "fallback_reason": "Groq API credentials or configuration unavailable.",
            }

        prompt = construct_investigation_prompt(
            state["sanitized_message"],
            state["rule_findings"],
            state["ml_prediction"],
            state["rag_evidence"],
        )
        try:
            response = self.groq_client.invoke(prompt)
            return {
                **state,
                "llm_response": response,
                "ai_available": True,
            }
        except Exception as exc:
            error_type = type(exc).__name__
            if error_type in {
                "APIConnectionError",
                "ConnectError",
                "ConnectionError",
                "ConnectTimeout",
                "ReadTimeout",
                "TimeoutError",
            }:
                fallback_reason = f"Groq connection error ({error_type})."
                LOGGER.warning("%s", fallback_reason)
            elif error_type == "RateLimitError":
                fallback_reason = "Groq rate limit reached, try again later."
                LOGGER.warning("Groq rate limit reached; try again later.")
            else:
                fallback_reason = f"Groq API error ({error_type})."
                LOGGER.warning("%s", fallback_reason)
            return {
                **state,
                "llm_response": "",
                "ai_available": False,
                "fallback_reason": fallback_reason,
            }

    def output_validation(
        self,
        state: InvestigationState,
    ) -> InvestigationState:
        """Validate Groq JSON or create an explicit fallback output."""
        if not state["ai_available"]:
            fallback = InvestigationOutput(
                verdict=Verdict.insufficient_evidence,
                scam_category=ScamCategory.unknown,
                explanation=(
                    "AI explanation is unavailable. Rule, ML, and RAG "
                    "findings remain available, but no LLM interpretation "
                    "was added."
                ),
                suspicious_phrases=[
                    phrase
                    for finding in state["rule_findings"]
                    for phrase in finding["matched_phrases"]
                ],
                risk_indicators=[
                    finding["category"]
                    for finding in state["rule_findings"]
                ],
                supporting_evidence=[
                    chunk.text
                    for chunk in state["rag_evidence"].get("chunks", [])
                ],
                recommendations=[
                    "Do not share UPI PINs, OTPs, passwords, or bank details.",
                    "Verify concerns through official bank or payment-app channels.",
                    "For suspected cyber fraud, contact 1930 or cybercrime.gov.in.",
                ],
                limitations=[
                    state["fallback_reason"]
                    or "AI explanation is unavailable.",
                    "No numerical risk score was generated in this workflow.",
                ],
            )
            return {
                **state,
                "validated_output": fallback.model_dump(mode="json"),
            }

        try:
            output = validate_investigation_output(state["llm_response"])
            return {
                **state,
                "validated_output": output.model_dump(mode="json"),
            }
        except ValidationError as exc:
            errors = exc.errors(
                include_url=False,
                include_context=False,
                include_input=False,
            )
            field_names = sorted(
                {".".join(str(part) for part in error["loc"]) for error in errors}
            )
            error_types = sorted({str(error["type"]) for error in errors})
            LOGGER.warning(
                "Groq structured validation failed: fields=%s error_types=%s",
                ",".join(field_names),
                ",".join(error_types),
            )
            validation_reason = "Groq response failed strict structured validation."
            return self._validation_fallback(state, validation_reason)
        except ValueError as exc:
            LOGGER.warning(
                "Groq structured validation failed: fields=unknown error_type=%s",
                type(exc).__name__,
            )
            validation_reason = "Groq response failed strict structured validation."
            return self._validation_fallback(state, validation_reason)

    def _validation_fallback(
        self,
        state: InvestigationState,
        validation_reason: str,
    ) -> InvestigationState:
        """Return independent findings when strict Groq validation fails."""
        fallback = InvestigationOutput(
            verdict=Verdict.insufficient_evidence,
            scam_category=ScamCategory.unknown,
            explanation=(
                "The AI response could not be validated. Independent "
                "rule, ML, and RAG findings remain available."
            ),
            suspicious_phrases=[
                phrase
                for finding in state["rule_findings"]
                for phrase in finding["matched_phrases"]
            ],
            risk_indicators=[
                finding["category"]
                for finding in state["rule_findings"]
            ],
            supporting_evidence=[
                chunk.text
                for chunk in state["rag_evidence"].get("chunks", [])
            ],
            recommendations=[
                "Do not share UPI PINs, OTPs, passwords, or bank details.",
                "Verify concerns through official bank or payment-app channels.",
            ],
            limitations=[
                "AI response failed strict structured-output validation.",
            ],
        )
        return {
            **state,
            "ai_available": False,
            "fallback_reason": validation_reason,
            "validated_output": fallback.model_dump(mode="json"),
        }

    def final_result(
        self,
        state: InvestigationState,
    ) -> InvestigationState:
        """Return the combined findings and optional AI explanation."""
        final_result = {
            "rule_findings": state["rule_findings"],
            "ml_prediction": state["ml_prediction"],
            "rag_evidence": state["rag_evidence"],
            "llm_investigation": state["validated_output"],
            "ai_available": state["ai_available"],
            "fallback_reason": state.get("fallback_reason", ""),
        }
        return {**state, "final_result": final_result}

    def run(self, message: str) -> dict[str, Any]:
        """Run the complete investigation graph for one user message."""
        initial_state: InvestigationState = {"original_message": message}
        final_state = self.graph.invoke(initial_state)
        return final_state["final_result"]
