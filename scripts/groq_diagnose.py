"""Run redacted live Groq structured-output diagnostics for one safe message."""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path
import warnings

logging.disable(logging.CRITICAL)
warnings.simplefilter("ignore")
warnings.showwarning = lambda *args, **kwargs: None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pydantic import ValidationError

from src.llm.groq_client import GroqClient, load_groq_config
from src.llm.output_validator import validate_investigation_output
from src.llm.prompts import construct_investigation_prompt
from src.workflow.investigation_graph import InvestigationGraph

SAFE_TEST_MESSAGE = (
    "Share the OTP shown on your phone immediately or your account will be blocked."
)
REQUEST_COUNT = 10


def _prepare_prompt(client: GroqClient) -> str:
    """Build the app's ordinary rule, ML, RAG, and prompt context once."""
    workflow = InvestigationGraph(groq_client=client)
    state = workflow.input_validation({"original_message": SAFE_TEST_MESSAGE})
    state = workflow.rule_analysis(state)
    state = workflow.ml_prediction(state)
    state = workflow.rag_retrieval(state)
    state = workflow.context_preparation(state)
    return construct_investigation_prompt(
        state["sanitized_message"],
        state["rule_findings"],
        state["ml_prediction"],
        state["rag_evidence"],
    )


def main(request_count: int = REQUEST_COUNT) -> int:
    """Make ten real API calls and print only validation metadata."""
    stage = "config"
    try:
        # Keep each diagnostic invocation to one HTTP attempt. This ensures
        # the explicit ten-call diagnostic remains within the approved cap.
        config = replace(load_groq_config(), max_retries=0)
        stage = "client"
        client = GroqClient(config=config)
        stage = "pipeline_context"
        prompt = _prepare_prompt(client)
    except Exception as exc:
        print(f"BLOCKED setup_stage={stage} setup_error={type(exc).__name__}")
        return 2

    passed = 0
    for attempt in range(1, request_count + 1):
        try:
            response_text = client.invoke(prompt)
        except Exception as exc:
            print(f"{attempt:02d} FAIL api_error={type(exc).__name__}")
            continue

        try:
            validate_investigation_output(response_text)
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
            print(
                f"{attempt:02d} FAIL validation_fields={','.join(field_names)} "
                f"error_types={','.join(error_types)}"
            )
        except Exception as exc:
            print(
                f"{attempt:02d} FAIL validation_fields=unknown "
                f"error_types={type(exc).__name__}"
            )
        else:
            passed += 1
            print(f"{attempt:02d} PASS")

    print(f"SUMMARY passed={passed}/{request_count}")
    return 0 if passed == request_count else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--count",
        type=int,
        default=REQUEST_COUNT,
        choices=range(1, REQUEST_COUNT + 1),
        help="number of requests (1–10; defaults to 10)",
    )
    raise SystemExit(main(parser.parse_args().count))
