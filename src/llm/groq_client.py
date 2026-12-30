"""Reusable Groq client configuration and invocation."""

import logging
import os
from dataclasses import dataclass
from typing import Protocol

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from src.logging_config import configure_logging

configure_logging()
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class GroqConfig:
    """Groq credentials and request settings."""

    api_key: str
    model: str
    timeout_seconds: float = 30.0
    max_retries: int = 1


class GroqInvoker(Protocol):
    """Small protocol used for unit-test mock Groq responses."""

    def invoke(self, prompt: str) -> object:
        """Invoke the model with one text prompt."""


def load_groq_config(timeout_seconds: float = 30.0) -> GroqConfig:
    """Read Groq settings from the environment and .env file."""
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    model = os.getenv("GROQ_MODEL", "").strip()
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing.")
    if not model:
        raise ValueError("GROQ_MODEL is missing.")
    if timeout_seconds <= 0:
        raise ValueError("Groq timeout must be positive.")
    return GroqConfig(
        api_key=api_key,
        model=model,
        timeout_seconds=timeout_seconds,
    )


class GroqClient:
    """Build a LangChain Groq model and safely invoke it."""

    def __init__(
        self,
        config: GroqConfig | None = None,
        invoker: GroqInvoker | None = None,
    ) -> None:
        self.config = config or load_groq_config()
        self.invoker = invoker
        if invoker is None:
            self.invoker = ChatGroq(
                api_key=self.config.api_key,
                model=self.config.model,
                temperature=0,
                model_kwargs={"response_format": {"type": "json_object"}},
                timeout=self.config.timeout_seconds,
                max_retries=self.config.max_retries,
            )

    def invoke(self, prompt: str) -> str:
        """Invoke Groq and return text content without exposing credentials."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Groq prompt must not be empty.")
        try:
            response = self.invoker.invoke(prompt)
            content = getattr(response, "content", response)
            if not isinstance(content, str):
                raise ValueError("Groq returned a non-text response.")
            if not content.strip():
                raise ValueError("Groq returned an empty response.")
            return content
        except Exception as exc:
            LOGGER.warning(
                "Groq investigation request failed: %s",
                exc.__class__.__name__,
            )
            raise
