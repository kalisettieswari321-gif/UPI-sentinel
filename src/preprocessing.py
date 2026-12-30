"""Text preprocessing for rule-based analysis."""

import re
import unicodedata

from config.settings import INPUT_LIMITS

_CONTROL_CHARACTERS = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]"
)
_WHITESPACE = re.compile(r"\s+")


def sanitize_text(value: object) -> str:
    """Normalize and clean text for analysis without storing personal data."""
    if not isinstance(value, str):
        raise TypeError("Text input must be a string.")

    sanitized = unicodedata.normalize("NFKC", value)
    sanitized = _CONTROL_CHARACTERS.sub(" ", sanitized)
    sanitized = _WHITESPACE.sub(" ", sanitized).strip()
    return sanitized


def preprocess_text(value: object) -> str:
    """Sanitize text and produce a lowercase, whitespace-normalized copy."""
    sanitized = sanitize_text(value)
    return sanitized.lower()


def validate_text_input(value: object) -> str:
    """Validate and return sanitized message or UPI-related text."""
    sanitized = sanitize_text(value)
    if len(sanitized) < INPUT_LIMITS.min_text_length:
        raise ValueError(
            f"Text must contain at least "
            f"{INPUT_LIMITS.min_text_length} characters."
        )
    if len(sanitized) > INPUT_LIMITS.max_text_length:
        raise ValueError(
            f"Text must not exceed "
            f"{INPUT_LIMITS.max_text_length} characters."
        )
    return sanitized

