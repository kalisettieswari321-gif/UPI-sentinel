"""Phase 1 application settings."""

from dataclasses import dataclass


@dataclass(frozen=True)
class InputLimits:
    """Limits used to validate and safely process user input."""

    min_text_length: int = 3
    max_text_length: int = 2_000
    max_upi_length: int = 254


INPUT_LIMITS = InputLimits()

