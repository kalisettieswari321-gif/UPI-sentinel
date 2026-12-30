"""Validation helpers for Phase 1 inputs."""

import re
from dataclasses import dataclass

from config.settings import INPUT_LIMITS


UPI_ID_PATTERN = re.compile(
    r"^[a-zA-Z0-9._-]{2,64}@[a-zA-Z][a-zA-Z0-9.-]{1,30}$"
)


@dataclass(frozen=True)
class ValidationResult:
    """The result of a UPI ID format check."""

    is_valid_format: bool
    message: str


def validate_upi_id(value: object) -> ValidationResult:
    """Check only the structural shape of a UPI ID.

    This function does not verify whether an account exists or whether an
    address is safe, legitimate, or fraudulent.
    """
    if not isinstance(value, str):
        raise TypeError("UPI ID must be a string.")

    trimmed_value = value.strip()
    if not trimmed_value:
        raise ValueError("UPI ID must not be empty.")
    if len(trimmed_value) > INPUT_LIMITS.max_upi_length:
        raise ValueError(
            f"UPI ID must not exceed "
            f"{INPUT_LIMITS.max_upi_length} characters."
        )

    is_valid_format = bool(UPI_ID_PATTERN.fullmatch(trimmed_value))
    message = (
        "The value resembles a UPI ID format."
        if is_valid_format
        else "The value does not resemble a standard UPI ID format."
    )
    return ValidationResult(
        is_valid_format=is_valid_format,
        message=message,
    )
