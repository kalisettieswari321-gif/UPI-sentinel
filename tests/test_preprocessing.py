"""Tests for input validation and text preprocessing."""

import pytest

from src.preprocessing import (
    preprocess_text,
    sanitize_text,
    validate_text_input,
)


def test_sanitize_text_normalizes_whitespace() -> None:
    assert sanitize_text("  Hello\n\tWorld  ") == "Hello World"


def test_preprocess_text_is_lowercase() -> None:
    assert preprocess_text("  Urgent PAYMENT  ") == "urgent payment"


@pytest.mark.parametrize("value", [None, 123, []])
def test_validate_text_rejects_non_string_values(value: object) -> None:
    with pytest.raises(TypeError):
        validate_text_input(value)


def test_validate_text_rejects_short_input() -> None:
    with pytest.raises(ValueError):
        validate_text_input("hi")


def test_validate_text_rejects_oversized_input() -> None:
    with pytest.raises(ValueError):
        validate_text_input("x" * 2001)

