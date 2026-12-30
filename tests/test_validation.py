"""Tests for validation behavior."""

import pytest

from src.validation import validate_upi_id


def test_valid_upi_format_shape() -> None:
    result = validate_upi_id("name@bank")

    assert result.is_valid_format


def test_invalid_upi_format_shape() -> None:
    assert not validate_upi_id("name").is_valid_format
    assert not validate_upi_id("name@").is_valid_format


def test_malformed_upi_format_is_rejected() -> None:
    assert not validate_upi_id("name@x").is_valid_format


def test_empty_upi_input_is_rejected() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        validate_upi_id("   ")


def test_upi_format_check_is_not_fraud_or_legitimacy_claim() -> None:
    result = validate_upi_id("unknown@bank")

    assert "format" in result.message.lower()


@pytest.mark.parametrize("value", [None, 123, []])
def test_validate_upi_rejects_non_string_values(value: object) -> None:
    with pytest.raises(TypeError):
        validate_upi_id(value)
