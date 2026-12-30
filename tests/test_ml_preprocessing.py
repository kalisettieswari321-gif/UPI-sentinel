"""Tests for Phase 2 dataset loading and text preprocessing."""

import pandas as pd
import pytest

from src.ml.feature_engineering import extract_text_features
from src.ml.preprocessing import clean_dataset, load_dataset


def test_load_dataset_requires_real_columns(tmp_path) -> None:
    dataset_path = tmp_path / "messages.csv"
    pd.DataFrame(
        {
            "text": ["Share your OTP"],
            "label": ["scam"],
            "category": ["otp_request"],
            "language": ["english"],
        }
    ).to_csv(dataset_path, index=False)

    dataframe = load_dataset(dataset_path)

    assert len(dataframe) == 1


def test_load_dataset_rejects_unknown_label(tmp_path) -> None:
    dataset_path = tmp_path / "messages.csv"
    pd.DataFrame(
        {
            "text": ["Unknown"],
            "label": ["unknown"],
            "category": ["test"],
            "language": ["english"],
        }
    ).to_csv(dataset_path, index=False)

    with pytest.raises(ValueError):
        load_dataset(dataset_path)


def test_clean_dataset_removes_duplicates() -> None:
    dataframe = pd.DataFrame(
        {
            "text": ["  Share OTP  ", "Share OTP", "Keep your PIN private"],
            "label": ["scam", "scam", "legitimate"],
            "category": ["otp", "otp", "security"],
            "language": ["english", "english", "english"],
        }
    )

    cleaned = clean_dataset(dataframe)

    assert len(cleaned) == 2


def test_clean_dataset_groups_category_variations_across_languages() -> None:
    dataframe = pd.DataFrame(
        {
            "text": ["Send OTP now", "ओटीपी अभी भेजें", "Share OTP right now."],
            "label": ["scam", "scam", "scam"],
            "category": ["otp_request"] * 3,
            "language": ["english", "hindi", "english"],
        }
    )

    cleaned = clean_dataset(dataframe)

    assert cleaned["group_id"].tolist() == ["scam:otp_request"] * 3


def test_feature_engineering_adds_descriptive_columns() -> None:
    dataframe = pd.DataFrame({"text": ["Open https://example.com now"]})

    features = extract_text_features(dataframe)

    assert "character_count" in features.columns
    assert "word_count" in features.columns
    assert features["url_indicator"].iloc[0] == 1
