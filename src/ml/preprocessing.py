"""Dataset loading and preprocessing for the ML phase."""

from pathlib import Path

import pandas as pd

from config.settings import INPUT_LIMITS
from src.preprocessing import sanitize_text

REQUIRED_COLUMNS = ("text", "label", "category", "language")
VALID_LABELS = {"scam", "legitimate"}


def load_dataset(dataset_path: str | Path) -> pd.DataFrame:
    """Load and validate a labelled synthetic message dataset."""
    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(f"Synthetic dataset not found: {path}")

    dataframe = pd.read_csv(path)
    missing_columns = [
        column for column in REQUIRED_COLUMNS if column not in dataframe.columns
    ]
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: "
            + ", ".join(missing_columns)
        )
    if dataframe.empty:
        raise ValueError("Dataset must contain at least one row.")

    invalid_labels = set(dataframe["label"].dropna().unique()) - VALID_LABELS
    if invalid_labels:
        raise ValueError(
            "Dataset contains invalid labels: " + ", ".join(sorted(invalid_labels))
        )
    return dataframe


def clean_dataset(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Clean text and assign one shared group to translated category variants."""
    cleaned = dataframe.copy()
    if "group_id" not in cleaned.columns:
        cleaned["group_id"] = (
            cleaned["label"].astype(str) + ":" + cleaned["category"].astype(str)
        )
    cleaned["text"] = cleaned["text"].map(sanitize_text)
    cleaned["text_length"] = cleaned["text"].str.len()

    cleaned = cleaned[
        cleaned["text"].str.len().between(
            INPUT_LIMITS.min_text_length,
            INPUT_LIMITS.max_text_length,
        )
    ].copy()
    cleaned = cleaned.drop_duplicates(subset=["text", "label"]).reset_index(
        drop=True
    )
    return cleaned

