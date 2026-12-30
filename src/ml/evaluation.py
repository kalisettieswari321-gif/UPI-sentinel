"""Evaluation helpers for fraud classification models."""

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_predictions(
    y_true: Any,
    y_predicted: Any,
) -> dict[str, object]:
    """Calculate binary classification metrics and the confusion matrix."""
    matrix = confusion_matrix(y_true, y_predicted, labels=["legitimate", "scam"])
    report = classification_report(
        y_true,
        y_predicted,
        labels=["legitimate", "scam"],
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_predicted)),
        "precision_scam": float(
            precision_score(
                y_true,
                y_predicted,
                pos_label="scam",
                zero_division=0,
            )
        ),
        "recall_scam": float(
            recall_score(
                y_true,
                y_predicted,
                pos_label="scam",
                zero_division=0,
            )
        ),
        "f1_scam": float(
            f1_score(
                y_true,
                y_predicted,
                pos_label="scam",
                zero_division=0,
            )
        ),
        "confusion_matrix_labels": ["legitimate", "scam"],
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
    }


def find_error_examples(
    texts: np.ndarray,
    y_true: np.ndarray,
    y_predicted: np.ndarray,
    limit: int = 5,
) -> dict[str, list[str]]:
    """Return sample false positives and false negatives without logging PII."""
    false_positives = [
        str(text)
        for text, actual, predicted in zip(texts, y_true, y_predicted)
        if actual == "legitimate" and predicted == "scam"
    ]
    false_negatives = [
        str(text)
        for text, actual, predicted in zip(texts, y_true, y_predicted)
        if actual == "scam" and predicted == "legitimate"
    ]
    return {
        "false_positives": false_positives[:limit],
        "false_negatives": false_negatives[:limit],
    }
