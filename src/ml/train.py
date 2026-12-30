"""Train and compare classical ML pipelines for fraud text classification."""

import json
import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    StratifiedGroupKFold,
    cross_val_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from src.logging_config import configure_logging
from src.ml.evaluation import evaluate_predictions, find_error_examples
from src.ml.feature_engineering import (
    build_tfidf_features,
    extract_text_features,
)
from src.ml.preprocessing import clean_dataset, load_dataset

configure_logging()
LOGGER = logging.getLogger(__name__)

DATASET_PATH = Path("data/synthetic/messages.csv")
MODEL_PATH = Path("models/best_fraud_pipeline.joblib")
RESULTS_PATH = Path("evaluation/model_results.json")


def build_model_candidates() -> dict[str, Pipeline]:
    """Create three trainable sklearn pipelines with the same text features."""
    return {
        "logistic_regression": Pipeline(
            [
                ("features", build_tfidf_features()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1_000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "multinomial_naive_bayes": Pipeline(
            [
                ("features", build_tfidf_features()),
                ("classifier", MultinomialNB(alpha=0.5)),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("features", build_tfidf_features()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=150,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def train_and_evaluate(
    dataset_path: str | Path = DATASET_PATH,
    model_path: str | Path = MODEL_PATH,
    results_path: str | Path = RESULTS_PATH,
) -> dict[str, object]:
    """Split, cross-validate, evaluate, and save the strongest pipeline."""
    raw_dataset = load_dataset(dataset_path)
    dataset = clean_dataset(raw_dataset)
    dataset = extract_text_features(dataset)

    if dataset["label"].value_counts().min() < 2:
        raise ValueError("Each class needs at least two examples.")

    labels = dataset["label"].to_numpy()
    group_ids = dataset["group_id"].to_numpy()
    texts = dataset["text"].to_numpy()
    outer_splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )
    train_indices, test_indices = next(
        outer_splitter.split(texts, labels, groups=group_ids)
    )
    train_text, test_text = texts[train_indices], texts[test_indices]
    train_labels, test_labels = labels[train_indices], labels[test_indices]
    train_groups, test_groups = group_ids[train_indices], group_ids[test_indices]
    overlap = set(train_groups).intersection(test_groups)
    if overlap:
        raise RuntimeError("Group leakage detected between train and test splits.")

    candidates = build_model_candidates()
    cross_validation = StratifiedGroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=42,
    )
    cv_splits = list(
        cross_validation.split(train_text, train_labels, groups=train_groups)
    )
    cv_overlap_counts = [
        len(
            set(train_groups[fold_train]).intersection(
                train_groups[fold_validation]
            )
        )
        for fold_train, fold_validation in cv_splits
    ]
    if any(cv_overlap_counts):
        raise RuntimeError("Group leakage detected in cross-validation.")
    cv_class_distributions = [
        pd.Series(train_labels[fold_validation]).value_counts().to_dict()
        for _, fold_validation in cv_splits
    ]
    if any(
        distribution.get("scam", 0) != distribution.get("legitimate", 0)
        for distribution in cv_class_distributions
    ):
        raise RuntimeError("Class imbalance detected in grouped cross-validation.")
    comparison: dict[str, dict[str, object]] = {}

    for model_name, pipeline in candidates.items():
        cv_scores = cross_val_score(
            pipeline,
            train_text,
            train_labels,
            cv=cv_splits,
            scoring="f1_macro",
            n_jobs=-1,
        )
        pipeline.fit(train_text, train_labels)
        predictions = pipeline.predict(test_text)
        test_metrics = evaluate_predictions(test_labels, predictions)

        comparison[model_name] = {
            "cv_f1_macro_mean": float(cv_scores.mean()),
            "cv_f1_macro_std": float(cv_scores.std()),
            "test_metrics": test_metrics,
        }
        LOGGER.info(
            "Model evaluated: %s mean_cv_f1=%.4f",
            model_name,
            cv_scores.mean(),
        )

    best_name = max(
        candidates,
        key=lambda name: comparison[name]["cv_f1_macro_mean"],
    )
    best_pipeline = candidates[best_name]
    best_predictions = best_pipeline.predict(test_text)
    error_examples = find_error_examples(
        test_text,
        test_labels,
        best_predictions,
    )

    model_output = Path(model_path)
    model_output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_output)

    results_output = Path(results_path)
    previous_evaluation = None
    if results_output.is_file():
        previous = json.loads(results_output.read_text(encoding="utf-8"))
        if previous.get("previous_random_row_split_evaluation") is not None:
            previous_evaluation = previous["previous_random_row_split_evaluation"]
        else:
            previous_best = previous.get("best_model")
            if previous_best in previous.get("model_comparison", {}):
                previous_evaluation = {
                    "split_strategy": "previous stratified row split; group leakage was possible",
                    "best_model": previous_best,
                    "metrics": previous["model_comparison"][previous_best],
                }
    results_output.parent.mkdir(parents=True, exist_ok=True)
    results = {
        "dataset_rows": int(len(dataset)),
        "class_distribution": dataset["label"].value_counts().to_dict(),
        "language_distribution": dataset["language"].value_counts().to_dict(),
        "train_rows": int(len(train_text)),
        "test_rows": int(len(test_text)),
        "group_split": {
            "strategy": "StratifiedGroupKFold by label and category across languages",
            "train_groups": int(pd.Series(train_groups).nunique()),
            "test_groups": int(pd.Series(test_groups).nunique()),
            "overlap_groups": sorted(overlap),
            "overlap_count": len(overlap),
            "train_class_distribution": pd.Series(train_labels).value_counts().to_dict(),
            "test_class_distribution": pd.Series(test_labels).value_counts().to_dict(),
            "cross_validation": "StratifiedGroupKFold (4 balanced folds) on training groups",
            "cross_validation_fold_overlap_counts": cv_overlap_counts,
            "cross_validation_fold_class_distributions": cv_class_distributions,
        },
        "best_model": best_name,
        "model_comparison": comparison,
        "previous_random_row_split_evaluation": previous_evaluation,
        "false_positive_and_negative_examples": error_examples,
        "limitations": [
            "Synthetic data does not represent real-world message distribution.",
            "Multilingual examples are generated templates, not native-speaker corpora.",
            "High scores may reflect repeated phrasing rather than real fraud detection.",
        ],
    }
    results_output.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    LOGGER.info("Best pipeline saved: %s", best_name)
    return results


if __name__ == "__main__":
    training_results = train_and_evaluate()
    print(json.dumps(training_results, indent=2, ensure_ascii=True))
