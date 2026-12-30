"""Tests for model training and prediction behavior."""

from pathlib import Path

import joblib

from src.ml.predictor import FraudPredictor
from src.ml.train import train_and_evaluate


DATASET_PATH = Path("data/synthetic/messages.csv")
TEST_MODEL_PATH = Path("models/test_fraud_pipeline.joblib")
TEST_RESULTS_PATH = Path("evaluation/test_model_results.json")


def test_training_compares_three_models_and_saves_result(tmp_path) -> None:
    model_path = tmp_path / "pipeline.joblib"
    results_path = tmp_path / "results.json"

    results = train_and_evaluate(DATASET_PATH, model_path, results_path)

    assert set(results["model_comparison"]) == {
        "logistic_regression",
        "multinomial_naive_bayes",
        "random_forest",
    }
    assert results["dataset_rows"] >= 300
    assert results["best_model"] in results["model_comparison"]
    split = results["group_split"]
    assert split["overlap_count"] == 0
    assert split["overlap_groups"] == []
    assert split["cross_validation_fold_overlap_counts"] == [0] * 4
    assert all(
        fold["scam"] == fold["legitimate"]
        for fold in split["cross_validation_fold_class_distributions"]
    )
    assert split["train_class_distribution"]["scam"] == split[
        "train_class_distribution"
    ]["legitimate"]
    assert split["test_class_distribution"]["scam"] == split[
        "test_class_distribution"
    ]["legitimate"]
    assert model_path.is_file()
    assert results_path.is_file()


def test_saved_model_predictor_returns_probability(tmp_path) -> None:
    model_path = tmp_path / "pipeline.joblib"
    results_path = tmp_path / "results.json"
    train_and_evaluate(DATASET_PATH, model_path, results_path)
    predictor = FraudPredictor(model_path)

    result = predictor.predict("Please share the OTP immediately")

    assert result["predicted_class"] in {"scam", "legitimate"}
    assert isinstance(result["probabilities"], dict)
    assert set(result["probabilities"]) == {"legitimate", "scam"}


def test_saved_pipeline_can_be_loaded_by_joblib(tmp_path) -> None:
    model_path = tmp_path / "pipeline.joblib"
    train_and_evaluate(
        DATASET_PATH,
        model_path,
        tmp_path / "results.json",
    )

    pipeline = joblib.load(model_path)

    assert hasattr(pipeline, "predict")
