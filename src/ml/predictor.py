"""Reusable inference module for the saved fraud-classification pipeline."""

from pathlib import Path

import joblib

from src.preprocessing import validate_text_input

DEFAULT_MODEL_PATH = Path("models/best_fraud_pipeline.joblib")


class FraudPredictor:
    """Load a saved sklearn pipeline and predict whether text resembles a scam."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"Trained model not found: {path}")
        self.pipeline = joblib.load(path)

    def predict(self, text: object) -> dict[str, object]:
        """Validate input and return a predicted class plus class probabilities."""
        cleaned_text = validate_text_input(text)
        predicted_class = str(self.pipeline.predict([cleaned_text])[0])
        probability = None

        if hasattr(self.pipeline, "predict_proba"):
            probabilities = self.pipeline.predict_proba([cleaned_text])[0]
            classes = list(self.pipeline.classes_)
            probability = {
                str(label): float(score)
                for label, score in zip(classes, probabilities)
            }

        return {
            "predicted_class": predicted_class,
            "probabilities": probability,
        }
