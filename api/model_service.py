from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from .schemas import FRAUD_FEATURES


ARTIFACT_DIR = (
    Path(__file__).resolve().parents[1]
    / "notebooks"
    / "credit_card"
    / "model_artifacts"
)

PIPELINE_PATH = ARTIFACT_DIR / "best_fraud_detection_pipeline.joblib"
THRESHOLD_PATH = ARTIFACT_DIR / "decision_threshold.joblib"


class FraudModel:
    def __init__(self, pipeline, threshold: float) -> None:
        self.pipeline = pipeline
        self.threshold = threshold

    def score(self, features: dict[str, float]) -> float:
        row = pd.DataFrame(
            [[features[name] for name in FRAUD_FEATURES]],
            columns=FRAUD_FEATURES,
        )

        probability = self.pipeline.predict_proba(row)[0, 1]

        return float(probability)


@lru_cache(maxsize=1)
def get_fraud_model() -> FraudModel:
    if not PIPELINE_PATH.is_file():
        raise FileNotFoundError(
            f"Missing fraud pipeline: {PIPELINE_PATH}"
        )

    if not THRESHOLD_PATH.is_file():
        raise FileNotFoundError(
            f"Missing fraud threshold: {THRESHOLD_PATH}"
        )

    pipeline = joblib.load(PIPELINE_PATH)
    threshold = float(joblib.load(THRESHOLD_PATH))

    return FraudModel(pipeline, threshold)