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

import sys

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

CREDIT_MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "credit_risk_model.joblib"
)


class CreditRiskModel:
    def __init__(self, artifact):
        self.model = artifact["model"]
        self.model_card = artifact["model_card"]
        self.threshold = float(self.model_card["decision_threshold"])

    def score(self, features: dict):
        from src.credit_risk_features import add_features

        df = pd.DataFrame([features])
        df = add_features(df)

        input_columns = self.model_card["input_columns"]
        df = df[input_columns]

        probability = float(self.model.predict_proba(df)[0, 1])

        return {
            "default_probability": round(probability, 4),
            "threshold": self.threshold,
            "high_risk": probability >= self.threshold,
            "decision": (
                "Reject / Review"
                if probability >= self.threshold
                else "Approve"
            ),
        }


@lru_cache(maxsize=1)
def get_credit_risk_model():
    if not CREDIT_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Missing credit risk model: {CREDIT_MODEL_PATH}"
        )

    artifact = joblib.load(CREDIT_MODEL_PATH)

    return CreditRiskModel(artifact)


