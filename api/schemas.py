from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

FRAUD_FEATURES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
FeatureValue = Annotated[float, Field(strict=True, allow_inf_nan=False)]

FraudRequest = create_model(
    "FraudRequest",
    __config__=ConfigDict(extra="forbid"),
    **{name: (FeatureValue, ...) for name in FRAUD_FEATURES},
)

class FraudPrediction(BaseModel):
    fraud_probability: float
    threshold: float
    is_fraud: bool
    label: Literal["Fraud", "Normal"]