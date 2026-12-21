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


from pydantic import BaseModel, Field


class CreditRiskRequest(BaseModel):
    person_age: int = Field(ge=18, le=100)
    person_income: float = Field(gt=0)
    person_home_ownership: str
    person_emp_length: float = Field(ge=0)
    loan_intent: str
    loan_grade: str
    loan_amnt: float = Field(gt=0)
    loan_int_rate: float = Field(gt=0)
    loan_percent_income: float = Field(ge=0)
    cb_person_default_on_file: str
    cb_person_cred_hist_length: float = Field(ge=0)


class CreditRiskPrediction(BaseModel):
    default_probability: float
    threshold: float
    high_risk: bool
    decision: str
