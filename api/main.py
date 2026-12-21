
from fastapi import FastAPI

from .model_service import get_fraud_model, get_credit_risk_model
from .schemas import (
    FraudPrediction,
    FraudRequest,
    CreditRiskRequest,
    CreditRiskPrediction,
)

app = FastAPI(
    title="Smart FinTech API",
    description="Credit Risk Prediction and Fraud Detection",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "Welcome to Smart FinTech API",
        "status": "Running"
    }


@app.get("/health")
def health_check():
    return {"status": "Healthy"}


@app.post("/predict/fraud", response_model=FraudPrediction)
def predict_fraud(payload: FraudRequest) -> FraudPrediction:
    model = get_fraud_model()
    probability = model.score(payload.model_dump())
    is_fraud = probability >= model.threshold

    return FraudPrediction(
        fraud_probability=probability,
        threshold=model.threshold,
        is_fraud=is_fraud,
        label="Fraud" if is_fraud else "Normal",
    )


@app.post("/predict/credit-risk", response_model=CreditRiskPrediction)
def predict_credit_risk(payload: CreditRiskRequest):
    model = get_credit_risk_model()
    result = model.score(payload.model_dump())
    return result
