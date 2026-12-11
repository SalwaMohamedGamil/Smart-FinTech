
from fastapi import FastAPI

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
    return {
        "status": "Healthy"
    }
