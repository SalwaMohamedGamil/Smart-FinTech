import pandas as pd

from api.model_service import get_fraud_model


# Load dataset
df = pd.read_csv("data/fraud_detection/raw/creditcard.csv")

# Select 5 real fraud transactions
fraud_samples = df[df["Class"] == 1].sample(
    5,
    random_state=42
)

# Load trained model
model = get_fraud_model()

detected = 0

print("\nFRAUD DETECTION TEST")
print("-" * 60)

for _, row in fraud_samples.iterrows():

    # Remove target column
    features = row.drop("Class").to_dict()

    # Predict fraud probability
    probability = model.score(features)

    # Apply decision threshold
    prediction = probability >= model.threshold

    if prediction:
        detected += 1

    label = "Fraud" if prediction else "Normal"

    print(f"Probability: {probability:.4f}")
    print(f"Threshold:   {model.threshold:.4f}")
    print(f"Actual:      Fraud")
    print(f"Predicted:   {label}")
    print("-" * 60)

print(f"Fraud detected: {detected}/5")