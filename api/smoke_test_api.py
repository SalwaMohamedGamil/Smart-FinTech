
import json
import urllib.request

import pandas as pd

FEATURES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
URL = "http://127.0.0.1:8000/predict/fraud"


def post(row):
    payload = {name: float(row[name]) for name in FEATURES}

    request = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )

    with urllib.request.urlopen(request) as response:
        return json.load(response)


def main():
    data = pd.read_csv(
        "data/fraud_detection/raw/creditcard.csv"
    ).drop_duplicates()

    # Select random samples from both classes
    normal_samples = data[data["Class"] == 0].sample(
        n=5, random_state=42
    )

    fraud_samples = data[data["Class"] == 1].sample(
        n=5, random_state=42
    )

    samples = pd.concat([normal_samples, fraud_samples])

    correct = 0
    detected_fraud = 0
    total_fraud = 0

    print("\nFraud Detection API Smoke Test")
    print("-" * 50)

    for index, row in samples.iterrows():
        actual = int(row["Class"])
        result = post(row)

        predicted = int(result["is_fraud"])
        probability = result["fraud_probability"]
        threshold = result["threshold"]

        if predicted == actual:
            correct += 1

        if actual == 1:
            total_fraud += 1
            if predicted == 1:
                detected_fraud += 1

        print(
            f"Actual: {actual} | "
            f"Probability: {probability:.4f} | "
            f"Threshold: {threshold:.4f} | "
            f"Predicted: {predicted}"
        )

    print("-" * 50)
    print(f"Correct predictions: {correct}/10")
    print(f"Fraud detected: {detected_fraud}/{total_fraud}")


if __name__ == "__main__":
    main()
