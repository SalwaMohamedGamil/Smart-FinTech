
# Smart FinTech

## Credit Risk Prediction & Credit Card Fraud Detection

An End-to-End Machine Learning project that builds an integrated FinTech platform for:

- Credit Risk Prediction
- Credit Card Fraud Detection

## Technologies

- Python
- Pandas & NumPy
- Scikit-learn
- LightGBM & XGBoost
- FastAPI
- Streamlit
- Plotly
- Git & GitHub

## Machine Learning Algorithms

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)
- Decision Tree
- Random Forest
- LightGBM & XGBoost (soft-voting blend)
- Class weighting and SMOTE for the imbalanced fraud data

Final models: Random Forest for fraud detection, and a LightGBM + XGBoost blend for credit risk.

## Results

| Metric | Credit Risk | Fraud Detection |
| --- | --- | --- |
| ROC-AUC | 95.10% | 95.78% |
| PR-AUC | 91.17% | 80.79% |
| Precision | 76.06% | 89.47% |
| Recall | 83.57% | 71.58% |
| F1 | 79.64% | 79.53% |
| Decision threshold | 0.165 | 0.542 |

## Project Structure

- data/: Datasets (stored with Git LFS)
- notebooks/: Data analysis and experiments
- src/: Feature engineering and helper code
- api/: FastAPI backend
- frontend/: Streamlit application
- models/: Trained models
- results/: Figures and metric tables

## Running the App

pip install -r requirements.txt
streamlit run frontend/app.py

The app starts the FastAPI service itself, so one command runs everything.

## Note

Predictions are model-based estimates and should support, not replace, human review.
