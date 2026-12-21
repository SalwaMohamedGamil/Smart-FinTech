# Smart FinTech

An end-to-end machine learning platform for consumer lending: it scores loan applications for default risk and flags suspicious credit card transactions, with a FastAPI backend that runs inside the Streamlit app so one process serves the whole platform.

## What the two models do

**Credit risk.** Predicts the probability that a loan applicant will default from borrower and loan attributes: age, income, home ownership, employment length, loan intent, loan grade, loan amount, interest rate, loan-to-income ratio, prior default flag and credit history length. The final model is a soft-voting blend of LightGBM and XGBoost on engineered features. At the decision threshold of 0.165 the application is marked Reject / Review, otherwise Approve.

**Fraud detection.** Predicts the probability that a card transaction is fraudulent from the anonymised transaction features (Time, V1 to V28, Amount). The final model is a Random Forest pipeline with a decision threshold of 0.542.

**Why two separate datasets.** The loan data is application-level tabular data with human-readable fields; the fraud data is transaction-level data whose features are PCA components. They come from different sources, share no key and share no feature space, so they cannot be joined into one table. Each model has its own dataset, preprocessing and saved artifact, and the app exposes them as two sections of one platform.

## Results on held-out test sets

| Metric | Credit risk (LightGBM + XGBoost blend) | Fraud (Random Forest) |
| --- | --- | --- |
| ROC-AUC | 95.10% | 95.78% |
| PR-AUC | 91.17% | 80.79% |
| Precision | 76.06% | 89.47% |
| Recall | 83.57% | 71.58% |
| F1 | 79.64% | 79.53% |
| Accuracy | - | 99.94% |
| Decision threshold | 0.165 | 0.542 |

Credit risk is measured on a held-out test set of 6,484 applications (25,932 used for training). Fraud metrics are measured on a held-out split of the 284,807-transaction dataset. Precision and recall are reported at each model's own threshold, not at 0.5.

## Datasets

- Credit risk: laotse/credit-risk-dataset on Kaggle, 32,581 loan applications, 21.8% defaults.
- Fraud: mlg-ulb/creditcardfraud on Kaggle, 284,807 transactions, 492 fraudulent (0.17%).

Both are stored under data/ through Git LFS.

## Run locally

git lfs install
git clone https://github.com/SalwaMohamedGamil/Smart-FinTech.git
cd Smart-FinTech
git checkout feature/salwa-work
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run frontend/app.py

The app opens on http://localhost:8501. You do not need a second terminal for the backend: frontend/app.py starts the FastAPI service itself on 127.0.0.1:8000 in a background thread the first time it loads, and the page calls it over HTTP. The fraud section reads its sample transactions from data/fraud_detection/raw/creditcard.csv, so both LFS files need to be present.

## API

Base URL http://127.0.0.1:8000 when the app starts the service. Interactive docs are at /docs.

GET /health returns {"status": "Healthy"}.

POST /predict/fraud takes Time, V1 to V28 and Amount, and returns fraud_probability, threshold, is_fraud and label.

POST /predict/credit-risk takes person_age, person_income, person_home_ownership, person_emp_length, loan_intent, loan_grade, loan_amnt, loan_int_rate, loan_percent_income, cb_person_default_on_file and cb_person_cred_hist_length, and returns default_probability, threshold, high_risk and decision.

Allowed values: person_home_ownership is RENT, OWN, MORTGAGE or OTHER; loan_intent is PERSONAL, EDUCATION, MEDICAL, VENTURE, HOMEIMPROVEMENT or DEBTCONSOLIDATION; loan_grade is A to G; cb_person_default_on_file is Y or N.

## Tech stack

Python, pandas, NumPy, scikit-learn, LightGBM, XGBoost, imbalanced-learn, joblib, FastAPI, Pydantic, Uvicorn, Streamlit, Plotly, Jupyter, pytest, Git and GitHub with Git LFS.

## Note

Predictions from both models are statistical estimates, not a substitute for human review.
