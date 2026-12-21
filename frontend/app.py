
import os
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st


# =========================================================
# SMART FINTECH | CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Smart FinTech | Intelligence Dashboard",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parents[1]

FRAUD_DATA_PATH = (
    BASE_DIR / "data" / "fraud_detection" / "raw" / "creditcard.csv"
)

MODEL_ARTIFACT_DIR = (
    BASE_DIR / "notebooks" / "credit_card" / "model_artifacts"
)

FINAL_RESULTS_PATH = MODEL_ARTIFACT_DIR / "final_test_results.csv"
VALIDATION_RESULTS_PATH = MODEL_ARTIFACT_DIR / "validation_model_comparison.csv"
CONFUSION_MATRIX_PATH = MODEL_ARTIFACT_DIR / "final_test_confusion_matrix.csv"
CREDIT_MODEL_CARD_PATH = BASE_DIR / "models" / "model_card.json"

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

import sys as _sys
import threading as _threading
import time as _time

if str(BASE_DIR) not in _sys.path:
    _sys.path.insert(0, str(BASE_DIR))

@st.cache_resource
def _start_local_api():
    import uvicorn
    from api.main import app as _fastapi_app

    server = uvicorn.Server(
        uvicorn.Config(_fastapi_app, host="127.0.0.1", port=8000, log_level="warning")
    )
    _threading.Thread(target=server.run, daemon=True).start()

    for _ in range(60):
        if server.started:
            break
        _time.sleep(0.25)

    return server

_start_local_api()

# =========================================================
# CUSTOM DESIGN
# =========================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: #080F1D;
        color: #F1F5F9;
    }

    [data-testid="stSidebar"] {
        background: #0D1728;
        border-right: 1px solid #1E293B;
    }

    [data-testid="stSidebar"] * {
        color: #E2E8F0;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }

    h1, h2, h3 {
        color: #F8FAFC !important;
        font-weight: 800 !important;
    }

    p, label, span {
        color: #CBD5E1;
    }

    @keyframes heroReveal {
        from { opacity: 0; transform: translateY(22px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    @keyframes heroGradient {
        0%   { background-position: 0% 50%; }
        50%  { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    @keyframes heroGlow {
        0%, 100% { box-shadow: 0 10px 35px rgba(14, 165, 233, 0.08); }
        50%      { box-shadow: 0 14px 42px rgba(20, 184, 166, 0.18); }
    }

    @keyframes heroTextReveal {
        from { opacity: 0; transform: translateY(13px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    .hero {
        position: relative;
        overflow: hidden;
        background: linear-gradient(120deg, #10243D, #123B50, #0D293A, #123B50);
        background-size: 220% 220%;
        border: 1px solid #24516A;
        padding: 32px;
        border-radius: 22px;
        margin-bottom: 25px;
        animation: heroReveal 0.85s ease-out both,
                   heroGradient 14s ease-in-out infinite,
                   heroGlow 6s ease-in-out infinite;
    }

    .hero .section-label {
        animation: heroTextReveal 0.7s 0.15s ease-out both;
    }

    .hero h1 {
        font-size: 34px;
        margin-bottom: 8px;
        animation: heroTextReveal 0.8s 0.28s ease-out both;
    }

    .hero .hero-subtitle {
        color: #E0F2FE;
        font-size: 17px;
        font-weight: 600;
        animation: heroTextReveal 0.8s 0.42s ease-out both;
    }

    .hero .hero-description {
        color: #B8D4E4;
        font-size: 15px;
        animation: heroTextReveal 0.8s 0.56s ease-out both;
    }

    .hero .hero-tags {
        animation: heroTextReveal 0.8s 0.72s ease-out both;
    }

    @media (prefers-reduced-motion: reduce) {
        .hero, .hero .section-label, .hero h1,
        .hero .hero-subtitle, .hero .hero-description, .hero .hero-tags {
            animation: none !important;
        }
    }

    .section-label {
        color: #38BDF8;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
    }

    .metric-card {
        background: linear-gradient(145deg, #111E31, #0D192A);
        border: 1px solid #22334A;
        padding: 20px;
        border-radius: 17px;
        min-height: 120px;
    }

    .metric-title {
        color: #94A3B8;
        font-size: 13px;
        margin-bottom: 10px;
    }

    .metric-value {
        color: #F8FAFC;
        font-size: 27px;
        font-weight: 800;
    }

    .metric-description {
        color: #64748B;
        font-size: 11px;
        margin-top: 7px;
    }

    .info-card {
        background: #101C2D;
        border: 1px solid #24364D;
        padding: 22px;
        border-radius: 17px;
        min-height: 150px;
    }

    .info-card h3 {
        font-size: 18px;
    }

    /* Overview module cards: subtle interactive hover effect */
    .overview-module-card {
        position: relative;
        height: 100%;
        overflow: hidden;
        background: linear-gradient(145deg, #101F32, #0D192A);
        border: 1px solid #243B52;
        border-radius: 18px;
        padding: 22px;
        transition: transform 220ms ease, border-color 220ms ease,
                    box-shadow 220ms ease, background 220ms ease;
        will-change: transform;
    }

    .overview-module-card::before {
        content: "";
        position: absolute;
        inset: 0 auto 0 0;
        width: 3px;
        background: linear-gradient(180deg, #38BDF8, #14B8A6);
        opacity: 0.55;
        transition: opacity 220ms ease, width 220ms ease;
    }

    .overview-module-card:hover {
        transform: translateY(-6px);
        border-color: #2C8295;
        background: linear-gradient(145deg, #142A40, #102536);
        box-shadow: 0 14px 32px rgba(14, 165, 233, 0.13),
                    0 4px 14px rgba(20, 184, 166, 0.08);
    }

    .overview-module-card:hover::before {
        width: 5px;
        opacity: 1;
    }

    .overview-module-card h3 {
        margin-top: 10px;
        transition: color 220ms ease;
    }

    .overview-module-card:hover h3 {
        color: #7DD3FC !important;
    }

    .overview-module-card p {
        color: #A6B6C9;
    }

    @media (prefers-reduced-motion: reduce) {
        .overview-module-card,
        .overview-module-card::before,
        .overview-module-card h3 {
            transition: none !important;
        }
        .overview-module-card:hover {
            transform: none;
        }
    }

    .info-card p {
        color: #94A3B8;
        font-size: 13px;
    }

    .status-online {
        color: #34D399;
        font-weight: 700;
    }

    .status-offline {
        color: #F87171;
        font-weight: 700;
    }

    div[data-testid="stMetric"] {
        background: #111E31;
        border: 1px solid #263950;
        padding: 17px;
        border-radius: 15px;
    }

    div[data-testid="stMetricLabel"] {
        color: #94A3B8;
    }

    div[data-testid="stMetricValue"] {
        color: #F8FAFC;
    }

    .stButton > button {
        background: linear-gradient(90deg, #0EA5E9, #0D9488);
        color: white;
        border: none;
        border-radius: 10px;
        font-weight: 700;
        padding: 10px 20px;
        width: 100%;
    }

    .stButton > button:hover {
        border: 1px solid #38BDF8;
        color: white;
    }

    .stDownloadButton > button {
        background: #17283D;
        color: #E2E8F0;
        border: 1px solid #334155;
        border-radius: 10px;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid #263950;
        border-radius: 12px;
    }

    hr {
        border-color: #263950;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# REUSABLE FUNCTIONS
# =========================================================

@st.cache_data
def load_fraud_data():
    if not FRAUD_DATA_PATH.exists():
        return None

    return pd.read_csv(FRAUD_DATA_PATH)


@st.cache_data
def load_credit_data():
    """Locate and load the Credit Risk dataset using its required columns."""
    required_columns = {"loan_status", "loan_amnt", "person_income"}

    candidates = [
        BASE_DIR / "data" / "credit_risk" / "raw" / "credit_risk_dataset.csv",
        BASE_DIR / "data" / "credit_risk" / "raw" / "credit_risk.csv",
        BASE_DIR / "data" / "credit_risk_dataset.csv",
        BASE_DIR / "data" / "credit_risk.csv",
    ]

    # Check the expected locations first.
    for path in candidates:
        if path.exists():
            try:
                data = pd.read_csv(path)
                if required_columns.issubset(data.columns):
                    return data
            except (OSError, pd.errors.ParserError, UnicodeDecodeError):
                continue

    # If the filename differs, identify the dataset by its column names.
    data_dir = BASE_DIR / "data"
    if data_dir.exists():
        for path in data_dir.rglob("*.csv"):
            if path.resolve() == FRAUD_DATA_PATH.resolve():
                continue
            try:
                preview = pd.read_csv(path, nrows=5)
                if required_columns.issubset(preview.columns):
                    return pd.read_csv(path)
            except (OSError, pd.errors.ParserError, UnicodeDecodeError, ValueError):
                continue

    return None


def metric_card(title, value, description=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">{title}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-description">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_title(title, subtitle=None):
    st.markdown(f"## {title}")

    if subtitle:
        st.caption(subtitle)


def check_api():
    try:
        response = requests.get(f"{API_URL}/health", timeout=3)

        if response.status_code == 200:
            return True

        return False

    except requests.RequestException:
        return False


def format_percentage(value):
    try:
        value = float(value)

        if value > 1:
            value = value / 100

        return f"{value:.2%}"

    except (ValueError, TypeError):
        return "N/A"


def normalize_metric(value):
    try:
        value = float(value)

        if value > 1:
            value = value / 100

        return value

    except (ValueError, TypeError):
        return None


def get_result_value(result, possible_keys, default=None):
    for key in possible_keys:
        if key in result and result[key] is not None:
            return result[key]

    return default


def read_model_results():
    if not FINAL_RESULTS_PATH.exists():
        return None

    try:
        results = pd.read_csv(FINAL_RESULTS_PATH)

        if results.empty:
            return None

        return results

    except Exception:
        return None


def read_confusion_matrix():
    if not CONFUSION_MATRIX_PATH.exists():
        return None

    try:
        matrix = pd.read_csv(CONFUSION_MATRIX_PATH, index_col=0)

        if matrix.shape != (2, 2):
            return None

        return matrix

    except Exception:
        return None


@st.cache_data
def read_validation_results():
    if not VALIDATION_RESULTS_PATH.exists():
        return None

    try:
        results = pd.read_csv(VALIDATION_RESULTS_PATH)
        return None if results.empty else results
    except Exception:
        return None


@st.cache_data
def read_credit_model_card():
    if not CREDIT_MODEL_CARD_PATH.exists():
        return None

    try:
        with open(CREDIT_MODEL_CARD_PATH, "r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return None


def metric_as_percentage(value):
    try:
        number = float(value)
        if number > 1:
            number /= 100
        return f"{number:.2%}"
    except (TypeError, ValueError):
        return "N/A"


def apply_dark_chart_layout(fig, height=380):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#E2E8F0",
        height=height,
        margin=dict(t=55, b=35, l=25, r=25),
    )
    return fig


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:

    st.markdown(
        """
        <div style="padding: 12px 0 25px 0;">
            <div style="font-size: 28px; font-weight: 800; color: #38BDF8;">
                💠 Smart FinTech
            </div>
            <div style="color: #64748B; font-size: 12px;">
                Financial Intelligence Platform
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Fraud Detection",
            "Credit Risk",
            "Model Insights",
            "Unified Financial Intelligence",
            "About",
        ],
    )

    st.divider()

    api_online = check_api()

    if api_online:
        st.markdown(
            '<p class="status-online">● API Connected</p>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<p class="status-offline">● API Disconnected</p>',
            unsafe_allow_html=True,
        )

    st.caption("Smart FinTech | Machine Learning")


# =========================================================
# LOAD DATA
# =========================================================

df = load_fraud_data()
credit_df = load_credit_data()


# =========================================================
# OVERVIEW PAGE
# =========================================================

if page == "Overview":

    # Model artifact availability is checked locally; API availability is checked above.
    fraud_model_path = MODEL_ARTIFACT_DIR / "best_fraud_detection_pipeline.joblib"
    credit_model_path = BASE_DIR / "models" / "credit_risk_model.joblib"
    fraud_model_ready = fraud_model_path.exists()
    credit_model_ready = credit_model_path.exists()
    dataset_ready = df is not None and {"Class"}.issubset(df.columns)

    st.markdown(
        """
        <div class="hero">
            <div class="section-label">FINANCIAL TECHNOLOGY • MACHINE LEARNING</div>
            <h1>Smart FinTech</h1>
            <p class="hero-subtitle">
                AI-Powered Financial Intelligence
            </p>
            <p class="hero-description">
                A unified machine learning platform for detecting suspicious
                credit-card transactions and assessing loan default risk.
                Turn financial data into clearer, data-driven risk insights.
            </p>
            <div class="hero-tags" style="display:flex; flex-wrap:wrap; gap:10px; margin-top:20px;">
                <span style="background:#123B50; border:1px solid #28627A; padding:7px 12px; border-radius:20px; color:#BAE6FD; font-size:12px;">Fraud Detection</span>
                <span style="background:#123B50; border:1px solid #28627A; padding:7px 12px; border-radius:20px; color:#BAE6FD; font-size:12px;">Credit Risk Assessment</span>
                <span style="background:#123B50; border:1px solid #28627A; padding:7px 12px; border-radius:20px; color:#BAE6FD; font-size:12px;">Model Analytics</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section_title(
        "Platform Overview",
        "A snapshot of the fraud dataset powering the platform's transaction analysis.",
    )

    if dataset_ready:
        total_transactions = len(df)
        fraud_cases = int((df["Class"] == 1).sum())
        normal_cases = int((df["Class"] == 0).sum())
        fraud_rate = fraud_cases / total_transactions if total_transactions else 0

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            metric_card("Total Transactions", f"{total_transactions:,}", "Dataset records")
        with c2:
            metric_card("Fraud Cases", f"{fraud_cases:,}", "Potential fraudulent transactions")
        with c3:
            metric_card("Normal Transactions", f"{normal_cases:,}", "Legitimate transactions")
        with c4:
            metric_card("Fraud Rate", f"{fraud_rate:.3%}", "Share of fraud cases")
    else:
        st.warning("Fraud dataset is unavailable or does not contain the required Class column.")

    st.markdown("---")
    section_title("Platform Modules", "Explore the core services available in Smart FinTech.")

    module_col1, module_col2 = st.columns(2, gap="large")
    with module_col1:
        st.markdown(
            """
            <div class="overview-module-card" style="min-height:190px;">
                <div style="font-size:27px;">💳</div>
                <h3>Fraud Detection</h3>
                <p>Evaluate transaction patterns and identify potentially fraudulent credit-card activity using a trained classification pipeline.</p>
                <p><b>Engine:</b> Random Forest • <b>Service:</b> FastAPI</p>
            </div>
            """, unsafe_allow_html=True,
        )
    with module_col2:
        st.markdown(
            """
            <div class="overview-module-card" style="min-height:190px;">
                <div style="font-size:27px;">🏦</div>
                <h3>Credit Risk Assessment</h3>
                <p>Assess loan applicant profiles and estimate the probability of borrower default to support risk-aware lending decisions.</p>
                <p><b>Engine:</b> LightGBM + XGBoost Blend • <b>Service:</b> FastAPI</p>
            </div>
            """, unsafe_allow_html=True,
        )

    module_col3, module_col4 = st.columns(2, gap="large")
    with module_col3:
        st.markdown(
            """
            <div class="overview-module-card" style="min-height:165px;">
                <div style="font-size:27px;">📊</div>
                <h3>Model Insights</h3>
                <p>Explore transaction behavior, dataset patterns, validation comparisons, and final model evaluation metrics.</p>
            </div>
            """, unsafe_allow_html=True,
        )
    with module_col4:
        st.markdown(
            """
            <div class="overview-module-card" style="min-height:165px;">
                <div style="font-size:27px;">⚙️</div>
                <h3>Intelligence Engine</h3>
                <p>A FastAPI backend connects the Streamlit interface to the trained machine learning pipelines for real-time predictions.</p>
            </div>
            """, unsafe_allow_html=True,
        )

    st.markdown("---")
    section_title("Model Intelligence Highlights", "A quick view of the reported evaluation results.")

    highlight_col1, highlight_col2, highlight_col3 = st.columns(3)
    with highlight_col1:
        metric_card("Fraud Recall", "71.58%", "Final held-out test set")
    with highlight_col2:
        metric_card("Fraud Precision", "89.47%", "Final held-out test set")
    with highlight_col3:
        metric_card("Credit Risk ROC-AUC", "95.10%", "Credit Risk model card")
    st.caption("Metrics are reported evaluation results. They are not guarantees of future model performance.")

    st.markdown("---")
    section_title("How the Platform Works", "A simple view of the prediction workflow.")
    flow1, flow2, flow3, flow4 = st.columns([1, 0.25, 1, 0.25])
    with flow1:
        st.markdown("<div class='info-card' style='text-align:center; min-height:115px;'><div style='font-size:25px;'>🖥️</div><b>Streamlit Frontend</b><p>User inputs & results</p></div>", unsafe_allow_html=True)
    with flow2:
        st.markdown("<div style='text-align:center; padding-top:35px; color:#38BDF8; font-size:25px;'>→</div>", unsafe_allow_html=True)
    with flow3:
        st.markdown("<div class='info-card' style='text-align:center; min-height:115px;'><div style='font-size:25px;'>🔌</div><b>FastAPI Backend</b><p>Validation & routing</p></div>", unsafe_allow_html=True)
    with flow4:
        st.markdown("<div style='text-align:center; padding-top:35px; color:#38BDF8; font-size:25px;'>→</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='info-card' style='text-align:center; margin-top:10px;'><div style='font-size:25px;'>🧠</div><b>Machine Learning Pipelines</b><p>Fraud probability • Default probability • Risk classification</p></div>",
        unsafe_allow_html=True,
    )

    st.markdown("---")
    section_title("System Status", "Live API check and local project artifact availability.")

    status_items = [
        ("FastAPI Service", api_online, "API health endpoint"),
        ("Fraud Dataset", dataset_ready, "Transaction dataset"),
        ("Fraud Model", fraud_model_ready, "Saved Random Forest pipeline"),
        ("Credit Risk Model", credit_model_ready, "Saved credit risk pipeline"),
    ]
    status_cols = st.columns(4)
    for col, (label, is_ready, detail) in zip(status_cols, status_items):
        status_color = "#34D399" if is_ready else "#F87171"
        status_text = "Available" if is_ready else "Unavailable"
        with col:
            st.markdown(
                f"""
                <div class="metric-card" style="min-height:105px;">
                    <div class="metric-title">{label}</div>
                    <div style="color:{status_color}; font-size:19px; font-weight:800;">● {status_text}</div>
                    <div class="metric-description">{detail}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
    st.caption("Smart FinTech • Financial Intelligence Platform • Machine Learning & Risk Analytics")


# =========================================================
# FRAUD DETECTION PAGE
# =========================================================

elif page == "Fraud Detection":

    st.markdown(
        """
        <div class="hero">
            <div class="section-label">MACHINE LEARNING • FINANCIAL SECURITY</div>
            <h1>Credit Card Fraud Detection</h1>
            <p>
                Analyze a transaction and estimate its fraud probability
                using the trained machine learning pipeline.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if df is None:
        st.error("Fraud dataset not found. Check the dataset path.")
        st.stop()

    st.info(
        "Load a real transaction sample or manually enter transaction features."
    )

    input_mode = st.radio(
        "Input Method",
        ["Load Dataset Sample", "Manual Input"],
        horizontal=True,
    )

    transaction = {}

    if input_mode == "Load Dataset Sample":

        sample_type = st.selectbox(
            "Choose transaction type",
            ["Normal Transaction", "Fraud Transaction"],
        )

        target_class = 0 if sample_type == "Normal Transaction" else 1

        available_samples = df[df["Class"] == target_class]

        if available_samples.empty:
            st.error("No records found for this class.")
            st.stop()

        sample_index = st.number_input(
            "Dataset row index",
            min_value=0,
            max_value=len(available_samples) - 1,
            value=0,
            step=1,
        )

        selected_row = available_samples.iloc[int(sample_index)]

        transaction = selected_row.drop(labels=["Class"]).to_dict()

        st.success(f"{sample_type} sample loaded.")

        st.caption(
            f"Actual dataset label: {'Fraud' if target_class == 1 else 'Normal'}"
        )

        with st.expander("View selected transaction features"):
            st.json(transaction)

    else:

        st.subheader("Transaction Information")

        col1, col2 = st.columns(2)

        with col1:
            time_value = st.number_input(
                "Time",
                min_value=0.0,
                value=0.0,
            )

        with col2:
            amount_value = st.number_input(
                "Amount",
                min_value=0.0,
                value=100.0,
            )

        transaction = {
            "Time": time_value,
            "Amount": amount_value,
        }

        st.subheader("Anonymized PCA Features")

        st.caption(
            "V1–V28 are anonymized numerical features from the dataset."
        )

        for start in range(1, 29, 4):

            cols = st.columns(4)

            for index, col in enumerate(cols):

                feature_number = start + index

                if feature_number <= 28:

                    feature_name = f"V{feature_number}"

                    with col:
                        transaction[feature_name] = st.number_input(
                            feature_name,
                            value=0.0,
                            key=f"fraud_{feature_name}",
                            format="%.6f",
                        )

    st.markdown("---")

    if st.button("Analyze Transaction", use_container_width=True):

        if not api_online:
            st.error(
                "API is not connected. Start FastAPI before making predictions."
            )

        else:

            try:

                with st.spinner("Analyzing transaction..."):

                    payload = {
                        "Time": float(transaction["Time"]),
                        "Amount": float(transaction["Amount"]),
                    }

                    for i in range(1, 29):
                        payload[f"V{i}"] = float(
                            transaction[f"V{i}"]
                        )

                    response = requests.post(
                        f"{API_URL}/predict/fraud",
                        json=payload,
                        timeout=30,
                    )

                if response.status_code == 200:

                    result = response.json()

                    probability = get_result_value(
                        result,
                        [
                            "fraud_probability",
                            "probability",
                            "fraud_prob",
                        ],
                    )

                    prediction = get_result_value(
                        result,
                        [
                            "prediction",
                            "is_fraud",
                            "fraud",
                        ],
                    )

                    threshold = get_result_value(
                        result,
                        [
                            "threshold",
                            "decision_threshold",
                        ],
                        0.5,
                    )

                    if probability is not None:
                        probability = float(probability)

                        if probability > 1:
                            probability /= 100

                    threshold = float(threshold)

                    if isinstance(prediction, str):
                        prediction = prediction.lower() in [
                            "1",
                            "true",
                            "fraud",
                            "yes",
                        ]

                    elif prediction is None and probability is not None:
                        prediction = probability >= threshold

                    elif prediction is not None:
                        prediction = bool(prediction)

                    st.markdown("---")
                    st.subheader("Prediction Results")

                    if probability is not None:

                        col1, col2, col3 = st.columns(3)

                        with col1:
                            st.metric(
                                "Fraud Probability",
                                f"{probability:.2%}",
                            )

                        with col2:
                            st.metric(
                                "Decision Threshold",
                                f"{threshold:.2%}",
                            )

                        with col3:
                            st.metric(
                                "Prediction",
                                "FRAUD" if prediction else "NORMAL",
                            )

                        fig = go.Figure(
                            go.Indicator(
                                mode="gauge+number",
                                value=probability * 100,
                                number={"suffix": "%"},
                                title={"text": "Fraud Probability"},
                                gauge={
                                    "axis": {"range": [0, 100]},
                                    "bar": {"color": "#38BDF8"},
                                    "steps": [
                                        {
                                            "range": [0, threshold * 100],
                                            "color": "#123B50",
                                        },
                                        {
                                            "range": [
                                                threshold * 100,
                                                100,
                                            ],
                                            "color": "#44252D",
                                        },
                                    ],
                                    "threshold": {
                                        "line": {"color": "#F87171", "width": 4},
                                        "thickness": 0.8,
                                        "value": threshold * 100,
                                    },
                                },
                            )
                        )

                        fig.update_layout(
                            height=300,
                            paper_bgcolor="rgba(0,0,0,0)",
                            font_color="#E2E8F0",
                            margin=dict(t=60, b=20, l=30, r=30),
                        )

                        st.plotly_chart(fig, use_container_width=True)

                    else:
                        st.json(result)

                    if prediction:
                        st.error(
                            "⚠️ The model classified this transaction as potentially fraudulent."
                        )
                    else:
                        st.success(
                            "✅ The model classified this transaction as normal."
                        )

                    with st.expander("View API response"):
                        st.json(result)

                else:
                    st.error(
                        f"API Error {response.status_code}: {response.text}"
                    )

            except requests.RequestException as error:
                st.error(f"Could not connect to API: {error}")

            except Exception as error:
                st.error(f"Prediction error: {error}")


# =========================================================
# CREDIT RISK PAGE
# =========================================================

elif page == "Credit Risk":

    # -----------------------------------------------------
    # CREDIT RISK | HERO
    # -----------------------------------------------------

    st.markdown(
        """
        <div class="hero">
            <div class="section-label">CREDIT INTELLIGENCE • RISK MANAGEMENT</div>
            <h1>🏦 Credit Risk Assessment</h1>
            <p>
                Evaluate borrower profiles, assess loan affordability,
                and estimate the probability of loan default.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Model operating point from the saved Credit Risk model card.
    DEFAULT_CREDIT_THRESHOLD = 0.165

    st.markdown(
        """
        <div class="info-card">
            <h3>📌 Credit Intelligence Engine</h3>
            <p>
                Enter the applicant and loan details below. The platform sends
                the validated profile to the Credit Risk prediction API and
                displays the model's estimated default probability.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # -----------------------------------------------------
    # BORROWER INPUT FORM
    # -----------------------------------------------------

    section_title(
        "Borrower & Loan Profile",
        "Complete the applicant information to generate a credit risk assessment.",
    )

    with st.form("credit_risk_form", clear_on_submit=False):

        st.markdown("#### 👤 Borrower Information")
        borrower_col1, borrower_col2, borrower_col3 = st.columns(3)

        with borrower_col1:
            age = st.number_input(
                "Borrower Age",
                min_value=18,
                max_value=100,
                value=26,
                step=1,
            )
            income = st.number_input(
                "Annual Income ($)",
                min_value=1,
                max_value=10_000_000,
                value=45000,
                step=1000,
            )

        with borrower_col2:
            employment = st.number_input(
                "Employment Length (Years)",
                min_value=0,
                max_value=60,
                value=2,
                step=1,
            )
            home = st.selectbox(
                "Home Ownership",
                ["RENT", "OWN", "MORTGAGE", "OTHER"],
            )

        with borrower_col3:
            default_history = st.selectbox(
                "Previous Credit Default",
                ["N", "Y"],
                format_func=lambda x: "No" if x == "N" else "Yes",
            )
            credit_history = st.number_input(
                "Credit History Length (Years)",
                min_value=0,
                max_value=80,
                value=3,
                step=1,
            )

        st.markdown("---")
        st.markdown("#### 💳 Loan Details")

        loan_col1, loan_col2, loan_col3 = st.columns(3)

        with loan_col1:
            loan_amount = st.number_input(
                "Loan Amount ($)",
                min_value=500,
                max_value=1_000_000,
                value=9000,
                step=500,
            )
            interest_rate = st.number_input(
                "Interest Rate (%)",
                min_value=0.0,
                max_value=100.0,
                value=11.5,
                step=0.25,
                format="%.2f",
            )

        with loan_col2:
            grade = st.selectbox(
                "Loan Grade",
                ["A", "B", "C", "D", "E", "F", "G"],
            )
            intent = st.selectbox(
                "Loan Purpose",
                [
                    "PERSONAL",
                    "EDUCATION",
                    "MEDICAL",
                    "VENTURE",
                    "HOMEIMPROVEMENT",
                    "DEBTCONSOLIDATION",
                ],
            )

        loan_to_income = loan_amount / income if income > 0 else 0.0

        with loan_col3:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">LOAN-TO-INCOME RATIO</div>
                    <div class="metric-value">{loan_to_income:.1%}</div>
                    <div class="metric-description">
                        Loan amount divided by annual income
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption("Calculated automatically from the entered values.")

        st.markdown("<br>", unsafe_allow_html=True)

        analyze_credit = st.form_submit_button(
            "🔍  Analyze Credit Risk",
            use_container_width=True,
            type="primary",
        )

    # -----------------------------------------------------
    # PREDICTION REQUEST
    # -----------------------------------------------------

    if analyze_credit:

        if income <= 0:
            st.error("Annual income must be greater than zero.")

        elif loan_to_income > 1:
            st.warning(
                "The requested loan is greater than the applicant's annual income. "
                "You can still assess the profile, but review the entered amount."
            )

        elif not api_online:
            st.error(
                "Credit Risk API is offline. Start FastAPI and try again."
            )

        else:
            credit_payload = {
                "person_age": int(age),
                "person_income": float(income),
                "person_home_ownership": home,
                "person_emp_length": float(employment),
                "loan_intent": intent,
                "loan_grade": grade,
                "loan_amnt": float(loan_amount),
                "loan_int_rate": float(interest_rate),
                "loan_percent_income": float(loan_to_income),
                "cb_person_default_on_file": default_history,
                "cb_person_cred_hist_length": int(credit_history),
            }

            try:
                with st.spinner("Evaluating borrower profile with the Credit Risk model..."):
                    credit_response = requests.post(
                        f"{API_URL}/predict/credit-risk",
                        json=credit_payload,
                        timeout=30,
                    )

                if credit_response.status_code != 200:
                    st.error(
                        f"Credit Risk API Error {credit_response.status_code}"
                    )
                    try:
                        st.json(credit_response.json())
                    except ValueError:
                        st.code(credit_response.text)

                else:
                    credit_result = credit_response.json()

                    raw_probability = get_result_value(
                        credit_result,
                        [
                            "default_probability",
                            "probability",
                            "default_prob",
                            "risk_probability",
                        ],
                    )

                    if raw_probability is None:
                        st.error(
                            "The API response does not contain a default probability."
                        )
                        with st.expander("View API response"):
                            st.json(credit_result)

                    else:
                        probability = float(raw_probability)
                        if probability > 1:
                            probability /= 100
                        probability = min(max(probability, 0.0), 1.0)

                        raw_threshold = get_result_value(
                            credit_result,
                            ["threshold", "decision_threshold"],
                            DEFAULT_CREDIT_THRESHOLD,
                        )
                        threshold = float(raw_threshold)
                        if threshold > 1:
                            threshold /= 100

                        raw_high_risk = get_result_value(
                            credit_result,
                            ["high_risk", "is_high_risk"],
                        )

                        if isinstance(raw_high_risk, str):
                            high_risk = raw_high_risk.strip().lower() in (
                                "true", "1", "yes", "high", "high risk", "reject"
                            )
                        elif raw_high_risk is None:
                            high_risk = probability >= threshold
                        else:
                            high_risk = bool(raw_high_risk)

                        decision = get_result_value(
                            credit_result,
                            ["decision", "risk_level", "classification"],
                            "High Risk" if high_risk else "Low Risk",
                        )

                        # -------------------------------------------------
                        # RESULT HEADER + KPI CARDS
                        # -------------------------------------------------

                        st.markdown("---")
                        section_title(
                            "Credit Risk Assessment Results",
                            "Prediction generated by the connected Credit Risk model.",
                        )

                        result_col1, result_col2, result_col3 = st.columns(3)

                        with result_col1:
                            metric_card(
                                "DEFAULT PROBABILITY",
                                f"{probability:.2%}",
                                "Estimated probability of loan default",
                            )

                        with result_col2:
                            metric_card(
                                "MODEL THRESHOLD",
                                f"{threshold:.2%}",
                                "Configured decision threshold",
                            )

                        with result_col3:
                            metric_card(
                                "RISK CLASSIFICATION",
                                "HIGH RISK" if high_risk else "LOW RISK",
                                str(decision).replace("_", " ").title(),
                            )

                        st.markdown("<br>", unsafe_allow_html=True)

                        # -------------------------------------------------
                        # GAUGE + DECISION INTERPRETATION
                        # -------------------------------------------------

                        gauge_col, interpretation_col = st.columns(
                            [1.15, 1],
                            gap="large",
                        )

                        with gauge_col:
                            st.markdown("#### Default Probability Indicator")

                            gauge = go.Figure(
                                go.Indicator(
                                    mode="gauge+number",
                                    value=probability * 100,
                                    number={
                                        "suffix": "%",
                                        "font": {"size": 38, "color": "#F8FAFC"},
                                    },
                                    title={
                                        "text": "Estimated Default Probability",
                                        "font": {"size": 15, "color": "#CBD5E1"},
                                    },
                                    gauge={
                                        "axis": {
                                            "range": [0, 100],
                                            "ticksuffix": "%",
                                            "tickcolor": "#94A3B8",
                                        },
                                        "bar": {
                                            "color": "#F87171" if high_risk else "#2DD4BF",
                                            "thickness": 0.28,
                                        },
                                        "bgcolor": "#111E31",
                                        "borderwidth": 1,
                                        "bordercolor": "#263950",
                                        "steps": [
                                            {
                                                "range": [0, threshold * 100],
                                                "color": "#123B50",
                                            },
                                            {
                                                "range": [threshold * 100, 100],
                                                "color": "#44252D",
                                            },
                                        ],
                                        "threshold": {
                                            "line": {
                                                "color": "#FBBF24",
                                                "width": 4,
                                            },
                                            "thickness": 0.8,
                                            "value": threshold * 100,
                                        },
                                    },
                                )
                            )

                            gauge.update_layout(
                                height=330,
                                paper_bgcolor="rgba(0,0,0,0)",
                                font_color="#E2E8F0",
                                margin=dict(t=65, b=20, l=25, r=25),
                            )

                            st.plotly_chart(gauge, use_container_width=True)

                            st.caption(
                                f"Yellow marker = model decision threshold ({threshold:.2%})."
                            )

                        with interpretation_col:
                            st.markdown("#### Model Decision")

                            if high_risk:
                                st.markdown(
                                    """
                                    <div style="
                                        background:linear-gradient(145deg,#3A202B,#211927);
                                        border:1px solid #7F3545;
                                        border-radius:18px;
                                        padding:24px;
                                        min-height:190px;">
                                        <div style="font-size:13px;color:#FDA4AF;
                                            font-weight:700;letter-spacing:1.5px;">
                                            ⚠ HIGH DEFAULT RISK
                                        </div>
                                        <div style="font-size:25px;font-weight:800;
                                            color:#FFF1F2;margin:12px 0;">
                                            Above decision threshold
                                        </div>
                                        <div style="font-size:14px;color:#FECdd3;">
                                            The estimated default probability meets
                                            or exceeds the configured model threshold.
                                        </div>
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )
                            else:
                                st.markdown(
                                    """
                                    <div style="
                                        background:linear-gradient(145deg,#103A3A,#102B35);
                                        border:1px solid #167C70;
                                        border-radius:18px;
                                        padding:24px;
                                        min-height:190px;">
                                        <div style="font-size:13px;color:#5EEAD4;
                                            font-weight:700;letter-spacing:1.5px;">
                                            ✓ LOWER DEFAULT RISK
                                        </div>
                                        <div style="font-size:25px;font-weight:800;
                                            color:#ECFEFF;margin:12px 0;">
                                            Below decision threshold
                                        </div>
                                        <div style="font-size:14px;color:#B6E8E4;">
                                            The estimated default probability is
                                            below the configured model threshold.
                                        </div>
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )

                            st.markdown("<br>", unsafe_allow_html=True)
                            st.markdown("**Assessment Summary**")
                            st.write(
                                f"- Applicant age: **{age} years**"
                            )
                            st.write(
                                f"- Annual income: **${income:,.0f}**"
                            )
                            st.write(
                                f"- Requested loan: **${loan_amount:,.0f}**"
                            )
                            st.write(
                                f"- Loan-to-income ratio: **{loan_to_income:.1%}**"
                            )
                            st.write(
                                f"- Loan grade: **{grade}**"
                            )

                        st.markdown("---")

                        # -------------------------------------------------
                        # MODEL DETAILS + RAW RESPONSE
                        # -------------------------------------------------

                        detail_col1, detail_col2 = st.columns(2)

                        with detail_col1:
                            st.markdown("#### ⚙️ Model Configuration")
                            st.markdown(
                                f"""
                                <div class="info-card">
                                    <p><b>Model:</b> Credit Risk Classification Pipeline</p>
                                    <p><b>Decision threshold:</b> {threshold:.3f}</p>
                                    <p><b>Decision rule:</b> High Risk when probability
                                    is greater than or equal to the threshold.</p>
                                    <p><b>API endpoint:</b> <code>/predict/credit-risk</code></p>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                        with detail_col2:
                            st.markdown("#### 🛡️ Responsible Use")
                            st.markdown(
                                """
                                <div class="info-card">
                                    <p>
                                        This result is a model-based risk estimate
                                        intended to support analysis.
                                    </p>
                                    <p>
                                        It should not be treated as the sole basis
                                        for approving or rejecting a loan.
                                    </p>
                                    <p>
                                        Review the applicant's complete financial
                                        circumstances before making a lending decision.
                                    </p>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                        with st.expander("View submitted data and full API response"):
                            st.markdown("**Submitted borrower profile**")
                            st.json(credit_payload)
                            st.markdown("**API response**")
                            st.json(credit_result)

            except requests.RequestException as error:
                st.error(f"Could not connect to Credit Risk API: {error}")

            except (KeyError, TypeError, ValueError) as error:
                st.error(f"Could not interpret the Credit Risk API response: {error}")
                if "credit_response" in locals():
                    try:
                        st.json(credit_response.json())
                    except ValueError:
                        st.code(credit_response.text)

    else:
        st.markdown("---")
        st.markdown(
            """
            <div style="
                background:#101C2D;
                border:1px solid #24364D;
                border-radius:16px;
                padding:20px;">
                <div style="font-size:16px;font-weight:700;color:#E2E8F0;">
                    📊 Ready for Credit Assessment
                </div>
                <div style="font-size:13px;color:#94A3B8;margin-top:8px;">
                    Complete the borrower and loan profile, then select
                    <b>Analyze Credit Risk</b> to view the model prediction.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# =========================================================
# MODEL INSIGHTS PAGE
# =========================================================

elif page == "Model Insights":

    st.markdown(
        """
        <div class="hero">
            <div class="section-label">DATA ANALYTICS • MODEL INTELLIGENCE</div>
            <h1>Model Insights & Analytics</h1>
            <p>
                Explore fraud patterns, transaction behavior, validation results,
                and final evaluation metrics for both intelligence modules.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # =====================================================
    # FRAUD DATASET ANALYTICS
    # =====================================================
    section_title(
        "Credit Card Fraud Dataset",
        "Exploratory analysis of transaction records and class distribution.",
    )

    if df is None:
        st.warning(
            "Fraud dataset was not found. Fraud data charts are unavailable, "
            "but model evaluation summaries can still be viewed below."
        )
    else:
        required_columns = {"Class", "Amount", "Time"}
        if not required_columns.issubset(df.columns):
            st.error(
                "The fraud dataset is missing one or more required columns: "
                "Class, Amount, or Time."
            )
        else:
            total_transactions = len(df)
            fraud_cases = int((df["Class"] == 1).sum())
            normal_cases = int((df["Class"] == 0).sum())
            fraud_rate = fraud_cases / total_transactions if total_transactions else 0

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Transactions", f"{total_transactions:,}")
            c2.metric("Fraud Cases", f"{fraud_cases:,}")
            c3.metric("Normal Transactions", f"{normal_cases:,}")
            c4.metric("Fraud Rate", f"{fraud_rate:.3%}")

            st.markdown("---")
            section_title("Transaction Class Distribution")

            pie_data = pd.DataFrame({
                "Transaction Type": ["Normal", "Fraud"],
                "Count": [normal_cases, fraud_cases],
            })
            col1, col2 = st.columns(2)

            with col1:
                fig = px.pie(
                    pie_data,
                    names="Transaction Type",
                    values="Count",
                    hole=0.62,
                    title="Normal vs Fraud Share",
                    color="Transaction Type",
                    color_discrete_map={
                        "Normal": "#0EA5E9",
                        "Fraud": "#F87171",
                    },
                )
                apply_dark_chart_layout(fig, 350)
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                fig = px.bar(
                    pie_data,
                    x="Transaction Type",
                    y="Count",
                    color="Transaction Type",
                    text_auto=True,
                    title="Transaction Volume",
                    color_discrete_map={
                        "Normal": "#0EA5E9",
                        "Fraud": "#F87171",
                    },
                )
                fig.update_layout(showlegend=False)
                apply_dark_chart_layout(fig, 350)
                st.plotly_chart(fig, use_container_width=True)

            st.markdown("---")
            section_title(
                "Transaction Amount Analysis",
                "Compare transaction amounts across normal and fraudulent records.",
            )

            amount_type = st.radio(
                "Transaction category",
                ["All Transactions", "Normal Transactions", "Fraud Transactions"],
                horizontal=True,
                key="insights_amount_type",
            )
            if amount_type == "Normal Transactions":
                amount_df = df[df["Class"] == 0]
            elif amount_type == "Fraud Transactions":
                amount_df = df[df["Class"] == 1]
            else:
                amount_df = df

            fig = px.histogram(
                amount_df,
                x="Amount",
                nbins=50,
                title=f"Amount Distribution — {amount_type}",
                color_discrete_sequence=["#0EA5E9"],
            )
            fig.update_layout(
                xaxis_title="Transaction Amount",
                yaxis_title="Number of Transactions",
            )
            apply_dark_chart_layout(fig, 400)
            st.plotly_chart(fig, use_container_width=True)

            normal_amount = df.loc[df["Class"] == 0, "Amount"]
            fraud_amount = df.loc[df["Class"] == 1, "Amount"]
            st.markdown("#### Financial Behavior Summary")
            c1, c2, c3 = st.columns(3)
            c1.metric("Average Normal Amount", f"{normal_amount.mean():,.2f}")
            c2.metric("Average Fraud Amount", f"{fraud_amount.mean():,.2f}")
            c3.metric(
                "Maximum Fraud Amount",
                f"{fraud_amount.max():,.2f}" if not fraud_amount.empty else "N/A",
            )

            st.markdown("---")
            section_title(
                "Fraud Time Analysis",
                "Transaction volume and fraud rate by elapsed hour in the dataset.",
            )

            time_df = df[["Time", "Class"]].copy()
            # The dataset's Time feature is elapsed seconds, not wall-clock time.
            time_df["Elapsed Hour"] = (time_df["Time"] // 3600).astype(int)
            hourly_data = (
                time_df.groupby("Elapsed Hour")
                .agg(
                    Total_Transactions=("Class", "count"),
                    Fraud_Cases=("Class", "sum"),
                )
                .reset_index()
            )
            hourly_data["Normal_Cases"] = (
                hourly_data["Total_Transactions"] - hourly_data["Fraud_Cases"]
            )
            hourly_data["Fraud_Rate"] = (
                hourly_data["Fraud_Cases"]
                / hourly_data["Total_Transactions"].replace(0, np.nan)
            )

            col1, col2 = st.columns(2)
            with col1:
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=hourly_data["Elapsed Hour"],
                    y=hourly_data["Normal_Cases"],
                    mode="lines",
                    name="Normal",
                    line=dict(color="#0EA5E9", width=3),
                ))
                fig.add_trace(go.Scatter(
                    x=hourly_data["Elapsed Hour"],
                    y=hourly_data["Fraud_Cases"],
                    mode="lines",
                    name="Fraud",
                    line=dict(color="#F87171", width=3),
                ))
                fig.update_layout(
                    title="Transaction Volume by Elapsed Hour",
                    xaxis_title="Elapsed Hour",
                    yaxis_title="Number of Transactions",
                )
                apply_dark_chart_layout(fig)
                st.plotly_chart(fig, use_container_width=True)

            with col2:
                fig = px.line(
                    hourly_data,
                    x="Elapsed Hour",
                    y="Fraud_Rate",
                    markers=True,
                    title="Fraud Rate by Elapsed Hour",
                )
                fig.update_traces(line_color="#F87171", line_width=3)
                fig.update_layout(
                    xaxis_title="Elapsed Hour",
                    yaxis_title="Fraud Rate",
                    yaxis_tickformat=".2%",
                )
                apply_dark_chart_layout(fig)
                st.plotly_chart(fig, use_container_width=True)

            st.caption(
                "Important: Time is measured in elapsed seconds from the first "
                "recorded transaction. Elapsed Hour is not the actual time of day."
            )

            st.markdown("---")
            section_title("Dataset Explorer", "Preview and export a subset of the dataset.")
            max_rows = min(1000, len(df))
            if max_rows > 0:
                preview_rows = st.slider(
                    "Number of rows to display",
                    min_value=1,
                    max_value=max_rows,
                    value=min(20, max_rows),
                    step=1,
                    key="insights_preview_rows",
                )
                preview = df.head(preview_rows)
                st.dataframe(preview, use_container_width=True, height=350)
                st.download_button(
                    "Download Dataset Preview",
                    data=preview.to_csv(index=False).encode("utf-8"),
                    file_name="fraud_dataset_preview.csv",
                    mime="text/csv",
                )

    # =====================================================
    # FRAUD MODEL EVALUATION
    # =====================================================
    st.markdown("---")
    section_title(
        "Fraud Detection — Final Test Performance",
        "Metrics below are read from final_test_results.csv (held-out test evaluation).",
    )

    results_df = read_model_results()
    if results_df is None:
        st.warning(
            "Final fraud test results were not found. Expected file: "
            "notebooks/credit_card/model_artifacts/final_test_results.csv"
        )
    else:
        result = results_df.iloc[0]
        model_name = get_result_value(
            result,
            ["Selected Model", "Model", "Best Model", "model_name"],
            "Not specified",
        )
        threshold = get_result_value(
            result,
            ["Decision Threshold", "Threshold", "threshold"],
            None,
        )
        st.markdown(f"**Selected Model:** `{model_name}`")
        if threshold is not None:
            st.markdown(f"**Decision Threshold:** `{float(threshold):.6f}`")

        fraud_metric_columns = [
            ("Accuracy", ["Accuracy", "accuracy"]),
            ("Precision", ["Precision", "precision"]),
            ("Recall", ["Recall", "recall"]),
            ("F1-Score", ["F1-Score", "F1 Score", "F1", "f1"]),
            ("ROC-AUC", ["ROC-AUC", "ROC AUC", "roc_auc"]),
            ("PR-AUC", ["PR-AUC", "PR AUC", "pr_auc"]),
        ]
        metric_cols = st.columns(3)
        for index, (label, keys) in enumerate(fraud_metric_columns):
            value = get_result_value(result, keys)
            with metric_cols[index % 3]:
                st.metric(label, metric_as_percentage(value))

        st.caption(
            "These are final held-out test metrics. Validation scores are shown "
            "separately below and must not be described as test performance."
        )

    # =====================================================
    # VALIDATION MODEL COMPARISON
    # =====================================================
    st.markdown("---")
    section_title(
        "Fraud Models — Validation Comparison",
        "Comparison of candidate models on the validation set, not the final test set.",
    )

    validation_df = read_validation_results()
    if validation_df is None:
        st.info(
            "Validation comparison file was not found. Expected file: "
            "notebooks/credit_card/model_artifacts/validation_model_comparison.csv"
        )
    else:
        st.dataframe(validation_df, use_container_width=True, hide_index=True)
        available_metrics = [
            metric for metric in
            ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]
            if metric in validation_df.columns
        ]
        if "Model" in validation_df.columns and available_metrics:
            selected_metric = st.selectbox(
                "Compare models using",
                available_metrics,
                index=available_metrics.index("PR-AUC")
                if "PR-AUC" in available_metrics else 0,
                key="validation_metric_choice",
            )
            chart_df = validation_df[["Model", selected_metric]].copy()
            chart_df[selected_metric] = pd.to_numeric(
                chart_df[selected_metric], errors="coerce"
            )
            fig = px.bar(
                chart_df.sort_values(selected_metric, ascending=True),
                x=selected_metric,
                y="Model",
                orientation="h",
                text=selected_metric,
                title=f"Validation {selected_metric} by Model",
            )
            fig.update_traces(texttemplate="%{text:.2%}", textposition="outside")
            fig.update_layout(xaxis_tickformat=".0%", xaxis_title=selected_metric)
            apply_dark_chart_layout(fig, 420)
            st.plotly_chart(fig, use_container_width=True)

    # =====================================================
    # CREDIT RISK MODEL EVALUATION
    # =====================================================
    st.markdown("---")
    section_title(
        "Credit Risk — Model Performance",
        "Evaluation metrics loaded from the Credit Risk model card.",
    )

    credit_card = read_credit_model_card()
    if credit_card is None:
        st.warning(
            "Credit Risk model card was not found or could not be read. "
            "Expected file: models/model_card.json"
        )
    else:
        st.markdown(
            f"**Model:** `{credit_card.get('model_name', 'Not specified')}`"
        )
        credit_threshold = credit_card.get("decision_threshold")
        if credit_threshold is not None:
            st.markdown(
                f"**Decision Threshold:** `{float(credit_threshold):.1%}`"
            )

        test_metrics = credit_card.get("test_metrics", {})
        if not isinstance(test_metrics, dict) or not test_metrics:
            st.info("No test_metrics section was found in the Credit Risk model card.")
        else:
            credit_metric_specs = [
                ("ROC-AUC", "ROC-AUC"),
                ("PR-AUC", "PR-AUC"),
                ("Precision @ Threshold", "Precision @thr"),
                ("Recall @ Threshold", "Recall @thr"),
                ("F1 @ Threshold", "F1 @thr"),
                ("Gini", "Gini"),
                ("KS", "KS"),
                ("Approval Rate", "Approval rate @thr"),
            ]
            for row_start in range(0, len(credit_metric_specs), 4):
                cols = st.columns(4)
                for col, (label, key) in zip(
                    cols, credit_metric_specs[row_start:row_start + 4]
                ):
                    with col:
                        st.metric(label, metric_as_percentage(test_metrics.get(key)))

            extra_col1, extra_col2, extra_col3 = st.columns(3)
            with extra_col1:
                st.metric(
                    "Brier Score",
                    f"{float(test_metrics['Brier']):.4f}"
                    if test_metrics.get("Brier") is not None else "N/A",
                )
            with extra_col2:
                st.metric(
                    "Log Loss",
                    f"{float(test_metrics['LogLoss']):.4f}"
                    if test_metrics.get("LogLoss") is not None else "N/A",
                )
            with extra_col3:
                st.metric(
                    "Expected Cost @ Threshold",
                    f"{float(test_metrics['Expected cost @thr']):,.0f}"
                    if test_metrics.get("Expected cost @thr") is not None else "N/A",
                )

        train_count = credit_card.get("n_train")
        test_count = credit_card.get("n_test")
        if train_count is not None or test_count is not None:
            c1, c2 = st.columns(2)
            c1.metric("Training Records", f"{int(train_count):,}" if train_count is not None else "N/A")
            c2.metric("Test Records", f"{int(test_count):,}" if test_count is not None else "N/A")

        with st.expander("View Credit Risk model card"):
            st.json(credit_card)

    # =====================================================
    # OPTIONAL CONFUSION MATRIX
    # =====================================================
    st.markdown("---")
    section_title("Fraud Confusion Matrix", "Shown only when the saved 2×2 matrix file exists.")
    cm_df = read_confusion_matrix()
    if cm_df is None:
        st.info(
            "No confusion matrix file is currently available. "
            "This does not affect the displayed final test metrics."
        )
    else:
        cm_values = cm_df.to_numpy(dtype=float)
        fig = go.Figure(data=go.Heatmap(
            z=cm_values,
            x=["Predicted Normal", "Predicted Fraud"],
            y=["Actual Normal", "Actual Fraud"],
            text=cm_values.astype(int),
            texttemplate="%{text}",
            colorscale=[[0, "#10243D"], [0.5, "#0E7490"], [1, "#22C55E"]],
            showscale=True,
        ))
        fig.update_layout(title="Final Test Confusion Matrix")
        apply_dark_chart_layout(fig, 400)
        st.plotly_chart(fig, use_container_width=True)

        tn, fp = cm_values[0, 0], cm_values[0, 1]
        fn, tp = cm_values[1, 0], cm_values[1, 1]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("True Negatives", f"{tn:,.0f}")
        c2.metric("False Positives", f"{fp:,.0f}")
        c3.metric("False Negatives", f"{fn:,.0f}")
        c4.metric("True Positives", f"{tp:,.0f}")

    st.markdown("---")
    st.caption(
        "Interpretation note: model scores are evaluation indicators, not guarantees. "
        "Credit and fraud decisions should include appropriate human review."
    )


# =========================================================
# UNIFIED FINANCIAL INTELLIGENCE
# =========================================================

elif page == "Unified Financial Intelligence":

    st.markdown(
        """
        <div class="hero">
            <div class="section-label">CROSS-DATASET ANALYTICS • FINANCIAL INTELLIGENCE</div>
            <h1>Unified Financial Intelligence</h1>
            <p class="hero-subtitle">
                A unified analytical view of financial fraud and credit default risk.
            </p>
            <p class="hero-description">
                Explore two financial risk domains through a shared analytical
                framework while preserving their separate datasets and business meanings.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if df is None or credit_df is None:
        st.error("Both Fraud and Credit Risk datasets are required.")
        st.stop()

    fraud_required = {"Class", "Amount"}
    credit_required = {"loan_status", "loan_amnt", "person_income"}

    if not fraud_required.issubset(df.columns):
        st.error("Fraud dataset is missing required columns.")
        st.stop()

    if not credit_required.issubset(credit_df.columns):
        st.error("Credit Risk dataset is missing required columns.")
        st.stop()

    # DATASET SUMMARY
    fraud_total = len(df)
    fraud_count = int((df["Class"] == 1).sum())
    normal_count = int((df["Class"] == 0).sum())
    fraud_rate = fraud_count / fraud_total if fraud_total else 0

    credit_total = len(credit_df)
    default_count = int((credit_df["loan_status"] == 1).sum())
    non_default_count = int((credit_df["loan_status"] == 0).sum())
    default_rate = default_count / credit_total if credit_total else 0

    section_title(
        "Financial Risk Overview",
        "A combined view of two independent financial risk datasets."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Records", f"{fraud_total + credit_total:,}")
    c2.metric("Fraud Transactions", f"{fraud_count:,}")
    c3.metric("Credit Defaults", f"{default_count:,}")
    c4.metric("Datasets Integrated", "2")

    st.markdown("---")

    # RISK RATE COMPARISON
    section_title(
        "Fraud vs Credit Default Rates",
        "Rates are calculated independently within each dataset."
    )

    rate_df = pd.DataFrame({
        "Risk Domain": ["Credit Card Fraud", "Loan Default"],
        "Risk Rate": [fraud_rate, default_rate],
    })

    col1, col2 = st.columns(2)

    with col1:
        fig = px.bar(
            rate_df,
            x="Risk Domain",
            y="Risk Rate",
            color="Risk Domain",
            text="Risk Rate",
            title="Risk Rate by Dataset",
            color_discrete_sequence=["#38BDF8", "#F87171"],
        )
        fig.update_traces(
            texttemplate="%{text:.2%}",
            textposition="outside",
        )
        fig.update_layout(yaxis_tickformat=".1%")
        apply_dark_chart_layout(fig, 370)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        count_df = pd.DataFrame({
            "Dataset": ["Fraud", "Fraud", "Credit Risk", "Credit Risk"],
            "Outcome": ["Normal", "Fraud", "Non-default", "Default"],
            "Count": [
                normal_count,
                fraud_count,
                non_default_count,
                default_count,
            ],
        })

        fig = px.bar(
            count_df,
            x="Dataset",
            y="Count",
            color="Outcome",
            barmode="group",
            title="Risk Outcome Distribution",
            color_discrete_map={
                "Normal": "#0EA5E9",
                "Fraud": "#F87171",
                "Non-default": "#14B8A6",
                "Default": "#F59E0B",
            },
        )
        apply_dark_chart_layout(fig, 370)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # FINANCIAL AMOUNT ANALYSIS
    section_title(
        "Financial Amount Analysis",
        "Transaction amounts and loan amounts are different financial measures."
    )

    amount_summary = pd.DataFrame({
        "Dataset": ["Fraud Transactions", "Credit Risk Loans"],
        "Average Amount": [
            pd.to_numeric(df["Amount"], errors="coerce").mean(),
            pd.to_numeric(credit_df["loan_amnt"], errors="coerce").mean(),
        ],
        "Median Amount": [
            pd.to_numeric(df["Amount"], errors="coerce").median(),
            pd.to_numeric(credit_df["loan_amnt"], errors="coerce").median(),
        ],
    })

    st.dataframe(
        amount_summary.style.format({
            "Average Amount": "${:,.2f}",
            "Median Amount": "${:,.2f}",
        }),
        use_container_width=True,
        hide_index=True,
    )

    col1, col2 = st.columns(2)

    with col1:
        fig = px.histogram(
            df,
            x="Amount",
            color="Class",
            nbins=45,
            title="Credit Card Transaction Amounts",
            color_discrete_map={0: "#0EA5E9", 1: "#F87171"},
            labels={"Class": "Transaction Class"},
        )
        apply_dark_chart_layout(fig, 370)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.histogram(
            credit_df,
            x="loan_amnt",
            color="loan_status",
            nbins=45,
            title="Loan Amount Distribution",
            color_discrete_map={0: "#14B8A6", 1: "#F59E0B"},
            labels={"loan_status": "Default Status"},
        )
        apply_dark_chart_layout(fig, 370)
        st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Amounts are shown in the datasets' recorded units. "
        "Transaction amounts and requested loan amounts represent different activities."
    )

    st.markdown("---")

    # COMBINED ANALYTICAL DATASET
    section_title(
        "Unified Analytical Dataset",
        "A standardized analytical table preserving the original dataset identity."
    )

    fraud_unified = pd.DataFrame({
        "Dataset_Type": "Fraud Detection",
        "Record_ID": np.arange(len(df)),
        "Financial_Amount": pd.to_numeric(
            df["Amount"], errors="coerce"
        ).to_numpy(),
        "Amount_Context": "Transaction Amount",
        "Risk_Label": np.where(
            df["Class"].to_numpy() == 1, "Fraud", "Normal"
        ),
        "Target": pd.to_numeric(
            df["Class"], errors="coerce"
        ).to_numpy(),
    })

    credit_unified = pd.DataFrame({
        "Dataset_Type": "Credit Risk",
        "Record_ID": np.arange(len(credit_df)),
        "Financial_Amount": pd.to_numeric(
            credit_df["loan_amnt"], errors="coerce"
        ).to_numpy(),
        "Amount_Context": "Loan Amount",
        "Risk_Label": np.where(
            credit_df["loan_status"].to_numpy() == 1,
            "Default",
            "Non-default",
        ),
        "Target": pd.to_numeric(
            credit_df["loan_status"], errors="coerce"
        ).to_numpy(),
    })

    unified_df = pd.concat(
        [fraud_unified, credit_unified],
        ignore_index=True,
    )

    st.metric("Unified Analytical Records", f"{len(unified_df):,}")

    st.dataframe(
        unified_df.head(1000),
        use_container_width=True,
        hide_index=True,
        height=350,
    )

    st.download_button(
        "Download Unified Analytical Dataset",
        data=unified_df.to_csv(index=False).encode("utf-8"),
        file_name="smart_fintech_unified_analytics.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.caption(
        "This is a standardized analytical union, not a customer-level merge. "
        "Record IDs are local to each dataset and do not represent shared identities."
    )

    st.markdown("---")

    # MODEL PERFORMANCE COMPARISON
    section_title(
        "Machine Learning Performance Comparison",
        "Reported evaluation metrics from the separate model evaluation artifacts."
    )

    fraud_results = read_model_results()
    credit_card = read_credit_model_card()

    performance_rows = []

    if fraud_results is not None:
        fraud_result = fraud_results.iloc[0]

        for metric, keys in [
            ("Precision", ["Precision", "precision"]),
            ("Recall", ["Recall", "recall"]),
            ("F1-Score", ["F1-Score", "F1 Score", "F1", "f1"]),
            ("ROC-AUC", ["ROC-AUC", "ROC AUC", "roc_auc"]),
            ("PR-AUC", ["PR-AUC", "PR AUC", "pr_auc"]),
        ]:
            value = get_result_value(fraud_result, keys)
            normalized = normalize_metric(value)

            if normalized is not None:
                performance_rows.append({
                    "Model": "Fraud Detection",
                    "Metric": metric,
                    "Score": normalized,
                    "Evaluation": "Final Test",
                })

    if credit_card:
        metrics = credit_card.get("test_metrics", {})

        for metric, key in [
            ("Precision", "Precision @thr"),
            ("Recall", "Recall @thr"),
            ("F1-Score", "F1 @thr"),
            ("ROC-AUC", "ROC-AUC"),
            ("PR-AUC", "PR-AUC"),
        ]:
            normalized = normalize_metric(metrics.get(key))

            if normalized is not None:
                performance_rows.append({
                    "Model": "Credit Risk",
                    "Metric": metric,
                    "Score": normalized,
                    "Evaluation": "Test",
                })

    if performance_rows:
        performance_df = pd.DataFrame(performance_rows)

        selected_comparison = st.selectbox(
            "Select evaluation metric",
            ["ROC-AUC", "PR-AUC", "Precision", "Recall", "F1-Score"],
            key="unified_performance_metric",
        )

        comparison_df = performance_df[
            performance_df["Metric"] == selected_comparison
        ]

        fig = px.bar(
            comparison_df,
            x="Model",
            y="Score",
            color="Model",
            text="Score",
            title=f"{selected_comparison} — Reported Test Performance",
            color_discrete_sequence=["#38BDF8", "#14B8A6"],
        )

        fig.update_traces(
            texttemplate="%{text:.2%}",
            textposition="outside",
        )

        fig.update_layout(
            yaxis_tickformat=".0%",
            yaxis_range=[0, 1.05],
        )

        apply_dark_chart_layout(fig, 370)
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            performance_df,
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "The models solve different prediction tasks and use different datasets. "
            "This chart compares reported metric values, not model superiority."
        )
    else:
        st.info("Model evaluation artifacts are not available.")

    st.markdown("---")

    # BUSINESS INSIGHTS
    section_title(
        "Business Insights",
        "Key observations calculated directly from both datasets."
    )

    insight_col1, insight_col2 = st.columns(2)

    with insight_col1:
        st.markdown(
            f"""
            <div class="info-card">
                <h3>💳 Fraud Detection</h3>
                <p>
                    The dataset contains <b>{fraud_count:,}</b> fraudulent
                    transactions out of <b>{fraud_total:,}</b> records.
                    The observed fraud rate is <b>{fraud_rate:.3%}</b>.
                </p>
                <p>
                    This illustrates the importance of evaluating fraud models
                    with precision-recall metrics in addition to accuracy.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with insight_col2:
        st.markdown(
            f"""
            <div class="info-card">
                <h3>🏦 Credit Risk</h3>
                <p>
                    The dataset contains <b>{default_count:,}</b> default cases
                    out of <b>{credit_total:,}</b> loan records.
                    The observed default rate is <b>{default_rate:.2%}</b>.
                </p>
                <p>
                    Borrower risk assessment should consider multiple applicant
                    and loan characteristics, not a single variable.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.warning(
        "Fraud and credit default are separate risk events. "
        "Their rates and model metrics provide complementary business insights, "
        "but do not establish a relationship between the same customers."
    )

    st.caption(
        "Smart FinTech • Unified Financial Intelligence • Cross-Dataset Analytics"
    )


# =========================================================
# ABOUT PAGE
# =========================================================

elif page == "About":

    st.markdown(
        """
        <div class="hero">
            <div class="section-label">PROJECT SHOWCASE • FINANCIAL INTELLIGENCE</div>
            <h1>💠 Smart FinTech</h1>
            <p>
                An integrated machine learning platform for credit card fraud
                detection, borrower default-risk assessment, and financial analytics.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section_title(
        "Project Overview",
        "One application connecting two financial risk use cases.",
    )
    st.markdown(
        """
        Smart FinTech brings together data science, machine learning, backend
        engineering, and interactive analytics. It provides two prediction
        services through a unified application:

        - **Fraud Detection:** analyzes credit-card transaction features and
          estimates whether a transaction may be fraudulent.
        - **Credit Risk Assessment:** evaluates borrower and loan information
          and estimates the probability of loan default.
        """
    )

    st.markdown("---")
    section_title("The Challenge & Our Approach")

    challenge_col, solution_col = st.columns(2)
    with challenge_col:
        st.markdown(
            """
            <div class="info-card">
                <h3>⚡ The Challenge</h3>
                <p>
                    Financial datasets contain complex patterns. Fraud is rare
                    compared with normal activity, while credit default risk
                    depends on multiple borrower and loan characteristics.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with solution_col:
        st.markdown(
            """
            <div class="info-card">
                <h3>🧠 Our Approach</h3>
                <p>
                    Build dedicated machine learning pipelines, expose them
                    through FastAPI endpoints, and present predictions and
                    analytical insights in a Streamlit dashboard.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    section_title("Platform Modules")

    module_col1, module_col2 = st.columns(2)
    with module_col1:
        st.markdown(
            """
            <div class="info-card">
                <h3>💳 Fraud Detection</h3>
                <p>
                    Transaction-level prediction using Time, Amount, and
                    anonymized V1–V28 features. Includes dataset exploration,
                    fraud behavior analysis, and model evaluation.
                </p>
                <p><b>API:</b> <code>POST /predict/fraud</code></p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with module_col2:
        st.markdown(
            """
            <div class="info-card">
                <h3>🏦 Credit Risk Assessment</h3>
                <p>
                    Borrower and loan profile assessment using engineered
                    financial and demographic features, with a probability
                    estimate and configurable model decision threshold.
                </p>
                <p><b>API:</b> <code>POST /predict/credit-risk</code></p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    section_title("System Architecture", "From user input to model-backed response.")

    st.markdown(
        """
        <div class="info-card" style="text-align:center;">
            <div style="font-size:17px;font-weight:800;color:#38BDF8;">
                Streamlit Frontend
            </div>
            <div style="color:#94A3B8;padding:7px;">User Interface • Forms • Analytics</div>
            <div style="font-size:22px;color:#38BDF8;">↕</div>
            <div style="font-size:17px;font-weight:800;color:#2DD4BF;">
                FastAPI Backend
            </div>
            <div style="color:#94A3B8;padding:7px;">Input Validation • API Routing • Model Services</div>
            <div style="font-size:22px;color:#38BDF8;">↕</div>
            <div style="display:flex;gap:12px;justify-content:center;flex-wrap:wrap;">
                <div style="background:#17283D;border:1px solid #24516A;border-radius:12px;padding:15px;flex:1;min-width:180px;">
                    <b style="color:#F8FAFC;">Fraud Model</b>
                    <div style="color:#94A3B8;font-size:12px;">Transaction classification</div>
                </div>
                <div style="background:#17283D;border:1px solid #24516A;border-radius:12px;padding:15px;flex:1;min-width:180px;">
                    <b style="color:#F8FAFC;">Credit Risk Model</b>
                    <div style="color:#94A3B8;font-size:12px;">Default probability estimation</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    section_title("Technology Stack")

    technologies = [
        ("Python", "Core programming and model integration"),
        ("Pandas & NumPy", "Data manipulation and numerical analysis"),
        ("Scikit-learn", "Machine learning utilities and preprocessing"),
        ("XGBoost / LightGBM", "Gradient-boosting models used in the project"),
        ("FastAPI", "Backend API and prediction endpoints"),
        ("Streamlit", "Interactive frontend and dashboard"),
        ("Plotly", "Interactive charts and analytical visualizations"),
        ("MLflow", "Experiment tracking in the project workflow"),
        ("Git & GitHub", "Version control and team collaboration"),
    ]

    tech_cols = st.columns(3)
    for index, (technology, description) in enumerate(technologies):
        with tech_cols[index % 3]:
            st.markdown(
                f"""
                <div class="info-card" style="min-height:125px;margin-bottom:12px;">
                    <h3 style="font-size:16px;">{technology}</h3>
                    <p>{description}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("---")
    section_title("Project Objectives")

    objectives = [
        "Identify potentially fraudulent credit-card transactions.",
        "Estimate borrower default risk from applicant and loan information.",
        "Connect trained machine learning models to usable API endpoints.",
        "Turn model outputs and datasets into clear analytical insights.",
        "Provide an integrated, interactive financial intelligence experience.",
    ]
    for objective in objectives:
        st.markdown(f"- {objective}")

    st.markdown("---")
    section_title("Responsible AI & Limitations")

    st.warning(
        "Predictions are model-generated estimates and should support—not replace—"
        "professional review. Data quality, model thresholds, class imbalance, "
        "and changes in real-world behavior can affect performance. A prediction "
        "must not be treated as a guarantee or as the sole basis for a financial decision."
    )

    st.markdown(
        """
        <div style="text-align:center;padding:24px 10px 10px 10px;">
            <div style="font-size:27px;font-weight:800;color:#38BDF8;">
                💠 Smart FinTech
            </div>
            <p>Machine Learning • Data Analytics • Financial Intelligence</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
