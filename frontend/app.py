
import streamlit as st

# Page Configuration
st.set_page_config(
    page_title="Smart FinTech",
    page_icon="💳",
    layout="wide"
)

# Sidebar
st.sidebar.title("Smart FinTech")
st.sidebar.write("Financial Intelligence Platform")

# Main Header
st.title("💳 Smart FinTech")
st.subheader("Credit Risk Prediction & Fraud Detection")

st.markdown("---")

# Overview
st.header("Project Overview")
st.write(
    "An integrated Machine Learning platform "
    "for financial risk analysis and fraud detection."
)

# Two Main Sections
col1, col2 = st.columns(2)

with col1:
    st.subheader("🏦 Credit Risk Prediction")
    st.write("Predict the probability of loan default.")
    st.info("Model Status: Under Development")

with col2:
    st.subheader("💳 Fraud Detection")
    st.write("Identify suspicious credit card transactions.")
    st.info("Model Status: Under Development")

st.markdown("---")

st.header("Platform Modules")

st.write("1. Credit Risk Analysis")
st.write("2. Credit Card Fraud Detection")
st.write("3. Model Performance Dashboard")

st.caption("Smart FinTech | Machine Learning Project | 2026")
