import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler

# Load trained model
model = joblib.load("fraud_detection_model.pkl")

st.title("Credit Card Fraud Detection")
st.markdown("Enter transaction details below to predict whether it is **Fraudulent** or **Legit**.")

# Input fields for all 28 PCA features + normAmount
input_data = {}
for i in range(1, 29):
    input_data[f'V{i}'] = st.number_input(f'V{i}', value=0.0)

input_data['normAmount'] = st.number_input('Transaction Amount (Standardized)', value=0.0)

# Convert input to DataFrame
input_df = pd.DataFrame([input_data])

# Predict
if st.button("Predict"):
    prediction = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0][1]

    if prediction == 1:
        st.error(f"⚠️ Transaction is **FRAUDULENT** (Risk Score: {proba:.2f})")
    else:
        st.success(f"✅ Transaction is **LEGITIMATE** (Risk Score: {proba:.2f})")

st.markdown("---")
st.caption("Model: Logistic Regression | Author: Nitesh Solanki")
