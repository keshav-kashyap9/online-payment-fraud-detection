import streamlit as st
import pandas as pd
import joblib
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🛡️",
    layout="centered"
)
MODEL_PATH = "models/fraud_random_forest.joblib"
FEATURE_PATH = "models/feature_columns.joblib"
THRESHOLD_PATH = "models/decision_threshold.joblib"
@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    columns = joblib.load(FEATURE_PATH)
    threshold = joblib.load(THRESHOLD_PATH)
    return model, columns, threshold
model, feature_columns, threshold = load_model()
st.title("🛡️ Online Payment Fraud Detection")
st.caption("Machine Learning Based Fraud Risk Assessment")
st.divider()
st.subheader("Enter Transaction Details")
step = st.number_input(
    "Transaction Step",
    min_value=1,
    max_value=743,
    value=300
)
amount = st.number_input(
    "Transaction Amount",
    min_value=0.0,
    value=500000.0,
    step=1000.0
)
transaction_type = st.selectbox(
    "Transaction Type",
    ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"]
)
if st.button("Analyze Transaction", type="primary"):
    transaction = pd.DataFrame([{
        "step": step,
        "amount": amount,
        "type": transaction_type
    }])
    transaction = pd.get_dummies(
        transaction,
        columns=["type"],
        dtype=int
    )
    transaction = transaction.reindex(
        columns=feature_columns,
        fill_value=0
    )
    score = model.predict_proba(transaction)[0][1]
    st.divider()
    st.subheader("Analysis Results")
    st.metric("Model Score", f"{score:.4f}")
    st.metric("Decision Threshold", f"{threshold:.4f}")
    if score >= threshold:
        st.error("🚨 Potential Fraud Detected!")
    else:
        st.success("No Fraud Alert Generated")
    st.caption(
        "This is an experimental model using simulated PaySim "
        "data. Scores are not calibrated probabilities and "
        "should not be used for real banking decisions."
    )
st.divider()
st.caption("Developed by Keshav Kashyap | Machine Learning Project")