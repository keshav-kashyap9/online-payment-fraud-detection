import pandas as pd
import joblib
import os
MODEL_PATH = "models/fraud_random_forest.joblib"
FEATURE_PATH = "models/feature_columns.joblib"
THRESHOLD_PATH = "models/decision_threshold.joblib"
print("Loading Fraud Detection System...\n")
model = joblib.load(MODEL_PATH)
feature_columns = joblib.load(FEATURE_PATH)
threshold = joblib.load(THRESHOLD_PATH)
print("Model loaded successfully!\n")
print("Available transaction types:")
print("PAYMENT, TRANSFER, CASH_OUT, CASH_IN, DEBIT")
try:
    step = int(input("\nEnter transaction step (1-743): "))
    amount = float(input("Enter transaction amount: "))
    transaction_type = input(
        "Enter transaction type: "
    ).strip().upper()
    valid_types = [
        "PAYMENT", "TRANSFER", "CASH_OUT",
        "CASH_IN", "DEBIT"
    ]
    if not 1 <= step <= 743:
        raise ValueError("Step must be between 1 and 743.")
    if amount < 0:
        raise ValueError("Amount cannot be negative.")
    if transaction_type not in valid_types:
        raise ValueError("Invalid transaction type.")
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
    print("\n========== PREDICTION RESULT ==========")
    print(f"Model score: {score:.4f}")
    print(f"Decision threshold: {threshold:.4f}")
    if score >= threshold:
        print("\nALERT: POTENTIAL FRAUD DETECTED!")
    else:
        print("\nNo fraud alert generated.")
    print("\nPrediction completed!")
except ValueError as error:
    print("\nInput Error:", error)
except Exception as error:
    print("\nUnexpected Error:", error)