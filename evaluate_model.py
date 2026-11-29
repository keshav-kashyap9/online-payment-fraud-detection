import os
import gc
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve,
    roc_curve,
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score
)
DATA_PATH = "data/PS_20174392719_1491204439457_log.csv"
os.makedirs("results", exist_ok=True)
print("Loading saved model...")
model = joblib.load("models/fraud_random_forest.joblib")
feature_columns = joblib.load("models/feature_columns.joblib")
threshold = joblib.load("models/decision_threshold.joblib")
test_parts = []
print("Reading test transactions...")
for chunk in pd.read_csv(DATA_PATH, chunksize=100000):
    test = chunk[chunk["step"] > 595]
    if not test.empty:
        test_parts.append(
            test[["step", "amount", "type", "isFraud"]].copy()
        )
test_df = pd.concat(test_parts, ignore_index=True)
del test_parts
gc.collect()
features = ["step", "amount", "type"]
X_test = pd.get_dummies(
    test_df[features],
    columns=["type"],
    dtype=int
)
X_test = X_test.reindex(
    columns=feature_columns,
    fill_value=0
)
y_test = test_df["isFraud"]
print("Test transactions:", len(test_df))
print("Predicting...")
scores = model.predict_proba(X_test)[:, 1]
predictions = (scores >= threshold).astype(int)
thresholds_to_check = [0.50, 0.75, 0.90, threshold]
comparison = []
for t in thresholds_to_check:
    pred = (scores >= t).astype(int)
    comparison.append({
        "Threshold": t,
        "Precision": precision_score(
            y_test, pred, zero_division=0
        ),
        "Recall": recall_score(
            y_test, pred, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, pred, zero_division=0
        )
    })
comparison_df = pd.DataFrame(comparison)
comparison_df.to_csv(
    "results/threshold_comparison.csv",
    index=False
)
print("\n========== THRESHOLD COMPARISON ==========")
print(comparison_df.to_string(index=False))
cm = confusion_matrix(y_test, predictions)
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Legitimate", "Fraud"]
)
disp.plot(cmap="Blues", values_format="d")
plt.title("Fraud Detection - Confusion Matrix")
plt.tight_layout()
plt.savefig("results/confusion_matrix.png", dpi=300)
plt.close()
precision, recall, _ = precision_recall_curve(
    y_test, scores
)
ap = average_precision_score(y_test, scores)
plt.figure(figsize=(8, 6))
plt.plot(recall, precision, label=f"PR-AUC = {ap:.4f}")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig("results/precision_recall_curve.png", dpi=300)
plt.close()
fpr, tpr, _ = roc_curve(y_test, scores)
roc_auc = roc_auc_score(y_test, scores)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.4f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig("results/roc_curve.png", dpi=300)
plt.close()
importance = pd.Series(
    model.feature_importances_,
    index=feature_columns
).sort_values()
plt.figure(figsize=(8, 5))
importance.plot(kind="barh")
plt.xlabel("Importance")
plt.title("Random Forest Feature Importance")
plt.tight_layout()
plt.savefig("results/feature_importance.png", dpi=300)
plt.close()
print("\nROC-AUC:", round(roc_auc, 4))
print("PR-AUC:", round(ap, 4))
print("\nAll evaluation charts saved in results!")