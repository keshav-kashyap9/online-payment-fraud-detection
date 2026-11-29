import os
import gc
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    precision_recall_curve
)
DATA_PATH = "data/PS_20174392719_1491204439457_log.csv"
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)
TRAIN_END = 535
VALIDATION_END = 595
train_parts = []
validation_parts = []
test_parts = []
features = ["step", "amount", "type"]
target = "isFraud"
print("Reading and preparing dataset...", flush=True)
for i, chunk in enumerate(
    pd.read_csv(DATA_PATH, chunksize=100000)
):
    train = chunk[chunk["step"] <= TRAIN_END]
    validation = chunk[
        (chunk["step"] > TRAIN_END) &
        (chunk["step"] <= VALIDATION_END)
    ]
    test = chunk[chunk["step"] > VALIDATION_END]
    if not train.empty:
        fraud = train[train[target] == 1]
        legitimate = train[train[target] == 0]
        legitimate_sample = legitimate.sample(
            frac=0.10,
            random_state=42 + i
        )
        train_parts.append(
            pd.concat([fraud, legitimate_sample])[
                features + [target]
            ]
        )
    if not validation.empty:
        validation_parts.append(
            validation[features + [target]].copy()
        )
    if not test.empty:
        test_parts.append(
            test[features + [target]].copy()
        )
    print(f"Processed chunk {i + 1}", flush=True)
print("\nCombining datasets...", flush=True)
train_df = pd.concat(train_parts, ignore_index=True)
validation_df = pd.concat(validation_parts, ignore_index=True)
test_df = pd.concat(test_parts, ignore_index=True)
del train_parts, validation_parts, test_parts
gc.collect()
print("\nTraining records:", len(train_df))
print("Validation records:", len(validation_df))
print("Testing records:", len(test_df))
print("\nTraining fraud distribution:")
print(train_df[target].value_counts())
print("\nValidation fraud distribution:")
print(validation_df[target].value_counts())
print("\nTesting fraud distribution:")
print(test_df[target].value_counts())
def prepare_features(df):
    return pd.get_dummies(
        df[features],
        columns=["type"],
        dtype=int
    )
X_train = prepare_features(train_df)
X_validation = prepare_features(validation_df)
X_test = prepare_features(test_df)
X_validation = X_validation.reindex(
    columns=X_train.columns,
    fill_value=0
)
X_test = X_test.reindex(
    columns=X_train.columns,
    fill_value=0
)
y_train = train_df[target]
y_validation = validation_df[target]
y_test = test_df[target]
del train_df, validation_df, test_df
gc.collect()
print("\nTraining Random Forest...", flush=True)
model = RandomForestClassifier(
    n_estimators=40,
    max_depth=12,
    min_samples_leaf=10,
    class_weight="balanced",
    random_state=42,
    n_jobs=2,
    verbose=1
)
model.fit(X_train, y_train)
print("\nOptimizing decision threshold...", flush=True)
validation_scores = model.predict_proba(
    X_validation
)[:, 1]
precision, recall, thresholds = precision_recall_curve(
    y_validation,
    validation_scores
)
f2_scores = (
    5 * precision[:-1] * recall[:-1]
    / (
        4 * precision[:-1] +
        recall[:-1] + 1e-12
    )
)
best_index = f2_scores.argmax()
best_threshold = float(thresholds[best_index])
print("Selected threshold:", best_threshold)
print("Validation F2-score:", f2_scores[best_index])
print("\nEvaluating on complete test dataset...", flush=True)
test_scores = model.predict_proba(X_test)[:, 1]
test_predictions = (
    test_scores >= best_threshold
).astype(int)
print("\n========== CLASSIFICATION REPORT ==========")
print(classification_report(
    y_test,
    test_predictions,
    zero_division=0
))
print("\n========== CONFUSION MATRIX ==========")
print(confusion_matrix(y_test, test_predictions))
print(
    "\nTest PR-AUC:",
    average_precision_score(y_test, test_scores)
)
joblib.dump(
    model,
    "models/fraud_random_forest.joblib"
)
joblib.dump(
    list(X_train.columns),
    "models/feature_columns.joblib"
)
joblib.dump(
    best_threshold,
    "models/decision_threshold.joblib"
)