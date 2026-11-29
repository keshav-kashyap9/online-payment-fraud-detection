import os
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
dataset_path = "dataset_sample.csv"
output_pdf = "Online_Payment_Fraud_Detection_Project.pdf"
plots_dir = "plots_ml_project"
model_path = "fraud_random_forest.joblib"
scaler_path = "fraud_scaler.joblib"
os.makedirs(plots_dir, exist_ok=True)
RANDOM_STATE = 42
DEFAULT_TEST_SIZE = 0.20
def safe_print(msg):
    print(msg, flush=True)
if not os.path.isfile(dataset_path):
    raise FileNotFoundError(
        f"Dataset not found at '{dataset_path}'. "
        "Update dataset_path variable."
    )
df = pd.read_csv(dataset_path)
safe_print(f"Loaded dataset: {dataset_path}")
safe_print(f"Shape: {df.shape}")
safe_print(f"Columns: {list(df.columns)}")
required_cols = [
    'step', 'type', 'amount', 'nameOrig',
    'oldbalanceOrg', 'newbalanceOrig',
    'nameDest', 'oldbalanceDest',
    'newbalanceDest', 'isFraud'
]
missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise ValueError(
        f"Dataset is missing required columns: {missing}\n"
        f"Available columns: {list(df.columns)}"
    )
df_model = df[required_cols].copy()
df_model['isFraud'] = df_model['isFraud'].astype(int)
df_model['isMerchant'] = (
    df_model['nameDest'].astype(str).str.startswith('M').astype(int)
)
df_model = df_model.drop(columns=['nameOrig', 'nameDest'])
df_model = pd.get_dummies(
    df_model,
    columns=['type'],
    drop_first=False,
    dtype=int
)
X = df_model.drop(columns=['isFraud'])
y = df_model['isFraud']
if y.nunique() < 2:
    raise ValueError("Dataset must contain both fraud and non-fraud classes.")
safe_print(f"Feature matrix shape: {X.shape}")
safe_print(f"Target distribution: {y.value_counts().to_dict()}")
n_samples = len(y)
num_classes = y.nunique()
class_counts = y.value_counts()
test_size = DEFAULT_TEST_SIZE
desired_test_n = math.ceil(n_samples * test_size)
desired_train_n = n_samples - desired_test_n
use_stratify = (
    class_counts.min() >= 2
    and desired_test_n >= num_classes
    and desired_train_n >= num_classes
)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=test_size,
    random_state=RANDOM_STATE,
    stratify=y if use_stratify else None
)
safe_print(f"Stratification: {use_stratify}")
safe_print(f"Train/test split: {len(X_train)} / {len(X_test)}")
numeric_cols = [
    'step',
    'amount',
    'oldbalanceOrg',
    'newbalanceOrig',
    'oldbalanceDest',
    'newbalanceDest'
]
numeric_cols = [
    col for col in numeric_cols if col in X_train.columns
]
scaler = StandardScaler()
if numeric_cols:
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[numeric_cols] = scaler.fit_transform(
        X_train[numeric_cols]
    )
    X_test[numeric_cols] = scaler.transform(
        X_test[numeric_cols]
    )
joblib.dump(scaler, scaler_path)
rf_kwargs = {
    'n_estimators': 150,
    'class_weight': 'balanced',
    'random_state': RANDOM_STATE,
    'n_jobs': -1
}
model = RandomForestClassifier(**rf_kwargs)
model.fit(X_train, y_train)
joblib.dump(
    {
        'model': model,
        'scaler': scaler,
        'numeric_cols': numeric_cols,
        'feature_columns': list(X.columns)
    },
    model_path
)
safe_print(f"Model saved to: {model_path}")
y_pred = model.predict(X_test)
clf_report = classification_report(
    y_test,
    y_pred,
    digits=4,
    zero_division=0
)
cm = confusion_matrix(y_test, y_pred)
y_proba = None
roc_auc = None
if y_test.nunique() > 1:
    try:
        positive_index = list(model.classes_).index(1)
        y_proba = model.predict_proba(X_test)[:, positive_index]
        fpr, tpr, thresholds = roc_curve(
            y_test,
            y_proba,
            pos_label=1
        )
        roc_auc = auc(fpr, tpr)
    except Exception as e:
        safe_print(f"ROC computation skipped: {e}")
safe_print("\nClassification Report:\n")
safe_print(clf_report)
safe_print(f"Confusion Matrix:\n{cm}")
safe_print(f"ROC AUC: {roc_auc}")
importances = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)
plt.ioff()
cm_path = os.path.join(
    plots_dir,
    "confusion_matrix.png"
)
plt.figure(figsize=(6, 5))
plt.imshow(cm, interpolation='nearest')
plt.title('Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.colorbar()
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(
            j, i, int(cm[i, j]),
            ha='center',
            va='center'
        )
plt.tight_layout()
plt.savefig(cm_path, bbox_inches='tight')
plt.close()
roc_path = None
if y_proba is not None and roc_auc is not None:
    roc_path = os.path.join(
        plots_dir,
        "roc_curve.png"
    )
    plt.figure(figsize=(6, 5))
    plt.plot(
        fpr,
        tpr,
        label=f'ROC Curve (AUC = {roc_auc:.4f})'
    )
    plt.plot([0, 1], [0, 1], '--')
    plt.title('ROC Curve')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(roc_path, bbox_inches='tight')
    plt.close()
fi_path = os.path.join(
    plots_dir,
    "feature_importances.png"
)
top_k = min(15, len(importances))
plt.figure(figsize=(8, max(3, top_k * 0.35 + 1)))
importances.head(top_k).sort_values().plot(
    kind='barh'
)
plt.title(f'Top {top_k} Feature Importances')
plt.xlabel('Importance')
plt.tight_layout()
plt.savefig(fi_path, bbox_inches='tight')
plt.close()
width, height = A4
margin = 40
c = canvas.Canvas(
    output_pdf,
    pagesize=A4
)
def new_page():
    c.showPage()
    return height - margin
def add_text_block(
    c,
    x,
    y,
    text,
    font="Helvetica",
    size=10,
    leading=12,
    max_width=None
):
    if max_width is None:
        max_width = width - x - margin
    c.setFont(font, size)
    lines = []
    for paragraph in str(text).splitlines():
        words = paragraph.split()
        current_line = ""
        for word in words:
            test = current_line + (" " if current_line else "") + word
            if c.stringWidth(test, font, size) <= max_width:
                current_line = test
            else:
                if current_line:
                    lines.append(current_line)
                current_line = word
        if current_line:
            lines.append(current_line)
        if not words:
            lines.append("")
    for line in lines:
        if y < margin + leading:
            y = new_page()
            c.setFont(font, size)
        c.drawString(x, y, line)
        y -= leading
    return y
def add_heading(text, y, size=12):
    if y < margin + 30:
        y = new_page()
    c.setFont("Helvetica-Bold", size)
    c.drawString(margin, y, text)
    return y - 18
def add_image_safely(img_path, y_top):
    if not os.path.isfile(img_path):
        return y_top
    img = ImageReader(img_path)
    iw, ih = img.getSize()
    aspect = ih / float(iw)
    max_width = width - 2 * margin
    max_height = height - 2 * margin - 30
    display_w = min(max_width, iw)
    display_h = display_w * aspect
    if display_h > max_height:
        display_h = max_height
        display_w = display_h / aspect
    if y_top - display_h < margin:
        y_top = new_page()
    c.drawImage(
        img,
        margin,
        y_top - display_h,
        width=display_w,
        height=display_h,
        preserveAspectRatio=True,
        mask='auto'
    )
    return y_top - display_h - 20
ypos = height - margin
c.setFont("Helvetica-Bold", 16)
c.drawString(
    margin,
    ypos,
    "Online Payment Fraud Detection"
)
ypos -= 25
ypos = add_text_block(
    c, margin, ypos,
    "Machine Learning Project Report",
    "Helvetica-Bold", 11
)
ypos = add_text_block(
    c, margin, ypos - 5,
    f"Dataset: {os.path.basename(dataset_path)}"
)
ypos = add_text_block(
    c, margin, ypos,
    f"Rows x Columns: {df.shape[0]} x {df.shape[1]}"
)
ypos = add_text_block(
    c, margin, ypos,
    f"Fraud Distribution: {y.value_counts().to_dict()}"
)
ypos = add_heading("1. Objective", ypos - 10)
ypos = add_text_block(
    c, margin, ypos,
    "The objective of this project is to develop a "
    "machine learning model that identifies fraudulent "
    "online payment transactions using transaction details."
)
ypos = add_heading("2. Model and Evaluation", ypos - 10)
ypos = add_text_block(
    c, margin, ypos,
    "Algorithm: Random Forest Classifier"
)
ypos = add_text_block(
    c, margin, ypos,
    f"Number of Estimators: {rf_kwargs['n_estimators']}"
)
ypos = add_text_block(
    c, margin, ypos,
    f"ROC AUC: {roc_auc if roc_auc is not None else 'N/A'}"
)
ypos = add_heading("3. Classification Report", ypos - 10)
for line in clf_report.splitlines():
    if ypos < margin + 15:
        ypos = new_page()
    ypos = add_text_block(
        c, margin, ypos,
        line,
        font="Courier",
        size=8,
        leading=10
    )
ypos = add_heading("4. Confusion Matrix", ypos - 10)
ypos = add_image_safely(cm_path, ypos)
if roc_path is not None:
    ypos = add_heading("5. ROC Curve", ypos - 5)
    ypos = add_image_safely(roc_path, ypos)
ypos = add_heading("6. Feature Importance", ypos - 5)
ypos = add_image_safely(fi_path, ypos)
c.save()
safe_print("\n===================================")
safe_print("PROJECT COMPLETED SUCCESSFULLY")
safe_print("===================================")
safe_print(f"PDF Report: {output_pdf}")
safe_print(f"Trained Model: {model_path}")
safe_print(f"Scaler: {scaler_path}")
safe_print(f"Plots Directory: {plots_dir}")