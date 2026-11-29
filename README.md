# 🛡️ Online Payment Fraud Detection System

A machine learning-based fraud detection system that identifies potentially fraudulent online financial transactions using a **Random Forest Classifier**.

The project includes an interactive **Streamlit web application** that allows users to enter transaction details and receive a fraud risk score in real time.

## 🚀 Project Highlights

- Built a fraud detection model using Random Forest.
- Analyzed over 6.36 million financial transactions.
- Addressed severe class imbalance using legitimate transaction downsampling and class weighting.
- Used chronological training, validation, and testing datasets.
- Selected the classification threshold using validation data.
- Evaluated the model using Precision, Recall, F1-score, ROC-AUC, and PR-AUC.
- Developed an interactive Streamlit dashboard.
- Saved trained model artifacts using Joblib.

## 🧰 Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computing |
| Matplotlib | Data visualization |
| Scikit-learn | Machine learning and evaluation |
| Streamlit | Interactive web application |
| Joblib | Model serialization |

## 📊 Dataset

This project uses the **PaySim Synthetic Financial Dataset**, which simulates mobile money transactions.

**Dataset statistics:**

| Description | Count |
|---|---:|
| Total transactions | 6,362,620 |
| Fraudulent transactions | 8,213 |
| Legitimate transactions | 6,354,407 |
| Fraud percentage | 0.1291% |

**Dataset source:** [PaySim – Synthetic Financial Datasets for Fraud Detection](https://www.kaggle.com/datasets/ealaxi/paysim1)

The original dataset is not included in this repository because of its large size.

Download the dataset separately and place the CSV file inside the `data/` directory.

Expected filename:

`PS_20174392719_1491204439457_log.csv`

## ⚙️ Machine Learning Workflow

The project follows these steps:

1. **Data Inspection:** Examined dataset dimensions, data types, missing values, and class distribution.
2. **Exploratory Data Analysis:** Investigated transaction patterns and fraudulent activity.
3. **Data Preprocessing:** Selected relevant transaction features and encoded categorical variables.
4. **Chronological Data Splitting:** Divided transactions into training, validation, and testing sets based on transaction steps.
5. **Class Imbalance Handling:** Downsampled legitimate transactions in the training set and applied class weighting.
6. **Model Training:** Trained a Random Forest classifier.
7. **Threshold Optimization:** Selected the decision threshold using the validation dataset by maximizing the F2-score.
8. **Model Evaluation:** Evaluated final performance on a separate held-out test dataset.
9. **Deployment:** Integrated the trained model into a Streamlit application.

## 🧠 Selected Features

The model uses the following input features:

- `step` – Transaction time step.
- `amount` – Transaction amount.
- `type` – Type of financial transaction.

Transaction types are converted into numerical features using one-hot encoding.

## 📈 Model Performance

The following results were obtained on the held-out test dataset.

| Evaluation Metric | Result |
|---|---:|
| ROC-AUC | 0.8881 |
| PR-AUC | 0.2944 |
| Fraud Precision | 58.47% |
| Fraud Recall | 23.33% |
| Fraud F1-score | 0.33 |
| Accuracy | Approximately 99% |
| Selected Decision Threshold | 0.9850 |

### Confusion Matrix

| Actual / Predicted | Legitimate | Fraud |
|---|---:|---:|
| Legitimate | 116,232 | 272 |
| Fraud | 1,259 | 383 |

**Interpretation:**

- 383 fraudulent transactions were correctly detected.
- 1,259 fraudulent transactions were missed.
- 272 legitimate transactions were incorrectly flagged.
- The model demonstrates useful fraud-ranking ability but still requires improvement in fraud detection recall.

## 🖥️ Streamlit Dashboard

**Live Demo:** [Try the Online Payment Fraud Detection App](https://online-payment-fraud-detection-keshav.streamlit.app/)

The application allows users to:

- Enter a transaction step.
- Enter a transaction amount.
- Select a transaction type.
- Analyze the transaction.
- View the model score and decision threshold.
- Receive a potential fraud alert when the score meets or exceeds the threshold.

### Example Test Cases

| Transaction Type | Amount | Model Score | Result |
|---|---:|---:|---|
| TRANSFER | 500,000 | 0.6746 | No Fraud Alert |
| PAYMENT | 500 | 0.0000 | No Fraud Alert |
| CASH_OUT | 200,000 | 0.7483 | No Fraud Alert |

All three scores were below the selected threshold of 0.9850.

*Note: Model scores are not calibrated probabilities. They represent the model's output scores and should not be interpreted as actual fraud probabilities.*

## 📁 Project Structure

```text
Online-Payment-Fraud-Detection/
│
├── models/
│   ├── decision_threshold.joblib
│   ├── feature_columns.joblib
│   └── fraud_random_forest.joblib
│
├── results/
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   ├── precision_recall_curve.png
│   ├── roc_curve.png
│   └── threshold_comparison.csv
│
├── analyze_fraud.py
├── app.py
├── evaluate_model.py
├── inspect_dataset.py
├── online_payment.py
├── predict.py
├── prepare_dataset.py
├── train_model.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 💻 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/keshav-kashyap9/online-payment-fraud-detection.git
```

### 2. Navigate to the Project Directory

```bash
cd online-payment-fraud-detection
```

### 3. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Add the Dataset

Download the PaySim dataset and place the CSV file inside the `data/` directory using the expected filename.

### 6. Run the Streamlit Application

The trained model files must be present inside the `models/` directory.

```bash
streamlit run app.py
```

The application will open in your default browser.

## ⚠️ Limitations and Future Improvements

### Current Limitations

- PaySim is a synthetic dataset and may not represent all real-world banking transactions.
- The model uses a limited set of transaction features.
- Fraud recall is relatively low, meaning many fraudulent transactions remain undetected.
- Model scores are not calibrated probabilities.
- The system is intended for educational and portfolio purposes, not real banking decisions.

### Future Improvements

- Experiment with additional transaction and balance-related features.
- Compare Random Forest with XGBoost and other classification algorithms.
- Improve fraud recall while controlling false positives.
- Explore probability calibration.
- Improve the Streamlit dashboard with visual analytics and transaction history.
- Experiment with more advanced fraud detection techniques.

## 👨‍💻 Author

**Keshav Kashyap**

B.Tech – Information Technology

GitHub: [keshav-kashyap9](https://github.com/keshav-kashyap9)

LinkedIn: [Connect with me](https://www.linkedin.com/in/keshav-kashyap-it)

---

⭐ If you find this project interesting, consider giving it a star!

**Disclaimer:** This project is developed for learning and demonstration purposes. It is not intended for production financial or banking applications.