import pandas as pd
file_path = "data/PS_20174392719_1491204439457_log.csv"
fraud_by_type = {}
flagged_fraud_count = 0
fraud_amount = 0
print("Analyzing fraudulent transactions...\n")
for chunk in pd.read_csv(file_path, chunksize=500000):
    fraud = chunk[chunk["isFraud"] == 1]
    counts = fraud["type"].value_counts()
    for transaction_type, count in counts.items():
        fraud_by_type[transaction_type] = (
            fraud_by_type.get(transaction_type, 0) + count
        )
    flagged_fraud_count += (
        fraud["isFlaggedFraud"] == 1
    ).sum()
    fraud_amount += fraud["amount"].sum()
print("========== FRAUD ANALYSIS ==========")
print("\nFraud by Transaction Type:")
for transaction_type, count in fraud_by_type.items():
    print(f"{transaction_type}: {count}")
print("\nTotal Fraudulent Transactions:",
      sum(fraud_by_type.values()))
print("Flagged Fraud Transactions:",
      flagged_fraud_count)
print("Total Fraud Amount:",
      round(fraud_amount, 2))
print("\nAnalysis completed!")