import pandas as pd
file_path = "data/PS_20174392719_1491204439457_log.csv"
print("Preparing dataset analysis...\n")
fraud_by_type = {}
normal_by_type = {}
fraud_amounts = []
normal_amounts = []
for chunk in pd.read_csv(file_path, chunksize=500000):
    fraud = chunk[chunk["isFraud"] == 1]
    normal = chunk[chunk["isFraud"] == 0]
    for transaction_type, count in fraud["type"].value_counts().items():
        fraud_by_type[transaction_type] = (
            fraud_by_type.get(transaction_type, 0) + count
        )
    for transaction_type, count in normal["type"].value_counts().items():
        normal_by_type[transaction_type] = (
            normal_by_type.get(transaction_type, 0) + count
        )
    fraud_amounts.extend(fraud["amount"].sample(
        n=min(100, len(fraud)), random_state=42
    ).tolist())
    normal_amounts.extend(normal["amount"].sample(
        n=min(100, len(normal)), random_state=42
    ).tolist())
print("========== FRAUD BY TYPE ==========")
print(pd.Series(fraud_by_type))
print("\n========== LEGITIMATE BY TYPE ==========")
print(pd.Series(normal_by_type))
print("\n========== AMOUNT ANALYSIS ==========")
print("Average Fraud Amount:",
      round(sum(fraud_amounts) / len(fraud_amounts), 2))
print("Average Legitimate Amount:",
      round(sum(normal_amounts) / len(normal_amounts), 2))
print("\nDataset preparation analysis completed!")