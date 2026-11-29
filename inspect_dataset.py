import pandas as pd
file_path = "data/PS_20174392719_1491204439457_log.csv"
total_rows = 0
fraud_count = 0
legitimate_count = 0
missing_values = None
transaction_types = {}
print("Inspecting PaySim Dataset...\n")
for chunk in pd.read_csv(file_path, chunksize=500000):
    total_rows += len(chunk)
    fraud_count += (chunk["isFraud"] == 1).sum()
    legitimate_count += (chunk["isFraud"] == 0).sum()
    missing = chunk.isnull().sum()
    if missing_values is None:
        missing_values = missing
    else:
        missing_values += missing
    counts = chunk["type"].value_counts()
    for transaction_type, count in counts.items():
        transaction_types[transaction_type] = (
            transaction_types.get(transaction_type, 0) + count
        )
print("========== DATASET SUMMARY ==========")
print("Total Transactions:", total_rows)
print("Fraudulent Transactions:", fraud_count)
print("Legitimate Transactions:", legitimate_count)
print("\nFraud Percentage:",
      round((fraud_count / total_rows) * 100, 4), "%")
print("\n========== MISSING VALUES ==========")
print(missing_values)
print("\n========== TRANSACTION TYPES ==========")
print(pd.Series(transaction_types))
print("\nDataset inspection completed!")