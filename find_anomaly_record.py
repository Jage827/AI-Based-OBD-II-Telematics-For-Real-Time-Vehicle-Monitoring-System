
import pandas as pd

file_path = "Datasets/Processed/opel_anomaly_results.csv"

df = pd.read_csv(file_path)

print("Total records:", len(df))

# Select anomalous records
anomalies = df[df["ANOMALY"] == -1].copy()

print("\nTotal anomalies detected:", len(anomalies))

print("\nFirst 10 anomalous records:")
print(anomalies.head(10).to_string(index=False))

# Preserve original row positions for dashboard testing
anomalies.insert(0, "ORIGINAL_INDEX", anomalies.index)

# Save anomaly records
output_file = "Datasets/Processed/test_anomaly_records.csv"

anomalies.to_csv(output_file, index=False)

print("\nAnomaly records saved successfully!")
print("Saved at:", output_file)

# Show normal and anomaly counts
print("\nAnomaly status distribution:")
print(df["ANOMALY_STATUS"].value_counts())
