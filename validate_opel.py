
import pandas as pd

file_path = "Datasets/Processed/opel_cleaned.csv"

df = pd.read_csv(file_path)

print("========== DATASET VALIDATION ==========")

print("\nDataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nData Types:")
print(df.dtypes)

print("\nStatistical Summary:")
print(df.describe())

print("\nFirst 5 Records:")
print(df.head())

print("\nValidation Completed!")
