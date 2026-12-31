
import os
import numpy as np
import pandas as pd

print("\n========== OPEL DATASET ==========")

opel = pd.read_csv(
    "Datasets/Processed/opel_cleaned.csv",
    nrows=5
)

print("Columns:", opel.columns.tolist())
print(opel.head())

print("\n========== AUTOSENSE DATASET ==========")

autosense = pd.read_csv(
    "Datasets/Processed/autosense_test_deduplicated.csv",
    nrows=5
)

print("Columns:", autosense.columns.tolist())
print(autosense.head())

print("\n========== LSTM TEST SEQUENCES ==========")

lstm = np.load("Datasets/Processed/lstm_test.npz")

print("Available array names:", lstm.files)

for name in lstm.files:
    array = lstm[name]
    print(
        name,
        "| Shape:", array.shape,
        "| Data type:", array.dtype
    )

print("\n========== DASHBOARD DEPENDENCIES ==========")

packages = ["streamlit", "pandas", "numpy", "matplotlib", "joblib"]

for package in packages:
    try:
        module = __import__(package)
        print(package, ":", getattr(module, "__version__", "Installed"))
    except ImportError:
        print(package, ": NOT INSTALLED")

print("\nDASHBOARD DATA INSPECTION COMPLETED!")
