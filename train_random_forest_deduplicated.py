
import os
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    hamming_loss,
    classification_report
)

# ==========================================
# CONFIGURATION
# ==========================================

TRAIN_FILE = "Datasets/Processed/autosense_train_deduplicated.csv"
TEST_FILE = "Datasets/Processed/autosense_test_no_overlap.csv"

MODEL_DIR = "models"
OUTPUT_DIR = "Datasets/Processed"

os.makedirs(MODEL_DIR, exist_ok=True)

SENSOR_COLUMNS = [
    "LOAD_PCT", "ECT", "MAP", "RPM", "VSS",
    "IAT", "MAF", "FRP", "BARO", "VPWR", "AAT"
]

DTC_COLUMNS = [
    "P0562", "P0113", "P0102", "P0403",
    "P0404", "P2562", "P0234", "P2015",
    "P2009", "P0107", "P0069", "P0089", "P0406"
]

# ==========================================
# LOAD DATA
# ==========================================

print("Loading deduplicated AutoSense datasets...")

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

X_train = train_df[SENSOR_COLUMNS]
y_train = train_df[DTC_COLUMNS]

X_test = test_df[SENSOR_COLUMNS]
y_test = test_df[DTC_COLUMNS]

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

print("Input features:", len(SENSOR_COLUMNS))
print("Prediction targets:", len(DTC_COLUMNS))

# ==========================================
# BUILD MODEL
# ==========================================

print("\nCreating experimental Random Forest...")

base_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    min_samples_leaf=2,
    max_features="sqrt",
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

model = MultiOutputClassifier(
    base_model,
    n_jobs=1
)

# ==========================================
# TRAIN
# ==========================================

print("\nTraining experimental Random Forest...")
print("Please wait...")

model.fit(X_train, y_train)

print("\nTraining completed!")

# ==========================================
# PREDICTIONS
# ==========================================

print("\nGenerating predictions...")

predictions = model.predict(X_test)

# ==========================================
# EVALUATION
# ==========================================

exact_accuracy = accuracy_score(
    y_test,
    predictions
)

micro_precision = precision_score(
    y_test, predictions,
    average="micro", zero_division=0
)

micro_recall = recall_score(
    y_test, predictions,
    average="micro", zero_division=0
)

micro_f1 = f1_score(
    y_test, predictions,
    average="micro", zero_division=0
)

macro_f1 = f1_score(
    y_test, predictions,
    average="macro", zero_division=0
)

hamming = hamming_loss(
    y_test, predictions
)

print("\n========== EXPERIMENTAL MODEL EVALUATION ==========")

print(f"Exact match accuracy: {exact_accuracy:.4f}")
print(f"Micro precision:      {micro_precision:.4f}")
print(f"Micro recall:         {micro_recall:.4f}")
print(f"Micro F1 score:       {micro_f1:.4f}")
print(f"Macro F1 score:       {macro_f1:.4f}")
print(f"Hamming loss:         {hamming:.4f}")

print("\n========== PER-DTC EVALUATION ==========")

report = classification_report(
    y_test,
    predictions,
    target_names=DTC_COLUMNS,
    zero_division=0,
    output_dict=True
)

for dtc in DTC_COLUMNS:

    print(
        f"{dtc}: "
        f"Precision={report[dtc]['precision']:.4f}, "
        f"Recall={report[dtc]['recall']:.4f}, "
        f"F1={report[dtc]['f1-score']:.4f}"
    )

# ==========================================
# SAVE MODEL
# ==========================================

model_path = os.path.join(
    MODEL_DIR,
    "random_forest_dtc_deduplicated.pkl"
)

joblib.dump(model, model_path)

# ==========================================
# SAVE EVALUATION
# ==========================================

evaluation = pd.DataFrame([{
    "Exact_Match_Accuracy": exact_accuracy,
    "Micro_Precision": micro_precision,
    "Micro_Recall": micro_recall,
    "Micro_F1": micro_f1,
    "Macro_F1": macro_f1,
    "Hamming_Loss": hamming,
    "Training_Records": len(X_train),
    "Testing_Records": len(X_test)
}])

evaluation.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "random_forest_deduplicated_evaluation.csv"
    ),
    index=False
)

# ==========================================
# SAVE PREDICTIONS
# ==========================================

prediction_df = pd.DataFrame(
    predictions,
    columns=DTC_COLUMNS
)

for col in DTC_COLUMNS:
    prediction_df[f"Actual_{col}"] = y_test[col].to_numpy()

prediction_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "random_forest_deduplicated_predictions.csv"
    ),
    index=False
)

print("\nExperimental model saved:", model_path)
print("Evaluation and predictions saved successfully!")

print("\nEXPERIMENT COMPLETED!")
