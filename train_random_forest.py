
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    hamming_loss
)

# ==========================================
# 1. FILE PATHS
# ==========================================

TRAIN_FILE = "Datasets/Processed/autosense_train_ready.csv"
TEST_FILE = "Datasets/Processed/autosense_test_ready.csv"

MODEL_FOLDER = Path("models")
RESULT_FOLDER = Path("Datasets/Processed")

MODEL_FOLDER.mkdir(exist_ok=True)
RESULT_FOLDER.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. SENSOR INPUT FEATURES
# ==========================================

FEATURES = [
    "LOAD_PCT", "ECT", "MAP", "RPM", "VSS",
    "IAT", "MAF", "FRP", "BARO", "VPWR", "AAT"
]

# ==========================================
# 3. DTC PREDICTION TARGETS
# ==========================================

TARGETS = [
    "P0562", "P0113", "P0102", "P0403",
    "P0404", "P2562", "P0234", "P2015",
    "P2009", "P0107", "P0069", "P0089",
    "P0406"
]

# ==========================================
# 4. LOAD DATASETS
# ==========================================

print("Loading AutoSense datasets...")

train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

X_train = train_df[FEATURES]
y_train = train_df[TARGETS]

X_test = test_df[FEATURES]
y_test = test_df[TARGETS]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Input features:", len(FEATURES))
print("Prediction targets:", len(TARGETS))

# ==========================================
# 5. VALIDATE DATA
# ==========================================

if X_train.isnull().sum().sum() > 0:
    raise ValueError("Missing values in training features.")

if X_test.isnull().sum().sum() > 0:
    raise ValueError("Missing values in testing features.")

if y_train.isnull().sum().sum() > 0:
    raise ValueError("Missing values in training labels.")

if y_test.isnull().sum().sum() > 0:
    raise ValueError("Missing values in testing labels.")

for column in TARGETS:
    if set(y_train[column].unique()) != {0, 1}:
        raise ValueError(
            f"Training target {column} must contain both 0 and 1."
        )

    if not set(y_test[column].unique()).issubset({0, 1}):
        raise ValueError(
            f"Testing target {column} contains invalid values."
        )

# ==========================================
# 6. CREATE RANDOM FOREST MODEL
# ==========================================

print("\nCreating Random Forest model...")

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
# 7. TRAIN MODEL
# ==========================================

print("\nTraining Random Forest...")
print("Please wait. This may take some time.")

model.fit(X_train, y_train)

print("\nModel training completed!")

# ==========================================
# 8. MAKE PREDICTIONS
# ==========================================

print("\nGenerating predictions...")

predictions = model.predict(X_test)

y_pred = pd.DataFrame(
    predictions,
    columns=TARGETS
)

# ==========================================
# 9. MODEL EVALUATION
# ==========================================

print("\n========== MODEL EVALUATION ==========")

exact_accuracy = accuracy_score(
    y_test,
    predictions
)

micro_precision = precision_score(
    y_test,
    predictions,
    average="micro",
    zero_division=0
)

micro_recall = recall_score(
    y_test,
    predictions,
    average="micro",
    zero_division=0
)

micro_f1 = f1_score(
    y_test,
    predictions,
    average="micro",
    zero_division=0
)

macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro",
    zero_division=0
)

hamming = hamming_loss(
    y_test,
    predictions
)

print(f"Exact match accuracy: {exact_accuracy:.4f}")
print(f"Micro precision:      {micro_precision:.4f}")
print(f"Micro recall:         {micro_recall:.4f}")
print(f"Micro F1 score:       {micro_f1:.4f}")
print(f"Macro F1 score:       {macro_f1:.4f}")
print(f"Hamming loss:         {hamming:.4f}")

# ==========================================
# 10. INDIVIDUAL DTC EVALUATION
# ==========================================

print("\n========== INDIVIDUAL DTC RESULTS ==========")

results = []

for column in TARGETS:

    precision = precision_score(
        y_test[column],
        y_pred[column],
        zero_division=0
    )

    recall = recall_score(
        y_test[column],
        y_pred[column],
        zero_division=0
    )

    f1 = f1_score(
        y_test[column],
        y_pred[column],
        zero_division=0
    )

    results.append({
        "DTC": column,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "Actual_Positive": int(y_test[column].sum()),
        "Predicted_Positive": int(y_pred[column].sum())
    })

    print(
        f"{column}: "
        f"Precision={precision:.4f}, "
        f"Recall={recall:.4f}, "
        f"F1={f1:.4f}"
    )

# ==========================================
# 11. SAVE EVALUATION RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULT_FOLDER / "random_forest_dtc_evaluation.csv",
    index=False
)

# Save predictions
y_pred.to_csv(
    RESULT_FOLDER / "random_forest_predictions.csv",
    index=False
)

# ==========================================
# 12. FEATURE IMPORTANCE
# ==========================================

importance_values = np.mean(
    [
        estimator.feature_importances_
        for estimator in model.estimators_
    ],
    axis=0
)

importance_df = pd.DataFrame({
    "Feature": FEATURES,
    "Importance": importance_values
}).sort_values(
    by="Importance",
    ascending=False
)

importance_df.to_csv(
    RESULT_FOLDER / "random_forest_feature_importance.csv",
    index=False
)

print("\nFeature importance:")
print(importance_df.to_string(index=False))

# ==========================================
# 13. SAVE TRAINED MODEL
# ==========================================

model_path = MODEL_FOLDER / "random_forest_dtc.pkl"

joblib.dump(model, model_path)

print("\nModel saved:", model_path)

print("\n========================================")
print("RANDOM FOREST TRAINING COMPLETED!")
print("========================================")
