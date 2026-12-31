
import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# -----------------------------------
# 1. PATHS
# -----------------------------------

TEST_PATH = "Datasets/Processed/autosense_test_ready.csv"
MODEL_PATH = "models/random_forest_dtc.pkl"
GRAPH_FOLDER = "Graph"

os.makedirs(GRAPH_FOLDER, exist_ok=True)

# -----------------------------------
# 2. FEATURES AND TARGETS
# -----------------------------------

features = [
    "LOAD_PCT", "ECT", "MAP", "RPM", "VSS",
    "IAT", "MAF", "FRP", "BARO", "VPWR", "AAT"
]

targets = [
    "P0562", "P0113", "P0102", "P0403", "P0404",
    "P2562", "P0234", "P2015", "P2009", "P0107",
    "P0069", "P0089", "P0406"
]

# -----------------------------------
# 3. LOAD DATA AND MODEL
# -----------------------------------

print("Loading test dataset...")
test_data = pd.read_csv(TEST_PATH)

X_test = test_data[features]
y_test = test_data[targets]

print("Loading trained Random Forest model...")
model = joblib.load(MODEL_PATH)

print("Generating predictions...")
y_pred = model.predict(X_test)

# -----------------------------------
# 4. CALCULATE DTC METRICS
# -----------------------------------

precision_values = []
recall_values = []
f1_values = []

for i, dtc in enumerate(targets):

    precision_values.append(
        precision_score(y_test.iloc[:, i], y_pred[:, i], zero_division=0)
    )

    recall_values.append(
        recall_score(y_test.iloc[:, i], y_pred[:, i], zero_division=0)
    )

    f1_values.append(
        f1_score(y_test.iloc[:, i], y_pred[:, i], zero_division=0)
    )

# -----------------------------------
# 5. GRAPH 1: DTC PERFORMANCE
# -----------------------------------

x = np.arange(len(targets))
width = 0.25

plt.figure(figsize=(15, 7))

plt.bar(x - width, precision_values, width, label="Precision")
plt.bar(x, recall_values, width, label="Recall")
plt.bar(x + width, f1_values, width, label="F1 Score")

plt.xticks(x, targets, rotation=45)
plt.ylim(0, 1.1)

plt.xlabel("Diagnostic Trouble Codes")
plt.ylabel("Score")
plt.title("Random Forest - DTC Performance Comparison")

plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(GRAPH_FOLDER, "random_forest_dtc_performance.png"),
    dpi=300
)

plt.close()

# -----------------------------------
# 6. GRAPH 2: CONFUSION MATRICES
# -----------------------------------

fig, axes = plt.subplots(4, 4, figsize=(16, 15))
axes = axes.flatten()

for i, dtc in enumerate(targets):

    cm = confusion_matrix(
        y_test.iloc[:, i],
        y_pred[:, i],
        labels=[0, 1]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Normal", "Fault"]
    )

    display.plot(
        ax=axes[i],
        colorbar=False,
        values_format="d"
    )

    axes[i].set_title(dtc)

for j in range(len(targets), len(axes)):
    axes[j].axis("off")

plt.suptitle(
    "Random Forest - DTC Confusion Matrices",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    os.path.join(GRAPH_FOLDER, "random_forest_confusion_matrices.png"),
    dpi=300
)

plt.close()

# -----------------------------------
# 7. GRAPH 3: FEATURE IMPORTANCE
# -----------------------------------

importance_values = np.mean(
    [estimator.feature_importances_ for estimator in model.estimators_],
    axis=0
)

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance_values
}).sort_values(by="Importance", ascending=True)

plt.figure(figsize=(10, 7))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.xlabel("Average Feature Importance")
plt.ylabel("Vehicle Sensor Parameters")
plt.title("Random Forest - Sensor Feature Importance")

plt.tight_layout()

plt.savefig(
    os.path.join(GRAPH_FOLDER, "random_forest_feature_importance.png"),
    dpi=300
)

plt.close()

# -----------------------------------
# 8. SAVE FEATURE IMPORTANCE
# -----------------------------------

importance_df.to_csv(
    "Datasets/Processed/random_forest_feature_importance.csv",
    index=False
)

print("\nAll visualizations generated successfully!")

print("\nSaved graphs inside:", GRAPH_FOLDER)

print("\nGenerated files:")
print("1. random_forest_dtc_performance.png")
print("2. random_forest_confusion_matrices.png")
print("3. random_forest_feature_importance.png")
