
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# -----------------------------------------
# 1. LOAD DATASET
# -----------------------------------------

file_path = Path("Datasets/Processed/opel_anomaly_results.csv")

df = pd.read_csv(file_path)

print("Dataset loaded successfully!")
print("Total records:", len(df))

# -----------------------------------------
# 2. DEFINE SENSOR PARAMETERS
# -----------------------------------------

features = [
    "THROTTLE_POS",
    "SPEED",
    "RPM",
    "ELM_VOLTAGE",
    "MAF",
    "ENGINE_LOAD",
    "COOLANT_TEMP"
]

# Create output folder
output_folder = Path("Graphs")
output_folder.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

# -----------------------------------------
# GRAPH 1: NORMAL VS ANOMALY
# -----------------------------------------

plt.figure(figsize=(10, 6))

sns.countplot(
    data=df,
    x="ANOMALY_STATUS",
    hue="ANOMALY_STATUS",
    palette={
        "Normal": "green",
        "Anomaly": "red"
    },
    legend=False
)

plt.title("Isolation Forest - Normal vs Anomaly")
plt.xlabel("Detection Status")
plt.ylabel("Number of Records")

plt.tight_layout()

plt.savefig(output_folder / "anomaly_count.png")
plt.show()

# -----------------------------------------
# GRAPH 2: SENSOR DISTRIBUTION
# -----------------------------------------

fig, axes = plt.subplots(4, 2, figsize=(15, 18))

axes = axes.flatten()

for i, col in enumerate(features):

    sns.boxplot(
        data=df,
        x="ANOMALY_STATUS",
        y=col,
        hue="ANOMALY_STATUS",
        palette={
            "Normal": "green",
            "Anomaly": "red"
        },
        legend=False,
        ax=axes[i]
    )

    axes[i].set_title(col)

axes[-1].axis("off")

plt.suptitle(
    "Normal vs Anomaly Sensor Distribution",
    fontsize=16
)

plt.tight_layout()

plt.savefig(output_folder / "sensor_distribution.png")
plt.show()

# -----------------------------------------
# GRAPH 3: ANOMALY SCORE DISTRIBUTION
# -----------------------------------------

# Load the same scaler and model used during training
import joblib

model = joblib.load("models/isolation_forest.pkl")
scaler = joblib.load("models/scaler.pkl")

X = df[features]

X_scaled = scaler.transform(X)

scores = model.decision_function(X_scaled)

df["ANOMALY_SCORE"] = scores

plt.figure(figsize=(10, 6))

sns.histplot(
    data=df,
    x="ANOMALY_SCORE",
    hue="ANOMALY_STATUS",
    bins=60,
    kde=True,
    palette={
        "Normal": "green",
        "Anomaly": "red"
    }
)

plt.axvline(
    0,
    linestyle="--",
    label="Decision Boundary"
)

plt.title("Isolation Forest Anomaly Score Distribution")
plt.xlabel("Anomaly Score (Lower = More Unusual)")
plt.ylabel("Number of Records")

plt.legend()
plt.tight_layout()

plt.savefig(output_folder / "anomaly_score.png")
plt.show()

# -----------------------------------------
# COMPLETION
# -----------------------------------------

print("\nAll graphs generated successfully!")

print("Saved inside:", output_folder)
