
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import silhouette_score

# ----------------------------------
# 1. LOAD DATA AND TRAINED MODEL
# ----------------------------------

df = pd.read_csv(
    "Datasets/Processed/opel_ai_ready.csv"
)

model = joblib.load("models/isolation_forest.pkl")
scaler = joblib.load("models/scaler.pkl")

features = [
    "THROTTLE_POS",
    "SPEED",
    "RPM",
    "ELM_VOLTAGE",
    "MAF",
    "ENGINE_LOAD",
    "COOLANT_TEMP"
]

X = df[features]

# ----------------------------------
# 2. SCALE DATA
# ----------------------------------

X_scaled = scaler.transform(X)

# ----------------------------------
# 3. GENERATE PREDICTIONS
# ----------------------------------

predictions = model.predict(X_scaled)
scores = model.decision_function(X_scaled)

# ----------------------------------
# 4. CALCULATE MODEL STATISTICS
# ----------------------------------

normal_count = (predictions == 1).sum()
anomaly_count = (predictions == -1).sum()

print("\n========== MODEL EVALUATION ==========")

print("Total records:", len(df))
print("Normal records:", normal_count)
print("Anomalous records:", anomaly_count)

print(
    "Anomaly percentage:",
    round(anomaly_count / len(df) * 100, 2),
    "%"
)

print("\nAnomaly Score Statistics:")

print("Minimum:", scores.min())
print("Maximum:", scores.max())
print("Mean:", scores.mean())

print("\nMean score - Normal:",
      scores[predictions == 1].mean())

print("Mean score - Anomaly:",
      scores[predictions == -1].mean())

# ----------------------------------
# 5. CHECK PREDICTION CONSISTENCY
# ----------------------------------

saved_results = pd.read_csv(
    "Datasets/Processed/opel_anomaly_results.csv"
)

saved_predictions = saved_results["ANOMALY"].values

print("\nPrediction consistency:",
      (predictions == saved_predictions).all())

# ----------------------------------
# 6. SAVE EVALUATION RESULTS
# ----------------------------------

evaluation = pd.DataFrame({
    "ANOMALY_SCORE": scores,
    "PREDICTION": predictions
})

Path("Datasets/Processed").mkdir(
    parents=True, exist_ok=True
)

evaluation.to_csv(
    "Datasets/Processed/model_evaluation.csv",
    index=False
)

print("\nEvaluation completed!")
print("Results saved successfully!")
