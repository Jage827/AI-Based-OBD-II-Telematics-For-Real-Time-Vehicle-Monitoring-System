
import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# ----------------------------------
# 1. LOAD AI-READY DATASET
# ----------------------------------

file_path = Path("Datasets/Processed/opel_ai_ready.csv")

df = pd.read_csv(file_path)

print("Dataset loaded:", df.shape)

# ----------------------------------
# 2. SELECT SENSOR FEATURES
# ----------------------------------

features = [
    "THROTTLE_POS",
    "SPEED",
    "RPM",
    "ELM_VOLTAGE",
    "MAF",
    "ENGINE_LOAD",
    "COOLANT_TEMP"
]

X = df[features].copy()

# ----------------------------------
# 3. SCALE SENSOR VALUES
# ----------------------------------

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# ----------------------------------
# 4. TRAIN ISOLATION FOREST
# ----------------------------------

model = IsolationForest(
    n_estimators=100,
    contamination=0.02,
    random_state=42,
    n_jobs=-1
)

model.fit(X_scaled)

# ----------------------------------
# 5. PREDICT ANOMALIES
# ----------------------------------

predictions = model.predict(X_scaled)

# 1 = Normal
# -1 = Anomaly

df["ANOMALY"] = predictions

df["ANOMALY_STATUS"] = df["ANOMALY"].map({
    1: "Normal",
    -1: "Anomaly"
})

# ----------------------------------
# 6. SAVE MODEL AND SCALER
# ----------------------------------

Path("models").mkdir(exist_ok=True)

joblib.dump(model, "models/isolation_forest.pkl")
joblib.dump(scaler, "models/scaler.pkl")

# ----------------------------------
# 7. SAVE PREDICTIONS
# ----------------------------------

output_path = Path("Datasets/Processed/opel_anomaly_results.csv")

df.to_csv(output_path, index=False)

# ----------------------------------
# 8. DISPLAY RESULTS
# ----------------------------------

normal = (predictions == 1).sum()
anomaly = (predictions == -1).sum()

print("\n========== MODEL RESULTS ==========")

print("Total records:", len(df))
print("Normal records:", normal)
print("Anomalies detected:", anomaly)

print("\nAnomaly percentage:",
      round((anomaly / len(df)) * 100, 2), "%")

print("\nModel saved successfully!")
print("Predictions saved:", output_path)
