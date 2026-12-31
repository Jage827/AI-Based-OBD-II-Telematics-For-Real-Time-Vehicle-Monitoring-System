
import joblib
from tensorflow.keras.models import load_model

# ==========================================
# 1. ISOLATION FOREST
# ==========================================

print("\n========== ISOLATION FOREST ==========")

isolation_model = joblib.load(
    "models/isolation_forest.pkl"
)

scaler = joblib.load(
    "models/scaler.pkl"
)

print("Model:", type(isolation_model).__name__)
print("Expected features:", isolation_model.n_features_in_)
print("Scaler features:", scaler.n_features_in_)

if hasattr(isolation_model, "feature_names_in_"):
    print("Feature names:", list(isolation_model.feature_names_in_))

# ==========================================
# 2. RANDOM FOREST
# ==========================================

print("\n========== RANDOM FOREST ==========")

rf_model = joblib.load(
    "models/random_forest_dtc_deduplicated.pkl"
)

print("Model:", type(rf_model).__name__)
print("Number of DTC models:", len(rf_model.estimators_))

first_estimator = rf_model.estimators_[0]

print("Expected input features:", first_estimator.n_features_in_)

if hasattr(first_estimator, "feature_names_in_"):
    print("Feature names:", list(first_estimator.feature_names_in_))

# ==========================================
# 3. LSTM MODEL
# ==========================================

print("\n========== LSTM MODEL ==========")

lstm_model = load_model(
    "models/lstm_vehicle_prediction_weighted.keras"
)

print("Input shape:", lstm_model.input_shape)
print("Output shape:", lstm_model.output_shape)

# ==========================================
# 4. COMPLETE
# ==========================================

print("\nMODEL INSPECTION COMPLETED!")

import joblib

print("\n========== FEATURE SCALERS ==========")

scaler_files = {
    "Isolation Forest scaler": "models/scaler.pkl",
    "LSTM feature scaler": "models/lstm_feature_scaler.pkl",
    "LSTM target scaler": "models/lstm_target_scaler.pkl"
}

for name, path in scaler_files.items():

    print("\n" + name)

    scaler = joblib.load(path)

    print("Scaler type:", type(scaler).__name__)
    print("Number of features:", scaler.n_features_in_)

    if hasattr(scaler, "feature_names_in_"):
        print("Feature names:", list(scaler.feature_names_in_))
    else:
        print("Feature names: Not stored in scaler")

    if hasattr(scaler, "mean_"):
        print("Mean values:", scaler.mean_)

    if hasattr(scaler, "scale_"):
        print("Scale values:", scaler.scale_)

print("\nFEATURE SCALER INSPECTION COMPLETED!")
