
import os
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# CONFIGURATION
# ==========================================

os.makedirs("models", exist_ok=True)
os.makedirs("Datasets/Processed", exist_ok=True)

tf.keras.utils.set_random_seed(42)

EPOCHS = 50
BATCH_SIZE = 128

TARGETS = ["RPM", "SPEED", "ENGINE_LOAD"]

MODEL_PATH = "models/lstm_vehicle_prediction_weighted.keras"

# ==========================================
# LOAD DATASETS
# ==========================================

print("Loading LSTM datasets...")

train = np.load("Datasets/Processed/lstm_train.npz")
val = np.load("Datasets/Processed/lstm_validation.npz")
test = np.load("Datasets/Processed/lstm_test.npz")

X_train, y_train = train["X"], train["y"]
X_val, y_val = val["X"], val["y"]
X_test, y_test = test["X"], test["y"]

print("Training:", X_train.shape, y_train.shape)
print("Validation:", X_val.shape, y_val.shape)
print("Testing:", X_test.shape, y_test.shape)

# ==========================================
# LOAD TARGET SCALER
# ==========================================

target_scaler = joblib.load(
    "models/lstm_target_scaler.pkl"
)

# Recover original Engine Load values
y_train_original = target_scaler.inverse_transform(
    y_train
)

engine_load_train = y_train_original[:, 2]

# ==========================================
# CREATE SAMPLE WEIGHTS
# ==========================================

print("\nCreating Engine Load sample weights...")

# Samples at or below 30 receive weight 1.
# Higher-load samples gradually receive more weight.
sample_weights = 1.0 + 1.5 * np.clip(
    (engine_load_train - 30.0) / 30.0,
    0.0,
    1.0
)

# Normalize weights to keep average weight at 1
sample_weights = sample_weights / np.mean(sample_weights)

print("Average weight:", np.mean(sample_weights))
print("Minimum weight:", np.min(sample_weights))
print("Maximum weight:", np.max(sample_weights))

print(
    "Samples with Engine Load above 30:",
    np.sum(engine_load_train > 30)
)

# ==========================================
# BUILD LSTM MODEL
# ==========================================

print("\nCreating weighted LSTM model...")

model = Sequential([
    Input(shape=(30, 7)),
    LSTM(64, return_sequences=True),
    Dropout(0.2),
    LSTM(32),
    Dropout(0.2),
    Dense(32, activation="relu"),
    Dense(3)
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="mse",
    metrics=["mae"]
)

model.summary()

# ==========================================
# CALLBACKS
# ==========================================

callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True
    ),

    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=4,
        min_lr=0.00001
    ),

    ModelCheckpoint(
        MODEL_PATH,
        monitor="val_loss",
        save_best_only=True
    )
]

# ==========================================
# TRAIN MODEL
# ==========================================

print("\nStarting weighted LSTM training...")
print("Please wait...")

history = model.fit(
    X_train,
    y_train,
    sample_weight=sample_weights,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=callbacks,
    shuffle=True,
    verbose=1
)

# ==========================================
# SAVE TRAINING HISTORY
# ==========================================

history_df = pd.DataFrame(history.history)

history_df.to_csv(
    "Datasets/Processed/lstm_weighted_training_history.csv",
    index=False
)

# ==========================================
# LOAD BEST MODEL
# ==========================================

print("\nLoading best weighted model...")

best_model = tf.keras.models.load_model(
    MODEL_PATH
)

# ==========================================
# GENERATE PREDICTIONS
# ==========================================

print("\nGenerating test predictions...")

predictions_scaled = best_model.predict(
    X_test,
    batch_size=BATCH_SIZE,
    verbose=1
)

y_actual = target_scaler.inverse_transform(y_test)

y_predicted = target_scaler.inverse_transform(
    predictions_scaled
)

# ==========================================
# EVALUATION
# ==========================================

print("\n========== WEIGHTED LSTM EVALUATION ==========")

results = []

for i, target in enumerate(TARGETS):

    mae = mean_absolute_error(
        y_actual[:, i],
        y_predicted[:, i]
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_actual[:, i],
            y_predicted[:, i]
        )
    )

    r2 = r2_score(
        y_actual[:, i],
        y_predicted[:, i]
    )

    results.append({
        "Target": target,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print(f"\n{target}")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")

results_df = pd.DataFrame(results)

results_df.to_csv(
    "Datasets/Processed/lstm_weighted_evaluation.csv",
    index=False
)

# ==========================================
# SAVE PREDICTIONS
# ==========================================

prediction_df = pd.DataFrame()

for i, target in enumerate(TARGETS):

    prediction_df[f"Actual_{target}"] = y_actual[:, i]

    prediction_df[f"Predicted_{target}"] = (
        y_predicted[:, i]
    )

prediction_df.to_csv(
    "Datasets/Processed/lstm_weighted_predictions.csv",
    index=False
)

# ==========================================
# COMPARE WITH BASELINE
# ==========================================

baseline_path = "Datasets/Processed/lstm_evaluation.csv"

if os.path.exists(baseline_path):

    baseline = pd.read_csv(baseline_path)

    comparison = baseline.merge(
        results_df,
        on="Target",
        suffixes=("_Baseline", "_Weighted")
    )

    print("\n========== BASELINE VS WEIGHTED ==========")

    print(comparison.to_string(index=False))

    comparison.to_csv(
        "Datasets/Processed/lstm_model_comparison.csv",
        index=False
    )

# ==========================================
# FINAL STATUS
# ==========================================

print("\n========================================")
print("WEIGHTED LSTM TRAINING COMPLETED!")
print("========================================")

print("\nSaved files:")
print("Model:", MODEL_PATH)
print("Evaluation: Datasets/Processed/lstm_weighted_evaluation.csv")
print("Predictions: Datasets/Processed/lstm_weighted_predictions.csv")
print("History: Datasets/Processed/lstm_weighted_training_history.csv")
print("Comparison: Datasets/Processed/lstm_model_comparison.csv")
