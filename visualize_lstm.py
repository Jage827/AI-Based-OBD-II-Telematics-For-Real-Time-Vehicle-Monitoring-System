
import os
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# CONFIGURATION
# ==========================================

os.makedirs("Graph", exist_ok=True)

HISTORY_FILE = "Datasets/Processed/lstm_training_history.csv"
PREDICTION_FILE = "Datasets/Processed/lstm_predictions.csv"

print("Loading LSTM training results...")

history = pd.read_csv(HISTORY_FILE)
predictions = pd.read_csv(PREDICTION_FILE)

# ==========================================
# GRAPH 1: TRAINING AND VALIDATION LOSS
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(history["loss"], label="Training Loss")
plt.plot(history["val_loss"], label="Validation Loss")

plt.title("LSTM Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("Graph/lstm_training_loss.png", dpi=300)
plt.close()

print("Saved: lstm_training_loss.png")

# ==========================================
# GRAPH 2: ACTUAL VS PREDICTED VALUES
# ==========================================

targets = ["RPM", "SPEED", "ENGINE_LOAD"]

for target in targets:

    actual = predictions[f"Actual_{target}"].iloc[:500]
    predicted = predictions[f"Predicted_{target}"].iloc[:500]

    plt.figure(figsize=(12, 5))

    plt.plot(actual.to_numpy(), label="Actual")
    plt.plot(predicted.to_numpy(), label="Predicted")

    plt.title(f"LSTM Actual vs Predicted {target}")
    plt.xlabel("Test Sample")
    plt.ylabel(target)
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    filename = f"Graph/lstm_{target.lower()}_prediction.png"

    plt.savefig(filename, dpi=300)
    plt.close()

    print("Saved:", filename)

# ==========================================
# GRAPH 3: PREDICTION ERROR DISTRIBUTION
# ==========================================

for target in targets:

    actual = predictions[f"Actual_{target}"]
    predicted = predictions[f"Predicted_{target}"]

    errors = actual - predicted

    plt.figure(figsize=(9, 5))

    plt.hist(errors, bins=40, edgecolor="black")

    plt.title(f"LSTM Prediction Error Distribution - {target}")
    plt.xlabel("Prediction Error")
    plt.ylabel("Frequency")
    plt.grid(True)

    plt.tight_layout()

    filename = f"Graph/lstm_{target.lower()}_error.png"

    plt.savefig(filename, dpi=300)
    plt.close()

    print("Saved:", filename)

# ==========================================
# COMPLETION
# ==========================================

print("\n====================================")
print("LSTM VISUALIZATION COMPLETED!")
print("====================================")

print("All graphs saved inside Graph/")
