
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI OBD-II Vehicle Monitoring",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 AI-Based OBD-II Vehicle Monitoring System")
st.caption(
    "Edge-Based Telematics | AI Anomaly Detection | "
    "DTC Prediction | Vehicle Parameter Forecasting"
)

st.info(
    "DEMO MODE: This dashboard replays three independent "
    "processed datasets. It is not connected to a live vehicle."
)

# =====================================================
# 2. CONFIGURATION
# =====================================================

OPEL_FILE = "Datasets/Processed/opel_cleaned.csv"

AUTOSENSE_FILE = (
    "Datasets/Processed/autosense_test_deduplicated.csv"
)

LSTM_FILE = "Datasets/Processed/lstm_test.npz"

ISOLATION_FEATURES = [
    "THROTTLE_POS",
    "SPEED",
    "RPM",
    "ELM_VOLTAGE",
    "MAF",
    "ENGINE_LOAD",
    "COOLANT_TEMP"
]

LSTM_FEATURES = [
    "RPM",
    "SPEED",
    "THROTTLE_POS",
    "MAF",
    "COOLANT_TEMP",
    "ENGINE_LOAD",
    "ELM_VOLTAGE"
]

LSTM_TARGETS = [
    "RPM",
    "SPEED",
    "ENGINE_LOAD"
]

RF_FEATURES = [
    "LOAD_PCT",
    "ECT",
    "MAP",
    "RPM",
    "VSS",
    "IAT",
    "MAF",
    "FRP",
    "BARO",
    "VPWR",
    "AAT"
]

DTC_CODES = [
    "P0562", "P0113", "P0102", "P0403", "P0404",
    "P2562", "P0234", "P2015", "P2009", "P0107",
    "P0069", "P0089", "P0406"
]

# =====================================================
# 3. LOAD DATASETS
# =====================================================

@st.cache_data
def load_datasets():

    opel = pd.read_csv(OPEL_FILE)

    autosense = pd.read_csv(AUTOSENSE_FILE)

    lstm_data = np.load(LSTM_FILE)

    X_lstm = lstm_data["X"]
    y_lstm = lstm_data["y"]

    return opel, autosense, X_lstm, y_lstm


# =====================================================
# 4. LOAD TRAINED MODELS
# =====================================================

@st.cache_resource
def load_models():

    isolation_model = joblib.load(
        "models/isolation_forest.pkl"
    )

    isolation_scaler = joblib.load(
        "models/scaler.pkl"
    )

    rf_model = joblib.load(
        "models/random_forest_dtc_deduplicated.pkl"
    )

    lstm_model = load_model(
        "models/lstm_vehicle_prediction_weighted.keras"
    )

    lstm_feature_scaler = joblib.load(
        "models/lstm_feature_scaler.pkl"
    )

    lstm_target_scaler = joblib.load(
        "models/lstm_target_scaler.pkl"
    )

    return (
        isolation_model,
        isolation_scaler,
        rf_model,
        lstm_model,
        lstm_feature_scaler,
        lstm_target_scaler
    )


# =====================================================
# 5. INITIALIZE APPLICATION
# =====================================================

try:

    with st.spinner("Loading datasets and trained AI models..."):

        opel, autosense, X_lstm, y_lstm = load_datasets()

        (
            isolation_model,
            isolation_scaler,
            rf_model,
            lstm_model,
            lstm_feature_scaler,
            lstm_target_scaler
        ) = load_models()

    st.success("All datasets and AI models loaded successfully!")

except Exception as error:

    st.error(f"Application loading failed: {error}")
    st.stop()


# =====================================================
# 6. SIDEBAR - DATASET REPLAY CONTROLS
# =====================================================

st.sidebar.title("⚙️ Dashboard Controls")

st.sidebar.markdown("### Opel Dataset")

opel_index = st.sidebar.slider(
    "Select Opel record",
    min_value=0,
    max_value=len(opel) - 1,
    value=0,
    step=1
)

st.sidebar.markdown("### AutoSense Dataset")

autosense_index = st.sidebar.slider(
    "Select AutoSense record",
    min_value=0,
    max_value=len(autosense) - 1,
    value=0,
    step=1
)

st.sidebar.markdown("### LSTM Dataset")

lstm_index = st.sidebar.slider(
    "Select LSTM sequence",
    min_value=0,
    max_value=len(X_lstm) - 1,
    value=0,
    step=1
)

st.sidebar.divider()

st.sidebar.caption(
    "Each slider selects a record from its own independent dataset."
)


# =====================================================
# 7. DASHBOARD OVERVIEW
# =====================================================

st.header("System Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Opel Records",
        f"{len(opel):,}"
    )

with col2:
    st.metric(
        "AutoSense Records",
        f"{len(autosense):,}"
    )

with col3:
    st.metric(
        "LSTM Sequences",
        f"{len(X_lstm):,}"
    )

with col4:
    st.metric(
        "AI Models",
        "3"
    )

st.divider()


# =====================================================
# 8. ISOLATION FOREST - ANOMALY DETECTION
# =====================================================

st.header("1. AI-Based Anomaly Detection")

st.caption(
    "Dataset: Opel | Model: Isolation Forest"
)

opel_row = opel.iloc[[opel_index]]

isolation_input = opel_row[
    ISOLATION_FEATURES
].astype(float)

scaled_isolation_input = isolation_scaler.transform(
    isolation_input
)

anomaly_prediction = isolation_model.predict(
    scaled_isolation_input
)[0]

anomaly_score = isolation_model.decision_function(
    scaled_isolation_input
)[0]

is_anomaly = anomaly_prediction == -1

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Anomaly Status",
        "ANOMALY" if is_anomaly else "NORMAL"
    )

with col2:

    st.metric(
        "Anomaly Score",
        f"{anomaly_score:.5f}"
    )

with col3:

    st.metric(
        "Selected Record",
        f"{opel_index:,}"
    )

if is_anomaly:

    st.error(
        "The Isolation Forest model has flagged this "
        "sensor record as anomalous."
    )

else:

    st.success(
        "The Isolation Forest model classified this "
        "sensor record as normal."
    )

st.subheader("Opel Sensor Readings")

sensor_cols = st.columns(4)

sensor_display = [
    ("RPM", "RPM"),
    ("Speed", "SPEED"),
    ("Throttle", "THROTTLE_POS"),
    ("MAF", "MAF"),
    ("Engine Load", "ENGINE_LOAD"),
    ("Coolant Temperature", "COOLANT_TEMP"),
    ("Battery Voltage", "ELM_VOLTAGE")
]

for i, (label, column) in enumerate(sensor_display):

    with sensor_cols[i % 4]:

        value = float(opel_row.iloc[0][column])

        st.metric(
            label,
            f"{value:.2f}"
        )

st.subheader("Sensor History")

history_start = max(0, opel_index - 49)

opel_history = opel.iloc[
    history_start:opel_index + 1
]

st.line_chart(
    opel_history.set_index("timestamp")[
        ["RPM", "SPEED"]
    ]
)

st.line_chart(
    opel_history.set_index("timestamp")[
        ["ENGINE_LOAD", "THROTTLE_POS"]
    ]
)


# =====================================================
# 9. RANDOM FOREST - DTC PREDICTION
# =====================================================

st.divider()

st.header("2. AI-Based Diagnostic Trouble Code Prediction")

st.caption(
    "Dataset: AutoSense | Model: Deduplicated Random Forest"
)

rf_row = autosense.iloc[[autosense_index]]

rf_input = rf_row[
    RF_FEATURES
].astype(float)

rf_prediction = rf_model.predict(rf_input)[0]

actual_dtcs = rf_row[DTC_CODES].values[0].astype(int)

predicted_dtcs = np.asarray(
    rf_prediction
).astype(int)

predicted_codes = [
    code
    for code, value in zip(DTC_CODES, predicted_dtcs)
    if value == 1
]

actual_codes = [
    code
    for code, value in zip(DTC_CODES, actual_dtcs)
    if value == 1
]

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Predicted DTCs",
        len(predicted_codes)
    )

with col2:

    st.metric(
        "Actual DTCs",
        len(actual_codes)
    )

with col3:

    exact_match = np.array_equal(
        predicted_dtcs,
        actual_dtcs
    )

    st.metric(
        "Record Match",
        "Match" if exact_match else "Mismatch"
    )

st.subheader("Predicted Diagnostic Trouble Codes")

if predicted_codes:

    for code in predicted_codes:

        st.warning(
            f"Predicted DTC indicator: {code}"
        )

else:

    st.success(
        "No DTC indicators predicted for this record."
    )

st.subheader("Actual Dataset Labels")

if actual_codes:

    st.write(", ".join(actual_codes))

else:

    st.write("No positive DTC labels in this record.")

with st.expander("View complete DTC prediction table"):

    dtc_table = pd.DataFrame({
        "DTC": DTC_CODES,
        "Predicted": predicted_dtcs,
        "Actual": actual_dtcs
    })

    st.dataframe(
        dtc_table,
        use_container_width=True
    )

st.caption(
    "DTC outputs are model-predicted indicators, not confirmed "
    "vehicle fault diagnoses. Actual labels are dataset annotations."
)


# =====================================================
# 10. LSTM - FUTURE VEHICLE PARAMETER PREDICTION
# =====================================================

st.divider()

st.header("3. LSTM Vehicle Parameter Prediction")

st.caption(
    "Dataset: Opel-derived LSTM test sequences | "
    "Model: Weighted LSTM"
)

selected_sequence = X_lstm[
    lstm_index:lstm_index + 1
]

actual_scaled = y_lstm[
    lstm_index:lstm_index + 1
]

predicted_scaled = lstm_model.predict(
    selected_sequence,
    verbose=0
)

predicted_values = lstm_target_scaler.inverse_transform(
    predicted_scaled
)[0]

actual_values = lstm_target_scaler.inverse_transform(
    actual_scaled
)[0]

col1, col2, col3 = st.columns(3)

for i, target in enumerate(LSTM_TARGETS):

    with [col1, col2, col3][i]:

        st.metric(
            f"Predicted {target}",
            f"{predicted_values[i]:.2f}",
            delta=f"{predicted_values[i] - actual_values[i]:+.2f}"
        )

st.subheader("Prediction vs Actual")

lstm_comparison = pd.DataFrame({
    "Parameter": LSTM_TARGETS,
    "Predicted": predicted_values,
    "Actual": actual_values
})

st.dataframe(
    lstm_comparison,
    use_container_width=True
)

fig, ax = plt.subplots(figsize=(9, 4))

x = np.arange(len(LSTM_TARGETS))
width = 0.35

ax.bar(
    x - width / 2,
    actual_values,
    width,
    label="Actual"
)

ax.bar(
    x + width / 2,
    predicted_values,
    width,
    label="Predicted"
)

ax.set_xticks(x)
ax.set_xticklabels(LSTM_TARGETS)
ax.set_ylabel("Dataset Units")
ax.set_title("LSTM Prediction vs Actual")
ax.legend()

st.pyplot(fig)
plt.close(fig)

# =====================================================
# 11. LSTM INPUT SEQUENCE VISUALIZATION
# =====================================================

st.subheader("LSTM Input Sensor Sequence")

sequence = selected_sequence[0]

sequence_actual_units = lstm_feature_scaler.inverse_transform(
    sequence
)

sequence_df = pd.DataFrame(
    sequence_actual_units,
    columns=LSTM_FEATURES
)

st.line_chart(
    sequence_df[["RPM", "SPEED"]]
)

st.line_chart(
    sequence_df[["ENGINE_LOAD", "THROTTLE_POS"]]
)

# =====================================================
# 12. FOOTER
# =====================================================

st.divider()

st.subheader("System Information")

st.write(
    "**Anomaly Detection:** Isolation Forest"
)

st.write(
    "**DTC Prediction:** Multi-Output Random Forest"
)

st.write(
    "**Future Parameter Prediction:** Weighted LSTM"
)

st.write(
    "**Current Mode:** Offline Dataset Replay"
)

st.caption(
    "Research prototype. Model predictions are experimental "
    "and should not be treated as confirmed vehicle diagnoses."
)

st.success(
    "AI-Based OBD-II Vehicle Monitoring Dashboard is running."
)
