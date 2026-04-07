import streamlit as st
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from preprocess import load_data, normalize_data, create_sequences

st.set_page_config(page_title="Predictive Maintenance System")

st.title("🔧 Predictive Maintenance System")
st.write("Predict Remaining Useful Life (RUL) using Deep Learning")

# Load model
model = load_model("results/predictive_model.keras")

# File upload
uploaded_file = st.file_uploader("Upload Sensor Data (.txt file)", type=["txt"])

if uploaded_file is not None:

    # Read dataset
    df = pd.read_csv(uploaded_file, sep=" ", header=None)
    df = df.dropna(axis=1)

    columns = ['engine_id','cycle','setting1','setting2','setting3'] + \
              [f'sensor{i}' for i in range(1,22)]

    df.columns = columns

    st.write("### Uploaded Data Preview")
    st.dataframe(df.head())

    # Normalize
    df, scaler = normalize_data(df)

    data = df.values

    # Create sequences
    X, _ = create_sequences(data, window_size=30)

    # Predict
    predictions = model.predict(X)

    st.write("### Prediction Results")

    results = []

    for i in range(min(10, len(predictions))):
        rul = int(predictions[i][0])

        if rul > 60:
            risk = "LOW"
        elif rul > 30:
            risk = "MEDIUM"
        else:
            risk = "HIGH"

        results.append({
            "Machine": i+1,
            "RUL": rul,
            "Risk": risk
        })

    results_df = pd.DataFrame(results)

    st.dataframe(results_df)

    # Graph
    st.line_chart(predictions[:100])

    st.success("Prediction Completed ✅")