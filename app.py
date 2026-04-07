import streamlit as st
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
import sys

# Fix import path
sys.path.append("src")
from preprocess import normalize_data, create_sequences

st.set_page_config(page_title="Predictive Maintenance", layout="wide")

st.title("🔧 Predictive Maintenance System")
st.write("Upload dataset to predict Remaining Useful Life (RUL)")

# Load model
try:
    model = load_model("results/predictive_model.h5", compile=False)
    st.success("Model Loaded Successfully ✅")
except Exception as e:
    st.error(f"Model not found ❌\n{e}")
    st.stop()

# File upload
uploaded_file = st.file_uploader("Upload NASA Dataset (.txt)", type=["txt"])

if uploaded_file is not None:

    try:
        # Load dataset (FIXED whitespace handling)
        df = pd.read_csv(uploaded_file, delim_whitespace=True, header=None)
        df = df.dropna(axis=1)

        # Assign columns
        columns = ['engine_id','cycle','setting1','setting2','setting3'] + \
                  [f'sensor{i}' for i in range(1,22)]

        df.columns = columns

        st.subheader("📊 Data Preview")
        st.dataframe(df.head())

        # Normalize
        df, scaler = normalize_data(df)
        data = df.values

        # Create sequences
        X, _ = create_sequences(data, window_size=30)

        if len(X) == 0:
            st.warning("Not enough data for prediction (need at least 30 rows)")
            st.stop()

        # Predict
        predictions = model.predict(X)

        st.subheader("📈 Predictions")

        results = []

        for i in range(min(10, len(predictions))):
            rul = max(0, int(predictions[i][0]))  # avoid negative values

            if rul > 60:
                risk = "🟢 LOW"
            elif rul > 30:
                risk = "🟡 MEDIUM"
            else:
                risk = "🔴 HIGH"

            results.append({
                "Machine": i+1,
                "Remaining Life (RUL)": rul,
                "Risk Level": risk
            })

        st.dataframe(pd.DataFrame(results), use_container_width=True)

        # Graph
        st.subheader("📉 RUL Trend")
        st.line_chart(predictions[:100])

        st.success("Prediction Completed Successfully ✅")

    except Exception as e:
        st.error(f"Error processing file ❌\n{e}")