import numpy as np
from tensorflow.keras.models import load_model
from preprocess import load_data, normalize_data, create_sequences


# Load trained model (FIXED PATH ✅)
model = load_model("results/predictive_model.h5", compile=False)


# Load test data (FIXED DATASET ✅)
df = load_data("data/test_FD001.txt")

# Normalize
df, scaler = normalize_data(df)

# Convert to numpy
data = df.values

# Create sequences
X, y = create_sequences(data, window_size=30)

# Predict
predictions = model.predict(X)

print("Predictions:")
print(predictions[:10])