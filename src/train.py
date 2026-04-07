import numpy as np
from preprocess import load_data, normalize_data, create_sequences
from model import build_model
from sklearn.model_selection import train_test_split


# Load dataset (FIXED PATH ✅)
df = load_data("data/train_FD001.txt")

# Normalize
df, scaler = normalize_data(df)

# Convert to numpy
data = df.values

# Create sequences
X, y = create_sequences(data, window_size=30)

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Build model
model = build_model((X_train.shape[1], X_train.shape[2]))

# Train
model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=32,
    validation_data=(X_test, y_test)
)

# Save model (FIXED PATH ✅)
model.save("results/predictive_model.h5")

print("Model training complete and saved.")