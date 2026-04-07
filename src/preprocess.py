import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler


def load_data(path):
    df = pd.read_csv(path)
    return df


def normalize_data(df):

    scaler = MinMaxScaler()

    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns

    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

    return df, scaler


def create_sequences(data, window_size=30):

    X = []
    y = []

    for i in range(len(data) - window_size):

        X.append(data[i:i+window_size])
        y.append(data[i+window_size])

    return np.array(X), np.array(y)

def load_data(path):
    df = pd.read_csv(path, sep=" ", header=None)
    df = df.dropna(axis=1)
    return df