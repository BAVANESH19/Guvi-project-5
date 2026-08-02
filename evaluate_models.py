import numpy as np
import pandas as pd

from tensorflow.keras.models import load_model

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    hamming_loss
)

# Load data
X_val = np.load("dataset/X_val.npy")
y_val = np.load("dataset/y_val.npy")

# Load models
lstm = load_model("models/lstm_model.keras")
bilstm = load_model("models/bilstm_model.keras")

# Predict
lstm_pred = (lstm.predict(X_val) > 0.5).astype(int)
bilstm_pred = (bilstm.predict(X_val) > 0.5).astype(int)

results = []

for name, pred in [
    ("LSTM", lstm_pred),
    ("BiLSTM", bilstm_pred)
]:

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_val, pred),
        "Precision": precision_score(
            y_val,
            pred,
            average="micro",
            zero_division=0
        ),
        "Recall": recall_score(
            y_val,
            pred,
            average="micro",
            zero_division=0
        ),
        "F1 Score": f1_score(
            y_val,
            pred,
            average="micro",
            zero_division=0
        ),
        "Hamming Loss": hamming_loss(y_val, pred)
    })

df = pd.DataFrame(results)

print(df)

df.to_csv("model_comparison.csv", index=False)

print("\nSaved as model_comparison.csv")