import pandas as pd

comparison = {
    "Model": ["LSTM", "BiLSTM"],
    "Training Accuracy": [0.9942, None],
    "Validation Accuracy": [0.9941, None]
}

df = pd.DataFrame(comparison)

print(df)

df.to_csv("comparison.csv", index=False)

print("\nComparison saved as comparison.csv")