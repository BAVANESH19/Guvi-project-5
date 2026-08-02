import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping

# Load data
X_train = np.load("dataset/X_train.npy")
X_val = np.load("dataset/X_val.npy")
y_train = np.load("dataset/y_train.npy")
y_val = np.load("dataset/y_val.npy")

MAX_WORDS = 50000
MAX_LEN = 150

# Build BiLSTM model
model = Sequential([
    Embedding(input_dim=MAX_WORDS,
              output_dim=128,
              input_length=MAX_LEN),

    Bidirectional(LSTM(64)),

    Dropout(0.5),

    Dense(64, activation="relu"),

    Dense(6, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=5,
    batch_size=128,
    callbacks=[early_stop]
)

model.save("models/bilstm_model.keras")

print("\nBiLSTM Model Saved Successfully")