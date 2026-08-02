import re
import string
import pickle
import pandas as pd
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Download NLTK resources
nltk.download("stopwords")
nltk.download("wordnet")

# Load dataset
df = pd.read_csv("dataset/train.csv")

# Target labels
labels = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate"
]

# Text preprocessing
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))

    words = text.split()

    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

# Apply cleaning
df["clean_text"] = df["comment_text"].apply(clean_text)

# Tokenization
MAX_WORDS = 50000
MAX_LEN = 150

tokenizer = Tokenizer(num_words=MAX_WORDS, oov_token="<OOV>")
tokenizer.fit_on_texts(df["clean_text"])

X = tokenizer.texts_to_sequences(df["clean_text"])
X = pad_sequences(
    X,
    maxlen=MAX_LEN,
    padding="post",
    truncating="post"
)

Y = df[labels].values

# Split dataset
X_train, X_val, y_train, y_val = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=42
)

# Save tokenizer
with open("models/tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

# Save processed data
import numpy as np

np.save("dataset/X_train.npy", X_train)
np.save("dataset/X_val.npy", X_val)
np.save("dataset/y_train.npy", y_train)
np.save("dataset/y_val.npy", y_val)

print("=" * 50)
print("Preprocessing Completed Successfully")
print("=" * 50)

print("Training Samples :", X_train.shape)
print("Validation Samples :", X_val.shape)
print("Labels :", y_train.shape)