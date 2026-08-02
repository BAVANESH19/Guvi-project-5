import pickle
import re
import string
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Download NLTK resources
nltk.download("stopwords")
nltk.download("wordnet")

# Load trained BiLSTM model
model = load_model("models/bilstm_model.keras")

# Load tokenizer
with open("models/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# Categories
labels = [
    "Toxic",
    "Severe Toxic",
    "Obscene",
    "Threat",
    "Insult",
    "Identity Hate"
]

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# Text cleaning function
def clean_text(text):
    text = text.lower()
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


# Get comment
comment = input("Enter Comment: ")

# Clean comment
comment = clean_text(comment)

# Convert to sequence
sequence = tokenizer.texts_to_sequences([comment])

sequence = pad_sequences(
    sequence,
    maxlen=150,
    padding="post"
)

# Predict
prediction = model.predict(sequence)[0]

print("\n==============================")
print("Comment Category")
print("==============================")

detected = []

for label, score in zip(labels, prediction):
    if score >= 0.5:
        detected.append((label, score))

if len(detected) == 0:
    print("\n✅ Non Toxic Comment")

else:

    detected = sorted(
        detected,
        key=lambda x: x[1],
        reverse=True
    )

    print(f"\nMain Category : {detected[0][0]}\n")

    print("Detected Categories:\n")

    for label, score in detected:
        print(f"{label:20} {score:.2%}")