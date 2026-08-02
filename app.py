import streamlit as st
import pickle
import re
import string
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ---------------------------
# Download NLTK
# ---------------------------
nltk.download("stopwords")
nltk.download("wordnet")

# ---------------------------
# Load Model
# ---------------------------
model = load_model("models/bilstm_model.keras")

# ---------------------------
# Load Tokenizer
# ---------------------------
with open("models/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# ---------------------------
# Labels
# ---------------------------
labels = [
    "Toxic",
    "Severe Toxic",
    "Obscene",
    "Threat",
    "Insult",
    "Identity Hate"
]

# ---------------------------
# Text Cleaning
# ---------------------------
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):

    text = text.lower()

    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(r"\d+", "", text)

    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    words = text.split()

    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]

    return " ".join(words)

# ---------------------------
# Streamlit UI
# ---------------------------
st.set_page_config(
    page_title="Comment Toxicity Detection",
    page_icon="💬",
    layout="centered"
)

st.title("💬 Comment Toxicity Detection")

st.write(
    "Detect whether a comment is Toxic and identify its toxicity category."
)

comment = st.text_area(
    "Enter Comment",
    height=150
)

# ---------------------------
# Prediction
# ---------------------------
if st.button("Predict"):

    if comment.strip() == "":
        st.warning("Please enter a comment.")
        st.stop()

    clean_comment = clean_text(comment)

    sequence = tokenizer.texts_to_sequences([clean_comment])

    sequence = pad_sequences(
        sequence,
        maxlen=150,
        padding="post",
        truncating="post"
    )

    prediction = model.predict(sequence, verbose=0)[0]

    detected = []

    for label, score in zip(labels, prediction):

        if score >= 0.50:
            detected.append((label, score))

    if len(detected) == 0:

        st.success("🟢 Non Toxic Comment")

    else:

        detected.sort(
            key=lambda x: x[1],
            reverse=True
        )

        st.subheader("Main Category")

        st.error(
            f"{detected[0][0]} ({detected[0][1]*100:.2f}%)"
        )

        st.subheader("Detected Categories")

        for label, score in detected:

            st.write(f"**{label}**")

            st.progress(float(score))

            st.write(f"{score*100:.2f}%")

    st.subheader("All Prediction Scores")

    for label, score in zip(labels, prediction):

        st.write(f"{label}")

        st.progress(float(score))

        st.write(f"{score*100:.2f}%")