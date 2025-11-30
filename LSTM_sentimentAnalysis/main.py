import os
import json
from zipfile import ZipFile

import pandas as pd
from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Embedding, LSTM
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ------------------------------------------------------------------
# 0. Kaggle download (expects kaggle.json in the same directory)
# ------------------------------------------------------------------
KAGGLE_DATASET = "lakshmi25npathi/imdb-dataset-of-50k-movie-reviews"
KAGGLE_JSON = "kaggle.json"
ZIP_NAME = "imdb-dataset-of-50k-movie-reviews.zip"
CSV_NAME = "IMDB Dataset.csv"

def download_imdb_from_kaggle():
    if not os.path.exists(KAGGLE_JSON):
        raise FileNotFoundError(
            f"{KAGGLE_JSON} not found. Place your Kaggle API token file here."
        )

    kaggle_dictionary = json.load(open(KAGGLE_JSON, "r"))
    os.environ["KAGGLE_USERNAME"] = kaggle_dictionary["username"]
    os.environ["KAGGLE_KEY"] = kaggle_dictionary["key"]

    if not os.path.exists(ZIP_NAME):
        os.system(f"kaggle datasets download -d {KAGGLE_DATASET}")

    if not os.path.exists(CSV_NAME):
        with ZipFile(ZIP_NAME, "r") as zip_ref:
            zip_ref.extractall()

# ------------------------------------------------------------------
# 1. Load and preprocess data
# ------------------------------------------------------------------
def load_data():
    download_imdb_from_kaggle()
    data = pd.read_csv(CSV_NAME)  # columns: 'review', 'sentiment'
    # Map sentiment to binary labels
    data["label"] = data["sentiment"].map({"positive": 1, "negative": 0})
    reviews = data["review"].values
    labels = data["label"].values
    return reviews, labels

def prepare_tokenizer_and_sequences(texts, max_words=10000, max_len=200):
    tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
    tokenizer.fit_on_texts(texts)
    sequences = tokenizer.texts_to_sequences(texts)
    padded = pad_sequences(sequences, maxlen=max_len, padding="post", truncating="post")
    return tokenizer, padded

# ------------------------------------------------------------------
# 2. Build LSTM model
# ------------------------------------------------------------------
def build_model(max_words=10000, max_len=200, embedding_dim=64):
    model = Sequential()
    model.add(Embedding(input_dim=max_words, output_dim=embedding_dim, input_length=max_len))
    model.add(LSTM(128))
    model.add(Dense(1, activation="sigmoid"))
    model.compile(
        loss="binary_crossentropy",
        optimizer="adam",
        metrics=["accuracy"]
    )
    return model

# ------------------------------------------------------------------
# 3. Main training and evaluation
# ------------------------------------------------------------------
def main():
    max_words = 10000
    max_len = 200
    embedding_dim = 64
    batch_size = 128
    epochs = 5

    # Load data
    reviews, labels = load_data()

    # Train/validation split
    X_train, X_test, y_train, y_test = train_test_split(
        reviews, labels, test_size=0.2, random_state=42, stratify=labels
    )

    # Tokenize and pad
    tokenizer, X_train_seq = prepare_tokenizer_and_sequences(
        X_train, max_words=max_words, max_len=max_len
    )
    _, X_test_seq = prepare_tokenizer_and_sequences(
        X_test, max_words=max_words, max_len=max_len
    )

    # Build model
    model = build_model(max_words=max_words, max_len=max_len, embedding_dim=embedding_dim)
    model.summary()

    # Train
    model.fit(
        X_train_seq,
        y_train,
        validation_data=(X_test_seq, y_test),
        epochs=epochs,
        batch_size=batch_size,
        verbose=1,
    )

    # Evaluate
    loss, acc = model.evaluate(X_test_seq, y_test, verbose=0)
    print(f"Test Accuracy: {acc:.4f}")

    # Example prediction
    example_reviews = [
        "This movie was fantastic, I really loved it!",
        "Worst film I have ever seen, complete waste of time."
    ]
    example_seq = tokenizer.texts_to_sequences(example_reviews)
    example_pad = pad_sequences(example_seq, maxlen=max_len, padding="post", truncating="post")
    preds = model.predict(example_pad)
    for review, p in zip(example_reviews, preds):
        label = "positive" if p[0] >= 0.5 else "negative"
        print(f"Review: {review}\nPredicted sentiment: {label} (score={p[0]:.3f})\n")

if __name__ == "__main__":
    main()
