"""
train_model.py
----------------
Trains an intent-classification model for the college FAQ chatbot.

Pipeline:
    1. Load patterns/tags from data/intents.json
    2. Vectorize text using TF-IDF
    3. Train a Logistic Regression classifier
    4. Save the vectorizer + classifier + intents data as .pkl files

Run:
    python model/train_model.py
"""

import json
import pickle
import os
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "intents.json")
MODEL_DIR = os.path.join(BASE_DIR, "model")


def clean_text(text: str) -> str:
    """Lowercase and strip non-alphanumeric characters for consistent matching."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text.strip()


def load_training_data():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        intents = json.load(f)["intents"]

    texts, labels = [], []
    for intent in intents:
        for pattern in intent["patterns"]:
            texts.append(clean_text(pattern))
            labels.append(intent["tag"])
    return texts, labels, intents


def main():
    texts, labels, intents = load_training_data()
    print(f"Loaded {len(texts)} training samples across {len(set(labels))} intents.")

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english", min_df=1)
    X = vectorizer.fit_transform(texts)

    # Small dataset -> train on full data, but still report a held-out split for sanity check
    if len(set(labels)) > 1 and len(texts) > 15:
        X_train, X_test, y_train, y_test = train_test_split(
            X, labels, test_size=0.2, random_state=42, stratify=None
        )
    else:
        X_train, y_train = X, labels
        X_test, y_test = X, labels

    clf = LogisticRegression(max_iter=1000, C=5.0, class_weight="balanced")
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    print("\nHeld-out evaluation:")
    print(f"Accuracy: {accuracy_score(y_test, preds):.2f}")
    print(classification_report(y_test, preds, zero_division=0))

    # Refit on ALL data before saving (maximize coverage for a small FAQ dataset)
    clf_final = LogisticRegression(max_iter=1000, C=5.0, class_weight="balanced")
    clf_final.fit(X, labels)

    with open(os.path.join(MODEL_DIR, "vectorizer.pkl"), "wb") as f:
        pickle.dump(vectorizer, f)
    with open(os.path.join(MODEL_DIR, "classifier.pkl"), "wb") as f:
        pickle.dump(clf_final, f)
    with open(os.path.join(MODEL_DIR, "intents.pkl"), "wb") as f:
        pickle.dump(intents, f)

    print("\nModel artifacts saved to /model: vectorizer.pkl, classifier.pkl, intents.pkl")


if __name__ == "__main__":
    main()
