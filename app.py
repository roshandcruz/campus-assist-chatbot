"""
app.py
------
Flask backend for the College Student Query Chatbot.

Loads the trained TF-IDF + Logistic Regression intent classifier and
serves a REST API (/chat) plus a simple web chat UI (/).
"""

import os
import re
import pickle
import random

from flask import Flask, request, jsonify, render_template

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")

CONFIDENCE_THRESHOLD = 0.18  # below this, fall back to a generic response

app = Flask(__name__)

# ---- Load model artifacts at startup ----
with open(os.path.join(MODEL_DIR, "vectorizer.pkl"), "rb") as f:
    vectorizer = pickle.load(f)
with open(os.path.join(MODEL_DIR, "classifier.pkl"), "rb") as f:
    classifier = pickle.load(f)
with open(os.path.join(MODEL_DIR, "intents.pkl"), "rb") as f:
    intents = pickle.load(f)

# Build a quick lookup: tag -> list of responses
RESPONSES = {intent["tag"]: intent["responses"] for intent in intents}


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text.strip()


def get_bot_response(user_message: str):
    """Classify the user's message and return (response_text, tag, confidence)."""
    cleaned = clean_text(user_message)

    if not cleaned:
        return random.choice(RESPONSES.get("fallback", ["Could you please type your question?"])), "fallback", 0.0

    X = vectorizer.transform([cleaned])
    probs = classifier.predict_proba(X)[0]
    classes = classifier.classes_

    best_idx = probs.argmax()
    tag = classes[best_idx]
    confidence = float(probs[best_idx])

    if confidence < CONFIDENCE_THRESHOLD or tag == "fallback":
        tag = "fallback"

    response = random.choice(RESPONSES.get(tag, RESPONSES["fallback"]))
    return response, tag, confidence


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    user_message = data.get("message", "")

    if not isinstance(user_message, str) or not user_message.strip():
        return jsonify({"error": "message field is required"}), 400

    response, tag, confidence = get_bot_response(user_message)

    return jsonify({
        "response": response,
        "intent": tag,
        "confidence": round(confidence, 3)
    })


@app.route("/health")
def health():
    return jsonify({"status": "ok", "intents_loaded": len(intents)})


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
