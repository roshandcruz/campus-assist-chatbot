# Campus Assist — AI Chatbot for Student Queries

A minor-project chatbot that answers student questions about **admissions, courses,
fees, internships, and placements** using NLP-based intent classification, served
through a Flask web app.

## How it works

1. **Dataset** (`data/intents.json`) — a self-created set of intents, each with
   several example phrasings ("patterns") and one or more template responses.
   Covers 16 real intents (admissions, courses, fees, internships, placements,
   greetings, thanks, goodbye) plus a `fallback` intent.
2. **Training** (`model/train_model.py`) — cleans and vectorizes the patterns with
   **TF-IDF** (uni+bi-grams), then trains a **Logistic Regression** classifier to
   predict the intent tag from new text. Artifacts are pickled to `model/`.
3. **Inference** (`app.py`) — on each incoming message, the same cleaning +
   TF-IDF transform is applied, the classifier returns a probability per intent,
   and the top intent is used **only if its confidence clears a threshold**
   (0.18); otherwise the bot returns a fallback response. This keeps the bot
   from confidently answering gibberish or out-of-scope questions.
4. **Web UI** (`templates/`, `static/`) — a simple chat interface that calls the
   `/chat` JSON API and displays the bot's reply along with the predicted intent
   and confidence (useful for demoing/debugging in a viva).

## Project structure

```
chatbot_project/
├── app.py                 # Flask app: routes, inference logic
├── requirements.txt
├── data/
│   └── intents.json       # training dataset (patterns + responses)
├── model/
│   ├── train_model.py     # training script
│   ├── vectorizer.pkl     # saved TF-IDF vectorizer (generated)
│   ├── classifier.pkl     # saved Logistic Regression model (generated)
│   └── intents.pkl        # saved intents data for response lookup (generated)
├── templates/
│   └── index.html
└── static/
    ├── style.css
    └── script.js
```

## Setup & run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model (creates the .pkl files in model/)
python model/train_model.py

# 3. Run the app
python app.py

# 4. Open in browser
http://127.0.0.1:5000
```

## API

`POST /chat`

Request:
```json
{ "message": "What is the fee structure?" }
```

Response:
```json
{
  "response": "Fee structures vary by program...",
  "intent": "fees_structure",
  "confidence": 0.56
}
```

`GET /health` — basic health check, returns how many intents are loaded.

## Deploying to Render (free hosting)

This repo is ready to deploy on [Render](https://render.com) as-is:

1. Push this project to a GitHub repository.
2. On Render: **New +** → **Web Service** → connect the repo.
3. Build Command: `pip install -r requirements.txt`
4. Start Command: `gunicorn app:app`
5. Plan: **Free** → **Create Web Service**.

Render will install dependencies and start the app using `gunicorn` (see `Procfile`)
instead of Flask's development server. After a few minutes you'll get a live URL
like `https://your-app-name.onrender.com`.

**Note:** the `model/*.pkl` files (trained model artifacts) are committed to this
repo so Render can serve the chatbot immediately without retraining. If you edit
`data/intents.json`, re-run `python model/train_model.py` locally and commit the
updated `.pkl` files before pushing.

**Free tier note:** the free plan spins down after 15 minutes of inactivity, so
the first request after idling can take 30-50 seconds while it wakes back up.
This is normal Render behavior, not an application bug.

## Extending the project

- **Grow the dataset**: add more paraphrased patterns per intent (aim for 15–20+)
  or merge in a public intent-classification dataset for extra generalization.
- **Swap the model**: the TF-IDF + Logistic Regression baseline can be replaced
  with a small neural classifier (e.g. an LSTM or a fine-tuned transformer like
  DistilBERT) for better generalization on paraphrased/misspelled input.
- **Persist conversations**: log user questions that hit the fallback intent —
  this is the best source of new training data for round two.
- **Deploy**: containerize with Docker and deploy behind a production WSGI
  server (gunicorn) instead of Flask's development server.
