from flask import Flask, render_template, request, jsonify
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F
import os
import pandas as pd
import statistics
import numpy as np
import random

app = Flask(__name__)

# ---------------- Load model ----------------
print("Loading sentiment analysis model...")
tokenizer = AutoTokenizer.from_pretrained("cardiffnlp/twitter-roberta-base-sentiment")
model = AutoModelForSequenceClassification.from_pretrained("cardiffnlp/twitter-roberta-base-sentiment")
print("Model loaded successfully!")

# ---------------- Load Trump dataset ----------------
trump_path = os.path.join(os.path.dirname(__file__), "trump_presidency_tweets_2017_2020.csv")
trump_df = None
if os.path.exists(trump_path):
    print("Loading Trump tweets dataset...")
    try:
        trump_df = pd.read_csv(trump_path, parse_dates=["created_at"])
        print(f"Successfully loaded {len(trump_df)} tweets from {trump_path}")
    except Exception as e:
        print(f"Error loading CSV: {e}")
        trump_df = None
else:
    print(f"Error: trump_presidency_tweets_2017_2020.csv not found at {trump_path}")

# ---------------- Helper functions ----------------
def time_adjusted_mssd(values, deltas):
    n = len(values)
    if n < 2:
        return 0.0
    diffs = []
    for i in range(n - 1):
        delta_x = values[i + 1] - values[i]
        time_delta = max(deltas[i], 1)
        diffs.append((delta_x ** 2) / time_delta)
    if not diffs:
        return 0.0
    median_t = statistics.median(deltas) if deltas else 1
    return (median_t / (n - 1)) * sum(diffs)


def compute_stats(values, times):
    if not values or len(values) < 2:
        return {"mean": 0.0, "sd": 0.0, "mssd": 0.0}
    mean_val = float(np.mean(values))
    sd_val = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    deltas = []
    for i in range(len(times) - 1):
        delta_seconds = (times[i + 1] - times[i]).total_seconds()
        delta_hours = max(delta_seconds / 3600, 0.1)
        deltas.append(delta_hours)
    mssd_val = time_adjusted_mssd(values, deltas) if deltas else 0.0
    return {"mean": mean_val, "sd": sd_val, "mssd": mssd_val}


def preprocess_tweet(text):
    if pd.isna(text):
        return ""
    text = str(text)
    text = " ".join([word for word in text.split() if not word.startswith("http")])
    text = " ".join(text.split())
    return text

# ---------------- Routes ----------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/sentiment")
def sentiment():
    return render_template("sentiment.html")


@app.route("/clock")
def clock():
    return render_template("clock.html")


@app.route("/trump")
def trump():
    if trump_df is None:
        return (
            "<h1>Error: Trump dataset not found</h1>"
            "<p>Please ensure 'trump_presidency_tweets_2017_2020.csv' is in the same directory as app.py</p>",
            500,
        )
    return render_template("trump.html")


# ---------- NEW ROUTE for single fake tweet ----------
@app.route("/analyze", methods=["POST"])
def analyze():
    try:
        data = request.json
        text = data.get("text", "").strip()
        if not text:
            return jsonify({"error": "No text provided"}), 400

        # Run through model
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = F.softmax(outputs.logits, dim=1).squeeze().tolist()
        negative, neutral, positive = probs

        return jsonify({
            "positive": positive * 100,
            "negative": negative * 100,
            "neutral": neutral * 100
        })

    except Exception as e:
        print(f"Error in analyze: {e}")
        return jsonify({"error": f"Server error: {str(e)}"}), 500


# ---------- Existing Trump analyzer ----------
@app.route("/analyze_trump", methods=["POST"])
def analyze_trump():
    if trump_df is None:
        return jsonify({"error": "Trump dataset not found."}), 500

    try:
        data = request.json
        n = int(data.get("n", 10))

        if n < 2:
            return jsonify({"error": "Please request at least 2 tweets"}), 400
        if n > 100:
            return jsonify({"error": "Please request no more than 100 tweets for performance reasons"}), 400

        print(f"Analyzing {n} tweets...")

        max_start_idx = len(trump_df) - n
        if max_start_idx < 0:
            max_start_idx = 0

        # Try up to 10 times to get enough valid tweets
        attempts = 0
        sentiments = []
        while attempts < 10:
            start_idx = random.randint(0, max_start_idx)
            sample = trump_df.iloc[start_idx : start_idx + n].copy()
            sample = sample.sort_values("created_at").reset_index(drop=True)

            sentiments = []
            for idx, row in sample.iterrows():
                text = preprocess_tweet(row["text"])
                if not text.strip():
                    continue
                time = row["created_at"]
                if isinstance(time, str):
                    time = pd.to_datetime(time)
                try:
                    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
                    with torch.no_grad():
                        outputs = model(**inputs)
                        probs = F.softmax(outputs.logits, dim=1).squeeze().tolist()
                    negative, neutral, positive = probs
                    sentiments.append(
                        {
                            "tweet": text,
                            "time": time.isoformat(),
                            "positive": round(positive * 100, 2),
                            "negative": round(negative * 100, 2),
                            "neutral": round(neutral * 100, 2),
                        }
                    )
                except Exception as e:
                    print(f"Error processing tweet at sample idx {idx}: {e}")
                    continue

            if len(sentiments) >= 2:
                break
            attempts += 1

        if len(sentiments) < 2:
            return jsonify(
                {"error": f"Could not process enough valid tweets ({len(sentiments)}) after 10 attempts. Try a smaller n."}
            ), 400

        sentiments = sorted(sentiments, key=lambda s: s["time"])

        pos_vals = [s["positive"] for s in sentiments]
        neg_vals = [s["negative"] for s in sentiments]
        times = [pd.to_datetime(s["time"]) for s in sentiments]

        pos_stats = compute_stats(pos_vals, times)
        neg_stats = compute_stats(neg_vals, times)

        return jsonify(
            {
                "sentiments": sentiments,
                "mean_positive": pos_stats["mean"],
                "sd_positive": pos_stats["sd"],
                "mssd_positive": pos_stats["mssd"],
                "mean_negative": neg_stats["mean"],
                "sd_negative": neg_stats["sd"],
                "mssd_negative": neg_stats["mssd"],
                "total_processed": len(sentiments),
            }
        )

    except Exception as e:
        print(f"Error in analyze_trump: {e}")
        return jsonify({"error": f"Server error: {str(e)}"}), 500


# ---------------- Run app ----------------
if __name__ == "__main__":
    print("Starting Sentiment Analyzer...")
    app.run(debug=True, host="0.0.0.0", port=5000)
