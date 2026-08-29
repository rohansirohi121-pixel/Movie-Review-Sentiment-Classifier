"""
train.py
--------
Trains and compares two classic text-classification baselines on
TF-IDF features:
  1. Multinomial Naive Bayes  (fast, classic text baseline)
  2. Logistic Regression       (usually stronger, gives calibrated
                                 probabilities the app can show as confidence)

Saves the better model + vectorizer to models/ for the app to load.
"""

import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from text_utils import clean_text

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "reviews.csv")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")

RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_data():
    df = pd.read_csv(DATA_PATH)
    df["clean_review"] = df["review"].apply(clean_text)
    return df


def train_and_compare():
    df = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_review"], df["sentiment"],
        test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df["sentiment"]
    )

    vectorizer = TfidfVectorizer(
        max_features=8000,
        ngram_range=(1, 2),   # unigrams + bigrams (captures "not good" vs "good")
        min_df=3,
        max_df=0.9,
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    candidates = {
        "naive_bayes": MultinomialNB(),
        "logistic_regression": LogisticRegression(max_iter=1000, C=1.0, random_state=RANDOM_STATE),
    }

    results = {}
    for name, model in candidates.items():
        model.fit(X_train_vec, y_train)
        preds = model.predict(X_test_vec)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, pos_label="pos")
        results[name] = {"model": model, "accuracy": acc, "f1": f1}
        print(f"{name:22s}  accuracy={acc:.3f}  f1={f1:.3f}")

    best_name = max(results, key=lambda k: results[k]["accuracy"])
    best_model = results[best_name]["model"]
    print(f"\nBest model: {best_name} (accuracy={results[best_name]['accuracy']:.3f})")

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(best_model, os.path.join(MODELS_DIR, "model.joblib"))
    joblib.dump(vectorizer, os.path.join(MODELS_DIR, "vectorizer.joblib"))
    joblib.dump(best_name, os.path.join(MODELS_DIR, "model_name.joblib"))

    # keep the test split available for evaluate.py so metrics are reproducible
    joblib.dump((X_test, y_test), os.path.join(MODELS_DIR, "test_split.joblib"))

    print(f"Saved best model ({best_name}) + vectorizer to {MODELS_DIR}/")
    return results, best_name


if __name__ == "__main__":
    train_and_compare()
