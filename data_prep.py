"""
data_prep.py
------------
Loads the NLTK 'movie_reviews' corpus (Pang & Lee, 2000 labeled reviews -
1000 positive, 1000 negative, a standard academic sentiment-analysis
benchmark) and saves it as a clean CSV for the rest of the pipeline.

Run once:
    python data_prep.py
"""

import os
import pandas as pd
import nltk
from nltk.corpus import movie_reviews

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
OUT_PATH = os.path.join(DATA_DIR, "reviews.csv")


def ensure_corpus():
    try:
        movie_reviews.fileids()
    except LookupError:
        nltk.download("movie_reviews")


def build_dataframe() -> pd.DataFrame:
    ensure_corpus()
    rows = []
    for label in movie_reviews.categories():  # 'pos', 'neg'
        for fileid in movie_reviews.fileids(label):
            text = movie_reviews.raw(fileid)
            rows.append({"review": text, "sentiment": label})
    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle
    return df


if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)
    df = build_dataframe()
    df.to_csv(OUT_PATH, index=False)
    print(f"Saved {len(df)} reviews to {OUT_PATH}")
    print(df["sentiment"].value_counts())
