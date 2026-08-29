"""
eda.py
------
Basic exploratory data analysis on the review dataset:
 - class balance
 - review length distribution (word count) by sentiment
 - most frequent words per class (after cleaning + stopword removal)

Saves plots to reports/.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter

from text_utils import clean_text

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "reviews.csv")
REPORTS_DIR = os.path.join(os.path.dirname(__file__), "reports")

STOPWORDS = set("""
a an the and or but if while is are was were be been being to of in on for
with as by at from this that these those it its it's he she they them his
her their our your my i you we not no so than then there here just very
""".split())


def word_freq(texts, top_n=20):
    counter = Counter()
    for t in texts:
        words = [w for w in clean_text(t).split() if w not in STOPWORDS and len(w) > 2]
        counter.update(words)
    return counter.most_common(top_n)


def run_eda():
    os.makedirs(REPORTS_DIR, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    df["word_count"] = df["review"].apply(lambda t: len(t.split()))

    print("=== Class balance ===")
    print(df["sentiment"].value_counts())

    print("\n=== Review length (words) by sentiment ===")
    print(df.groupby("sentiment")["word_count"].describe()[["mean", "std", "min", "max"]])

    # Plot 1: class balance
    plt.figure(figsize=(5, 4))
    df["sentiment"].value_counts().plot(kind="bar", color=["#4C72B0", "#DD8452"])
    plt.title("Class balance")
    plt.xlabel("Sentiment")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "class_balance.png"), dpi=150)
    plt.close()

    # Plot 2: review length distribution
    plt.figure(figsize=(6, 4))
    for sentiment, color in [("pos", "#4C72B0"), ("neg", "#DD8452")]:
        subset = df[df["sentiment"] == sentiment]["word_count"]
        plt.hist(subset, bins=30, alpha=0.6, label=sentiment, color=color)
    plt.title("Review length distribution by sentiment")
    plt.xlabel("Word count")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "length_distribution.png"), dpi=150)
    plt.close()

    # Plot 3: top words per class
    pos_top = word_freq(df[df["sentiment"] == "pos"]["review"])
    neg_top = word_freq(df[df["sentiment"] == "neg"]["review"])

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, top, title, color in [
        (axes[0], pos_top, "Top words — positive reviews", "#4C72B0"),
        (axes[1], neg_top, "Top words — negative reviews", "#DD8452"),
    ]:
        words, counts = zip(*top)
        ax.barh(words[::-1], counts[::-1], color=color)
        ax.set_title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "top_words.png"), dpi=150)
    plt.close()

    print(f"\nSaved 3 EDA plots to {REPORTS_DIR}/")


if __name__ == "__main__":
    run_eda()
