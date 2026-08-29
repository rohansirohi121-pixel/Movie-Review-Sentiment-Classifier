# 🎬 Movie Review Sentiment Classifier

A text classification project: given a movie review, predict whether the
sentiment is **positive** or **negative**, using classic NLP techniques
(TF-IDF + a linear classifier) — with full evaluation, interpretability,
and an interactive demo.

## Dataset

Uses the **NLTK `movie_reviews` corpus** (Pang & Lee, 2004) — a standard
academic benchmark for sentiment analysis: 2,000 full-length movie
reviews, perfectly balanced (1,000 positive / 1,000 negative), sourced
from real IMDb reviews.

## Approach

1. **Preprocessing** (`text_utils.py`) — lowercase, strip HTML remnants,
   keep only letters, collapse whitespace. Shared between training and
   inference so there's no train/serve skew.
2. **EDA** (`eda.py`) — class balance, review-length distribution by
   sentiment, and most frequent words per class.
3. **Feature extraction** — TF-IDF over unigrams + bigrams (bigrams matter
   here: "not good" and "good" should not look the same to the model),
   capped at 8,000 features.
4. **Model comparison** (`train.py`) — trains both Multinomial Naive Bayes
   and Logistic Regression, picks the better one on held-out accuracy, and
   saves it.
5. **Evaluation** (`evaluate.py`) — confusion matrix, per-class precision/
   recall/F1, and the top words/bigrams that most push the model toward
   each class (interpretability, not just a black-box score).
6. **Demo app** (`app.py`) — Streamlit app where you paste any text and
   get a live prediction, a confidence score, and a breakdown of which
   words in *your specific input* pushed the decision each way.

## Results

| Model | Accuracy | F1 |
|---|---|---|
| Multinomial Naive Bayes | 80.2% | 0.79 |
| **Logistic Regression (chosen)** | **84.0%** | **0.84** |

Balanced performance across both classes (precision/recall both ~0.83–0.85
for pos and neg) — the model isn't just favoring one class.

## Honest limitations

- **Trained on full-length reviews (avg ~750 words), so it's weaker on
  short one-line opinions.** A long, review-style paragraph classifies
  reliably; a short sentence like "this movie was brilliant" can come out
  with a weak or even wrong prediction, because TF-IDF word statistics
  need enough words to be reliable. This is a known limitation of
  bag-of-words models on short text, not a bug — documenting it honestly
  rather than only showing cherry-picked examples.
- **2,000 reviews is a small dataset by ML standards.** 84% accuracy is a
  solid, credible baseline number for this dataset size — not a number to
  inflate or oversell as production-grade.
- **No handling of sarcasm or long-range negation** (e.g. "I wanted to
  love this movie, but..."). A transformer-based model (e.g. a
  fine-tuned DistilBERT) would likely handle these much better — a clear,
  named next step, not implemented here to keep the baseline honest about
  what a classic ML pipeline can and can't do.

## Project structure

```
sentiment_classifier/
├── data_prep.py     # loads NLTK corpus -> data/reviews.csv
├── text_utils.py     # shared text-cleaning function
├── eda.py             # class balance, length distribution, top words -> reports/
├── train.py           # TF-IDF + NB vs LogReg comparison, saves best model -> models/
├── evaluate.py         # confusion matrix, classification report, top predictive words
├── app.py               # Streamlit interactive demo
├── requirements.txt
├── data/                 # generated: reviews.csv
├── models/               # generated: trained model + vectorizer
└── reports/               # generated: all plots (.png)
```

## Running it

```bash
pip install -r requirements.txt

python data_prep.py     # builds data/reviews.csv (downloads NLTK corpus once)
python eda.py            # generates EDA plots in reports/
python train.py          # trains + compares models, saves the best one
python evaluate.py       # confusion matrix + interpretability plots
streamlit run app.py     # launch the interactive demo
```

## Next steps if extending

- Swap TF-IDF + Logistic Regression for a fine-tuned transformer
  (DistilBERT via HuggingFace) to handle sarcasm and long-range context.
- Add a larger dataset (e.g. the full 50K-review IMDB dataset) to reduce
  variance and test whether short-text performance improves with more data.
- Add k-fold cross-validation instead of a single train/test split for a
  more robust accuracy estimate.
- Extend beyond binary sentiment to a 3-class (positive/neutral/negative)
  or 5-star rating regression task.
