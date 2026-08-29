"""
evaluate.py
-----------
Full evaluation of the saved best model:
 - confusion matrix (plot)
 - precision / recall / F1 per class
 - top positive-predictive and negative-predictive words/bigrams
   (interpretability — shows *why* the model predicts what it predicts,
   not just a black-box accuracy number)
"""

import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, classification_report, ConfusionMatrixDisplay
)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
REPORTS_DIR = os.path.join(os.path.dirname(__file__), "reports")


def load_artifacts():
    model = joblib.load(os.path.join(MODELS_DIR, "model.joblib"))
    vectorizer = joblib.load(os.path.join(MODELS_DIR, "vectorizer.joblib"))
    model_name = joblib.load(os.path.join(MODELS_DIR, "model_name.joblib"))
    X_test, y_test = joblib.load(os.path.join(MODELS_DIR, "test_split.joblib"))
    return model, vectorizer, model_name, X_test, y_test


def plot_confusion_matrix(model, vectorizer, X_test, y_test):
    X_test_vec = vectorizer.transform(X_test)
    preds = model.predict(X_test_vec)

    cm = confusion_matrix(y_test, preds, labels=["neg", "pos"])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["neg", "pos"])
    fig, ax = plt.subplots(figsize=(5, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion matrix — test set")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "confusion_matrix.png"), dpi=150)
    plt.close()

    print("=== Classification report ===")
    print(classification_report(y_test, preds, target_names=["neg", "pos"]))


def plot_top_predictive_words(model, vectorizer, model_name, top_n=15):
    """Works for both Logistic Regression (coef_) and Naive Bayes
    (feature_log_prob_) since either could have won train.py's comparison."""
    feature_names = np.array(vectorizer.get_feature_names_out())

    if model_name == "logistic_regression":
        # positive class = 'pos' (alphabetically second -> coef_ points toward it)
        coefs = model.coef_[0]
        top_pos_idx = np.argsort(coefs)[-top_n:]
        top_neg_idx = np.argsort(coefs)[:top_n]
        pos_words, pos_scores = feature_names[top_pos_idx], coefs[top_pos_idx]
        neg_words, neg_scores = feature_names[top_neg_idx], coefs[top_neg_idx]
    else:  # naive_bayes
        classes = list(model.classes_)
        pos_i, neg_i = classes.index("pos"), classes.index("neg")
        log_diff = model.feature_log_prob_[pos_i] - model.feature_log_prob_[neg_i]
        top_pos_idx = np.argsort(log_diff)[-top_n:]
        top_neg_idx = np.argsort(log_diff)[:top_n]
        pos_words, pos_scores = feature_names[top_pos_idx], log_diff[top_pos_idx]
        neg_words, neg_scores = feature_names[top_neg_idx], log_diff[top_neg_idx]

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].barh(pos_words, pos_scores, color="#4C72B0")
    axes[0].set_title("Most predictive of POSITIVE sentiment")
    axes[1].barh(neg_words, neg_scores, color="#DD8452")
    axes[1].set_title("Most predictive of NEGATIVE sentiment")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "top_predictive_words.png"), dpi=150)
    plt.close()


def run_evaluation():
    os.makedirs(REPORTS_DIR, exist_ok=True)
    model, vectorizer, model_name, X_test, y_test = load_artifacts()
    print(f"Evaluating model: {model_name}\n")
    plot_confusion_matrix(model, vectorizer, X_test, y_test)
    plot_top_predictive_words(model, vectorizer, model_name)
    print(f"Saved confusion_matrix.png and top_predictive_words.png to {REPORTS_DIR}/")


if __name__ == "__main__":
    run_evaluation()
