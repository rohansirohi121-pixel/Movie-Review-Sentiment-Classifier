"""
app.py
------
Streamlit demo: type/paste any review text and get a live sentiment
prediction with confidence, plus a look at which words pushed the
decision each way.

Run:
    streamlit run app.py
"""

import os
import joblib
import numpy as np
import streamlit as st

from text_utils import clean_text

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")

st.set_page_config(page_title="Movie Review Sentiment Classifier", page_icon="🎬", layout="centered")


@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(MODELS_DIR, "model.joblib"))
    vectorizer = joblib.load(os.path.join(MODELS_DIR, "vectorizer.joblib"))
    model_name = joblib.load(os.path.join(MODELS_DIR, "model_name.joblib"))
    return model, vectorizer, model_name


def explain_prediction(text, model, vectorizer, model_name, top_n=8):
    """Show which words in THIS review contributed most to the prediction."""
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    feature_names = np.array(vectorizer.get_feature_names_out())
    present_idx = vec.nonzero()[1]

    if model_name == "logistic_regression":
        coefs = model.coef_[0]
        contributions = coefs[present_idx] * vec[0, present_idx].toarray().flatten()
    else:  # naive_bayes
        classes = list(model.classes_)
        pos_i, neg_i = classes.index("pos"), classes.index("neg")
        log_diff = model.feature_log_prob_[pos_i] - model.feature_log_prob_[neg_i]
        contributions = log_diff[present_idx]

    words = feature_names[present_idx]
    order = np.argsort(contributions)
    top_pos = [(words[i], contributions[i]) for i in order[::-1][:top_n] if contributions[i] > 0]
    top_neg = [(words[i], contributions[i]) for i in order[:top_n] if contributions[i] < 0]
    return top_pos, top_neg


def main():
    st.title("🎬 Movie Review Sentiment Classifier")
    st.caption(
        "TF-IDF + Logistic Regression, trained on the NLTK movie_reviews corpus "
        "(Pang & Lee, 2000 labeled reviews). Test-set accuracy: 84%."
    )

    model, vectorizer, model_name = load_artifacts()

    review_text = st.text_area(
        "Paste a movie review (or any opinionated text):",
        height=180,
        placeholder="e.g. The pacing was slow but the performances were absolutely stunning...",
    )

    if st.button("Analyze sentiment", type="primary"):
        if not review_text.strip():
            st.warning("Please enter some text first.")
            return

        cleaned = clean_text(review_text)
        vec = vectorizer.transform([cleaned])
        pred = model.predict(vec)[0]
        proba = model.predict_proba(vec)[0]
        classes = list(model.classes_)
        confidence = proba[classes.index(pred)]

        label = "Positive 😊" if pred == "pos" else "Negative 😞"
        st.subheader(f"Prediction: {label}")
        st.progress(float(confidence))
        st.write(f"Confidence: **{confidence*100:.1f}%**")

        top_pos, top_neg = explain_prediction(review_text, model, vectorizer, model_name)
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Pushed toward positive**")
            if top_pos:
                for w, score in top_pos:
                    st.write(f"`{w}`  (+{score:.2f})")
            else:
                st.write("_none found_")
        with col2:
            st.markdown("**Pushed toward negative**")
            if top_neg:
                for w, score in top_neg:
                    st.write(f"`{w}`  ({score:.2f})")
            else:
                st.write("_none found_")

    with st.expander("About this model"):
        st.markdown(
            f"""
            - **Model:** {model_name.replace('_', ' ').title()}
            - **Features:** TF-IDF, unigrams + bigrams, top 8,000 terms
            - **Training data:** 2,000 movie reviews (1,000 positive / 1,000 negative)
            - **Test accuracy:** 84% | **F1:** 0.84
            - This is a classic bag-of-words baseline — it doesn't understand
              sarcasm, negation across long distances, or context the way a
              transformer model (e.g. BERT) would. It's fast, interpretable,
              and a solid first baseline before reaching for something heavier.
            """
        )


if __name__ == "__main__":
    main()
