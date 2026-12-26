"""Predict movie genres from a plot description.

This module is what the app and the tests call. It loads the saved
artifacts once, then turns one plot into a ranked list of genres.
"""
from functools import lru_cache
from pathlib import Path

import joblib
from src.preprocess import clean_text

MODEL_DIR = Path("models")

@lru_cache(maxsize=1)
def load_artifacts():
    vectorizer = joblib.load(MODEL_DIR / "vectorizer.joblib")
    binarizer = joblib.load(MODEL_DIR / "binarizer.joblib")
    model = joblib.load(MODEL_DIR / "model.joblib")
    thresholds = joblib.load(MODEL_DIR / "thresholds.joblib")
    return vectorizer, binarizer, model, thresholds

def predict_genres(text):

    # Empty input has nothing to classify
    if not isinstance(text, str) or not text.strip():
        return []

    vectorizer, binarizer, model, thresholds = load_artifacts()

    # Clean the text exactly as during training
    cleaned = clean_text(text)
    if not cleaned:
        return []

    # Convert to TF-IDF numbers, shape (1, n_features) for a single plot
    X = vectorizer.transform([cleaned])

    # One probability per genre. [0] takes the row for our single plot.
    probs = model.predict_proba(X)[0]

    # Keep genres whose probability meets their own threshold
    results = []
    for genre, prob, threshold in zip(binarizer.classes_, probs, thresholds):
        if prob >= threshold:
            results.append((genre, float(prob)))

    # Most likely genres first
    results.sort(key=lambda pair: pair[1], reverse=True)
    return results


if __name__ == "__main__":
    sample = (
        "A team of astronauts travels to a distant planet to find a new home "
        "for humanity, but they discover an alien threat."
    )
    for genre, prob in predict_genres(sample):
        print(f"{genre}: {prob:.2f}")