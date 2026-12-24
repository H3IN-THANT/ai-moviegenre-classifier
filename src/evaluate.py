"""Tune a probability threshold per genre on validation data,
then report per-genre precision, recall, and F1 on the test split.

Run after src/train.py, which saves the model artifacts to models/.
"""
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import classification_report, f1_score

from src.dataset import load_dataset, split_dataset
from src.preprocess import clean_text

MODEL_DIR = Path("models")
DEFAULT_THRESHOLD = 0.5  # default threshold for predicting a genre
THRESHOLD_GRID = np.arange(0.05, 0.96, 0.05)
  # thresholds to try for each genre

def  tune_thresholds(y_true, probs):
    """Pick the best threshold for each genre using validation data.

    For each genre, try every threshold in the grid and keep the one
    that gives the highest F1 score for that genre.
    """
    thresholds = np.full(y_true.shape[1], DEFAULT_THRESHOLD)
    for j in range(y_true.shape[1]):
        #If the genre has no positive examples in the validation set, we can't tune it.
        if y_true[:, j].sum() == 0:
            continue
        best_f1, best_t = -1.0, DEFAULT_THRESHOLD
        for t in THRESHOLD_GRID:
            preds = (probs[:, j] >= t).astype(int)
            f1 = f1_score(y_true[:, j], preds, zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, t
        thresholds[j] = best_t

    return thresholds

def apply_thresholds(probs, thresholds):
    """Convert probabilities to binary predictions using the given thresholds."""
    return (probs >= thresholds).astype(int)

def main():
    # 1. Load the same split that training used
    df = load_dataset()
    _, val_df, test_df = split_dataset(df)

    # 2. Load the saved artifacts
    vectorizer = joblib.load(MODEL_DIR / "vectorizer.joblib")
    binarizer = joblib.load(MODEL_DIR / "binarizer.joblib")
    model = joblib.load(MODEL_DIR / "model.joblib")

    # 3. Prepare validation and test inputs the same way as training
    X_val = vectorizer.transform(val_df["plot"].apply(clean_text))
    X_test = vectorizer.transform(test_df["plot"].apply(clean_text))
    y_val = binarizer.transform(val_df["genres"])
    y_test = binarizer.transform(test_df["genres"])

    # 4. Get a probability for every genre, for every movie
    val_probs = model.predict_proba(X_val)
    test_probs = model.predict_proba(X_test)

    # 5. Tune thresholds on VALIDATION only
    thresholds = tune_thresholds(y_val, val_probs)
    joblib.dump(thresholds, MODEL_DIR / "thresholds.joblib")

    # 6. Compare default (0.5) vs tuned thresholds on the TEST split
    default_pred = apply_thresholds(test_probs, DEFAULT_THRESHOLD)
    tuned_pred = apply_thresholds(test_probs, thresholds)
    print(f"Test macro F1 at 0.5 threshold:   "
          f"{f1_score(y_test, default_pred, average='macro', zero_division=0):.4f}")
    print(f"Test macro F1 at tuned thresholds: "
          f"{f1_score(y_test, tuned_pred, average='macro', zero_division=0):.4f}")

    # 7. Per-genre report on TEST, using the tuned thresholds
    print("\nPer-genre report (test split, tuned thresholds):")
    print(classification_report(
        y_test, tuned_pred,
        target_names=binarizer.classes_,
        zero_division=0,
    ))


if __name__ == "__main__":
    main()