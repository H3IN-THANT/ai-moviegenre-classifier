"""Train a TF-IDF + One-vs-Rest Logistic Regression genre classifier.

Saves three artifacts to models/:
  - vectorizer.joblib   turns cleaned text into TF-IDF numbers
  - binarizer.joblib    converts genre lists to 0/1 columns and back
  - model.joblib        the trained classifier
"""

from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

from src.dataset import load_dataset, split_dataset
from src.preprocess import clean_text

MODEL_DIR = Path("models")

def build_vectorizer():
    """TF-IDF on words and two-word phrases.

    - ngram_range=(1, 2): single words and word pairs ("space", "space station")
    - max_features=50000: keep only the 50k most useful terms
    - min_df=2: ignore words that appear in fewer than 2 plots (likely noise)
    - sublinear_tf=True: use 1 + log(count) so very frequent words don't dominate
    """
    return TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=50000,
        min_df=2,
        sublinear_tf=True,
    )

def build_model():
    """One separate logistic regression per genre.

    class_weight='balanced' gives rare genres more weight, so the model
    doesn't ignore them just because common genres like Drama are more frequent.
    """
    return OneVsRestClassifier(
        LogisticRegression(class_weight="balanced", max_iter=1000)
    )

def main():
    df = load_dataset()
    train_df, val_df, test_df = split_dataset(df)
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    X_train_text = train_df["plot"].apply(clean_text)
    X_test_text = test_df["plot"].apply(clean_text)

    binarizer = MultiLabelBinarizer()
    y_train = binarizer.fit_transform(train_df["genres"])
    y_test = binarizer.transform(test_df["genres"])
    print(f"Genres: {len(binarizer.classes_)}")

    #Turn text into TF-IDF vectors

    vectorizer = build_vectorizer()
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)
    print(f"TF-IDF vectors: {X_train.shape[1]}")

    model = build_model()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    micro_f1 = f1_score(y_test, y_pred, average="micro", zero_division=0)
    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    print(f"Micro F1: {micro_f1:.4f}, Macro F1: {macro_f1:.4f}")

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(vectorizer, MODEL_DIR / "vectorizer.joblib")
    joblib.dump(binarizer, MODEL_DIR / "binarizer.joblib")
    joblib.dump(model, MODEL_DIR / "model.joblib")
    print("Saved vectorizer, binarizer, and model to models/")

if __name__ == "__main__":
    main()