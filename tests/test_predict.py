"""Tests for predict_genres: the function the app calls."""
from pathlib import Path

import pytest

from src.predict import load_artifacts, predict_genres

SAMPLE = (
    "A team of astronauts travels to a distant planet to find a new home "
    "for humanity, but they discover an alien threat."
)

# Tests that need trained files skip themselves if they are missing
MODELS_READY = all(
    (Path("models") / f"{name}.joblib").exists()
    for name in ["vectorizer", "binarizer", "model", "thresholds"]
)
needs_models = pytest.mark.skipif(
    not MODELS_READY,
    reason="Run python -m src.train and python -m src.evaluate first",
)


def test_empty_input_returns_empty_list():
    assert predict_genres("") == []
    assert predict_genres("   ") == []


def test_non_string_input_returns_empty_list():
    assert predict_genres(None) == []


@needs_models
def test_input_with_only_stopwords_returns_empty_list():
    assert predict_genres("the and is of") == []


@needs_models
def test_returns_genre_and_probability_pairs():
    results = predict_genres(SAMPLE)
    assert isinstance(results, list)
    for genre, prob in results:
        assert isinstance(genre, str)
        assert 0.0 <= prob <= 1.0


@needs_models
def test_results_are_sorted_high_to_low():
    probs = [prob for _, prob in predict_genres(SAMPLE)]
    assert probs == sorted(probs, reverse=True)


@needs_models
def test_only_known_genres_are_returned():
    _, binarizer, _, _ = load_artifacts()
    known = set(binarizer.classes_)
    for genre, _ in predict_genres(SAMPLE):
        assert genre in known


@needs_models
def test_every_result_clears_its_threshold():
    _, binarizer, _, thresholds = load_artifacts()
    threshold_for = dict(zip(binarizer.classes_, thresholds))
    for genre, prob in predict_genres(SAMPLE):
        assert prob >= threshold_for[genre]