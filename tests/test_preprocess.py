"""Tests for clean_text: the text cleaning used in training and prediction."""

import pytest

from src.preprocess import clean_text

def test_lowercases_removes_html_urls_digits_and_stopwords():
    result = clean_text("<p>In 2020, the Visit http://x.com in 2045.</p>")
    assert result == "visit"

def test_removes_punctuation_and_digits():
    result = clean_text("Dr.Smith's 3 robots!!! #1")
    assert all(ch.isalpha() or ch == " " for ch in result)

def test_removes_stopwords():
    words = clean_text("the cat is on a mat").split()
    assert "the" not in words
    assert "is" not in words

def test_lemmatizes_plural_nouns():
    assert clean_text("heroes") == "hero"

@pytest.mark.parametrize("bad_input", [None, 123, ""])
def test_non_string_or_empty_input_returns_empty_string(bad_input):
    assert clean_text(bad_input) == ""