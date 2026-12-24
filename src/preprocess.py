"""Text cleaning for movie plot summaries.

clean_text() is used for both training and prediction, so the two
always see text in the same format.
"""
import re

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Loaded once at import time, not on every call (faster).
# Requires: nltk.download('stopwords') and nltk.download('wordnet')
_STOPWORDS = set(stopwords.words("english"))
_LEMMATIZER = WordNetLemmatizer()

# Regular expressions for the cleaning steps
_HTML_TAG = re.compile(r"<[^>]+>")                 # matches <b>, </p>, <br/> etc.
_URL = re.compile(r"https?://\S+|www\.\S+")        # matches http://... and www...
_NON_LETTER = re.compile(r"[^a-z\s]")              # anything that is not a-z or whitespace


def clean_text(text: str) -> str:
    """Turn a raw plot summary into a cleaned string of lemmatized words."""
    # Guard against missing values (NaN or None in the data)
    if not isinstance(text, str):
        return ""

    # Step 1: Lowercase, so "Movie" and "movie" are the same word
    text = text.lower()

    # Step 2: Remove HTML tags. Replace with a space so words don't join together.
    text = _HTML_TAG.sub(" ", text)

    # Step 3: Remove URLs, which carry no meaningful genre signal
    text = _URL.sub(" ", text)

    # Step 4: Remove punctuation and digits. Only letters and spaces remain.
    # Replacing with a space keeps "don't" as two pieces ("don", "t") instead of "dont".
    text = _NON_LETTER.sub(" ", text)

    # Step 5: Split into tokens (words)
    tokens = text.split()

    # Step 6: Remove stopwords ("the", "and", "of") and very short tokens.
    # Stopwords appear in every movie, so they don't help tell genres apart.
    tokens = [t for t in tokens if t not in _STOPWORDS and len(t) > 2]

    # Step 7: Lemmatize, reducing words to their base form
    # ("chasing", "chased" -> "chase"; "explosions" -> "explosion")
    tokens = [_LEMMATIZER.lemmatize(t) for t in tokens]

    # Step 8: Join back into one string for the TF-IDF vectorizer
    return " ".join(tokens)