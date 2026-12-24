"""Load movie plot summaries with their genres and split into train/val/test.

Data source: CMU Movie Summary Corpus
  - plot_summaries.txt: two tab-separated columns, no header
      (Wikipedia movie ID, plot summary)
  - movie.metadata.tsv: tab-separated, no header; column 0 is the Wikipedia
      movie ID and column 8 is the genres as a JSON-style dictionary
"""
import csv
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

RAW_DIR = Path("data/raw")
PLOTS_PATH = RAW_DIR / "plot_summaries.txt"
METADATA_PATH = RAW_DIR / "movie.metadata.tsv"

SEED = 42          # fixed seed so every run gives the same split
TEST_SIZE = 0.30   # 30% held out, then split in half -> 15% val, 15% test


def parse_genres(raw):
    """Turn the genre field into a sorted list of genre names.

    The field looks like: {"/m/01jfsb": "Thriller", "/m/02n4kr": "Mystery"}
    We keep only the names ("Thriller", "Mystery") and ignore the IDs.
    """
    if not isinstance(raw, str) or not raw.strip():
        return []
    try:
        genre_dict = json.loads(raw)
    except json.JSONDecodeError:
        return []
    return sorted(set(genre_dict.values()))


def load_dataset():
    """Join plots and genres, then drop rows with an empty plot or no genres."""
    # quoting=csv.QUOTE_NONE: the files contain raw quote characters that
    # would otherwise confuse the parser.
    plots = pd.read_csv(
        PLOTS_PATH,
        sep="\t",
        header=None,
        names=["wiki_id", "plot"],
        dtype={"wiki_id": str},
        quoting=csv.QUOTE_NONE,
    )

    metadata = pd.read_csv(
        METADATA_PATH,
        sep="\t",
        header=None,
        names=["wiki_id", "freebase_id", "name", "release_date", "revenue",
               "runtime", "languages", "countries", "genres_raw"],
        dtype={"wiki_id": str},
        quoting=csv.QUOTE_NONE,
    )

    # Keep only the columns we need, then join on the Wikipedia movie ID
    metadata = metadata[["wiki_id", "name", "genres_raw"]]
    df = plots.merge(metadata, on="wiki_id", how="inner")

    # Parse genres into a Python list for each movie
    df["genres"] = df["genres_raw"].apply(parse_genres)

    # Drop rows with an empty or missing plot
    df["plot"] = df["plot"].fillna("").str.strip()
    df = df[df["plot"] != ""]

    # Drop movies with no genre labels (they can't be used for training)
    df = df[df["genres"].str.len() > 0]

    # Remove duplicate movies so the same movie can't appear in two splits
    df = df.drop_duplicates(subset="wiki_id")

    return df[["wiki_id", "name", "plot", "genres"]].reset_index(drop=True)


def split_dataset(df):
    """Split into train (70%), validation (15%), and test (15%)."""
    train_df, temp_df = train_test_split(
        df, test_size=TEST_SIZE, random_state=SEED, shuffle=True
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, random_state=SEED, shuffle=True
    )
    return train_df, val_df, test_df


if __name__ == "__main__":
    data = load_dataset()
    train_df, val_df, test_df = split_dataset(data)
    print(f"Total movies: {len(data)}")
    print(f"Train: {len(train_df)}  Val: {len(val_df)}  Test: {len(test_df)}")
    print("Example row:")
    print(data.iloc[0][["name", "genres"]].to_dict())