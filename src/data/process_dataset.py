# Lifecycle stage 4 — Data Preparation (full dataset)
"""
Run the full load-then-clean pipeline over the whole corpus, once.

It loads every article, cleans the content into a `clean_text` column,
drops anything that cleans to an empty string, then saves the result both
as a CSV (human-readable) and as a pickle the rest of the project loads.
"""

import pandas as pd

from src.utils import paths
from src.data.load_data import load_data
from src.data.preprocess import clean_batch


def process_dataset():
    paths.ensure_dirs()

    print("Loading raw articles...")
    df = load_data()

    # Handle missing values: title/content may be NaN in real data.
    df["title"] = df["title"].fillna("").astype(str)
    df["content"] = df["content"].fillna("").astype(str)

    print("Cleaning text (this is the slow step)...")
    # Clean the title + content together so short titles add useful words.
    combined = (df["title"] + " " + df["content"]).tolist()
    df["clean_text"] = clean_batch(combined)

    # Drop documents that cleaned down to nothing — they cannot be vectorised.
    before = len(df)
    df = df[df["clean_text"].str.strip() != ""].copy()
    print(f"Dropped {before - len(df)} empty documents after cleaning")

    # Re-index so article_id is a clean 0..N-1 range that lines up with the
    # rows of the document-vector matrix built in the next phase.
    df = df.reset_index(drop=True)
    df["article_id"] = df.index

    # Save a readable CSV...
    df.to_csv(paths.PROCESSED_CSV, index=False)
    # ...and the pickle the engine / API load (preserves dtypes exactly).
    df.to_pickle(paths.PROCESSED_PKL)

    print(f"Processed {len(df)} documents")
    print(f"Saved: {paths.PROCESSED_CSV}")
    print(f"Saved: {paths.PROCESSED_PKL}")
    return df


if __name__ == "__main__":
    process_dataset()
