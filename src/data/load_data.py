# Lifecycle stage 3 — Data Understanding
"""
Load the knowledge-base article corpus into a pandas DataFrame.

Returns a DataFrame with four columns: article_id, category, title, content.

Two sources are supported, in priority order:
  1. The real BBC News dataset, if you have unpacked it into data/raw/bbc/
     (folders per category, one .txt file per article: first line = title,
     the rest = content).
  2. The bundled sample corpus in data/sample/sample_articles.csv, so the
     project runs out of the box with no download.
"""

import os
import glob
import pandas as pd

from src.utils import paths


def _load_bbc_folder(bbc_dir):
    """Read the classic BBC layout: data/raw/bbc/<category>/<id>.txt."""
    records = []
    article_id = 0

    for category in sorted(os.listdir(bbc_dir)):
        cat_path = os.path.join(bbc_dir, category)
        if not os.path.isdir(cat_path):
            continue

        for txt_path in sorted(glob.glob(os.path.join(cat_path, "*.txt"))):
            # latin-1 + errors="ignore" because BBC files contain stray bytes
            with open(txt_path, "r", encoding="latin-1", errors="ignore") as f:
                lines = [line.strip() for line in f if line.strip()]

            if not lines:
                continue  # skip empty files

            title = lines[0]
            content = " ".join(lines[1:]) if len(lines) > 1 else lines[0]

            records.append({
                "article_id": article_id,
                "category": category,
                "title": title,
                "content": content,
            })
            article_id += 1

    return pd.DataFrame(records)


def load_data():
    """Load the article corpus, preferring real BBC data over the sample."""
    if os.path.isdir(paths.BBC_DIR):
        df = _load_bbc_folder(paths.BBC_DIR)
        if len(df) > 0:
            print(f"Loaded {len(df)} BBC articles from {paths.BBC_DIR}")
            return df

    # Fall back to the bundled sample corpus
    if not os.path.exists(paths.SAMPLE_CSV):
        raise FileNotFoundError(
            "No data found. Either unpack the BBC dataset into data/raw/bbc/ "
            "or run: python data/sample/generate_sample_data.py"
        )

    df = pd.read_csv(paths.SAMPLE_CSV)
    print(f"Loaded {len(df)} sample articles from {paths.SAMPLE_CSV}")
    return df


if __name__ == "__main__":
    df = load_data()
    print(df.head())
    print(df.columns.tolist())
