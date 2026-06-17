# Lifecycle stage 5 — Model Building (FastText embeddings)
"""
Train FastText embeddings on the cleaned corpus.

FastText is Word2Vec's smarter cousin: it breaks each word into character
n-grams (sub-words), so it can build a vector for a word it never saw in
training — including rare words and misspellings like "pasword". That makes
it a great fit for messy, real-world knowledge-base text.

The document_vector helper here works the same way as the Word2Vec one
(average the word vectors), so the two pipelines stay interchangeable.
"""

import numpy as np
import pandas as pd
from gensim.models import FastText

from src.utils import paths


def document_vector(model, text):
    """Average FastText word vectors into one dense document vector.

    Unlike Word2Vec, FastText can vector-ise unknown words from their
    sub-words, but we still guard against a completely empty document.
    """
    words = str(text).split()
    vectors = []
    for w in words:
        try:
            vectors.append(model.wv[w])  # works even for unseen words
        except KeyError:
            continue

    if not vectors:
        return np.zeros(model.vector_size, dtype=np.float32)

    return np.mean(vectors, axis=0)


def train_fasttext():
    """Train and save the FastText model."""
    df = pd.read_pickle(paths.PROCESSED_PKL)
    df["clean_text"] = df["clean_text"].fillna("")

    sentences = [text.split() for text in df["clean_text"]]

    model = FastText(
        sentences=sentences,
        vector_size=100,   # same size as Word2Vec for a fair comparison
        window=5,
        min_count=2,
        min_n=3,           # shortest character n-gram
        max_n=6,           # longest character n-gram
        epochs=30,
        workers=4,
        seed=42,
    )
    model.save(paths.FASTTEXT_MODEL)
    print(f"FastText trained: {len(model.wv.index_to_key)} words -> {paths.FASTTEXT_MODEL}")
    return model


if __name__ == "__main__":
    model = train_fasttext()
    # FastText can score a misspelling it never saw, thanks to sub-words.
    if "password" in model.wv:
        print("\nNearest to 'pasword' (a misspelling FastText still handles):")
        for w, s in model.wv.most_similar("pasword", topn=5):
            print(f"  {w} ({s:.2f})")
