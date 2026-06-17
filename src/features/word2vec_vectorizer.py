# Lifecycle stage 5 — Model Building (Word2Vec embeddings)
"""
Train Word2Vec word embeddings on the cleaned corpus and turn a document into
a single dense vector by averaging its word vectors.

We train BOTH algorithms so you can compare them:
  - CBOW (sg=0):      predicts a word from its surrounding context. Faster.
  - Skip-Gram (sg=1): predicts the context from a word. Usually better on
                      smaller corpora and for capturing semantic similarity.

The Skip-Gram model is saved as the primary models/word2vec.model used by the
rest of the pipeline; both are also saved separately for the comparison.
"""

import numpy as np
import pandas as pd
from gensim.models import Word2Vec

from src.utils import paths


def document_vector(model, text):
    """Average the word vectors of a document into one dense vector.

    Words the model never saw are skipped. A document with no known words
    returns a zero vector so downstream maths never breaks.
    """
    words = str(text).split()
    vectors = [model.wv[w] for w in words if w in model.wv]

    if not vectors:
        return np.zeros(model.vector_size, dtype=np.float32)

    return np.mean(vectors, axis=0)


def _train_one(sentences, sg, save_path, label):
    """Train a single Word2Vec model and save it."""
    model = Word2Vec(
        sentences=sentences,
        vector_size=100,   # length of each word vector
        window=5,          # context words on each side
        min_count=2,       # ignore words seen fewer than twice
        sg=sg,             # 0 = CBOW, 1 = Skip-Gram
        epochs=30,         # passes over the corpus
        workers=4,         # CPU cores
        seed=42,
    )
    model.save(save_path)
    print(f"{label} trained: {len(model.wv.index_to_key)} words -> {save_path}")
    return model


def train_word2vec():
    """Train CBOW and Skip-Gram, save both, and keep Skip-Gram as primary."""
    df = pd.read_pickle(paths.PROCESSED_PKL)
    df["clean_text"] = df["clean_text"].fillna("")

    # Word2Vec learns from lists of tokens, so split each document into words.
    sentences = [text.split() for text in df["clean_text"]]

    cbow = _train_one(sentences, sg=0, save_path=paths.WORD2VEC_CBOW, label="CBOW")
    skipgram = _train_one(sentences, sg=1, save_path=paths.WORD2VEC_SKIPGRAM, label="Skip-Gram")

    # Skip-Gram is the default the rest of the project uses.
    skipgram.save(paths.WORD2VEC_MODEL)
    print(f"Primary model (Skip-Gram) saved -> {paths.WORD2VEC_MODEL}")

    return cbow, skipgram


def compare_models(word, topn=5):
    """Print the nearest words for CBOW vs Skip-Gram, side by side."""
    cbow = Word2Vec.load(paths.WORD2VEC_CBOW)
    skipgram = Word2Vec.load(paths.WORD2VEC_SKIPGRAM)

    print(f"\nWords most similar to '{word}':")
    for label, model in (("CBOW", cbow), ("Skip-Gram", skipgram)):
        if word not in model.wv:
            print(f"  {label}: '{word}' is not in the vocabulary")
            continue
        similar = model.wv.most_similar(word, topn=topn)
        pretty = ", ".join(f"{w} ({s:.2f})" for w, s in similar)
        print(f"  {label:9s}: {pretty}")


if __name__ == "__main__":
    train_word2vec()
    # Show the comparison on a word that appears in the corpus.
    compare_models("password")
