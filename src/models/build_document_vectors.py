# Lifecycle stage 5 — Model Building (document vectors)
"""
Turn every cleaned article into one dense document vector and stack them into
a single matrix saved as models/document_vectors.npy.

Row i of the matrix is the vector for the document whose article_id == i, so
the similarity engine can look a document up by id with a simple array index.

By default we build the vectors from the primary Word2Vec (Skip-Gram) model.
Pass model_type="fasttext" to build them from FastText instead.
"""

import numpy as np
import pandas as pd
from gensim.models import Word2Vec, FastText

from src.utils import paths
from src.features import word2vec_vectorizer, fasttext_vectorizer


def build_document_vectors(model_type="word2vec"):
    df = pd.read_pickle(paths.PROCESSED_PKL)
    df["clean_text"] = df["clean_text"].fillna("")

    if model_type == "fasttext":
        model = FastText.load(paths.FASTTEXT_MODEL)
        to_vector = fasttext_vectorizer.document_vector
    else:
        model = Word2Vec.load(paths.WORD2VEC_MODEL)
        to_vector = word2vec_vectorizer.document_vector

    # Build one vector per document, in article_id order.
    vectors = np.vstack([
        to_vector(model, text) for text in df["clean_text"]
    ]).astype(np.float32)

    np.save(paths.DOC_VECTORS, vectors)
    print(f"Built document vectors with shape {vectors.shape} ({model_type})")
    print(f"Saved: {paths.DOC_VECTORS}")
    return vectors


if __name__ == "__main__":
    build_document_vectors("word2vec")
