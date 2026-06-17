# Lifecycle stage 5/7 — Similarity engine (cosine similarity + ranking)
"""
The heart of the project: given a document, find the most similar documents.

It loads the saved artifacts once (the processed dataset and the precomputed
document-vector matrix) and uses cosine similarity to rank every other
document by semantic closeness. Nothing is retrained here — the engine only
reads what the build pipeline saved.
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src.utils import paths


class SimilarityEngine:
    """Loads saved artifacts and answers "what is similar to document X?"."""

    def __init__(self):
        # Load the processed dataset (titles, categories) and the vectors.
        self.df = pd.read_pickle(paths.PROCESSED_PKL)
        self.vectors = np.load(paths.DOC_VECTORS)

        if len(self.df) != len(self.vectors):
            raise ValueError(
                "Row mismatch between processed dataset and document vectors. "
                "Re-run the build pipeline (process -> train -> build vectors)."
            )

    def find_similar(self, document_id, top_k=5):
        """Return the top_k documents most similar to the given document_id."""
        if document_id < 0 or document_id >= len(self.df):
            raise IndexError(
                f"document_id {document_id} is out of range "
                f"(valid: 0..{len(self.df) - 1})"
            )

        # Cosine similarity of this document against every document.
        source_vector = self.vectors[document_id].reshape(1, -1)
        scores = cosine_similarity(source_vector, self.vectors)[0]

        # Rank highest-first, then drop the document itself.
        ranked = np.argsort(scores)[::-1]
        ranked = [i for i in ranked if i != document_id][:top_k]

        results = []
        for idx in ranked:
            row = self.df.iloc[idx]
            results.append({
                "document_id": int(idx),
                "title": str(row["title"]),
                "category": str(row.get("category", "")),
                "similarity_score": round(float(scores[idx]), 4),
            })
        return results

    def get_document(self, document_id):
        """Return the title/category of a document (used to label output)."""
        if document_id < 0 or document_id >= len(self.df):
            raise IndexError(
                f"document_id {document_id} is out of range "
                f"(valid: 0..{len(self.df) - 1})"
            )
        row = self.df.iloc[document_id]
        return {
            "document_id": int(document_id),
            "title": str(row["title"]),
            "category": str(row.get("category", "")),
        }


if __name__ == "__main__":
    engine = SimilarityEngine()
    source = engine.get_document(0)
    print("Source document:", source["title"], f"[{source['category']}]")
    print("\nTop 5 similar documents:")
    for item in engine.find_similar(0, top_k=5):
        print(f"  {item['similarity_score']:.4f}  "
              f"[{item['category']}]  {item['title']}")
