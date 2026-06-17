# Lifecycle stage 8 — Model Evaluation (similarity quality)
"""
Measure how good the similarity engine is.

There is no "label" for similarity, so we use the article category as a proxy
for ground truth: a good engine should mostly return documents from the SAME
category as the source. We report two numbers:

  - Precision@5: of the 5 documents returned, what fraction share the source
                 document's category (averaged over every document).
  - Top-1 accuracy: how often the single closest document is the same category.

Higher is better. On the sample corpus you should see both well above a random
baseline (which would be roughly the share of the largest category).
"""

import numpy as np

from src.similarity.engine import SimilarityEngine


def evaluate(top_k=5):
    engine = SimilarityEngine()
    df = engine.df

    if "category" not in df.columns:
        print("No 'category' column available — skipping category-based evaluation.")
        return

    precisions = []
    top1_hits = 0

    for doc_id in range(len(df)):
        source_cat = df.iloc[doc_id]["category"]
        results = engine.find_similar(doc_id, top_k=top_k)
        if not results:
            continue

        same = [r for r in results if r["category"] == source_cat]
        precisions.append(len(same) / len(results))

        if results[0]["category"] == source_cat:
            top1_hits += 1

    precision_at_k = float(np.mean(precisions)) if precisions else 0.0
    top1_accuracy = top1_hits / len(df) if len(df) else 0.0

    # Random baseline = probability two random docs share a category.
    shares = df["category"].value_counts(normalize=True)
    random_baseline = float((shares ** 2).sum())

    print("Similarity Engine Evaluation")
    print("-" * 40)
    print(f"Documents evaluated : {len(df)}")
    print(f"Precision@{top_k}        : {precision_at_k:.3f}")
    print(f"Top-1 accuracy      : {top1_accuracy:.3f}")
    print(f"Random baseline     : {random_baseline:.3f}")
    print("-" * 40)
    print("Precision well above the random baseline means the engine is "
          "ranking by meaning, not by chance.")

    return {"precision_at_k": precision_at_k, "top1_accuracy": top1_accuracy}


if __name__ == "__main__":
    evaluate()
