# Lifecycle orchestration — run the full offline build pipeline in one go.
"""
Build everything from scratch:

  1. Process the corpus       (load + clean + save processed_dataset.pkl)
  2. Train Word2Vec           (CBOW + Skip-Gram, save word2vec.model)
  3. Train FastText           (save fasttext.model)
  4. Build document vectors   (save document_vectors.npy)
  5. Evaluate                 (precision@5 on category proxy)
  6. Quick demo               (top-5 similar for document 0)

Run from the project root:
    python main.py

After this finishes, start the API with:
    uvicorn src.api.app:app --reload
"""

from src.data.process_dataset import process_dataset
from src.features.word2vec_vectorizer import train_word2vec, compare_models
from src.features.fasttext_vectorizer import train_fasttext
from src.models.build_document_vectors import build_document_vectors
from src.models.evaluate import evaluate
from src.similarity.engine import SimilarityEngine


def main():
    print("\n=== STEP 1/6: Process dataset ===")
    process_dataset()

    print("\n=== STEP 2/6: Train Word2Vec (CBOW + Skip-Gram) ===")
    train_word2vec()
    compare_models("password")

    print("\n=== STEP 3/6: Train FastText ===")
    train_fasttext()

    print("\n=== STEP 4/6: Build document vectors ===")
    build_document_vectors("word2vec")

    print("\n=== STEP 5/6: Evaluate ===")
    evaluate()

    print("\n=== STEP 6/6: Demo (top 5 similar to document 0) ===")
    engine = SimilarityEngine()
    source = engine.get_document(0)
    print(f"Source [{source['category']}]: {source['title']}")
    for item in engine.find_similar(0, top_k=5):
        print(f"  {item['similarity_score']:.4f}  "
              f"[{item['category']}]  {item['title']}")

    print("\nBuild complete. Start the API with: uvicorn src.api.app:app --reload")


if __name__ == "__main__":
    main()
