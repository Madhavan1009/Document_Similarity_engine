# Lifecycle stage 7 — Model Testing (interactive predictions)
"""
Interactive command-line tool to try the similarity engine.

Type a document_id and instantly see the 5 most similar articles. It loads the
saved artifacts once and loops, so you can explore the corpus quickly.
"""

from src.similarity.engine import SimilarityEngine


def main():
    engine = SimilarityEngine()
    max_id = len(engine.df) - 1
    print(f"Similarity engine ready. Valid document ids: 0..{max_id}")
    print("Type a document id and press Enter (or 'q' to quit).")

    while True:
        raw = input("\nEnter document id: ").strip()

        if raw.lower() in {"q", "quit", "exit"}:
            print("Goodbye.")
            break

        # Validate the input is a number in range before using it.
        if not raw.isdigit():
            print("Please enter a whole number.")
            continue

        doc_id = int(raw)
        if doc_id < 0 or doc_id > max_id:
            print(f"Out of range. Valid ids: 0..{max_id}")
            continue

        source = engine.get_document(doc_id)
        print(f"\nSource [{source['category']}]: {source['title']}")
        print("Top 5 similar documents:")
        for item in engine.find_similar(doc_id, top_k=5):
            print(f"  {item['similarity_score']:.4f}  "
                  f"[{item['category']}]  {item['title']}")


if __name__ == "__main__":
    main()
