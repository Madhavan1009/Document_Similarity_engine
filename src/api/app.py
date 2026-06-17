# Lifecycle stage 9 — Model Deployment (hand-off API)
"""
FastAPI service that exposes the similarity engine over HTTP.

The engine is loaded ONCE at startup from the saved artifacts. No model is ever
trained during a request — inference only reads document_vectors.npy and the
processed dataset. This keeps every response fast and reproducible.

Endpoints:
  GET  /         -> health check
  POST /similar  -> body {"document_id": 10, "top_k": 5}
                    returns the source document and its most similar documents
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.similarity.engine import SimilarityEngine

app = FastAPI(
    title="Intelligent Knowledge Base Document Similarity Engine",
    version="1.0.0",
)

# Loaded once when the server starts — the saved "model store".
engine = SimilarityEngine()


class SimilarityRequest(BaseModel):
    document_id: int = Field(..., ge=0, description="Id of the source document")
    top_k: int = Field(5, ge=1, le=50, description="How many similar documents to return")


@app.get("/")
def health():
    """Simple health check and corpus size."""
    return {"status": "ok", "documents": len(engine.df)}


@app.post("/similar")
def similar(request: SimilarityRequest):
    """Return the documents most semantically similar to document_id."""
    try:
        source = engine.get_document(request.document_id)
        results = engine.find_similar(request.document_id, top_k=request.top_k)
    except IndexError as exc:
        # Turn an out-of-range id into a clean 404 instead of a 500 crash.
        raise HTTPException(status_code=404, detail=str(exc))

    return {
        "source_document": source["document_id"],
        "source_title": source["title"],
        "similar_documents": [
            {
                "document_id": r["document_id"],
                "title": r["title"],
                "similarity_score": r["similarity_score"],
            }
            for r in results
        ],
    }
