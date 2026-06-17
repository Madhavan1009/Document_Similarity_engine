# Intelligent Knowledge Base Document Similarity Engine

Chapter 2 Project — Word Embeddings & Semantic Search.

A software company has thousands of internal knowledge-base articles. Keyword
search fails to connect articles that mean the same thing ("How to reset your
password" vs "Steps to recover login credentials"). This project converts every
article into a **dense vector** using **Word2Vec** and **FastText** embeddings,
then uses **cosine similarity** to return the most semantically similar articles
for any document — exposed through a **FastAPI** service.

Built with Chapter 2 tools only: Python, Pandas, NumPy, Scikit-learn, Gensim,
spaCy, FastAPI, Uvicorn, Joblib. No Transformers, BERT, vector databases, or LLMs.

## Project structure

```
document_similarity_engine/
├── data/
│   ├── raw/          # real BBC dataset goes here (data/raw/bbc/<category>/*.txt)
│   ├── processed/    # cleaned dataset (generated)
│   └── sample/       # bundled sample corpus + generator (runs with no download)
├── models/           # saved artifacts (generated)
├── notebooks/
├── src/
│   ├── api/          # FastAPI service  -> POST /similar
│   ├── data/         # load + clean + process
│   ├── features/     # Word2Vec (CBOW + Skip-Gram) and FastText vectorizers
│   ├── similarity/   # cosine-similarity engine
│   ├── utils/        # central path config
│   └── models/       # build vectors, evaluate, interactive predict
├── Dockerfile
├── docker-compose.yml
├── render.yaml
├── requirements.txt
├── README.md
└── main.py           # runs the whole offline build pipeline
```

## Quick start

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install dependencies + the spaCy English model
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# 3. Build everything (process -> train embeddings -> build vectors -> evaluate)
python main.py

# 4. Try it interactively
python -m src.models.predict

# 5. Serve the API
uvicorn src.api.app:app --reload
# open http://127.0.0.1:8000/docs
```

By default the pipeline uses the bundled sample corpus in `data/sample/`, so it
runs with zero downloads. To use the real BBC News dataset, unpack it into
`data/raw/bbc/<category>/*.txt` and re-run `python main.py`.

## API

`POST /similar`

Request:
```json
{ "document_id": 10 }
```

Response:
```json
{
  "source_document": 10,
  "source_title": "How to reset your password",
  "similar_documents": [
    { "document_id": 25, "title": "Steps to recover login credentials", "similarity_score": 0.93 }
  ]
}
```

The API loads only the saved artifacts and never retrains models during inference.

## Docker

```bash
docker compose up --build
# open http://localhost:8000/docs
```

## Cloud (Render)

Push to GitHub, then in Render: New + -> Blueprint -> select the repo. Render
reads `render.yaml`, builds the Dockerfile, and deploys the API. See the build
guide (Phase 14) for step-by-step instructions.
"# Document_Similarity_engine" 
