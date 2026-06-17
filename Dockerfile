# Phase 13 — Docker containerisation
# A reproducible image that builds the model artifacts at image-build time and
# then serves the similarity API. Inference NEVER retrains — it only loads the
# artifacts baked into the image (models/*.model, document_vectors.npy, etc.).

FROM python:3.11-slim

# Keep Python output unbuffered so container logs appear immediately.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# 1) Install dependencies first (cached layer — only re-runs if requirements change)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2) Download the spaCy English model used for text cleaning
RUN python -m spacy download en_core_web_sm

# 3) Copy the whole project into the image
COPY . .

# 4) Build the model artifacts at IMAGE BUILD TIME (not at request time).
#    Uses the bundled sample corpus, so the build is fully self-contained.
RUN python main.py

# 5) Document the port the API listens on
EXPOSE 8000

# 6) Serve. Honour $PORT if the platform (e.g. Render) sets one, else 8000.
#    No training happens here — uvicorn just loads the saved artifacts.
CMD ["sh", "-c", "uvicorn src.api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
