# Lifecycle stage 1 — Business Understanding (project paths)
"""
Central path helper.

Every script in this project resolves its files through here, so the code runs
correctly no matter which folder you launch it from. PROJECT_ROOT is computed
from this file's location (two levels up from src/utils/), never hard-coded.
"""

import os

# .../document_similarity_engine/src/utils/paths.py  ->  project root
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

# Data folders
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
SAMPLE_DIR = os.path.join(DATA_DIR, "sample")

# Model / artifact folder
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

# Key files
SAMPLE_CSV = os.path.join(SAMPLE_DIR, "sample_articles.csv")
BBC_DIR = os.path.join(RAW_DIR, "bbc")
PROCESSED_CSV = os.path.join(PROCESSED_DIR, "processed_articles.csv")

PROCESSED_PKL = os.path.join(MODELS_DIR, "processed_dataset.pkl")
DOC_VECTORS = os.path.join(MODELS_DIR, "document_vectors.npy")
WORD2VEC_MODEL = os.path.join(MODELS_DIR, "word2vec.model")
WORD2VEC_CBOW = os.path.join(MODELS_DIR, "word2vec_cbow.model")
WORD2VEC_SKIPGRAM = os.path.join(MODELS_DIR, "word2vec_skipgram.model")
FASTTEXT_MODEL = os.path.join(MODELS_DIR, "fasttext.model")


def ensure_dirs():
    """Create the data/model folders if they do not exist yet."""
    for folder in (RAW_DIR, PROCESSED_DIR, SAMPLE_DIR, MODELS_DIR):
        os.makedirs(folder, exist_ok=True)
