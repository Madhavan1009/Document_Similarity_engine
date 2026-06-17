# Lifecycle stage 4 - Data Preparation (text cleaning)
"""
Clean raw article text so the embeddings learn from meaningful words only.

Cleaning steps (the standard Chapter 2 preprocessing pipeline):
  1. Lowercasing
  2. URL removal
  3. Punctuation / non-letter removal
  4. Stop-word removal
  5. Lemmatization

clean_text() handles a single document (used by the interactive script and the
API); clean_batch() streams thousands of documents through spaCy efficiently.
"""

import re
import spacy

# Load the English model once at import time. Download it with:
#   python -m spacy download en_core_web_sm
nlp = spacy.load("en_core_web_sm")

URL_PATTERN = re.compile(r"http\S+|www\.\S+")
NON_LETTER_PATTERN = re.compile(r"[^a-z ]")


def _basic_clean(text):
    """Lowercase, remove URLs, and keep letters/spaces only."""
    text = str(text).lower()
    text = URL_PATTERN.sub(" ", text)
    text = NON_LETTER_PATTERN.sub(" ", text)
    return text


def clean_text(text):
    """Lowercase, strip URLs/punctuation, remove stop-words, and lemmatize."""
    doc = nlp(_basic_clean(text))
    words = [
        token.lemma_
        for token in doc
        if not token.is_stop and not token.is_punct and token.lemma_.strip()
    ]
    return " ".join(words)


def clean_batch(texts):
    """Clean an iterable of documents using spaCy's fast batched pipeline."""
    cleaned_inputs = [_basic_clean(text) for text in texts]
    results = []
    # Only disable pipes that actually exist in the loaded model.
    disable = [p for p in ("parser", "ner") if p in nlp.pipe_names]
    docs = nlp.pipe(cleaned_inputs, disable=disable, batch_size=200)
    for doc in docs:
        words = [
            token.lemma_
            for token in doc
            if not token.is_stop and not token.is_punct and token.lemma_.strip()
        ]
        results.append(" ".join(words))
    return results


if __name__ == "__main__":
    sample = "How to RESET your password and recover your login credentials"
    print(clean_text(sample))
