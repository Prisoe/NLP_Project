"""
vectorizer.py  –  TF-IDF text representation for Phase 2.

Justification (report-ready):
  TF-IDF (Term Frequency–Inverse Document Frequency) up-weights terms that
  are frequent in a given review but rare across the corpus, making it ideal
  for sentiment analysis where distinguishing words like "broken", "excellent"
  or "useless" carry strong signal.  Compared to raw Bag-of-Words it reduces
  the dominance of common stopwords automatically.  Compared to dense word
  embeddings it is faster to train, deterministic, and works well on
  moderate-sized corpora (≤ 50 k documents).  We use bi-grams (1,2) to
  capture negations ("not good", "doesn't work") and a max_features cap of
  30 000 to avoid noise from very rare terms.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
from pathlib import Path


def build_vectorizer(
    max_features: int = 30_000,
    ngram_range: tuple = (1, 2),
    min_df: int = 2,
    sublinear_tf: bool = True,
) -> TfidfVectorizer:
    """Return an unfitted TfidfVectorizer with recommended settings."""
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        sublinear_tf=sublinear_tf,   # log(1+tf) reduces impact of very high freq terms
        strip_accents="unicode",
        analyzer="word",
        token_pattern=r"(?u)\b\w\w+\b",  # at least 2 chars
    )


def fit_vectorizer(texts, save_path: Path | None = None) -> TfidfVectorizer:
    vec = build_vectorizer()
    vec.fit(texts)
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(vec, save_path)
    return vec


def load_vectorizer(path: Path) -> TfidfVectorizer:
    return joblib.load(path)
