"""TYPE / DOMAIN classifier on MiniLM embedding + TF-IDF of the text (calibrated linear SVM).

Why: the embedding carries meaning, TF-IDF carries the literal words ("summarize", "Design", code tokens). Together they
beat either one on the reserved test sources (TYPE macro-F1 0.83 -> 0.89, see README round 8).

The saved file is a plain dict of scikit-learn objects (no custom class is pickled), so joblib.load needs only scikit-learn:

    bundle = joblib.load("models/type_text_embedding_svm_sprint4.pkl")
    from text_embedding_svm import predict          # sprint4/training on sys.path
    predict(bundle, texts, embeddings)              # embeddings: (n, 384) L2-normalised MiniLM vectors, texts: list[str]
    predict_text(bundle, texts)                     # computes the MiniLM embeddings itself (needs sentence-transformers)

Unlike the Sprint 2 service models (`predict_proba(embedding)`), these need the TEXT as well as the embedding.
"""
from __future__ import annotations
from typing import Sequence

import numpy as np
import scipy.sparse as sp
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
SEED = 20260101


def _features(bundle: dict, texts: Sequence[str], emb: np.ndarray) -> sp.csr_matrix:
    return sp.hstack([sp.csr_matrix(np.asarray(emb, dtype=np.float64)),
                      bundle["tfidf_word"].transform(texts), bundle["tfidf_char"].transform(texts)]).tocsr()


def fit(texts: Sequence[str], emb: np.ndarray, y: Sequence[str]) -> dict:
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=60000).fit(texts)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=80000).fit(texts)
    bundle = {"tfidf_word": word, "tfidf_char": char, "embedding_model": EMBEDDING_MODEL}
    svm = CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced", random_state=SEED), cv=3, method="sigmoid")
    bundle["model"] = svm.fit(_features(bundle, texts, emb), np.asarray(y))
    bundle["classes"] = [str(c) for c in bundle["model"].classes_]
    return bundle


def predict_proba(bundle: dict, texts: Sequence[str], emb: np.ndarray) -> np.ndarray:
    return bundle["model"].predict_proba(_features(bundle, texts, emb))


def predict(bundle: dict, texts: Sequence[str], emb: np.ndarray) -> list[dict]:
    """label, confidence (top probability) and margin (top minus runner-up) per text, like Sprint 2's predict_with_margin."""
    P, out = predict_proba(bundle, texts, emb), []
    for p in P:
        o = np.argsort(p)[::-1]
        out.append({"label": bundle["classes"][o[0]], "confidence": float(p[o[0]]), "margin": float(p[o[0]] - p[o[1]])})
    return out


_ST = {}


def embed(texts: Sequence[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    m = _ST.setdefault(EMBEDDING_MODEL, SentenceTransformer(EMBEDDING_MODEL))
    return m.encode(list(texts), batch_size=64, normalize_embeddings=True, show_progress_bar=False)


def predict_text(bundle: dict, texts: Sequence[str]) -> list[dict]:
    return predict(bundle, texts, embed(texts))
