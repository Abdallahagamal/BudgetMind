"""COMPLEXITY v2: MiniLM embedding + difficulty features (text statistics + the 7 NVIDIA prompt-complexity dimensions used as INPUTS)
-> LogReg + GradientBoosting ensemble -> temperature-scaled probabilities with an abstain rule.
Reads only the dataset files; no source information.

  python sprint4/training/train_complexity_v2.py        # train, evaluate on the reserved test file, save models/complexity_v2_sprint4.pkl
  from complexity_v2 import predict                      # predict(["some prompt", ...]) -> level, calibrated probabilities, answered flag
"""
from __future__ import annotations
import hashlib, json, re, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LV = ["Low", "Medium", "High"]
NV = ["reasoning", "constraint_ct", "domain_knowledge", "contextual_knowledge", "creativity_scope", "number_of_few_shots", "n_tokens"]
KW = re.compile(r"\b(exactly|at most|at least|under|without|must|keep|include|avoid|only|maximum|minimum|then|each|every|all|both|explain|justify|step by step|compare|trade-?off)\b", re.I)
CACHE = ROOT / "embeddings" / "nvidia_dims_cache.jsonl"
sha = lambda t: hashlib.sha1(t.encode("utf-8")).hexdigest()


def hand(t: str):
    w = t.split()
    return [np.log1p(len(w)), np.log1p(len(t)), np.log1p(sum(c.isdigit() for c in t)), np.log1p(t.count("$") + t.count("\\") + t.count("^")),
            np.log1p(t.count("?")), np.log1p(len(re.findall(r"[.!?](\s|$)", t))), np.log1p(len(KW.findall(t))), np.log1p(t.count("\n")),
            float("```" in t or "def " in t or "{" in t), float(bool(re.findall(r"\n?\s*[A-E][.)] ", t))), float("Input" in t and "Output" in t),
            float(np.mean([len(x) for x in w])) if w else 0.0, np.log1p(len(set(x.lower() for x in w))), np.log1p(len(re.findall(r"[A-Z]{2,}", t)))]


def nvidia_dims(texts):
    """7 NVIDIA dimensions per text. Uses embeddings/nvidia_dims_cache.jsonl; texts not in the cache are scored with the NVIDIA model (needs torch + transformers)."""
    cache = {}
    if CACHE.exists():
        for l in CACHE.open(encoding="utf-8"):
            d = json.loads(l)
            cache[d["h"]] = d["nv"]
    todo = sorted({t for t in texts if sha(t) not in cache})
    if todo:
        sys.path.insert(0, str(ROOT / "collection"))
        import score_complexity as S                      # nvidia/prompt-task-and-complexity-classifier
        out = S.score_texts(todo)
        with CACHE.open("a", encoding="utf-8") as f:
            for t, o in zip(todo, out):
                cache[sha(t)] = {k: o[k] for k in NV}
                f.write(json.dumps({"h": sha(t), "nv": cache[sha(t)]}) + "\n")
    M = np.array([[float(cache[sha(t)].get(k, 0.0) or 0.0) for k in NV] for t in texts])
    M[:, -1] = np.log1p(M[:, -1])
    return M


def extra(texts):
    return np.hstack([np.array([hand(t) for t in texts]), nvidia_dims(texts)])


def build(emb, E, scaler, a):
    return np.hstack([emb, a * scaler.transform(E) / np.sqrt(E.shape[1])])


def temp(p, T):
    l = np.log(np.clip(p, 1e-9, 1)) / T
    l -= l.max(1, keepdims=True)
    q = np.exp(l)
    return q / q.sum(1, keepdims=True)


def proba(bundle, emb, texts):
    E = extra(texts)
    p_lr = bundle["lr"].predict_proba(build(emb, E, bundle["scaler"], bundle["a_lr"]))
    p_gb = bundle["gb"].predict_proba(np.hstack([bundle["pca"].transform(emb), E]))
    return temp((p_lr + p_gb) / 2, bundle["T"])


def predict(texts, coverage="0.7"):
    """Level, calibrated probabilities, and whether the model is confident enough to answer (top probability >= tau of the chosen coverage)."""
    import joblib
    from sentence_transformers import SentenceTransformer
    b = joblib.load(ROOT / "models" / "complexity_v2_sprint4.pkl")
    emb = SentenceTransformer("all-MiniLM-L6-v2").encode(texts, normalize_embeddings=True, show_progress_bar=False)
    P = proba(b, emb, texts)
    tau = b["tau"][coverage]
    return [{"level": LV[i], "probs": dict(zip(LV, map(float, p))), "answered": bool(p.max() >= tau)} for i, p in zip(P.argmax(1), P)]
