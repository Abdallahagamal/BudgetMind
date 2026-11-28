"""Shared loader + features for the COMPLEXITY experiments (audit-side: uses source groups only for cross-validation)."""
import json, re
import numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
LV = ["Low", "Medium", "High"]
jl = lambda p: [json.loads(l) for l in Path(p).open(encoding="utf-8")]
import hashlib
NV = ["reasoning", "constraint_ct", "domain_knowledge", "contextual_knowledge", "creativity_scope", "number_of_few_shots", "n_tokens"]
KW = re.compile(r"\b(exactly|at most|at least|under|without|must|keep|include|avoid|only|maximum|minimum|then|each|every|all|both|explain|justify|step by step|compare|trade-?off)\b", re.I)


def hand(t):
    w = t.split(); n = max(1, len(w))
    return [np.log1p(len(w)), np.log1p(len(t)), np.log1p(sum(c.isdigit() for c in t)), np.log1p(t.count("$") + t.count("\\") + t.count("^")),
            np.log1p(t.count("?")), np.log1p(len(re.findall(r"[.!?](\s|$)", t))), np.log1p(len(KW.findall(t))), np.log1p(t.count("\n")),
            float("```" in t or "def " in t or "{" in t), float(bool(re.search(r"\n?\s*[A-E][.)] ", t))), float("Input" in t and "Output" in t),
            float(np.mean([len(x) for x in w])) if w else 0.0, np.log1p(len(set(x.lower() for x in w))) , np.log1p(len(re.findall(r"[A-Z]{2,}", t)))]


def load():
    emb = {}
    for s in ("train", "validation", "test"):
        X = np.load(ROOT / "embeddings" / f"{s}_embeddings.npy")
        for r, x in zip(jl(ROOT / "embeddings" / f"{s}_embeddings.jsonl"), X):
            emb[r["task_id"]] = x
    nv = {}
    for r in jl(ROOT / "collection" / "score_cache.jsonl"):
        nv[r["h"]] = [float(r["nv"].get(k, 0.0) or 0.0) for k in NV]
    hh = lambda t: hashlib.sha1(t.encode("utf-8")).hexdigest()
    out = {}
    for role in ("train", "test"):
        prov = jl(ROOT / "audit_private" / f"provenance_{role}.jsonl")
        miss = sum(hh(p["text"]) not in nv for p in prov)
        X = np.array([emb[p["task_id"]] for p in prov]); H = np.array([hand(p["text"]) for p in prov])
        N = np.array([nv.get(hh(p["text"]), [0.0] * len(NV)) for p in prov]); N[:, -1] = np.log1p(N[:, -1])
        out[role] = dict(X=X, H=H, N=N, y=np.array([p["complexity"] for p in prov]), d=np.array([int(p["complexity_rubric_digit"]) for p in prov]),
                         g=np.array([p["source"] for p in prov]), t=np.array([p["type"] for p in prov]), miss=miss, ids=[p["task_id"] for p in prov])
    return out
