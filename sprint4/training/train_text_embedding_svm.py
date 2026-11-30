"""Train and save the MiniLM + TF-IDF calibrated linear SVM for TYPE and DOMAIN, evaluate on the reserved test file.

  python sprint4/training/make_embeddings.py            # once
  python sprint4/training/train_text_embedding_svm.py

Fits on train + validation (the 2,000 training rows, like train_on_sprint4.py), reads the test file once at the end.
Writes models/{type,domain}_text_embedding_svm_sprint4.pkl and results/{type,domain}_text_embedding_svm_results.json.
"""
from __future__ import annotations
import json, sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

sys.path.insert(0, str(Path(__file__).resolve().parent))
import text_embedding_svm as M                                      # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
rd = lambda p: [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]


def ece(P, y, classes, bins=10):
    conf, pred = P.max(1), np.asarray(classes)[P.argmax(1)]
    ok, e = (pred == y).astype(float), 0.0
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any():
            e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(e)


def main() -> int:
    train, test = rd(ROOT / "dataset/train.jsonl"), rd(ROOT / "dataset/test.jsonl")
    E, split = {}, {s: rd(ROOT / f"embeddings/{s}_embeddings.jsonl") for s in ("train", "validation", "test")}
    for s in split:
        for r in split[s]:
            E[r["task_id"]] = r["embedding"]
    tv, vv = split["train"], split["validation"]            # 1,800 / 200: the "random protocol" hold-out (same sources as training, optimistic)
    Xtr, Xte = np.array([E[r["task_id"]] for r in train]), np.array([E[r["task_id"]] for r in test])
    Ttr, Tte = [r["text"] for r in train], [r["text"] for r in test]
    (ROOT / "models").mkdir(exist_ok=True)
    for dim in ("type", "domain"):
        ytr, yte = np.array([r[dim] for r in train]), np.array([r[dim] for r in test])
        bv = M.fit([r["text"] for r in tv], np.array([r["embedding"] for r in tv]), [r[dim] for r in tv])
        pv = [o["label"] for o in M.predict(bv, [r["text"] for r in vv], np.array([r["embedding"] for r in vv]))]
        val_f1 = float(f1_score([r[dim] for r in vv], pv, average="macro"))
        bundle = M.fit(Ttr, Xtr, ytr)
        joblib.dump(bundle, ROOT / "models" / f"{dim}_text_embedding_svm_sprint4.pkl")
        P, classes = M.predict_proba(bundle, Tte, Xte), bundle["classes"]
        pred = np.asarray(classes)[P.argmax(1)]
        pr, rc, f1, sup = precision_recall_fscore_support(yte, pred, labels=classes, zero_division=0)
        res = {"dimension": dim, "model": "MiniLM embedding + TF-IDF (word 1-2, char 2-5), LinearSVC C=0.5 balanced, sigmoid-calibrated (cv=3)",
               "n_train": len(train), "n_test": len(test), "labels": classes,
               "n_validation": len(vv), "validation_macro_f1": val_f1,
               "test_accuracy": float(accuracy_score(yte, pred)), "test_macro_f1": float(f1_score(yte, pred, average="macro")),
               "test_ece": ece(P, yte, classes),
               "per_class": [{"label": c, "precision": float(a), "recall": float(b), "f1": float(f), "support": int(s)} for c, a, b, f, s in zip(classes, pr, rc, f1, sup)],
               "confusion_matrix": confusion_matrix(yte, pred, labels=classes).tolist(),
               "errors": [{"task_id": r["task_id"], "true": t, "predicted": p, "confidence": float(P[i].max())}
                          for i, (r, t, p) in enumerate(zip(test, yte, pred)) if t != p]}
        (ROOT / "results" / f"{dim}_text_embedding_svm_results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{dim:7s} test accuracy {res['test_accuracy']:.3f}  macro-F1 {res['test_macro_f1']:.3f}  ECE {res['test_ece']:.3f}  errors {len(res['errors'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
