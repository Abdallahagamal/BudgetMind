"""Build the MiniLM embeddings the existing Sprint 2 pipeline loads, from the Sprint 4 dataset files.

  python sprint4/training/make_embeddings.py

Reads  sprint4/dataset/train.jsonl and sprint4/dataset/test.jsonl  (clean schema: text and labels only).
Writes sprint4/embeddings/{train,validation,test}_embeddings.jsonl in the layout Sprint2/src/data.py expects.

* validation = a seeded 10% stratified-by-TYPE hold-out of the training file (the pipeline's loader wants three
  splits; train_on_sprint4.py fits the final model on train+validation, exactly like train_on_v3.py).
* test = the reserved-source test file; it is never mixed with training rows.
* The Sprint 2 loader requires a `source` key (it uses it as a CV group). To honour "no source information reaches the
  classifier" every row gets the same constant, so it carries zero information.
"""
from __future__ import annotations
import collections, json, random
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "embeddings"
MODEL = "all-MiniLM-L6-v2"
SEED = 20260101
CONSTANT_GROUP = "sprint4"


def read(p):
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]


def main() -> int:
    train, test = read(ROOT / "dataset" / "train.jsonl"), read(ROOT / "dataset" / "test.jsonl")
    rng = random.Random(SEED)
    by_type = collections.defaultdict(list)
    for r in train:
        by_type[r["type"]].append(r)
    val_ids = set()
    for rows in by_type.values():
        rows = sorted(rows, key=lambda r: r["task_id"])
        rng.shuffle(rows)
        val_ids |= {r["task_id"] for r in rows[: round(0.10 * len(rows))]}
    splits = {
        "train": [r for r in train if r["task_id"] not in val_ids],
        "validation": [r for r in train if r["task_id"] in val_ids],
        "test": test,
    }
    model = SentenceTransformer(MODEL)
    OUT.mkdir(exist_ok=True)
    for name, rows in splits.items():
        X = model.encode([r["text"] for r in rows], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        assert X.shape[1] == 384 and np.allclose(np.linalg.norm(X, axis=1), 1.0, atol=1e-3)
        with (OUT / f"{name}_embeddings.jsonl").open("w", encoding="utf-8") as f:
            for r, x in zip(rows, X):
                f.write(json.dumps({"task_id": r["task_id"], "text": r["text"], "source": CONSTANT_GROUP,
                                    "date_collected": "2026-11-26", "type": r["type"], "complexity": r["complexity"],
                                    "domain": r["domain"], "embedding": [float(v) for v in x]}, ensure_ascii=False) + "\n")
        np.save(OUT / f"{name}_embeddings.npy", X)
        print(name, len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
