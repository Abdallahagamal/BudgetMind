"""Train the Type / Complexity / Domain classifiers on the Sprint 4 dataset with the unmodified Sprint 2 pipeline.

  python sprint4/training/make_embeddings.py                              # once
  python sprint4/training/train_on_sprint4.py --dimension all --save LogisticRegression

The pipeline's "test" split here is the reserved-source test file, i.e. data whose origin the model never saw.
Grouped (leave-one-source-out) evaluation is skipped on purpose: the training files carry no source information,
so the unseen-source test split is the generalisation measure.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Sprint2" / "src"))

from data import DIMENSIONS, load_split, load_pooled           # noqa: E402
from train_classifier import run_dimension, candidates          # noqa: E402
import joblib, numpy as np                                       # noqa: E402

S4 = ROOT / "sprint4"


def main() -> int:
    p = argparse.ArgumentParser(description="Train Type/Complexity/Domain on the Sprint 4 dataset.")
    p.add_argument("--dimension", choices=(*DIMENSIONS, "all"), default="all")
    p.add_argument("--save", metavar="MODEL_NAME", help="Persist this candidate (e.g. LogisticRegression) per dimension.")
    a = p.parse_args()
    emb = S4 / "embeddings"
    if not emb.exists():
        print(f"ERROR: embeddings not found at {emb} -- run sprint4/training/make_embeddings.py first")
        return 1
    train, validation, test = (load_split(s, embeddings_dir=emb) for s in ("train", "validation", "test"))
    pooled = load_pooled(embeddings_dir=emb)
    print(f"sprint4 · train={len(train)} validation={len(validation)} test={len(test)} pooled={len(pooled)}")
    out_results, out_models = S4 / "results", S4 / "models"
    out_results.mkdir(exist_ok=True)
    for dim in (DIMENSIONS if a.dimension == "all" else (a.dimension,)):
        res = run_dimension(dim, train, validation, test, pooled, skip_grouped=True)
        (out_results / f"{dim}_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        if a.save:
            model = candidates()[a.save]
            model.fit(np.vstack([train.X, validation.X]), np.concatenate([train.y(dim), validation.y(dim)]))
            out_models.mkdir(exist_ok=True)
            joblib.dump(model, out_models / f"{dim}_classifier_sprint4.pkl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
