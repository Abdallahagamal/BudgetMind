"""Train + evaluate COMPLEXITY v2 (see complexity_v2.py).
Needs the embeddings (make_embeddings.py) and the calibration constants in complexity_calibration.json."""
from __future__ import annotations
import json
import joblib, numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.preprocessing import StandardScaler
from complexity_v2 import LV, ROOT, build, extra, temp

A_LR = 5.0
read = lambda p: [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]


def embeddings(split_names):
    out = {}
    for s in split_names:
        X = np.load(ROOT / "embeddings" / f"{s}_embeddings.npy")
        for r, x in zip(read(ROOT / "embeddings" / f"{s}_embeddings.jsonl"), X):
            out[r["task_id"]] = x
    return out


def ece(p, y, bins=10):
    conf, pred = p.max(1), p.argmax(1)
    e = 0
    for b in range(bins):
        m = (conf > b / bins) & (conf <= (b + 1) / bins)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def main():
    tr, te = read(ROOT / "dataset" / "train.jsonl"), read(ROOT / "dataset" / "test.jsonl")
    emb = embeddings(("train", "validation", "test"))
    Xtr = np.array([emb[r["task_id"]] for r in tr])
    Xte = np.array([emb[r["task_id"]] for r in te])
    ytr = np.array([LV.index(r["complexity"]) for r in tr])
    yte = np.array([LV.index(r["complexity"]) for r in te])
    Etr, Ete = extra([r["text"] for r in tr]), extra([r["text"] for r in te])
    cal = json.loads((ROOT / "training" / "complexity_calibration.json").read_text(encoding="utf-8"))
    scaler = StandardScaler().fit(Etr)
    lr = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced").fit(build(Xtr, Etr, scaler, A_LR), ytr)
    pca = PCA(32, random_state=0).fit(Xtr)
    gb = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.06, max_iter=250, class_weight="balanced", random_state=0)
    gb.fit(np.hstack([pca.transform(Xtr), Etr]), ytr)
    bundle = {"lr": lr, "gb": gb, "pca": pca, "scaler": scaler, "a_lr": A_LR, "T": cal["temperature"],
              "tau": cal["abstain_tau_by_target_coverage"], "labels": LV}
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(bundle, ROOT / "models" / "complexity_v2_sprint4.pkl")
    raw = (lr.predict_proba(build(Xte, Ete, scaler, A_LR)) + gb.predict_proba(np.hstack([pca.transform(Xte), Ete]))) / 2
    P = temp(raw, cal["temperature"])
    pr = P.argmax(1)
    res = {"model": "ensemble: LogisticRegression(embedding + difficulty features) + HistGradientBoosting(PCA32 + difficulty features), temperature-scaled",
           "n_train": len(tr), "n_test": len(te),
           "test": {"macro_f1": f1_score(yte, pr, average="macro"), "accuracy": accuracy_score(yte, pr),
                    "balanced_accuracy": recall_score(yte, pr, average="macro"), "ece_raw": ece(raw, yte), "ece_calibrated": ece(P, yte),
                    "per_class_f1": dict(zip(LV, map(float, f1_score(yte, pr, average=None, labels=[0, 1, 2]))))},
           "abstain": {}}
    for cov, tau in cal["abstain_tau_by_target_coverage"].items():
        m = P.max(1) >= tau
        res["abstain"][cov] = {"tau": tau, "test_coverage": float(m.mean()), "accuracy_when_answered": float(accuracy_score(yte[m], pr[m])),
                               "macro_f1_when_answered": float(f1_score(yte[m], pr[m], average="macro"))}
    (ROOT / "results" / "complexity_v2_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
