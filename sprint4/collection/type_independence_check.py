"""How much does TYPE alone explain COMPLEXITY, and does the classifier still work on a TYPE it never saw? (audit-side)"""
import collections, json
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
ROOT = Path(__file__).resolve().parents[1]
def load(name):
    rows = [json.loads(l) for l in (ROOT / "embeddings" / f"{name}_embeddings.jsonl").open(encoding="utf-8")]
    return rows, np.load(ROOT / "embeddings" / f"{name}_embeddings.npy")
tr, Xtr = load("train"); va, Xva = load("validation"); te, Xte = load("test")
trv = tr + va; Xtv = np.vstack([Xtr, Xva])
y = np.array([r["complexity"] for r in trv]); t = np.array([r["type"] for r in trv])
yt = np.array([r["complexity"] for r in te]); tt = np.array([r["type"] for r in te])
maj = {k: collections.Counter(y[t == k]).most_common(1)[0][0] for k in set(t)}
lk = np.array([maj[k] for k in tt])
print("TYPE-only lookup on test: acc %.3f  macroF1 %.3f" % (accuracy_score(yt, lk), f1_score(yt, lk, average="macro")))
lk_tr = np.array([maj[k] for k in t]); print("TYPE-only lookup on train: acc %.3f" % accuracy_score(y, lk_tr))
print("\nleave-one-TYPE-out (train on 7 TYPEs, test on the 8th), LogReg on embeddings:")
accs, base = [], []
for k in sorted(set(t)):
    m = LogisticRegression(max_iter=2000, C=2.0, class_weight="balanced").fit(Xtv[t != k], y[t != k])
    p = m.predict(Xtv[t == k]); a = accuracy_score(y[t == k], p)
    maj_o = collections.Counter(y[t != k]).most_common(1)[0][0]; b = float(np.mean(y[t == k] == maj_o))
    accs.append(a); base.append(b)
    print(f"  held-out {k:34s} acc={a:.3f}  (always-'{maj_o}' = {b:.3f})  true mix={dict(collections.Counter(y[t==k]))}")
print("  mean acc %.3f vs mean majority baseline %.3f" % (np.mean(accs), np.mean(base)))
