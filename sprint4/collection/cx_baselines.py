"""Which baselines should the COMPLEXITY gate use? Test macro-F1 of simple rules that do not use the embedding (audit-side)."""
import collections, itertools
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score
from sklearn.preprocessing import StandardScaler
from cx_common import load, LV
D = load(); tr, te = D["train"], D["test"]
ytr = np.array([LV.index(v) for v in tr["y"]]); yte = np.array([LV.index(v) for v in te["y"]])
f = lambda p: (f1_score(yte, p, average="macro"), accuracy_score(yte, p))
out = {}
out["majority class (Medium)"] = f(np.full(len(yte), 1))
maj = {t: collections.Counter(ytr[tr["t"] == t]).most_common(1)[0][0] for t in set(tr["t"])}
out["TYPE only: most common level of the true TYPE"] = f(np.array([maj[t] for t in te["t"]]))
def lr(cols_tr, cols_te):
    sc = StandardScaler().fit(cols_tr); m = LogisticRegression(max_iter=3000, class_weight="balanced").fit(sc.transform(cols_tr), ytr); return f(m.predict(sc.transform(cols_te)))
out["prompt length only (LogReg on log words)"] = lr(tr["H"][:, :1], te["H"][:, :1])
nv = lambda N: 0.35 * N[:, 4] + 0.25 * N[:, 0] + 0.15 * N[:, 1] + 0.15 * N[:, 2] + 0.05 * N[:, 3] + 0.05 * N[:, 5]
s_tr, s_te = nv(tr["N"]), nv(te["N"]); best = (-1, None)
qs = np.quantile(s_tr, np.linspace(0.05, 0.95, 37))
for a, b in itertools.combinations(qs, 2):
    p = np.where(s_tr < a, 0, np.where(s_tr < b, 1, 2)); sc_ = f1_score(ytr, p, average="macro")
    if sc_ > best[0]: best = (sc_, (a, b))
a, b = best[1]; out["NVIDIA score + two cut points tuned on train (the old round-1 labeller)"] = f(np.where(s_te < a, 0, np.where(s_te < b, 1, 2)))
out["hand + NVIDIA features only, no embedding (LogReg)"] = lr(np.hstack([tr["H"], tr["N"]]), np.hstack([te["H"], te["N"]]))
print(f"{'baseline (no embedding unless stated)':72s} macroF1  acc")
for k, v in out.items(): print(f"{k:72s} {v[0]:.3f}   {v[1]:.3f}")
import json
from sklearn.metrics import f1_score as _f1
_frozen = np.load("cx_probs.npz")["A_te"].argmax(1)
out["frozen embedding + LogReg"] = (_f1(yte, _frozen, average="macro"), accuracy_score(yte, _frozen))
print(f"{'frozen embedding + LogReg':72s} {out['frozen embedding + LogReg'][0]:.3f}   {out['frozen embedding + LogReg'][1]:.3f}")
json.dump({k: {"macro_f1": v[0], "accuracy": v[1]} for k, v in out.items()}, open("../results/complexity_baselines.json", "w"), indent=1)
