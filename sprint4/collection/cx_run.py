"""COMPLEXITY experiments: baseline vs difficulty features vs ordinal vs calibration.  Audit-side (uses source groups only to build CV folds)."""
import json, warnings
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score, recall_score
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.decomposition import PCA
from cx_common import load, LV
warnings.filterwarnings("ignore")
D = load(); tr, te = D["train"], D["test"]
ytr = np.array([LV.index(v) for v in tr["y"]]); yte = np.array([LV.index(v) for v in te["y"]])
band = lambda d: 0 if d <= 2 else (1 if d <= 4 else 2)


def feats(kind, a, fit=None):
    parts = {"emb": [tr["X"], te["X"]], "hand": [tr["H"], te["H"]], "nv": [tr["N"], te["N"]]}
    outs = []
    for i, role in enumerate((tr, te)):
        cols = [parts["emb"][i]]
        extra = [parts[k][i] for k in kind if k != "emb"]
        outs.append((cols, extra))
    X_tr = np.hstack(outs[0][0]); X_te = np.hstack(outs[1][0])
    if any(k != "emb" for k in kind):
        E_tr = np.hstack(outs[0][1]); E_te = np.hstack(outs[1][1])
        sc = StandardScaler().fit(E_tr)
        X_tr = np.hstack([X_tr, a * sc.transform(E_tr) / np.sqrt(E_tr.shape[1])]); X_te = np.hstack([X_te, a * sc.transform(E_te) / np.sqrt(E_tr.shape[1])])
    return X_tr, X_te


def ece(p, y, bins=10):
    conf, pred = p.max(1), p.argmax(1); e = 0
    for b in range(bins):
        m = (conf > b / bins) & (conf <= (b + 1) / bins)
        if m.any(): e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e


class Multi:     # 3-class LR
    def __init__(s, C=2.0): s.m = LogisticRegression(max_iter=3000, C=C, class_weight="balanced")
    def fit(s, X, y, d): s.m.fit(X, y); return s
    def proba(s, X): return s.m.predict_proba(X)


class Ordinal:   # Frank & Hall: P(y>Low), P(y>Medium)
    def __init__(s, C=2.0): s.a = LogisticRegression(max_iter=3000, C=C, class_weight="balanced"); s.b = LogisticRegression(max_iter=3000, C=C, class_weight="balanced")
    def fit(s, X, y, d): s.a.fit(X, (y > 0).astype(int)); s.b.fit(X, (y > 1).astype(int)); return s
    def proba(s, X):
        p1, p2 = s.a.predict_proba(X)[:, 1], s.b.predict_proba(X)[:, 1]
        p2 = np.minimum(p2, p1)
        P = np.stack([1 - p1, p1 - p2, p2], 1); return P / P.sum(1, keepdims=True)


class Digit:     # ridge on the 1-6 digit, converted to soft probabilities with a Gaussian around the score
    def __init__(s, alpha=3.0): s.m = Ridge(alpha=alpha)
    def fit(s, X, y, d): s.m.fit(X, d.astype(float)); s.sd = np.std(d - s.m.predict(X)) + 1e-6; return s
    def proba(s, X):
        from scipy.stats import norm
        mu = s.m.predict(X)[:, None]
        edges = np.array([-np.inf, 2.5, 4.5, np.inf])
        P = norm.cdf((edges[None, 1:] - mu) / s.sd) - norm.cdf((edges[None, :-1] - mu) / s.sd); return P / P.sum(1, keepdims=True)


class GB:
    def __init__(s): s.pca = PCA(32, random_state=0); s.m = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.06, max_iter=250, class_weight="balanced", random_state=0)
    def fit(s, X, y, d): s.k = 384; Z = np.hstack([s.pca.fit_transform(X[:, :s.k]), X[:, s.k:]]); s.m.fit(Z, y); return s
    def proba(s, X): return s.m.predict_proba(np.hstack([s.pca.transform(X[:, :s.k]), X[:, s.k:]]))


def oof(make, X, y, d, g):
    P = np.zeros((len(y), 3))
    for a, b in GroupKFold(5).split(X, y, g):
        P[b] = make().fit(X[a], y[a], d[a]).proba(X[b])
    return P


def rep(P, y):
    pr = P.argmax(1)
    return dict(f1=f1_score(y, pr, average="macro"), acc=accuracy_score(y, pr), bal_acc=recall_score(y, pr, average="macro"), ece=ece(P, y),
                med=f1_score(y, pr, average=None, labels=[0, 1, 2])[1])


RESULTS, PROBS = {}, {}
CONFIGS = [("A  LR emb (baseline)", ("emb",), 0, Multi), ("B  LR emb+hand a=.5", ("emb", "hand"), .5, Multi), ("B2 LR emb+hand a=1", ("emb", "hand"), 1.0, Multi),
           ("C  LR emb+hand+nvidia a=.5", ("emb", "hand", "nv"), .5, Multi), ("C2 LR emb+hand+nvidia a=1", ("emb", "hand", "nv"), 1.0, Multi),
           ("D  ordinal emb+hand+nv a=1", ("emb", "hand", "nv"), 1.0, Ordinal), ("D2 ordinal emb only", ("emb",), 0, Ordinal),
           ("E  digit-ridge emb+hand+nv a=1", ("emb", "hand", "nv"), 1.0, Digit), ("F  grad-boost pca+hand+nv", ("emb", "hand", "nv"), 3.0, GB)]
print(f"{'model':36s} | grouped-CV (train, unseen source folds) | TEST (reserved sources)")
print(f"{'':36s} | F1    acc   balAcc ECE   MedF1 | F1    acc   balAcc ECE   MedF1")
for name, kind, a, cls in CONFIGS:
    Xtr, Xte = feats(kind, a)
    P_oof = oof(cls, Xtr, ytr, tr["d"], tr["g"]); P_te = cls().fit(Xtr, ytr, tr["d"]).proba(Xte)
    r1, r2 = rep(P_oof, ytr), rep(P_te, yte); RESULTS[name] = (r1, r2); PROBS[name] = (P_oof, P_te)
    print(f"{name:36s} | {r1['f1']:.3f} {r1['acc']:.3f} {r1['bal_acc']:.3f}  {r1['ece']:.3f} {r1['med']:.3f} | {r2['f1']:.3f} {r2['acc']:.3f} {r2['bal_acc']:.3f}  {r2['ece']:.3f} {r2['med']:.3f}")
np.savez(str(__import__("pathlib").Path(__file__).parent / "cx_probs.npz"), **{k.split()[0] + "_oof": v[0] for k, v in PROBS.items()}, **{k.split()[0] + "_te": v[1] for k, v in PROBS.items()}, ytr=ytr, yte=yte)
