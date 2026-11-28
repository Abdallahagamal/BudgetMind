"""Temperature scaling + abstain rule for the chosen COMPLEXITY ensemble. Fitted on grouped-CV out-of-fold probabilities (unseen-source folds),
evaluated once on the reserved test sources.  Writes ../training/complexity_calibration.json (numbers only)."""
import json
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score, accuracy_score
Z = np.load("cx_best.npz", allow_pickle=True); base = np.load("cx_probs.npz")
oof, te, ytr, yte = Z["oof"], Z["te"], Z["ytr"], Z["yte"]
def ece(p, y, bins=10):
    conf, pred = p.max(1), p.argmax(1); e = 0
    for b in range(bins):
        m = (conf > b / bins) & (conf <= (b + 1) / bins)
        if m.any(): e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return e
def temp(p, T):
    l = np.log(np.clip(p, 1e-9, 1)) / T; l -= l.max(1, keepdims=True); q = np.exp(l); return q / q.sum(1, keepdims=True)
nll = lambda T: -np.log(np.clip(temp(oof, T)[np.arange(len(ytr)), ytr], 1e-9, 1)).mean()
T = float(minimize_scalar(nll, bounds=(0.3, 5), method="bounded").x)
print(f"temperature T={T:.3f}   ECE oof {ece(oof, ytr):.3f} -> {ece(temp(oof, T), ytr):.3f}   ECE test {ece(te, yte):.3f} -> {ece(temp(te, T), yte):.3f}")
Pt, Po = temp(te, T), temp(oof, T)
print("\nabstain rule: answer only if top-class probability >= tau (tau picked on out-of-fold data for a target coverage)")
print("target cov | tau   | OOF acc on answered | TEST coverage | TEST acc answered | TEST macroF1 answered")
rules = {}
for cov in (1.0, 0.8, 0.7, 0.6, 0.5):
    tau = float(np.quantile(Po.max(1), 1 - cov)) if cov < 1 else 0.0
    mo = Po.max(1) >= tau; mt = Pt.max(1) >= tau
    f = f1_score(yte[mt], Pt[mt].argmax(1), average="macro")
    print(f"{cov:9.1f}  | {tau:.3f} | {accuracy_score(ytr[mo], Po[mo].argmax(1)):.3f}               | {mt.mean():.3f}         | {accuracy_score(yte[mt], Pt[mt].argmax(1)):.3f}             | {f:.3f}")
    rules[str(cov)] = tau
# paired bootstrap: chosen model vs frozen-embedding baseline, test macro-F1
rng = np.random.default_rng(0); d = []
pa, pb = te.argmax(1), base["A_te"].argmax(1)
for _ in range(2000):
    i = rng.integers(0, len(yte), len(yte)); d.append(f1_score(yte[i], pa[i], average="macro") - f1_score(yte[i], pb[i], average="macro"))
d = np.array(d); print(f"\npaired bootstrap test macro-F1 gain over baseline: {d.mean():+.3f}  95% CI [{np.percentile(d,2.5):+.3f}, {np.percentile(d,97.5):+.3f}]")
json.dump({"temperature": T, "abstain_tau_by_target_coverage": rules, "fitted_on": "grouped 5-fold out-of-fold probabilities of the training file (unseen-source folds)"},
          open("../training/complexity_calibration.json", "w"), indent=1)
