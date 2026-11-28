"""Round 2 of the COMPLEXITY experiments: tune feature weight / C by grouped CV, then try ensembles. Model choice uses grouped-CV F1 only."""
src = open(__file__.replace("cx_run2", "cx_run"), encoding="utf-8").read().split("RESULTS, PROBS")[0]
exec(src)
import itertools
P = {}
print(f"{'model':40s} | CV F1  acc  MedF1 | TEST F1 acc balAcc ECE MedF1")
for a, C in itertools.product([1.0, 2.0, 3.0, 5.0], [1.0, 4.0]):
    Xtr, Xte = feats(("emb", "hand", "nv"), a)
    mk = lambda C=C: Multi(C)
    Po = oof(mk, Xtr, ytr, tr["d"], tr["g"]); Pt = mk().fit(Xtr, ytr, tr["d"]).proba(Xte); P[f"LR a={a} C={C}"] = (Po, Pt)
for a in (1.0, 2.0):
    Xtr, Xte = feats(("emb", "hand", "nv"), a)
    for al in (1.0, 10.0):
        mk = lambda al=al: Digit(al)
        Po = oof(mk, Xtr, ytr, tr["d"], tr["g"]); Pt = mk().fit(Xtr, ytr, tr["d"]).proba(Xte); P[f"ridge a={a} alpha={al}"] = (Po, Pt)
Xtr, Xte = feats(("emb", "hand", "nv"), 3.0)
Po = oof(GB, Xtr, ytr, tr["d"], tr["g"]); Pt = GB().fit(Xtr, ytr, tr["d"]).proba(Xte); P["GB"] = (Po, Pt)
def show(name, Po, Pt):
    r1, r2 = rep(Po, ytr), rep(Pt, yte)
    print(f"{name:40s} | {r1['f1']:.3f} {r1['acc']:.3f} {r1['med']:.3f} | {r2['f1']:.3f} {r2['acc']:.3f} {r2['bal_acc']:.3f} {r2['ece']:.3f} {r2['med']:.3f}")
    return r1["f1"]
cv = {k: show(k, *v) for k, v in P.items()}
bestLR = max([k for k in P if k.startswith("LR")], key=cv.get); bestR = max([k for k in P if k.startswith("ridge")], key=cv.get)
print("\nbest LR by CV:", bestLR, "| best ridge by CV:", bestR)
ens = {"LR+GB": (P[bestLR], P["GB"]), "LR+ridge": (P[bestLR], P[bestR]), "LR+GB+ridge": None}
for name, pair in ens.items():
    if pair is None:
        Po = (P[bestLR][0] + P["GB"][0] + P[bestR][0]) / 3; Pt = (P[bestLR][1] + P["GB"][1] + P[bestR][1]) / 3
    else:
        Po = (pair[0][0] + pair[1][0]) / 2; Pt = (pair[0][1] + pair[1][1]) / 2
    P["ENS " + name] = (Po, Pt); cv["ENS " + name] = show("ENS " + name, Po, Pt)
best = max(cv, key=cv.get); print("\nchosen by grouped-CV F1:", best, f"(CV {cv[best]:.3f})")
np.savez(__file__.replace("cx_run2.py", "cx_best.npz"), oof=P[best][0], te=P[best][1], ytr=ytr, yte=yte, name=best)
