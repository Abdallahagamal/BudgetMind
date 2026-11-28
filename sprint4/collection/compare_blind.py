"""Compare the type-blind labels with the existing complexity labels (audit-side)."""
import collections, json, sys
from pathlib import Path
HERE = Path(__file__).parent; ROOT = HERE.parent
role = sys.argv[1] if len(sys.argv) > 1 else "train"
prov = [json.loads(l) for l in (ROOT / "audit_private" / f"provenance_{role}.jsonl").open(encoding="utf-8")]
blind = json.loads((HERE / f"blind_labels_{role}.json").read_text(encoding="utf-8"))
band = lambda d: "Low" if d <= 2 else ("Medium" if d <= 4 else "High")
rows = [(p, blind[p["task_id"]]) for p in prov if p["task_id"] in blind]
print(role, "rows compared:", len(rows))
dig = sum(1 for p, b in rows if p["complexity_rubric_digit"] == b) / len(rows)
bd = sum(1 for p, b in rows if band(p["complexity_rubric_digit"]) == band(b)) / len(rows)
print(f"exact digit agreement {dig:.3f}   band agreement {bd:.3f}")
L = ["Low", "Medium", "High"]
cm = collections.Counter((band(p["complexity_rubric_digit"]), band(b)) for p, b in rows)
print("confusion (rows = old label, cols = blind):")
for a in L:
    print(f"  {a:7s}", [cm[(a, b)] for b in L])
n = len(rows); po = bd
pa = {a: sum(cm[(a, b)] for b in L) / n for a in L}; pb = {b: sum(cm[(a, b)] for a in L) / n for b in L}
pe = sum(pa[x] * pb[x] for x in L); print(f"Cohen kappa (bands) {(po - pe) / (1 - pe):.3f}")
print("blind distribution:", {k: sum(1 for _, b in rows if band(b) == k) for k in L})
print("old   distribution:", {k: sum(1 for p, _ in rows if band(p['complexity_rubric_digit']) == k) for k in L})
print("\nper TYPE band agreement / old->blind direction")
bt = collections.defaultdict(list)
for p, b in rows:
    bt[p["type"]].append((p, b))
for t, v in sorted(bt.items()):
    ag = sum(1 for p, b in v if band(p["complexity_rubric_digit"]) == band(b)) / len(v)
    up = sum(1 for p, b in v if band(b) != band(p["complexity_rubric_digit"]) and b > p["complexity_rubric_digit"])
    dn = sum(1 for p, b in v if band(b) != band(p["complexity_rubric_digit"]) and b < p["complexity_rubric_digit"])
    print(f"  {t:34s} n={len(v):4d} agree={ag:.2f} blind-higher={up:3d} blind-lower={dn:3d}  old mix={dict(collections.Counter(band(p['complexity_rubric_digit']) for p,_ in v))}")
print("\nper label method")
for m in sorted({p["complexity_label_method"] for p, _ in rows}):
    v = [(p, b) for p, b in rows if p["complexity_label_method"] == m]
    print(f"  {m:32s} n={len(v)} band agree={sum(1 for p,b in v if band(p['complexity_rubric_digit'])==band(b))/len(v):.2f}")
