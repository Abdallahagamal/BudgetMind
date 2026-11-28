"""Merge: agreed rows keep their digit; disputed rows take the adjudicated digit. Prints the resulting distributions."""
import collections, json, sys
from pathlib import Path
HERE = Path(__file__).parent; ROOT = HERE.parent
band = lambda d: "Low" if d <= 2 else ("Medium" if d <= 4 else "High")
out = {}
for role in ("train", "test"):
    prov = [json.loads(l) for l in (ROOT / "audit_private" / f"provenance_{role}.jsonl").open(encoding="utf-8")]
    blind = json.loads((HERE / f"blind_labels_{role}.json").read_text(encoding="utf-8"))
    adj = json.loads((HERE / f"adjudicated_{role}.json").read_text(encoding="utf-8"))
    final = {}
    for p in prov:
        t = p["task_id"]; o = p["complexity_rubric_digit"]; b = blind[t]
        final[t] = adj[t] if band(o) != band(b) else b      # agreed band: use the type-blind digit
        assert (t in adj) == (band(o) != band(b))
    out[role] = final
    print(role, "final distribution", dict(collections.Counter(band(d) for d in final.values())))
    ch = sum(1 for p in prov if band(p["complexity_rubric_digit"]) != band(final[p["task_id"]]))
    print("  band changed vs old label:", ch, f"({ch/len(prov):.1%})")
    bt = collections.defaultdict(collections.Counter)
    for p in prov: bt[p["type"]][band(final[p["task_id"]])] += 1
    for t, c in sorted(bt.items()): print(f"  {t:34s}", {k: c.get(k, 0) for k in ("Low", "Medium", "High")})
(HERE / "final_digits.json").write_text(json.dumps(out), encoding="utf-8")
