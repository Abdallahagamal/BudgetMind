"""Type-blind labelling of the extra pool: python blind_new.py show <batch> [size=120] | add <batch> "<digits>" [size]  (0 = broken/off-task)"""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent
rows = [json.loads(l) for l in (HERE / "pool_new2.jsonl").open(encoding="utf-8")]
cmd, n = sys.argv[1], int(sys.argv[2])
size = int(sys.argv[4]) if len(sys.argv) > 4 else (int(sys.argv[3]) if cmd == "show" and len(sys.argv) > 3 else 120)
b = rows[(n - 1) * size: n * size]
if cmd == "show":
    print(f"batch {n}: {len(b)} of {len(rows)}")
    for i, r in enumerate(b):
        t = r["text"].replace("\n", " "); w = len(t.split())
        print(f"{i}|{w}w|" + (t if len(t) <= 240 else t[:180] + " ... " + t[-55:]))
else:
    d = "".join(sys.argv[3].split()); assert len(d) == len(b), (len(d), len(b))
    p = HERE / "blind_labels_new2.json"; lab = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    for r, x in zip(b, d): lab[r["nid"]] = int(x)
    p.write_text(json.dumps(lab), encoding="utf-8"); print("stored", len(b), "total", len(lab))
