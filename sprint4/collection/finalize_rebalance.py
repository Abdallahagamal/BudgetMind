"""Write the rebalanced training set (dataset/train.jsonl + private provenance) from selection_rebalance.json. Test files are not touched."""
import csv, json, random, shutil, collections
from pathlib import Path
from sources import REGISTRY
HERE = Path(__file__).parent; ROOT = HERE.parent
band = lambda d: "Low" if d <= 2 else ("Medium" if d <= 4 else "High")
jl = lambda p: [json.loads(l) for l in Path(p).open(encoding="utf-8")]
bk = HERE / "backup_before_rebalance"; bk.mkdir(exist_ok=True)
for f in (ROOT / "dataset/train.jsonl", ROOT / "audit_private/provenance_train.jsonl", ROOT / "audit_private/provenance_train.csv"):
    if not (bk / f.name).exists(): shutil.copy(f, bk / f.name)
reg = {s.sid: s for s in REGISTRY()}
old = {"old:" + p["task_id"]: p for p in jl(bk / "provenance_train.jsonl")}
newpool = {"new:" + r["nid"]: r for r in jl(HERE / "pool_new.jsonl")}
newpool.update({"new2:" + r["nid"]: r for r in jl(HERE / "pool_new2.jsonl")})
blind = {"new:" + k: v for k, v in json.loads((HERE / "blind_labels_new.json").read_text(encoding="utf-8")).items()}
blind.update({"new2:" + k: v for k, v in json.loads((HERE / "blind_labels_new2.json").read_text(encoding="utf-8")).items()})
sel = json.loads((HERE / "selection_rebalance.json").read_text(encoding="utf-8"))
rows = []
for k in sel:
    if k in old:
        p = dict(old[k]); rows.append(p)
    else:
        r = newpool[k]; d = blind[k]; s = reg[r["sid"]]
        rows.append({"text": r["text"], "type": r["label"], "complexity_score": round(d / 6, 2), "complexity": band(d), "domain": r["domain"],
                     "source": r["sid"], "source_dataset": s.hf, "license": s.license, "origin": s.origin, "synthetic": s.origin == "synthetic-origin",
                     "subset_detail": json.dumps(r.get("meta", {}), ensure_ascii=False), "complexity_rubric_digit": d,
                     "complexity_label_method": "type-blind-single-pass", "nvidia_hint_score": round(r.get("complexity_score", 0.0), 4),
                     "complexity_first_pass_digit": r["old_digit"] if r.get("old_digit") else "", "complexity_blind_digit": d})
random.Random("rebalance-4").shuffle(rows)
for i, p in enumerate(rows, 1):
    p["task_id"] = f"S4T-{i:05d}"
base = ["task_id", "text", "type", "complexity_score", "complexity", "domain"]
cols = base + ["source", "source_dataset", "license", "origin", "synthetic", "subset_detail", "complexity_rubric_digit", "complexity_label_method",
               "nvidia_hint_score", "complexity_first_pass_digit", "complexity_blind_digit"]
with (ROOT / "dataset/train.jsonl").open("w", encoding="utf-8", newline="\n") as f:
    for p in rows: f.write(json.dumps({k: p[k] for k in base}, ensure_ascii=False) + "\n")
with (ROOT / "audit_private/provenance_train.jsonl").open("w", encoding="utf-8", newline="\n") as f:
    for p in rows: f.write(json.dumps({k: p.get(k, "") for k in cols}, ensure_ascii=False) + "\n")
with (ROOT / "audit_private/provenance_train.csv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); [w.writerow({k: p.get(k, "") for k in cols}) for p in rows]
print(len(rows), collections.Counter(p["complexity"] for p in rows), collections.Counter(p["domain"] for p in rows))
print(collections.Counter(p["type"] for p in rows)); print(collections.Counter(p["complexity_label_method"] for p in rows))
