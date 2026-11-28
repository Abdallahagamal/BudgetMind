"""Append extra rows to read_set_train.jsonl to cover the complexity/domain gaps found after the first reading pass."""
import json, random
from pathlib import Path
from domains import domain_of
from select_read_set import auto_digit

HERE = Path(__file__).parent
rng = random.Random(20261129)
rows = [json.loads(l) for l in (HERE / "read_set_train.jsonl").open(encoding="utf-8")]
have = {r["cid"] for r in rows}
cand = [json.loads(l) for l in (HERE / "scored_candidates.jsonl").open(encoding="utf-8")]
cand = [c for c in cand if c["role"] == "train" and c["cid"] not in have]
by = {}
for c in cand:
    by.setdefault(c["sid"], []).append(c)
PLAN = {"math": 260, "ruletaker": 150, "frames": 30, "code_contests": 140, "wildchat_math": 40}
auto = json.loads((HERE / "auto_labels_train.json").read_text(encoding="utf-8"))
n0 = len(rows)
new = []
for sid, k in PLAN.items():
    pool = by.get(sid, [])
    if sid == "wmt24pp":
        pool = [c for c in pool if len(c["text"].split()) >= 60] or pool
    rng.shuffle(pool)
    for c in pool[:k]:
        c["domain"] = domain_of(c)
        new.append(c)
for i, c in enumerate(new):
    c["rid"] = f"R{n0 + i:04d}"
    d = auto_digit(c)
    if d:
        auto[c["rid"]] = d
with (HERE / "read_set_train.jsonl").open("a", encoding="utf-8") as f:
    for c in new:
        f.write(json.dumps({k: c[k] for k in ("rid", "cid", "sid", "label", "domain", "text", "meta", "role", "origin", "complexity_score") if k in c}
                           | {"nv": {k: v for k, v in c.items() if k.startswith("nv_")}}, ensure_ascii=False) + "\n")
(HERE / "auto_labels_train.json").write_text(json.dumps(auto), encoding="utf-8")
print("added", len(new), "rows;", sum(1 for c in new if c["rid"] in auto), "auto-labelled")
