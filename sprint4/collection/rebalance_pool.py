"""Round 4: build the list of EXTRA candidates to be labelled type-blind, to find more High rows (and spare Low/Medium rows).
  A: rows read in round 2 but not selected, first-pass digit >= 5 (or 4 in sources that produce High)
  B: never-read rows from High-producing sources, highest NVIDIA hint first (hint used only to rank, never as label)
Writes pool_new.jsonl; blind_new.py shows/stores the labels (text only)."""
import json, random, re
from pathlib import Path
from domains import domain_of
HERE = Path(__file__).parent
jl = lambda p: [json.loads(l) for l in Path(p).open(encoding="utf-8")]
norm = lambda t: " ".join(re.findall(r"[a-z0-9]+", t.lower()))
readset = jl(HERE / "read_set_train.jsonl"); prov = jl(HERE.parent / "audit_private/provenance_train.jsonl")
lab = json.loads((HERE / "labels_all_train.json").read_text(encoding="utf-8")); auto = json.loads((HERE / "auto_labels_train.json").read_text(encoding="utf-8"))
rejects = json.loads((HERE / "manual_rejects.json").read_text(encoding="utf-8"))
blocked = {norm(p["text"]) for p in prov} | {norm(json.loads(l)["text"]) for l in (HERE.parent / "dataset/test.jsonl").open(encoding="utf-8")}
bad = lambda t: any(t.startswith(x) for x in rejects)
HIGHSRC4 = {"frames", "arxiv_math_abstracts", "stackexchange_arch", "wildchat_arch", "wildchat_math", "aqua_rat", "stackmath_analytical", "mmlu_logic_stats",
            "pubmedqa_abstracts", "code_contests", "wildchat_code", "hotpotqa", "oasst_code", "wildchat_summ"}
SKIP = {"ruletaker", "drop", "mmlu"}
out, seen = [], set()
read_cids = {r["cid"] for r in readset}
for r in readset:
    d = lab.get(r["rid"]) or auto.get(r["rid"])
    if not d or r["sid"] in SKIP or norm(r["text"]) in blocked or bad(r["text"]):
        continue
    if d >= 5 or (d == 4 and r["sid"] in HIGHSRC4):
        out.append(dict(r, old_digit=d, kind="A")); seen.add(norm(r["text"]))
TAKE = {"frames": 60, "hotpotqa": 30, "simpleqa": 20, "arxiv_math_abstracts": 50, "pubmedqa_abstracts": 30, "scitldr": 15, "stackexchange_arch": 50,
        "wildchat_code": 50, "oasst_code": 20, "aqua_rat": 30, "mmlu_logic_stats": 30, "stackmath_analytical": 40, "wildchat_math": 20, "wildchat_summ": 20}
cand = [c for c in jl(HERE / "scored_candidates.jsonl") if c["role"] == "train" and c["cid"] not in read_cids]
bysid = {}
for c in cand:
    bysid.setdefault(c["sid"], []).append(c)
for sid, k in TAKE.items():
    rows = sorted(bysid.get(sid, []), key=lambda c: -c["complexity_score"])
    n = 0
    for c in rows:
        t = norm(c["text"])
        if t in blocked or t in seen or bad(c["text"]):
            continue
        c["domain"] = domain_of(c); out.append(dict(c, old_digit=None, kind="B")); seen.add(t); n += 1
        if n >= k: break
random.Random(20261201).shuffle(out)
with (HERE / "pool_new.jsonl").open("w", encoding="utf-8") as f:
    for i, r in enumerate(out):
        r["nid"] = f"N{i:04d}"
        f.write(json.dumps({k: r[k] for k in ("nid", "cid", "sid", "label", "domain", "text", "origin", "meta", "old_digit", "kind", "complexity_score") if k in r}, ensure_ascii=False) + "\n")
import collections
print(len(out), collections.Counter(r["kind"] for r in out)); print(collections.Counter(r["sid"] for r in out))
