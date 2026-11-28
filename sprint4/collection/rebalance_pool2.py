"""Round 6: build pool_new2.jsonl from the three new hard-prompt sources (musique_hard, logic_puzzles, zebra_en), deduplicated against everything already used."""
import collections, json, random, re
from pathlib import Path
from domains import domain_of
from util import looks_sensitive, nwords
HERE = Path(__file__).parent
jl = lambda p: [json.loads(l) for l in Path(p).open(encoding="utf-8")]
norm = lambda t: " ".join(re.findall(r"[a-z0-9]+", t.lower()))
blocked = {norm(p["text"]) for p in jl(HERE.parent / "audit_private/provenance_train.jsonl")} | {norm(r["text"]) for r in jl(HERE.parent / "dataset/test.jsonl")} \
    | {norm(r["text"]) for r in jl(HERE / "pool_new.jsonl")}
LAB = {"musique_hard": "Factual Q&A", "logic_puzzles": "Analytical/Logical Reasoning", "zebra_en": "Analytical/Logical Reasoning"}
rng = random.Random(20261203); out = []
for sid, lab in LAB.items():
    rows = [r for r in jl(HERE / "raw_pool" / f"{sid}.jsonl")]
    seen, keep = set(), []
    for r in rows:
        t = norm(r["text"])
        if t in blocked or t in seen or looks_sensitive(r["text"], numeric=False):
            continue
        seen.add(t); keep.append(r)
    if sid == "musique_hard":
        hop = collections.defaultdict(list)
        for r in keep: hop[r["meta"]["hops"]].append(r)
        print("musique hops", {k: len(v) for k, v in hop.items()})
        keep = []
        for k, take in (("3", 90), ("4", 70), ("2", 50)):
            rng.shuffle(hop[k]); keep += hop[k][:take]
    for r in keep:
        r["sid"], r["label"], r["role"], r["origin"] = sid, lab, "train", "real-curated"
        r["domain"] = "General Knowledge/Cross-Domain" if sid == "zebra_en" else domain_of(r); out.append(r)
rng.shuffle(out)
with (HERE / "pool_new2.jsonl").open("w", encoding="utf-8") as f:
    for i, r in enumerate(out):
        f.write(json.dumps({"nid": f"M{i:04d}", "sid": r["sid"], "label": r["label"], "domain": r["domain"], "text": r["text"], "origin": r["origin"],
                            "meta": r["meta"], "old_digit": None, "kind": "C"}, ensure_ascii=False) + "\n")
print(len(out), collections.Counter((r["sid"], r["domain"][:5]) for r in out))
