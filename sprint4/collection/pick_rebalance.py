"""Turn plan_rebalance.json into concrete rows (prefer rows already in the set), list the NEW free-form rows for a TYPE-fit check."""
import collections, json, random
from pathlib import Path
from ilp_rebalance import supply
HERE = Path(__file__).parent
plan = {tuple(x[:4]): x[4] for x in json.loads((HERE / "plan_rebalance.json").read_text(encoding="utf-8"))}
rows = supply(); rng = random.Random(20261202)
cell = collections.defaultdict(list)
for r in rows: cell[(r["sid"], r["label"], r["domain"], r["band"])].append(r)
chosen = []
for k, n in plan.items():
    c = sorted(cell[k], key=lambda r: (r["new"], r["key"]))      # old rows first
    chosen += c[:n]
(HERE / "selection_rebalance.json").write_text(json.dumps([r["key"] for r in chosen]), encoding="utf-8")
print("chosen", len(chosen), "new", sum(r["new"] for r in chosen), "kept old", sum(not r["new"] for r in chosen))
pool = {"new:" + json.loads(l)["nid"]: json.loads(l) for l in (HERE / "pool_new.jsonl").open(encoding="utf-8")}
pool.update({"new2:" + json.loads(l)["nid"]: json.loads(l) for l in (HERE / "pool_new2.jsonl").open(encoding="utf-8")})
FREE = ("wildchat", "oasst", "stackexchange", "dolly", "software_architecture", "ai_system", "hotpotqa", "frames", "aqua", "stackmath", "mmlu")
print(collections.Counter((r["sid"]) for r in chosen if r["new"]))
if __name__ == "__main__":
    import sys
    show = [r for r in chosen if r["new"] and r["sid"].startswith(("wildchat", "oasst", "stackexchange"))]
    for i, r in enumerate(show):
        t = pool[r["key"]]["text"].replace("\n", " ")
        print(f"{i}|{r['key']}|{r['label'][:9]}|{r['band'][0]}|{t[:150]}")
