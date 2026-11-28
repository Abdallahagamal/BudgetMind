"""Round 2, stage A: choose the candidate rows that will be READ and labelled for complexity.

  python select_read_set.py train      # cell plan below, ~1.2x oversampling, stratified by the NVIDIA hint score (hint only)
  python select_read_set.py test       # reserved sources, same procedure

Writes read_set_<role>.jsonl. Rows whose difficulty is objectively given by the source (MATH level, RuleTaker proof depth)
get their label automatically (auto_labels); every other row is read (see show_batch.py / add_labels.py).
"""
from __future__ import annotations
import collections, json, math, random, sys
from pathlib import Path

from sources import REGISTRY, FACT, TRANS, SUMM, CODE, MATH, ANAL, ARCH, CREA
from domains import domain_of, SW, MD, LG, GK

HERE = Path(__file__).parent
ROLE = sys.argv[1] if len(sys.argv) > 1 else "train"
SEED = 20261127

NEED_TRAIN = {(FACT, MD): 80, (FACT, GK): 170, (ANAL, MD): 85, (ANAL, GK): 165, (SUMM, MD): 85, (SUMM, GK): 165,
              (CODE, SW): 250, (ARCH, SW): 250, (TRANS, LG): 250, (CREA, LG): 250, (MATH, MD): 250}
MARGIN_TRAIN, MARGIN_TEST = 1.25, 1.6
N_TEST_PER_TYPE = 45
SUPPLY_CAP = {"ai_system_design_instruct": 12}   # one template for every row of that generated set
SOURCE_SOFT_CAP = 0.40     # no source above 40% of a cell unless the cell has one source only


def auto_digit(r):
    m = r.get("meta", {}) or {}
    if r["sid"] == "math" and m.get("level"):
        return {"Level 1": 1, "Level 2": 2, "Level 3": 4, "Level 4": 5, "Level 5": 6}.get(m["level"])
    if r["sid"] == "ruletaker" and m.get("depth"):
        import re as _re
        mm = _re.search(r"depth-(\d)", m["depth"])
        if mm:
            return {"0": 1, "1": 2, "2": 3, "3": 4, "4": 5, "5": 6}.get(mm.group(1))
    return None


def main():
    rng = random.Random(SEED)
    reg = {s.sid: s for s in REGISTRY()}
    rows = [json.loads(l) for l in (HERE / "scored_candidates.jsonl").open(encoding="utf-8")]
    rows = [r for r in rows if r["sid"] in reg and reg[r["sid"]].role == ROLE]
    for r in rows:
        r["domain"] = domain_of(r)
    pools = collections.defaultdict(lambda: collections.defaultdict(list))   # (label,domain) -> sid -> rows
    for r in rows:
        pools[(r["label"], r["domain"])][r["sid"]].append(r)

    need = dict(NEED_TRAIN) if ROLE == "train" else {}
    if ROLE == "test":
        for L in {r["label"] for r in rows}:
            need[(L, None)] = N_TEST_PER_TYPE
    margin = MARGIN_TRAIN if ROLE == "train" else MARGIN_TEST
    chosen, report = [], {}
    for (L, D), n in need.items():
        if D is None:   # test: all domains of that label together
            srcmap = collections.defaultdict(list)
            for (l2, d2), sm in pools.items():
                if l2 == L:
                    for sid, rs in sm.items():
                        srcmap[sid] += rs
        else:
            srcmap = pools.get((L, D), {})
        want = math.ceil(n * margin)
        weights = {sid: max(1, reg[sid].quota) for sid in srcmap}
        alloc = {sid: 0 for sid in srcmap}
        cap = {sid: min(len(rs), SUPPLY_CAP.get(sid, 10 ** 9)) for sid, rs in srcmap.items()}
        soft = max(1, math.ceil(SOURCE_SOFT_CAP * want)) if len(srcmap) > 1 else want
        for _ in range(want):
            room = [s for s in srcmap if alloc[s] < min(cap[s], soft)] or [s for s in srcmap if alloc[s] < cap[s]]
            if not room:
                break
            s = min(room, key=lambda x: alloc[x] / weights[x])
            alloc[s] += 1
        for sid, k in alloc.items():
            rs = sorted(srcmap[sid], key=lambda r: r["complexity_score"])
            rng.shuffle(rs)
            # stratify by hint terciles so the read set spans the source's difficulty range
            third = [sorted(rs, key=lambda r: r["complexity_score"])[i::1] for i in (0,)][0]
            lo, hi = len(third) // 3, 2 * len(third) // 3
            parts = [third[:lo], third[lo:hi], third[hi:]]
            for p in parts:
                rng.shuffle(p)
            pick = []
            i = 0
            while len(pick) < k and any(parts):
                p = parts[i % 3]
                if p:
                    pick.append(p.pop())
                i += 1
            chosen += pick
        report[f"{L} | {D}"] = {"need": n, "read": sum(alloc.values()), "per_source": alloc}
    rng.shuffle(chosen)
    out = HERE / f"read_set_{ROLE}.jsonl"
    auto = {}
    with out.open("w", encoding="utf-8") as f:
        for i, r in enumerate(chosen):
            r["rid"] = f"{'R' if ROLE == 'train' else 'X'}{i:04d}"
            d = auto_digit(r)
            if d:
                auto[r["rid"]] = d
            f.write(json.dumps({k: r[k] for k in ("rid", "cid", "sid", "label", "domain", "text", "meta", "role", "origin", "complexity_score") if k in r}
                               | {"nv": {k: v for k, v in r.items() if k.startswith("nv_")}}, ensure_ascii=False) + "\n")
    (HERE / f"auto_labels_{ROLE}.json").write_text(json.dumps(auto), encoding="utf-8")
    (HERE / f"read_plan_{ROLE}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"{ROLE}: {len(chosen)} rows to label, {len(auto)} labelled automatically, {len(chosen) - len(auto)} to read")
    for k, v in report.items():
        print(f"  {k:55s} need {v['need']:4d} read {v['read']:4d}  {v['per_source']}")


if __name__ == "__main__":
    main()
