"""Round 4: re-run the balanced selection with TYPE-BLIND complexity labels.
Supply = the 2,000 rows already in the training set (final type-blind digits) + the extra pool labelled type-blind (blind_labels_new.json).
Constraints as before: every TYPE exactly 250, source cap 40% (Architecture 70%), DOMAIN and COMPLEXITY as equal as the supply allows."""
import collections, json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from sources import REGISTRY
HERE = Path(__file__).parent
N_PER_TYPE = 250
SRC_CAP = {"Architecture & System Design": 0.70}; DEFAULT_CAP = 0.40
BANDS = ["Low", "Medium", "High"]
DOMS = ["Software Engineering & Technology", "Mathematics & Quantitative", "Language & Communication", "General Knowledge/Cross-Domain"]
band = lambda d: "Low" if d <= 2 else ("Medium" if d <= 4 else "High")
jl = lambda p: [json.loads(l) for l in Path(p).open(encoding="utf-8")]
W_BAND = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0


def supply():
    reg = {s.sid: s for s in REGISTRY()}
    rows = []
    for p in jl(HERE / "backup_before_rebalance" / "provenance_train.jsonl"):      # the round-3 training set, with its final type-blind digits
        d = int(p["complexity_rubric_digit"])
        rows.append({"key": "old:" + p["task_id"], "sid": p["source"], "label": p["type"], "domain": p["domain"], "digit": d, "band": band(d), "new": False})
    lab = json.loads((HERE / "blind_labels_new.json").read_text(encoding="utf-8"))
    for r in jl(HERE / "pool_new.jsonl"):
        d = lab.get(r["nid"])
        if not d or r["sid"] not in reg:
            continue
        rows.append({"key": "new:" + r["nid"], "sid": r["sid"], "label": r["label"], "domain": r["domain"], "digit": d, "band": band(d), "new": True})
    lab2 = json.loads((HERE / "blind_labels_new2.json").read_text(encoding="utf-8")) if (HERE / "blind_labels_new2.json").exists() else {}
    for r in jl(HERE / "pool_new2.jsonl"):
        d = lab2.get(r["nid"])
        if not d or r["sid"] not in reg:
            continue
        rows.append({"key": "new2:" + r["nid"], "sid": r["sid"], "label": r["label"], "domain": r["domain"], "digit": d, "band": band(d), "new": True})
    rej = set(json.loads((HERE / "rejects_rebalance.json").read_text(encoding="utf-8"))) if (HERE / "rejects_rebalance.json").exists() else set()
    rows = [r for r in rows if r["key"] not in rej]
    for r in rows:
        r["synthetic"] = reg[r["sid"]].origin == "synthetic-origin"
    return rows


def solve(rows):
    cells = collections.Counter((r["sid"], r["label"], r["domain"], r["band"]) for r in rows)
    keys = sorted(cells); types = sorted({k[1] for k in keys})
    nv = len(keys) + 3; ti, ui, vi = len(keys), len(keys) + 1, len(keys) + 2
    c = np.zeros(nv); c[ti], c[ui], c[vi] = W_BAND, 6.0, 1.0
    synth = {r["sid"]: r["synthetic"] for r in rows}
    for j, k in enumerate(keys):
        c[j] = 0.02 if synth[k[0]] else 0.0
    A, lo, hi = [], [], []
    def add(row, l, h): A.append(row); lo.append(l); hi.append(h)
    for t in types:
        row = np.zeros(nv)
        for j, k in enumerate(keys):
            if k[1] == t: row[j] = 1
        add(row, N_PER_TYPE, N_PER_TYPE)
        for s in {k[0] for k in keys if k[1] == t}:
            row = np.zeros(nv)
            for j, k in enumerate(keys):
                if k[1] == t and k[0] == s: row[j] = 1
            add(row, 0, int(SRC_CAP.get(t, DEFAULT_CAP) * N_PER_TYPE))
    total = N_PER_TYPE * len(types)
    for d in DOMS:
        row = np.zeros(nv)
        for j, k in enumerate(keys):
            if k[2] == d: row[j] = 1
        r1 = row.copy(); r1[ui] = -1; add(r1, -np.inf, total / 4)
        r2 = -row.copy(); r2[ui] = -1; add(r2, -np.inf, -total / 4)
    for b in BANDS:
        row = np.zeros(nv)
        for j, k in enumerate(keys):
            if k[3] == b: row[j] = 1
        r1 = row.copy(); r1[ti] = -1; add(r1, -np.inf, total / 3)
        r2 = -row.copy(); r2[ti] = -1; add(r2, -np.inf, -total / 3)
    # every TYPE keeps at least 15% of each level where the supply allows it (no bimodal TYPEs such as "Factual: only Low and High")
    for t in types:
        for b in BANDS:
            row = np.zeros(nv); have = 0
            for j, k in enumerate(keys):
                if k[1] == t and k[3] == b: row[j] = 1; have += cells[k]
            add(row, min(int(0.15 * N_PER_TYPE), have), np.inf)
    # no TYPE is allowed to be more than 60% one level (keeps TYPE from deciding COMPLEXITY); Creative cannot meet this (almost no non-Low rows exist)
    for t in types:
        if t.startswith(("Creative", "Architecture")):
            continue
        for b in BANDS:
            row = np.zeros(nv)
            for j, k in enumerate(keys):
                if k[1] == t and k[3] == b: row[j] = 1
            add(row, 0, 0.6 * N_PER_TYPE)
    # secondary: Low and Medium as close to each other as the supply allows (|Low - Medium| <= v)
    rl, rm = np.zeros(nv), np.zeros(nv)
    for j, k in enumerate(keys):
        if k[3] == "Low": rl[j] = 1
        if k[3] == "Medium": rm[j] = 1
    r1 = rl - rm; r1[vi] = -1; add(r1, -np.inf, 0)
    r2 = rm - rl; r2[vi] = -1; add(r2, -np.inf, 0)
    ub = np.array([cells[k] for k in keys] + [total, 4, total], dtype=float)   # domain deviation at most 4 rows
    res = milp(c, constraints=LinearConstraint(np.array(A), lo, hi), bounds=Bounds(np.zeros(nv), ub), integrality=np.ones(nv), options={"time_limit": 180})
    if res.x is None: return None, keys, res
    x = np.round(res.x).astype(int)
    return {k: int(x[j]) for j, k in enumerate(keys) if x[j] > 0}, keys, res


if __name__ == "__main__":
    rows = supply()
    print("supply:", len(rows), "rows; bands", dict(collections.Counter(r["band"] for r in rows)), "| new rows", sum(r["new"] for r in rows))
    plan, keys, res = solve(rows)
    print("status:", res.message)
    tb = collections.Counter(); td = collections.Counter(); tt = collections.defaultdict(collections.Counter)
    for (s, t, d, b), n in plan.items():
        tb[b] += n; td[d] += n; tt[t][b] += n
    print("bands", dict(tb)); print("domains", dict(td))
    for t, v in sorted(tt.items()): print(f"  {t[:30]:30s} L {v['Low']:3d} M {v['Medium']:3d} H {v['High']:3d}")
    (HERE / "plan_rebalance.json").write_text(json.dumps([[*k, n] for k, n in plan.items()]), encoding="utf-8")
