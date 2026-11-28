"""Round 2: plan the training selection as a small integer program.

Cells are (source, type, domain, complexity band) with the number of READ-and-accepted rows available in each.
Constraints: every TYPE exactly N_PER_TYPE; every source <= cap of its TYPE; DOMAIN and COMPLEXITY totals as close to
equal as the supply allows (that deviation is what is minimised); LLM-generated rows are used only when needed.
"""
from __future__ import annotations
import collections, json, re, sys
from pathlib import Path

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

from sources import REGISTRY

HERE = Path(__file__).parent
N_PER_TYPE = 250
SRC_CAP = {"Architecture & System Design": 0.70}   # supply forces this for Stack Overflow; reported in the README
DEFAULT_CAP = 0.40
BANDS = ["Low", "Medium", "High"]
DOMS = ["Software Engineering & Technology", "Mathematics & Quantitative", "Language & Communication", "General Knowledge/Cross-Domain"]


def band(d):
    return "Low" if d <= 2 else ("Medium" if d <= 4 else "High")


def load():
    reg = {s.sid: s for s in REGISTRY()}
    rows = [json.loads(l) for l in (HERE / "read_set_train.jsonl").open(encoding="utf-8")]
    lab = json.loads((HERE / "labels_all_train.json").read_text(encoding="utf-8"))
    out = []
    for r in rows:
        d = lab.get(r["rid"])
        if not d:
            continue
        r["digit"], r["band"] = d, band(d)
        r["synthetic"] = reg[r["sid"]].origin == "synthetic-origin"
        out.append(r)
    return out, reg


def solve(rows, tol_hint=None):
    cells = collections.Counter((r["sid"], r["label"], r["domain"], r["band"]) for r in rows)
    keys = sorted(cells)
    types = sorted({k[1] for k in keys})
    nv = len(keys) + 2          # + t (band deviation) + u (domain deviation)
    ti, ui = len(keys), len(keys) + 1
    c = np.zeros(nv)
    c[ti], c[ui] = 10.0, 6.0
    synth = {r["sid"]: r["synthetic"] for r in rows}
    for j, k in enumerate(keys):
        c[j] = 0.02 if synth[k[0]] else 0.0
    A, lo, hi = [], [], []

    def add(row, l, h):
        A.append(row); lo.append(l); hi.append(h)

    for t in types:                                           # TYPE exactly N
        row = np.zeros(nv)
        for j, k in enumerate(keys):
            if k[1] == t:
                row[j] = 1
        add(row, N_PER_TYPE, N_PER_TYPE)
        for s in {k[0] for k in keys if k[1] == t}:           # source cap inside the TYPE
            row = np.zeros(nv)
            for j, k in enumerate(keys):
                if k[1] == t and k[0] == s:
                    row[j] = 1
            add(row, 0, int(SRC_CAP.get(t, DEFAULT_CAP) * N_PER_TYPE))
    total = N_PER_TYPE * len(types)
    for d in DOMS:                                             # |domain - total/4| <= u
        row = np.zeros(nv)
        for j, k in enumerate(keys):
            if k[2] == d:
                row[j] = 1
        r1 = row.copy(); r1[ui] = -1; add(r1, -np.inf, total / 4)
        r2 = -row.copy(); r2[ui] = -1; add(r2, -np.inf, -total / 4)
    for b in BANDS:                                            # |band - total/3| <= t
        row = np.zeros(nv)
        for j, k in enumerate(keys):
            if k[3] == b:
                row[j] = 1
        r1 = row.copy(); r1[ti] = -1; add(r1, -np.inf, total / 3)
        r2 = -row.copy(); r2[ti] = -1; add(r2, -np.inf, -total / 3)
    ub = np.array([cells[k] for k in keys] + [total, total], dtype=float)
    integrality = np.ones(nv)
    res = milp(c, constraints=LinearConstraint(np.array(A), lo, hi), bounds=Bounds(np.zeros(nv), ub), integrality=integrality,
               options={"time_limit": 120})
    if res.x is None:
        return None, keys, res
    x = np.round(res.x).astype(int)
    return {k: int(x[j]) for j, k in enumerate(keys) if x[j] > 0}, keys, res


if __name__ == "__main__":
    rows, reg = load()
    plan, keys, res = solve(rows)
    print("status:", res.message)
    if plan:
        tb = collections.Counter(); td = collections.Counter(); tt = collections.Counter(); src = collections.defaultdict(collections.Counter)
        for (s, t, d, b), n in plan.items():
            tb[b] += n; td[d] += n; tt[t] += n; src[t][s] += n
        print("bands:", dict(tb)); print("domains:", dict(td))
        for t, v in sorted(src.items()):
            print(f"  {t[:26]:26s} {dict(v)}")
        tb_t = collections.defaultdict(collections.Counter)
        for (s, t, d, b), n in plan.items():
            tb_t[t][b] += n
        for t, v in sorted(tb_t.items()):
            print(f"  {t[:26]:26s} L {v['Low']:3d} M {v['Medium']:3d} H {v['High']:3d}")
        (HERE / "plan_train.json").write_text(json.dumps([[*k, n] for k, n in plan.items()]), encoding="utf-8")
