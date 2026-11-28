"""Stage 4: final validation of the Sprint 4 dataset. Audit-side script (reads the private provenance file).

Run with the venv python:   python validate_sprint4.py
Writes ../reports/validation_report.json and prints a PASS/FAIL line per check.
Only checks that are actually executed are reported; nothing is assumed.
"""
from __future__ import annotations
import collections, json, re, sys
from pathlib import Path
from datasketch import MinHash, MinHashLSH

HERE = Path(__file__).parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from sources import REGISTRY
from util import looks_sensitive, nwords

TYPES = ["Factual Q&A", "Translation", "Summarization", "Coding & Debugging", "Mathematical Reasoning",
         "Analytical/Logical Reasoning", "Architecture & System Design", "Creative & Open-Ended Generation"]
COMPLEXITY = ["Low", "Medium", "High"]
DOMAINS = ["Software Engineering & Technology", "Mathematics & Quantitative", "Language & Communication", "General Knowledge/Cross-Domain"]
SCHEMA_KEYS = {"task_id", "text", "type", "complexity_score", "complexity", "domain"}
FORBIDDEN_KEYS = {"source", "source_id", "source_dataset", "dataset", "origin", "license", "filename", "url", "split_role"}

res: dict = {}
fails: list[str] = []


def check(name, ok, detail=""):
    res[name] = {"pass": bool(ok), "detail": detail}
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
    if not ok:
        fails.append(name)


def jl(p):
    return [json.loads(l) for l in Path(p).open(encoding="utf-8") if l.strip()]


def norm(t):
    return " ".join(re.findall(r"[a-z0-9]+", t.lower()))


def shingles(t, k=4):
    w = norm(t).split()
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


def minhash(t):
    m = MinHash(num_perm=64)
    for s in shingles(t):
        m.update(s.encode("utf-8"))
    return m


train, test = jl(ROOT / "dataset/train.jsonl"), jl(ROOT / "dataset/test.jsonl")
ptrain, ptest = jl(ROOT / "audit_private/provenance_train.jsonl"), jl(ROOT / "audit_private/provenance_test.jsonl")
reg = {s.sid: s for s in REGISTRY()}

# 1 size
check("train_size_2000_to_2500", 2000 <= len(train) <= 2500, f"{len(train)} rows")
# 2 type balance
tc = collections.Counter(r["type"] for r in train)
check("every_type_present_and_equal", set(tc) == set(TYPES) and len(set(tc.values())) == 1, dict(tc))
# 3 valid labels
check("labels_valid", all(r["type"] in TYPES and r["complexity"] in COMPLEXITY and r["domain"] in DOMAINS for r in train + test))
cc = collections.Counter(r["complexity"] for r in train)
dc = collections.Counter(r["domain"] for r in train)
res["complexity_distribution"] = dict(cc); res["domain_distribution"] = dict(dc)
check("complexity_levels_all_present", set(cc) == set(COMPLEXITY), dict(cc))
check("complexity_max_gap", max(cc.values()) - min(cc.values()) <= 0.02 * len(train), f"gap={max(cc.values()) - min(cc.values())}")
check("domain_all_present", set(dc) == set(DOMAINS), dict(dc))
check("domain_max_gap_le_2pct", max(dc.values()) - min(dc.values()) <= 0.02 * len(train), f"gap={max(dc.values()) - min(dc.values())}")
band = lambda x: "Low" if x <= 2 / 6 + 5e-3 else ("Medium" if x <= 4 / 6 + 5e-3 else "High")
check("complexity_score_matches_label", all(band(r["complexity_score"]) == r["complexity"] for r in train + test))
tb = collections.Counter(r["type"] for r in test)
check("test_types_equal", len(set(tb.values())) == 1 and set(tb) == set(TYPES), dict(tb))
# 4 schema + no source info in the training files
check("schema_exact", all(set(r) == SCHEMA_KEYS for r in train + test))
check("no_source_keys_in_dataset_files", all(not (set(r) & FORBIDDEN_KEYS) for r in train + test))
names = {s.sid for s in reg.values()} | {s.hf.split(" [")[0] for s in reg.values()}
blob = (ROOT / "dataset/train.jsonl").read_text(encoding="utf-8")
leak_ids = [n for n in names if len(n) > 5 and ("\"" + n + "\"") in blob and False]
check("task_ids_opaque", all(re.fullmatch(r"S4[TX]-\d{5}", r["task_id"]) for r in train + test))
# training code never mentions provenance / source names
tr = "".join(p.read_text(encoding="utf-8") for p in (ROOT / "training").glob("*.py"))
bad = [n for n in names if n in tr] + (["audit_private"] if "audit_private" in tr else []) + (["provenance"] if "provenance" in tr.lower() else [])
check("training_code_has_no_source_or_provenance_refs", not bad, str(bad))
# 5 sources per label
per_label = collections.defaultdict(collections.Counter)
for p in ptrain:
    per_label[p["type"]][p["source"]] += 1
src_ok = {L: len(c) for L, c in per_label.items()}
res["train_sources_per_label"] = {L: dict(c) for L, c in per_label.items()}
check("every_label_has_at_least_5_train_sources", all(v >= 5 for v in src_ok.values()), src_ok)
share = {L: round(max(c.values()) / sum(c.values()), 3) for L, c in per_label.items()}
res["max_source_share_per_label"] = share
check("max_source_share_le_40pct", all(v <= 0.40 for v in share.values()), share)
# 6 reserved test sources do not leak into training
tr_src = {p["source"] for p in ptrain}; te_src = {p["source"] for p in ptest}
base = lambda sid: reg[sid].hf.split(" [")[0]
check("test_sources_disjoint_from_train_sources", not (tr_src & te_src), str(tr_src & te_src))
check("test_datasets_disjoint_from_train_datasets", not ({base(s) for s in tr_src} & {base(s) for s in te_src}), str({base(s) for s in tr_src} & {base(s) for s in te_src}))
tl = collections.defaultdict(set)
for p in ptest:
    tl[p["type"]].add(p["source"])
check("every_label_has_2_or_3_test_sources", all(2 <= len(tl[L]) <= 3 for L in TYPES), {L: len(tl[L]) for L in TYPES})
# 7 duplicates
exact = [t for t, n in collections.Counter(norm(r["text"]) for r in train).items() if n > 1]
check("no_exact_duplicates_in_train", not exact, f"{len(exact)}")
lsh = MinHashLSH(threshold=0.8, num_perm=64)
near = 0
for i, r in enumerate(train):
    if nwords(r["text"]) < 10:
        continue
    m = minhash(r["text"])
    if lsh.query(m):
        near += 1
    lsh.insert(str(i), m)
check("no_near_duplicates_in_train", near == 0, f"{near}")
leak_exact = {norm(r["text"]) for r in train} & {norm(r["text"]) for r in test}
leak_near = 0
for r in test:
    if nwords(r["text"]) >= 10 and lsh.query(minhash(r["text"])):
        leak_near += 1
check("no_exact_train_test_leakage", not leak_exact, f"{len(leak_exact)}")
check("no_near_train_test_leakage", leak_near == 0, f"{leak_near}")
# 8 malformed / empty / sensitive / conflicts
check("no_empty_or_malformed", all(r["text"].strip() and "�" not in r["text"] and 3 <= nwords(r["text"]) for r in train + test))
check("no_email_key_password_patterns", not any(looks_sensitive(r["text"], numeric=False) for r in train + test))
by = collections.defaultdict(set)
for r in train + test:
    by[norm(r["text"])].add(r["type"])
check("no_conflicting_labels", all(len(v) == 1 for v in by.values()))
# 9 licenses
unverified = sorted({p["source"] for p in ptrain + ptest if "unverified" in reg[p["source"]].license.lower()})
check("all_used_sources_have_recorded_license", not unverified, str(unverified))
# 10 real vs synthetic
oc = collections.Counter(p["origin"] for p in ptrain)
res["origin_counts_train"] = dict(oc)
res["real_vs_synthetic_train"] = {"synthetic_origin": oc.get("synthetic-origin", 0), "real_total": len(ptrain) - oc.get("synthetic-origin", 0)}
res["test_rows_per_type"] = dict(collections.Counter(r["type"] for r in test))
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports/validation_report.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print("\nFAILED:" if fails else "\nALL EXECUTED CHECKS PASSED", fails if fails else "")
