"""Stage 1: load every cached pool, apply global quality gates, remove conflicts and (near-)duplicates.

Writes prepared_candidates.jsonl (+ prep_report.json). Run with the venv python (needs datasketch).
"""
import json, re, random, collections
from pathlib import Path
from datasketch import MinHash, MinHashLSH
from sources import REGISTRY, TRANS, SUMM, CODE, MATH, ANAL, ARCH, CREA, FACT
from util import looks_sensitive, nwords, is_english_like
import native

# sources whose rows come from free-form user prompts (or LLM-generated architecture prompts): second, stricter label gate
STRICT = {'wildchat_translate','oasst_translate','aya_translate','helpsteer_translate','wildchat_summ','helpsteer_summ','wildchat_code','oasst_code','helpsteer_code',
          'wildchat_math','oasst_math','helpsteer_math','wildchat_arch','oasst_arch','helpsteer_arch','stackexchange_arch','software_architecture_ajibawa',
          'wildchat_creative','oasst_creative','helpsteer_creative','hh_rlhf_creative','ifeval_creative'}

HERE = Path(__file__).parent
REJECTS = [" ".join(x.split()) for x in json.loads((HERE / 'manual_rejects.json').read_text(encoding='utf-8'))] if (HERE / 'manual_rejects.json').exists() else []
BOUNDS = {FACT: (4, 130), TRANS: (8, 260), SUMM: (60, 345), CODE: (5, 340), MATH: (6, 230), ANAL: (5, 340), ARCH: (3, 300), CREA: (4, 210)}
NUMERIC_OK = {MATH, CODE, FACT, ANAL}      # these may legitimately contain long digit runs


def norm(t):
    return " ".join(re.findall(r"[a-z0-9]+", t.lower()))


def shingles(t, k=4):
    w = norm(t).split()
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


def main():
    rng = random.Random(20260101)
    rows, rep = [], collections.defaultdict(collections.Counter)
    for src in REGISTRY():
        f = HERE / "raw_pool" / f"{src.sid}.jsonl"
        if not f.exists():
            rep[src.sid]["missing_pool"] = 1
            continue
        for ln in f.open(encoding="utf-8"):
            d = json.loads(ln)
            rep[src.sid]["raw"] += 1
            t = d["text"]
            lo, hi = BOUNDS[src.label]
            n = nwords(t)
            if not t or n < lo or n > hi:
                rep[src.sid]["drop_length"] += 1; continue
            if any(" ".join(t.split()).startswith(x) for x in REJECTS):
                rep[src.sid]['drop_manual_review'] += 1; continue
            if "CANARY" in t or "\ufffd" in t or "\x00" in t:
                rep[src.sid]["drop_malformed"] += 1; continue
            if src.sid in STRICT and not native.gate_strict(src.label, t, src.sid):
                rep[src.sid]["drop_strict_label_gate"] += 1; continue
            if looks_sensitive(t, numeric=src.label not in NUMERIC_OK):
                rep[src.sid]["drop_sensitive_pattern"] += 1; continue
            if src.label not in (TRANS,) and not is_english_like(t) and src.sid not in ("flores200",):
                rep[src.sid]["drop_non_english"] += 1; continue
            rows.append({"sid": src.sid, "label": src.label, "role": src.role, "origin": src.origin, "text": t, "meta": d.get("meta", {})})
    rng.shuffle(rows)

    # conflicting labels: identical normalized text under >1 label
    by_norm = collections.defaultdict(set)
    for r in rows:
        by_norm[norm(r["text"])].add(r["label"])
    conflict = {k for k, v in by_norm.items() if len(v) > 1}
    rows2 = []
    for r in rows:
        if norm(r["text"]) in conflict:
            rep[r["sid"]]["drop_label_conflict"] += 1
        else:
            rows2.append(r)

    # template cap: at most 2 rows per 28-char normalised opening for free-form user-prompt sources
    pref, rows3 = collections.Counter(), []
    for r in rows2:
        if r["sid"] in STRICT and r["sid"] not in ("software_architecture_ajibawa",):
            k = (r["sid"], norm(r["text"])[:28])
            pref[k] += 1
            if pref[k] > 2:
                rep[r["sid"]]["drop_template_repeat"] += 1
                continue
        rows3.append(r)
    rows2 = rows3

    # exact + near duplicates, test rows win over train rows
    rows2.sort(key=lambda r: 0 if r["role"] == "test" else 1)
    lsh = MinHashLSH(threshold=0.8, num_perm=64)
    seen_exact, keep = set(), []
    for i, r in enumerate(rows2):
        k = norm(r["text"])
        if k in seen_exact:
            rep[r["sid"]]["drop_exact_dup"] += 1; continue
        sh = shingles(r["text"])
        mh = MinHash(num_perm=64)
        for s in sh:
            mh.update(s.encode("utf-8"))
        if nwords(r["text"]) >= 10 and lsh.query(mh):
            rep[r["sid"]]["drop_near_dup"] += 1; continue
        seen_exact.add(k)
        if nwords(r["text"]) >= 10:
            lsh.insert(str(i), mh)
        keep.append(r)
    rng.shuffle(keep)
    # cap the scoring pool: at most ~2.2x the quota per train source (2.5x per test source) -- keeps NVIDIA scoring tractable
    reg = {s.sid: s for s in REGISTRY()}
    cnt, capped = collections.Counter(), []
    for r in keep:
        s = reg[r["sid"]]
        cap = 450 if s.role == "train" else 220
        if cnt[r["sid"]] < cap:
            cnt[r["sid"]] += 1; capped.append(r)
        else:
            rep[r["sid"]]["not_scored_pool_cap"] += 1
    keep = capped
    for i, r in enumerate(keep):
        r["cid"] = f"C{i:05d}"
        rep[r["sid"]]["kept"] += 1
    with (HERE / "prepared_candidates.jsonl").open("w", encoding="utf-8") as f:
        for r in keep:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (HERE / "prep_report.json").write_text(json.dumps({k: dict(v) for k, v in rep.items()}, indent=1), encoding="utf-8")
    print("conflicting-label texts removed:", len(conflict), "| kept:", len(keep))
    for k, v in rep.items():
        print(f"{k:30s}", dict(v))


if __name__ == "__main__":
    main()
