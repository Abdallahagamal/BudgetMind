"""Round 2 final build: turn the integer-programming plan into dataset files.

Inputs : read_set_train.jsonl + labels_all_train.json + plan_train.json   (training)
         read_set_test.jsonl  + labels_test.json                         (reserved-source test)
Outputs: ../dataset/{train,test}.jsonl      schema: task_id, text, type, complexity_score, complexity, domain
         ../audit_private/provenance_{train,test}.{jsonl,csv}   (audit only; never read by training code)
"""
from __future__ import annotations
import collections, csv, json, random
from pathlib import Path

from sources import REGISTRY

HERE = Path(__file__).parent
ROOT = HERE.parent
SEED = 20261201
N_TEST_PER_TYPE = 36
BANDS = ["Low", "Medium", "High"]


def band(d):
    return "Low" if d <= 2 else ("Medium" if d <= 4 else "High")


def main():
    rng = random.Random(SEED)
    reg = {s.sid: s for s in REGISTRY()}
    auto_tr = json.loads((HERE / "auto_labels_train.json").read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in (HERE / "read_set_train.jsonl").open(encoding="utf-8")]
    lab = json.loads((HERE / "labels_all_train.json").read_text(encoding="utf-8"))
    plan = json.loads((HERE / "plan_train.json").read_text(encoding="utf-8"))
    pool = collections.defaultdict(list)
    for r in rows:
        d = lab.get(r["rid"])
        if d:
            r["digit"], r["method"] = d, ("auto-from-source-difficulty" if r["rid"] in auto_tr else "read-by-assistant")
            pool[(r["sid"], r["label"], r["domain"], band(d))].append(r)
    train = []
    for sid, t, dom, b, n in plan:
        cell = pool[(sid, t, dom, b)]
        rng.shuffle(cell)
        assert len(cell) >= n, (sid, t, dom, b, len(cell), n)
        train += cell[:n]

    test_rows = [json.loads(l) for l in (HERE / "read_set_test.jsonl").open(encoding="utf-8")]
    tlab = json.loads((HERE / "labels_test.json").read_text(encoding="utf-8"))
    by_type = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in test_rows:
        d = tlab[r["rid"]]
        if d:
            r["digit"], r["method"] = d, "read-by-assistant"
            by_type[r["label"]][band(d)].append(r)
    test = []
    for t, bm in by_type.items():
        for v in bm.values():
            rng.shuffle(v)
        pick = []
        while len(pick) < N_TEST_PER_TYPE and any(bm.values()):
            for b in sorted(bm, key=lambda x: len(bm[x]))[::1]:      # take from the band with the fewest remaining rows first
                if bm[b] and len(pick) < N_TEST_PER_TYPE:
                    pick.append(bm[b].pop())
        test += pick

    out, aud = ROOT / "dataset", ROOT / "audit_private"
    out.mkdir(exist_ok=True); aud.mkdir(exist_ok=True)
    (out / "train_nvidia_aux.jsonl").unlink(missing_ok=True)
    for name, data, prefix in (("train", train, "S4T"), ("test", test, "S4X")):
        random.Random(f"{SEED}-{name}").shuffle(data)
        with (out / f"{name}.jsonl").open("w", encoding="utf-8") as f, \
             (aud / f"provenance_{name}.jsonl").open("w", encoding="utf-8") as g, \
             (aud / f"provenance_{name}.csv").open("w", encoding="utf-8-sig", newline="") as h:
            w = csv.writer(h)
            w.writerow(["task_id", "text", "type", "complexity_score", "complexity", "domain", "source", "source_dataset", "license",
                        "origin", "synthetic", "subset_detail", "complexity_rubric_digit", "complexity_label_method", "nvidia_hint_score"])
            for i, r in enumerate(data, 1):
                s = reg[r["sid"]]
                score = round(r["digit"] / 6, 2)
                row = {"task_id": f"{prefix}-{i:05d}", "text": r["text"], "type": r["label"], "complexity_score": score,
                       "complexity": band(r["digit"]), "domain": r["domain"]}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                detail = json.dumps(r.get("meta", {}), ensure_ascii=False)
                hint = round(r.get("complexity_score", 0.0), 4) if "complexity_score" in r else ""
                g.write(json.dumps(dict(row, source=r["sid"], source_dataset=s.hf, license=s.license, origin=s.origin,
                                        synthetic=s.origin == "synthetic-origin", subset_detail=detail, complexity_rubric_digit=r["digit"],
                                        complexity_label_method=r["method"], nvidia_hint_score=hint), ensure_ascii=False) + "\n")
                w.writerow([row["task_id"], row["text"], row["type"], score, row["complexity"], row["domain"], r["sid"], s.hf, s.license,
                            s.origin, s.origin == "synthetic-origin", detail, r["digit"], r["method"], hint])
    print("train", len(train), "test", len(test))
    for nm, d in (("train", train), ("test", test)):
        print(nm, "type", dict(collections.Counter(r["label"] for r in d)))
        print(nm, "band", dict(collections.Counter(band(r["digit"]) for r in d)), "domain", dict(collections.Counter(r["domain"] for r in d)))


if __name__ == "__main__":
    main()
