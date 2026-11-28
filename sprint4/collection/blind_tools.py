"""Type-blind second pass over the FINAL dataset rows.

  python blind_tools.py show <train|test> <batch> [size]     # only the text is shown (no TYPE, DOMAIN, source or old label)
  python blind_tools.py add  <train|test> <batch> "<digits>" [size]
Rubric: COMPLEXITY_RUBRIC.md  (1-2 Low, 3-4 Medium, 5-6 High, 0 reject).
"""
import json, random, sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent


def order(role):
    rows = [json.loads(l) for l in (ROOT / "dataset" / f"{role}.jsonl").open(encoding="utf-8")]
    random.Random(f"blind-{role}").shuffle(rows)           # unrelated to TYPE / source order
    return rows


def main():
    cmd, role, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    size = int(sys.argv[5] if cmd == "add" and len(sys.argv) > 5 else (sys.argv[4] if cmd == "show" and len(sys.argv) > 4 else 150))
    rows = order(role)
    b = rows[(n - 1) * size: n * size]
    if cmd == "show":
        print(f"batch {n}: {len(b)} rows")
        for i, r in enumerate(b):
            t = r["text"].replace("\n", " ")
            w = len(t.split())
            print(f"{i}|{w}w|" + (t[:105] if w <= 24 else t[:85] + " ... " + t[-22:]))
    else:
        digits = "".join(sys.argv[4].split())
        assert len(digits) == len(b), f"expected {len(b)} digits, got {len(digits)}"
        p = HERE / f"blind_labels_{role}.json"
        lab = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        for r, d in zip(b, digits):
            lab[r["task_id"]] = int(d)
        p.write_text(json.dumps(lab), encoding="utf-8")
        print("stored", len(b), "total", len(lab))


if __name__ == "__main__":
    main()
