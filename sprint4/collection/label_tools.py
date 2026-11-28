"""Helpers for the reading-based complexity labelling.

  python label_tools.py show <role> <batch_no> [size]      # print rows to read (rid, words, preview)
  python label_tools.py add  <role> <batch_no> <digits> [size]   # store one digit per row of that batch

Rubric (taxonomy v2.1, section 2.2), one digit per prompt:
  1 Low    trivial: one step, no expertise
  2 Low    simple but not trivial (still one or two steps, general knowledge)
  3 Medium several coordinated steps OR moderate domain knowledge, well specified
  4 Medium harder end of Medium (3-4 steps, real expertise, a few constraints)
  5 High   deep/specialised expertise, real trade-offs or many interacting constraints
  6 High   hardest end of High (multi-stage planning, very specialised, heavy constraints)
  0 REJECT not a clean example of its TYPE, ambiguous multi-task, broken text or off-topic
Labels: 1-2 Low, 3-4 Medium, 5-6 High. complexity_score = digit / 6 (rounded to 2 decimals).
Specialised single-step lookup -> at least 3 (guideline 2.2.4); unresolved ambiguity -> at least 3; high error cost -> 5.
"""
from __future__ import annotations
import json, sys
from pathlib import Path

HERE = Path(__file__).parent
SIZE = 120


def load(role):
    auto = json.loads((HERE / f"auto_labels_{role}.json").read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in (HERE / f"read_set_{role}.jsonl").open(encoding="utf-8")]
    lp = HERE / f"labels_{role}.json"
    done = json.loads(lp.read_text(encoding="utf-8")) if lp.exists() else {}
    todo = [r for r in rows if r["rid"] not in auto and r["rid"] not in done]
    return rows, todo


def batch(todo, n, size):
    return todo[(n - 1) * size: n * size]


ABBR = {"Factual Q&A": "FAC", "Translation": "TRA", "Summarization": "SUM", "Coding & Debugging": "COD", "Mathematical Reasoning": "MAT",
        "Analytical/Logical Reasoning": "ANA", "Architecture & System Design": "ARC", "Creative & Open-Ended Generation": "CRE"}


def main():
    cmd, role, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    size = int(sys.argv[5] if cmd == "add" and len(sys.argv) > 5 else (sys.argv[4] if cmd == "show" and len(sys.argv) > 4 else SIZE))
    rows, todo = load(role)
    b = batch(todo, n, size)
    if cmd == "show":
        print(f"batch {n}: {len(b)} rows (of {len(todo)} to read; batches of {size})")
        for i, r in enumerate(b):
            t = r["text"].replace("\n", " ")
            w = len(r["text"].split())
            prev = t[:100] if w <= 28 else t[:85] + " ... " + t[-22:]
            print(f"{i}|{ABBR[r['label']]}|{w}w|{prev}")
    else:
        digits = "".join(sys.argv[4].split())
        assert len(digits) == len(b), f"expected {len(b)} digits, got {len(digits)}"
        path = HERE / f"labels_{role}.json"
        lab = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        for r, d in zip(b, digits):
            lab[r["rid"]] = int(d)
        path.write_text(json.dumps(lab), encoding="utf-8")
        print(f"stored {len(b)} labels; total {len(lab)}")


if __name__ == "__main__":
    main()
