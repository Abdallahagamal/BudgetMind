"""Third look at the rows where the type-blind pass and the first pass fall in different bands.
Only the text and the two digits are shown (no TYPE, DOMAIN or source).
  python adjudicate.py show <train|test> <chunk> [size=130]
  python adjudicate.py add  <train|test> <chunk> "<digits>" [size=130]
Final digits are stored in adjudicated_<role>.json keyed by task_id.
"""
import json, sys
from pathlib import Path
HERE = Path(__file__).parent; ROOT = HERE.parent
band = lambda d: "L" if d <= 2 else ("M" if d <= 4 else "H")


def disputed(role):
    prov = [json.loads(l) for l in (ROOT / "audit_private" / f"provenance_{role}.jsonl").open(encoding="utf-8")]
    text = {json.loads(l)["task_id"]: json.loads(l)["text"] for l in (ROOT / "dataset" / f"{role}.jsonl").open(encoding="utf-8")}
    blind = json.loads((HERE / f"blind_labels_{role}.json").read_text(encoding="utf-8"))
    out = [(p["task_id"], p["complexity_rubric_digit"], blind[p["task_id"]], text[p["task_id"]]) for p in prov
           if band(p["complexity_rubric_digit"]) != band(blind[p["task_id"]])]
    return out


def main():
    cmd, role, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    size = int(sys.argv[5]) if cmd == "add" and len(sys.argv) > 5 else (int(sys.argv[4]) if cmd == "show" and len(sys.argv) > 4 else 130)
    rows = disputed(role)
    b = rows[(n - 1) * size: n * size]
    if cmd == "show":
        print(f"chunk {n}: {len(b)} of {len(rows)} disputed rows")
        for i, (tid, o, bl, t) in enumerate(b):
            t = t.replace("\n", " ")
            w = len(t.split())
            s = t if len(t) <= 260 else t[:200] + " ... " + t[-60:]
            print(f"{i}|{o}>{bl}|{w}w|{s}")
    else:
        digits = "".join(sys.argv[4].split())
        assert len(digits) == len(b), f"expected {len(b)} digits, got {len(digits)}"
        p = HERE / f"adjudicated_{role}.json"
        lab = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        for (tid, *_), d in zip(b, digits):
            lab[tid] = int(d)
        p.write_text(json.dumps(lab), encoding="utf-8")
        print("stored", len(b), "total", len(lab), "of", len(rows))


if __name__ == "__main__":
    main()
