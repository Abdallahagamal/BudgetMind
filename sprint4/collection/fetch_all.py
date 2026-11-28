"""Fetch candidate pools for every registered source into raw_pool/<sid>.jsonl (cached, resumable)."""
import json, sys, time, concurrent.futures as cf
from pathlib import Path
from sources import REGISTRY

POOL = Path(__file__).parent / "raw_pool"

def run(src):
    out = POOL / f"{src.sid}.jsonl"
    if out.exists() and out.stat().st_size > 0:
        return src.sid, "cached", sum(1 for _ in out.open(encoding="utf-8"))
    t = time.time()
    try:
        rows = src.fetch()
    except Exception as e:
        return src.sid, f"ERROR {str(e)[:120]}", 0
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return src.sid, f"ok {time.time()-t:.0f}s", len(rows)

if __name__ == "__main__":
    only = set(sys.argv[1:])
    srcs = [s for s in REGISTRY() if not only or s.sid in only]
    with cf.ThreadPoolExecutor(1) as ex:
        for sid, status, n in ex.map(run, srcs):
            print(f"{sid:32s} {status:28s} {n}", flush=True)
