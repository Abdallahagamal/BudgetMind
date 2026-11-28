"""Stage 2: NVIDIA-score every prepared candidate (cached by text hash) -> scored_candidates.jsonl."""
import hashlib, json
from pathlib import Path
import score_complexity as S

HERE = Path(__file__).parent
CACHE = HERE / "score_cache.jsonl"
h = lambda t: hashlib.sha1(t.encode("utf-8")).hexdigest()

rows = [json.loads(l) for l in (HERE / "prepared_candidates.jsonl").open(encoding="utf-8")]
cache = {}
if CACHE.exists():
    for l in CACHE.open(encoding="utf-8"):
        d = json.loads(l)
        cache[d["h"]] = d["nv"]
todo = sorted({r["text"] for r in rows if h(r["text"]) not in cache})
print(f"{len(rows)} candidates, {len(cache)} cached, {len(todo)} to score", flush=True)
if todo:
    out = S.score_texts(todo)
    with CACHE.open("a", encoding="utf-8") as f:
        for t, o in zip(todo, out):
            cache[h(t)] = o
            f.write(json.dumps({"h": h(t), "nv": o}) + "\n")
with (HERE / "scored_candidates.jsonl").open("w", encoding="utf-8") as f:
    for r in rows:
        o = cache[h(r["text"])]
        r.update({"nv_" + k: v for k, v in o.items()})
        r["complexity_score"] = S.budgetmind_score(o)
        r["nv_prompt_complexity_score"] = S.nvidia_score(o)
        r["nvidia_truncated"] = o["n_tokens"] >= 512
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("scored_candidates.jsonl written", len(rows))
