"""Score every dataset text that is not in score_cache.jsonl yet with the NVIDIA classifier and append it (used for the rows added in round 6)."""
import hashlib, json
from pathlib import Path
import score_complexity as S
HERE = Path(__file__).parent
CACHE = HERE / "score_cache.jsonl"
h = lambda t: hashlib.sha1(t.encode("utf-8")).hexdigest()
have = set()
for l in CACHE.open(encoding="utf-8"):
    have.add(json.loads(l)["h"])
texts = []
for f in ("dataset/train.jsonl", "dataset/test.jsonl"):
    for l in (HERE.parent / f).open(encoding="utf-8"):
        t = json.loads(l)["text"]
        if h(t) not in have:
            texts.append(t)
texts = sorted(set(texts))
print("missing", len(texts), flush=True)
if texts:
    out = S.score_texts(texts)
    with CACHE.open("a", encoding="utf-8") as f:
        for t, o in zip(texts, out):
            f.write(json.dumps({"h": h(t), "nv": o}) + "\n")
print("done")
