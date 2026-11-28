"""Copy the NVIDIA dimensions of the dataset texts from collection/score_cache.jsonl into embeddings/nvidia_dims_cache.jsonl (used by training/complexity_v2.py).
Not needed if the cache is missing: complexity_v2.py then scores the texts with the NVIDIA model itself."""
import hashlib, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
KEYS = ["reasoning", "constraint_ct", "domain_knowledge", "contextual_knowledge", "creativity_scope", "number_of_few_shots", "n_tokens"]
want = set()
for f in ("dataset/train.jsonl", "dataset/test.jsonl"):
    for l in (ROOT / f).open(encoding="utf-8"):
        want.add(hashlib.sha1(json.loads(l)["text"].encode("utf-8")).hexdigest())
n = 0
(ROOT / "embeddings").mkdir(exist_ok=True)
with (ROOT / "embeddings" / "nvidia_dims_cache.jsonl").open("w", encoding="utf-8") as o:
    for l in (ROOT / "collection" / "score_cache.jsonl").open(encoding="utf-8"):
        d = json.loads(l)
        if d["h"] in want:
            o.write(json.dumps({"h": d["h"], "nv": {k: d["nv"].get(k, 0.0) for k in KEYS}}) + "\n")
            n += 1
print("seeded", n, "of", len(want))
