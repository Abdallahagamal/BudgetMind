"""Round 6 sources: extra HARD prompts (High-complexity candidates) for Factual Q&A and Analytical/Logical Reasoning. Collection side only.
Every row is labelled type-blind afterwards (blind_new.py); the sources are chosen only because they are likely to contain hard prompts.
"""
from __future__ import annotations
import collections
import hf_client as H
from util import clean, nwords

FACT, ANAL = "Factual Q&A", "Analytical/Logical Reasoning"


def C(text, **meta):
    return {"text": clean(text), "meta": meta}


def musique_hard():
    """MuSiQue (answerable multi-hop questions, 2-4 hops). All 3- and 4-hop rows, plus a slice of the 2-hop rows."""
    out = []
    for off in range(0, 2417, 100):
        out += H.rows("fladhak/musique", "default", "validation", off, min(100, 2417 - off))
    keep, two = [], []
    for r in out:
        if str(r.get("answerable")).lower() != "true" or not (6 <= nwords(r["question"]) <= 60):
            continue
        hops = r["id"].split("__")[0][0]
        (two if hops == "2" else keep).append(C(r["question"], hops=hops))
    return keep + two[:120]


NUMERIC_FAMILIES = {"ages", "clock_angle", "calendar", "digit_count", "balance_scale", "knight_moves", "shortest_route"}
MATHD = "Mathematics & Quantitative"


def logic_puzzles():
    """Algorithmic logic puzzles (English, 9 families). At most 7 per family: the families are templates, so more would teach the template."""
    rows = H.sample_blocks("udgamlabs/logic-puzzles", "default", "train", 30, 77)
    by = collections.defaultdict(list)
    for r in rows:
        if 25 <= nwords(r["question"]) <= 260:
            by[r["family"]].append(C(r["question"], family=r["family"], **({"domain": MATHD} if r["family"] in NUMERIC_FAMILIES else {})))
    out = []
    for fam, v in by.items():
        out += v[:7]
    return out


def zebra_en():
    """English house-grid (zebra) puzzles: 4x5 grids are long and hard, 2x3 are short."""
    out = []
    for cfg, n in (("dataset_en_houses_4x5_5rh", 60), ("dataset_en_houses_2x3_5rh", 12)):
        got = []
        for sp in ("train", "val", "test"):
            try:
                got += H.rows("alexandrainst/multi-zebra-logic", cfg, sp, 0, 100)
            except Exception:
                pass
        for r in got[:n]:
            clues = r["clues"] if isinstance(r["clues"], list) else [str(r["clues"])]
            txt = clean(r["introduction"]) + "\n\nClues:\n" + "\n".join(clean(c) for c in clues) + "\n\n" + clean(r["question"])
            out.append(C(txt, grid=cfg.split("_")[-2]))
    return out


def high(Src):
    S = []
    add = lambda *a, **k: S.append(Src(*a, **k))
    add("musique_hard", FACT, "train", "real-curated", "fladhak/musique [validation; 3/4-hop + some 2-hop]", "CC BY 4.0",
        "HF dataset card license tag (re-upload of MuSiQue, original repo is CC BY 4.0)", musique_hard, 60)
    add("logic_puzzles", ANAL, "train", "real-curated", "udgamlabs/logic-puzzles [train, algorithmically generated puzzles]", "CC BY 4.0",
        "HF dataset card license tag", logic_puzzles, 50)
    add("zebra_en", ANAL, "train", "real-curated", "alexandrainst/multi-zebra-logic [English house grids]", "Apache-2.0", "HF dataset card license tag", zebra_en, 50)
    return S
