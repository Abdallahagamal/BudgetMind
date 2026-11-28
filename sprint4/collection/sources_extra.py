"""Second-round sources (round 2): rows that add Medium/High difficulty to Factual/Translation/Summarization/Analytical
and Mathematics-domain rows for the non-Math TYPEs. Collection side only.
"""
from __future__ import annotations
import re

import hf_client as H
import wrappers as W
from util import clean, nwords, rng_for

FACT, TRANS, SUMM, CODE, MATH, ANAL, ARCH, CREA = (
    "Factual Q&A", "Translation", "Summarization", "Coding & Debugging",
    "Mathematical Reasoning", "Analytical/Logical Reasoning", "Architecture & System Design",
    "Creative & Open-Ended Generation")
MATHD = "Mathematics & Quantitative"

_CACHE: dict = {}


def C(text, **meta):
    return {"text": clean(text), "meta": meta}


# ---------------------------------------------------------------- StackMathQA (math concept questions) --------------
_COMPUTE = re.compile(r"\b(find|compute|evaluate|calculate|solve|simplify|prove|show that|show with|determine|integrate|differentiate|expand|how many ways|limit of|"
                      r"minimi[sz]e|maximi[sz]e)\b|\\int|\\sum|\\lim", re.I)
_FACT = re.compile(r"^(what (is|are|does|do|was|were)|which|who|when|is there (a|an) (name|term|word|notation|standard)|what's the (name|term|definition))\b", re.I)
_ANAL = re.compile(r"^(why|is it true|how come|what is the intuition|what's the intuition|intuition|is it possible|does .{0,70}(imply|hold)|"
                   r"can (someone|anyone) explain|what is the difference|what's the difference|difference between|are there (any )?(cases|examples))\b", re.I)


def _stackmath():
    if "sm" not in _CACHE:
        rows = H.sample_blocks("math-ai/StackMathQA", "stackmathqa100k", "train", 170, 101)
        out = []
        for r in rows:
            q = clean(r["Q"])
            first = re.split(r"(?<=\?)\s|\n", q, maxsplit=1)[0].strip()
            if not (6 <= nwords(first) <= 45) or _COMPUTE.search(first) or first.count("$") > 8:
                continue
            out.append(first)
        _CACHE["sm"] = out
    return _CACHE["sm"]


def stackmath_factual():
    return [C(t, domain=MATHD, kind="concept-fact") for t in _stackmath() if _FACT.search(t)]


def stackmath_analytical():
    return [C(t, domain=MATHD, kind="concept-why") for t in _stackmath() if _ANAL.search(t)]


# ---------------------------------------------------------------- multi-hop factual (harder than single lookups) -------
def hotpot():
    rows = H.sample_blocks("hotpotqa/hotpot_qa", "distractor", "train", 12, 111)
    return [C(r["question"], level=r["level"], qtype=r["type"]) for r in rows if 8 <= nwords(r["question"]) <= 60]


def frames():
    out = []
    for off in range(0, 824, 100):
        out += H.rows("google/frames-benchmark", "default", "test", off, min(100, 824 - off))
    return [C(r["Prompt"]) for r in out if 10 <= nwords(r["Prompt"]) <= 120]


# ---------------------------------------------------------------- summarization of technical text ---------------------
def arxiv_math():
    rows = H.sample_blocks("gfissore/arxiv-abstracts-2021", "default", "train", 90, 121)
    out = []
    for i, r in enumerate(rows):
        cats = r.get("categories") or []
        if not any(c.startswith(("math.", "stat.", "math-ph")) for c in cats):
            continue
        a = clean(r["abstract"].replace("\n", " "))
        if 90 <= nwords(a) <= 300:
            out.append(C(W.apply(W.SUMMARIZE, rng_for("ax" + str(i)), text=a), domain=MATHD, arxiv=cats[0]))
    return out


def pubmedqa_summ():
    rows = H.rows("qiaojin/PubMedQA", "pqa_labeled", "train", 0, 100) + H.rows("qiaojin/PubMedQA", "pqa_labeled", "train", 100, 100) + \
        H.rows("qiaojin/PubMedQA", "pqa_labeled", "train", 200, 100) + H.rows("qiaojin/PubMedQA", "pqa_labeled", "train", 300, 100) + \
        H.rows("qiaojin/PubMedQA", "pqa_labeled", "train", 400, 100)
    out = []
    for i, r in enumerate(rows):
        a = clean(" ".join(r["context"]["contexts"]))
        if 110 <= nwords(a) <= 300:
            out.append(C(W.apply(W.SUMMARIZE, rng_for("pm" + str(i)), text=a)))
    return out


# ---------------------------------------------------------------- deductive reasoning with an objective depth ---------
def ruletaker():
    rows = H.sample_blocks("tasksource/ruletaker", "default", "train", 24, 131)
    out = []
    for i, r in enumerate(rows):
        ctx, q = clean(r["context"]), clean(r["question"])
        if not (25 <= nwords(ctx) <= 170):
            continue
        txt = W.apply(W.LOGIC, rng_for("rt" + str(i)), text=ctx, q=q)
        out.append(C(txt, depth=r["config"]))
    return out


def mmlu_logic_stats():
    out = []
    for s in ("formal_logic", "econometrics", "high_school_statistics"):
        n = {"formal_logic": 126, "econometrics": 114, "high_school_statistics": 216}[s]
        for off in range(0, n, 100):
            for r in H.rows("cais/mmlu", s, "test", off, min(100, n - off)):
                from util import mcq
                if nwords(r["question"]) <= 160:
                    out.append(C(mcq(r["question"], r["choices"]), subject=s, domain=MATHD))
    return out


def extra(Src):
    S = []
    add = lambda *a, **k: S.append(Src(*a, **k))
    add("stackmath_factual", FACT, "train", "real-native", "math-ai/StackMathQA [stackmathqa100k, question titles]", "CC BY 4.0", "HF dataset card license tag", stackmath_factual, 60)
    add("stackmath_analytical", ANAL, "train", "real-native", "math-ai/StackMathQA [stackmathqa100k, question titles]", "CC BY 4.0", "HF dataset card license tag", stackmath_analytical, 60)
    add("hotpotqa", FACT, "train", "real-curated", "hotpotqa/hotpot_qa [distractor]", "CC BY-SA 4.0", "HF dataset card license tag", hotpot, 60)
    add("frames", FACT, "train", "real-curated", "google/frames-benchmark", "Apache-2.0", "HF dataset card license tag", frames, 40)
    add("arxiv_math_abstracts", SUMM, "train", "real-wrapped", "gfissore/arxiv-abstracts-2021 [math.*, stat.*]", "CC0-1.0", "HF dataset card license tag", arxiv_math, 70)
    add("pubmedqa_abstracts", SUMM, "train", "real-wrapped", "qiaojin/PubMedQA [pqa_labeled contexts]", "MIT", "HF dataset card license tag", pubmedqa_summ, 50)
    add("ruletaker", ANAL, "train", "real-wrapped", "tasksource/ruletaker", "Apache-2.0", "HF dataset card license tag", ruletaker, 50)
    add("mmlu_logic_stats", ANAL, "train", "real-curated", "cais/mmlu [formal_logic, econometrics, high_school_statistics]", "MIT", "HF dataset card license tag", mmlu_logic_stats, 60)
    return S
