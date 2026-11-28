"""DOMAIN assignment (taxonomy 2.3), rule-based, shared by candidate selection and the final build."""
from __future__ import annotations
import re

CODE, ARCH, MATH, TRANS, CREA = ("Coding & Debugging", "Architecture & System Design", "Mathematical Reasoning", "Translation",
                                 "Creative & Open-Ended Generation")
SW, MD, LG, GK = "Software Engineering & Technology", "Mathematics & Quantitative", "Language & Communication", "General Knowledge/Cross-Domain"

SW_KW = re.compile(r"\b(software|api|database|sql|server|cloud|kubernetes|docker|microservices?|algorithms?|programming|python|javascript|java|"
                   r"compiler|network(ing)?|cybersecurity|encryption|machine learning|neural networks?|deep learning|operating system|linux|git|backend|frontend|"
                   r"software engineering|computer science|data structures?)\b", re.I)
BRAINSTORM = re.compile(r"\b(brainstorm|ideas?|names?|titles?|suggest|come up with|slogans?|taglines?)\b", re.I)
ARTIFACT = re.compile(r"\b(story|poem|poetry|song|lyrics|haiku|limerick|sonnet|monologue|dialogue|joke|riddle|speech|essay|letter|blog|script|scene|rhyme|caption)\b", re.I)
BBH_LANG = {"snarks", "hyperbaton", "ruin_names", "salient_translation_error_detection", "disambiguation_qa"}
MMLU_TECH = {"high_school_computer_science", "computer_security", "machine_learning"}
MMLU_MATH = {"formal_logic", "econometrics", "high_school_statistics"}


def domain_of(r: dict) -> str:
    L, sid, m, t = r["label"], r["sid"], r.get("meta", {}) or {}, r["text"]
    if m.get("domain") in (SW, MD, LG, GK):
        return m["domain"]
    if L in (CODE, ARCH):
        return SW
    if L == MATH:
        return MD
    if L == TRANS:
        return LG
    if L == CREA:
        if m.get("category") == "brainstorming":
            return GK
        if m.get("category") == "creative_writing" or sid == "writingprompts":
            return LG
        if ARTIFACT.search(t[:300]):
            return LG
        return GK if BRAINSTORM.search(t[:300]) else LG
    if sid == "ruletaker" or sid == "arxiv_math_abstracts" or sid.startswith("stackmath"):
        return MD
    if sid == "bbh" and m.get("task") in BBH_LANG:
        return LG
    if sid in ("mmlu", "mmlu_logic_stats") and m.get("subject") in MMLU_MATH:
        return MD
    if sid in ("mmlu", "mmlu_logic_stats") and m.get("subject") in MMLU_TECH:
        return SW
    if len(SW_KW.findall(t)) >= 2:
        return SW
    return GK
