"""Human-readable descriptions for each label the classifiers can emit.

Every line is a condensed restatement of the definition in
``Sprint1/docs/Taxonomy_Labeling_Guidelines.md`` (TYPE §2.1, COMPLEXITY §2.2,
DOMAIN §2.3). Nothing here is invented, and nothing here influences a
prediction — these strings are presentation only.

Keys are the exact class strings the v3.3 models emit. A label with no entry
falls back to ``None`` rather than to a guess.
"""
from __future__ import annotations

DIMENSIONS = {
    "type": {
        "title": "Type",
        "question": "What kind of work is being asked for?",
        "routing": "Selects how the answer will be scored.",
    },
    "complexity": {
        "title": "Complexity",
        "question": "How hard is this to do well?",
        "routing": "Drives which model tier is eligible.",
    },
    "domain": {
        "title": "Domain",
        "question": "What subject does it belong to?",
        "routing": "Sets the context bucket for routing.",
    },
}

LABELS: dict[str, dict[str, str]] = {
    "type": {
        "Factual Q&A":
            "A single, self-contained request for one specific piece of information.",
        "Translation":
            "Converting text from one language into another.",
        "Summarization":
            "Condensing a supplied text into a shorter version.",
        "Coding & Debugging":
            "Writing, fixing, refactoring or reviewing code, queries or scripts.",
        "Mathematical Reasoning":
            "A problem whose core mechanism is arithmetic, algebra or quantitative computation.",
        "Analytical/Logical Reasoning":
            "Logic, judgement or multi-step inference with no numeric-computation core.",
        "Architecture & System Design":
            "Planning a system's high-level structure — components, trade-offs, non-functional requirements.",
        "Creative & Open-Ended Generation":
            "Original content where there is no single right answer and style is the point.",
    },
    "complexity": {
        "Low":
            "Single-step or near single-step. No specialist expertise, little ambiguity, "
            "and mistakes are easy to spot.",
        "Medium":
            "Several coordinated steps, or moderate domain knowledge. Well-specified but not trivial.",
        "High":
            "Deep expertise, unresolved trade-offs or high error cost. Multi-step planning is typical.",
    },
    "domain": {
        "Software Engineering & Technology":
            "Subject matter is code, systems, databases, DevOps, APIs or IT infrastructure.",
        "Mathematics & Quantitative":
            "Maths, statistics or numeric computation where the deliverable is a number or a derivation.",
        "Language & Communication":
            "The task is about language itself — translation, grammar, tone or style.",
        "General Knowledge/Cross-Domain":
            "Everyday knowledge, common-sense reasoning, or genuinely mixed subject matter.",
    },
}


def describe(dimension: str, label: str) -> str | None:
    """Return the taxonomy description for a label, or None if there isn't one."""
    return LABELS.get(dimension, {}).get(label)


def dimension_meta(dimension: str) -> dict[str, str]:
    return DIMENSIONS.get(dimension, {})
