"""Keyword/regex gates that decide whether a *real user prompt* (WildChat, OASST1, Aya, HelpSteer2,
Stack Exchange ...) is a clean example of one TYPE label.

The gates only decide candidacy. Every gated source is additionally eyeballed (see reports/)
and gated rows are rejected when they are ambiguous, multi-task, code-embedded or non-self-contained.
"""
from __future__ import annotations
import re
from util import nwords

I = re.I
CODEISH = re.compile(r"translate\s*\(|translate[XYZ3]|keyframes|<\/?\w+[^>]*>|\bdef \w+\(|\bfunction\s*\(|[{};]\s*$|^\s*(import|from|#include)\b", re.M)

TRANSLATION_RX = re.compile(r"\b(translat(e|ed|ing|ion)|how (do|would|can) (you|i) say)\b", I)
TRANSLATION_EXPLAIN = re.compile(r"\b(explain|why|grammar|difference|nuance|meaning of|what does)\b", I)

SUMMARY_RX = re.compile(r"\b(summari[sz]e|summary|tl;?dr|sum up|condense|recap)\b", I)

CODING_RX = re.compile(
    r"\b(write|create|implement|generate|fix|debug|refactor|convert|complete)\b.{0,60}\b("
    r"function|code|script|program|class|method|query|regex|algorithm|python|javascript|typescript|java|c\+\+|c#|rust|golang|bash|sql|html|css|php|react)\b", I | re.S)

MATH_RX = re.compile(r"\b(solve|calculate|compute|evaluate|simplify|integrate|differentiate|derivative|integral|equation|how many|probability|what is \d)", I)

ARCH_RX = re.compile(
    r"\b(system design|architecture|architect|scalab\w+|microservices?|monolith\w*|high[- ]level design|distributed system|"
    r"design (a|an|the) (system|platform|backend|service|pipeline|infrastructure|database schema|api))\b", I)
ARCH_CODE = re.compile(r"\b(write|implement|code|script|function|class|snippet)\b", I)

CREATIVE_RX = re.compile(
    r"\b(write|compose|create|generate|draft|make)\b.{0,50}\b(story|short story|poem|poetry|song|lyrics|haiku|limerick|sonnet|"
    r"monologue|dialogue|slogan|tagline|joke|riddle|fairy tale|screenplay|scene|speech|blog post|essay|letter)\b|\bbrainstorm\b|"
    r"\b(give|suggest|come up with|think of)\b.{0,30}\b(names?|ideas?|titles?|slogans?)\b", I | re.S)


def gate(label: str, msg: str) -> bool:
    h = msg[:220]
    n = nwords(msg)
    if label == "Translation":
        return bool(TRANSLATION_RX.search(h)) and not CODEISH.search(msg) and not TRANSLATION_EXPLAIN.search(msg) and 5 <= n <= 220
    if label == "Summarization":
        return bool(SUMMARY_RX.search(h)) and 60 <= n <= 330 and not CODEISH.search(msg)
    if label == "Coding & Debugging":
        return bool(CODING_RX.search(h)) and 6 <= n <= 220
    if label == "Mathematical Reasoning":
        return bool(MATH_RX.search(msg)) and re.search(r"\d", msg) is not None and 6 <= n <= 120 and not CODING_RX.search(h) and not CODEISH.search(msg)
    if label == "Architecture & System Design":
        return bool(ARCH_RX.search(h)) and not ARCH_CODE.search(h) and 8 <= n <= 260
    if label == "Creative & Open-Ended Generation":
        return bool(CREATIVE_RX.search(h)) and 6 <= n <= 200 and not CODEISH.search(msg)
    return False


# search keywords used to pull candidates from full-text-searchable native sources
QUERIES = {
    "Translation": ["translate", "translation", "how do you say"],
    "Summarization": ["summarize", "summary of the following", "tl;dr"],
    "Coding & Debugging": ["write a python function", "write a function", "fix this code", "write a script", "sql query", "javascript function"],
    "Mathematical Reasoning": ["solve", "calculate", "how many", "equation"],
    "Architecture & System Design": ["system design", "software architecture", "microservices", "scalable architecture", "design a system", "high level design",
                                     "design a database schema for", "system architecture for", "monolith vs microservices", "distributed system design", "event driven architecture", "scalable backend"],
    "Creative & Open-Ended Generation": ["write a story", "write a poem", "write a song", "brainstorm", "write a haiku", "write a short story"],
}


# ---------------------------------------------------------------------------------------------
# Stricter second gate (applied at prep time to every real-user-prompt source and to the
# LLM-generated architecture set): the first gate is deliberately wide to find candidates,
# this one removes noun-sense matches ("statistical machine translation differ...",
# "Gothic architecture", "model architecture") so that a row only keeps a label when the
# primary deliverable really is that task.
# ---------------------------------------------------------------------------------------------
_LANGS = (r"(english|french|spanish|german|italian|portuguese|russian|chinese|mandarin|cantonese|japanese|korean|arabic|hindi|urdu|bengali|"
          r"turkish|dutch|polish|swedish|norwegian|danish|finnish|greek|hebrew|persian|farsi|thai|vietnamese|indonesian|malay|latin|ukrainian|"
          r"czech|romanian|hungarian|tagalog|filipino|swahili|hausa|yoruba|igbo|amharic|punjabi|tamil|telugu|marathi|gujarati|nepali|"
          r"afrikaans|catalan|croatian|serbian|bulgarian|slovak|slovenian|lithuanian|latvian|estonian|icelandic|irish|welsh|esperanto|"
          r"egyptian arabic|modern english|old english|simple english|emoji|morse|binary|pig latin)")
_T_VERB = re.compile(r"\btranslate\b", I)
_T_LANG = re.compile(r"\b(to|into|in|from|towards)\s+(the\s+)?" + _LANGS + r"\b|\b" + _LANGS + r"\s+(translation|version)\b", I)
_T_SAY = re.compile(r"\bhow (do|would|can|could) (you|i|we) say\b.{0,160}\b(in|into)\s+" + _LANGS + r"\b", I | re.S)
_S_STRICT = re.compile(r"\b(summari[sz]e|tl;?dr|sum (this|it|that) up|condense|give (me )?(a |an )?(short |brief |quick |concise |one-sentence )?summary|write (a |an )?(short |brief |concise )?summary)\b", I)
_S_NOT = re.compile(r"\b(case summary|summary of (my|your|our) )|\bwrite (the |a )?(case|executive|professional|resume|cv)\b", I)
_ARCH_S = re.compile(
    r"\b(system design|software architecture|solution architecture|enterprise architecture|microservices?|monolith(ic)?|high[- ]level design|"
    r"distributed (system|architecture|database)|event[- ]driven|service[- ]oriented|soa\b|layered architecture|hexagonal architecture|clean architecture|"
    r"scalable (system|architecture|backend|back-end|application|platform|web ?app|website|service|infrastructure|database)|"
    r"design (a|an|the) .{0,70}(system|platform|backend|back-end|architecture|infrastructure|pipeline|schema|api|service)|"
    r"architecture (for|of) (a|an|the|my) .{0,60}(app|application|platform|system|service|backend|website|project|software)|"
    r"which architecture|architectural (pattern|style|decision)|cloud architecture|aws architecture|domain[- ]driven design|cqrs|api gateway|load balanc|message queue)\b", I | re.S)
_ARCH_NOT = re.compile(r"\b(neural|cnn|yolo|transformer|gpu|cpu|chip|voodoo|die[- ]shrunk|gothic|cathedral|building|house|huts?|interior|landscape|artwork|print|seo|"
                       r"museum|bioenergy|model architecture|llm|open assistant|installer|driver|wix)\b", I)
_ARCH_INTENT = re.compile(r"\b(design|how (should|would|do|can) (i|we|you) (structure|architect|organi[sz]e|design|build|scale)|which (architecture|approach|pattern|database|style)|"
                          r"propose|recommend|trade-?offs?|compare|monolith|should (i|we) (use|split|build|create|choose)|best (architecture|approach|way to (structure|design|scale))|"
                          r"outline an? (architecture|design)|plan (the|an?) architecture|decide between|versus|vs\.?)\b", I)
_MATH_S = re.compile(r"^(please\s+|can you\s+|could you\s+|hi,?\s+|hello,?\s+)?(solve|calculate|compute|evaluate|simplify|find|what is|what's|how many|determine|factor|expand|differentiate|integrate)\b", I)
_CREA_VERB = re.compile(r"^(please\s+|can you\s+|could you\s+|would you\s+|hey,?\s+|hi,?\s+|hello,?\s+)?(write|compose|create|generate|draft|make|tell me|give me|brainstorm|come up with|suggest|i need|i want)\b", I)
_CREA_NOT = re.compile(r"\b(identify|find (the )?(title|name)|help me (find|identify|remember)|what('s| is) the (name|title)|rewrite|translate|summari[sz]e|fix|debug)\b", I)


def gate_strict(label: str, msg: str, sid: str = "") -> bool:
    h = msg[:160]
    if label == "Translation":
        return bool(_T_VERB.search(msg[:150]) and _T_LANG.search(msg[:400]) or _T_SAY.search(msg[:300])) and not re.search(r"\btranslation\b.{0,40}\b(differ|theory|work|compare|better)\b", msg, I)
    if label == "Summarization":
        return bool(_S_STRICT.search(msg[:90])) and not _S_NOT.search(msg[:160])
    if label == "Mathematical Reasoning":
        return bool(_MATH_S.search(msg.strip())) and nwords(msg) <= 90 and re.search(r"\d", msg) is not None
    if label == "Architecture & System Design":
        if _ARCH_NOT.search(msg[:500]):
            return False
        if not _ARCH_S.search(msg[:700]):
            return False
        return sid != "software_architecture_ajibawa" or bool(_ARCH_INTENT.search(msg))
    if label == "Creative & Open-Ended Generation":
        return bool(_CREA_VERB.search(h.strip())) and not _CREA_NOT.search(msg[:200]) and bool(CREATIVE_RX.search(msg[:200]))
    if label == "Coding & Debugging":
        return not re.search(r"\b(story|poem|essay|song|lyrics)\b", msg[:120], I)
    return True


# --- tuned after reading dropped/kept samples: "building", "print", "house", "driver" are ordinary software words ---
_ARCH_NOT = re.compile(r"\b(neural|cnn|yolo|gpu|cpu|chip|voodoo|die[- ]shrunk|gothic|cathedral|interior|landscape|artwork|seo|museum|bioenergy|"
                       r"model architecture|open assistant|installer|wix|(building|house|home) (design|plan|construction|architecture))\b", I)
_ARCH_INTENT = re.compile(r"\b(design|structure|architect\w*|approach|best (way|practice|practices)|should (i|we)|which|recommend\w*|trade-?offs?|"
                          r"how (should|would|do|can|to) (i|we|you)?|propose|compare|versus|vs\.?|decide|choose|plan)\b", I)
_ARCH_INTENT_SRC = {"stackexchange_arch", "software_architecture_ajibawa", "wildchat_arch", "helpsteer_arch", "oasst_arch"}


def gate_strict_arch(msg: str, sid: str) -> bool:
    if _ARCH_NOT.search(msg[:500]) or not _ARCH_S.search(msg[:700]):
        return False
    return (sid not in _ARCH_INTENT_SRC) or bool(_ARCH_INTENT.search(msg))


_gate_strict_v1 = gate_strict


def gate_strict(label: str, msg: str, sid: str = "") -> bool:   # noqa: F811
    if label == "Architecture & System Design":
        return gate_strict_arch(msg, sid)
    return _gate_strict_v1(label, msg, sid)

_ARCH_GENERIC = re.compile(r"\b(architectur\w*|n-?tier|three[- ]tier|\d[- ]?(tier|layer)(ed)?|tech(nology)? stack|separation of concerns|scalab\w+|high[- ]availability)\b", I)


def gate_strict_arch(msg: str, sid: str) -> bool:    # noqa: F811
    if _ARCH_NOT.search(msg[:500]):
        return False
    strict = bool(_ARCH_S.search(msg[:700]))
    generic = sid in {"stackexchange_arch", "wildchat_arch", "helpsteer_arch", "oasst_arch"} and bool(_ARCH_GENERIC.search(msg[:700]))
    if not (strict or generic):
        return False
    return (sid not in _ARCH_INTENT_SRC) or bool(_ARCH_INTENT.search(msg))

_ARCH_NOT = re.compile(r"\b(neural|cnn|yolo|gpu|cpu|chip|voodoo|die[- ]shrunk|gothic|cathedral|interior|landscape|artwork|seo|museum|bioenergy|"
                       r"model architecture|open assistant|installer|wix|(building|house|home) (design|plan|construction|architecture)|"
                       r"computer (architecture|organization)|machine arch\w*|x86|amd64|xcode|iphone|ipad|mac app store|pci|gpl|libc|32 ?bit|64 ?bit|"
                       r"logcat|compiler warning|warning:)\b", I)


# extra WildChat search phrases (added after the first pass showed the pools were query-limited, not data-limited)
QUERIES["Architecture & System Design"] += ["design the architecture", "high-level system design", "software architect", "microservices architecture", "design a scalable",
                                            "system design for", "architecture for a"]
QUERIES["Translation"] += ["translate this to", "translate the following"]
QUERIES["Summarization"] += ["summarize the following", "summarize this text", "give me a summary of"]
QUERIES["Mathematical Reasoning"] += ["solve for", "what is the value of", "find the derivative", "calculate the"]


# --- second tuning pass after reading the WildChat selections: drop multi-task / role-play / code-about-translation rows ---
_T_NOT = re.compile(r"\b(python|code|script|function|morphemes?|break (it |this )?down|word[- ]by[- ]word|bilstm|lstm|rnn|api|act as|you are|you're|now u r|"
                    r"translate\.google|download|link|humani[sz]e\w*|sole purpose)\b", I)
_S_MULTI = re.compile(r"\b(rewrite|re-?write|paraphrase|proofread\w*|translate|merge|rephrase|title|it professional|act as|write it better|humani[sz]e\w*|"
                      r"then use|then write|and then|discuss|essential knowledge|curriculum|learning objective|generative ai)\b", I)
_gate_strict_v2 = gate_strict


def gate_strict(label: str, msg: str, sid: str = "") -> bool:   # noqa: F811
    if label == "Translation" and _T_NOT.search(msg[:200]):
        return False
    if label == "Summarization" and _S_MULTI.search(msg[:140]):
        return False
    return _gate_strict_v2(label, msg, sid)


# --- WildChat/HelpSteer architecture prompts: the generic word "architecture" brought in building / fantasy-world / ML-model
# --- architecture, so only the strict software-design phrases are accepted there; the generic gate stays for Stack Overflow only.
def gate_strict_arch(msg: str, sid: str) -> bool:    # noqa: F811
    if _ARCH_NOT.search(msg[:500]):
        return False
    strict = bool(_ARCH_S.search(msg[:700]))
    generic = sid == "stackexchange_arch" and bool(_ARCH_GENERIC.search(msg[:700]))
    if not (strict or generic):
        return False
    return (sid not in _ARCH_INTENT_SRC) or bool(_ARCH_INTENT.search(msg))


# --- the LLM-generated architecture set is mostly conceptual "what is ..." questions; keep only prompts that ask for a design / choice ---
_ARCH_DESIGN_INTENT = re.compile(r"\b(design (a|an|the|your)|how (should|would|do|can|could) (i|we|you) (structure|architect|organi[sz]e|design|build|scale|approach)|"
                                 r"how to (design|structure|build|architect|scale)|which (architecture|architectural|approach|pattern|style|database|technology)|trade-?offs? between|"
                                 r"compare .{0,60}(architecture|approach|pattern|style)|propose|recommend|decide between|should (i|we) (use|split|choose|adopt)|"
                                 r"best (architecture|approach|way to (structure|design|scale))|walk me through (designing|an architecture)|outline an? (architecture|design|approach))\b", I)
_gate_strict_arch_v2 = gate_strict_arch


def gate_strict_arch(msg: str, sid: str) -> bool:    # noqa: F811
    if not _gate_strict_arch_v2(msg, sid):
        return False
    return sid != "software_architecture_ajibawa" or bool(_ARCH_DESIGN_INTENT.search(msg))


# --- WildChat/HelpSteer: allow the generic word "architecture" only together with a software/infrastructure context ---
_TECH_CTX = re.compile(r"\b(software|back-?end|front-?end|server|microservices?|data ?base|cloud|aws|azure|gcp|api|web ?(app|application|site)|application|saas|"
                       r"kubernetes|docker|pipeline|distributed|data warehouse|dwh|etl|backend|iot|system design|enterprise)\b", I)
_gate_strict_arch_v3 = gate_strict_arch


def gate_strict_arch(msg: str, sid: str) -> bool:    # noqa: F811
    if _gate_strict_arch_v3(msg, sid):
        return True
    if sid in {"wildchat_arch", "helpsteer_arch"}:
        if _ARCH_NOT.search(msg[:500]) or not _ARCH_GENERIC.search(msg[:500]) or not _TECH_CTX.search(msg[:500]):
            return False
        return bool(_ARCH_INTENT.search(msg[:500])) and nwords(msg) <= 200
    return False
