"""Shared helpers for Sprint 4 collection (collection side only; never imported by training code)."""
from __future__ import annotations
import html, random, re
from html.parser import HTMLParser

# ----- text normalisation ---------------------------------------------------------------

_WS = re.compile(r"[ \t ]+")
_NL = re.compile(r"\n{3,}")


def clean(text: str) -> str:
    text = html.unescape(text or "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(_WS.sub(" ", ln).strip() for ln in text.split("\n"))
    return _NL.sub("\n\n", text).strip()


def nwords(text: str) -> int:
    return len(text.split())


class _Strip(HTMLParser):
    def __init__(self):
        super().__init__()
        self.out: list[str] = []
        self.has_code = False

    def handle_starttag(self, tag, attrs):
        if tag in ("pre", "code"):
            self.has_code = True
        if tag in ("p", "br", "li", "blockquote", "h1", "h2", "h3"):
            self.out.append("\n")

    def handle_data(self, data):
        self.out.append(data)


def html_to_text(src: str) -> tuple[str, bool]:
    p = _Strip()
    p.feed(src or "")
    return clean("".join(p.out)), p.has_code


# ----- sensitive-content guard (keeps the corpus free of personal data / secrets) -----------

_SECRETS = [
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),                              # e-mail
    re.compile(r"\b(?:sk|pk|rk)[-_](?:live|test)?[-_]?[A-Za-z0-9]{16,}\b"),  # API keys
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\b(?:ghp|gho|xox[bap])[-_][A-Za-z0-9-]{10,}\b"),
    re.compile(r"(?i)\b(?:password|passwd|secret|api[_-]?key|token)\s*[:=]\s*\S{6,}"),
]
_NUMERIC_ID = [
    re.compile(r"(?<!\d)(?:\+?\d{1,3}[ -]?)?(?:\(?\d{2,4}\)?[ -]?)\d{3}[ -]?\d{4}(?!\d)"),  # phone-like
    re.compile(r"\b(?:\d[ -]?){13,16}\b"),                                 # card-like
]


def looks_sensitive(text: str, numeric: bool = True) -> bool:
    """E-mail / key / password patterns always; phone- and card-like digit runs only when numeric=True
    (math, code and factual prompts legitimately contain long numbers)."""
    pats = _SECRETS + (_NUMERIC_ID if numeric else [])
    return any(p.search(text) for p in pats)


# ----- misc -------------------------------------------------------------------------------

def ascii_ratio(text: str) -> float:
    return sum(c.isascii() for c in text) / max(1, len(text))


def is_english_like(text: str) -> bool:
    return ascii_ratio(text) > 0.97


def rng_for(seed_key: str, seed: int = 20260101) -> random.Random:
    return random.Random(f"{seed}:{seed_key}")


MCQ_LETTERS = "ABCDEFGH"


def mcq(question: str, options: list[str]) -> str:
    """One shared multiple-choice layout for every source (so layout is not a source tell)."""
    opts = "\n".join(f"{MCQ_LETTERS[i]}. {o.strip()}" for i, o in enumerate(options))
    return f"{question.strip()}\n\n{opts}"
