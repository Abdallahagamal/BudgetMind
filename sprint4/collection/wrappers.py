"""Instruction wrappers for sources that only provide raw text (parallel sentences, documents).

One shared template pool per task type is used for EVERY wrapped source, train or test, so that a template
can never identify a source. Each pool mixes plain requests with constrained requests (extra conditions the
answer must satisfy), so prompt difficulty varies inside every source instead of being fixed by the source.
Templates were written before any data was inspected and are not derived from any reserved test source.
"""
from __future__ import annotations
import random

TRANSLATE = [
    "Translate the following text into {tgt}:\n\n{text}",
    "Translate this into {tgt}: {text}",
    "Can you translate this sentence to {tgt}?\n\n{text}",
    "{text}\n\nPlease translate the above into {tgt}.",
    "How would you say this in {tgt}? \"{text}\"",
    "Translate to {tgt}:\n{text}",
    "I need this in {tgt}, please:\n\n{text}",
    "Render the following passage in {tgt}.\n\n{text}",
    "What is the {tgt} translation of: {text}",
    "Please provide a {tgt} translation of the text below.\n\n\"{text}\"",
    "Give me the {tgt} version of this: {text}",
    "Convert this text from {src} to {tgt}:\n\n{text}",
    "{text}\n\n(translate into {tgt})",
    "Could you help me put the following into {tgt}?\n\n{text}",
    "Translate from {src} into {tgt}.\n\n{src}: {text}\n{tgt}:",
    "Here is a {src} sentence. Translate it into {tgt}.\n\n{text}",
    # constrained variants
    "Translate the following text into {tgt}. Keep the tone formal, preserve all proper nouns, and add no explanation.\n\n{text}",
    "Translate this into {tgt} and keep the original formatting and line breaks exactly:\n\n{text}",
    "This is for a professional publication. Translate it into {tgt} with precise terminology and natural phrasing, and flag any phrase that has no direct equivalent:\n\n{text}",
    "Translate into {tgt} and give two versions: one literal and one idiomatic.\n\n{text}",
    "Translate the passage below from {src} into {tgt}, keep the register and rhythm of the original, and add a one-line note on any cultural reference you had to adapt.\n\n{text}",
    "Translate to {tgt}. Keep numbers and units unchanged, do not translate names, and answer with the translation only:\n{text}",
    "{text}\n\nTranslate the above into simple {tgt} for a general audience, then list any difficult words you replaced.",
    "Translate into {tgt} as a native speaker would write it: formal but warm, no word-for-word calques, and keep every sentence boundary.\n\n{text}",
    "Translate this {src} text into {tgt}, then back-translate your {tgt} version into {src} so I can check the meaning.\n\n{text}",
    "Translate the following into {tgt}, keeping the same sentence order, and mark with [?] every word you are unsure about:\n\n{text}",
    "Please translate this into {tgt} for a legal or official document: precise, no paraphrasing, and keep all references and numbering.\n\n{text}",
    "Translate into {tgt} in the style of a news report: neutral, past tense, short sentences.\n\n{text}",
]

SUMMARIZE = [
    "Summarize the following text:\n\n{text}",
    "Summarize this in three sentences.\n\n{text}",
    "{text}\n\nTL;DR?",
    "Give me a short summary of the passage below.\n\n{text}",
    "Can you condense this into a few bullet points?\n\n{text}",
    "Please write a one-paragraph summary of this:\n\n{text}",
    "{text}\n\nSummarize the above in two sentences.",
    "What are the main points of this text? Keep it brief.\n\n{text}",
    "Provide a brief summary:\n\n{text}",
    "I don't have time to read all of this. Can you sum it up?\n\n{text}",
    "Write a concise summary of the following.\n\n\"\"\"\n{text}\n\"\"\"",
    "Shorten this down to the essentials:\n\n{text}",
    "Give a one-sentence summary of the following:\n{text}",
    "Summarize in under 60 words:\n\n{text}",
    # constrained variants
    "Summarize the following in exactly three bullet points, keeping every number and name that matters.\n\n{text}",
    "Write a two-sentence summary for a reader with no background, avoiding jargon, then list the three most important terms.\n\n{text}",
    "Summarize this text in under 50 words, keep a neutral tone, and end with one sentence on what is still unclear.\n\n{text}",
    "{text}\n\nGive (1) a one-sentence summary, (2) the main argument, and (3) any limitation the text admits.",
    "Condense the passage below to a tweet-length summary (max 240 characters), then to a 100-word version.\n\n{text}",
    "Summarize the key findings and the methods separately, in plain language:\n\n{text}",
    "Summarize this for an executive briefing: lead with the conclusion, then the two supporting facts, then the main risk.\n\n{text}",
    "Produce a structured summary with the headings Context, Key points and Implications.\n\n{text}",
    "Summarize the text below and point out any claim that is not supported by evidence in it:\n\n{text}",
    "Summarize the following for a high-school student, keep it under 80 words, and define any technical term you keep.\n\n{text}",
]

SQL = [
    "Write a SQL query to answer this question: {text}",
    "{text}\n\nWrite the SQL query for this.",
    "Can you give me a SQL query that answers the following? {text}",
    "SQL question: {text} (write the query)",
]

LOGIC = [
    "{text}\n\nBased only on the facts and rules above, is the following statement true or false? {q}",
    "Facts and rules:\n{text}\n\nQuestion: does it follow that \"{q}\"? Answer true or false and justify briefly.",
    "Read the following facts and rules carefully.\n\n{text}\n\nIs this statement true or false: {q}",
]


def apply(pool: list[str], rng: random.Random, **kw) -> str:
    t = rng.choice(pool)
    # templates that do not use {src} simply ignore the extra keyword
    return t.format(**kw)
