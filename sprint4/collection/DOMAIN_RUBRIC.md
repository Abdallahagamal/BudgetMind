# DOMAIN rubric (text only) — used for the round-7 re-read of the dataset

DOMAIN answers one question: **which field of knowledge or skill does a good answer mainly need?**
Judge it from the **prompt text only**. The TYPE (summarize, translate, code, …) is never a reason by itself, the source of the prompt is never a reason, and the length is never a reason.

Four values: `GK` = General Knowledge/Cross-Domain, `LANG` = Language & Communication, `MATH` = Mathematics & Quantitative, `SWE` = Software Engineering & Technology.

Apply the steps in order and stop at the first that fits.

1. **SWE** — the answer needs code, software, algorithms or data structures, debugging, APIs, databases, system or software design, computer/network infrastructure, or technical tools.
2. **MATH** — the core of the task is a calculation, a proof, counting, probability, statistics, geometry, algebra, units or money arithmetic, or a puzzle that is solved with numbers. If both SWE and MATH fit: a program or code as the answer is SWE; a number, expression or proof as the answer is MATH.
3. **LANG** — the core of the task is an operation **on language itself**: translating between languages, grammar / spelling / usage, rewriting or changing tone or style, writing creative text from scratch (story, poem, slogan, email or message to write), or explaining linguistic structure (pronouns, word meaning, syntax).
4. **GK** — everything else: facts, history, science, geography, culture, everyday life, health, business, law, general reasoning, and **tasks that understand a text and report on it (summarize, extract, analyze) when the text is not itself about maths, code or language**.

Notes
- A summary, an extraction or a Q&A about a text takes the domain of what the text is **about** (a recipe with fractions to condense → MATH only if the calculation is the point; otherwise GK). Condensing ordinary prose is not a language operation.
- A translation is LANG whatever the subject of the sentence is (the skill is translation).
- **Writing from scratch is LANG whatever the subject**: an essay, story, speech, letter, email or ad that the instruction asks you to create (an essay on the history of a president is LANG, the skill is writing).
- **A summary, extraction or Q&A about a given text stays with the text's subject, even when the requested output has a style** (a summary "as an ad for kids" is still about the text's subject).
- **A puzzle solved by reasoning alone, with no calculation, is GK** (a route puzzle, a riddle, a who-is-who logic puzzle). If solving it needs real arithmetic or counting, it is MATH.
- When two values still fit, choose the one that the **last sentence of the instruction** asks for.

Status (2026-11-30): the whole dataset was re-read with this rule. 36 labels were changed. Two groups the rule decides differently from the old labels were left unchanged because they are open conventions: logic puzzles from facts and rules (the rule says GK, the old label is MATH) and summaries of machine-learning abstracts (the rule says SWE, the old label is GK).
