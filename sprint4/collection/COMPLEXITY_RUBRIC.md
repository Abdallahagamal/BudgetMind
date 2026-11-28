# COMPLEXITY labeling instructions (text-only rule)

**Paste this into the taxonomy document** as a new sub-section 2.2.5 "Complexity is a property of the text, not of the TYPE",
add the one-line version to the tie-break table (Section 4) and to the COMPLEXITY block of the Quick Reference (Section 6).
Give the same text to every labeler (human or AI) and to any review tool.

## The rule

> COMPLEXITY is decided only from what the prompt asks for and what a correct answer would require.
> The TYPE, the DOMAIN, the data source and the length of the prompt are **never** reasons for a level.
> Two prompts that need the same effort get the same level, even if one is a translation and the other is a system design.

Forbidden reasoning (write nothing like this in a label note):
"it is a translation, so Low" · "it is architecture, so High" · "it is a Factual question, so Low" · "it is long, so Medium" · "it comes from a hard benchmark".

## What to look at (in the text)

| Signal in the text | Pushes toward |
|---|---|
| **Steps**: how many separate reasoning, computation or lookup steps a correct answer needs (1 step vs. a chain) | more steps -> higher |
| **Knowledge**: is common knowledge enough, or does it need specialist knowledge (law, medicine, research maths, a niche library)? | specialist -> higher |
| **Constraints**: how many explicit conditions must hold at once (length, format, tone, "do X then Y", forbidden words, several parts) | more constraints -> higher |
| **Planning / trade-offs**: does a good answer require weighing alternatives or designing several parts that interact? | yes -> higher |
| **Ambiguity**: must the solver decide what is being asked, or is information missing? | unresolved -> at least Medium |
| **Cost of error**: wrong answer costly and hard to detect (medical dosing, legal text, production change, money) | -> High |

## Levels (digit used by the labeling tools)

| Digit | Level | Text-only meaning | Examples (note the mix of TYPEs) |
|---|---|---|---|
| 1 | Low | one step, common knowledge, no real constraints | "Who wrote Hamlet?" · "Translate 'good morning' to French" · "Write a function to add two numbers" · "Write a two-line poem about rain" · "What is 17 + 25?" |
| 2 | Low | still simple: one or two steps or one or two light constraints | a short sentence translation with a register requested · "Summarize this paragraph" · a 2-step arithmetic word problem · "Write a SQL query for all rows where age > 30" |
| 3 | Medium | several coordinated steps, or moderate specialist knowledge, or three or four constraints | a 3-4 step word problem · "Translate this paragraph keeping the legal terms" · "Write a story with these 4 constraints" · a SQL query with a join and a group-by · "Which test should I use for this data?" |
| 4 | Medium | harder end: many steps, real expertise, a few interacting conditions | a multi-hop factual question · a function with edge cases and a complexity bound · "Summarize this paper in 3 bullets, keep the numbers, then list limits" |
| 5 | High | deep or specialised expertise, or trade-offs, or many interacting constraints | "Design a system that does X at scale" · competition-level maths or algorithms · a long legal/technical text with strict terminology and format · multi-constraint creative writing |
| 6 | High | hardest end: multi-stage planning, very specialised, heavy constraints, high cost of error | a research-level proof · a distributed system with latency/cost/consistency targets · a multi-constraint task where several parts must be solved and combined |
| 0 | reject | not a clean example of its TYPE, truncated or missing the text it refers to, or off-task | "translate my document" with no document · a math problem filed as Factual |

Bands: 1-2 Low, 3-4 Medium, 5-6 High. `complexity_score = digit / 6`.

## Procedure (the "second human" pass)

1. Show the labeler **only the text**. Hide TYPE, DOMAIN, source and the first label.
2. Ask for a digit per prompt using the table above.
3. Compare with the first label. Where the bands differ, a third look decides, with the reason written in one line.
4. Report agreement (percent and Cohen's kappa) and where the two passes disagree most (that shows which TYPE habit leaked in).
5. The model can't be "told" to ignore TYPE the way a person can. For the classifier the same idea is enforced by data design: every level contains several TYPEs,
   the evaluation is also run leaving whole TYPEs out, and TYPE is never a feature for COMPLEXITY.
