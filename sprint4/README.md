# Sprint 4 — Balanced, source-separated dataset (schema 4.1, round 7)

**2,000 training rows · TYPE exactly 250 each · DOMAIN 496 / 499 / 502 / 503 · COMPLEXITY Low 667 / Medium 733 / High 600 (text-only labels; largest gap 133) · 288 test rows from reserved sources (36 per TYPE; Low 107, Medium 134, High 47; DOMAIN GK 91, Language 87, Software 72, Maths 38).**

> **`collection/` now holds only what the models, the checks and the reports need** (validator, summary and report generators, the COMPLEXITY calibration scripts, the NVIDIA score cache, the two label rubrics, `sources.py` and its helpers). The scripts that built the dataset (fetching, blind labelling, selection) and their intermediate files are no longer in the repository; they are named in the round history below for the record. A full copy of the earlier folder is kept outside the repository by the project owner.

## Round 8: TYPE and DOMAIN model with TF-IDF added (`models/{type,domain}_text_embedding_svm_sprint4.pkl`)

| Item | Detail |
|---|---|
| Change | MiniLM embedding **plus TF-IDF** (word 1-2 grams, char 2-5 grams) -> calibrated linear SVM. `training/text_embedding_svm.py` (model code) and `training/train_text_embedding_svm.py` (trains on the 2,000 training rows, reads the test file once). Metrics in `results/{type,domain}_text_embedding_svm_results.json` and `reports/summary_metrics.json`. |
| Result (reserved test sources) | TYPE macro-F1 **0.887** (accuracy 0.889, ECE 0.046); DOMAIN **0.832** (accuracy 0.833, ECE 0.042). Before: TYPE 0.806 (LogReg) / 0.824 (SVM); DOMAIN 0.783 / 0.833. |
| How it was chosen | Five variants (LogReg / SVM on the embedding alone, LogReg / linear SVM / RBF SVM with TF-IDF) compared with source-grouped 5-fold cross-validation on the training file plus one read of the test file. TF-IDF helped in both measures for TYPE (grouped-CV F1 0.46 -> 0.52-0.53, test 0.82-0.83 -> 0.88-0.89). For DOMAIN the gain over the current SVM is inside the noise on the test file (0.84 vs 0.83-0.86); grouped-CV rose 0.57 -> 0.60-0.61. The three TF-IDF variants differ by 1-2 points, less than the error of a 288-row test set, so the simplest and fastest (linear SVM) was kept. |
| **Not a drop-in for the Sprint 2 service** | Those models take only the embedding. These take the text too: `predict(bundle, texts, embeddings)` or `predict_text(bundle, texts)` (computes the MiniLM vectors itself). `Sprint2/src/service` and the demo still load their own Sprint 2/3 models and were **not changed**. The old embedding-only `models/{type,domain}_classifier_sprint4.pkl` (LogReg) stay for that interface. |
| Final numbers | `results/final_results.json` is **generated**, not typed: `collection/make_final_results.py` reads the dataset and the files in `results/`; it also runs at the end of `collection/make_summary.py`. After a data or model change: `training/train_on_sprint4.py` -> `training/train_text_embedding_svm.py` -> `training/train_complexity_v2.py` -> `collection/make_summary.py` (refreshes `reports/summary_metrics.json` and `results/final_results.json`). |
| Size | 12 MB (TYPE) and 7 MB (DOMAIN) pickle files, because they hold the TF-IDF vocabularies. |
| Caveats | The 288-row test file is small (about +/-2 points). Very short numeric prompts get low confidence ("What is 17% of 2400?": TYPE 0.52, DOMAIN General Knowledge 0.61), which is the kind of prompt where TF-IDF has few words to use. |

## Round 7: DOMAIN re-read from the text only (36 labels changed)

| Item | Detail |
|---|---|
| Why | In the training file DOMAIN followed TYPE closely: knowing only the true TYPE (no text) predicts DOMAIN with accuracy 0.875 on the test file, as good as the DOMAIN model itself (0.83-0.88). The rule was also mixed (Translation and Creative by task, Summarization and Analytical by subject). |
| Rule | `collection/DOMAIN_RUBRIC.md`: which field of knowledge or skill a good answer needs, judged from the prompt text only (SWE, then MATH, then LANG, else GK, with tie-breaks). |
| Check on 134 test rows | Two independent blind labellers (Sonnet, Haiku) agreed with each other 97% and with the old labels 97-100%. The 34 test rows the SVM got wrong kept their old label, so those were model errors. |
| Full re-read | All 2,288 rows were relabelled blind (Sonnet, one pass, text only). 142 labels differed. **Applied: the 36 that follow directly from the rubric** (12 Winogrande-style pronoun puzzles -> Language, calculation questions -> Maths, 4 Creative -> GK, ...; 22 train, 14 test). **Not applied: 106 that depend on two open conventions**: 63 "facts and rules" logic puzzles (currently Maths, the re-read says GK) and 43 summaries of machine-learning abstracts (currently GK, the re-read says Software). Applying them would also unbalance DOMAIN (Maths 439, Software 546). |
| Trace | `audit_private/domain_relabel_changes.json` lists every changed row (old and new label). Backup of the files before the change: outside the repository. |
| Effect on models | DOMAIN test macro-F1 fell: LogReg 0.821 -> 0.783, SVM 0.874 -> 0.833 (accuracy 0.830 -> 0.788, 0.882 -> 0.833). Reason: 12 of the 14 changed test rows are Winogrande-style pronoun puzzles now labelled Language, and the training file has no such rows. The test is harder and more honest, not the model worse. TYPE and COMPLEXITY models are unchanged. |
| Caveats | One AI labeller read the full set once; 208 rows were flagged "unsure". The 134-row check is on test rows only. |

## Round 6: more hard sources, COMPLEXITY gap 221 -> 133 (other labels kept balanced)

| Item | Detail |
|---|---|
| Problem | Round 4 stopped at High 546: the labelled pool had no more High rows for Factual and Analytical (the TYPEs that can still supply them). |
| New sources (train) | `musique_hard` (MuSiQue multi-hop questions, CC BY 4.0 via the HF re-upload tag), `zebra_en` (English house-grid puzzles, Apache-2.0) and `logic_puzzles` (algorithmic puzzles, CC BY 4.0). 366 candidates were labelled **type-blind, one pass** (`collection/sources_high.py`, `rebalance_pool2.py`, `blind_new2.py`). FanOutQA and 2WikiMultihopQA were tried and dropped (not readable through the datasets API). |
| Selection | `collection/ilp_rebalance.py` re-solved over round-3 rows + both extra pools. Constraints: **TYPE exactly 250; source cap 40% (Architecture 70%); DOMAIN within 4 rows of 500; every TYPE keeps >= 15% of each level where the supply allows and no TYPE above 60% of one level (Creative and Architecture excepted)**. Without the last rule the solver reached exactly 667 / 667 / 666 but made Factual 63% High with no Medium and unbalanced DOMAIN by 69, so I added it. |
| Result | COMPLEXITY 667 / 733 / 600 (gap 133, was 221), DOMAIN within 7, TYPE unchanged. 414 of the 2,000 rows have a single type-blind reading. 2 of the 3 new sources were used (`logic_puzzles` was not chosen). |
| Still missing | Creative has 3 High rows and Translation 4 in the whole pool; Architecture has no Low rows. Equal levels need hard prompts for those TYPEs. |
| Models after the change | Old pipeline (frozen embedding): COMPLEXITY macro-F1 LogReg 0.470, SVM 0.504; TYPE 0.806 / 0.824; DOMAIN 0.821 / 0.874. **COMPLEXITY v2: macro-F1 0.625, accuracy 0.653** (see round 5). |
| Caveat | The new rows were labelled by the same AI labeller and read once. Test set unchanged. |

## Round 5: COMPLEXITY v2 model (better features and calibrated confidence)

| Item | Detail |
|---|---|
| Problem | Frozen MiniLM embeddings carry topic, not difficulty: COMPLEXITY macro-F1 about 0.46-0.48 (LogReg) with badly calibrated confidence (ECE about 0.2). |
| Fix | `training/complexity_v2.py` + `train_complexity_v2.py`: embedding + 14 text-statistic features + the 7 NVIDIA prompt-complexity dimensions **as inputs only**, LogReg + gradient-boosting ensemble, temperature scaling and an abstain rule. Saved as `models/complexity_v2_sprint4.pkl`; metrics in `results/complexity_v2_results.json`. |
| Result (reserved test sources, current data) | macro-F1 **0.625**, accuracy 0.653 (frozen-embedding baseline 0.464; paired bootstrap gain +0.155, 95% interval +0.087 to +0.223). Calibrated ECE **0.073** (0.103 before). Answering only when confident: coverage 76% -> accuracy 0.70; coverage 68% -> 0.71; coverage 57% -> 0.74. Per class F1: Low 0.74, Medium 0.60, High 0.53. |
| How it was chosen | Source-grouped 5-fold cross-validation on the training file (`collection/cx_run.py`, `cx_run2.py`); the test file was read at the end. Temperature and abstain thresholds were fitted on the out-of-fold probabilities (`collection/cx_calibrate.py`) and stored as numbers in `training/complexity_calibration.json`, so the training code never touches source information. |
| What did not help | An ordinal (cumulative-logit) formulation alone, and ridge regression on the 1-6 digit (better Medium, worse overall). |
| Needs at prediction time | The sentence-transformers MiniLM model and the NVIDIA classifier (torch + transformers) for the 7 dimensions of any new text. For the dataset texts the dimensions are cached in `embeddings/nvidia_dims_cache.jsonl` (gitignored; `collection/seed_nvidia_cache.py` rebuilds it from `collection/score_cache.jsonl`; `collection/score_missing.py` scores texts that are not cached yet). |
| Baselines (test macro-F1, `collection/cx_baselines.py` -> `results/complexity_baselines.json`) | majority class 0.21; TYPE only 0.31; prompt length only 0.37; frozen embedding + LogReg 0.46; NVIDIA score + 2 cut points 0.52; text statistics + NVIDIA dims without an embedding 0.575; **v2 0.625**. The gate in `summary_metrics.json` uses the NVIDIA-cut-points rule (0.523, margin +0.102); the TYPE-only rule is a weaker bar and uses the true TYPE. On the current data the embedding adds about +0.05 over the no-embedding model. |
| Caveats | The 288-row test set is small (a 95% interval on macro-F1 is roughly +/-0.05). Labels are AI-made. High is the weakest class. |

Run order: `training/make_embeddings.py` -> `collection/seed_nvidia_cache.py` (and `score_missing.py` if texts are new) -> `training/train_complexity_v2.py`. To refit the calibration constants: `collection/cx_run.py` -> `cx_run2.py` -> `cx_calibrate.py`; then `collection/make_summary.py`.

## Round 4 (history): first rebalance, 656 / 967 / 377 -> 687 / 767 / 546

Extra candidates (865 rows read but not selected earlier plus never-read rows from High-producing sources) were labelled type-blind in one pass (`collection/rebalance_pool.py`, `blind_new.py`) and the selection was re-solved (`collection/ilp_rebalance.py`). 12 free-form rows that were not clean examples of their TYPE were rejected. Round 6 supersedes the numbers.

Columns (both files): `task_id, text, type, complexity_score, complexity, domain`. Nothing else, and no source information.
SECURITY and CAPABILITY (taxonomy v2.1) are **not** in this dataset — decided with the project owner (real public data has almost no
genuine Internal / Personal Info / Restricted prompts); they belong in a separate, clearly synthetic-assisted dataset.

Read `reports/BALANCE_AND_QUALITY_REPORT.md` first (every number, the validation results and what fails) and `reports/SOURCES_REGISTRY.md`.

## What changed in round 2

| Request | What was done |
|---|---|
| Drop `complexity_auto`, `complexity_override_reason`, `schema_version` | Schema is now exactly `task_id, text, type, complexity_score, complexity, domain`. |
| Make COMPLEXITY accurate | The NVIDIA score was a poor labeller here (~58% agreement with human labels on held-out sources). Every prompt is now **read against the taxonomy rubric** (digit 1-6, see below). Blind test on 100 Sprint 1 prompts: rubric reading agrees **85%** with the human labels, the NVIDIA thresholds **63%**. |
| Balance COMPLEXITY and DOMAIN | New sources (below) + an integer program choosing the rows. DOMAIN is now within 4 rows of equal; COMPLEXITY is as equal as the honest supply allows (High is rare in public data). |
| More sources for the thin classes | Added HotpotQA, FRAMES (hard multi-hop factual), StackMathQA + MMLU logic/stats + RuleTaker (Math-domain reasoning), arXiv math/stat abstracts, PubMedQA abstracts (technical summarization), more CodeContests and MATH levels; constrained wrapper templates for Translation/Summarization. |

## What changed in round 3 (COMPLEXITY must depend on the text, not on the TYPE)

| Request | What was done |
|---|---|
| "Act as a human and revise the complexity label" | Every train (2,000) and test (288) prompt was re-read in a shuffled order **with only the text visible** (no TYPE, DOMAIN, source or old label). Rows where the two readings fall in different bands (507 train, 55 test) got a third, text-only look with both digits shown. **This is the same AI labeller, not independent human review.** |
| "Complexity from the text, not the type — where do I write that?" | `collection/COMPLEXITY_RUBRIC.md` has the rule, the signals (steps, knowledge, constraints, trade-offs, ambiguity, cost of error), the 1-6 table with mixed-TYPE examples and the procedure. Paste it into the taxonomy as section 2.2.5, add a one-line version to the Section 4 tie-break table and to the Section 6 quick reference, and give the same text to every labeller. |
| Result | The first pass had a TYPE habit: type-blind reading rated Translation/Creative higher and Factual/Math/Architecture/Analytical lower. Band agreement first vs blind: 74.7% train (kappa 0.61), 80.9% test (kappa 0.70). 351 train rows (17.6%) and 35 test rows changed band. |
| Side effect | COMPLEXITY is **less balanced** (Low 656 / Medium 967 / High 377) because High is rare once TYPE is ignored. Re-balancing needs type-blind labels for the whole candidate pool, then a new selection run. |
| Model effect | Test macro-F1 for COMPLEXITY: LogisticRegression 0.530, SVM 0.579 (round 2: 0.579 / 0.532): **no improvement**. Leave-one-TYPE-out accuracy is about the same as always predicting Medium (0.477 vs 0.483): MiniLM embeddings still carry TYPE/topic more than difficulty. |

## Folder map

| Path | What | Used by training? |
|---|---|---|
| `dataset/train.jsonl`, `dataset/test.jsonl` | the data | yes |
| `embeddings/` | MiniLM embeddings the Sprint 2 loader reads (regenerate: `training/make_embeddings.py`) | yes |
| `training/` | `make_embeddings.py`, `train_on_sprint4.py` — no source names, never open the audit folder | yes |
| `results/`, `models/` | output of `train_on_sprint4.py` | output |
| `reports/` | source registry, balance & quality report, `validation_report.json` | no |
| `audit_private/` | **provenance files, personal audit reference only** (same rows + source, license, origin, synthetic flag, rubric digit, label method, NVIDIA hint). Never import or read them from training code. | **never** |
| `collection/` | everything that built the data (fetch, clean, read-and-label, select, validate). Knows source names, so it is kept out of `training/`. | no |

## How COMPLEXITY is labelled

Rubric (taxonomy 2.2 + `collection/COMPLEXITY_RUBRIC.md`), one digit per prompt: **1-2 Low** (single or near-single step, no expertise) · **3-4 Medium**
(several coordinated steps or moderate domain knowledge) · **5-6 High** (deep expertise, real trade-offs, many constraints, multi-stage planning) ·
**0 reject** (not a clean example of its TYPE, removed earlier). `complexity_score = digit / 6`; `complexity` = the band.
Rule: the level comes **only from the prompt text** (what is asked and what a correct answer needs); TYPE, DOMAIN, source and length are never reasons.

Process: (1) first pass by the AI assistant, who knew the TYPE (3,070 train and 360 test candidates read, 334 + 18 rejected); (2) type-blind re-read of all
2,288 final rows (`collection/blind_tools.py`, shuffled, text only); (3) text-only third look at the 562 rows whose bands differed (`collection/adjudicate.py`);
(4) `collection/final_labels.py` + `apply_final_labels.py` write the result. First-pass and blind digits stay in the private provenance files
(`complexity_first_pass_digit`, `complexity_blind_digit`); the round-2 files were backed up outside the repo when the labels were rewritten (the first-pass digit of every row is also in the provenance).
**This is AI-assisted labelling, not human annotation, and passes 2-3 are the same labeller.**

## Pipeline (reproducible)

```text
collection/fetch_all.py -> prep_candidates.py -> score_pool.py (NVIDIA hint only) -> select_read_set.py / extend_read_set.py
-> label_tools.py (reading) -> ilp_plan.py (selection) -> build_final.py
-> blind_tools.py (type-blind re-read) -> compare_blind.py -> adjudicate.py -> final_labels.py -> apply_final_labels.py
-> rebalance_pool.py -> blind_new.py (type-blind labels for extra candidates) -> ilp_rebalance.py -> pick_rebalance.py -> finalize_rebalance.py
-> training/make_embeddings.py -> training/train_on_sprint4.py -> type_independence_check.py -> validate_sprint4.py -> make_reports.py
```
`collection/manual_rejects.json` lists rows removed by reading them in round 1; round-2 rejects are the digit-0 entries of `collection/labels_*.json`.

## Known limitations (do not skip)

1. **COMPLEXITY is closer but still not equal**: Low 667, Medium 733, High 600 (largest gap 133; the validator's "gap <= 2%" check still FAILS). Equal levels are limited by the 40% per-source cap
   and by missing hard prompts for Creative (3 High rows in the whole pool), Translation (4) and Architecture (no Low rows).
2. **TYPE still predicts COMPLEXITY partly**: predicting the most common level per TYPE gives about 53% on train and 31% on test labels. The COMPLEXITY v2 model reaches macro-F1 0.625 on unseen
   sources (old frozen-embedding pipeline 0.47-0.50, majority baseline 0.21).
2b. **414 of the 2,000 training rows have a single type-blind reading** (the extra pools); the other rows have two or three readings. The extra rows are mostly math/code/arXiv/multi-hop/puzzle
   rows plus free-form prompts that passed a TYPE-fit check.
3. **Architecture & System Design is the weak label**: 4 training sources (needed 5), Stack Overflow is 70% of it (175 of 250), 57 rows
   (2.9% of the dataset, 22.8% of that label) are third-party LLM-generated.
4. **Labels are not human-verified.** TYPE comes from what each source is plus keyword gates for free-form prompts and then the assistant's rejects;
   DOMAIN is rule-based; COMPLEXITY is the assistant's rubric reading. Spot audits found a few questionable rows; this is not a statistically tight estimate.
5. Some sources are narrow in one cell and capped at 40% of a TYPE: ruletaker (Analytical), code_contests (Coding), arxiv_math_abstracts (Summarization), math (Mathematical).
6. Test set: 288 rows, small, with a natural (unbalanced) complexity mix: Low 120, Medium 117, High 51.
7. Licenses: attribution is required for CC BY / CC BY-SA / ODC-By sources; ShareAlike applies to CC BY-SA sources (Stack Overflow, DROP, ARC, DS-1000, Spider,
   NQ-Open, Dolly, FLORES, HotpotQA). News/BBC article text is (c) its publishers regardless of the dataset license label. Nothing was legally reviewed.
8. No PII detector was run (only e-mail / key / password / phone-like patterns were filtered); nothing is committed to git.
