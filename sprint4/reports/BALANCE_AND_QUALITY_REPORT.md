# Sprint 4 — Balance, labelling and validation report (round 3)

Training set: **2000 rows**; test set (reserved sources): **288 rows**. Columns: `task_id, text, type, complexity_score, complexity, domain`.

## 1. Class distribution (training)

| | rows |
|---|---|
| TYPE **Factual Q&A** | 250 |
| TYPE **Translation** | 250 |
| TYPE **Summarization** | 250 |
| TYPE **Coding & Debugging** | 250 |
| TYPE **Mathematical Reasoning** | 250 |
| TYPE **Analytical/Logical Reasoning** | 250 |
| TYPE **Architecture & System Design** | 250 |
| TYPE **Creative & Open-Ended Generation** | 250 |

| COMPLEXITY | rows | share |
|---|---|---|
| Low | 667 | 33.4% |
| Medium | 733 | 36.6% |
| High | 600 | 30.0% |

| DOMAIN | rows | share |
|---|---|---|
| Software Engineering & Technology | 503 | 25.1% |
| General Knowledge/Cross-Domain | 501 | 25.1% |
| Language & Communication | 500 | 25.0% |
| Mathematics & Quantitative | 496 | 24.8% |

### TYPE x COMPLEXITY

| TYPE | Low | Medium | High |
|---|---|---|---|
| Factual Q&A | 102 | 37 | 111 |
| Translation | 132 | 114 | 4 |
| Summarization | 78 | 64 | 108 |
| Coding & Debugging | 37 | 98 | 115 |
| Mathematical Reasoning | 69 | 57 | 124 |
| Analytical/Logical Reasoning | 78 | 95 | 77 |
| Architecture & System Design | 0 | 192 | 58 |
| Creative & Open-Ended Generation | 171 | 76 | 3 |

### DOMAIN x COMPLEXITY

| DOMAIN | Low | Medium | High |
|---|---|---|---|
| General Knowledge/Cross-Domain | 243 | 97 | 161 |
| Language & Communication | 303 | 190 | 7 |
| Mathematics & Quantitative | 84 | 154 | 258 |
| Software Engineering & Technology | 37 | 292 | 174 |

### TYPE x DOMAIN

| TYPE | General Knowledge/Cross-Domain | Language & Communication | Mathematics & Quantitative | Software Engineering & Technology |
|---|---|---|---|---|
| Factual Q&A | 246 | 0 | 2 | 2 |
| Translation | 0 | 250 | 0 | 0 |
| Summarization | 149 | 0 | 100 | 1 |
| Coding & Debugging | 0 | 0 | 0 | 250 |
| Mathematical Reasoning | 0 | 0 | 250 | 0 |
| Analytical/Logical Reasoning | 106 | 0 | 144 | 0 |
| Architecture & System Design | 0 | 0 | 0 | 250 |
| Creative & Open-Ended Generation | 0 | 250 | 0 | 0 |

## 2. How COMPLEXITY was labelled and why

Round 1 used the NVIDIA classifier score with calibrated cut points. That turned out to be a poor proxy for this taxonomy: against the Sprint 1 human labels it agreed ~71% in-sample but only ~58% on held-out sources (source-grouped). Round 2 therefore labelled each prompt by **reading it against the taxonomy rubric (section 2.2)**: digit 1-6 (1-2 Low, 3-4 Medium, 5-6 High, 0 = reject as not a clean example of its TYPE).

Round 3 (this version) fixed a second problem: the round-2 reader saw the TYPE while labelling, so the TYPE leaked into the level (system-design and math prompts were rated high, translation and creative prompts low, almost by habit). The rule is now written down in `collection/COMPLEXITY_RUBRIC.md`: **the level comes only from what the prompt asks for and what a correct answer needs; TYPE, DOMAIN, source and length are never reasons.** Every train and test prompt of the round-3 set was re-read in a shuffled order with only the text visible (`collection/blind_tools.py`). Rows where the two readings fell in different bands were then looked at a third time, text only, with both digits shown (`collection/adjudicate.py`).

Rebalance rounds: (a) 865 extra candidates (rows read earlier but not selected, plus never-read rows from High-producing sources) were labelled type-blind in a single pass (`collection/rebalance_pool.py`, `blind_new.py`; text visible up to 240 characters); (b) three new hard-prompt sources were added: MuSiQue multi-hop questions (Factual), English zebra grid puzzles and algorithmic logic puzzles (Analytical), 366 candidates labelled type-blind the same way (`collection/sources_high.py`, `rebalance_pool2.py`, `blind_new2.py`). The selection was re-solved over the round-3 rows + both pools (`collection/ilp_rebalance.py`). 414 of the 2000 training rows have **one** type-blind reading, not three; 12 free-form rows that were not clean examples of their TYPE were rejected after a TYPE-fit check.

* Agreement between the first (TYPE-aware) and the type-blind reading: **78.9%** of train bands (Cohen's kappa 0.68), **80.9%** of test bands (kappa 0.70). Disagreements went mostly one way per TYPE: the blind reading rated Translation and Creative higher (46 up / 6 down, 45 up / 3 down in train) and Factual, Math, Architecture and Analytical lower (76 / 67 / 51 / 47 lower vs 10 / 20 / 9 / 17 higher); Summarization and Coding changed little. That pattern is the TYPE habit the blind pass removes.
* After the third look, 220 train rows (11.0%) and 35 test rows changed band compared with the first pass.
* `complexity_score` = final digit / 6; `complexity` = its band. Label methods: type-blind-reread 1259, type-blind-reread+adjudicated 327, type-blind-single-pass 414.
* Rubric digits in the training set: 1: 189, 2: 478, 3: 374, 4: 359, 5: 441, 6: 159.
* **The labeller is the AI assistant, not a human expert, and the second and third pass are the same labeller, so they are not independent human review.** They remove the TYPE habit, not every personal bias (borderline 2/3 and 4/5 calls are still judgement calls).
* The NVIDIA score is kept only as a private audit hint; the final labels agree with its thresholds on 48.1% of rows, which is why it was dropped as the labeller.
* TYPE-lookup baseline (predict the most common COMPLEXITY of the row's TYPE): **52.4%** on the training labels. TYPE still explains part of the level because some TYPEs really are easier or harder in public data (see limitations); a classifier must beat this to show it reads the text.

## 3. COMPLEXITY balance and why it is not exactly equal

With the type hidden, **High is rare in public data**. After the text-only relabel the set had Low 656 / Medium 967 / High 377 (gap 590). Re-selecting with type-blind labels gave 687 / 767 / 546 (gap 221), and adding hard multi-hop and puzzle sources gave the current Low 667, Medium 733, High 600 (largest gap 133); DOMAIN 501, 500, 496, 503 (largest gap 7); TYPE exactly 250 each.

The solver also keeps every TYPE at >= 15% of each level where the supply allows, no TYPE above 60% of one level (Creative and Architecture excepted), and DOMAIN within 4 rows of 500, so COMPLEXITY is not bought by making a TYPE all-High. Equal levels are limited by the 40% per-source cap and by missing hard prompts for Creative (3 High rows in the whole pool) and Translation (4); Architecture has no Low rows.

## 4. Source distribution (training)

| TYPE | # sources | largest share | rows per source |
|---|---|---|---|
| Factual Q&A | 10 | 37.6% | frames 94, musique_hard 50, popqa 23, truthfulqa 20, triviaqa 19, hotpotqa 16, nq_open 14, simpleqa 11, stackmath_factual 2, dolly_openqa 1 |
| Translation | 5 | 33.6% | wildchat_translate 84, opus_infopankki 66, tatoeba 65, wmt24pp 31, oasst_translate 4 |
| Summarization | 7 | 40.0% | arxiv_math_abstracts 100, wildchat_summ 59, scitldr 43, bbc_news_summary 19, cnn_dailymail 18, pubmedqa_abstracts 6, dolly_summ 5 |
| Coding & Debugging | 7 | 40.0% | code_contests 100, wildchat_code 96, oasst_code 35, spider 14, ds1000 2, conala 2, mbpp 1 |
| Mathematical Reasoning | 6 | 40.0% | math 100, wildchat_math 64, svamp 52, gsm8k 20, aqua_rat 10, oasst_math 4 |
| Analytical/Logical Reasoning | 7 | 31.2% | stackmath_analytical 78, ruletaker 63, zebra_en 43, commonsenseqa 33, mmlu 15, strategyqa 15, mmlu_logic_stats 3 |
| Architecture & System Design | 4 | 70.0% | stackexchange_arch 175, software_architecture_ajibawa 45, wildchat_arch 18, ai_system_design_instruct 12 |
| Creative & Open-Ended Generation | 5 | 29.2% | wildchat_creative 73, writingprompts 56, oasst_creative 53, hh_rlhf_creative 48, dolly_creative 20 |

### Reserved test sources (never used for training)

| TYPE | # test sources | rows | rows per source |
|---|---|---|---|
| Factual Q&A | 2 | 36 | mintaka 20, webquestions 16 |
| Translation | 2 | 36 | flores200 19, opus_paracrawl 17 |
| Summarization | 2 | 36 | helpsteer_summ 19, reddit_tifu 17 |
| Coding & Debugging | 3 | 36 | humaneval 15, bigcodebench 15, helpsteer_code 6 |
| Mathematical Reasoning | 2 | 36 | theoremqa 21, aime2024 15 |
| Analytical/Logical Reasoning | 2 | 36 | bbh 22, winogrande 14 |
| Architecture & System Design | 2 | 36 | system_design_primer 28, helpsteer_arch 8 |
| Creative & Open-Ended Generation | 2 | 36 | helpsteer_creative 19, ifeval_creative 17 |

Test COMPLEXITY (read with the same rubric, not balanced): Low 107, Medium 134, High 47.

## 5. Real vs synthetic (training)

| origin | rows | share |
|---|---|---|
| real-native | 819 | 41.0% |
| real-curated | 699 | 35.0% |
| real-wrapped | 425 | 21.2% |
| synthetic-origin | 57 | 2.9% |

LLM-generated rows (third-party sets): **57 (2.9%)**, all in Architecture & System Design. We generated no rows. `real-wrapped` rows are real text in an instruction template (plain or constrained); the template pool is shared by every wrapped source, train and test.

## 6. Cleaning funnel (training sources, summed)

| step | rows |
|---|---|
| raw rows fetched | 51718 |
| removed: length bounds | 561 |
| removed: strict label gate on free-form prompts | 18522 |
| removed: e-mail / key / phone / card-like patterns | 17 |
| removed: non-English | 226 |
| removed: manual-review rejects (assistant) | 318 |
| removed: same text under two labels | 12 |
| removed: repeated user template (max 2 per opening) | 1709 |
| removed: exact duplicates | 1044 |
| removed: near-duplicates (Jaccard >= 0.8) | 2076 |
| kept candidates (before the read-and-reject pass) | 16856 |
| **selected for the final training set** | 2000 |

## 7. Validation checks (all executed by `collection/validate_sprint4.py`)

| check | result | detail |
|---|---|---|
| train_size_2000_to_2500 | PASS | 2000 rows |
| every_type_present_and_equal | PASS | {'Factual Q&A': 250, 'Summarization': 250, 'Creative & Open-Ended Generation': 250, 'Mathematical Reasoning': 250, 'Architecture & |
| labels_valid | PASS |  |
| complexity_levels_all_present | PASS | {'High': 600, 'Medium': 733, 'Low': 667} |
| complexity_max_gap | **FAIL** | gap=133 |
| domain_all_present | PASS | {'General Knowledge/Cross-Domain': 501, 'Language & Communication': 500, 'Mathematics & Quantitative': 496, 'Software Engineering  |
| domain_max_gap_le_2pct | PASS | gap=7 |
| complexity_score_matches_label | PASS |  |
| test_types_equal | PASS | {'Mathematical Reasoning': 36, 'Analytical/Logical Reasoning': 36, 'Architecture & System Design': 36, 'Factual Q&A': 36, 'Coding  |
| schema_exact | PASS |  |
| no_source_keys_in_dataset_files | PASS |  |
| task_ids_opaque | PASS |  |
| training_code_has_no_source_or_provenance_refs | PASS | [] |
| every_label_has_at_least_5_train_sources | **FAIL** | {'Factual Q&A': 10, 'Summarization': 7, 'Creative & Open-Ended Generation': 5, 'Mathematical Reasoning': 6, 'Architecture & System |
| max_source_share_le_40pct | **FAIL** | {'Factual Q&A': 0.376, 'Summarization': 0.4, 'Creative & Open-Ended Generation': 0.292, 'Mathematical Reasoning': 0.4, 'Architectu |
| test_sources_disjoint_from_train_sources | PASS | set() |
| test_datasets_disjoint_from_train_datasets | PASS | set() |
| every_label_has_2_or_3_test_sources | PASS | {'Factual Q&A': 2, 'Translation': 2, 'Summarization': 2, 'Coding & Debugging': 3, 'Mathematical Reasoning': 2, 'Analytical/Logical |
| no_exact_duplicates_in_train | PASS | 0 |
| no_near_duplicates_in_train | PASS | 0 |
| no_exact_train_test_leakage | PASS | 0 |
| no_near_train_test_leakage | PASS | 0 |
| no_empty_or_malformed | PASS |  |
| no_email_key_password_patterns | PASS |  |
| no_conflicting_labels | PASS |  |
| all_used_sources_have_recorded_license | PASS | [] |

## 8. Existing pipeline loads and trains on the data

`python sprint4/training/make_embeddings.py`, then `python sprint4/training/train_on_sprint4.py --dimension all --save LogisticRegression` (unmodified Sprint 2 pipeline). Validation = same-source hold-out; test = reserved sources (unseen).

| dimension | model | validation macro-F1 (same sources) | test macro-F1 (unseen sources) | gap | majority baseline |
|---|---|---|---|---|---|
| TYPE | LogisticRegression | 0.919 | 0.806 | +0.113 | 0.028 |
| TYPE | SVM | 0.944 | 0.824 | +0.120 | 0.028 |
| TYPE | RandomForest | 0.897 | 0.696 | +0.201 | 0.028 |
| COMPLEXITY | LogisticRegression | 0.752 | 0.470 | +0.282 | 0.212 |
| COMPLEXITY | SVM | 0.755 | 0.504 | +0.251 | 0.212 |
| COMPLEXITY | RandomForest | 0.675 | 0.467 | +0.207 | 0.212 |
| DOMAIN | LogisticRegression | 0.935 | 0.821 | +0.115 | 0.100 |
| DOMAIN | SVM | 0.955 | 0.874 | +0.081 | 0.100 |
| DOMAIN | RandomForest | 0.935 | 0.750 | +0.186 | 0.100 |

COMPLEXITY per class on unseen sources (LogisticRegression): High F1 0.48 (n=47); Low F1 0.62 (n=107); Medium F1 0.31 (n=134).

These scores are not comparable with the Sprint 3 leave-one-source-out numbers (different data, labels and protocol).

## 9. COMPLEXITY v2 (difficulty features + ordinal check + calibration)

The frozen MiniLM embedding mostly carries topic, not difficulty. v2 adds 14 text-statistic features (length, digits, math/code markers, constraint words, ...) and the 7 NVIDIA prompt-complexity dimensions as **inputs** (never as the label), averages a LogisticRegression and a gradient-boosting model, and temperature-scales the probabilities. Model choice used source-grouped 5-fold cross-validation on the training file only; the reserved test sources were looked at once at the end (`collection/cx_run.py`, `cx_run2.py`, `cx_calibrate.py`; code in `training/complexity_v2.py`, `train_complexity_v2.py`).

| COMPLEXITY model (test = unseen sources) | macro-F1 | accuracy | ECE |
|---|---|---|---|
| frozen embedding + LogReg (baseline) | 0.464 | 0.472 | 0.196 |
| + text statistics | 0.565 | 0.576 | 0.126 |
| + text statistics + NVIDIA dims | 0.583 | 0.594 | 0.133 |
| ordinal (cumulative) LogReg | 0.549 | 0.569 | 0.166 |
| **v2 ensemble, calibrated (final fit on all 2,000 rows)** | **0.625** | **0.653** | **0.073** |

The macro-F1 gain over the baseline is +0.155 (paired bootstrap 95% interval +0.087 to +0.223). Temperature scaling cut the expected calibration error from 0.103 to 0.073. An ordinal formulation alone did not help. Abstain rule (answer only when top probability >= tau):

| target coverage | tau | test coverage | accuracy when answered | macro-F1 when answered |
|---|---|---|---|---|
| 1.0 | 0.000 | 1.00 | 0.653 | 0.625 |
| 0.8 | 0.467 | 0.85 | 0.679 | 0.652 |
| 0.7 | 0.498 | 0.76 | 0.697 | 0.672 |
| 0.6 | 0.529 | 0.68 | 0.713 | 0.687 |
| 0.5 | 0.559 | 0.57 | 0.742 | 0.721 |

Per class (calibrated): Low F1 0.74, Medium F1 0.60, High F1 0.53. High and Medium remain the weakest.
