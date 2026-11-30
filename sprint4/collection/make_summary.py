"""Write reports/summary_metrics.json from the result files (no hand-typed numbers)."""
import collections, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
jl = lambda p: [json.loads(l) for l in Path(p).open(encoding="utf-8")]
ptr, pte = jl(ROOT / "audit_private/provenance_train.jsonl"), jl(ROOT / "audit_private/provenance_test.jsonl")
out = {"dataset": "sprint4 (dataset/train.jsonl + dataset/test.jsonl), rebalanced with extra hard sources", "rows": len(ptr) + len(pte),
       "sources": len({p["source"] for p in ptr} | {p["source"] for p in pte}), "train_sources": len({p["source"] for p in ptr}),
       "test_sources": len({p["source"] for p in pte}), "splits": {"train": 1800, "validation": 200, "test": len(pte)},
       "label_balance_train": {"complexity": dict(collections.Counter(p["complexity"] for p in ptr)), "domain": dict(collections.Counter(p["domain"] for p in ptr)), "type": "250 each"},
       "metric_notes": {"random_macro_f1": "validation split: 10% hold-out of the training file, same sources as training",
                        "grouped_macro_f1": "test split: reserved sources never used in training (unseen sources); test COMPLEXITY is natural, not balanced",
                        "model": "LogisticRegression on MiniLM embeddings (the saved model) for TYPE/DOMAIN; COMPLEXITY has the old pipeline and v2"}}
for d in ("type", "complexity", "domain"):
    R = json.loads((ROOT / f"results/{d}_results.json").read_text(encoding="utf-8"))["candidates"]
    r, s = R["LogisticRegression"]["random_protocol"], R["SVM"]["random_protocol"]
    key = "complexity_old_pipeline" if d == "complexity" else d
    out[key] = {"test_accuracy": r["test_accuracy"], "random_macro_f1": r["validation_macro_f1"], "grouped_macro_f1": r["test_macro_f1"],
                "grouped_per_class_f1": {c["label"]: c["f1"] for c in r["per_class"]},
                "svm": {"test_accuracy": s["test_accuracy"], "random_macro_f1": s["validation_macro_f1"], "grouped_macro_f1": s["test_macro_f1"]}}
for d in ("type", "domain"):                      # MiniLM + TF-IDF calibrated linear SVM (training/train_text_embedding_svm.py); needs the text, not only the embedding
    f = ROOT / f"results/{d}_text_embedding_svm_results.json"
    if f.exists():
        x = json.loads(f.read_text(encoding="utf-8"))
        out[d]["text_embedding_svm"] = {"model": x["model"], "test_accuracy": x["test_accuracy"], "grouped_macro_f1": x["test_macro_f1"], "ece": x["test_ece"],
                                        "grouped_per_class_f1": {c["label"]: c["f1"] for c in x["per_class"]}}
v = json.loads((ROOT / "results/complexity_v2_results.json").read_text(encoding="utf-8")); t = v["test"]
out["complexity"] = {"model": v["model"], "test_accuracy": t["accuracy"], "grouped_macro_f1": t["macro_f1"], "balanced_accuracy": t["balanced_accuracy"],
                     "ece_raw": t["ece_raw"], "ece_calibrated": t["ece_calibrated"], "grouped_per_class_f1": t["per_class_f1"], "abstain": v["abstain"]}
b = json.loads((ROOT / "results/complexity_baselines.json").read_text(encoding="utf-8"))
rule = b["NVIDIA score + two cut points tuned on train (the old round-1 labeller)"]["macro_f1"]
out["acceptance_gate"] = {"model_macro_f1": t["macro_f1"], "rule_macro_f1": rule, "margin": t["macro_f1"] - rule, "verdict": "PASS" if t["macro_f1"] > rule else "FAIL",
                          "rule": "NVIDIA score with two cut points tuned on train (strongest simple rule that does not use TYPE)",
                          "other_baselines_test_macro_f1": {k: round(x["macro_f1"], 3) for k, x in b.items()}}
(ROOT / "reports/summary_metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: out[k] for k in ("label_balance_train", "complexity", "acceptance_gate")}, indent=1)[:2500])


import make_final_results
make_final_results.main()        # keeps results/final_results.json in step with the result files
print("results/final_results.json refreshed")
