"""Write results/final_results.json from the result files and the dataset (no hand-typed numbers).

  python sprint4/collection/make_final_results.py        # also runs at the end of make_summary.py

Reads: dataset/*.jsonl, embeddings/*_embeddings.jsonl (split sizes), results/{type,domain}_text_embedding_svm_results.json,
results/{type,domain}_results.json (previous embedding-only models), results/complexity_v2_results.json,
results/complexity_results.json (old pipeline), results/complexity_baselines.json.
Re-run training (training/train_text_embedding_svm.py, training/train_complexity_v2.py, training/train_on_sprint4.py) first when the data changes.
"""
import collections, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
jl = lambda p: [json.loads(l) for l in Path(p).open(encoding="utf-8") if l.strip()]
js = lambda p: json.loads((ROOT / p).read_text(encoding="utf-8"))
r3 = lambda x: round(float(x), 3)


def per_class(items):
    return {c["label"]: r3(c["f1"]) for c in items}


def main() -> dict:
    train, test = jl(ROOT / "dataset/train.jsonl"), jl(ROOT / "dataset/test.jsonl")
    prov = jl(ROOT / "audit_private/provenance_train.jsonl") + jl(ROOT / "audit_private/provenance_test.jsonl")
    n_val = len(jl(ROOT / "embeddings/validation_embeddings.jsonl"))
    tc = collections.Counter(r["type"] for r in train)
    out = {
        "dataset": "sprint4 (dataset/train.jsonl + dataset/test.jsonl), rebalanced, text-only complexity labels, DOMAIN re-read from text",
        "rows": len(train) + len(test),
        "sources": len({p["source"] for p in prov}),
        "splits": {"train": len(train) - n_val, "validation": n_val, "test": len(test)},
        "label_balance_train": {
            "type": f"{next(iter(tc.values()))} each" if len(set(tc.values())) == 1 else dict(tc),
            "complexity": {k: collections.Counter(r["complexity"] for r in train)[k] for k in ("Low", "Medium", "High")},
            "domain": dict(collections.Counter(r["domain"] for r in train).most_common()),
        },
    }
    for d in ("type", "domain"):
        n, old = js(f"results/{d}_text_embedding_svm_results.json"), js(f"results/{d}_results.json")["candidates"]
        out[d] = {
            "model": "MiniLM embedding + TF-IDF, calibrated linear SVM (needs the text as well as the embedding)",
            "test_accuracy": r3(n["test_accuracy"]),
            "random_macro_f1": r3(n["validation_macro_f1"]),
            "grouped_macro_f1": r3(n["test_macro_f1"]),
            "calibration_error_ece": r3(n["test_ece"]),
            "grouped_per_class_f1": per_class(n["per_class"]),
            "previous_embedding_only": {"logreg_grouped_macro_f1": r3(old["LogisticRegression"]["random_protocol"]["test_macro_f1"]),
                                        "svm_grouped_macro_f1": r3(old["SVM"]["random_protocol"]["test_macro_f1"])},
        }
    v = js("results/complexity_v2_results.json"); t = v["test"]
    out["complexity"] = {
        "model": "v2: LogReg + gradient boosting on text statistics + NVIDIA scores + embedding, temperature-calibrated",
        "test_accuracy": r3(t["accuracy"]), "grouped_macro_f1": r3(t["macro_f1"]),
        "grouped_per_class_f1": {k: r3(t["per_class_f1"][k]) for k in ("High", "Low", "Medium")},
        "calibration_error_ece": r3(t["ece_calibrated"]),
        "answer_only_when_confident": {f"coverage_{round(a['test_coverage'] * 100)}pct": {"accuracy": r3(a["accuracy_when_answered"])}
                                       for k, a in v["abstain"].items() if k != "1.0"},
    }
    oc = js("results/complexity_results.json")["candidates"]["LogisticRegression"]["random_protocol"]
    out["complexity_old_pipeline"] = {"test_accuracy": r3(oc["test_accuracy"]), "random_macro_f1": r3(oc["validation_macro_f1"]), "grouped_macro_f1": r3(oc["test_macro_f1"]),
                                      "grouped_per_class_f1": {c["label"]: r3(c["f1"]) for c in sorted(oc["per_class"], key=lambda c: c["label"])}}
    b = js("results/complexity_baselines.json")
    f1 = lambda prefix: r3(next(x["macro_f1"] for k, x in b.items() if k.startswith(prefix)))
    rule = f1("NVIDIA score + two cut points")
    out["acceptance_gate"] = {
        "model_macro_f1": r3(t["macro_f1"]), "rule_macro_f1": rule, "rule": "NVIDIA score with two cut points tuned on train (strongest simple rule that does not use TYPE)",
        "margin": r3(t["macro_f1"] - rule), "verdict": "PASS" if t["macro_f1"] > rule else "FAIL",
        "weaker_baselines": {"majority class": f1("majority class"), "TYPE only": f1("TYPE only"), "prompt length only": f1("prompt length only"),
                             "frozen embedding + LogReg": f1("frozen embedding + LogReg"), "text statistics + NVIDIA, no embedding": f1("hand + NVIDIA features only")},
    }
    (ROOT / "results/final_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    o = main()
    print("results/final_results.json written:", {k: o[k] for k in ("rows", "sources", "splits")})
