"""Run the NVIDIA Prompt Task and Complexity Classifier (taxonomy v2.1, Section 3.1) over a JSONL file.

  python score_complexity.py <in.jsonl> <out.jsonl>        # in rows need a "text" field

Writes every row back with the raw NVIDIA outputs (nv_*) plus the BudgetMind complexity_score
(Section 2.2.2). Model: nvidia/prompt-task-and-complexity-classifier (NVIDIA Open Model License).
Model-card inference code is reproduced below (padding is dynamic; mean pooling is mask-aware so
the result is identical to padding to 512).
"""
from __future__ import annotations
import json, sys
import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin
from transformers import AutoConfig, AutoModel, AutoTokenizer

MID = "nvidia/prompt-task-and-complexity-classifier"


class MeanPooling(nn.Module):
    def forward(self, last_hidden_state, attention_mask):
        m = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        return torch.sum(last_hidden_state * m, 1) / torch.clamp(m.sum(1), min=1e-9)


class MulticlassHead(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.fc = nn.Linear(input_size, num_classes)

    def forward(self, x):
        return self.fc(x)


class CustomModel(nn.Module, PyTorchModelHubMixin):
    def __init__(self, target_sizes, task_type_map, weights_map, divisor_map):
        super().__init__()
        self.backbone = AutoModel.from_pretrained("microsoft/DeBERTa-v3-base")
        self.target_sizes = target_sizes.values()
        self.task_type_map, self.weights_map, self.divisor_map = task_type_map, weights_map, divisor_map
        self.heads = [MulticlassHead(self.backbone.config.hidden_size, sz) for sz in self.target_sizes]
        for i, head in enumerate(self.heads):
            self.add_module(f"head_{i}", head)
        self.pool = MeanPooling()

    def compute_results(self, preds, target, decimal=4):
        if target == "task_type":
            top2 = torch.topk(preds, k=2, dim=1).indices
            probs = torch.softmax(preds, dim=1).gather(1, top2)
            top2l, probl = top2.detach().cpu().tolist(), probs.detach().cpu().tolist()
            names = [[self.task_type_map[str(i)] for i in s] for s in top2l]
            pr = [[round(v, 3) for v in s] for s in probl]
            for c, s in enumerate(pr):
                if s[1] < 0.1:
                    names[c][1] = "NA"
            return [s[0] for s in names], [s[1] for s in names], [s[0] for s in pr]
        p = torch.softmax(preds, dim=1)
        w = np.array(self.weights_map[target])
        scores = np.sum(np.array(p.detach().cpu()) * w, axis=1) / self.divisor_map[target]
        scores = [round(float(v), decimal) for v in scores]
        if target == "number_of_few_shots":
            scores = [x if x >= 0.05 else 0 for x in scores]
        return scores

    def forward(self, batch):
        out = self.backbone(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        pooled = self.pool(out.last_hidden_state, batch["attention_mask"])
        lg = [h(pooled) for h in self.heads]
        r = {}
        r["task_type_1"], r["task_type_2"], r["task_type_prob"] = self.compute_results(lg[0], "task_type")
        for i, k in ((1, "creativity_scope"), (2, "reasoning"), (3, "contextual_knowledge"), (4, "number_of_few_shots"),
                     (5, "domain_knowledge"), (7, "constraint_ct")):
            r[k] = self.compute_results(lg[i], k)
        return r


def load():
    # The model repo's config.json has no `model_type`, which current transformers rejects in
    # AutoConfig; the mixin reads the init kwargs (target_sizes, task_type_map, ...) from it directly.
    tok = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base")   # same SentencePiece vocab as the NVIDIA repo
    model = CustomModel.from_pretrained(MID)
    model.eval()
    return tok, model


def budgetmind_score(r):  # Section 2.2.2
    return round(0.30 * r["reasoning"] + 0.25 * r["domain_knowledge"] + 0.20 * r["constraint_ct"]
                 + 0.15 * r["creativity_scope"] + 0.10 * r["contextual_knowledge"], 4)


def nvidia_score(r):
    return round(0.35 * r["creativity_scope"] + 0.25 * r["reasoning"] + 0.15 * r["constraint_ct"]
                 + 0.15 * r["domain_knowledge"] + 0.05 * r["contextual_knowledge"] + 0.05 * r["number_of_few_shots"], 5)


def score_texts(texts, token_budget=1536, max_bs=16):
    """Token-budget batching, length-sorted, GPU when available. Same maths as the model card."""
    tok, model = load()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)
    print("  device:", dev, flush=True)
    lens = [len(x) for x in tok(texts, add_special_tokens=True, truncation=True, max_length=512)["input_ids"]]
    order = sorted(range(len(texts)), key=lambda i: lens[i])
    res = [None] * len(texts)
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) >= max_bs or lens[i] * (len(cur) + 1) > token_budget):
            batches.append(cur); cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    def run(idx):
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, truncation=True, max_length=512, add_special_tokens=True)
        enc = {k: v.to(dev) for k, v in enc.items()}
        try:
            out = model(enc)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(idx) == 1:
                raise
            h = len(idx) // 2
            run(idx[:h]); run(idx[h:])
            return
        for j, i in enumerate(idx):
            row = {k: out[k][j] for k in out}
            row["n_tokens"] = int(enc["attention_mask"][j].sum())
            res[i] = row

    with torch.no_grad():
        for b, idx in enumerate(batches):
            run(idx)
            if b % 25 == 0:
                print(f"  batch {b + 1}/{len(batches)}", flush=True)
    return res


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
    scored = score_texts([r["text"] for r in rows])
    with open(dst, "w", encoding="utf-8") as f:
        for r, s in zip(rows, scored):
            r.update({"nv_" + k: v for k, v in s.items()})
            r["complexity_score"] = budgetmind_score(s)
            r["nv_prompt_complexity_score"] = nvidia_score(s)
            r["nvidia_truncated"] = s["n_tokens"] >= 512
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("done", len(rows))
