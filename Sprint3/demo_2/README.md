# BudgetMind Classification Layer — demo

A small web demo of the classification layer: you type a prompt, and the three
trained BudgetMind classifiers label it by **type**, **complexity** and **domain**,
with the confidence and decision margin each classifier actually produced.

Every prediction on the page is computed live. Nothing is hardcoded, cached,
pre-computed or simulated. The local server calls the same Sprint 2 inference
code the pipeline uses; the public version reproduces it in the browser (see
below).

## Running it

```bash
python3 Sprint3/demo_2/server.py            # http://127.0.0.1:8000
python3 Sprint3/demo_2/server.py --port 8077 --host 0.0.0.0
```

The encoder and the three classifiers are loaded once at start-up, so the first
page load is ready to classify immediately. Warm requests take roughly 120 ms.

## Public version (Vercel)

Live at **https://budgetmind-demo.vercel.app**.

Vercel cannot run the Python server (torch + sentence-transformers is far over
its function size limit), so the public build runs inference in the visitor's
browser instead:

- the same `all-MiniLM-L6-v2` encoder, as its full-precision ONNX export via
  transformers.js, pinned to a fixed revision;
- the three v3.3 classifiers as their fitted `coef_` / `intercept_`, exported
  unchanged to `models.json` and applied as softmax(Wx + b).

On 22 test prompts (the seven examples plus fifteen others, including long and
non-English ones) it matches the Python server on every label, with confidence
and margin within 0.00005. The quantized encoder variants do not match (they
flip labels), so they are not used. The first visit downloads the ~90 MB encoder
once; browsers cache it after that.

```bash
python3 Sprint3/demo_2/build_web.py          # writes Sprint3/demo_2/web/
cd Sprint3/demo_2/web && vercel deploy --prod
```

## Models used

| Dimension  | File                                                     | Classes |
|------------|----------------------------------------------------------|---------|
| type       | `Sprint3/dataset_v3/models_v3_3/type_classifier_v3_3.pkl`       | 8 |
| complexity | `Sprint3/dataset_v3/models_v3_3/complexity_classifier_v3_3.pkl` | 3 |
| domain     | `Sprint3/dataset_v3/models_v3_3/domain_classifier_v3_3.pkl`     | 4 |

All three are `LogisticRegression(C=1.0, class_weight="balanced")` fit on
384-dimensional embeddings. The label lists shown by `/api/health` are read off
the loaded models' `classes_`, not written down anywhere in the demo.

## How inference works

```
prompt text
   │  all-MiniLM-L6-v2, normalize_embeddings=True        (same recipe as
   ▼                                                      dataset_v3/src/make_embeddings.py)
384-d unit vector
   │  ClassificationService.classify()                   (Sprint2/src/service)
   ▼  → build_task_profile() → predict_with_margin()     (Sprint2/src/task_profile.py)
type + complexity + domain, each with confidence and margin
```

`confidence` is the winning class probability; `margin` is that probability minus
the runner-up's. A low margin means the classifier nearly chose something else.

## Layout

| File              | Role |
|-------------------|------|
| `inference.py`    | Model/encoder loading and text → embedding → prediction. The only new logic. |
| `descriptions.py` | Presentation-only label explanations, taken from the Sprint 1 taxonomy guidelines. |
| `server.py`       | Starlette routes and error handling. |
| `static/`         | `index.html`, `style.css`, `app.js` — the UI. |
| `browser/`        | `browser-backend.js` — in-browser inference for the public build. |
| `build_web.py`    | Builds the public site into `web/` (generated, not committed). |

## API

- `GET /api/health` — readiness, model version, encoder, and the real label space.
- `POST /api/classify` — `{"prompt": "..."}` → three predictions.

Errors come back as `{"error": "<plain sentence>"}`. Stack traces are logged to
the server console and never sent to the browser.

## Dependencies

No new ones. The demo uses `starlette` and `uvicorn` (already installed),
plus `sentence-transformers`, `scikit-learn`, `joblib` and `numpy`, which the
training pipeline already requires.

## Example prompts

The page ships seven: a factual question, a translation, a concurrency bug
report, a train word problem, a multi-region system design, a poem, and a
full-article summarization request. Clicking one only fills the input box;
nothing is classified until you press the button.

The summarization example is deliberately a **long document**, because that is
what Summarization looks like in the training data — those rows have a median
length of 2,837 characters against a dataset-wide median of 113. A one-line
"summarise this" instruction is out of distribution and the classifier is
correspondingly unsure of it (~0.44 confidence, against ~0.70 for a realistic
document). That is a property of the input, not a bug in the demo.

## Limitations

- Predictions reflect the v3.3 training distribution. Prompts unlike anything in
  the dataset get low-margin, unreliable labels — the margin figure is there so
  you can see when that happens.
- Complexity is the hardest of the three dimensions and remains partially
  confounded with type; see `Sprint3/dataset_v3/AUDIT_REPORT.md`.
- **Summarization is the weakest TYPE class.** Under the RANDOM split it scores
  F1 0.824, but under grouped leave-one-source-out it drops to **0.242** against
  a macro-F1 of 0.543 — the classifier has partly learned the house style of
  BillSum and CNN/DailyMail rather than the act of summarizing. Expect it to be
  unreliable on documents that look nothing like those corpora. Using a
  realistic long document raises demo confidence but does not fix this.
- Prompts are capped at 8,000 characters. The encoder truncates long inputs to
  its own token window regardless, so very long prompts are judged on their opening.
