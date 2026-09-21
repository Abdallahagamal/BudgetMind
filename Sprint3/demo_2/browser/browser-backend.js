/* In-browser backend for the static (Vercel) build of the demo.

   Does in the browser exactly what inference.py does on the server:

     prompt -> all-MiniLM-L6-v2, mean pooling, L2 normalize   (384-d)
            -> softmax(W x + b) for each v3.3 LogisticRegression
            -> winning label, confidence, margin to runner-up

   W and b are the fitted coef_ / intercept_ of the three .pkl classifiers,
   exported unchanged to models.json by build_web.py. The encoder is the ONNX
   export of the same model at full precision (fp32); quantized variants flip
   labels on some prompts, so they are not used.

   Sets window.BudgetMindBackend, which app.js picks up instead of the HTTP API.
   This file must load before app.js. */

const TRANSFORMERS_URL =
  "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1/dist/transformers.min.js";
const ENCODER_ID = "Xenova/all-MiniLM-L6-v2";
const ENCODER_REVISION = "751bff37182d3f1213fa05d7196b954e230abad9";
const MAX_TOKENS = 256;  // SentenceTransformer("all-MiniLM-L6-v2").max_seq_length
const SEP_ID = 102n;
const MAX_PROMPT_CHARS = 8000;

let loading = null;

function load(onStatus) {
  if (loading) return loading;
  loading = (async () => {
    const [bundle, lib] = await Promise.all([
      fetch("models.json").then((r) => {
        if (!r.ok) throw new Error("models.json missing");
        return r.json();
      }),
      import(TRANSFORMERS_URL),
    ]);
    lib.env.allowLocalModels = false;
    const opts = { revision: ENCODER_REVISION };
    const tokenizer = await lib.AutoTokenizer.from_pretrained(ENCODER_ID, opts);
    const model = await lib.AutoModel.from_pretrained(ENCODER_ID, {
      ...opts,
      dtype: "fp32",
      progress_callback: (p) => {
        if (p.status === "progress" && p.file.endsWith(".onnx")) {
          onStatus(`loading encoder… ${Math.round(p.progress)}%`);
        }
      },
    });
    return { bundle, tokenizer, model };
  })();
  loading.catch(() => { loading = null; });
  return loading;
}

async function embed(tokenizer, model, text) {
  const inputs = tokenizer(text, { truncation: true, max_length: MAX_TOKENS });
  // transformers.js truncation drops the closing [SEP]; the Python tokenizer
  // keeps it. Restore it so long prompts embed identically.
  const ids = inputs.input_ids.data;
  if (ids.length === MAX_TOKENS && ids[ids.length - 1] !== SEP_ID) {
    ids[ids.length - 1] = SEP_ID;
  }
  const { last_hidden_state: h } = await model(inputs);
  const [, T, D] = h.dims;
  const mask = inputs.attention_mask.data;
  const v = new Float64Array(D);
  let n = 0;
  for (let t = 0; t < T; t += 1) {
    if (!Number(mask[t])) continue;
    n += 1;
    for (let d = 0; d < D; d += 1) v[d] += h.data[t * D + d];
  }
  let norm = 0;
  for (let d = 0; d < D; d += 1) { v[d] /= n; norm += v[d] * v[d]; }
  norm = Math.sqrt(norm);
  for (let d = 0; d < D; d += 1) v[d] /= norm;
  return v;
}

// predict_with_margin() from Sprint2/src/task_profile.py.
function predict(clf, x) {
  const z = clf.coef.map((w, k) => {
    let s = clf.intercept[k];
    for (let i = 0; i < w.length; i += 1) s += w[i] * x[i];
    return s;
  });
  const max = Math.max(...z);
  const e = z.map((v) => Math.exp(v - max));
  const total = e.reduce((a, b) => a + b, 0);
  const p = e.map((v) => v / total);
  const order = [...p.keys()].sort((a, b) => p[b] - p[a]);
  const top = p[order[0]];
  return {
    label: clf.classes[order[0]],
    confidence: top,
    margin: top - (order.length > 1 ? p[order[1]] : 0),
  };
}

window.BudgetMindBackend = {
  async health(onStatus) {
    onStatus("loading encoder…");
    const { bundle } = await load(onStatus);
    return { ok: true, model_version: bundle.model_version, encoder: bundle.encoder };
  },

  async classify(prompt) {
    const text = (prompt || "").trim();
    if (!text) throw new Error("Enter a prompt before classifying.");
    if (text.length > MAX_PROMPT_CHARS) {
      throw new Error(
        `The prompt is ${text.length.toLocaleString("en-US")} characters; ` +
        `the limit is ${MAX_PROMPT_CHARS.toLocaleString("en-US")}.`);
    }
    let loaded;
    try {
      loaded = await load(() => {});
    } catch {
      throw new Error(
        "The text encoder could not be loaded. Check your connection and reload the page.");
    }
    const { bundle, tokenizer, model } = loaded;
    let x;
    try {
      x = await embed(tokenizer, model, text);
    } catch {
      throw new Error("That prompt could not be turned into a vector. Try rephrasing it.");
    }
    return {
      prompt: text,
      model_version: bundle.model_version,
      encoder: bundle.encoder,
      taxonomy_version: bundle.taxonomy_version,
      classified_at: new Date().toISOString(),
      results: ["type", "complexity", "domain"].map((dimension) => {
        const r = predict(bundle.classifiers[dimension], x);
        return {
          dimension,
          ...bundle.dimensions[dimension],
          ...r,
          description: bundle.descriptions[dimension][r.label] ?? null,
        };
      }),
    };
  },
};
