/* BudgetMind Classification Layer — demo front-end.
   Every number rendered here comes from the classifier backend (POST
   /api/classify, or the in-browser backend in the static build). There are no
   canned results: the staged reveal is purely presentational and never runs
   ahead of the server's actual response. */

(() => {
  "use strict";

  const MAX_CHARS = 8000;
  const DIMENSIONS = ["type", "complexity", "domain"];

  const $ = (id) => document.getElementById(id);

  const form      = $("classify-form");
  const input     = $("prompt");
  const submit    = $("submit");
  const btnLabel  = submit.querySelector(".btn-label");
  const counter   = $("count");
  const formError = $("form-error");

  const pipeline  = $("pipeline");
  const stage     = $("stage");

  const results   = $("results");
  const echo      = $("echo");
  const rows      = $("rows");
  const meta      = $("meta");
  const again     = $("again");

  const errorPanel = $("error-panel");
  const errorText  = $("error-text");

  const build     = $("build");
  const buildText = $("build-text");

  const STAGES = [
    "Reading prompt",
    "Analysing type",
    "Estimating complexity",
    "Identifying domain",
  ];

  // The page talks to the Python server by default. The static (Vercel) build
  // sets window.BudgetMindBackend to run the same encoder and v3.3 weights
  // in the browser instead; see Sprint3/demo_2/browser/.
  const backend = window.BudgetMindBackend || {
    async health() {
      const res = await fetch("/api/health");
      const data = await res.json();
      return res.ok ? data : { ok: false };
    },
    classify: (prompt) => classifyViaServer(prompt),
  };

  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  const reducedMotion =
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* ------------------------------ health ------------------------------ */

  async function checkHealth() {
    try {
      const data = await backend.health((text) => { buildText.textContent = text; });
      if (!data.ok) throw new Error();
      build.dataset.ok = "true";
      buildText.textContent = `${data.model_version} · ${data.encoder}`;
    } catch {
      build.dataset.ok = "false";
      buildText.textContent = "classifiers unavailable";
    }
  }

  /* --------------------------- input plumbing -------------------------- */

  function updateCount() {
    const n = input.value.length;
    counter.textContent = n.toLocaleString("en-US");
    counter.parentElement.classList.toggle("over", n > MAX_CHARS);
  }

  input.addEventListener("input", () => {
    updateCount();
    if (!formError.hidden) formError.hidden = true;
  });

  document.querySelectorAll(".chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      // Fills the box only. No result is shown until the user classifies.
      input.value = chip.dataset.fill;
      updateCount();
      formError.hidden = true;
      input.focus();
      input.setSelectionRange(input.value.length, input.value.length);
    });
  });

  /* ----------------------------- rendering ---------------------------- */

  function svgSlot(dim) {
    return { label: $(`svg-${dim}`) };
  }

  function resetPipeline() {
    DIMENSIONS.forEach((d) => {
      const slot = svgSlot(d);
      if (slot.label) slot.label.textContent = "awaiting prompt";
    });
    delete pipeline.dataset.step;
  }

  function pct(x) {
    return `${(x * 100).toFixed(1)}%`;
  }

  function renderRows(payload) {
    rows.textContent = "";

    payload.results.forEach((r) => {
      const row = document.createElement("div");
      row.className = "row";
      row.dataset.dim = r.dimension;

      const dim = document.createElement("p");
      dim.className = "dim";
      dim.textContent = r.title || r.dimension;

      const body = document.createElement("div");
      const label = document.createElement("p");
      label.className = "label";
      label.textContent = r.label;
      body.appendChild(label);

      if (r.description) {
        const desc = document.createElement("p");
        desc.className = "desc";
        desc.textContent = r.description;
        body.appendChild(desc);
      }
      if (r.routing) {
        const routing = document.createElement("p");
        routing.className = "routing";
        routing.textContent = r.routing;
        body.appendChild(routing);
      }

      const gauge = document.createElement("div");
      gauge.className = "gauge";

      const bar = document.createElement("div");
      bar.className = "bar";
      const fill = document.createElement("span");
      bar.appendChild(fill);

      const figs = document.createElement("div");
      figs.className = "figs";
      const conf = document.createElement("span");
      conf.innerHTML = `confidence <b>${pct(r.confidence)}</b>`;
      const marg = document.createElement("span");
      marg.innerHTML = `margin <b>${pct(r.margin)}</b>`;
      figs.append(conf, marg);

      gauge.append(bar, figs);
      row.append(dim, body, gauge);
      rows.appendChild(row);

      // animate the bar on the next frame so the transition actually runs
      requestAnimationFrame(() => {
        fill.style.width = pct(r.confidence);
      });
    });

    meta.textContent = "";
    const entries = [
      ["models", payload.model_version],
      ["encoder", payload.encoder],
      ["taxonomy", payload.taxonomy_version],
      ["classified", new Date(payload.classified_at).toLocaleTimeString()],
    ];
    entries.forEach(([k, v]) => {
      if (!v) return;
      const dt = document.createElement("dt");
      dt.textContent = k;
      const dd = document.createElement("dd");
      dd.textContent = v;
      meta.append(dt, dd);
    });
  }

  function showError(message) {
    results.hidden = true;
    pipeline.dataset.state = "idle";
    stage.textContent = "";
    errorText.textContent = message;
    errorPanel.hidden = false;
    errorPanel.scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth", block: "nearest" });
  }

  /* ------------------------------- submit ------------------------------ */

  let busy = false;

  async function classify(prompt) {
    return backend.classify(prompt);
  }

  async function classifyViaServer(prompt) {
    const res = await fetch("/api/classify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt }),
    });

    let data = null;
    try {
      data = await res.json();
    } catch {
      throw new Error("The server sent a response the page could not read.");
    }
    if (!res.ok) {
      throw new Error(data && data.error ? data.error : "The classifier could not be reached.");
    }
    return data;
  }

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (busy) return;

    const prompt = input.value.trim();

    if (!prompt) {
      formError.textContent = "Enter a prompt before classifying.";
      formError.hidden = false;
      input.focus();
      return;
    }
    if (prompt.length > MAX_CHARS) {
      formError.textContent =
        `That prompt is ${prompt.length.toLocaleString("en-US")} characters. ` +
        `Trim it to ${MAX_CHARS.toLocaleString("en-US")} or fewer and try again.`;
      formError.hidden = false;
      input.focus();
      return;
    }

    busy = true;
    formError.hidden = true;
    errorPanel.hidden = true;
    results.hidden = true;
    submit.disabled = true;
    btnLabel.textContent = "Classifying…";
    resetPipeline();
    pipeline.dataset.state = "running";

    // The request goes out immediately; the stage captions run alongside it.
    const pending = classify(prompt);
    const step = reducedMotion ? 0 : 150;

    let payload;
    try {
      for (let i = 0; i < STAGES.length; i += 1) {
        stage.textContent = `${STAGES[i]}…`;
        pipeline.dataset.step = String(i + 1);
        if (step) await sleep(step);
      }
      payload = await pending;
    } catch (err) {
      busy = false;
      submit.disabled = false;
      btnLabel.textContent = "Classify prompt";
      showError(err.message || "Something went wrong while classifying.");
      return;
    }

    // Fill the diagram from the real response, never before it arrives.
    payload.results.forEach((r) => {
      const slot = svgSlot(r.dimension);
      if (slot.label) slot.label.textContent = r.label;
    });

    pipeline.dataset.state = "done";
    stage.textContent = "Classified";

    echo.textContent = payload.prompt;
    renderRows(payload);
    results.hidden = false;

    submit.disabled = false;
    btnLabel.textContent = "Classify prompt";
    busy = false;

    results.scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth", block: "start" });
  });

  again.addEventListener("click", () => {
    results.hidden = true;
    pipeline.dataset.state = "idle";
    resetPipeline();
    stage.textContent = "";
    input.select();
    input.focus();
    input.scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth", block: "center" });
  });

  $("error-dismiss").addEventListener("click", () => {
    errorPanel.hidden = true;
    input.focus();
  });

  updateCount();
  checkHealth();
})();
