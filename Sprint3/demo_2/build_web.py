"""Build the static (Vercel) version of the demo into ``Sprint3/demo_2/web``.

The Python server cannot run on Vercel — torch + sentence-transformers is far
over the serverless size limit — so the static build does inference in the
browser instead (see ``browser/browser-backend.js``). This script:

  * exports each v3.3 classifier's fitted ``classes_``, ``coef_`` and
    ``intercept_`` unchanged to ``models.json``, with the label descriptions;
  * copies the UI from ``static/`` and wires in the browser backend.

    python3 Sprint3/demo_2/build_web.py
    cd Sprint3/demo_2/web && vercel deploy --prod     # https://budgetmind-demo.vercel.app
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import joblib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from descriptions import DIMENSIONS, LABELS  # noqa: E402
from inference import ENCODER_NAME, MODEL_DIR, MODEL_FILES, SPRINT2_SRC  # noqa: E402

sys.path.insert(0, str(SPRINT2_SRC))
from task_profile import TAXONOMY_VERSION  # noqa: E402

STATIC = HERE / "static"
OUT = HERE / "web"


def export_models() -> dict:
    classifiers = {}
    for dimension, filename in MODEL_FILES.items():
        model = joblib.load(MODEL_DIR / filename)
        if model.coef_.shape[0] != len(model.classes_):
            raise SystemExit(f"{filename}: expected a multinomial model")
        classifiers[dimension] = {
            "classes": [str(c) for c in model.classes_],
            "coef": model.coef_.tolist(),
            "intercept": model.intercept_.tolist(),
        }
    return {
        "model_version": "v3.3",
        "encoder": ENCODER_NAME,
        "taxonomy_version": TAXONOMY_VERSION,
        "classifiers": classifiers,
        "dimensions": DIMENSIONS,
        "descriptions": LABELS,
    }


def patch(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f"index.html changed; could not find: {old!r}")
    return text.replace(old, new)


def build_index() -> str:
    html = (STATIC / "index.html").read_text()
    html = patch(html, '<link rel="stylesheet" href="/static/style.css">',
                 '<meta name="description" content="Type a prompt and watch the BudgetMind '
                 'classifiers label it by type, complexity and domain.">\n'
                 '<link rel="stylesheet" href="style.css">')
    html = patch(html, '<script src="/static/app.js"></script>',
                 '<script src="browser-backend.js"></script>\n<script src="app.js"></script>')
    html = patch(html, "Nothing here is\n      hardcoded, cached or simulated.",
                 "Nothing here is\n      hardcoded or simulated: the encoder runs in your browser "
                 "and the\n      classifier weights are the fitted v3.3 coefficients, exported unchanged.")
    return html


def main() -> None:
    OUT.mkdir(exist_ok=True)
    # Clear the previous build but keep .vercel, which links the folder to
    # the budgetmind-demo project.
    for old in OUT.iterdir():
        if old.name == ".vercel":
            continue
        shutil.rmtree(old) if old.is_dir() else old.unlink()
    # Never upload the token file `vercel link` / `vercel env pull` writes.
    (OUT / ".vercelignore").write_text(".env*\n.vercel\n")
    (OUT / "index.html").write_text(build_index())
    shutil.copy(STATIC / "style.css", OUT / "style.css")
    shutil.copy(STATIC / "app.js", OUT / "app.js")
    shutil.copy(HERE / "browser" / "browser-backend.js", OUT / "browser-backend.js")
    (OUT / "models.json").write_text(json.dumps(export_models()))
    print(f"built {OUT}")


if __name__ == "__main__":
    main()
