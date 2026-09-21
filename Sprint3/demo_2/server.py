"""Minimal inference API + static host for the BudgetMind classification demo.

Built on Starlette + uvicorn, both already present in the environment, so the
demo introduces no new runtime dependency beyond the encoder that Sprint 1
already uses.

    python Sprint3/demo_2/server.py            # http://127.0.0.1:8000

Routes
    GET  /                 the demo page
    GET  /api/health       readiness + the real label space read off the models
    POST /api/classify     {"prompt": "..."} -> three predictions
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from descriptions import describe, dimension_meta
from inference import (
    DemoInferenceError,
    EmbeddingFailed,
    EncoderUnavailable,
    ModelsUnavailable,
    engine,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("budgetmind.demo")

HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"

# User-facing copy for each failure. Never surface a traceback.
FRIENDLY = {
    EncoderUnavailable: (
        503, "The text encoder could not be loaded. Install it with "
             "`pip install sentence-transformers` and restart the demo."),
    ModelsUnavailable: (
        503, "The trained classifiers could not be loaded. Check that "
             "Sprint3/dataset_v3/models_v3_3 contains the three .pkl files."),
    EmbeddingFailed: (
        500, "That prompt could not be turned into a vector. Try rephrasing it."),
}


async def index(request: Request) -> FileResponse:
    return FileResponse(STATIC / "index.html")


async def health(request: Request) -> JSONResponse:
    try:
        labels = engine.label_space()
    except DemoInferenceError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=503)
    return JSONResponse({
        "ok": True,
        "ready": engine.is_ready(),
        "model_version": "v3.3",
        "encoder": "all-MiniLM-L6-v2",
        "labels": labels,
    })


async def classify(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse(
            {"error": "The request body was not valid JSON."}, status_code=400)

    prompt = (payload or {}).get("prompt", "")
    if not isinstance(prompt, str) or not prompt.strip():
        return JSONResponse(
            {"error": "Enter a prompt before classifying."}, status_code=400)

    try:
        result = engine.classify(prompt)
    except tuple(FRIENDLY) as exc:
        status, message = FRIENDLY[type(exc)]
        logger.exception("classification failed")
        return JSONResponse({"error": message}, status_code=status)
    except DemoInferenceError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception:
        logger.exception("unexpected classification failure")
        return JSONResponse(
            {"error": "Something went wrong while classifying. Please try again."},
            status_code=500)

    return JSONResponse({
        "prompt": result.prompt,
        "model_version": result.model_version,
        "encoder": result.encoder,
        "taxonomy_version": result.taxonomy_version,
        "classified_at": result.classified_at,
        "results": [
            {
                "dimension": r.dimension,
                **dimension_meta(r.dimension),
                "label": r.label,
                "confidence": round(r.confidence, 4),
                "margin": round(r.margin, 4),
                "description": describe(r.dimension, r.label),
            }
            for r in result.results
        ],
    })


app = Starlette(
    routes=[
        Route("/", index),
        Route("/api/health", health),
        Route("/api/classify", classify, methods=["POST"]),
        Mount("/static", StaticFiles(directory=str(STATIC)), name="static"),
    ]
)


def main() -> int:
    p = argparse.ArgumentParser(description="Run the BudgetMind classification demo.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-warmup", action="store_true",
                   help="Skip loading models at startup (first request will be slower).")
    a = p.parse_args()
    if not a.no_warmup:
        logger.info("warming up encoder and v3.3 classifiers…")
        try:
            engine.warm_up()
            logger.info("ready")
        except DemoInferenceError as exc:
            logger.error("warm-up failed: %s", exc)
            logger.error("the server will still start and show a friendly error")
    logger.info("demo at http://%s:%d", a.host, a.port)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
