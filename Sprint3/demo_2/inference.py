"""Inference for the BudgetMind classification demo.

Reuses the Sprint 2 classification layer rather than reimplementing it:

  * ``Sprint2/src/task_profile.py``  -> predict_with_margin / build_task_profile
  * ``Sprint2/src/service/``         -> ClassificationService (validation, typed errors)

The one thing Sprint 2 does not do is turn *text* into an embedding — during
training that came from a batch job. This module adds exactly that step, using
the same encoder and the same settings as
``Sprint3/dataset_v3/src/make_embeddings.py``:

    all-MiniLM-L6-v2 · normalize_embeddings=True · 384-dim

Models are the finalized v3.3 classifiers in ``Sprint3/dataset_v3/models_v3_3``.
Nothing here trains, modifies or rewrites a model or the dataset.
"""
from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SPRINT2_SRC = ROOT / "Sprint2" / "src"
for _p in (str(SPRINT2_SRC), str(SPRINT2_SRC / "service")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import joblib  # noqa: E402

from task_profile import TaskProfile  # noqa: E402  (Sprint 2)
from classification_service import (  # noqa: E402  (Sprint 2)
    ClassificationService,
    ClassificationServiceError,
    LoadedModels,
)

logger = logging.getLogger("budgetmind.demo.inference")

MODEL_DIR = ROOT / "Sprint3" / "dataset_v3" / "models_v3_3"
MODEL_FILES = {
    "type": "type_classifier_v3_3.pkl",
    "complexity": "complexity_classifier_v3_3.pkl",
    "domain": "domain_classifier_v3_3.pkl",
}
ENCODER_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
MAX_PROMPT_CHARS = 8000


class DemoInferenceError(Exception):
    """Anything that stops the demo from producing a classification."""


class EncoderUnavailable(DemoInferenceError):
    """The sentence-transformer encoder could not be loaded."""


class ModelsUnavailable(DemoInferenceError):
    """One or more of the three v3.3 classifiers could not be loaded."""


class EmbeddingFailed(DemoInferenceError):
    """The prompt could not be encoded into a usable vector."""


@dataclass(frozen=True)
class DimensionResult:
    dimension: str
    label: str
    confidence: float
    margin: float


@dataclass(frozen=True)
class Classification:
    prompt: str
    results: list[DimensionResult]
    classified_at: str
    taxonomy_version: str
    model_version: str = "v3.3"
    encoder: str = ENCODER_NAME


class ClassificationEngine:
    """Loads the encoder and the three v3.3 classifiers once, then classifies text.

    The encoder and models are loaded lazily on first use so that importing this
    module (or starting the server) stays fast and a missing dependency surfaces
    as a friendly error rather than an import crash.
    """

    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = Path(model_dir) if model_dir else MODEL_DIR
        self._encoder: Any | None = None
        self._service: ClassificationService | None = None
        self._labels: dict[str, list[str]] | None = None

    # -- loading ---------------------------------------------------------- #

    def _load_encoder(self) -> Any:
        if self._encoder is not None:
            return self._encoder
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise EncoderUnavailable(
                "sentence-transformers is not installed. Install it with: "
                "pip install sentence-transformers"
            ) from exc
        try:
            logger.info("loading encoder %s", ENCODER_NAME)
            self._encoder = SentenceTransformer(ENCODER_NAME)
        except Exception as exc:
            raise EncoderUnavailable(
                f"could not load the {ENCODER_NAME} encoder"
            ) from exc
        return self._encoder

    def _load_service(self) -> ClassificationService:
        if self._service is not None:
            return self._service
        loaded: dict[str, Any] = {}
        for dimension, filename in MODEL_FILES.items():
            path = self._model_dir / filename
            if not path.exists():
                raise ModelsUnavailable(f"missing classifier: {path}")
            try:
                loaded[dimension] = joblib.load(path)
            except Exception as exc:
                raise ModelsUnavailable(f"could not load {path.name}") from exc
        models = LoadedModels(
            type_model=loaded["type"],
            complexity_model=loaded["complexity"],
            domain_model=loaded["domain"],
        )
        # Sprint 2's service accepts pre-loaded models, so its filename
        # convention does not have to match ours and nothing there changes.
        self._service = ClassificationService(models=models)
        self._labels = {
            d: [str(c) for c in loaded[d].classes_] for d in MODEL_FILES
        }
        logger.info("loaded v3.3 classifiers from %s", self._model_dir)
        return self._service

    def warm_up(self) -> None:
        """Load everything now so the first request is not slow."""
        self._load_service()
        self._load_encoder()

    # -- introspection ---------------------------------------------------- #

    def label_space(self) -> dict[str, list[str]]:
        """The real classes each model can emit, read from the models."""
        self._load_service()
        return dict(self._labels or {})

    def is_ready(self) -> bool:
        return self._service is not None and self._encoder is not None

    # -- inference -------------------------------------------------------- #

    def embed(self, text: str) -> np.ndarray:
        encoder = self._load_encoder()
        try:
            vec = encoder.encode(
                [text], batch_size=1, normalize_embeddings=True,
                show_progress_bar=False,
            )[0]
        except Exception as exc:
            raise EmbeddingFailed("could not encode the prompt") from exc
        vec = np.asarray(vec, dtype=np.float64)
        if vec.shape != (EMBEDDING_DIM,) or not np.isfinite(vec).all():
            raise EmbeddingFailed(
                f"encoder returned an unusable vector of shape {vec.shape}"
            )
        return vec

    def classify(self, prompt: str, task_id: str = "demo") -> Classification:
        text = (prompt or "").strip()
        if not text:
            raise DemoInferenceError("the prompt is empty")
        if len(text) > MAX_PROMPT_CHARS:
            raise DemoInferenceError(
                f"the prompt is {len(text):,} characters; the limit is "
                f"{MAX_PROMPT_CHARS:,}"
            )
        service = self._load_service()
        embedding = self.embed(text)
        try:
            profile: TaskProfile = service.classify(task_id, embedding)
        except ClassificationServiceError as exc:
            raise DemoInferenceError(str(exc)) from exc
        return Classification(
            prompt=text,
            results=[
                DimensionResult("type", profile.type,
                                profile.type_confidence, profile.type_margin),
                DimensionResult("complexity", profile.complexity,
                                profile.complexity_confidence, profile.complexity_margin),
                DimensionResult("domain", profile.domain,
                                profile.domain_confidence, profile.domain_margin),
            ],
            classified_at=profile.classified_at,
            taxonomy_version=profile.taxonomy_version,
        )


engine = ClassificationEngine()
