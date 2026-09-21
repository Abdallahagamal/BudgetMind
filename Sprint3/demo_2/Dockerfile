# BudgetMind Sprint 3 — classification demo
#
# Build context is the REPOSITORY ROOT, because the demo legitimately reads
# from three places: its own directory, the Sprint 2 inference modules it
# reuses, and the canonical v3.3 model files. The container reproduces the
# repository layout under /app so that the existing path resolution in
# inference.py (ROOT = parents[2]) works unchanged. No source file is edited
# for the container.
#
#   docker build -f Sprint3/demo_2/Dockerfile -t budgetmind-demo:v3.3 .
#   docker run -d --name budgetmind-demo -p 8000:8000 budgetmind-demo:v3.3

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf \
    HF_HUB_OFFLINE=1

WORKDIR /app

# torch first, from PyTorch's CPU index. On linux/arm64 the default PyPI wheel
# drags in ~5 GB of NVIDIA CUDA libraries (cublas, cudnn, nccl, cusparselt...)
# that can never execute here — there is no NVIDIA GPU under Docker Desktop on
# macOS, and this demo does CPU inference only. The CPU build is the same torch,
# minus the dead weight.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch

COPY Sprint3/demo_2/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Bake the sentence encoder into the image at build time. Without this the
# container would reach out to Hugging Face on first request; baking it in
# keeps startup offline and guarantees the same encoder every run.
# HF_HUB_OFFLINE is lifted only for this one layer.
RUN HF_HUB_OFFLINE=0 python -c "\
from sentence_transformers import SentenceTransformer; \
m = SentenceTransformer('all-MiniLM-L6-v2'); \
v = m.encode(['warm'], normalize_embeddings=True); \
assert v.shape[1] == 384, v.shape; \
print('encoder cached, dim', v.shape[1])"

# Only what the demo actually needs at runtime — not the datasets, notebooks,
# training scripts, git history, or Sprint 1.
COPY Sprint2/src/data.py             /app/Sprint2/src/data.py
COPY Sprint2/src/task_profile.py     /app/Sprint2/src/task_profile.py
COPY Sprint2/src/service/            /app/Sprint2/src/service/
COPY Sprint3/dataset_v3/models_v3_3/ /app/Sprint3/dataset_v3/models_v3_3/
COPY Sprint3/demo_2/                   /app/Sprint3/demo_2/

# Drop privileges; give the app user the read access it needs and nothing more.
RUN useradd --create-home --uid 10001 appuser \
 && chown -R appuser:appuser /app /opt/hf
USER appuser

WORKDIR /app/Sprint3/demo_2

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD python -c "import urllib.request,sys,json; \
d=json.load(urllib.request.urlopen('http://127.0.0.1:8000/api/health',timeout=4)); \
sys.exit(0 if d.get('ok') else 1)"

# --host 0.0.0.0 is passed here rather than edited into server.py: the file
# already exposes it as a flag, so the container needs no code change at all.
CMD ["python", "server.py", "--host", "0.0.0.0", "--port", "8000"]
