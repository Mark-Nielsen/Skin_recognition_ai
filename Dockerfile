# CPU-inferens af seed-finderen. Træningsdata ("Learning data/") er IKKE med i imaget.
# Artefakter mountes som volumes (se docker-compose.yml):
#   artifacts/router/, artifacts/specialists/, artifacts/refs/
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.hf

WORKDIR /app

# CPU-varianten af PyTorch (meget mindre end CUDA/ROCm)
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.12.*" "torchvision==0.27.*"

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
RUN pip install ".[serve]"

# Bag detektorens vægte ind i imaget, så containeren ikke skal hente dem ved første request
RUN python -c "from transformers import AutoModelForZeroShotObjectDetection as M, AutoProcessor as P; \
m='IDEA-Research/grounding-dino-tiny'; P.from_pretrained(m); M.from_pretrained(m)"

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')" || exit 1
CMD ["chseed-serve", "--config", "configs/default.yaml", "--host", "0.0.0.0", "--port", "8000"]
