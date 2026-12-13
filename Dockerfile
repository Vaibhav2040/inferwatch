# syntax=docker/dockerfile:1
# Three stages: build the dashboard, train + export the model, then a slim runtime
# image with only ONNX Runtime, FastAPI and NLTK (no scikit-learn, no Node).

FROM node:22-slim AS dashboard
WORKDIR /app/dashboard
COPY dashboard/package.json dashboard/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY dashboard/ ./
ARG NEXT_PUBLIC_REPO_URL=https://github.com/Vaibhav2040/inferwatch
ENV NEXT_PUBLIC_REPO_URL=$NEXT_PUBLIC_REPO_URL NEXT_TELEMETRY_DISABLED=1
RUN npm run build

FROM python:3.13-slim AS train
ENV NLTK_DATA=/usr/local/share/nltk_data
WORKDIR /app
COPY requirements.txt requirements-train.txt ./
RUN pip install --no-cache-dir -r requirements-train.txt && \
    python -m nltk.downloader -q -d $NLTK_DATA stopwords wordnet
COPY ml/ ml/
# DATA=mindbridge downloads the MindBridge dataset (pinned commit) and trains;
# DATA=synthetic is for offline smoke tests.
ARG DATA=mindbridge
ARG MIN_WEIGHTED_F1=0.70
RUN if [ "$DATA" = "synthetic" ]; then GATE=0; else GATE=$MIN_WEIGHTED_F1; fi && \
    python -W ignore -m ml.train --data "$DATA" --out artifacts --min-weighted-f1 "$GATE"

FROM python:3.13-slim AS runtime
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PORT=7860 NLTK_DATA=/usr/local/share/nltk_data \
    ARTIFACTS_DIR=/app/artifacts STATIC_DIR=/app/dashboard/out
RUN useradd -m -u 1000 app
WORKDIR /app
COPY requirements.txt ./
RUN pip install -r requirements.txt && \
    python -m nltk.downloader -q -d $NLTK_DATA stopwords wordnet
COPY api/ api/
COPY ml/__init__.py ml/textprep.py ml/
COPY --from=train /app/artifacts artifacts/
COPY --from=dashboard /app/dashboard/out dashboard/out/
USER app
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/api/health')"
CMD ["sh", "-c", "uvicorn api.app.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
