# InferWatch

**My [MindBridge](https://github.com/Vaibhav2040/MindBridge) mental-health text classifier, turned into a
production-style ML service with live monitoring.** The model is retrained from the MindBridge dataset, exported
to a single ONNX graph and served by FastAPI. A Next.js dashboard shows real-time latency percentiles, throughput
and data drift, and lets you inject a drift incident and watch the detector catch it.

**Live demo:** [inferwatch.onrender.com](https://inferwatch.onrender.com) · **API docs:** [/docs](https://inferwatch.onrender.com/docs) · **Prometheus metrics:** [/metrics](https://inferwatch.onrender.com/metrics)

_Hosted on Render's free tier: if nobody has visited for 15 minutes, the first load takes about a minute while it wakes up._

> Research and portfolio demo only. It is not a medical or diagnostic tool. If you are struggling, in the US call or
> text 988, or find a helpline at [findahelpline.com](https://findahelpline.com).

![Dashboard](docs/dashboard.png)

## From notebook to service

MindBridge was a research project: notebooks, a paper, and a Streamlit app that loads pickles. InferWatch is what it
takes to run that model as a service.

| | MindBridge (research) | InferWatch (service) |
|---|---|---|
| Model artifact | scikit-learn pickles | One 1.3 MB ONNX graph; the runtime image has no scikit-learn |
| Serving | Streamlit page | FastAPI with typed validation, batching, rate limiting and OpenAPI docs |
| Monitoring | none | p50/p95/p99 latency, throughput, Prometheus metrics, and drift detection |
| Reproducibility | run notebooks by hand | `ml/train.py` retrains from a pinned dataset commit in CI and in the Docker build |
| Quality gate | none | CI fails if weighted-F1 drops below 0.70 or ONNX disagrees with scikit-learn |
| Deployment | local | Docker image, auto-deployed to Render (free tier) from `main` via `render.yaml` |

## Model

Same configuration as MindBridge's best model: cleaning with NLTK stop-words and WordNet lemmatisation, TF-IDF
(20k word uni+bigrams, sublinear TF) and class-balanced logistic regression. Same stratified 70/15/15 split with
seed 42, so the numbers below are directly comparable with the MindBridge paper.

| Test set (7,664 posts) | Value |
|---|---|
| Accuracy | 73.3% |
| Weighted F1 | 73.3% |
| Macro AUC-ROC (one-vs-rest) | 0.938 |
| ONNX vs scikit-learn agreement | 100% (max probability difference 3e-7) |
| Model size | 1.3 MB |

Per-class F1: Normal 0.89 · Anxiety 0.78 · Bipolar 0.74 · Suicidal 0.67 · Depression 0.64 · Personality disorder 0.51
· Stress 0.49.

**A bug found along the way.** The first ONNX export disagreed with scikit-learn on 0.5% of posts, with
probabilities off by up to 0.05. The cause is in `skl2onnx` (1.21.0): it exports sublinear TF as `log(1 + tf)`
instead of scikit-learn's `1 + log(tf)`, so it is only wrong when a word repeats in a post. `ml/onnx_fix.py` rewrites
that subgraph, and `api/tests/test_onnx_parity.py` keeps it fixed.

## What the service does

| Area | What's in it |
|---|---|
| Drift detection | A sliding window of the last 300 predictions is compared with the training reference using Population Stability Index on the predicted-class mix and the input-length histogram, plus the out-of-vocabulary rate. No ground-truth labels needed. |
| Incident demo | A built-in traffic simulator replays held-out test posts. "Inject drift" switches it to out-of-domain text and over-samples the rarest class, and the dashboard flags drift within about a minute. It resets itself after two minutes. |
| Monitoring | Latency percentiles and throughput in 5-second buckets, plus Prometheus counters, histograms and gauges. Every buffer is bounded, so memory stays flat. |
| Privacy | Text is classified in memory and is never stored, logged or shown on the dashboard. Only labels, confidence and word counts are kept. |
| Safety | The playground shows crisis resources whenever a post is classified as Suicidal, and flags predictions made from fewer than three meaningful words. |

![Drift detected](docs/drift-detected.png)

## Architecture

```
            ┌──────────────── Docker image (one container, one URL) ────────────────┐
 browser ──▶│ FastAPI (uvicorn)                                                      │
            │  ├─ /            Next.js dashboard (static export)                     │
            │  ├─ /api/predict ──▶ clean (NLTK) ─▶ ONNX Runtime ─▶ Monitor           │
            │  ├─ /api/stats   ◀── latency / throughput buckets, drift window, PSI   │
            │  ├─ /api/simulator   background traffic generator (normal | drift)     │
            │  └─ /metrics     Prometheus exposition                                 │
            └────────────────────────────────────────────────────────────────────────┘
 build time:  ml/train.py ─▶ model.onnx + reference.json (drift baseline) + metrics.json
```

## Run it locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

python -m nltk.downloader stopwords wordnet
python -m ml.train --data mindbridge --out artifacts   # downloads the dataset, trains, exports ONNX
(cd dashboard && npm ci && npm run build)          # static dashboard in dashboard/out
uvicorn api.app.main:app --port 8000               # open http://localhost:8000
```

Or with Docker:

```bash
docker build -t inferwatch . && docker run -p 7860:7860 inferwatch   # http://localhost:7860
```

Try the API:

```bash
curl -s localhost:8000/api/predict -H 'content-type: application/json' \
  -d '{"texts": ["work deadlines and exams are piling up, i am so stressed i cannot relax"]}'
```

Tests and a load test:

```bash
pytest -q                                            # API, drift detection, ONNX parity
python scripts/loadtest.py --url http://localhost:8000 --seconds 20 --concurrency 8
```

## Project layout

```
ml/          data loading, MindBridge text cleaning, training, ONNX export and fix, drift reference
api/app/     FastAPI app: predictor, monitor (latency, throughput, PSI), simulator, rate limiter
api/tests/   pytest suite (runs offline on a synthetic dataset)
dashboard/   Next.js + TypeScript + Recharts dashboard
scripts/     load test
```

## Design notes

- **Why ONNX?** It decouples training from serving. The runtime image only needs `onnxruntime`, and the same
  model could be served from Node, Java or C++.
- **Why PSI?** It's cheap, works on any categorical or binned feature, and has well-known thresholds (0.1 and 0.25).
  Watching the predicted-label mix catches concept or prior shift even without ground-truth labels.
- **Why the simulator?** A portfolio demo gets little real traffic. Replaying held-out data keeps the charts alive,
  and visitor requests are drawn separately in the throughput chart so nothing is disguised.
- **Why keep classical ML?** MindBridge showed TF-IDF + logistic regression reaches 0.94 AUC. Serving it costs about a
  millisecond per post on a free CPU, which a transformer couldn't match on the same hardware.

## Data

[Sentiment Analysis for Mental Health](https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health)
(Kaggle): about 53,000 social-media statements labelled Normal, Depression, Suicidal, Anxiety, Bipolar, Stress or
Personality disorder. Training reads the copy in the MindBridge repo, pinned to a commit.

## License

MIT
