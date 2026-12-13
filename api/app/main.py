"""InferWatch: a monitored ML inference API.

Run locally:  uvicorn api.app.main:app --reload
"""
from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field, field_validator

from .config import Settings, settings as default_settings
from .monitor import Event, Monitor
from .predictor import Predictor
from .ratelimit import RateLimiter
from .simulator import Simulator

MAX_BATCH = 32
MAX_TEXT_CHARS = 2000


class PredictRequest(BaseModel):
    texts: list[str] = Field(
        ...,
        min_length=1,
        max_length=MAX_BATCH,
        description="One or more sentences to classify",
        examples=[["i have been so stressed about deadlines that i cannot sleep"]],
    )

    @field_validator("texts")
    @classmethod
    def _check(cls, v: list[str]) -> list[str]:
        for t in v:
            if not t.strip():
                raise ValueError("texts must not be empty")
            if len(t) > MAX_TEXT_CHARS:
                raise ValueError(f"each text must be at most {MAX_TEXT_CHARS} characters")
        return v


class PredictionOut(BaseModel):
    text: str
    label: str
    confidence: float
    probabilities: dict[str, float]
    low_information: bool = Field(description="True when fewer than 3 meaningful words remain after cleaning")


class PredictResponse(BaseModel):
    model_version: str
    latency_ms: float
    predictions: list[PredictionOut]


class SimulatorRequest(BaseModel):
    mode: Literal["normal", "drift", "off"]


def create_app(settings: Settings = default_settings) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        predictor = Predictor(settings.artifacts_dir)
        monitor = Monitor(predictor.labels, predictor.reference, window=settings.drift_window)
        app.state.predictor, app.state.monitor = predictor, monitor

        def emit(text: str) -> None:
            run_inference([text], "simulator", app)


        sim = Simulator(settings.artifacts_dir / "samples.json", emit, settings.simulator_rps, settings.drift_demo_seconds)
        app.state.simulator = sim
        if settings.simulator_enabled:
            sim.start()
        else:
            sim.mode = "off"
        yield
        await sim.stop()

    app = FastAPI(
        title="InferWatch",
        description="MindBridge mental-health text classifier served with ONNX Runtime, with live latency, throughput and drift monitoring. Research demo only, not a diagnostic tool.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.limiter = RateLimiter(settings.rate_limit_per_minute)
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])

    @app.post("/api/predict", response_model=PredictResponse, tags=["inference"])
    def predict(body: PredictRequest, request: Request) -> PredictResponse:
        client = request.headers.get("x-forwarded-for", request.client.host if request.client else "local").split(",")[0]
        if not app.state.limiter.allow(client):
            raise HTTPException(429, "rate limit exceeded, try again in a minute")
        preds, latency = run_inference(body.texts, "user", app)
        return PredictResponse(
            model_version=app.state.predictor.version,
            latency_ms=round(latency, 3),
            predictions=[
                PredictionOut(
                    text=t,
                    label=p.label,
                    confidence=round(p.confidence, 4),
                    probabilities=p.probabilities,
                    low_information=p.tokens < 3,
                )
                for t, p in zip(body.texts, preds)
            ],
        )

    @app.get("/api/stats", tags=["monitoring"])
    def stats() -> dict:
        data = app.state.monitor.stats()
        data["simulator"] = app.state.simulator.state()
        return data

    @app.get("/api/model", tags=["monitoring"])
    def model_info() -> dict:
        p = app.state.predictor
        return {
            "version": p.version,
            "labels": p.labels,
            "preprocessing": p.preprocessing,
            "metrics": p.metrics,
            "runtime": "onnxruntime (CPU)",
        }

    @app.post("/api/simulator", tags=["monitoring"])
    def set_simulator(body: SimulatorRequest) -> dict:
        app.state.simulator.set_mode(body.mode)
        return app.state.simulator.state()

    @app.get("/api/health", tags=["ops"])
    def health() -> dict:
        return {"status": "ok", "model_version": app.state.predictor.version}

    @app.get("/metrics", tags=["ops"], include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    # The Next.js dashboard is exported as static files and served from the same
    # origin, so the whole demo is a single container and a single URL.
    if settings.static_dir.is_dir():
        app.mount("/_next", StaticFiles(directory=settings.static_dir / "_next"), name="next")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            for candidate in (settings.static_dir / path, settings.static_dir / f"{path}.html", settings.static_dir / path / "index.html"):
                if candidate.is_file() and settings.static_dir.resolve() in candidate.resolve().parents:
                    return FileResponse(candidate)
            return FileResponse(settings.static_dir / "index.html")

    return app


def run_inference(texts: list[str], source: str, app: FastAPI):
    predictor: Predictor = app.state.predictor
    monitor: Monitor = app.state.monitor
    t0 = time.perf_counter()
    try:
        preds = predictor.predict(texts)
    except Exception:
        monitor.record_error(source)
        raise
    latency = (time.perf_counter() - t0) * 1000
    now = time.time()
    per_item = latency / len(texts)
    for p in preds:
        monitor.record(Event(now, source, per_item, p.label, p.confidence, p.tokens, p.oov_rate))
    return preds, latency


app = create_app()
