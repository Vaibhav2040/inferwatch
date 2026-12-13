"""In-process monitoring: latency percentiles, throughput and drift.

Everything lives in bounded in-memory structures, so memory stays flat no
matter how long the service runs. Prometheus metrics are exported alongside
for anyone who wants to scrape the service with a real monitoring stack.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np
from prometheus_client import Counter, Gauge, Histogram

BUCKET_SECONDS = 5
HISTORY_SECONDS = 600
EPS = 1e-4

PROM_REQUESTS = Counter("inference_requests_total", "Inference requests", ["source", "status"])
PROM_PREDICTIONS = Counter("predictions_total", "Predictions by label", ["label"])
PROM_LATENCY = Histogram(
    "inference_latency_seconds",
    "Model inference latency",
    buckets=(0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25),
)
PROM_PSI = Gauge("drift_psi", "Population stability index vs training reference", ["feature"])


def psi(expected: list[float] | np.ndarray, actual: list[float] | np.ndarray) -> float:
    """Population Stability Index. <0.1 stable, 0.1-0.25 moderate shift, >0.25 major shift."""
    e = np.clip(np.asarray(expected, dtype=float), EPS, None)
    a = np.clip(np.asarray(actual, dtype=float), EPS, None)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def drift_status(value: float) -> str:
    if value < 0.1:
        return "stable"
    if value < 0.25:
        return "warning"
    return "drift"


@dataclass
class Event:
    ts: float
    source: str
    latency_ms: float
    label: str
    confidence: float
    length: int
    oov: float


@dataclass
class Bucket:
    start: int
    user: int = 0
    simulator: int = 0
    latencies: list[float] | None = None

    def __post_init__(self):
        self.latencies = []


def _pct(values: list[float], q: float) -> float | None:
    return round(float(np.percentile(values, q)), 3) if values else None


class Monitor:
    def __init__(self, labels: list[str], reference: dict, window: int = 300):
        self.labels = labels
        self.ref_pred = reference["prediction_distribution"]
        self.length_bins = reference["length_bins"]
        self.ref_length = reference["length_distribution"]
        self.ref_oov = reference["oov_rate_mean"]
        self.window: deque[Event] = deque(maxlen=window)
        self.recent: deque[Event] = deque(maxlen=25)
        self.buckets: deque[Bucket] = deque(maxlen=HISTORY_SECONDS // BUCKET_SECONDS)
        self.drift_history: deque[dict] = deque(maxlen=HISTORY_SECONDS // BUCKET_SECONDS)
        self.started = time.time()
        self.total = 0
        self.errors = 0
        self._lock = threading.Lock()

    # ---- recording -------------------------------------------------------
    def _bucket(self, ts: float) -> Bucket:
        start = int(ts // BUCKET_SECONDS * BUCKET_SECONDS)
        if not self.buckets or self.buckets[-1].start != start:
            self.buckets.append(Bucket(start))
            self._snapshot_drift(start)
        return self.buckets[-1]

    def record(self, event: Event) -> None:
        PROM_REQUESTS.labels(event.source, "ok").inc()
        PROM_PREDICTIONS.labels(event.label).inc()
        PROM_LATENCY.observe(event.latency_ms / 1000)
        with self._lock:
            b = self._bucket(event.ts)
            if event.source == "simulator":
                b.simulator += 1
            else:
                b.user += 1
            b.latencies.append(event.latency_ms)
            self.window.append(event)
            self.recent.append(event)
            self.total += 1

    def record_error(self, source: str) -> None:
        PROM_REQUESTS.labels(source, "error").inc()
        with self._lock:
            self.errors += 1

    # ---- drift -----------------------------------------------------------
    def _live_distributions(self) -> tuple[list[float], list[float], float] | None:
        if len(self.window) < 30:
            return None
        events = list(self.window)
        idx = {lbl: i for i, lbl in enumerate(self.labels)}
        pred = np.bincount([idx[e.label] for e in events], minlength=len(self.labels)) / len(events)
        counts, _ = np.histogram([e.length for e in events], bins=self.length_bins)
        length = counts / counts.sum()
        oov = float(np.mean([e.oov for e in events]))
        return pred.tolist(), length.tolist(), oov

    def _snapshot_drift(self, start: int) -> None:
        live = self._live_distributions()
        if live is None:
            return
        pred, length, oov = live
        p_psi, l_psi = psi(self.ref_pred, pred), psi(self.ref_length, length)
        PROM_PSI.labels("prediction").set(p_psi)
        PROM_PSI.labels("input_length").set(l_psi)
        self.drift_history.append(
            {"t": start, "prediction_psi": round(p_psi, 4), "length_psi": round(l_psi, 4), "oov_rate": round(oov, 4)}
        )

    def drift(self) -> dict:
        live = self._live_distributions()
        base = {
            "window_size": len(self.window),
            "window_capacity": self.window.maxlen,
            "reference": {"prediction": self.ref_pred, "length": self.ref_length, "oov_rate": round(self.ref_oov, 4)},
            "length_bins": self.length_bins,
            "labels": self.labels,
        }
        if live is None:
            return base | {"status": "warming_up", "live": None, "prediction_psi": None, "length_psi": None}
        pred, length, oov = live
        p_psi, l_psi = psi(self.ref_pred, pred), psi(self.ref_length, length)
        # Out-of-vocabulary words rising well above the training reference is
        # the clearest signal that inputs come from a new domain.
        oov_excess = oov - self.ref_oov
        worst = max(p_psi, l_psi, 0.25 if oov_excess > 0.15 else 0.1 if oov_excess > 0.05 else 0)
        return base | {
            "status": drift_status(worst),
            "prediction_psi": round(p_psi, 4),
            "length_psi": round(l_psi, 4),
            "oov_rate": round(oov, 4),
            "live": {"prediction": [round(x, 4) for x in pred], "length": [round(x, 4) for x in length]},
        }

    # ---- read side -------------------------------------------------------
    def stats(self) -> dict:
        now = time.time()
        with self._lock:
            series = []
            recent_lat: list[float] = []
            for b in self.buckets:
                if b.start < now - HISTORY_SECONDS:
                    continue
                elapsed = min(BUCKET_SECONDS, max(now - b.start, 1))
                series.append(
                    {
                        "t": b.start,
                        "rps_user": round(b.user / elapsed, 3),
                        "rps_simulator": round(b.simulator / elapsed, 3),
                        "p50": _pct(b.latencies, 50),
                        "p95": _pct(b.latencies, 95),
                        "p99": _pct(b.latencies, 99),
                    }
                )
                if b.start >= now - 60:
                    recent_lat.extend(b.latencies)
            last_minute = sum(b.user + b.simulator for b in self.buckets if b.start >= now - 60)
            recent = [
                {
                    "t": round(e.ts, 3),
                    "source": e.source,
                    "tokens": e.length,
                    "label": e.label,
                    "confidence": round(e.confidence, 3),
                    "latency_ms": round(e.latency_ms, 3),
                }
                for e in reversed(self.recent)
            ]
            return {
                "now": now,
                "uptime_seconds": round(now - self.started),
                "totals": {"predictions": self.total, "errors": self.errors},
                "throughput_rps_1m": round(last_minute / 60, 3),
                "latency_ms_1m": {
                    "p50": _pct(recent_lat, 50),
                    "p95": _pct(recent_lat, 95),
                    "p99": _pct(recent_lat, 99),
                },
                "series": series,
                "drift": self.drift(),
                "drift_history": list(self.drift_history),
                "recent": recent,
            }
