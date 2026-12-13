"""ONNX Runtime wrapper around the exported classifier."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from ml.textprep import PREPROCESSORS


@dataclass
class Prediction:
    label: str
    confidence: float
    probabilities: dict[str, float]
    tokens: int  # meaningful tokens left after cleaning
    oov_rate: float


class Predictor:
    def __init__(self, artifacts_dir: Path):
        self.artifacts_dir = artifacts_dir
        if hasattr(ort, "disable_telemetry_events"):
            ort.disable_telemetry_events()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1  # small model: threading overhead outweighs gains
        self.session = ort.InferenceSession(
            str(artifacts_dir / "model.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.reference = json.loads((artifacts_dir / "reference.json").read_text())
        metrics_path = artifacts_dir / "metrics.json"
        self.metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
        self.labels: list[str] = self.reference["labels"]
        self.version: str = self.reference["model_version"]
        self.preprocessing: str = self.reference.get("preprocessing", "lowercase")
        self.clean = PREPROCESSORS[self.preprocessing]
        self.vocabulary: frozenset[str] = frozenset(self.reference["vocabulary"])
        self.predict(["warm up the model"])  # first run allocates buffers; keep it off the request path

    def predict(self, texts: list[str]) -> list[Prediction]:
        cleaned = [self.clean(t) for t in texts]
        x = np.array(cleaned, dtype=object).reshape(-1, 1)
        _, probs = self.session.run(None, {"text": x})
        out = []
        for text, row in zip(cleaned, probs):
            toks = text.split()
            i = int(np.argmax(row))
            out.append(
                Prediction(
                    label=self.labels[i],
                    confidence=float(row[i]),
                    probabilities={lbl: round(float(p), 4) for lbl, p in zip(self.labels, row)},
                    tokens=len(toks),
                    oov_rate=sum(t not in self.vocabulary for t in toks) / len(toks) if toks else 1.0,
                )
            )
        return out
