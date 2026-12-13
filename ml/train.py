"""Train the classifier, export it to ONNX and write monitoring references.

Usage:  python -m ml.train --data mindbridge --out artifacts

Outputs (in --out):
  model.onnx        TF-IDF + logistic regression graph: cleaned string in -> label + probabilities out
  reference.json    labels, preprocessing name and training-time statistics for drift detection
  metrics.json      held-out test metrics (also used as a CI quality gate)
  samples.json      held-out test statements used by the built-in traffic simulator
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline

from ml.data import load
from ml.onnx_fix import fix_sublinear_tf
from ml.textprep import PREPROCESSORS

TOKEN_PATTERN = r"\b\w\w+\b"  # sklearn default; mirrored in the API for drift stats
LENGTH_BINS = [0, 3, 6, 10, 20, 40, 80, 160, 1_000_000]  # tokens after cleaning


def build_pipeline() -> Pipeline:
    # Same configuration as MindBridge's best model (notebooks 02 and 03): 20k uni+bigram
    # TF-IDF features with sublinear TF, and class-balanced logistic regression with C=1.
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=False,  # preprocessing already lowercases (outside the ONNX graph)
                    token_pattern=TOKEN_PATTERN,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=20_000,
                    sublinear_tf=True,
                ),
            ),
            ("clf", LogisticRegression(alpha=1.0, max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    )


def export_onnx(pipe: Pipeline, path: Path) -> None:
    from skl2onnx import to_onnx
    from skl2onnx.common.data_types import StringTensorType

    onx = to_onnx(
        pipe,
        initial_types=[("text", StringTensorType([None, 1]))],
        options={id(pipe.named_steps["clf"]): {"zipmap": False}},
        target_opset={"": 17, "ai.onnx.ml": 3},
    )
    onx.doc_string = "TF-IDF (1-2 grams) + logistic regression"
    if pipe.named_steps["tfidf"].sublinear_tf and fix_sublinear_tf(onx) != 1:
        raise RuntimeError("could not find the sublinear TF subgraph to fix")
    path.write_bytes(onx.SerializeToString())


def onnx_probabilities(path: Path, cleaned: list[str]) -> np.ndarray:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return sess.run(None, {"text": np.array(cleaned, dtype=object).reshape(-1, 1)})[1]


def histogram(values: list[float], bins: list[float]) -> list[float]:
    counts, _ = np.histogram(values, bins=bins)
    return (counts / max(counts.sum(), 1)).round(6).tolist()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="mindbridge", choices=["mindbridge", "synthetic"])
    ap.add_argument("--data-path", default=None, help="local CSV instead of the pinned GitHub URL")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--min-weighted-f1", type=float, default=0.0, help="fail if test weighted-F1 is below this")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ds = load(args.data, args.data_path)
    clean = PREPROCESSORS[ds.preprocessing]
    print(f"data={ds.source} train={len(ds.train.texts)} val={len(ds.validation.texts)} test={len(ds.test.texts)}")

    t0 = time.perf_counter()
    train_clean = [clean(t) for t in ds.train.texts]
    val_clean = [clean(t) for t in ds.validation.texts]
    test_clean = [clean(t) for t in ds.test.texts]
    prep_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    pipe = build_pipeline().fit(train_clean, ds.train.labels)
    train_s = time.perf_counter() - t0

    val_f1 = f1_score(ds.validation.labels, pipe.predict(val_clean), average="weighted")
    proba = pipe.predict_proba(test_clean)
    pred = proba.argmax(axis=1)
    y = np.array(ds.test.labels)
    acc = accuracy_score(y, pred)
    weighted_f1 = f1_score(y, pred, average="weighted")
    macro_f1 = f1_score(y, pred, average="macro")
    auc = roc_auc_score(y, proba, multi_class="ovr", average="macro")
    report = classification_report(y, pred, target_names=ds.labels, output_dict=True, zero_division=0)
    print(classification_report(y, pred, target_names=ds.labels, digits=3, zero_division=0))

    model_path = out / "model.onnx"
    export_onnx(pipe, model_path)
    onnx_proba = onnx_probabilities(model_path, test_clean)
    parity = float(np.mean(onnx_proba.argmax(axis=1) == pred))
    max_diff = float(np.abs(onnx_proba - proba).max())
    print(f"onnx parity: {parity:.4f} (max prob diff {max_diff:.2e})  size={model_path.stat().st_size / 1e6:.1f} MB")

    # Drift reference, computed on the held-out test set so it reflects "normal" traffic.
    vocab = {w for w in pipe.named_steps["tfidf"].vocabulary_ if " " not in w}
    lengths, oov = [], []
    for text in test_clean:
        toks = text.split()
        lengths.append(len(toks))
        oov.append(sum(t not in vocab for t in toks) / len(toks) if toks else 1.0)

    version = time.strftime("%Y%m%d-%H%M%S")
    reference = {
        "model_version": version,
        "labels": ds.labels,
        "preprocessing": ds.preprocessing,
        "prediction_distribution": (np.bincount(pred, minlength=len(ds.labels)) / len(pred)).round(6).tolist(),
        "length_bins": LENGTH_BINS,
        "length_distribution": histogram(lengths, LENGTH_BINS),
        "oov_rate_mean": float(np.mean(oov)),
        "vocabulary": sorted(vocab),
    }
    metrics = {
        "model_version": version,
        "model": "TF-IDF (20k uni+bigrams, sublinear TF) + logistic regression (class-balanced)",
        "data_source": ds.source,
        "n_train": len(ds.train.texts),
        "n_validation": len(ds.validation.texts),
        "n_test": len(ds.test.texts),
        "accuracy": round(acc, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_f1": round(macro_f1, 4),
        "macro_auc_roc": round(auc, 4),
        "validation_weighted_f1": round(val_f1, 4),
        "per_class_f1": {k: round(report[k]["f1-score"], 4) for k in ds.labels},
        "onnx_parity": round(parity, 4),
        "preprocess_seconds": round(prep_s, 2),
        "train_seconds": round(train_s, 2),
        "model_mb": round(model_path.stat().st_size / 1e6, 2),
    }
    (out / "reference.json").write_text(json.dumps(reference))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    rng = np.random.default_rng(0)
    idx = rng.choice(len(ds.test.texts), size=min(1500, len(ds.test.texts)), replace=False)
    samples = [{"text": ds.test.texts[i][:2000], "label": ds.labels[ds.test.labels[i]]} for i in idx]
    (out / "samples.json").write_text(json.dumps(samples))
    print(json.dumps(metrics, indent=2))

    if parity < 0.999:
        print("FAIL: ONNX export disagrees with scikit-learn", file=sys.stderr)
        return 1
    if weighted_f1 < args.min_weighted_f1:
        print(f"FAIL: weighted-F1 {weighted_f1:.4f} < gate {args.min_weighted_f1}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
