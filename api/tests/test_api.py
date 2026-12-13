import json

import numpy as np

from api.app.monitor import psi
from api.app.simulator import Simulator


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_single(client):
    r = client.post("/api/predict", json={"texts": ["I feel so HAPPY and grateful today!"]})
    assert r.status_code == 200
    body = r.json()
    pred = body["predictions"][0]
    assert pred["label"] == "joy"
    assert abs(sum(pred["probabilities"].values()) - 1) < 1e-3
    assert body["latency_ms"] > 0
    assert pred["low_information"] is False


def test_low_information_flag(client):
    pred = client.post("/api/predict", json={"texts": ["ok"]}).json()["predictions"][0]
    assert pred["low_information"] is True


def test_predict_batch(client):
    texts = ["i am terrified of the dark", "i feel so angry right now", "i am amazed it worked"]
    r = client.post("/api/predict", json={"texts": texts})
    assert [p["label"] for p in r.json()["predictions"]] == ["fear", "anger", "surprise"]


def test_validation(client):
    assert client.post("/api/predict", json={"texts": []}).status_code == 422
    assert client.post("/api/predict", json={"texts": ["   "]}).status_code == 422
    assert client.post("/api/predict", json={"texts": ["x" * 2001]}).status_code == 422
    assert client.post("/api/predict", json={"texts": ["hi"] * 33}).status_code == 422


def test_stats_track_requests_and_never_expose_text(client):
    secret = "my secret diary entry, i feel sad"
    for _ in range(5):
        client.post("/api/predict", json={"texts": [secret]})
    r = client.get("/api/stats")
    s = r.json()
    assert s["totals"]["predictions"] == 5
    assert s["latency_ms_1m"]["p95"] is not None
    assert "secret" not in r.text
    assert s["drift"]["status"] == "warming_up"


def test_drift_detected_for_out_of_domain_traffic(client):
    ood = ["the kubernetes pod returned http 503 after deployment"] * 60
    for i in range(0, 60, 20):
        client.post("/api/predict", json={"texts": ood[i : i + 20]})
    d = client.get("/api/stats").json()["drift"]
    assert d["status"] == "drift"
    assert d["oov_rate"] > 0.5


def test_in_distribution_traffic_is_stable(client, artifacts):
    samples = [r["text"] for r in json.loads((artifacts / "samples.json").read_text())]
    for i in range(0, 100, 20):
        client.post("/api/predict", json={"texts": samples[i : i + 20]})
    assert client.get("/api/stats").json()["drift"]["status"] == "stable"


def test_simulator_mode_switch(client):
    assert client.post("/api/simulator", json={"mode": "drift"}).json()["mode"] == "drift"
    assert client.post("/api/simulator", json={"mode": "bogus"}).status_code == 422


def test_prometheus_metrics(client):
    client.post("/api/predict", json={"texts": ["i feel happy"]})
    text = client.get("/metrics").text
    assert "inference_requests_total" in text
    assert "inference_latency_seconds_bucket" in text


def test_psi():
    assert psi([0.5, 0.5], [0.5, 0.5]) < 1e-9
    assert psi([0.5, 0.5], [0.9, 0.1]) > 0.25


def test_simulator_drift_mode_produces_ood_text(artifacts):
    sim = Simulator(artifacts / "samples.json", lambda t: None, rps=1, drift_seconds=60, seed=0)
    sim.set_mode("drift")
    texts = [sim.next_text() for _ in range(1000)]
    samples = {r["text"] for r in json.loads((artifacts / "samples.json").read_text())}
    # about 55% of drift traffic is out-of-domain text
    assert 0.45 < np.mean([t not in samples for t in texts]) < 0.65
