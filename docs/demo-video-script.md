# 60-second demo video script (Loom)

Record at 1280×800 with the live demo open. Speak naturally; the times are a guide.

**0:00–0:10 · Hook.** "In my master's I built MindBridge, a mental-health text classifier. This is InferWatch, where I
turned that research model into a deployed, monitored ML service."

**0:10–0:22 · Try the model.** Click the "work deadlines" example and press Classify. "The model is exported to ONNX
and served by FastAPI. It predicts Stress in under a millisecond of model time, and it shows crisis resources when a
post looks high-risk."

**0:22–0:34 · Monitoring.** Point at the tiles and latency chart. "Every request feeds p50, p95 and p99 latency,
throughput and Prometheus metrics. A simulator replays held-out test posts so the charts stay live."

**0:34–0:50 · The incident.** Press *Inject drift*. "Now I'll simulate a production incident, where inputs suddenly
come from another domain." Wait for the tile to flip. "The service compares a sliding window of predictions with the
training baseline using PSI and flags drift within about a minute, without needing labels."

**0:50–1:00 · Close.** Show the README briefly. "Along the way I found and fixed a bug in the ONNX exporter. CI
retrains with a quality gate and deploys automatically. The code is on my GitHub."
