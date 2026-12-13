"""Tiny load generator: python scripts/loadtest.py --url http://localhost:8000 --seconds 30 --concurrency 8

Reports client-side throughput and latency percentiles (network + server),
which complement the server-side model latency shown on the dashboard.
"""
from __future__ import annotations

import argparse
import asyncio
import random
import statistics
import time

import httpx

TEXTS = [
    "work deadlines are piling up and i am so stressed i cannot relax",
    "my heart keeps racing and i worry something bad will happen",
    "i feel furious that nobody told me",
    "i feel loved and supported by my friends",
    "i was amazed by how quickly it worked",
    "i feel so lonely since everyone left",
]


async def worker(client: httpx.AsyncClient, url: str, deadline: float, lat: list[float], errors: list[int]) -> None:
    while time.perf_counter() < deadline:
        t0 = time.perf_counter()
        try:
            r = await client.post(f"{url}/api/predict", json={"texts": [random.choice(TEXTS)]})
            r.raise_for_status()
            lat.append((time.perf_counter() - t0) * 1000)
        except httpx.HTTPError:
            errors.append(1)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--concurrency", type=int, default=8)
    a = ap.parse_args()
    lat: list[float] = []
    errors: list[int] = []
    deadline = time.perf_counter() + a.seconds
    async with httpx.AsyncClient(timeout=10) as client:
        await asyncio.gather(*(worker(client, a.url, deadline, lat, errors) for _ in range(a.concurrency)))
    if not lat:
        print("no successful requests")
        return
    q = statistics.quantiles(lat, n=100)
    print(f"requests={len(lat)} errors={len(errors)} throughput={len(lat) / a.seconds:.1f} req/s")
    print(f"latency ms  p50={q[49]:.2f}  p95={q[94]:.2f}  p99={q[98]:.2f}")


if __name__ == "__main__":
    asyncio.run(main())
