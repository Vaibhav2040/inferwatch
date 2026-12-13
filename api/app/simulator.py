"""Built-in traffic generator so the public dashboard always has live data.

"normal" replays held-out test statements (the distribution the model was
trained for). "drift" mixes in out-of-domain text (ops logs, invoices) and
over-samples the rarest class, so both inputs and the prediction mix shift,
which the drift detector should flag within about a minute. Drift mode turns
itself off after a timeout so one visitor can't leave the demo broken.
"""
from __future__ import annotations

import asyncio
import json
import random
import time
from pathlib import Path
from typing import Callable

_OOD_SUBJECTS = [
    "the kubernetes pod", "invoice 4471", "the quarterly report", "the payment gateway", "server eu-west-2",
    "the docker build", "ticket ops-2291", "the cron job", "warehouse sku 88213", "the oauth token",
]
_OOD_PREDICATES = [
    "returned http 503 after deployment", "was rescheduled to thursday at 14:00", "needs a signature from finance",
    "exceeded the memory limit of 512mi", "timed out while syncing the replica", "is pending approval in jira",
    "shipped via ups ground tracking 1z999", "failed the checksum validation", "rotated credentials overnight",
]


def ood_sentence(rng: random.Random) -> str:
    return f"{rng.choice(_OOD_SUBJECTS)} {rng.choice(_OOD_PREDICATES)}"


class Simulator:
    def __init__(
        self, samples_path: Path, emit: Callable[[str], None], rps: float, drift_seconds: int, seed: int | None = None
    ):
        rows = json.loads(samples_path.read_text()) if samples_path.exists() else []
        self.samples: list[str] = [r["text"] for r in rows]
        by_label: dict[str, list[str]] = {}
        for r in rows:
            by_label.setdefault(r["label"], []).append(r["text"])
        usable = [v for v in by_label.values() if len(v) >= 5]
        self.skew_samples: list[str] = min(usable, key=len) if usable else self.samples
        self.emit = emit
        self.rps = rps
        self.drift_seconds = drift_seconds
        self.mode = "normal" if self.samples else "off"
        self.drift_until: float | None = None
        self._rng = random.Random(seed)
        self._task: asyncio.Task | None = None

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self.drift_until = time.time() + self.drift_seconds if mode == "drift" else None

    def next_text(self) -> str:
        if self.mode == "drift":
            r = self._rng.random()
            if r < 0.55:
                return ood_sentence(self._rng)
            if r < 0.85:
                return self._rng.choice(self.skew_samples)
        return self._rng.choice(self.samples)

    async def run(self) -> None:
        while True:
            if self.drift_until and time.time() > self.drift_until:
                self.set_mode("normal")
            if self.mode != "off" and self.samples:
                try:
                    self.emit(self.next_text())
                except Exception:  # never let the demo loop die
                    pass
            # Poisson arrivals look more like real traffic than a fixed tick.
            await asyncio.sleep(self._rng.expovariate(self.rps) if self.rps > 0 else 1)

    def start(self) -> None:
        self._task = asyncio.create_task(self.run())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    def state(self) -> dict:
        return {
            "mode": self.mode,
            "rps": self.rps,
            "drift_seconds_left": max(0, round(self.drift_until - time.time())) if self.drift_until else None,
        }
