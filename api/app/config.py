from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    artifacts_dir: Path = field(default_factory=lambda: Path(os.getenv("ARTIFACTS_DIR", "artifacts")))
    static_dir: Path = field(default_factory=lambda: Path(os.getenv("STATIC_DIR", "dashboard/out")))
    simulator_enabled: bool = field(default_factory=lambda: _bool("SIMULATOR_ENABLED", True))
    simulator_rps: float = field(default_factory=lambda: float(os.getenv("SIMULATOR_RPS", "4")))
    drift_demo_seconds: int = field(default_factory=lambda: int(os.getenv("DRIFT_DEMO_SECONDS", "120")))
    drift_window: int = field(default_factory=lambda: int(os.getenv("DRIFT_WINDOW", "300")))
    rate_limit_per_minute: int = field(default_factory=lambda: int(os.getenv("RATE_LIMIT_PER_MINUTE", "120")))


settings = Settings()
