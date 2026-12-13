import pytest
from fastapi.testclient import TestClient

from api.app.config import Settings
from api.app.main import create_app
from ml.train import main as train


@pytest.fixture(scope="session")
def artifacts(tmp_path_factory):
    out = tmp_path_factory.mktemp("artifacts")
    assert train(["--data", "synthetic", "--out", str(out)]) == 0
    return out


@pytest.fixture()
def client(artifacts, tmp_path):
    settings = Settings(
        artifacts_dir=artifacts,
        static_dir=tmp_path / "no-dashboard",
        simulator_enabled=False,
        drift_window=100,
        rate_limit_per_minute=1000,
    )
    with TestClient(create_app(settings)) as c:
        yield c
