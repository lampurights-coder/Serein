"""Check where Compose gets code and host resources without starting Docker."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("docker") is None, reason="requires Docker Compose")
@pytest.mark.parametrize("external", [False, True], ids=["standalone", "submodule"])
def test_compose_layout(tmp_path, external):
    settings = tmp_path / ".config" / "serein"
    settings.mkdir(parents=True)
    for name in ("comparison.env", "minio.env"):
        (settings / name).touch()
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "COMPOSE_DISABLE_ENV_FILE": "1"}
    assets = ROOT
    if external:
        assets = tmp_path / "installed runtime"
        env["SEREIN_RUNTIME_DIR"] = str(assets)

    result = subprocess.run(
        ["docker", "compose", "-f", "docker-compose.yml", "config", "--format", "json"],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    project = json.loads(result.stdout)
    assert project["name"] == "serein"
    services = project["services"]
    assert set(services) == {"triton", "api", "assessment", "minio", "prometheus"}
    mounts = {
        (name, bind["target"]): Path(bind["source"])
        for name, service in services.items()
        for bind in service["volumes"]
    }
    for path in ("src", "web", "config"):
        assert mounts["api", f"/srv/{path}"] == ROOT / path
    assert mounts["api", "/srv/models/manifest.json"] == assets / "models/manifest.json"
    assert mounts["api", "/srv/tools/deps"] == assets / "tools/deps"
    assert mounts["api", "/srv/utils/pixel2.so"] == assets / "utils/pixel2.so"
    assert mounts["assessment", "/run/assessment.env"] == assets / "assessment-async/.env"
    assert mounts["prometheus", "/prometheus"] == assets / "data/metrics"
    assert mounts["prometheus", "/etc/prometheus/prometheus.yml"] == ROOT / "deploy/prometheus.yml"
    assert assets / "models/swin" in mounts.values()
