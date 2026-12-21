"""Shared paths for the source deployment. Read no credentials here."""

import os
from pathlib import Path
from dataclasses import dataclass


def absolute(name: str, default: Path) -> Path:
    path = Path(os.getenv(name, str(default))).expanduser()
    if not path.is_absolute():
        raise ValueError(f"{name} must be an absolute path")
    return path


MAX_UPLOAD_BYTES = 16 * 1024 * 1024
ROOT = absolute("SEREIN_ROOT", Path(__file__).resolve().parents[2])


@dataclass(frozen=True, slots=True)
class RuntimePaths:
    database: Path = ROOT / "data/serein.sqlite3"
    library: Path = ROOT / "utils/pixel2.so"
    parts_api: Path = absolute(
        "SEREIN_PARTS_API",
        Path(
            "/talie-hdd/00/tasks/ardalan/exports/sam3-parts-trt-opt-20261215/prompt-batch-mld53g7w/parts-api"
        ),
    )
    fusion: Path = absolute(
        "SEREIN_FUSION",
        Path("/home/talie/arshia/fusion-car-epoch6-dislocation-inference/fuse_yolo_sam_sided.py"),
    )
    provider_key: Path = Path.home() / ".config/serein/openai.key"

    def validate(self) -> None:
        for path in (self.library, self.fusion, self.parts_api / "routing.py", ROOT / "web/index.html"):
            if not path.is_file():
                raise FileNotFoundError(path)
        if not self.database.parent.is_dir():
            raise FileNotFoundError(self.database.parent)


paths = RuntimePaths()
