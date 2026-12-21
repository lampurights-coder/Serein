"""Offline boundaries and deployment policy checks."""

import subprocess
import sys
from pathlib import Path
import pytest
from pydantic import ValidationError
from serein.settings import absolute
from serein.matching.policy import Rules, Labels, rules, labels


def test_replay_imports_do_not_load_gpu_or_provider():
    src = Path(__file__).resolve().parents[1] / "src"
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            """
import sys
sys.path.insert(0,sys.argv[1])
from serein.matching.snapshot import read_snapshot
from serein.rendering.panel_damage import mask_tiles
for module in ("torch","tensorrt","serein.review.provider","serein.inference.worker","serein.native"):
    assert module not in sys.modules, module
""",
            str(src),
        ],
        check=True,
    )


def test_relative_resource_rejected(monkeypatch):
    monkeypatch.setenv("SEREIN_ROOT", "relative")
    with pytest.raises(ValueError, match="absolute"):
        absolute("SEREIN_ROOT", Path.cwd())


@pytest.mark.parametrize(
    "name,value",
    [
        ("agreement_iou", 30),
        ("minimum_part_share", 0),
        ("duplicate_door_iou", -1),
        ("version", False),
        ("unknown", 1),
    ],
)
def test_invalid_matching_parameters(name, value):
    with pytest.raises(ValidationError):
        Rules.model_validate(rules.model_dump() | {name: value})


def test_empty_alias_rejected():
    with pytest.raises(ValidationError):
        Labels.model_validate(labels.model_dump() | {"aliases": {"quarter panel": " "}})
