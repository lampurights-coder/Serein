"""Versioned comparison settings shared by evidence, matching and replay."""

from pathlib import Path
import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, StringConstraints
from typing import Annotated
from serein.settings import ROOT

Fraction = Annotated[float, Field(gt=0, le=1)]
Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Rules(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    version: PositiveInt
    minimum_part_share: Fraction
    agreement_iou: Fraction
    duplicate_door_share: Fraction
    duplicate_door_iou: Fraction


class Labels(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    side_sensitive: frozenset[Label] = Field(min_length=1)
    aliases: dict[Label, Label]
    damage_aliases: dict[Label, Label]


def load(directory: Path) -> tuple[Rules, Labels]:
    def read(name):
        return yaml.safe_load((directory / name).read_text(encoding="utf-8"))

    return Rules.model_validate(read("matching.yaml")), Labels.model_validate(read("parts.yaml"))


# A source checkout uses the top-level configuration. A wheel carries it in serein.config.
directory = Path(__file__).resolve().parents[1] / "config"
rules, labels = load(directory if directory.is_dir() else ROOT / "config")
