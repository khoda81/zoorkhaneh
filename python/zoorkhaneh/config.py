"""Typed configuration shared by the trainer and its research commands."""

from collections.abc import Sequence
from enum import StrEnum
from typing import Annotated, Literal

import tyro
from pydantic import ConfigDict, Field


class LatentMode(StrEnum):
    EPISODE = "episode"
    STEP = "step"
    CONSTANT = "constant"


type Device = Literal["cpu", "gpu"]
Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
PositiveFinite = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Seed = Annotated[int, Field(ge=0, lt=2**32)]
Capacity = Annotated[int, Field(ge=2, lt=2**31)]
CONFIG = ConfigDict(strict=True, extra="forbid", validate_default=True)
CLI_MARKERS = (tyro.conf.FlagCreatePairsOff, tyro.conf.DisallowNone)


def parse_config[T](schema: type[T], argv: Sequence[str] | None = None) -> T:
    return tyro.cli(schema, args=argv, config=CLI_MARKERS)
