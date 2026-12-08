"""Model-facing gripper intents.

The environment service speaks only the primitive protocol.  These request
models describe higher-level tool intentions and therefore live beside the
tool programs that expand them into one or more ``StepRequest`` values.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any

from pydantic import Field

from evoab.envs.protocol.contracts import (
    Contract,
    FiniteFloat,
)


class MoveTarget(Contract):
    arm: str
    pose: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]
    gripper: FiniteFloat | None = Field(default=None, ge=0, le=1)


class MotionParameters(Contract):
    """Embodiment-owned interpolation and default arrival accuracy."""

    max_step_m: FiniteFloat = Field(default=0.04, gt=0)
    position_tolerance_m: FiniteFloat = Field(default=0.03, gt=0)
    orientation_tolerance_rad: FiniteFloat = Field(default=0.1, gt=0)


class PoseTolerance(Contract):
    position_m: FiniteFloat | None = Field(default=None, ge=0.001, le=0.1)
    orientation_rad: FiniteFloat | None = Field(default=None, ge=0.02, le=0.5)


def motion_parameters(overrides: Mapping[str, Any] | None = None) -> MotionParameters:
    """Resolve the connected embodiment's motion parameters independently of model input."""
    return MotionParameters.model_validate({} if overrides is None else overrides)


class MoveRequest(Contract):
    targets: list[MoveTarget] = Field(min_length=1)
    max_steps: int = Field(default=24, ge=1, le=40, strict=True)
    tolerance: PoseTolerance | None = None

    def parameters(self, defaults: MotionParameters) -> MotionParameters:
        if self.tolerance is None:
            return defaults
        overrides = {destination: value for source, destination in (
            ("position_m", "position_tolerance_m"), ("orientation_rad", "orientation_tolerance_rad")
        ) if (value := getattr(self.tolerance, source)) is not None}
        return defaults.model_copy(update=overrides)


class StationaryRequest(Contract):
    arms: list[str] = Field(min_length=1)
    grippers: dict[str, Annotated[FiniteFloat, Field(ge=0, le=1)]]
    closing_arms: set[str] = Field(default_factory=set)
    max_steps: int = Field(ge=1, le=40, strict=True)
