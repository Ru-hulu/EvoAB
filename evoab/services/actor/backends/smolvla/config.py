"""Configuration for the isolated LeRobot SmolVLA worker."""
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from evoab.services.actor.contracts import ActorProfile


class SmolVLAConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    worker_python: Path
    checkpoint: Path
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    model: str
    model_config_name: str
    profile: ActorProfile


def resolve_config(settings):
    return SmolVLAConfig.model_validate(settings)


def service_limits(config):
    return {"max_batch_size": 1, "max_sessions": 1}
