"""Configuration for a local Evo1 inference service."""
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator

from evoab.services.actor.contracts import ActorProfile


class Evo1Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    upstream_url: str
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    model: str
    model_config_name: str
    profile: ActorProfile
    arm_key: Literal["metaworld_robot"] = "metaworld_robot"
    dataset_key: Literal["metaworld_dataset"] = "metaworld_dataset"

    @field_validator("upstream_url")
    @classmethod
    def local_url(cls, value):
        url = urlsplit(value)
        if (url.scheme not in ("ws", "wss") or url.hostname not in ("localhost", "127.0.0.1", "::1")
                or url.username or url.password):
            raise ValueError("Evo1 requires a credential-free local WebSocket endpoint")
        return value


def resolve_config(settings):
    return Evo1Config.model_validate(settings)


def service_limits(config):
    return {"max_batch_size": 1, "max_sessions": 1}
