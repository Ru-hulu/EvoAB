"""Identity and wire profile for the FLOWER LIBERO Object checkpoint."""
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from evoab.services.actor.contracts import ActorField, ActorProfile

NAME = "libero_flower_object"
CHECKPOINT_REPOSITORY = "mbreuss/flower_libero_object"
CHECKPOINT_REVISION = "6353955e81eec05bdb084572ad204898cecd1950"
CHECKPOINT_ID = f"{CHECKPOINT_REPOSITORY}@{CHECKPOINT_REVISION}"
FLOWER_REVISION = "acb32ee85719e51aa94139b184c64b1b29f11d33"
CAMERAS = ("agentview", "robot0_eye_in_hand")
HORIZON = 10
FREQUENCY = 20.0


def actor_profile():
    return ActorProfile(
        name=NAME, cameras=list(CAMERAS), control_frequency_hz=FREQUENCY,
        action_horizon=HORIZON, observation_fields=[],
        image_convention="Native LIBERO OpenGL HWC uint8 RGB, agentview and eye in hand",
        action_fields=[
            ActorField(name=name, unit="osc_normalized", semantics=semantics, frame="world",
                       control_point="tcp", reference="observation")
            for names, semantics in (
                (("dx", "dy", "dz"), "relative_tcp_translation"),
                (("drot_x", "drot_y", "drot_z"), "relative_tcp_rotation_vector"),
            )
            for name in names
        ] + [ActorField(name="gripper", unit="osc_normalized", semantics="gripper_closing_sign")],
    )


class FlowerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    native_root: Path
    checkpoint: Path
    checkpoint_revision: Literal[CHECKPOINT_REVISION] = CHECKPOINT_REVISION
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    florence_root: Path
    device: Literal["cpu", "cuda"] = "cuda"
    policy_rng_seed: int = Field(default=0, ge=0, lt=2**63)


def resolve_config(settings):
    return FlowerConfig.model_validate(settings)


def service_limits(config):
    return {"max_batch_size": 1}
