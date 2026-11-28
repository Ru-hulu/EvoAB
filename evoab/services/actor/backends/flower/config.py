"""Identity and wire profile for the published FLOWER CALVIN D checkpoint."""
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from evoab.services.actor.contracts import ActorField, ActorProfile

NAME = "calvin_flower_d"
CHECKPOINT_ID = "mbreuss/flower_calvin_d@64d4f698f737c1b9fb4e6cff2f8b7e0b3a53c8f9"
CHECKPOINT_SHA256 = "557cbb923c120c3b51b424640175d964df9f4459e9dd61904b645d633a92294c"
CONFIG_SHA256 = "4e5302cd0e5808f74aaeb9d3c2a14ea75a3e8d1875fee8ce974dad133356bfdb"
FLOWER_REVISION = "acb32ee85719e51aa94139b184c64b1b29f11d33"
CAMERAS = ("static", "gripper")
HORIZON = 10
FREQUENCY = 30.0


def actor_profile():
    return ActorProfile(
        name=NAME, cameras=list(CAMERAS), control_frequency_hz=FREQUENCY,
        action_horizon=HORIZON, observation_fields=[],
        image_convention="Native CALVIN HWC uint8 RGB, static and gripper, no flips",
        action_fields=[
            ActorField(name=name, unit="calvin_normalized", semantics=semantics, frame="world",
                       control_point="tcp", reference="previous_target")
            for names, semantics in (
                (("dx", "dy", "dz"), "relative_tcp_translation"),
                (("droll", "dpitch", "dyaw"), "relative_tcp_euler"),
            )
            for name in names
        ] + [ActorField(name="gripper", unit="calvin_normalized", semantics="gripper_opening_sign")],
    )


class FlowerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    native_root: Path
    checkpoint: Path
    checkpoint_sha256: Literal[CHECKPOINT_SHA256]
    florence_root: Path
    device: Literal["cpu", "cuda"] = "cuda"
    policy_rng_seed: int = Field(default=0, ge=0, lt=2**63)


def resolve_config(settings):
    return FlowerConfig.model_validate(settings)


def service_limits(config):
    return {"max_batch_size": 1}
