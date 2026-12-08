"""Model-visible targets for robots that expose independent body motion."""

from evoab.envs.protocol.contracts import BODY_CAPABILITIES, BaseCommand, RequestRejected, TorsoCommand
from evoab.tools.toolkit import schema


def target_fields(capabilities):
    fields = {
        "base": {"forward_m": "Signed travel along the post-turn heading, metres.",
                 "turn_rad": "Relative yaw, positive counterclockwise, radians."},
        "torso": {"lift_m": "Absolute lift height in metres.",
                  "pitch_rad": "Absolute torso pitch in radians.",
                  "yaw_rad": "Absolute torso yaw in radians."},
    }
    return {name: {**schema({key: {"type": "number", "description": text} for key, text in properties.items()}),
                   "minProperties": 1}
            for name, properties in fields.items() if BODY_CAPABILITIES[name] in capabilities}


def body_command(capabilities, base, torso):
    if base is not None and torso is not None:
        raise RequestRejected("Select one motion group per call")
    group, values, command = ("base", base, BaseCommand) if base is not None else ("torso", torso, TorsoCommand)
    if BODY_CAPABILITIES[group] not in capabilities:
        raise RequestRejected(f"This episode does not support {group} motion")
    if not isinstance(values, dict) or not values or "kind" in values:
        raise RequestRejected(f"Specify named {group} target values")
    return command.model_validate(values)
