"""Absolute joint control for RoboTwin's dual-arm Aloha embodiment."""

from evoab.services.actor.contracts import ActorField, ActorProfile
from evoab.services.environment.contracts import NativeCommand
from evoab.tools.hybrid.adapters.arm_gripper import ArmActionLayout, ArmGripperBinding

NAME = "robotwin_aloha_joint"
CAMERAS = ("head_camera", "left_camera", "right_camera")
LAYOUT = {
    arm: ArmActionLayout(
        joints=tuple(f"{arm}_joint_{i}" for i in range(6)),
        gripper=f"{arm}_gripper",
    )
    for arm in ("left", "right")
}


def joint_profile(horizon):
    fields = []
    for layout in LAYOUT.values():
        fields.extend(ActorField(name=name, unit="rad", semantics="joint_position",
                                 frame="aloha_agilex_joint") for name in layout.joints)
        fields.append(ActorField(name=layout.gripper, unit="normalized",
                                 semantics="normalized_opening", minimum=0, maximum=1))
    return ActorProfile(
        name=NAME, cameras=list(CAMERAS), observation_fields=fields,
        action_fields=[field.model_copy(update={"minimum": None, "maximum": None})
                       if field.semantics == "normalized_opening" else field for field in fields],
        action_horizon=horizon, control_frequency_hz=30,
        image_convention="RGB HWC; model preprocessing belongs to the upstream adapter",
    )


class RoboTwinBinding(ArmGripperBinding):
    reviewer_supported = False
    native_opening_interpolation = True

    def _compile(self, row, state):
        # Native qpos interpolates the unbounded target before saturating each servo sample.
        return NativeCommand(values=[value for arm in LAYOUT
                                     for value in (*row[arm]["joints"], row[arm]["gripper_opening"])])


def create_binding(name, args, description, actor_info):
    profile = actor_info.profile
    if name != NAME or description.integration != "robotwin":
        raise ValueError("Expected a RoboTwin Aloha joint binding")
    if not isinstance(profile, ActorProfile) or profile != joint_profile(profile.action_horizon):
        raise ValueError("Actor must declare the RoboTwin Aloha absolute joint profile")
    return RoboTwinBinding(
        name=NAME, description=description, actor_info=actor_info, action_layout=LAYOUT,
        observation_encoder=lambda state: state["metadata"]["native_joint_action"],
        default_actions=50, max_actions=50,
    )
