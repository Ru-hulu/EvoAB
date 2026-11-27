"""Bind the Evo1 MT50 policy to MetaWorld's native Sawyer action space."""
from PIL import Image
import numpy as np

from evoab.services.actor.contracts import ActorField, ActorObservation, ActorProfile, NumericChunk, validate_prediction
from evoab.services.actor.images import encode_image
from evoab.services.environment.contracts import NativeCommand, StepRequest
from evoab.tools.hybrid.contracts import HybridCapabilities, Proposal, StepOutcome
from evoab.tools.hybrid.decisions import validate_decision

NAME = "metaworld_evo1"
CAMERA = "corner2"
HORIZON = 50
PREFIX = 15
FREQUENCY = 80.0


def actor_profile():
    return ActorProfile(
        name=NAME, cameras=[CAMERA], control_frequency_hz=FREQUENCY, action_horizon=HORIZON,
        image_convention="Native MetaWorld corner2 RGB; Evo1 preprocessing is applied by its backend",
        observation_fields=[ActorField(name=f"native_observation_{i}", unit="native",
                                       semantics="metaworld_observation") for i in range(8)],
        action_fields=[ActorField(name=name, unit="native", semantics="metaworld_action")
                       for name in ("dx", "dy", "dz", "gripper")],
    )


class MetaWorldEvo1Binding:
    reviewer_supported = False
    reviewer_prompt = None
    action_horizon = HORIZON
    capabilities = HybridCapabilities(
        groups=("arm",), constraint_schema={"type": "object", "additionalProperties": False},
        default_actions=PREFIX, max_actions=PREFIX, default_max_chunks=8,
    )

    def validate_scope(self, active_groups, constraints):
        if active_groups != ["arm"] or constraints != {}:
            raise ValueError("MetaWorld Evo1 requires active_groups=['arm'] and empty constraints")
        return {}

    def encode_observation(self, inputs, instruction):
        state = inputs.manifest["state"]["metadata"]["evo1_observation"]
        with Image.open(inputs.images[CAMERA]) as frame:
            image = encode_image(np.asarray(frame.convert("RGB")))
        return ActorObservation(instruction=instruction, state=state, images={CAMERA: image})

    def decode_prediction(self, prediction, manifest, images, scope):
        if not isinstance(prediction, NumericChunk):
            raise ValueError("MetaWorld Evo1 requires numeric actions")
        validate_prediction(prediction, actor_profile())
        values = np.asarray(prediction.actions, dtype=np.float32)
        state = manifest["state"]
        return Proposal(rows=values.tolist(), state_version=state["state_version"],
                        current_state=state["arms"], images=images, raw_actions=values,
                        scoped_actions=np.clip(values, -1, 1), metadata={"action_kind": "native_metaworld"})

    def preview(self, proposal, environment):
        return {}

    def review_context(self, proposal, scope):
        return {"current_state": proposal.current_state, "preview": proposal.preview,
                "episode_started": proposal.state_version > 0}

    def validate_decision(self, decision, context, actions_per_chunk):
        return validate_decision(decision, context, actions_per_chunk)

    def plan(self, proposal, decision, scope):
        return proposal.rows[:decision["steps"]] if decision["mode"] == "student" else []

    def compile_row(self, row, state):
        return NativeCommand(values=row)

    def dispatch(self, environment, command, expected_state_version):
        return environment.step(StepRequest(command=command, expected_state_version=expected_state_version))

    def outcome(self, reply, command):
        completed = reply.execution_status == "completed"
        return StepOutcome(status=reply.execution_status, completed_samples=int(completed),
                           duration_s=1 / FREQUENCY if completed else None,
                           execution_started=reply.state_after.native_steps > reply.state_before.native_steps,
                           stop_reason="native_terminal" if reply.state_after.ended else None,
                           feedback=reply.feedback)


def create_binding(name, args, description, actor_info):
    environment = description.environment
    if (name != NAME or description.integration != "metaworld"
            or environment.action_binding != NAME or environment.control_frequency_hz != FREQUENCY
            or not {CAMERA} <= {camera.name for camera in environment.cameras}
            or actor_info.profile != actor_profile()):
        raise ValueError("MetaWorld Evo1 requires the native Evo1 episode and matching actor profile")
    return MetaWorldEvo1Binding()
