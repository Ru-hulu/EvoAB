"""Bind FLOWER image observations and action chunks to native CALVIN."""
from PIL import Image
import numpy as np

from evoab.services.actor.contracts import ActorObservation, NumericChunk, validate_prediction
from evoab.services.actor.backends.flower.config import (
    CAMERAS, CHECKPOINT_ID, CHECKPOINT_SHA256, FREQUENCY, HORIZON, NAME, actor_profile,
)
from evoab.services.actor.images import encode_image
from evoab.services.environment.contracts import NativeCommand, StepRequest
from evoab.tools.hybrid.contracts import HybridCapabilities, Proposal, StepOutcome
from evoab.tools.hybrid.decisions import validate_decision


class CalvinFlowerBinding:
    name = NAME
    reviewer_supported = False
    reviewer_prompt = None
    action_horizon = HORIZON
    capabilities = HybridCapabilities(
        groups=("arm",), constraint_schema={"type": "object", "additionalProperties": False},
        default_actions=HORIZON, max_actions=HORIZON, default_max_chunks=8,
    )

    def validate_scope(self, active_groups, constraints):
        if active_groups != ["arm"] or constraints != {}:
            raise ValueError("CALVIN FLOWER requires active_groups=['arm'] and empty constraints")
        return {}

    def encode_observation(self, inputs, instruction):
        images = {}
        for camera in CAMERAS:
            with Image.open(inputs.images[camera]) as frame:
                images[camera] = encode_image(np.asarray(frame.convert("RGB")))
        return ActorObservation(instruction=instruction, state=[], images=images)

    def decode_prediction(self, prediction, manifest, images, scope):
        if not isinstance(prediction, NumericChunk):
            raise ValueError("CALVIN FLOWER requires numeric actions")
        validate_prediction(prediction, actor_profile())
        raw = np.asarray(prediction.actions)
        actions = raw.copy()
        # The upstream evaluation wrapper thresholds the gripper and leaves the six pose deltas intact.
        actions[:, -1] = np.where(raw[:, -1] > 0, 1, -1)
        state = manifest["state"]
        return Proposal(rows=actions.tolist(), state_version=state["state_version"],
                        current_state=state["arms"], images=images, raw_actions=raw,
                        scoped_actions=actions, metadata={"action_kind": "calvin_relative"})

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
    if (name != NAME or description.integration != "calvin"
            or "native" not in description.capabilities
            or environment.action_binding != NAME or environment.control_frequency_hz != FREQUENCY
            or not set(CAMERAS) <= {camera.name for camera in environment.cameras}
            or actor_info.profile != actor_profile()
            or actor_info.model != CHECKPOINT_ID or actor_info.checkpoint_sha256 != CHECKPOINT_SHA256):
        raise ValueError("CALVIN FLOWER requires a native scene D episode and matching actor profile")
    return CalvinFlowerBinding()
