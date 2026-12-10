"""Select the transcript visible to a tool-calling role on each model request."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from nanobot.agent.context_governance import ContextGovernor, ModelRequestState
from nanobot.providers.base import ProviderCallContext

Message = dict[str, Any]


def arm_control_frames(environment: Any) -> dict[str, str]:
    """Map each declared arm name to its registered control frame."""
    arms = getattr(environment, "arms", None) or ()
    return {arm.name: arm.control_frame for arm in arms if getattr(arm, "name", None) and getattr(arm, "control_frame", None)}


def _decode_tool_payload(content: Any) -> dict[str, Any] | None:
    """Decode the leading JSON object from a successful tool message."""
    if not isinstance(content, str):
        return None
    text = content.lstrip()
    if not text.startswith("{"):
        return None
    try:
        payload, _ = json.JSONDecoder().raw_decode(text)
    except ValueError:
        return None
    if not isinstance(payload, dict) or payload.get("call_ok") is not True or payload.get("error"):
        return None
    return payload


def _strict_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _strict_float(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _format_arm_state(
    arm_data: Mapping[str, Any],
    *,
    control_frame: str | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {}
    frame = arm_data.get("control_frame") or control_frame
    if isinstance(frame, str) and frame:
        entry["control_frame"] = frame
    control_pose = arm_data.get("control_pose")
    if isinstance(control_pose, Mapping) and "position" in control_pose and "quaternion" in control_pose:
        entry["pose"] = {
            "position_m": control_pose["position"],
            "quaternion_wxyz": control_pose["quaternion"],
        }
    else:
        compact_pose = arm_data.get("pose")
        if (
            isinstance(compact_pose, (list, tuple))
            and len(compact_pose) == 6
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in compact_pose)
        ):
            entry["pose"] = {
                "position_m": list(compact_pose[:3]),
                "rpy_rad": list(compact_pose[3:]),
            }
    joints = arm_data.get("joints")
    if isinstance(joints, list) and joints:
        entry["joints_rad"] = joints
    else:
        joint_angles = arm_data.get("joint_angles_rad")
        if isinstance(joint_angles, Mapping) and joint_angles:
            entry["joints_rad"] = list(joint_angles.values())
    gripper: dict[str, Any] = {}
    if arm_data.get("gripper") is not None:
        gripper["opening"] = arm_data["gripper"]
    elif arm_data.get("gripper_opening") is not None:
        gripper["opening"] = arm_data["gripper_opening"]
    if arm_data.get("gripper_command") is not None:
        gripper["command"] = arm_data["gripper_command"]
    if arm_data.get("gripper_opening_m") is not None:
        gripper["opening_m"] = arm_data["gripper_opening_m"]
    else:
        metadata = arm_data.get("metadata")
        if isinstance(metadata, Mapping) and metadata.get("gripper_opening_m") is not None:
            gripper["opening_m"] = metadata["gripper_opening_m"]
    if gripper:
        entry["gripper"] = gripper
    return entry


def _extract_state_entry(
    payload: Mapping[str, Any],
    *,
    source: str,
    frames: Mapping[str, str],
) -> tuple[int | None, float | None, dict[str, Any]] | None:
    """Normalize a state-bearing tool payload into the embodiment-adaptive robot_state schema."""
    state = payload.get("state")
    if isinstance(state, Mapping) and isinstance(state.get("arms"), Mapping) and state["arms"]:
        arms = {
            name: _format_arm_state(data, control_frame=frames.get(name))
            for name, data in state["arms"].items()
            if isinstance(data, Mapping)
        }
        if not arms:
            return None
        step = _strict_int(state.get("native_steps"))
        observation = payload.get("observation")
        obs_version = _strict_int(observation.get("state_version")) if isinstance(observation, Mapping) else None
        state_version = (
            _strict_int(state.get("state_version"))
            if _strict_int(state.get("state_version")) is not None
            else _strict_int(payload.get("state_version"))
            if _strict_int(payload.get("state_version")) is not None
            else obs_version
        )
        record: dict[str, Any] = {}
        if step is not None:
            record["step"] = step
        if state_version is not None:
            record["state_version"] = state_version
        record["source"] = source
        record["arms"] = arms
        if isinstance(state.get("base"), Mapping):
            record["base"] = dict(state["base"])
        if isinstance(state.get("torso"), Mapping):
            record["torso"] = dict(state["torso"])
        return state_version, None, record

    raw_arms = payload.get("arms")
    measured_at = _strict_float(payload.get("measured_at"))
    if isinstance(raw_arms, Mapping) and raw_arms and measured_at is not None:
        arms = {
            name: _format_arm_state(data, control_frame=frames.get(name))
            for name, data in raw_arms.items()
            if isinstance(data, Mapping)
        }
        if not arms:
            return None
        state_version = _strict_int(payload.get("state_version"))
        step = _strict_int(payload.get("step"))
        record = {}
        if step is not None:
            record["step"] = step
        if state_version is not None:
            record["state_version"] = state_version
        record["measured_at"] = payload["measured_at"]
        record["source"] = source
        record["arms"] = arms
        if isinstance(payload.get("base"), Mapping):
            record["base"] = dict(payload["base"])
        if isinstance(payload.get("torso"), Mapping):
            record["torso"] = dict(payload["torso"])
        return state_version, measured_at, record

    return None


def _iter_maintained_blocks(messages: list[Message]):
    """Yield previously projected maintained state blocks carried forward by the runner."""
    for message in messages:
        if message.get("role") != "user":
            continue
        content = message.get("content")
        texts = (
            [content] if isinstance(content, str)
            else [block.get("text") for block in content if isinstance(block, Mapping) and block.get("type") == "text"]
            if isinstance(content, list) else []
        )
        for text in texts:
            if not isinstance(text, str):
                continue
            stripped = text.strip()
            if not stripped.startswith("{") or not stripped.endswith("}"):
                continue
            try:
                parsed = json.loads(stripped)
            except ValueError:
                continue
            if (isinstance(parsed, dict) and parsed
                    and set(parsed) <= {"robot_state", "located_objects"}):
                yield parsed


def format_robot_state_snapshot(
    state: Mapping[str, Any] | None,
    *,
    arm_control_frames: Mapping[str, str] | None = None,
    source: str = "initial",
) -> dict[str, Any] | None:
    """Normalize a raw EnvironmentState mapping into a robot_state pose snapshot."""
    if not isinstance(state, Mapping):
        return None
    extracted = _extract_state_entry({"state": state}, source=source, frames=arm_control_frames or {})
    return extracted[2] if extracted is not None else None


def _is_pose_snapshot(value: Any) -> bool:
    return isinstance(value, Mapping) and isinstance(value.get("arms"), Mapping) and bool(value["arms"])


def _snapshot_keys(snapshot: Mapping[str, Any]) -> tuple[int | None, float | None]:
    return _strict_int(snapshot.get("state_version")), _strict_float(snapshot.get("measured_at"))


def latest_robot_state(
    messages: list[Message],
    *,
    arm_control_frames: Mapping[str, str] | None = None,
    initial_state: Mapping[str, Any] | None = None,
    current_state: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Maintain required ``initial_pose`` and monotonic ``now_pose`` robot_state snapshots.

    ``initial_pose`` captures the episode's Step-0 starting state (pinned when
    ``initial_state`` is supplied or carried forward from a maintained slot)
    and never rolls forward on subsequent moves. ``now_pose`` starts from
    ``current_state`` / ``initial_state`` and advances monotonically by
    ``(state_version, measured_at)`` across state-bearing tool receipts so
    historical lookups or failed calls never roll it back.
    """
    frames = arm_control_frames or {}
    pinned_initial: dict[str, Any] | None = dict(initial_state) if _is_pose_snapshot(initial_state) else None
    inferred_initial: dict[str, Any] | None = None
    inferred_initial_version: int | None = None
    max_version: int | None = None
    max_measured_at: float | None = None
    latest: dict[str, Any] | None = None

    def _record_initial(version: int | None, record: dict[str, Any]) -> None:
        nonlocal inferred_initial, inferred_initial_version
        if pinned_initial is not None:
            return
        if inferred_initial is None:
            inferred_initial = dict(record)
            inferred_initial_version = version
        elif version == 0 and inferred_initial_version != 0:
            inferred_initial = dict(record)
            inferred_initial_version = 0

    def _merge(version: int | None, measured_at: float | None, record: dict[str, Any]) -> None:
        nonlocal max_version, max_measured_at, latest
        if version is not None:
            if max_version is not None:
                if version < max_version:
                    return
                if version == max_version:
                    if measured_at is not None and max_measured_at is not None and measured_at < max_measured_at:
                        return
                    if measured_at is not None and (max_measured_at is None or measured_at >= max_measured_at):
                        max_measured_at = measured_at
                    latest = record
                    return
            elif version == 0 and max_measured_at is not None and record.get("source") == "view_env_state":
                # Do not let a historical step-0 lookup roll back an unversioned live measurement.
                return
            max_version = version
            if measured_at is not None and (max_measured_at is None or measured_at >= max_measured_at):
                max_measured_at = measured_at
            latest = record
        elif measured_at is not None:
            if max_measured_at is not None and measured_at < max_measured_at:
                return
            max_measured_at = measured_at
            latest = record
        elif latest is None:
            latest = record

    if pinned_initial is not None:
        _merge(*_snapshot_keys(pinned_initial), dict(pinned_initial))
    if _is_pose_snapshot(current_state):
        current_copy = dict(current_state)
        _merge(*_snapshot_keys(current_copy), current_copy)

    for block in _iter_maintained_blocks(messages):
        prior = block.get("robot_state")
        if not isinstance(prior, Mapping):
            continue
        prior_initial = prior.get("initial_pose")
        if pinned_initial is None and _is_pose_snapshot(prior_initial):
            pinned_initial = dict(prior_initial)
        prior_now = prior.get("now_pose")
        if _is_pose_snapshot(prior_now):
            now_copy = dict(prior_now)
            _record_initial(_strict_int(now_copy.get("state_version")), now_copy)
            _merge(*_snapshot_keys(now_copy), now_copy)
        elif _is_pose_snapshot(prior):
            legacy = dict(prior)
            _record_initial(_strict_int(legacy.get("state_version")), legacy)
            _merge(*_snapshot_keys(legacy), legacy)

    for message in messages:
        if message.get("role") != "tool":
            continue
        payload = _decode_tool_payload(message.get("content"))
        if payload is None:
            continue
        source = str(message.get("name") or "tool")
        extracted = _extract_state_entry(payload, source=source, frames=frames)
        if extracted is None:
            continue
        version, measured_at, record = extracted
        _record_initial(version, record)
        _merge(version, measured_at, record)

    initial_pose = pinned_initial if pinned_initial is not None else inferred_initial
    if initial_pose is None and latest is None:
        return None
    resolved_initial = dict(initial_pose if initial_pose is not None else latest)
    resolved_now = dict(latest if latest is not None else initial_pose)
    return {
        "initial_pose": resolved_initial,
        "now_pose": resolved_now,
    }


def _normalize_target_key(name: Any) -> str | None:
    if not isinstance(name, str):
        return None
    normalized = " ".join(name.strip().lower().split())
    return normalized or None


def _extract_locate_entries(payload: Mapping[str, Any]) -> list[tuple[str, int | None, dict[str, Any]]]:
    """Normalize a successful locate payload into zero or more maintained located_objects entries."""
    method = payload.get("method")
    if method not in ("pixels", "segment", "triangulate"):
        return []
    raw_version = payload.get("state_version")
    state_version = raw_version if isinstance(raw_version, int) and not isinstance(raw_version, bool) else None
    snapshot_id = payload.get("snapshot_id")
    base: dict[str, Any] = {"method": method}
    if isinstance(payload.get("camera"), str) and payload["camera"]:
        base["camera"] = payload["camera"]
    if state_version is not None:
        base["state_version"] = state_version
    if isinstance(snapshot_id, str) and snapshot_id:
        base["snapshot_id"] = snapshot_id

    if method == "pixels" and isinstance(payload.get("targets"), list):
        entries: list[tuple[str, int | None, dict[str, Any]]] = []
        for item in payload["targets"]:
            if not isinstance(item, Mapping):
                continue
            key = _normalize_target_key(item.get("target"))
            geometry = item.get("geometry")
            if key is None or not isinstance(geometry, Mapping):
                continue
            valid_count = geometry.get("valid_count")
            median = geometry.get("median_xyz")
            if not isinstance(valid_count, int) or valid_count <= 0 or median is None:
                continue
            entry: dict[str, Any] = {"frame": "world", **base, "position_m": median}
            if isinstance(geometry.get("bounds_xyz"), Mapping):
                entry["bounds_m"] = dict(geometry["bounds_xyz"])
            if isinstance(geometry.get("z_percentiles"), Mapping):
                entry["z_m"] = dict(geometry["z_percentiles"])
            if isinstance(geometry.get("points_xyz"), list) and geometry["points_xyz"]:
                entry["points_m"] = geometry["points_xyz"]
            entries.append((key, state_version, entry))
        return entries

    key = _normalize_target_key(payload.get("target") or (payload.get("prompt") if method == "segment" else None))
    if key is None:
        return []

    if method == "pixels":
        geometry = payload.get("geometry")
        if not isinstance(geometry, Mapping):
            return []
        valid_count = geometry.get("valid_count")
        median = geometry.get("median_xyz")
        if not isinstance(valid_count, int) or valid_count <= 0 or median is None:
            return []
        entry = {"frame": "world", **base, "position_m": median}
        if isinstance(geometry.get("bounds_xyz"), Mapping):
            entry["bounds_m"] = dict(geometry["bounds_xyz"])
        if isinstance(geometry.get("z_percentiles"), Mapping):
            entry["z_m"] = dict(geometry["z_percentiles"])
        if isinstance(geometry.get("points_xyz"), list) and geometry["points_xyz"]:
            entry["points_m"] = geometry["points_xyz"]
        return [(key, state_version, entry)]

    if method == "segment":
        if payload.get("found") is not True:
            return []
        geometry = payload.get("geometry")
        has_3d = (
            isinstance(geometry, Mapping)
            and geometry.get("median_xyz") is not None
            and payload.get("geometry_valid") is not False
        )
        if has_3d:
            entry = {"frame": "world", **base, "position_m": geometry["median_xyz"]}
            if isinstance(geometry.get("bounds_xyz"), Mapping):
                entry["bounds_m"] = dict(geometry["bounds_xyz"])
            if isinstance(geometry.get("z_percentiles"), Mapping):
                entry["z_m"] = dict(geometry["z_percentiles"])
        elif isinstance(payload.get("box"), list) and len(payload["box"]) == 4:
            entry = {"frame": "image", **base}
        else:
            return []
        if isinstance(payload.get("box"), list) and len(payload["box"]) == 4:
            entry["box_xyxy"] = payload["box"]
        if isinstance(payload.get("score"), (int, float)) and not isinstance(payload.get("score"), bool):
            entry["score"] = payload["score"]
        return [(key, state_version, entry)]

    # method == "triangulate"
    geometry = payload.get("geometry")
    if isinstance(geometry, Mapping):
        if geometry.get("valid") is not True or geometry.get("point_xyz") is None:
            return []
        observations = payload.get("observations")
        cameras = [
            item["camera"] for item in observations
            if isinstance(item, Mapping) and isinstance(item.get("camera"), str)
        ] if isinstance(observations, list) else []
        entry = {"frame": "world", **base}
        if cameras:
            entry["cameras"] = cameras
        entry["position_m"] = geometry["point_xyz"]
        return [(key, state_version, entry)]

    batch = payload.get("points")
    if isinstance(batch, list) and batch:
        valid_points = [
            item["geometry"]["point_xyz"]
            for item in batch
            if isinstance(item, Mapping)
            and isinstance(item.get("geometry"), Mapping)
            and item["geometry"].get("valid") is True
            and item["geometry"].get("point_xyz") is not None
        ]
        if not valid_points:
            return []
        entry = {"frame": "world", **base, "points_m": valid_points}
        if isinstance(payload.get("table_plane"), Mapping):
            entry["table_plane"] = dict(payload["table_plane"])
        return [(key, state_version, entry)]

    return []


def latest_located_objects(messages: list[Message]) -> dict[str, dict[str, Any]]:
    """Maintain per-object locate results across compacted turns without rolling back."""
    objects: dict[str, dict[str, Any]] = {}
    versions: dict[str, int] = {}

    def _merge(key: str, version: int | None, entry: dict[str, Any]) -> None:
        prev = versions.get(key)
        if version is not None:
            if prev is not None and version < prev:
                return
            versions[key] = version
        elif prev is not None:
            return
        objects[key] = entry

    for block in _iter_maintained_blocks(messages):
        prior = block.get("located_objects")
        if not isinstance(prior, Mapping):
            continue
        for raw_key, value in prior.items():
            key = _normalize_target_key(raw_key)
            if key is None or not isinstance(value, Mapping):
                continue
            raw_version = value.get("state_version")
            version = raw_version if isinstance(raw_version, int) and not isinstance(raw_version, bool) else None
            _merge(key, version, dict(value))

    for message in messages:
        if message.get("role") != "tool" or message.get("name") != "locate":
            continue
        payload = _decode_tool_payload(message.get("content"))
        if payload is None:
            continue
        for entry in _extract_locate_entries(payload):
            _merge(*entry)
    return objects


def maintained_state_message(
    robot_state: Mapping[str, Any] | None,
    located_objects: Mapping[str, Mapping[str, Any]] | None = None,
) -> Message | None:
    """Encode the maintained robot_state and located_objects slots into one user message."""
    payload: dict[str, Any] = {}
    if robot_state is not None:
        payload["robot_state"] = dict(robot_state)
    if located_objects:
        payload["located_objects"] = {key: dict(value) for key, value in located_objects.items()}
    if not payload:
        return None
    return {
        "role": "user",
        "content": json.dumps(payload, ensure_ascii=False),
    }


def latest_tool_turn(
    initial: list[Message],
    messages: list[Message],
    *,
    arm_control_frames: Mapping[str, str] | None = None,
    initial_robot_state: Mapping[str, Any] | None = None,
    current_robot_state: Mapping[str, Any] | None = None,
) -> list[Message]:
    """Keep the fixed prompt, maintained state slots, and newest tool-call batch."""
    state = latest_robot_state(
        messages,
        arm_control_frames=arm_control_frames,
        initial_state=initial_robot_state,
        current_state=current_robot_state,
    )
    objects = latest_located_objects(messages)
    slot = maintained_state_message(state, objects)
    prefix = [*initial, slot] if slot is not None else list(initial)
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if message.get("role") == "assistant" and message.get("tool_calls"):
            return [*prefix, *messages[index:]]
    return [*prefix, *messages[len(initial):]] if slot is not None else messages


async def no_history_summary(history: list[Message], previous_summary: str | None) -> None:
    """The SDK reports a context limit if the fixed prompt and one turn cannot fit."""
    return None


def turn_observation_message(metadata: Mapping[str, Any], images: Sequence[Any]) -> Message:
    """Build one user message carrying the current turn's frozen observation metadata and RGB images."""
    from nanobot.utils.helpers import build_image_content_blocks
    from evoab.agent.calls import encode_model_image

    snapshot_id = metadata.get("snapshot_id")
    blocks: list[dict[str, Any]] = [
        {"type": "text", "text": json.dumps({"current_observation": dict(metadata)}, ensure_ascii=False)},
    ]
    for image in images:
        data, mime = encode_model_image(image.data, image.mime_type)
        caption = image.caption or (
            f"(current view: {image.name or 'camera'}, snapshot_id={snapshot_id})"
            if snapshot_id else f"(current view: {image.name or 'camera'})"
        )
        blocks += build_image_content_blocks(data, mime, image.name or "image", caption)
    return {"role": "user", "content": blocks}


class ToolTurnContext(ContextGovernor):
    """Project each request before SDK normalization, budget checks and retries."""

    def __init__(
        self,
        initial: list[Message],
        *,
        arm_control_frames: Mapping[str, str] | None = None,
        initial_robot_state: Mapping[str, Any] | None = None,
        current_robot_state: Mapping[str, Any] | None = None,
        observation_provider: Callable[[], tuple[dict[str, Any], list[Any]] | None] | None = None,
    ) -> None:
        super().__init__()
        self.initial_messages = initial
        self.arm_control_frames = dict(arm_control_frames or {})
        self.initial_robot_state = dict(initial_robot_state) if _is_pose_snapshot(initial_robot_state) else None
        self.current_robot_state = dict(current_robot_state) if _is_pose_snapshot(current_robot_state) else None
        self.observation_provider = observation_provider

    async def prepare_request(
        self, state: ModelRequestState, messages: list[Message], *,
        tool_definitions: list[Message] | None, transcript: list[Message] | None = None,
    ) -> tuple[list[Message], ProviderCallContext | None]:
        window = latest_tool_turn(
            self.initial_messages,
            messages,
            arm_control_frames=self.arm_control_frames,
            initial_robot_state=self.initial_robot_state,
            current_robot_state=self.current_robot_state,
        )
        if self.observation_provider is not None:
            provided = await asyncio.to_thread(self.observation_provider)
            if provided is not None:
                obs_metadata, obs_images = provided
                window = [*window, turn_observation_message(obs_metadata, obs_images)]
        # A provider continuation could bring older turns back into the request.
        return await super().prepare_request(state, window, tool_definitions=tool_definitions, transcript=None)
