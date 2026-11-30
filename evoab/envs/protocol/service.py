"""Shared episode lifecycle, execution, publication, and archival.

The motion lock belongs to one episode. Snapshot reads never acquire it and
never enter a simulator's owner queue, so observers can read during motion.
"""
from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import replace
from typing import Any

from evoab.envs.protocol.contracts import (
    GoalRegionRequest,
    GoalRegionReply,
    ActionReply,
    CaptureRequest,
    EpisodeInfo,
    FinishRequest,
    HOLD_CURRENT_POSE,
    LIVE_ROBOT_STATE,
    POSE_PATH_COLLISION,
    POSE_PATH_IK,
    PosePathCheckReply,
    PosePathCheckRequest,
    PosePathFailure,
    PreviewRequest,
    RequestIdentity,
    RequestRejected,
    StateMeasurement,
    StepRequest,
)
from evoab.envs.protocol.primitive import PrimitiveExecutor
from evoab.envs.protocol.snapshots import CapturedObservation, SnapshotStore

from .backend import EnvironmentBackend


class ServiceError(RuntimeError):
    def __init__(self, code: str, message: str, *, status: int = 409,
                 execution_status: str = "not_started", details: dict | None = None):
        super().__init__(message)
        self.code, self.status = code, status
        self.execution_status = execution_status
        self.details = details or {}


class EnvironmentService:
    """Expose one prepared native episode through the environment protocol.

    Gripper steps and opt-in device segments forward low-level commands to
    native adapters. Model-level programs remain in tools. Real-time servo
    loops execute locally in a native controller, never as network ticks.
    """

    def __init__(self, backend: EnvironmentBackend, info: EpisodeInfo, artifacts, snapshots=None):
        self.backend, self.artifacts = backend, artifacts
        self._info = info.model_copy(deep=True)
        if "pose" in self._info.capabilities and HOLD_CURRENT_POSE not in self._info.capabilities:
            self._info.capabilities.append(HOLD_CURRENT_POSE)
        self._measure_state: Callable[[], StateMeasurement] | None = getattr(backend, "measure_state", None)
        if self._measure_state is not None and LIVE_ROBOT_STATE not in self._info.capabilities:
            self._info.capabilities.append(LIVE_ROBOT_STATE)
        self._check_pose_path: Callable[[PosePathCheckRequest], PosePathFailure | None] | None = (
            getattr(backend, "check_pose_path", None)
        )
        checks_collisions = getattr(backend, "checks_pose_path_collisions", None)
        self._collision_checked = False
        if self._check_pose_path is not None and self._measure_state is not None:
            if POSE_PATH_IK not in self._info.capabilities:
                self._info.capabilities.append(POSE_PATH_IK)
            self._collision_checked = checks_collisions is not None and checks_collisions()
            if self._collision_checked and POSE_PATH_COLLISION not in self._info.capabilities:
                self._info.capabilities.append(POSE_PATH_COLLISION)
        # Publish integration-owned static resources before any host exposes episode info.
        # This also covers prepared/batched hosts that do not use the standalone server.
        metadata = self._info.environment.metadata
        if metadata.get("goal_region_search") and "goal_region_search" not in self._info.capabilities:
            self._info.capabilities.append("goal_region_search")
        payloads = metadata.pop("artifact_payloads", {})
        if payloads:
            metadata.setdefault("artifacts", {}).update({
                name: artifacts.put_json(payload) for name, payload in payloads.items()
            })
        texts = metadata.pop("artifact_texts", {})
        if texts:
            metadata.setdefault("artifacts", {}).update({
                name: artifacts.put_bytes(item["text"].encode(), item["media_type"])
                for name, item in texts.items()
            })
        if metadata.get("robot_resources"):
            metadata["robot_resources"] = [
                {**item, "artifact": metadata["artifacts"][item["name"]]}
                for item in metadata["robot_resources"]
            ]
        self.snapshots = snapshots or SnapshotStore(artifacts)
        self._motion_lock = threading.RLock()
        self._state_lock = threading.RLock()
        self._requests: dict[str, dict[str, Any]] = {}
        self._next_sequence = 1
        self._lifecycle = "active"
        self._outcome: dict | None = None
        self._closed = False
        self._last_published_step = -1
        self._image_stride = metadata.get("image_recording_stride")
        if self._image_stride is not None and (type(self._image_stride) is not int or self._image_stride < 1):
            raise ValueError("Image recording stride must be a positive native step count")
        if self._image_stride and artifacts.root is not None:
            self._info.capabilities.append("sampled_image_index")
        self._next_image_step = 0
        self._current_state_version = 0
        self._publication_error: str | None = None
        self.primitive = PrimitiveExecutor(backend, on_step=self._on_step)
        if self._image_stride is not None and hasattr(backend, "set_image_recording_callback"):
            backend.set_image_recording_callback(self._record_native_sample)

    def initialize(self) -> dict:
        """Publish the state prepared by the host; connecting clients never reset it."""
        with self._motion_lock:
            return self._capture(record=True, sample=True)

    def info(self) -> EpisodeInfo:
        with self._state_lock:
            return self._info.model_copy(update={
                "lifecycle": self._lifecycle, "next_sequence": self._next_sequence,
            }, deep=True)

    def latest_snapshot(self) -> dict:
        result = self.snapshots.latest()
        with self._state_lock:
            return dict(result, source_current_state_version=self._current_state_version,
                        publication_error=self._publication_error)

    def snapshot(self, snapshot_id: str) -> dict:
        return self.snapshots.get(snapshot_id)

    def record(self, index: int = -1) -> dict:
        return self.snapshots.record(index)

    def measure_state(self) -> StateMeasurement:
        """Read live measurements without creating a snapshot or action receipt."""
        if self._measure_state is None:
            raise ServiceError("unsupported_capability", "Live robot state is unavailable", status=404)
        with self._motion_lock:
            if self._closed:
                raise ServiceError("episode_closed", "The episode is closed")
            try:
                return self._measure_state()
            except (OSError, RuntimeError, ValueError) as error:
                raise ServiceError("state_unavailable", f"Could not measure robot state: {error}",
                                   status=503) from error

    def request_status(self, request_id: str) -> dict:
        with self._state_lock:
            if request_id not in self._requests:
                raise KeyError(request_id)
            return dict(self._requests[request_id])

    def check_pose_path(self, request: PosePathCheckRequest) -> PosePathCheckReply:
        """Solve under the episode lock without allocating an execution receipt."""
        if self._check_pose_path is None:
            raise ServiceError("unsupported_capability", "Pose path IK is unavailable", status=404)
        with self._motion_lock:
            if self._closed:
                raise ServiceError("episode_closed", "The episode is closed")
            state = self.backend.read_state()
            if state.state_version != request.start.state.state_version:
                raise ServiceError("stale_state", "Pose path start state is stale")
            if state.ended:
                raise ServiceError("episode_closed", "The episode has ended")
            failure = self._check_pose_path(request)
            return PosePathCheckReply(
                state_version=state.state_version,
                solved_waypoints=len(request.waypoints) if failure is None else failure.waypoint_index,
                failure=failure,
                collision_checked=self._collision_checked,
            )

    def outcome(self) -> dict:
        with self._state_lock:
            if self._outcome is None:
                raise ServiceError("not_finished", "The episode has not been finalized")
            return dict(self._outcome)

    def step(self, identity: RequestIdentity, request: StepRequest) -> dict:
        """Execute one low-level command after checking its state version.

        Keeping the version check beside the physical step prevents a tool from
        applying a command planned against an observation that is already stale.
        The tool layer owns any multi-step loop or stopping policy.
        """
        def execute() -> dict:
            current = self.backend.read_state()
            if current.state_version != request.expected_state_version:
                raise RequestRejected("Stale action proposal; capture a fresh observation")
            return self.primitive.step(request.command)

        return self._run(identity, execute)

    def capture(self, identity: RequestIdentity, request: CaptureRequest) -> dict:
        with self._motion_lock:
            self._begin(identity)
            try:
                result = self._capture(request, record=True)
            except Exception as error:
                self._fail(identity, error, "not_started")
                if isinstance(error, (RequestRejected, ServiceError)):
                    raise
                raise ServiceError("capture_failed", "Image capture failed; no physical action was executed",
                                   status=500, execution_status="not_started") from error
            self._complete(identity, result)
            return result

    def preview(self, identity: RequestIdentity, request: PreviewRequest) -> dict:
        with self._motion_lock:
            self._begin(identity)
            try:
                if self.backend.read_state().state_version != request.expected_state_version:
                    raise RequestRejected("Preview observation is stale")
                result = self.backend.preview_joints(request.commands)
            except Exception as error:
                self._fail(identity, error, "not_started")
                raise
            self._complete(identity, result)
            return result

    def solve_goal_region(self, identity: RequestIdentity, request: GoalRegionRequest) -> dict:
        with self._motion_lock:
            self._begin(identity)
            try:
                if "goal_region_search" not in self._info.capabilities:
                    raise RequestRejected("Environment does not support goal-region search")
                if self.backend.read_state().state_version != request.expected_state_version:
                    raise RequestRejected("Goal-region observation is stale")
                result = GoalRegionReply.model_validate(self.backend.solve_goal_region(request))
                if result.state_version != request.expected_state_version:
                    raise RequestRejected("Goal-region result is stale")
                result = result.model_dump(mode="json")
            except Exception as error:
                self._fail(identity, error, "not_started")
                raise
            self._complete(identity, result)
            return result

    def finish(self, identity: RequestIdentity, request: FinishRequest) -> dict:
        with self._motion_lock:
            self._begin(identity, finishing=True)
            with self._state_lock:
                self._lifecycle = "finishing"
            try:
                outcome = self.backend.finish(request.reason, request.status)
                artifact, artifact_error = self._archive(outcome)
                result = {"outcome": outcome, "artifact": artifact, "artifact_error": artifact_error}
                # Closing the native handle releases only this episode's room.
                self.backend.close()
                self._closed = True
                with self._state_lock:
                    self._outcome = result
                    self._lifecycle = "finished"
            except Exception as error:
                with self._state_lock:
                    self._lifecycle = "failed"
                self._fail(identity, error, "unknown")
                raise
            self._complete(identity, result)
            return result

    def close(self, reason: str = "server_shutdown") -> None:
        """Host shutdown waits for the episode's current action before releasing it."""
        with self._motion_lock:
            if not self._closed:
                try:
                    if self._outcome is None:
                        outcome = self.backend.finish(reason, None)
                        ref, error = self._archive(outcome)
                        self._outcome = {"outcome": outcome, "artifact": ref, "artifact_error": error}
                finally:
                    self.backend.close()
                    self._closed = True
                    self._lifecycle = "finished"
            self.artifacts.close()

    def _begin(self, identity: RequestIdentity, *, finishing: bool = False) -> None:
        with self._state_lock:
            if identity.episode_id != self._info.episode_id:
                raise ServiceError("episode_mismatch", "The URL belongs to another episode")
            if identity.request_id in self._requests:
                raise ServiceError("duplicate_request", "Read the existing request result; do not replay it")
            if identity.sequence != self._next_sequence:
                raise ServiceError("sequence_mismatch", "Unexpected request sequence",
                                   details={"next_sequence": self._next_sequence})
            if self._lifecycle != "active" and not (finishing and self._lifecycle == "failed"):
                raise ServiceError("episode_closed", "The episode no longer accepts requests")
            self._next_sequence += 1
            self._requests[identity.request_id] = {"status": "running", "identity": identity.model_dump()}

    def _run(self, identity: RequestIdentity, execute: Callable[[], dict]) -> dict:
        with self._motion_lock:
            self._begin(identity)
            try:
                before = self.backend.read_state()
            except Exception as error:
                self._fail(identity, error, "unknown")
                raise ServiceError("state_unavailable", "Native state could not be read",
                                   status=500, execution_status="unknown") from error
            try:
                feedback = execute()
                after = self.backend.read_state()
            except RequestRejected as error:
                after = self.backend.read_state()
                if after.native_steps == before.native_steps:
                    self._fail(identity, error, "not_started")
                    raise
                feedback = {"stop_reason": "planning_rejected", "error": str(error),
                            "steps_executed": after.native_steps - before.native_steps}
            except Exception as error:
                # A native exception can follow a successful physics step. Do not
                # infer zero execution from the absence of an acknowledgement.
                self._fail(identity, error, "unknown")
                raise ServiceError("execution_unknown", "Native execution did not return a complete receipt",
                                   status=500, execution_status="unknown") from error
            snapshot = None
            publication_error = None
            try:
                snapshot = self._capture(record=True, sample=True)
            except Exception as error:  # noqa: BLE001 - preserve the physical receipt if publication fails.
                publication_error = f"{type(error).__name__}: {error}"
            trace, archive_error = self._archive({
                "identity": identity.model_dump(), "state_before": before.model_dump(),
                "state_after": after.model_dump(), "feedback": feedback,
            })
            reason = feedback.get("stop_reason")
            status = "partial" if reason in {"planning_rejected", "unsafe_motion", "tracking_interrupted"} else "completed"
            if not feedback.get("accepted", True):
                status = "rejected"
            if reason == "planning_rejected" and after.native_steps == before.native_steps:
                status = "rejected"
            result = ActionReply(
                identity=identity, state_before=before, state_after=after,
                feedback=feedback, snapshot=snapshot, trace=trace,
                artifact_error=archive_error or publication_error,
                execution_status=status,
            ).model_dump(mode="json")
            self._complete(identity, result)
            return result

    def _capture(self, request: CaptureRequest | None = None, *, record: bool = False,
                 sample: bool = False) -> dict:
        request = request or CaptureRequest(high_resolution=False)
        captured = self.backend.capture(request.cameras, high_resolution=request.high_resolution)
        return self._publish_capture(captured, record=record, sample=sample)

    def _publish_capture(self, captured: CapturedObservation, *, record: bool, sample: bool) -> dict:
        # Identity is owned by the bound service, not inferred from room numbers.
        captured = replace(captured, episode_id=self._info.episode_id)
        stride = self._image_stride
        step = captured.state.get("native_steps", captured.state_version)
        sampled_step = step if stride is not None and sample and step >= self._next_image_step and captured.cameras else None
        result = self.snapshots.publish(captured, record=record, retain=stride is None or sampled_step is not None,
                                        sampled_step=sampled_step)
        if sampled_step is not None:
            self._next_image_step = (sampled_step // stride + 1) * stride
        if "native_steps" in captured.state:
            self._last_published_step = captured.state["native_steps"]
        with self._state_lock:
            self._current_state_version = captured.state_version
        return result

    def _record_native_sample(self, captured: CapturedObservation) -> None:
        """Record a sample captured inside a multi-step native command."""
        try:
            self._publish_capture(captured, record=False, sample=True)
        except Exception as error:  # noqa: BLE001 - preserve the native command receipt.
            with self._state_lock:
                self._publication_error = f"{type(error).__name__}: {error}"

    def _on_step(self, state) -> None:
        with self._state_lock:
            self._current_state_version = state.state_version
        if self._image_stride is not None:
            return
        interval = self._info.environment.observation_interval_steps
        if state.native_steps - self._last_published_step < interval:
            return
        try:
            self._capture(record=False)
            with self._state_lock:
                self._publication_error = None
        except Exception as error:  # noqa: BLE001 - acknowledged steps remain authoritative.
            # Observation failure must not erase acknowledged physical execution.
            with self._state_lock:
                self._publication_error = f"{type(error).__name__}: {error}"

    def _archive(self, data: dict) -> tuple[dict | None, str | None]:
        try:
            return self.artifacts.put_json(data), None
        except Exception as error:  # noqa: BLE001 - report archival failure alongside the action.
            return None, f"{type(error).__name__}: {error}"

    def _complete(self, identity: RequestIdentity, result: dict) -> None:
        with self._state_lock:
            self._requests[identity.request_id].update(status="completed", result=result)

    def _fail(self, identity: RequestIdentity, error: Exception, status: str) -> None:
        with self._state_lock:
            self._requests[identity.request_id].update(
                status="failed", error=str(error), execution_status=status,
            )
            if status == "unknown":
                self._lifecycle = "failed"
