"""Shared episode lifecycle, execution, publication, and archival.

The motion lock belongs to one episode. Snapshot reads never acquire it and
never enter a simulator's owner queue, so observers can read during motion.
"""
from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable
from dataclasses import replace
from typing import Any
from uuid import uuid4

from evoab.envs.protocol.contracts import (
    BODY_CAPABILITIES,
    BodyPathCheckRequest,
    GRIPPER_PATH_CHECK,
    GripperPathCheckRequest,
    GoalRegionRequest,
    GoalRegionReply,
    ActionReply,
    CaptureRequest,
    EpisodeInfo,
    FinishRequest,
    HOLD_CURRENT_POSE,
    INSTRUCTION_AWARE_FINISH,
    LIVE_ROBOT_STATE,
    POSE_PATH_IK,
    PathCheckRequest,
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


class _SnapshotPublisher:
    """Bounded single-thread publisher that keeps snapshot encoding off /steps."""

    def __init__(self, *, on_error: Callable[[str | None], None], max_pending: int = 32) -> None:
        self._on_error = on_error
        self._max_pending = max(1, int(max_pending))
        self._queue: deque[Callable[[], None]] = deque()
        self._cond = threading.Condition()
        self._active = False
        self._closed = False
        self._worker = threading.Thread(target=self._run, name="episode-snapshots", daemon=True)
        self._worker.start()

    def submit(self, task: Callable[[], None]) -> bool:
        with self._cond:
            if self._closed:
                return False
            if len(self._queue) >= self._max_pending:
                self._on_error("SnapshotPublisher queue is full; dropped intermediate snapshot")
                return False
            self._queue.append(task)
            self._cond.notify_all()
            return True

    def flush(self) -> None:
        with self._cond:
            while self._queue or self._active:
                self._cond.wait()

    def close(self) -> None:
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._cond.notify_all()
        self._worker.join()

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._queue and not self._closed:
                    self._cond.wait()
                if not self._queue and self._closed:
                    return
                task = self._queue.popleft()
                self._active = True
            try:
                task()
            except Exception as error:  # noqa: BLE001 - observation failure must not erase physical receipts.
                self._on_error(f"{type(error).__name__}: {error}")
            finally:
                with self._cond:
                    self._active = False
                    self._cond.notify_all()


class EnvironmentService:
    """Expose one prepared native episode through the environment protocol.

    Gripper steps and opt-in device segments forward low-level commands to
    native adapters. Model-level programs remain in tools. Real-time servo
    loops execute locally in a native controller, never as network ticks.
    """

    def __init__(self, backend: EnvironmentBackend, info: EpisodeInfo, artifacts, snapshots=None):
        self.backend, self.artifacts = backend, artifacts
        self._info = info.model_copy(deep=True)
        self._info.metadata["episode_instance_id"] = uuid4().hex
        if INSTRUCTION_AWARE_FINISH not in self._info.capabilities:
            self._info.capabilities.append(INSTRUCTION_AWARE_FINISH)
        if "pose" in self._info.capabilities and HOLD_CURRENT_POSE not in self._info.capabilities:
            self._info.capabilities.append(HOLD_CURRENT_POSE)
        self._measure_state: Callable[[], StateMeasurement] | None = getattr(backend, "measure_state", None)
        if self._measure_state is not None and LIVE_ROBOT_STATE not in self._info.capabilities:
            self._info.capabilities.append(LIVE_ROBOT_STATE)
        self._check_pose_path: Callable[[PosePathCheckRequest], PosePathFailure | None] | None = (
            getattr(backend, "check_pose_path", None)
        )
        if (self._check_pose_path is not None and self._measure_state is not None
                and POSE_PATH_IK not in self._info.capabilities):
            self._info.capabilities.append(POSE_PATH_IK)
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
        self._last_action_snapshot_step = 0
        self._image_stride = metadata.get("image_recording_stride")
        self._action_snapshot_interval = metadata.get("action_snapshot_interval_steps", 1)
        if type(self._action_snapshot_interval) is not int or self._action_snapshot_interval < 1:
            raise ValueError("Action snapshot interval must be a positive native step count")
        if self._image_stride is not None and (type(self._image_stride) is not int or self._image_stride < 1):
            raise ValueError("Image recording stride must be a positive native step count")
        if self._image_stride and artifacts.root is not None:
            self._info.capabilities.append("sampled_image_index")
        self._next_image_step = 0
        self._last_sampled_step = -1
        self._current_state_version = 0
        self._publication_error: str | None = None
        self._capture_cameras = getattr(backend, "capture_cameras", None)
        self._snapshot_publisher = _SnapshotPublisher(on_error=self._set_publication_error)
        self.primitive = PrimitiveExecutor(backend, on_step=self._on_step)
        if self._image_stride is not None and hasattr(backend, "set_image_recording_callback"):
            backend.set_image_recording_callback(self._record_native_sample)

    def _set_publication_error(self, message: str | None) -> None:
        with self._state_lock:
            self._publication_error = message

    def initialize(self) -> dict:
        """Publish the state prepared by the host; connecting clients never reset it."""
        with self._motion_lock:
            initial = self._capture(record=True, sample=True)
            self._last_action_snapshot_step = self._last_published_step
            return initial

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

    def check_pose_path(self, request: PathCheckRequest) -> PosePathCheckReply:
        """Solve under the episode lock without allocating an execution receipt."""
        if isinstance(request, BodyPathCheckRequest):
            check = getattr(self.backend, "check_body_path", None)
            if BODY_CAPABILITIES[request.command.kind] not in self._info.capabilities:
                check = None
            count = 1
        else:
            check = self._check_pose_path
            if isinstance(request, GripperPathCheckRequest) and GRIPPER_PATH_CHECK not in self._info.capabilities:
                check = None
            count = len(request.waypoints)
        if check is None:
            raise ServiceError("unsupported_capability", "The requested path check is unavailable", status=404)
        with self._motion_lock:
            if self._closed:
                raise ServiceError("episode_closed", "The episode is closed")
            state = self.backend.read_state()
            if state.state_version != request.start.state.state_version:
                raise ServiceError("stale_state", "Pose path start state is stale")
            if state.ended:
                raise ServiceError("episode_closed", "The episode has ended")
            failure = check(request)
            return PosePathCheckReply(
                state_version=state.state_version,
                solved_waypoints=count if failure is None else failure.waypoint_index,
                failure=failure,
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
            capability = BODY_CAPABILITIES.get(request.command.kind)
            if capability and capability not in self._info.capabilities:
                raise RequestRejected(f"Unsupported motion group: {request.command.kind}")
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
                self._snapshot_publisher.close()
                outcome = self.backend.finish(request.reason, request.status)
                native_instruction = self._info.metadata.get("instruction", self._info.task)
                if request.instruction is not None and request.instruction != native_instruction:
                    outcome = {**outcome, "scene_outcome": outcome, "task_success": None}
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
            self._snapshot_publisher.close()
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
            with self._state_lock:
                self._current_state_version = after.state_version
            publication_error = self._schedule_step_snapshot(after)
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
            if feedback.get("execution_outcome") in {"partial", "unknown"}:
                status = feedback["execution_outcome"]
            result = ActionReply(
                identity=identity, state_before=before, state_after=after,
                feedback=feedback, snapshot=None, trace=trace,
                artifact_error=archive_error or publication_error,
                execution_status=status,
            ).model_dump(mode="json")
            self._complete(identity, result)
            return result

    def _schedule_step_snapshot(self, after) -> str | None:
        """Queue step observation publication off the /steps request path."""
        has_cameras = bool(self._info.environment.cameras)
        sampled_step: int | None = None
        if self._image_stride is not None:
            if not has_cameras:
                return None
            step = after.native_steps
            due = step >= self._next_image_step or (after.ended and step > self._last_sampled_step)
            if not due:
                return None
            sampled_step = step
            self._next_image_step = (step // self._image_stride + 1) * self._image_stride
            self._last_sampled_step = step
            self._last_action_snapshot_step = step
        else:
            if not (self._action_snapshot_interval == 1 or after.ended
                    or after.native_steps - self._last_action_snapshot_step >= self._action_snapshot_interval):
                return None
            self._last_action_snapshot_step = after.native_steps
        self._last_published_step = after.native_steps

        if self._capture_cameras is not None:
            state_payload = after.model_dump(mode="json")
            state_version = after.state_version
            ended = after.ended
            episode_id = self._info.episode_id
            capture_cameras = self._capture_cameras

            def publish_live() -> None:
                captured_at, frames = capture_cameras(None)
                captured = CapturedObservation(
                    episode_id, state_version, captured_at, state_payload, frames, terminated=ended,
                )
                self._publish_prepared(captured, record=True, retain=True, sampled_step=sampled_step)

            self._snapshot_publisher.submit(publish_live)
            return None

        try:
            captured = self.backend.capture(None, high_resolution=False).freeze()
        except Exception as error:  # noqa: BLE001 - preserve the physical receipt if capture fails.
            return f"{type(error).__name__}: {error}"

        def publish_frozen() -> None:
            self._publish_prepared(captured, record=True, retain=True, sampled_step=sampled_step)

        self._snapshot_publisher.submit(publish_frozen)
        return None

    def _publish_prepared(self, captured: CapturedObservation, *, record: bool,
                          retain: bool, sampled_step: int | None) -> dict:
        captured = replace(captured, episode_id=self._info.episode_id)
        result = self.snapshots.publish(captured, record=record, retain=retain, sampled_step=sampled_step)
        with self._state_lock:
            if captured.state_version > self._current_state_version:
                self._current_state_version = captured.state_version
            self._publication_error = None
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
            self._last_sampled_step = sampled_step
        if "native_steps" in captured.state:
            self._last_published_step = captured.state["native_steps"]
        with self._state_lock:
            self._current_state_version = max(self._current_state_version, captured.state_version)
        return result

    def _record_native_sample(self, captured: CapturedObservation) -> None:
        """Record a sample captured inside a multi-step native command."""
        stride = self._image_stride
        step = captured.state.get("native_steps", captured.state_version)
        sampled_step = step if stride is not None and step >= self._next_image_step and captured.cameras else None
        if sampled_step is None:
            return
        self._next_image_step = (sampled_step // stride + 1) * stride
        self._last_sampled_step = sampled_step
        frozen = captured.freeze()
        self._snapshot_publisher.submit(
            lambda: self._publish_prepared(frozen, record=False, retain=True, sampled_step=sampled_step)
        )

    def _on_step(self, state) -> None:
        with self._state_lock:
            self._current_state_version = state.state_version
        if self._image_stride is not None:
            return
        interval = self._info.environment.observation_interval_steps
        if state.native_steps - self._last_published_step < interval:
            return
        self._last_published_step = state.native_steps
        if self._capture_cameras is not None:
            state_payload = state.model_dump(mode="json")
            state_version = state.state_version
            ended = state.ended
            episode_id = self._info.episode_id
            capture_cameras = self._capture_cameras

            def publish_live() -> None:
                captured_at, frames = capture_cameras(None)
                captured = CapturedObservation(
                    episode_id, state_version, captured_at, state_payload, frames, terminated=ended,
                )
                self._publish_prepared(captured, record=False, retain=True, sampled_step=None)

            self._snapshot_publisher.submit(publish_live)
            return
        try:
            frozen = self.backend.capture(None, high_resolution=False).freeze()
        except Exception as error:  # noqa: BLE001 - acknowledged steps remain authoritative.
            # Observation failure must not erase acknowledged physical execution.
            self._set_publication_error(f"{type(error).__name__}: {error}")
            return
        self._snapshot_publisher.submit(
            lambda: self._publish_prepared(frozen, record=False, retain=True, sampled_step=None)
        )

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
