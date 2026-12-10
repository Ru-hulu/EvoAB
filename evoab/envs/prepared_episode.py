"""Lifecycle and acknowledged state for a prepared environment episode."""
from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

from pydantic import ValidationError

from evoab.records.artifacts.run import write_json_atomic
from evoab.records.events.core import Event, NativeOutcome, ObservationSampled
from evoab.embody import ROBOT_BACKENDS
from evoab.envs import check_episode_identity
from evoab.envs.base import EpisodeOutcome
from evoab.envs.composition import assemble_tools
from evoab.envs.protocol.client import EnvironmentClient, EnvironmentRequestError
from evoab.envs.protocol.contracts import (
    ActionReply, CaptureRequest, EnvironmentState, FinishRequest, RequestRejected,
)
from evoab.records.telemetry.logging import get_logger
from evoab.tools.toolkit import ToolOutput
from evoab.runtime.episode import EpisodeStopped

logger = get_logger("episode")


class Episode:
    """One projection of service receipts, shared by all episode tools."""

    def __init__(self, env, description, output, *, artifacts):
        self.env, self.description, self.output = env, description, Path(output)
        self.artifacts = artifacts
        if description.environment.metadata.get("image_recording_stride") is not None:
            self.artifacts.retain_images = False
        # The service owns the authoritative snapshot sequence.  The episode
        # keeps a local mirror so actor/perception/prompt consumers can
        # use local files after the first HTTP fetch instead of downloading the
        # same remote image repeatedly.
        self.artifact_mirror = env.attach_artifact_store(self.artifacts)
        self.task_requirements = ""
        self.latest_snapshot = env.record(0)
        self.presented_snapshot_id: str | None = None
        self.state = EnvironmentState.model_validate(self.latest_snapshot["state"])
        env.control.observe_state(self.state, description.environment.max_episode_steps)
        self.latest_feedback = None
        self.recent_observations = []
        self._sample_cursor = 0
        self._sample_lock = threading.Lock()
        self._emit_event: Callable[[Event], None] | None = None
        self.finished = False
        self.outcome = None
        self.finish_request = None
        self.storage_errors = {}
        self.instruction = description.metadata.get("instruction", description.task)

    @property
    def remaining_steps(self):
        return max(0, self.description.environment.max_episode_steps - self.state.native_steps)

    @property
    def task_success(self):
        return None if self.outcome is None else self.outcome["task_success"]

    def require_active(self):
        self.env.control.check()
        if self.finished or self.env.uncertain or self.state.ended:
            raise RequestRejected("The episode is not available for a new physical action")

    def invoke(self, handler, **arguments):
        try:
            return handler(**arguments)
        except Exception as error:
            if isinstance(error, EnvironmentRequestError):
                status = error.error.execution_status
                return ToolOutput(success=False, error=str(error), extra={
                    "no_execution": status == "not_started", "execution_uncertain": status == "unknown",
                    "execution_status": status})
            if isinstance(error, (EpisodeStopped, RequestRejected, ValidationError, ValueError)):
                return ToolOutput(success=False, error=str(error), extra={"no_execution": True})
            logger.exception("Tool %s failed", handler.__name__)
            return ToolOutput(success=False, error="Tool execution failed",
                              extra={"execution_uncertain": self.env.uncertain})

    def bind_events(self, emit: Callable[[Event], None]) -> None:
        self._emit_event = emit
        self._sync_samples()

    def _sync_samples(self, count: int | None = None) -> None:
        if self._emit_event is None or "sampled_image_index" not in self.description.capabilities:
            return
        with self._sample_lock:
            if count is not None and count <= self._sample_cursor:
                return
            try:
                for item in self.env.sampled_images(self._sample_cursor):
                    self._emit_event(ObservationSampled(**item))
                    self._sample_cursor += 1
                self.storage_errors.pop("sample_index", None)
            except Exception as error:
                # A failed evidence read can be retried independently of the action.
                self.storage_errors["sample_index"] = str(error)
                logger.warning("Could not index sampled images: %s", error)

    def publish(self, reply):
        self.state = reply.state_after
        self.env.control.observe_state(self.state, self.description.environment.max_episode_steps)
        self.latest_feedback = reply.feedback
        # Failed image publication cannot replace an acknowledged state with a stale one.
        self.latest_snapshot = reply.snapshot
        self._sync_samples()
        self.recent_observations.append({"step_id": self.state.native_steps,
            "state": self.state.model_dump(mode="json"), "feedback": reply.feedback,
            "snapshot_id": None if reply.snapshot is None else reply.snapshot["snapshot_id"]})
        self.recent_observations = self.recent_observations[-6:]
        return reply

    def accept_primitive(self, reply):
        """Keep acknowledged progress visible if a later step loses its ACK."""
        self.state = reply.state_after.model_copy(deep=True)
        self.latest_feedback = reply.feedback
        if reply.snapshot is not None:
            self.latest_snapshot = reply.snapshot
            self._sync_samples(reply.snapshot.get("sample_count", 0))

    def observation(self, cameras=None):
        """Resolve current RGB and same-frame calibration without replaying motion."""
        descriptors = {camera.name: camera for camera in self.description.environment.cameras}
        names = list(descriptors) if cameras is None else cameras
        if not names or not set(names) <= descriptors.keys():
            raise ValueError("Observation requires available cameras")

        def complete(snapshot):
            if snapshot is None or snapshot["state_version"] != self.state.state_version:
                return False
            for name in names:
                frame = snapshot["cameras"].get(name)
                if frame is None or frame.get("rgb") is None:
                    return False
                if descriptors[name].has_depth and frame.get("depth_m") is None:
                    return False
                if descriptors[name].has_calibration and (
                    frame.get("intrinsic_K") is None or frame.get("T_world_from_optical") is None
                ):
                    return False
            return True

        snapshot = self.latest_snapshot
        if not complete(snapshot):
            snapshot = self.env.capture(CaptureRequest(cameras=names))
            if not complete(snapshot):
                raise ValueError("Captured observation lacks current RGB or declared camera calibration")
            self.latest_snapshot = snapshot
            if self.recent_observations and self.recent_observations[-1]["state"]["state_version"] == self.state.state_version:
                self.recent_observations[-1]["snapshot_id"] = snapshot["snapshot_id"]
        self.artifact_mirror.mirror_ref(snapshot["manifest"])
        return snapshot

    def finalize(self, *, reason, status=None, summary=""):
        if not self.finished:
            if not self.env.uncertain:
                self.finish_request = {"reason": reason, "status": status, "summary": summary}
            native_instruction = self.description.metadata.get("instruction", self.description.task)
            custom_instruction = bool(self.instruction and self.instruction != native_instruction)
            instruction = self.instruction if (self.description.integration in ROBOT_BACKENDS or custom_instruction) else None
            result = self.env.finish(FinishRequest(reason=reason, status=status, instruction=instruction), summary=summary)
            self._record_finish(result)
        return self.outcome

    def _record_finish(self, result):
        if self.finished:
            return
        # A local write failure cannot undo the service's confirmed outcome.
        self.outcome = result["outcome"]
        self.finished = True
        if self.finish_request:
            self.env.control.stop(self.finish_request["reason"], self.finish_request["summary"] or "Episode finalized.")
        self._sync_samples()
        if self._emit_event is not None:
            try:
                self._emit_event(NativeOutcome(outcome=self.outcome))
            except Exception as error:
                self.storage_errors["native_outcome"] = str(error)
        try:
            write_json_atomic(self.output / "finish_request.json", self.finish_request, ensure_ascii=True,
                              allow_nan=False, trailing_newline=True)
        except Exception as error:
            self.storage_errors["finish_request.json"] = f"{type(error).__name__}: {error}"
            logger.warning("Could not persist finish_request.json: %s", error)

    def robot_resources(self):
        """Resolve declared robot references through the shared verified mirror."""
        return [{"name": item["name"], "description": item["description"],
                 "path": str(self.artifact_mirror.local_path(item["artifact"])),
                 "media_type": item["artifact"]["media_type"], "sha256": item["artifact"]["sha256"]}
                for item in self.description.environment.metadata.get("robot_resources", [])]

    def image_paths(self, manifest):
        return {camera: str(self.artifact_mirror.local_path(item["rgb"]))
                for camera, item in manifest["cameras"].items()}

    def close(self):
        self.env.close()


class PreparedEpisodeSession:
    """Own connections and assemble explicitly supplied tool providers."""

    def __init__(self, context, *, binding_factory=None, requirements_loader=None):
        self.context, self.args = context, context.args
        self.binding_factory = binding_factory
        self.tool_assembly = None
        self.requirements_loader = requirements_loader
        self.episode = self.result = None
        self.tool_providers = ()
        self.action_model_name = None
        self._resources = []
        self.closed = False

    def own(self, resource):
        self._resources.append(resource)
        return resource

    def start(self):
        args = self.args
        env = EnvironmentClient(args.env_url, tracer=self.context.tracer, control=self.context.control)
        try:
            info = env.connect()
            check_episode_identity(info, args.integration, getattr(args, "runtime_profile", None))
            expected_instance = getattr(args, "episode_instance_id", None)
            if expected_instance is not None and info.episode_instance_id != expected_instance:
                raise ValueError("The inspected robot episode was replaced; probe the service again")
            if info.lifecycle != "active":
                raise ValueError(f"Prepared episode is {info.lifecycle}; start a fresh episode")
            if args.tool_style == "compact" and any(camera.has_depth for camera in info.environment.cameras):
                raise ValueError("the compact tool style supports calibrated RGB or RGB-only; "
                                 "start the environment service with depth disabled")
            args._episode_identity = info.model_dump(mode="json")
            args.camera_depth_enabled = {camera.name: camera.has_depth
                                         for camera in info.environment.cameras}
            for key, actual in (("run_id", info.episode_id), ("task", info.metadata.get("task_id", info.metadata.get("task", info.task))),
                                ("suite", info.metadata.get("suite")), ("seed", info.metadata.get("seed"))):
                expected = getattr(args, key, None)
                if key == "suite" and args.integration != "custom":
                    expected = getattr(args, "runtime_profile", None) or expected
                if expected is not None and str(expected) != str(actual):
                    raise ValueError(f"Episode {key} does not match the expected configuration value")
            self.episode = Episode(env, info, self.context.session_dir, artifacts=self.context.artifacts)
            native_instruction = info.metadata.get("instruction", info.task)
            custom_instruction = False
            if getattr(args, "instruction", None) is not None:
                self.episode.instruction = args.instruction
                custom_instruction = args.instruction != native_instruction
            if self.requirements_loader is not None and not custom_instruction:
                self.episode.task_requirements = self.requirements_loader(info.task)
            self.tool_assembly = assemble_tools(self, self.context.tool_modules)
            self.tool_providers = self.tool_assembly.providers
        except BaseException:
            self.close()
            if self.episode is None:
                env.close()
            raise

    def task_succeeded(self):
        return self.episode.task_success

    def finalize(self, *, agent_result, error):
        if self.result is None:
            episode = self.episode
            error = error or getattr(agent_result, "error", None)
            if episode.env.uncertain:
                try:
                    receipt = episode.env.reconcile()
                    if receipt and receipt.get("status") == "completed":
                        result = receipt["result"]
                        if "state_after" in result:
                            episode.publish(ActionReply.model_validate(result))
                        elif "outcome" in result:
                            episode._record_finish(result)
                except Exception:
                    logger.exception("Could not reconcile the pending episode request")
            stop = episode.env.control.stopped
            if episode.env.uncertain:
                metadata = {"execution_uncertain": True, "pending_request_id": episode.env.pending_request_id}
                if stop:
                    metadata["stop_reason"] = stop.reason
                self.result = EpisodeOutcome(success=None, accepted=False, retryable=True,
                    failure_category="execution_uncertain", metadata=metadata)
            else:
                reason = stop.reason if stop else getattr(agent_result, "stop_reason", None)
                if error:
                    reason = "agent_error"
                elif not reason:
                    reason = "session_finished" if agent_result is None else "agent_stopped_early"
                outcome = episode.finalize(reason=reason)
                metadata = dict(outcome)
                if stop:
                    metadata["stop_reason"] = stop.reason
                if episode.storage_errors:
                    metadata["storage_errors"] = dict(episode.storage_errors)
                failed = error or episode.task_success is False or (agent_result and not agent_result.success)
                self.result = EpisodeOutcome(success=episode.task_success, accepted=True,
                    failure_category=reason if failed else None, metadata=metadata)
        return self.result

    def close(self):
        if not self.closed:
            self.closed = True
            for resource in reversed(self._resources):
                try:
                    resource.close()
                except Exception:
                    logger.exception("Could not close prepared session resource")
            if self.episode is not None:
                self.episode.close()
