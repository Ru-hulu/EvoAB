"""Model-facing arm-pose and scalar-gripper operations."""
from __future__ import annotations

from evoab.agent.context.prompt import PromptContribution
from evoab.runtime.scheduler import ToolExecutionPolicy
from evoab.envs.protocol.contracts import (
    LIVE_ROBOT_STATE, POSE_PATH_COLLISION, POSE_PATH_IK, EpisodeInfo, PosePathCheckRequest, RequestRejected,
)
from evoab.tools.toolkit import ActionOutcome, ToolOutput, ToolProvider, ToolSpec, bind_tools, schema
from evoab.tools.gripper.contracts import MOTION_PROFILES, MoveRequest, StationaryRequest, motion_profiles
from evoab.tools.gripper.opening import native_opening, normalized_opening_tolerance
from evoab.tools.gripper.motion import ClientPrimitiveBackend, MotionExecutor, motion_execution, nominal_pose_path
from evoab.tools.presentation import round_physical, state_for_model
from evoab.tools.scene.perception import snapshot_images, snapshot_metadata

POSE6 = {"type": "array", "items": {"type": "number"}, "minItems": 6, "maxItems": 6,
         "description": "Absolute world grasp-site [x,y,z,roll,pitch,yaw]; metres and fixed-axis XYZ radians, R=Rz(yaw)@Ry(pitch)@Rx(roll)."}
OPENING = {"type": "number", "minimum": 0, "maximum": 1, "description": "Normalized opening: 0=closed, 1=open."}
NAMES = ("move",)
CHECK_MOVE = "check_move"
CHECK_MOVE_FEASIBILITY = "check_move_feasibility"
CHECK_CAPABILITIES = {
    CHECK_MOVE: {LIVE_ROBOT_STATE, POSE_PATH_IK, POSE_PATH_COLLISION},
    CHECK_MOVE_FEASIBILITY: {LIVE_ROBOT_STATE, POSE_PATH_IK},
}
GRIPPER_COMMANDS = {"close": 0.0, "open": 1.0}
# Motion stops after which the requested action did not finish as planned.
INCOMPLETE_STOPS = frozenset({"planning_rejected", "unsafe_motion", "tracking_interrupted", "native_end",
                              "operator_recovery_required",
                              # A whole path that ran only its verified reachable part.
                              "reachable_prefix"})
# The step receipt's recovery facts (StepReceipt) that decide how a failed action may continue.
RECOVERY_FACTS = ("execution_outcome", "stop_confirmed", "requires_operator_recovery")


def tool_policies(names=NAMES):
    policies = {
        "move": ToolExecutionPolicy(resource_key="episode", return_mode="background",
                                    concurrency="exclusive", mutates_world=True),
        CHECK_MOVE: ToolExecutionPolicy(resource_key="episode", concurrency="exclusive"),
        CHECK_MOVE_FEASIBILITY: ToolExecutionPolicy(resource_key="episode", concurrency="exclusive"),
    }
    return {name: policies[name] for name in names}


def tool_specs(arms, *, opening_models=None, profiles=MOTION_PROFILES, normalized_opening_tolerance=None,
               execution="stepwise"):
    opening_models = opening_models or {}
    wholepath = execution == "wholepath"
    when = "once after the path" if wholepath else "within the same max_steps budget"
    # Without a metric model, a declared tolerance checks the measured 0-1 opening instead.
    tracking = (f"A calibrated explicit opening is tracked {when};"
                if opening_models or normalized_opening_tolerance is None else
                f"An explicit opening is checked against the measured 0-1 opening within "
                f"{normalized_opening_tolerance:g} (opening_basis=measured_normalized_opening), {when}; "
                "a reading the environment does not mark as measured stays unknown;")
    after_arrival = (" a blocked or slipping gripper reports opening_status=not_reached." if wholepath else
                     " after pose arrival the arm holds while the opening continues.")
    # Stepwise waypoint behaviour that one preflighted path does not have.
    waypoint_recovery = ("" if wholepath else
        "On supported backends, a rejected waypoint may trigger one search for a temporary execution goal within 80% "
        "of those tolerances. Native waypoint IK remains strict; arrival still uses measured error from the original "
        "goal. There is no automatic return to the exact center or coarse-to-fine phase. Inspect goal_recovery and "
        "per-arm execution_target_position/execution_target_quaternion when recovery occurs. ")
    rotation_budget = "" if wholepath else "Rotation consumes displacement budget. "
    path = (" One move is one preflighted path: the environment checks the whole path before dispatch, runs it "
            "without intermediate stops and arrival is checked once. The profile increment is a path segment, not "
            "a speed, and increment times max_steps bounds travel. A distant or blocked target may stop at "
            "reachable_prefix, which is not the original goal." if wholepath else "")
    if opening_models and set(opening_models) != set(arms):
        raise ValueError("Opening calibration must cover all tool arms")
    arm = {"type": "string", "enum": list(arms)}
    gripper_command = {"type": "string", "enum": list(GRIPPER_COMMANDS)}
    target_fields = {"arm": arm, "pose": POSE6, "gripper": gripper_command}
    if opening_models:
        target_fields["gripper_opening_m"] = {
            "type": "number", "minimum": 0, "maximum": max(m["max_opening_m"] for m in opening_models.values()),
            "description": "Full inward pad gap in metres. Supply either this field or gripper.",
        }
    else:
        target_fields["gripper"] = {"anyOf": [gripper_command, OPENING]}
    targets = {"type": "array", "minItems": 1, "maxItems": len(arms), "items": schema(target_fields, ("arm",))}

    budget = {"type": "integer", "minimum": 1, "maximum": 24, "description": "Pose goals only. Defaults to 24."}
    position_tolerance = {"type": "number", "minimum": .001, "maximum": .1}
    orientation_tolerance = {"type": "number", "minimum": .02, "maximum": .5}
    profiles = "; ".join(
        f"{name}: {limits.max_step_m:g}m increments/{limits.position_tolerance_m:g}m position/{limits.orientation_tolerance_rad:g}rad orientation tolerance"
        for name, limits in profiles.items()
    )
    return [
        ToolSpec("move",
            "Move to a specified end-effector pose, hold in place, or operate a gripper. Unlisted arms and arms without a pose hold their measured pose. Omitted gripper retains the previous command. "
            "To grasp, omit pose and set gripper to 'close'; the gripper maintains the closing command even if it grips an object before closing fully. To release, omit pose and set gripper to 'open'. To hold all arms and retain all gripper commands, omit targets. "
            "When no target contains a pose, steps sets the number of control periods (default 1 for hold, 6 for gripper actuation; maximum 40 and 12 respectively). Use a separate call for a gripper-only change and an explicit pose goal. "
            "Pose goals use [x,y,z,roll,pitch,yaw] in metres and fixed-axis XYZ radians (R=Rz(yaw)@Ry(pitch)@Rx(roll)). All six values are required for a pose goal. A numeric opening on a pose target applies during motion. "
            f"Profiles: {profiles}. Profiles add no offset. Tolerances define final arrival around the original goal. {waypoint_recovery}Position and orientation interpolate together; one goal does not express 'move then rotate'. Use separate calls and inspect completed feedback before dependent actions. {rotation_budget}These are target bounds, not collision guarantees. Unlisted arms hold; target list order is not a sequence. Inspect feedback.pose_reached, targets_reached, per-arm opening_reached, steps_executed and stop_reason. {tracking}{after_arrival} opening_stalled/opening_unavailable are not target completion or contact evidence. Omitted opening retains the complete drive intent without requiring a held object to close to zero. Pose arrival is not object contact. Returns state, feedback, snapshot_id and final RGB images from the first scene camera and participating arms' wrists when available." + path,
            schema({"profile": {"type": "string", "enum": list(MOTION_PROFILES), "default": "standard"},
                    "targets": targets, "steps": {"type": "integer", "minimum": 1, "maximum": 40},
                    "max_steps": budget, "position_tolerance_m": position_tolerance,
                    "orientation_tolerance_rad": orientation_tolerance})),
    ]


class GripperTools(ToolProvider):
    provider_id = "gripper"

    def __init__(self, episode, *, names=NAMES):
        if not names or len(set(names)) != len(names) or not set(names) <= {*NAMES, *CHECK_CAPABILITIES}:
            raise ValueError("Select distinct supported gripper tools")
        capabilities = set(getattr(episode.description, "capabilities", ()))
        self.names = tuple(name for name in names if name not in CHECK_CAPABILITIES
                           or CHECK_CAPABILITIES[name] <= capabilities)
        self.episode = episode
        self.opening_models = episode.description.environment.metadata.get("gripper_opening_models", {})

    @property
    def prompt_contributions(self):
        names = self.names
        return (PromptContribution(system=(
            "Gripper operation labels (not fixed callable names): " + ", ".join(names) + ". "
            "Tool schemas define parameters, defaults, limits and returned evidence. "
            "Read each arm's control_frame and grasp_site_description in the environment description. "
            "call_ok reports call validity, not motion or object success. "
            "Direct feedback reports the whole call: steps_executed counts accepted control commands; executed_native_steps counts environment steps. "
            "Read state.native_steps and state.ended for episode progress. "
            "Environment state uses arms[arm].control_pose, joints, gripper (normalized measured opening) and gripper_command (complete normalized drive intent, retained across accepted actions). "
            "When metric calibration is available, arm metadata.gripper_opening_m is the actual signed pad gap in metres; gripper_target_opening_m describes the retained intent, and gripper_applied_target_opening_m describes the native slew-limited target. "
            "To preserve grip, omit the gripper argument; copying measured opening changes the command. "
            "control_pose and feedback.actual_position measure the registered grasp site. State control_pose keeps its position and wxyz quaternion; move inputs and feedback.arms[arm].target_pose/actual_pose use six values in metres and XYZ radians. Grasp-site arrival does not establish object attachment. "
            "Direct action snapshot_id identifies the returned RGB observation. camera_calibration contains same-frame intrinsic_K and T_world_from_optical for calibrated cameras; disabled or unsupported cameras have no metric calibration. An artifact_error means observation delivery failed, not that acknowledged motion failed; do not repeat an action to recover its images."
        ), source="tools/gripper"),)

    def get_tools(self):
        return self._bind_tools()

    def _bind_tools(self):
        metadata = self.episode.description.environment.metadata
        specs = tool_specs([arm.name for arm in self.episode.description.environment.arms],
                           opening_models=self.opening_models,
                           profiles=motion_profiles(metadata.get("motion_profiles")),
                           normalized_opening_tolerance=normalized_opening_tolerance(metadata),
                           execution=motion_execution(metadata))
        if CHECK_MOVE in self.names:
            specs.append(ToolSpec(
                CHECK_MOVE,
                "Check IK, joint limits and sampled contacts for a nominal move from measured state. "
                "Accepts the same arguments as move and commands no motion. Returns safe and the "
                "checked state_version. On failure, returns the reason and, when available, the arm "
                "and zero-based waypoint index. The check assumes ideal tracking and fixed scene objects.",
                specs[0].input_schema, readonly=True,
            ))
        if CHECK_MOVE_FEASIBILITY in self.names:
            specs.append(ToolSpec(
                CHECK_MOVE_FEASIBILITY,
                "Check IK and joint limits along the nominal arm waypoints of a move. Accepts the "
                "same arguments as move and commands no motion. Returns kinematically_feasible and "
                "the checked state_version. On failure, returns the reason and, when available, the "
                "arm and zero-based waypoint index. The check covers arm kinematics only.",
                specs[0].input_schema, readonly=True,
            ))
        return bind_tools([spec for spec in specs if spec.name in self.names], provider_id=self.provider_id,
                          handlers={name: getattr(self, name) for name in self.names}, invoke=self.invoke)

    def invoke(self, handler, **arguments):
        before = self.episode.state.state_version
        output = self.episode.invoke(handler, **arguments)
        if output.action is None and not output.success:
            # A program that failed after acknowledged steps did move, whatever its error says.
            uncertain = output.extra.get("execution_uncertain") is True
            if uncertain or self.episode.state.state_version != before:
                executed = "unknown" if uncertain else "some"
                output.action = ActionOutcome(complete=False, executed=executed, stopped=self._stopped(executed))
        return output

    def _stopped(self, executed, facts=None):
        # A stepped simulation does not advance between requests, so a known result leaves it at rest.
        # Physical and device environments confirm the stop in the step receipt (stop_confirmed).
        if executed == "unknown":
            return None
        description = self.episode.description
        simulated = (isinstance(description, EpisodeInfo)
                     and not description.environment.metadata.get("physical_hardware"))
        if simulated:
            return True
        facts = facts or {}
        confirmed = facts.get("stop_confirmed") is True and not facts.get("requires_operator_recovery")
        return True if confirmed else None

    def action_outcome(self, feedback, *, uncertain=False, facts=None) -> ActionOutcome:
        """What the action did, for the replanning execution mode (execution/replanning.py).

        ``facts`` are the last primitive receipt's recovery facts (``StepReceipt``):
        ``execution_outcome`` (``none``, ``partial`` or ``unknown``) says what a refused or
        interrupted command ran, ``stop_confirmed`` lets a physical environment resume by
        replanning, and ``requires_operator_recovery`` leaves recovery to the operator.
        """
        facts = facts or {}
        reason = feedback.get("stop_reason")
        outcome = facts.get("execution_outcome")
        uncertain = uncertain or outcome == "unknown"
        # unsafe_motion is detected on an accepted step, and a refused step may still have run in part:
        # the world moved even when no step was counted.
        executed = ("unknown" if uncertain else "some" if reason == "unsafe_motion" or outcome == "partial"
                    else "none" if feedback.get("no_execution") else "some")
        # A release or explicit opening that missed its target is incomplete; a grasp that stops
        # closing on an object is not.
        missed_opening = any(arm.get("opening_reached") is False and not arm.get("closing_command")
                             for arm in (feedback.get("arms") or {}).values())
        complete = (not uncertain and feedback.get("targets_reached") is not False
                    and reason not in INCOMPLETE_STOPS and not missed_opening)
        return ActionOutcome(complete=complete, executed=executed, stopped=self._stopped(executed, facts),
                             operator_required=bool(facts.get("requires_operator_recovery")))

    def action_output(self, reply, *, cameras=None, facts=None):
        self.episode.publish(reply)
        image_error = None
        image_metadata = {}
        snapshot = reply.snapshot
        try:
            if cameras != [] and self.episode.description.environment.cameras:
                snapshot = self.episode.observation(cameras)
            images = [] if snapshot is None or cameras == [] else snapshot_images(
                self.episode.env, snapshot, cameras, mirror=self.episode.artifact_mirror
            )
            if images:
                image_metadata = snapshot_metadata(snapshot, [image.name for image in images],
                                                   mirror=self.episode.artifact_mirror)
        except Exception as error:  # noqa: BLE001 - image transport must not replay acknowledged physical work.
            images = []
            image_error = f"{type(error).__name__}: {error}"
        return ToolOutput(extra={"state": state_for_model(self.episode.state.model_dump(mode="json")),
            "feedback": round_physical(reply.feedback),
            **({"artifact_error": error} if (error := reply.artifact_error or image_error) else {}),
            "snapshot_id": None if snapshot is None else snapshot["snapshot_id"],
            **image_metadata, "image_cameras": [image.name for image in images]}, images=images,
            action=self.action_outcome(reply.feedback, facts=facts))

    def _run_motion_program(self, request, method, *, cameras=None, opening_feedback=None):
        """Run a model-level action by composing primitive service requests.

        ``EnvironmentClient.step`` is the canonical path: the tool program
        owns waypoint generation and stopping policy, while the service only
        executes one physical command at a time.
        """
        self.episode.require_active()
        start_state = self.episode.state.model_copy(deep=True)
        backend = ClientPrimitiveBackend(self.episode.env, start_state, on_reply=self.episode.accept_primitive)
        feedback = getattr(MotionExecutor(backend), method)(request)
        if opening_feedback:
            feedback["opening_requests"] = opening_feedback
        reply = backend.last_reply
        if reply is None:
            raise RequestRejected("The motion program did not execute a primitive step")
        # The final receipt's recovery facts decide how the executor may continue.
        facts = {key: reply.feedback.get(key) for key in RECOVERY_FACTS}
        # Several primitive receipts form one model tool result.  Publish only
        # the final receipt once and attach the aggregate tool feedback.
        reply = reply.model_copy(update={
            "state_before": start_state,
            "feedback": feedback,
        })
        return self.action_output(reply, cameras=cameras, facts=facts)

    def _move_targets(self, targets):
        converted, feedback = [], {}
        for target in targets:
            row = dict(target)
            command = row.get("gripper")
            if "gripper_opening_m" in row:
                if "gripper" in row:
                    raise RequestRejected("Choose either gripper or gripper_opening_m")
                model = self.opening_models.get(row["arm"])
                if model is None:
                    raise RequestRejected("This arm has no metric opening calibration")
                row["gripper"], feedback[row["arm"]] = native_opening(row.pop("gripper_opening_m"), model)
            elif isinstance(command, str):
                if "pose" in row:
                    raise RequestRejected("Use 'close' or 'open' with pose omitted")
                if command not in GRIPPER_COMMANDS:
                    raise RequestRejected("gripper must be 'close' or 'open' for a named command")
                row["gripper"] = GRIPPER_COMMANDS[command]
            elif self.opening_models and "gripper" in row:
                raise RequestRejected("Use gripper_opening_m for a numeric opening")
            converted.append(row)
        return converted, feedback

    def _motion_request(self, targets=None, profile="standard", max_steps=None, steps=None,
                        position_tolerance_m=None, orientation_tolerance_rad=None
                        ) -> tuple[MoveRequest | StationaryRequest, dict]:
        available = {arm.name for arm in self.episode.description.environment.arms}
        if targets is None:
            targets = [{"arm": arm.name} for arm in self.episode.description.environment.arms]
        closing_arms = {target["arm"] for target in targets if target.get("gripper") == "close"}
        targets, opening_feedback = self._move_targets(targets)
        arms = [target["arm"] for target in targets]
        if not arms or len(set(arms)) != len(arms) or not set(arms) <= available:
            raise RequestRejected("targets must name distinct supported arms")
        moving = [target for target in targets if "pose" in target]
        stationary_grippers = {target["arm"]: target["gripper"] for target in targets
                               if "pose" not in target and target.get("gripper") is not None}
        if not moving:
            if max_steps is not None or position_tolerance_m is not None or orientation_tolerance_rad is not None:
                raise RequestRejected("Use steps for a stationary move")
            if steps is None:
                steps = 6 if stationary_grippers else 1
            request = StationaryRequest(arms=arms, grippers=stationary_grippers,
                                        steps=steps, closing_arms=closing_arms)
            if stationary_grippers and request.steps > 12:
                raise RequestRejected("Stationary gripper commands support at most 12 steps")
            return request, opening_feedback
        if stationary_grippers:
            raise RequestRejected("Use a separate move for stationary gripper commands and pose goals")
        if steps is not None:
            raise RequestRejected("Use max_steps for a pose goal")
        request = MoveRequest(profile=profile, targets=moving, max_steps=24 if max_steps is None else max_steps,
                              position_tolerance_m=position_tolerance_m,
                              orientation_tolerance_rad=orientation_tolerance_rad)
        return request, opening_feedback

    def move(self, targets=None, profile="standard", max_steps=None, steps=None,
             position_tolerance_m=None, orientation_tolerance_rad=None):
        request, opening_feedback = self._motion_request(
            targets, profile, max_steps, steps, position_tolerance_m, orientation_tolerance_rad)
        if isinstance(request, StationaryRequest):
            cameras = (self._action_cameras(request.arms) if request.grippers else
                       [camera.name for camera in self.episode.description.environment.cameras if camera.role == "scene"][:1])
            return self._run_motion_program(request, "stationary", cameras=cameras or None,
                                            opening_feedback=opening_feedback)
        return self._run_motion_program(request, "move",
                                        cameras=self._action_cameras([target.arm for target in request.targets]),
                                        opening_feedback=opening_feedback)

    def check_move(self, **arguments) -> ToolOutput:
        return self._check_move_path(arguments, check_collisions=True)

    def check_move_feasibility(self, **arguments) -> ToolOutput:
        return self._check_move_path(arguments, check_collisions=False)

    def _check_move_path(self, arguments, *, check_collisions: bool) -> ToolOutput:
        request, _ = self._motion_request(**arguments)
        self.episode.require_active()
        start = self.episode.env.measure_state()
        waypoints, reaches_goal = nominal_pose_path(self.episode.description.environment, start.state, request)
        grippers = {}
        if check_collisions:
            grippers = {name: arm.gripper_command for name, arm in start.state.arms.items()}
            if isinstance(request, StationaryRequest):
                grippers.update(request.grippers)
            else:
                grippers.update({target.arm: target.gripper for target in request.targets if target.gripper is not None})
        result = self.episode.env.check_pose_path(PosePathCheckRequest(waypoints=waypoints, start=start, grippers=grippers))
        feasible = result.failure is None and reaches_goal
        evidence = {
            "state_version": result.state_version,
            "solved_waypoints": result.solved_waypoints,
        }
        if check_collisions:
            evidence.update(safe=feasible and result.collision_checked, collision_checked=result.collision_checked)
        else:
            evidence["kinematically_feasible"] = feasible
        if result.failure is not None:
            evidence["failure"] = result.failure.model_dump(mode="json")
        elif not reaches_goal:
            evidence["failure"] = {"reason": "step_budget_exhausted"}
        elif check_collisions and not result.collision_checked:
            evidence["failure"] = {"reason": "collision_check_unavailable"}
        return ToolOutput(extra=evidence)

    def _action_cameras(self, arms):
        cameras = self.episode.description.environment.cameras
        scene = [camera.name for camera in cameras if camera.role == "scene"]
        wrists = [camera.name for camera in cameras
                  if camera.role == "wrist" and (len(self.episode.description.environment.arms) == 1
                                                 or any(arm in camera.name for arm in arms))]
        return scene[:1] + wrists or [camera.name for camera in cameras[:1]]
