"""Model-facing arm-pose and scalar-gripper operations."""
from __future__ import annotations

from collections.abc import Collection

from evoab.agent.context.prompt import PromptContribution
from evoab.runtime.scheduler import ToolExecutionPolicy
from evoab.envs.protocol.contracts import (
    LIVE_ROBOT_STATE, POSE_PATH_IK, BaseCommand, BodyPathCheckRequest, EpisodeInfo,
    PosePathCheckRequest, RequestRejected, StepRequest, TorsoCommand,
)
from evoab.tools.gripper.body import body_command, target_fields
from evoab.tools.toolkit import ActionOutcome, ToolOutput, ToolProvider, ToolSpec, bind_tools, schema
from evoab.tools.gripper.contracts import MotionParameters, MoveRequest, StationaryRequest, motion_parameters
from evoab.tools.gripper.opening import native_opening, normalized_opening_tolerance
from evoab.tools.gripper.motion import ClientPrimitiveBackend, MotionExecutor, motion_execution, nominal_pose_path
from evoab.tools.presentation import round_physical, state_for_model
from evoab.tools.scene.perception import snapshot_images, snapshot_metadata

POSE6 = {"type": "array", "items": {"type": "number"}, "minItems": 6, "maxItems": 6,
         "description": "Absolute world grasp-site [x,y,z,roll,pitch,yaw]; metres and fixed-axis XYZ radians, R=Rz(yaw)@Ry(pitch)@Rx(roll)."}
OPENING = {"type": "number", "minimum": 0, "maximum": 1, "description": "Normalized opening: 0=closed, 1=open."}
CHECK_MOVE_FEASIBILITY = "check_move_feasibility"
SET_GRIPPER = "set_gripper"
NAMES = ("move", SET_GRIPPER, CHECK_MOVE_FEASIBILITY)
GRIPPER_COMMANDS = {"close": 0.0, "open": 1.0}
# Motion stops after which the requested action did not finish as planned.
INCOMPLETE_STOPS = frozenset({"planning_rejected", "unsafe_motion", "tracking_interrupted", "native_end",
                              "operator_recovery_required",
                              # A whole path that ran only its verified reachable part.
                              "reachable_prefix"})
# The step receipt's recovery facts (StepReceipt) that decide how a failed action may continue.
RECOVERY_FACTS = ("execution_outcome", "stop_confirmed", "requires_operator_recovery")


def supports_move_check(capabilities: Collection[str]) -> bool:
    return {LIVE_ROBOT_STATE, POSE_PATH_IK}.issubset(capabilities)


def tool_policies():
    return {
        "move": ToolExecutionPolicy(resource_key="episode", return_mode="background",
                                    concurrency="exclusive", mutates_world=True),
        SET_GRIPPER: ToolExecutionPolicy(resource_key="episode", return_mode="background",
                                         concurrency="exclusive", mutates_world=True),
        CHECK_MOVE_FEASIBILITY: ToolExecutionPolicy(resource_key="episode", concurrency="exclusive"),
    }


def tool_specs(arms, *, opening_models=None, parameters: MotionParameters | None = None, normalized_opening_tolerance=None,
               execution="stepwise", body_fields=None):
    opening_models = opening_models or {}
    parameters = parameters if parameters is not None else motion_parameters()
    wholepath = execution == "wholepath"
    when = "once after the budget" if wholepath else "within the max_steps budget"
    # Without a metric model, a declared tolerance checks the measured 0-1 opening instead.
    tracking = (f"A calibrated explicit opening is tracked {when};"
                if opening_models or normalized_opening_tolerance is None else
                f"An explicit opening is checked against the measured 0-1 opening within "
                f"{normalized_opening_tolerance:g} (opening_basis=measured_normalized_opening), {when}; "
                "a reading the environment does not mark as measured stays unknown;")
    after_arrival = (" a blocked or slipping gripper reports opening_status=not_reached." if wholepath else "")
    # Stepwise waypoint behaviour that one preflighted path does not have.
    waypoint_recovery = ("" if wholepath else
        "On supported backends, a rejected waypoint triggers branch-aware IK projection from the current joint state: "
        "if a branch-feasible pose exists within 80% of the call's tolerances, it is adopted as the temporary execution goal "
        "(native waypoint IK remains strict; arrival still uses measured error from the original goal, with no automatic return to exact center). "
        "Otherwise, goal_recovery.nearest_feasible_pose (and stop_evidence.nearest_feasible_pose) reports the closest branch-feasible "
        "[x,y,z,roll,pitch,yaw] pose and its position/orientation deltas from the requested target so you can check clearance and adopt it if safe. "
        "Inspect goal_recovery and per-arm execution_target_position/execution_target_quaternion when recovery occurs. ")
    rotation_budget = "" if wholepath else "Rotation consumes displacement budget. "
    path = (" One move is one preflighted path: the environment checks the whole path before dispatch, runs it "
            "without intermediate stops and arrival is checked once. The configured increment is a path segment, not "
            "a speed, and increment times max_steps bounds travel. A distant or blocked target may stop at "
            "reachable_prefix, which is not the original goal." if wholepath else "")
    if opening_models and set(opening_models) != set(arms):
        raise ValueError("Opening calibration must cover all tool arms")
    arm = {"type": "string", "enum": list(arms)}
    move_targets = {
        "type": "array", "minItems": 1, "maxItems": len(arms),
        "items": schema({"arm": arm, "pose": POSE6}, ("arm", "pose")),
    }
    move_budget = {
        "type": "integer", "minimum": 1, "maximum": 40,
        "description": "Control-step budget for arm pose moves or holds. Defaults to 24 for pose goals and 1 for hold. "
                       "A pose goal may finish early; holds run the requested budget.",
    }
    tolerance = schema({
        "position_m": {"type": "number", "minimum": .001, "maximum": .1,
                       "description": f"Maximum position error from the original pose goal, in metres. Default {parameters.position_tolerance_m:g}."},
        "orientation_rad": {"type": "number", "minimum": .02, "maximum": .5,
                            "description": f"Maximum orientation error from the original pose goal, in radians. Default {parameters.orientation_tolerance_rad:g}."},
    })
    tolerance["description"] = "Optional pose-arrival accuracy; omit either member to use the embodiment default. Does not set interpolation distance or relax native motion constraints."
    if body_fields:
        path += (" Choose exactly one group: arm targets, base, or torso. Base turns then advances. "
                 "Body targets hold the other joints; wait for measured completion before the next group.")

    gripper_command = {"type": "string", "enum": list(GRIPPER_COMMANDS),
                       "description": "Named gripper command: 'close' maintains full closing drive to grasp; 'open' releases."}
    if opening_models:
        gripper_target_fields = {
            "arm": arm,
            "gripper": gripper_command,
            "gripper_opening_m": {
                "type": "number", "minimum": 0, "maximum": max(m["max_opening_m"] for m in opening_models.values()),
                "description": "Full inward pad gap in metres. Supply either this field or gripper.",
            },
        }
        gripper_target_item = schema(gripper_target_fields, ("arm",))
    else:
        gripper_target_item = schema({"arm": arm, "gripper": {"anyOf": [gripper_command, OPENING]}}, ("arm", "gripper"))
    gripper_targets = {"type": "array", "minItems": 1, "maxItems": len(arms), "items": gripper_target_item}
    gripper_budget = {
        "type": "integer", "minimum": 1, "maximum": 40,
        "description": "Control-step budget for stationary gripper actuation. Defaults to 6. "
                       "Gripper changes normally execute the requested budget; budget completion does not guarantee opening arrival or a grasp.",
    }

    return [
        ToolSpec("move",
            "Move one or more arms to specified end-effector poses, or hold all arms in place. Never changes gripper commands: every arm retains its previous gripper drive intent (use set_gripper to open, close, or change gripper opening). "
            "Unlisted arms hold their measured pose. To hold all arms in place, omit targets. "
            "Pose goals use [x,y,z,roll,pitch,yaw] in metres and fixed-axis XYZ radians (R=Rz(yaw)@Ry(pitch)@Rx(roll)). All six values are required for every arm target. "
            f"The embodiment sets interpolation distance ({parameters.max_step_m:g}m). Optional tolerance sets final arrival accuracy around the original pose goal without changing interpolation. {waypoint_recovery}Position and orientation interpolate together; one goal does not express 'move then rotate'. Use separate calls and inspect completed feedback before dependent actions. {rotation_budget}These are target bounds, not collision guarantees. Target list order is not a sequence. Inspect feedback.pose_reached, targets_reached, steps_executed and stop_reason. Pose arrival is not object contact. Returns state, feedback, snapshot_id and final RGB images from the first scene camera and participating arms' wrists when available." + path,
            schema({"targets": move_targets, "max_steps": move_budget, "tolerance": tolerance, **(body_fields or {})})),
        ToolSpec(SET_GRIPPER,
            "Operate one or more grippers while holding all arms at their measured poses. Never moves arm poses (use move for pose goals). "
            "Set gripper to 'close' to grasp (maintains full closing drive even if an object stops the fingers before closing fully) or 'open' to release"
            + (", or supply gripper_opening_m in metres for a specific pad gap." if opening_models else ", or supply a normalized 0-1 opening.")
            + " Unlisted arms retain their previous gripper command. "
            f"max_steps sets the step budget (1-40, default 6). {tracking}{after_arrival} Inspect per-arm opening_reached, opening_status, steps_executed and stop_reason. opening_stalled/opening_unavailable are not target completion or contact evidence. Returns state, feedback, snapshot_id and final RGB images from the first scene camera and participating arms' wrists when available.",
            schema({"targets": gripper_targets, "max_steps": gripper_budget}, ("targets",))),
    ]


class GripperTools(ToolProvider):
    provider_id = "gripper"

    def __init__(self, episode):
        can_check = supports_move_check(getattr(episode.description, "capabilities", ()))
        read_only = episode.description.environment.metadata.get("read_only", False)
        self.names = tuple(name for name in NAMES if (name != CHECK_MOVE_FEASIBILITY or can_check)
                           and (name not in {"move", SET_GRIPPER} or not read_only))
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
            "To preserve grip, call move without calling set_gripper; copying measured opening into set_gripper changes the command. "
            "control_pose and feedback.actual_position measure the registered grasp site. State control_pose keeps its position and wxyz quaternion; move inputs and feedback.arms[arm].target_pose/actual_pose use six values in metres and XYZ radians. Grasp-site arrival does not establish object attachment. "
            "Direct action snapshot_id identifies the returned RGB observation. camera_calibration contains same-frame intrinsic_K and T_world_from_optical for calibrated cameras; disabled or unsupported cameras have no metric calibration. An artifact_error means observation delivery failed, not that acknowledged motion failed; do not repeat an action to recover its images."
        ), source="tools/gripper"),)

    def get_tools(self):
        return self._bind_tools()

    def _bind_tools(self):
        metadata = self.episode.description.environment.metadata
        specs = tool_specs([arm.name for arm in self.episode.description.environment.arms],
                           opening_models=self.opening_models,
                           parameters=motion_parameters(metadata.get("motion_parameters")),
                           normalized_opening_tolerance=normalized_opening_tolerance(metadata),
                           execution=motion_execution(metadata),
                           body_fields=target_fields(getattr(self.episode.description, "capabilities", ())))
        if CHECK_MOVE_FEASIBILITY in self.names:
            specs.append(ToolSpec(
                CHECK_MOVE_FEASIBILITY,
                "Check IK and the robot's configured kinematic guards along the nominal arm waypoints of a move, starting at "
                "the measured pose and assuming ideal tracking. Accepts the same arguments as move. "
                "Returns kinematically_feasible and the checked state_version. If a check fails, "
                "failure identifies the arm, zero-based waypoint index, and reason. If the step "
                "budget ends before the target, the reason is step_budget_exhausted. "
                "This check commands no motion and covers only configured model guards."
                + (" Body targets check the moving robot's swept path and identify the failed group."
                   if "base" in specs[0].input_schema["properties"] or "torso" in specs[0].input_schema["properties"] else ""),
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
                output.extra["no_execution"] = False
                executed = "unknown" if uncertain else "some"
                output.action = ActionOutcome(complete=False, executed=executed, stopped=self._stopped(executed))
        return output

    def _stopped(self, executed, facts=None):
        # A stepped simulation does not advance between requests, so a known result leaves it at rest.
        # Physical and device environments confirm the stop in the step receipt (stop_confirmed).
        if executed == "unknown":
            return None
        if facts and facts.get("stop_confirmed") is False:
            return False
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

    def _gripper_targets(self, targets):
        converted, feedback, closing_arms = {}, {}, set()
        for target in targets:
            row = dict(target)
            arm = row["arm"]
            if "pose" in row:
                raise RequestRejected("set_gripper does not accept pose; use move for pose goals")
            command = row.get("gripper")
            if "gripper_opening_m" in row:
                if "gripper" in row:
                    raise RequestRejected("Choose either gripper or gripper_opening_m")
                model = self.opening_models.get(arm)
                if model is None:
                    raise RequestRejected("This arm has no metric opening calibration")
                converted[arm], feedback[arm] = native_opening(row["gripper_opening_m"], model)
            elif isinstance(command, str):
                if command not in GRIPPER_COMMANDS:
                    raise RequestRejected("gripper must be 'close' or 'open' for a named command")
                if command == "close":
                    closing_arms.add(arm)
                converted[arm] = GRIPPER_COMMANDS[command]
            elif "gripper" in row:
                if self.opening_models:
                    raise RequestRejected("Use gripper_opening_m for a numeric opening")
                converted[arm] = command
            else:
                raise RequestRejected(
                    "Provide gripper ('close' or 'open') or gripper_opening_m"
                    if self.opening_models else "Provide gripper ('close', 'open', or 0-1 opening)"
                )
        return converted, feedback, closing_arms

    def _gripper_request(self, targets, max_steps=None) -> tuple[StationaryRequest, dict]:
        available = {arm.name for arm in self.episode.description.environment.arms}
        if not targets:
            raise RequestRejected("set_gripper requires at least one arm target")
        arms = [target["arm"] for target in targets]
        if len(set(arms)) != len(arms) or not set(arms) <= available:
            raise RequestRejected("targets must name distinct supported arms")
        grippers, opening_feedback, closing_arms = self._gripper_targets(targets)
        request = StationaryRequest(arms=arms, grippers=grippers,
                                    max_steps=6 if max_steps is None else max_steps,
                                    closing_arms=closing_arms)
        return request, opening_feedback

    def _motion_request(self, targets=None, max_steps=None, tolerance=None, *, base=None, torso=None
                        ) -> MoveRequest | StationaryRequest | BaseCommand | TorsoCommand:
        if base is not None or torso is not None:
            if any(value is not None for value in (targets, max_steps, tolerance)):
                raise RequestRejected("Use a body target on its own, without arm options")
            return body_command(self.episode.description.capabilities, base, torso)
        available = [arm.name for arm in self.episode.description.environment.arms]
        if targets is None:
            if tolerance is not None:
                raise RequestRejected("tolerance requires a pose goal")
            return StationaryRequest(arms=available, grippers={}, max_steps=1 if max_steps is None else max_steps)
        arms = [target["arm"] for target in targets]
        if not arms or len(set(arms)) != len(arms) or not set(arms) <= set(available):
            raise RequestRejected("targets must name distinct supported arms")
        for target in targets:
            if "gripper" in target or "gripper_opening_m" in target:
                raise RequestRejected("move only accepts arm poses; use set_gripper to change gripper state")
            if "pose" not in target:
                raise RequestRejected("Every move target requires a 6-value pose")
        return MoveRequest(targets=targets, max_steps=24 if max_steps is None else max_steps, tolerance=tolerance)

    def move(self, targets=None, max_steps=None, tolerance=None, *, base=None, torso=None):
        request = self._motion_request(targets, max_steps, tolerance, base=base, torso=torso)
        if isinstance(request, (BaseCommand, TorsoCommand)):
            self.episode.require_active()
            reply = self.episode.env.step(StepRequest(
                command=request, expected_state_version=self.episode.state.state_version,
            ))
            self.episode.accept_primitive(reply)
            facts = reply.feedback
            accepted = facts["accepted"]
            refused = facts.get("execution_outcome") == "none"
            stop_reason = "targets_reached" if accepted else "planning_rejected" if refused else "tracking_interrupted"
            feedback = {**facts["diagnostics"], "targets_reached": accepted, "no_execution": refused,
                        "stop_reason": stop_reason, "steps_executed": reply.state_after.native_steps - reply.state_before.native_steps}
            return self.action_output(reply.model_copy(update={"feedback": feedback}), facts=facts)
        if isinstance(request, StationaryRequest):
            cameras = [camera.name for camera in self.episode.description.environment.cameras if camera.role == "scene"][:1]
            return self._run_motion_program(request, "stationary", cameras=cameras or None)
        return self._run_motion_program(request, "move",
                                        cameras=self._action_cameras([target.arm for target in request.targets]))

    def set_gripper(self, targets, max_steps=None):
        request, opening_feedback = self._gripper_request(targets, max_steps)
        return self._run_motion_program(request, "stationary",
                                        cameras=self._action_cameras(request.arms),
                                        opening_feedback=opening_feedback)

    def check_move_feasibility(self, **arguments) -> ToolOutput:
        request = self._motion_request(**arguments)
        self.episode.require_active()
        start = self.episode.env.measure_state()
        if isinstance(request, (BaseCommand, TorsoCommand)):
            path, reaches_goal = BodyPathCheckRequest(command=request, start=start), True
        else:
            waypoints, reaches_goal = nominal_pose_path(self.episode.description.environment, start.state, request)
            path = PosePathCheckRequest(waypoints=waypoints, start=start)
        result = self.episode.env.check_pose_path(path)
        evidence = {
            "kinematically_feasible": result.failure is None and reaches_goal,
            "state_version": result.state_version,
            "solved_waypoints": result.solved_waypoints,
        }
        if result.failure is not None:
            evidence["failure"] = result.failure.model_dump(mode="json", exclude_none=True)
        elif not reaches_goal:
            evidence["failure"] = {"reason": "step_budget_exhausted"}
        return ToolOutput(extra=evidence)

    def _action_cameras(self, arms):
        cameras = self.episode.description.environment.cameras
        scene = [camera.name for camera in cameras if camera.role == "scene"]
        wrists = [camera.name for camera in cameras
                  if camera.role == "wrist" and (len(self.episode.description.environment.arms) == 1
                                                 or any(arm in camera.name for arm in arms))]
        return scene[:1] + wrists or [camera.name for camera in cameras[:1]]
