"""CPU checks for move's public protocol and caller-controlled execution budgets."""
from __future__ import annotations

from types import SimpleNamespace
import unittest

from jsonschema import Draft202012Validator, ValidationError as SchemaError
from pydantic import ValidationError

from evoab.envs.protocol.contracts import (
    ArmCommand, ArmDescription, ArmState, EnvironmentDescription, EnvironmentState,
    EpisodeInfo, JointTarget, Pose, PosePathCheckRequest, RequestRejected, StateMeasurement, StepReceipt,
)
from evoab.tools.clean import feedback_view
from evoab.tools.gripper.contracts import MoveRequest, motion_parameters
from evoab.tools.gripper.motion import MotionExecutor, nominal_pose_path
from evoab.tools.gripper.provider import GripperTools, tool_specs


CALIBRATION = {"kind": "affine_pad_gap_v1", "command_offset_m": 0.0,
               "command_scale_m": 0.08, "min_opening_m": 0.0, "max_opening_m": 0.08,
               "closed_command": 0.0, "open_command": 1.0}
GOAL = {"arm": "right", "pose": [0.1, 0.0, 0.6, 0.0, 0.0, 0.0]}


class ActuatorFixture:
    """Ideal pose tracking and a rate-limited measured gripper; no native runtime."""

    def __init__(self, *, execution="stepwise", measured=True, blocked_at=0.0):
        metadata = {"motion_execution": execution}
        if measured:
            metadata["gripper_opening_models"] = {"right": CALIBRATION}
        self.description = EnvironmentDescription(
            arms=[ArmDescription(name="right", control_frame="world", rotation_radius_m=0.1,
                                 grasp_site_description="Fixture grasp site")],
            control_frequency_hz=20, max_episode_steps=100, metadata=metadata)
        self.state = EnvironmentState(arms={"right": ArmState(
            control_pose=Pose(position=[0, 0, 0.6], quaternion=[1, 0, 0, 0]),
            joints=[0.0], gripper=1.0, gripper_command=1.0,
            metadata={"gripper_opening_m": 0.08})}, state_version=0, native_steps=0)
        self.commands = []
        self.blocked_at = blocked_at
        self.reject_at = None
        self.end_at = None

    def read_state(self):
        return self.state

    def _advance(self, arms, periods):
        state = self.state.model_copy(deep=True)
        for _ in range(periods):
            for name, target in arms.items():
                arm = state.arms[name]
                if isinstance(target, ArmCommand):
                    arm.control_pose = target.pose
                elif isinstance(target, JointTarget):
                    arm.joints = list(target.joints)
                if target.gripper is not None:
                    arm.gripper_command = target.gripper
                delta = max(-0.1, min(0.1, arm.gripper_command - arm.gripper))
                arm.gripper = max(self.blocked_at, arm.gripper + delta)
                arm.metadata["gripper_opening_m"] = arm.gripper * 0.08
            state.state_version += 1
            state.native_steps += 1
        state.ended = self.end_at is not None and state.native_steps >= self.end_at
        self.state = state
        return StepReceipt(accepted=True, state=state)

    def step_pose(self, command):
        self.commands.append(command)
        if len(self.commands) == self.reject_at:
            return StepReceipt(accepted=False, state=self.state, diagnostics={"reason": "ik_failed"})
        return self._advance(command.arms, 1)

    def step_path(self, command):
        self.commands.append(command)
        periods = max(1, round((command.min_duration_s or 0) * self.description.control_frequency_hz))
        return self._advance(command.arms, periods)


class MoveProtocolChecks(unittest.TestCase):
    def setUp(self):
        self.backend = ActuatorFixture()
        info = EpisodeInfo(episode_id="fixture", integration="custom", task="fixture",
                           environment=self.backend.description)
        self.tools = GripperTools(SimpleNamespace(description=info))
        self.spec = tool_specs(["right"], opening_models={"right": CALIBRATION})[0]
        self.validator = Draft202012Validator(self.spec.input_schema)

    def request(self, **arguments):
        self.validator.validate(arguments)
        return self.tools._motion_request(**arguments)[0]

    def run_request(self, request, backend=None):
        executor = MotionExecutor(backend or self.backend)
        return executor.move(request) if isinstance(request, MoveRequest) else executor.stationary(request)

    def test_schema_exposes_one_budget_and_nested_accuracy(self):
        self.assertEqual(set(self.spec.input_schema["properties"]), {"targets", "max_steps", "tolerance"})
        for old in ("steps", "profile", "position_tolerance_m", "orientation_tolerance_rad"):
            with self.subTest(old=old), self.assertRaises(SchemaError):
                self.validator.validate({old: 1})

    def test_every_action_accepts_the_same_budget_range(self):
        for count in (1, 8, 24, 40):
            for targets in (None, [GOAL], [{"arm": "right", "gripper": "close"}]):
                with self.subTest(count=count, targets=targets):
                    args = {} if targets is None else {"targets": targets}
                    self.assertEqual(self.request(max_steps=count, **args).max_steps, count)

    def test_budget_defaults_are_preserved(self):
        self.assertEqual(self.request(targets=[GOAL]).max_steps, 24)
        self.assertEqual(self.request(targets=[{"arm": "right", "gripper": "close"}]).max_steps, 6)
        self.assertEqual(self.request().max_steps, 1)

    def test_invalid_budgets_are_rejected_before_execution(self):
        for budget in (0, 41, True, 1.5, "8"):
            for targets in (None, [GOAL], [{"arm": "right", "gripper": "open"}]):
                args = {} if targets is None else {"targets": targets}
                with self.subTest(budget=budget, targets=targets):
                    with self.assertRaises(SchemaError):
                        self.request(max_steps=budget, **args)
                    with self.assertRaises(ValidationError):
                        self.tools._motion_request(max_steps=budget, **args)
        self.assertEqual(self.backend.commands, [])

    def test_each_tolerance_overrides_only_its_dimension(self):
        defaults = motion_parameters({"max_step_m": 0.012, "position_tolerance_m": 0.018,
                                      "orientation_tolerance_rad": 0.12})
        position = self.request(targets=[GOAL], tolerance={"position_m": 0.005}).parameters(defaults)
        rotation = self.request(targets=[GOAL], tolerance={"orientation_rad": 0.05}).parameters(defaults)
        self.assertEqual((position.max_step_m, position.position_tolerance_m, position.orientation_tolerance_rad),
                         (0.012, 0.005, 0.12))
        self.assertEqual((rotation.max_step_m, rotation.position_tolerance_m, rotation.orientation_tolerance_rad),
                         (0.012, 0.018, 0.05))
        self.assertEqual(defaults.position_tolerance_m, 0.018)

    def test_invalid_or_inapplicable_tolerances(self):
        for tolerance in ({"position_m": 0}, {"orientation_rad": 1}, {"position_m": float("nan")},
                          {"unknown": 0.1}):
            with self.subTest(tolerance=tolerance), self.assertRaises(ValidationError):
                self.tools._motion_request(targets=[GOAL], tolerance=tolerance)
        for targets in (None, [{"arm": "right", "gripper": "open"}]):
            with self.subTest(targets=targets), self.assertRaises(RequestRejected):
                self.tools._motion_request(targets=targets, tolerance={"position_m": 0.005})

    def test_pose_can_finish_early(self):
        result = self.run_request(self.request(targets=[GOAL], max_steps=9))
        self.assertTrue(result["pose_reached"])
        self.assertEqual(result["steps_executed"], 2)
        self.assertEqual(result["requested_max_steps"], 9)
        self.assertEqual(result["motion_parameters"]["max_step_m"], 0.04)

    def test_pose_budget_is_caller_controlled(self):
        result = self.run_request(self.request(targets=[GOAL], max_steps=1))
        self.assertFalse(result["pose_reached"])
        self.assertEqual(result["steps_executed"], 1)
        self.assertEqual(result["stop_reason"], "max_steps")

    def test_preflight_uses_the_same_tolerance_and_budget(self):
        request = self.request(targets=[GOAL], max_steps=2, tolerance={"position_m": 0.001})
        path, reaches = nominal_pose_path(self.backend.description, self.backend.state, request)
        self.assertEqual(len(path), 2)
        self.assertFalse(reaches)
        result = self.run_request(request)
        self.assertFalse(result["pose_reached"])
        self.assertEqual(self.backend.state.arms["right"].control_pose, path[-1]["right"])

    def test_short_gripper_budget_does_not_claim_arrival(self):
        result = self.run_request(self.request(targets=[{"arm": "right", "gripper": "close"}], max_steps=2))
        self.assertEqual(result["steps_executed"], 2)
        self.assertFalse(result["arms"]["right"]["opening_reached"])
        self.assertGreater(result["arms"]["right"]["opening_error_m"], 0.002)
        self.assertTrue(result["arms"]["right"]["closing_command"])
        self.assertEqual(self.backend.state.arms["right"].gripper_command, 0)

    def test_larger_gripper_budget_runs_as_requested(self):
        result = self.run_request(self.request(targets=[{"arm": "right", "gripper": "close"}], max_steps=20))
        self.assertEqual(result["steps_executed"], 20)
        self.assertTrue(result["arms"]["right"]["opening_reached"])
        self.assertEqual(result["stop_reason"], "requested_step_budget")

    def test_clean_feedback_retains_execution_and_opening_evidence(self):
        result = self.run_request(self.request(targets=[{"arm": "right", "gripper": "close"}], max_steps=2))
        compact = feedback_view(result)
        self.assertEqual(compact["steps_executed"], 2)
        self.assertFalse(compact["arms"]["right"]["opening_reached"])
        self.assertEqual(compact["arms"]["right"]["opening_error_m"], result["arms"]["right"]["opening_error_m"])
        reached = self.run_request(self.request(targets=[GOAL]))
        self.assertTrue(feedback_view(reached)["pose_reached"])
        self.assertNotIn("motion_parameters", feedback_view(reached))
        self.assertIn("motion_parameters", reached)
        self.backend.reject_at = len(self.backend.commands) + 1
        rejected = self.run_request(self.request(max_steps=8))
        self.assertEqual(feedback_view(rejected), rejected)

    def test_blocked_closure_is_reported_without_releasing(self):
        backend = ActuatorFixture(blocked_at=0.25)
        result = self.run_request(self.request(targets=[{"arm": "right", "gripper": "close"}], max_steps=20), backend)
        self.assertEqual(result["steps_executed"], 20)
        self.assertFalse(result["arms"]["right"]["opening_reached"])
        self.assertEqual(backend.state.arms["right"].gripper_command, 0)

    def test_metric_opening_and_hold_retain_the_command(self):
        result = self.run_request(self.request(targets=[{"arm": "right", "gripper_opening_m": 0.04}], max_steps=8))
        self.assertTrue(result["arms"]["right"]["opening_reached"])
        pose = self.backend.state.arms["right"].control_pose.model_copy()
        hold = self.run_request(self.request(max_steps=5))
        self.assertEqual(hold["steps_executed"], 5)
        self.assertEqual(self.backend.state.arms["right"].control_pose, pose)
        self.assertEqual(self.backend.state.arms["right"].gripper_command, 0.5)

    def test_unmeasured_opening_stays_unknown(self):
        backend = ActuatorFixture(measured=False)
        result = self.run_request(self.request(targets=[{"arm": "right", "gripper": "close"}], max_steps=3), backend)
        self.assertIsNone(result["arms"]["right"]["opening_reached"])
        self.assertEqual(result["arms"]["right"]["opening_status"], "unavailable")

    def test_wholepath_gripper_keeps_one_command_and_requested_duration(self):
        backend = ActuatorFixture(execution="wholepath")
        result = self.run_request(self.request(targets=[{"arm": "right", "gripper": "close"}], max_steps=4), backend)
        self.assertEqual(len(backend.commands), 1)
        self.assertAlmostEqual(backend.commands[0].min_duration_s, 0.2)
        self.assertEqual(result["executed_native_steps"], 4)
        self.assertEqual(result["requested_max_steps"], 4)
        self.assertFalse(result["arms"]["right"]["opening_reached"])

    def test_wholepath_pose_accepts_the_public_maximum_budget(self):
        backend = ActuatorFixture(execution="wholepath")
        result = self.run_request(self.request(targets=[GOAL], max_steps=40), backend)
        self.assertEqual(len(backend.commands), 1)
        self.assertEqual(backend.commands[0].max_segments, 40)
        self.assertTrue(result["pose_reached"])

    def test_preflight_wire_accepts_the_public_maximum_budget(self):
        goal = {**GOAL, "pose": [2.0, 0.0, 0.6, 0.0, 0.0, 0.0]}
        request = self.request(targets=[goal], max_steps=40)
        path, _ = nominal_pose_path(self.backend.description, self.backend.state, request)
        start = StateMeasurement(state=self.backend.state, measured_at=0.0)
        self.assertEqual(len(path), 40)
        check = PosePathCheckRequest(waypoints=path, start=start)
        self.assertEqual(len(check.waypoints), 40)
        with self.assertRaises(ValidationError):
            PosePathCheckRequest(waypoints=path + path[:1], start=start)

    def test_native_rejection_is_not_retried(self):
        self.backend.reject_at = 3
        result = self.run_request(self.request(max_steps=8))
        self.assertEqual(len(self.backend.commands), 3)
        self.assertEqual(result["steps_executed"], 2)
        self.assertEqual(result["stop_reason"], "planning_rejected")

    def test_native_end_truncates_the_budget(self):
        self.backend.end_at = 2
        result = self.run_request(self.request(max_steps=8))
        self.assertEqual(result["steps_executed"], 2)
        self.assertEqual(result["stop_reason"], "native_end")


if __name__ == "__main__":
    unittest.main()
