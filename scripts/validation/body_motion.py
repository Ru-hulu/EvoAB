"""Check the body motion tools and service offline. Set H1_NATIVE_ROOT to also run MuJoCo."""

import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import Mock

from pydantic import TypeAdapter

from evoab.envs.prepared_episode import Episode
from evoab.envs.protocol.contracts import (
    BASE_MOTION, GRIPPER_PATH_CHECK, TORSO_MOTION, ActionReply, ArmDescription,
    ArmState, BaseState, BodyPathCheckRequest, EnvironmentDescription,
    EnvironmentState, EpisodeInfo, GripperPathCheckRequest, PathCheckRequest, Pose,
    PosePathCheckRequest, RequestIdentity, RequestRejected, StateMeasurement,
    StepReceipt, StepRequest, TorsoCommand, TorsoState,
)
from evoab.envs.protocol.service import EnvironmentService
from evoab.tools.gripper.provider import GripperTools
from evoab.tools.presentation import state_for_model
from evoab.tools.scene.provider import SceneTools


class BodyMotionChecks(unittest.TestCase):
    def setUp(self):
        arm = ArmDescription(name="arm", control_frame="world", grasp_site_description="grasp",
                             rotation_radius_m=0.1)
        body = EnvironmentDescription(arms=[arm], control_frequency_hz=5, max_episode_steps=100,
                                      metadata={"action_snapshot_interval_steps": 20})
        info = EpisodeInfo(episode_id="fixture", integration="zerith_h1_mujoco", task="fixture",
                           capabilities=[BASE_MOTION, TORSO_MOTION, GRIPPER_PATH_CHECK], environment=body)
        self.initial = EnvironmentState(
            arms={"arm": ArmState(control_pose=Pose(position=[0, 0, 0], quaternion=[1, 0, 0, 0]),
                                  gripper=1., gripper_command=1.)},
            base=BaseState(x_m=0.1, y_m=0.2, yaw_rad=0.3),
            torso=TorsoState(lift_m=0.36, pitch_rad=0., yaw_rad=0.), state_version=0, native_steps=0)
        self.backend = Mock(spec=["read_state", "measure_state", "check_pose_path", "check_body_path",
                                  "step_body", "finish", "close"])
        self.backend.read_state.return_value = self.initial
        self.backend.measure_state.side_effect = lambda: StateMeasurement(
            state=self.backend.read_state(), measured_at=1.)
        self.backend.check_pose_path.return_value = None
        self.backend.check_body_path.return_value = None
        self.backend.step_body.return_value = StepReceipt(accepted=True, state=self.initial)
        artifacts = Mock()
        artifacts.put_json.return_value = {"id": "fixture"}
        self.service = EnvironmentService(self.backend, info, artifacts)
        self.addCleanup(self.service.close)
        self.client = Mock(uncertain=False)
        self.client.record.return_value = {"state": self.initial.model_dump()}
        self.client.step.side_effect = self.send_step
        self.client.measure_state.side_effect = self.service.measure_state
        self.client.check_pose_path.side_effect = self.service.check_pose_path
        self.episode = Episode(self.client, self.service.info(), ".", artifacts=artifacts)
        self.tools = GripperTools(self.episode)

    def send_step(self, request: StepRequest) -> ActionReply:
        seq = self.service.info().next_sequence
        identity = RequestIdentity(episode_id="fixture", request_id=f"step-{seq}", sequence=seq)
        return ActionReply.model_validate(self.service.step(identity, request))

    def test_read_only_check_does_not_refresh_a_stale_move(self):
        live = self.initial.model_copy(update={"state_version": 2, "native_steps": 2})
        self.backend.read_state.return_value = live
        for target in ({"base": {"forward_m": 0.04}}, {"torso": {"lift_m": 0.32}}):
            with self.subTest(target=target):
                preview = self.tools.check_move_feasibility(**target)
                self.assertTrue(preview.extra["kinematically_feasible"])
                self.assertEqual(preview.extra["state_version"], 2)
                path = self.backend.check_body_path.call_args.args[0]
                self.assertIsInstance(path, BodyPathCheckRequest)
                self.assertEqual(path.start.state, live)
                self.client.measure_state.reset_mock()
                with self.assertRaisesRegex(RequestRejected, "Stale action proposal"):
                    self.tools.move(**target)
                self.assertEqual(self.client.step.call_args.args[0].expected_state_version, 0)
                self.client.measure_state.assert_not_called()
                self.backend.step_body.assert_not_called()
                self.assertEqual(self.episode.state, self.initial)

    def test_fresh_moves_use_acknowledged_versions_without_live_measurement(self):
        def advance(command):
            state = self.backend.read_state()
            after = state.model_copy(update={"state_version": state.state_version + 1,
                                             "native_steps": state.native_steps + 1})
            self.backend.read_state.return_value = after
            return StepReceipt(accepted=True, state=after)

        self.backend.step_body.side_effect = advance
        for version, target in enumerate(({"base": {"forward_m": 0.04}}, {"torso": {"lift_m": 0.3}})):
            with self.subTest(target=target):
                action = self.tools.move(**target).action
                self.assertTrue(action.complete)
                self.assertEqual(self.client.step.call_args.args[0].expected_state_version, version)
                self.assertEqual(self.episode.state.state_version, version + 1)
        self.client.measure_state.assert_not_called()

    def test_unsupported_and_mixed_groups_do_not_reach_service(self):
        self.episode.description.capabilities.remove(TORSO_MOTION)
        for target in ({"torso": {"lift_m": 0.32}},
                       {"base": {"forward_m": 0.04}, "torso": {"yaw_rad": 0.1}},
                       {"base": {"turn_rad": 0.1}, "targets": [{"arm": "arm"}]}):
            for handler in (self.tools.move, self.tools.check_move_feasibility):
                with self.subTest(target=target, handler=handler.__name__), self.assertRaises(RequestRejected):
                    handler(**target)
        self.client.step.assert_not_called()
        self.client.measure_state.assert_not_called()

    def test_refused_and_partial_body_receipts(self):
        for outcome, stopped, executed in (("none", True, "none"), ("partial", False, "some")):
            with self.subTest(outcome=outcome):
                self.backend.step_body.return_value = StepReceipt(
                    accepted=False, state=self.initial, execution_outcome=outcome, stop_confirmed=stopped)
                action = self.tools.move(torso={"yaw_rad": 0.05}).action
                self.assertFalse(action.complete)
                self.assertEqual(action.executed, executed)
                self.assertEqual(action.stopped, stopped)

    def test_path_check_routes_body_arm_and_gripper_requests(self):
        start = self.service.measure_state()
        waypoints = [{"arm": self.initial.arms["arm"].control_pose}]
        paths = (
            (BodyPathCheckRequest(start=start, command=TorsoCommand(yaw_rad=0.05)), self.backend.check_body_path),
            (PosePathCheckRequest(start=start, waypoints=waypoints), self.backend.check_pose_path),
            (GripperPathCheckRequest(start=start, waypoints=waypoints, grippers={"arm": 0.5}), self.backend.check_pose_path),
        )
        for path, check in paths:
            with self.subTest(request=type(path).__name__):
                decoded = TypeAdapter(PathCheckRequest).validate_json(path.model_dump_json())
                self.assertIs(type(decoded), type(path))
                result = self.service.check_pose_path(decoded)
                self.assertIsNone(result.failure)
                self.assertEqual(result.solved_waypoints, 1)
                check.assert_called_with(path)
        self.backend.step_body.assert_not_called()

    def test_measured_body_state_is_visible(self):
        status = SceneTools(self.episode).get_robot_status().extra
        initial = state_for_model(self.initial.model_dump())
        for group in ("base", "torso"):
            self.assertEqual(status[group], getattr(self.initial, group).model_dump())
            self.assertEqual(initial[group], status[group])

    def test_registration_without_native_runtime(self):
        subprocess.run([sys.executable, "-c", (
            "import sys\n"
            "sys.modules['mujoco'] = None\n"
            "from evoab.embody import robot_backend\n"
            "from evoab.envs import load_integration\n"
            "backend = robot_backend('zerith_h1', 'mujoco')\n"
            "assert load_integration(backend.integration).get_integration_spec().name == 'zerith_h1_mujoco'"
        )], check=True)


@unittest.skipUnless(os.environ.get("H1_NATIVE_ROOT"), "set H1_NATIVE_ROOT to the pinned H1 Pro model")
class TorsoLimitChecks(unittest.TestCase):
    def test_yaw_only_after_other_axes_settle_at_limits(self):
        from evoab.embody.zerith_h1.adapter import ZerithH1

        cases = (("lift_m", [0.8], 0, 1), ("lift_m", [0.2, 0.0], 0, 0),
                 ("pitch_rad", [-0.052359, -0.052359], 1, 0))
        for axis, approach, index, bound in cases:
            with self.subTest(axis=axis, endpoint=approach[-1]):
                sim = ZerithH1(Path(os.environ["H1_NATIVE_ROOT"]), "limits", 16)
                try:
                    for target in approach:
                        self.assertTrue(sim.step_body(TorsoCommand(**{axis: target})).accepted)
                    start = sim.measure_state()
                    measured = getattr(start.state.torso, axis)
                    limit = sim.planner.torso.limits[index, bound]
                    overtravel = measured - limit if bound == 1 else limit - measured
                    self.assertGreater(overtravel, 1e-6)
                    command = TorsoCommand(yaw_rad=0.05)
                    self.assertIsNone(sim.check_body_path(BodyPathCheckRequest(start=start, command=command)))
                    self.assertEqual(sim.read_state(), start.state)
                    moved = sim.step_body(command)
                    self.assertTrue(moved.accepted, moved.diagnostics)
                    self.assertEqual(moved.state.native_steps, start.state.native_steps + 1)
                    self.assertAlmostEqual(moved.state.torso.yaw_rad, 0.05, delta=0.015)
                    self.assertEqual(sim.data.ctrl[sim.planner.torso.drives[index]], limit)

                    # Proposing the very same out-of-range coordinate explicitly is still invalid.
                    invalid = TorsoCommand(**{axis: measured, "yaw_rad": 0.0})
                    start = sim.measure_state()
                    failure = sim.check_body_path(BodyPathCheckRequest(start=start, command=invalid))
                    self.assertEqual(failure.reason, "joint_limits")
                    refused = sim.step_body(invalid)
                    self.assertEqual(refused.diagnostics["reason"], "joint_limits")
                    self.assertEqual(refused.execution_outcome, "none")
                    self.assertEqual(sim.read_state(), start.state)
                finally:
                    sim.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
