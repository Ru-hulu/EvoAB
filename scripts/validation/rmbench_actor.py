"""CPU checks for switching from the external simulator's hold primitive to actor_act."""

from collections import deque
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from evoab.envs.protocol.contracts import ArmState, EnvironmentState, HoldTarget, Pose, PoseCommand
from evoab.envs.protocol.primitive import PrimitiveExecutor
from evoab.servers.actor.backends.simplememvla_rmbench.backend import PolicySession, SimpleMemVLARMBenchBackend
from evoab.servers.actor.images import decode_image, encode_image
from evoab.servers.actor.rmbench_profile import ARMS, CAMERAS, HISTORY_FRAMES, PHYSICS_SUBSTEPS, STATE_FIELD
from scripts.validation.rmbench.action_binding import RMBenchBinding
from scripts.validation.rmbench.dense import DenseRMBenchAdapter


class MixedControlChecks(unittest.TestCase):
    def test_default_hold_ends_with_a_fresh_policy_sample(self):
        adapter = DenseRMBenchAdapter.__new__(DenseRMBenchAdapter)
        adapter.mixed_control, adapter.closed, adapter.episode_id = True, False, "fixture"
        sim = adapter.simulator = SimpleNamespace(take_action_cnt=16, done=False)
        arm = ArmState(control_pose=Pose(position=[0, 0, 0], quaternion=[1, 0, 0, 0]),
                       joints=[0.] * 6, gripper=1., gripper_command=1.)
        def state():
            return EnvironmentState(arms={a: arm for a in ARMS}, state_version=sim.take_action_cnt,
                                    native_steps=sim.take_action_cnt, ended=False)
        def advance(values, *, substeps):
            self.assertEqual(substeps, PHYSICS_SUBSTEPS)
            self.assertEqual(len(values), 14)
            sim.take_action_cnt += 1
        sim.take_action_dense = advance
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        adapter.read_state = state
        adapter.observe = lambda: {"observation": {CAMERAS[0]: {"rgb": image}}}
        adapter.obs = adapter.observe()
        adapter.history = deque(maxlen=HISTORY_FRAMES)
        for tick in (0, 8, 16):
            adapter.observed_step = tick
            adapter.remember_head()
        feedback = PrimitiveExecutor(adapter).step(PoseCommand(arms={a: HoldTarget(hold_current=True) for a in ARMS}))
        self.assertTrue(feedback["accepted"])
        self.assertEqual(feedback["diagnostics"]["executed_steps"], 8)
        self.assertEqual(sim.take_action_cnt, 24)
        self.assertEqual([frame.state_version for frame in adapter.history], [0, 8, 16, 24])
        frames = [SimpleNamespace(frame_id=f.frame_id, simulation_time_s=f.simulation_time_s,
                                  captured_at=f.captured_at, state_version=f.state_version, path="fixture.png")
                  for f in adapter.history]
        inputs = SimpleNamespace(manifest={"state_version": 24, "state": {"metadata": {STATE_FIELD: [0.] * 14}}},
                                 history={CAMERAS[0]: frames}, images=dict.fromkeys(CAMERAS, "fixture.png"))
        binding = RMBenchBinding.__new__(RMBenchBinding)
        binding.required_instruction = "pick"
        with patch("scripts.validation.rmbench.action_binding.png", return_value=encode_image(image)):
            observation = binding.encode_observation(inputs, "pick")
        self.assertEqual(observation.history[CAMERAS[0]][-1].state_version, 24)

    def test_policy_camera_dimensions_are_checked_before_pixel_conversion(self):
        image = encode_image(np.zeros((240, 320, 3), dtype=np.uint8))
        self.assertEqual(decode_image(image, expected_size=(320, 240)).shape, (240, 320, 3))
        with self.assertRaisesRegex(ValueError, "Expected an actor image of size"):
            decode_image(image, expected_size=(240, 320))

    def test_corrected_observation_can_retry_after_a_bad_later_head_frame(self):
        good = encode_image(np.zeros((240, 320, 3), dtype=np.uint8))
        bad = encode_image(np.zeros((20, 30, 3), dtype=np.uint8))
        frames = [SimpleNamespace(state_version=8, image=good), SimpleNamespace(state_version=16, image=bad)]
        observation = SimpleNamespace(history={CAMERAS[0]: frames}, images=dict.fromkeys(CAMERAS, good))
        previous = {}
        state = PolicySession(Mock(), None, last_step=0, latest_frames=previous)
        with self.assertRaisesRegex(ValueError, "Expected an actor image of size"):
            SimpleMemVLARMBenchBackend.observe(state, observation)
        self.assertEqual(state.buffer.mock_calls, [])
        self.assertIs(state.latest_frames, previous)
        self.assertEqual(state.last_step, 0)
        frames[-1].image = good
        SimpleMemVLARMBenchBackend.observe(state, observation)
        self.assertEqual(state.buffer.observe.call_count, 16)
        self.assertEqual(state.last_step, 16)


if __name__ == "__main__":
    unittest.main()
