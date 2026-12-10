"""CPU checks for tool composition, visibility and owned-resource cleanup.

Run from a checkout with PYTHONPATH=. python scripts/validation/tool_composition.py.
No robot, model or perception services are started.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
import json
from pathlib import Path
import tempfile
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from evoab import SessionConfig
from evoab.envs import load_integration
from evoab.envs.protocol.contracts import (
    ArmDescription, CameraDescription, EnvironmentDescription, EpisodeInfo,
)
from evoab.session import assemble_session
from evoab.runtime.episode import EpisodeControl
from evoab.tools.toolkit import ToolOutput

INTEGRATIONS = ("libero", "libero_pro", "calvin")
BASE_TOOLS = {"view_env_state", "capture_scene", "locate", "move", "set_gripper", "finish"}


class Environment:
    def __init__(self, integration):
        self.control = EpisodeControl()
        self.closed = False
        self.uncertain = False
        self.info = EpisodeInfo(episode_id="fixture", task="validation-task",
            integration=integration, metadata={"instruction_type": "default", "seed": 0},
            environment=EnvironmentDescription(
                arms=[ArmDescription(name="arm", control_frame="grasp",
                    grasp_site_description="Fixture grasp frame", rotation_radius_m=0.1)],
                cameras=[CameraDescription(name="front")],
                control_frequency_hz=20.0, max_episode_steps=100))
        self.initial = {"snapshot_id": "initial", "state_version": 0, "cameras": {},
            "state": {"arms": {"arm": {
                "control_pose": {"position": [0., 0., 0.], "quaternion": [1., 0., 0., 0.]},
                "joints": [], "gripper": 1., "gripper_command": 1.}},
                "state_version": 0, "native_steps": 0, "ended": False}}

    def connect(self):
        return self.info

    def attach_artifact_store(self, store):
        return SimpleNamespace()

    def record(self, step):
        return self.initial

    def capture(self, request):
        return self.initial

    def close(self):
        self.closed = True


def config(integration="libero", **settings):
    """A tool-only session for one integration."""
    options = {"task": "validation-task"}
    return SessionConfig(benchmark=integration, env_url="http://environment.invalid", benchmark_options=options, **settings)


@contextmanager
def assembled(configuration, directory, *, command="run", calibrated=True,
              capabilities=(), read_only=False, cameras=True):
    args = configuration.resolve()
    args.command, args._session_dir = command, str(directory)
    environment = Environment(args.integration)
    environment.info.capabilities = list(capabilities)
    if read_only:
        environment.info.environment.metadata["read_only"] = True
    if not calibrated:
        environment.info.environment.cameras[0].has_depth = False
        environment.info.environment.cameras[0].has_calibration = False
    if not cameras:
        environment.info.environment.cameras.clear()
    assembly = None
    with ExitStack() as stack:
        stack.enter_context(patch("evoab.envs.prepared_episode.EnvironmentClient",
                                  return_value=environment))
        stack.enter_context(patch("evoab.tools.gripper.provider.GripperTools.move",
                                  return_value=ToolOutput(extra={"held": True})))
        perception = stack.enter_context(patch("evoab.servers.perception.client.PerceptionClient"))
        try:
            assembly = assemble_session(args)
            assert perception.call_count == int(bool(args.sam3_url and cameras))
            yield assembly, environment
        finally:
            if assembly is not None:
                assembly.executor.close()
                assembly.integration_session.close()
                assembly.telemetry.close()
                assembly.artifacts.close()
            assert environment.closed, "Environment leaked"


def surface(assembly):
    return {item["name"] for item in assembly.executor.get_tool_schemas()}


class CompositionChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name) / "session"

    def tearDown(self):
        self.temp.cleanup()

    def test_all_integrations_compose_shared_tools(self):
        for integration in INTEGRATIONS:
            with self.subTest(integration=integration):
                cfg = config(integration)
                with assembled(cfg, self.directory) as (assembly, _):
                    self.assertEqual(surface(assembly), BASE_TOOLS)
                    result = assembly.executor.call("move", {"targets": [{"arm": "arm", "pose": [0, 0, 0, 0, 0, 0]}], "max_steps": 1})
                    self.assertEqual(result.status, "completed")
                    self.assertTrue(result.output.success)

    def test_user_tools(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        file = self.directory / "my_tools.py"
        file.write_text(
            "from evoab import tool\n"
            "@tool\n"
            "def greet(robot, name: str, times: int = 1) -> str:\n"
            "    \"\"\"Say hello.\"\"\"\n"
            "    return 'hello ' * times + name\n"
            "@tool\n"
            "def look(robot) -> str:\n"
            "    \"\"\"Read the environment state through another tool.\"\"\"\n"
            "    return str(robot.view_env_state(cameras=['missing']))\n"
            "@tool\n"
            "def settle(robot, steps: int) -> dict:\n"
            "    \"\"\"Move arm through the move tool.\"\"\"\n"
            "    return {'held': robot.move(targets=[{'arm': 'arm', 'pose': [0, 0, 0, 0, 0, 0]}], max_steps=steps)['success']}\n")
        cfg = config(tools_file=file)
        with assembled(cfg, self.directory) as (assembly, _):
            schemas = {item["name"]: item for item in assembly.executor.get_tool_schemas()}
            self.assertEqual(schemas["greet"]["description"].split("\n")[0], "Say hello.")
            self.assertEqual(schemas["greet"]["input_schema"]["required"], ["name"])
            self.assertEqual(assembly.executor.call("greet", {"name": "arm", "times": 2}).output.extra,
                             {"result": "hello hello arm"})
            self.assertFalse(assembly.executor.call("greet", {"times": 2}).output.success)
            nested = assembly.executor.call("look", {}).output
            self.assertFalse(nested.success)
            self.assertIn("view_env_state failed", nested.error)
            started = assembly.executor.submit("settle", {"steps": 1})
            output = started.output or assembly.executor.job_result(started.job_id, 5).output
            self.assertEqual(output.extra, {"held": True})
        with self.assertRaisesRegex(ValueError, "first parameter must be `robot`"):
            file.write_text("from evoab import tool\n@tool\ndef bad(x: int) -> str:\n    \"\"\"Doc.\"\"\"\n")
            config(tools_file=file).resolve()

    def test_surface_follows_the_connected_episode(self):
        cfg = config()
        base = {"move", "set_gripper", "capture_scene", "view_env_state", "finish"}
        for capabilities, extra in [
            ((), set()),
            (("pose_path_ik",), set()),
            (("live_robot_state",), {"get_robot_status"}),
            (("live_robot_state", "pose_path_ik"), {"get_robot_status", "check_move_feasibility"}),
        ]:
            with self.subTest(capabilities=capabilities), assembled(
                    cfg, self.directory, calibrated=False, capabilities=capabilities) as (assembly, _):
                self.assertEqual(surface(assembly), base | extra)
                recorded = json.loads((self.directory / "tools.json").read_text())
                self.assertEqual(recorded, assembly.entry_executor.get_tool_schemas())
        with assembled(config(sam3_url="http://perception.invalid"), self.directory,
                       calibrated=False) as (assembly, _):
            locate = next(spec for spec in assembly.executor.get_tool_schemas() if spec["name"] == "locate")
            self.assertEqual(locate["input_schema"]["properties"]["method"]["enum"], ["segment"])
        with assembled(cfg, self.directory, cameras=False, capabilities=("live_robot_state",)) as (assembly, _):
            self.assertEqual(surface(assembly), {"move", "set_gripper", "view_env_state", "get_robot_status", "finish"})

    def test_cli_first_class_options(self):
        from evoab.cli import build_parser
        from evoab.config import resolve_settings
        for integration in INTEGRATIONS:
            spec = load_integration(integration).get_integration_spec()
            parser = build_parser(spec)
            argv = ["run", "--benchmark", integration, "--model", "fixture",
                    "--task", "validation-task", "--env-url", "http://fixture.invalid",
                    "--tool-style", "compact", "--max-turns", "7", "--no-depth"]
            args = resolve_settings(parser.parse_args(argv), spec, agent_enabled=False)
            self.assertEqual((args.tool_style, args.tool_return_mode, args.max_turns, args.depth),
                             ("compact", "immediate", 7, False))
        self.assertFalse({"isaacsim", "mujoco", "torch"} & set(sys.modules))

    def test_read_only_episode_omits_motion_and_its_prompt(self):
        with assembled(config(), self.directory, read_only=True) as (assembly, _):
            self.assertFalse({"move", "set_gripper", "grasp", "release", "hold"} & surface(assembly))
            self.assertNotIn("Gripper operation labels", assembly.build_prompt("Observe").flatten())
        from evoab.envs.composition import validate_modules
        spec = load_integration("libero").get_integration_spec()
        with self.assertRaisesRegex(ValueError, "Duplicate tool module"):
            validate_modules((spec.tool_modules[0], spec.tool_modules[0]))

    def test_robot_backend_identity_and_scene_verdict(self):
        from evoab import Session
        from evoab.envs import resolve_benchmark
        from evoab.envs.protocol.contracts import RequestIdentity
        from evoab.envs.protocol.service import EnvironmentService
        from evoab.records.artifacts.trajectory import read_run_records

        for backend, integration, physical in (("hardware", "r1_lite", True),
                                                ("mujoco", "r1_lite_mujoco", False)):
            with self.subTest(backend=backend), tempfile.TemporaryDirectory() as root:
                cfg = SessionConfig(robot="r1_lite", backend=backend, env_url="http://fixture.invalid",
                                    output_dir=Path(root), instruction="Fixture instruction")
                with self.assertRaisesRegex(ValueError, "--robot"):
                    resolve_benchmark(integration)
                with self.assertRaisesRegex(ValueError, "exactly one"):
                    cfg.model_copy(update={"benchmark": "calvin"}).resolve()
                env = Environment(integration)
                env.info.environment.metadata["physical_hardware"] = not physical
                with patch("evoab.envs.prepared_episode.EnvironmentClient", return_value=env), patch.object(
                        env, "record", side_effect=AssertionError("Read snapshot before identity validation")):
                    with self.assertRaisesRegex(ValueError, "Expected r1_lite"):
                        Session(cfg).start()
                self.assertTrue(env.closed)
                env = Environment(integration)
                env.info.environment.metadata["physical_hardware"] = physical
                outcome = {"task_success": False, "reason": "session_finished"}
                adapter = Mock(spec=["finish", "close"])
                adapter.finish.return_value = outcome
                artifacts = Mock()
                artifacts.put_json.return_value = {"id": "fixture-outcome"}
                service = EnvironmentService(adapter, env.info, artifacts)
                env.info = service.info()
                identity = RequestIdentity(episode_id=env.info.episode_id, request_id="finish", sequence=1)
                with patch("evoab.envs.prepared_episode.EnvironmentClient", return_value=env), patch.object(
                        env, "finish", create=True, side_effect=lambda request, **_: service.finish(identity, request)):
                    with Session(cfg) as session:
                        self.assertIn("move", {item["name"] for item in session.tools.list()})
                self.assertEqual(session.result.exit_code, 0)
                self.assertIsNone(session.result.task_success)
                records = read_run_records(session.result.session_dir)
                self.assertEqual(records.native_outcome["scene_outcome"], outcome)
                artifacts.put_json.assert_called_with(records.native_outcome)
                self.assertEqual(records.result["config"]["backend"], backend)

    def test_benchmark_selection(self):
        """--benchmark names the benchmark; a task ID carries its suite; custom benchmarks by name."""
        from evoab.envs import apply_target, resolve_benchmark
        args = SimpleNamespace(benchmark="libero", task="libero_spatial/pick_up_the_bowl")
        apply_target(args)
        self.assertEqual((args.integration, args.runtime_profile, args.task),
                         ("libero", "libero_spatial", "pick_up_the_bowl"))
        args = SimpleNamespace(benchmark="calvin", task="open_drawer")
        apply_target(args)
        self.assertEqual((args.integration, args.runtime_profile, args.task), ("calvin", None, "open_drawer"))
        args = SimpleNamespace(benchmark="libero", task=None)
        apply_target(args)
        self.assertIsNone(args.runtime_profile)
        for name, message in (("custom", "Name the custom benchmark itself"), ("gripper", "Unknown benchmark"),
                              ("no_such_bench", "Unknown benchmark")):
            with self.assertRaisesRegex(ValueError, message):
                resolve_benchmark(name)
        with tempfile.TemporaryDirectory() as cfg_dir, patch.dict("os.environ", {"EVOAB_CONFIG_DIR": cfg_dir}):
            (Path(cfg_dir) / "benchmarks").mkdir()
            (Path(cfg_dir) / "benchmarks" / "my_bench.toml").write_text("", encoding="utf-8")
            self.assertEqual(resolve_benchmark("my_bench"), ("custom", "my_bench"))
            args = SimpleNamespace(benchmark="my_bench", task="reach")
            apply_target(args)
            self.assertEqual((args.integration, args.runtime_profile, args.task), ("custom", "my_bench", "reach"))
        from evoab.cli import build_parser
        parser = build_parser()
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            parser.parse_args(["setup", "--integration", "libero"])
        from evoab.apps.workbench.images import build_parser as images_parser
        self.assertEqual(images_parser().parse_args(["pull", "libero"]).benchmark, "libero")

    def test_suite_overview(self):
        from evoab.apps.workbench.benchmarks import suite_overview
        tasks = [{"task": f"{suite}/t{i}", "max_steps": steps} for suite, steps, count in
                 (("libero_goal", 300, 2), ("libero_spatial", 220, 3), ("custom_extra", None, 1))
                 for i in range(count)]
        rows = suite_overview("libero", tasks)
        self.assertEqual([(r["suite"], r["tasks"]) for r in rows],
                         [("libero_spatial", 3), ("libero_goal", 2), ("custom_extra", 1)])
        self.assertTrue(rows[0]["summary"] and rows[0]["max_steps"] == [220])
        self.assertEqual((rows[2]["summary"], rows[2]["max_steps"]), ("", []))
        self.assertEqual(suite_overview("calvin", [{"task": "open_drawer"}]), [])
        self.assertEqual(suite_overview("no_such_benchmark", [{"task": "a/b"}])[0]["summary"], "")
        from evoab.envs import load_integration
        for name in ("libero", "libero_pro"):
            from importlib import import_module
            admitted = import_module(f"evoab.envs.{name}.server")
            admitted = getattr(admitted, "SUITE_BUDGETS", None) or admitted.SUITES
            self.assertEqual({s.name for s in load_integration(name).get_integration_spec().suites}, set(admitted))

    def test_compact_results_keep_every_supported_tool(self):
        observation = patch("evoab.envs.prepared_episode.Episode.observation", return_value={})
        images = patch("evoab.tools.scene.perception.snapshot_images", return_value=[])
        metadata = patch("evoab.tools.scene.perception.snapshot_metadata", return_value={"snapshot_id": "fixture"})
        with observation, images, metadata, \
                assembled(config(tool_style="compact", initial_observation=True), self.directory, calibrated=False) as (assembly, _):
            self.assertEqual(surface(assembly), {"move", "set_gripper", "capture_scene", "view_env_state", "finish"})
            prompt = assembly.build_prompt("Fixture").flatten()
            self.assertIn("Clean result format", prompt)
            self.assertTrue((self.directory / "initial_observation.json").is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
