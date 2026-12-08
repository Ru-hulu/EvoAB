"""CPU checks for recipe composition, visibility and owned-resource cleanup.

Run from a checkout with PYTHONPATH=. python scripts/validation/tool_composition.py.
No robot, model or perception services are started. --snapshot PATH records the
schemas and prompt text of the built-in methods for cross-revision comparisons;
--compare PATH checks the current revision against such a snapshot.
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
from evoab.tools.hybrid.contracts import HybridCapabilities
from evoab.tools.observation import tool_specs as observation_specs
from evoab.tools.toolkit import ToolOutput

INTEGRATIONS = ("libero", "libero_pro", "calvin")
HYBRID = ("calvin", "libero", "libero_pro")
BASE_TOOLS = {"view_env_state", "capture_scene",
              "locate", "move", "finish"}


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


class Resource:
    def __init__(self, **values):
        self.closed = False
        self.__dict__.update(values)

    def close(self):
        self.closed = True


EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "recipes"
PROFILE_METHODS = {"direct": "tools", "hybrid": str(EXAMPLES / "policy.yaml"), "clean": str(EXAMPLES / "clean.yaml")}
OVERRIDES = {"tool_return_mode": "execution.return_mode"}


def config(integration="libero", profile="direct", *, recipe=None, overrides=None,
           **settings):
    """A tool-only session for one built-in method; profile names map to the methods that replaced them."""
    options = {"task": "validation-task"}
    recipe_overrides = dict(overrides or {})
    if profile == "hybrid":
        options.update(action_model_checkpoint_sha256="a" * 64)
        recipe_overrides["policy.review"] = False
        settings.setdefault("action_model_url", "http://actor.invalid")
    for name, path in OVERRIDES.items():
        if name in settings:
            recipe_overrides[path] = settings.pop(name)
    return SessionConfig(benchmark=integration, env_url="http://environment.invalid", benchmark_options=options,
                         recipe=recipe or PROFILE_METHODS.get(profile, profile),
                         recipe_overrides=recipe_overrides, **settings)


@contextmanager
def assembled(configuration, directory, *, command="run", binding_error=False, calibrated=True,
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
    owned = []
    def actor(*args, **kwargs):
        resource = Resource(info=SimpleNamespace(model="fixture"))
        owned.append(resource)
        return resource
    def reviewer(**kwargs):
        resource = Resource(enabled=kwargs["enabled"])
        owned.append(resource)
        return resource
    binding = SimpleNamespace(
        capabilities=HybridCapabilities(groups=("arm",), constraint_schema={"type": "object"}),
        action_horizon=40, reviewer_supported=False, reviewer_prompt=None,
        validate_decision=lambda *a: None)
    assembly = None
    with ExitStack() as stack:
        stack.enter_context(patch("evoab.envs.prepared_episode.EnvironmentClient",
                                  return_value=environment))
        stack.enter_context(patch("evoab.tools.gripper.provider.GripperTools.move",
                                  return_value=ToolOutput(extra={"held": True})))
        actor_mock = stack.enter_context(patch("evoab.envs.hybrid.ActorClient",
                                              side_effect=actor))
        stack.enter_context(patch("evoab.envs.hybrid.ChunkReviewer", side_effect=reviewer))
        perception = stack.enter_context(patch("evoab.servers.perception.client.PerceptionClient"))
        if args.integration in HYBRID:
            stack.enter_context(patch(
                f"evoab.envs.{args.integration}.action_binding.create_binding",
                side_effect=ValueError("Fixture rejects binding") if binding_error else None,
                return_value=binding))
        try:
            assembly = assemble_session(args)
            assert perception.call_count == int(bool(args.sam3_url and cameras))
            yield assembly, environment, owned, actor_mock
        finally:
            if assembly is not None:
                assembly.executor.close()
                assembly.integration_session.close()
                assembly.telemetry.close()
                assembly.artifacts.close()
            assert environment.closed, "Environment leaked"
            assert all(resource.closed for resource in owned), "Model resource leaked"


def surface(assembly):
    return {item["name"] for item in assembly.executor.get_tool_schemas()}


def snapshots(directory):
    records = {}
    for integration in INTEGRATIONS:
        for profile in (("direct", "hybrid") if integration in HYBRID else ("direct",)):
            for mode in ("immediate", "background"):
                for command in ("run", "serve"):
                    key = f"{integration}/{profile}/{mode}/{command}"
                    cfg = config(integration, profile, tool_return_mode=mode)
                    with assembled(cfg, directory, command=command) as (assembly, *_):
                        prompt = assembly.build_prompt("Fixture instruction")
                        records[key] = {"schemas": assembly.executor.get_tool_schemas(),
                                        "prompt": prompt.flatten()}
    return records


def _run_paths(text: str) -> str:
    import re
    return re.sub(r"/[^\s\"']*/tmp[A-Za-z0-9_]+", "<run>", text)


def compare(previous: dict, current: dict) -> list[str]:
    differences = []
    for key in sorted(set(previous) | set(current)):
        if key not in previous or key not in current:
            differences.append(f"{key}: present in only one revision")
            continue
        old, new = previous[key], current[key]
        if old["schemas"] != new["schemas"]:
            differences.append(f"{key}: tool schemas differ")
        if _run_paths(old["prompt"]) != _run_paths(new["prompt"]):
            differences.append(f"{key}: prompt differs")
    return differences


class CompositionChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name) / "session"

    def tearDown(self):
        self.temp.cleanup()

    def test_all_integrations_and_execution_modes(self):
        for integration in INTEGRATIONS:
            for profile in (("direct", "hybrid") if integration in HYBRID else ("direct",)):
                for mode in ("immediate", "background"):
                    for command in ("run", "serve"):
                        with self.subTest(integration=integration, profile=profile, mode=mode, command=command):
                            cfg = config(integration, profile, tool_return_mode=mode)
                            with assembled(cfg, self.directory, command=command) as (assembly, _, owned, actor):
                                expected = BASE_TOOLS | ({"actor_act"} if profile == "hybrid" else set())
                                self.assertEqual(surface(assembly), expected)
                                self.assertEqual(actor.call_count, int(profile == "hybrid"))
                                self.assertEqual(len(owned), 2 if profile == "hybrid" else 0)
                                modules = assembly.integration_session.tool_providers
                                self.assertEqual("hybrid" in {p.provider_id for p in modules}, profile == "hybrid")
                                from evoab.agent.act.code.bridge import CodePolicyBridge
                                bridge = CodePolicyBridge(assembly.executor)
                                self.assertEqual(bridge.get_tool_schemas(), assembly.executor.get_tool_schemas())
                                bridge.close()
                                # Keep actual gripper policies and scheduling; replace only physical work.
                                result = assembly.executor.call("move", {"max_steps": 1})
                                self.assertEqual(result.status, "completed")
                                self.assertTrue(result.output.success)

    def test_method_validation(self):
        for integration in INTEGRATIONS:
            self.assertFalse(hasattr(config(integration).resolve(), "selected_tools"))
            with self.assertRaisesRegex(ValueError, "unknown method"):
                config(integration, recipe="missing").resolve()
        for missing in ("action_model_url", "action_model_checkpoint_sha256"):
            cfg = config(profile="hybrid")
            changes = {missing: None} if missing == "action_model_url" else {
                "benchmark_options": {**cfg.benchmark_options, missing: None}}
            with self.assertRaisesRegex(ValueError, "Hybrid requires"):
                cfg.model_copy(update=changes).resolve()
        with self.assertRaisesRegex(ValueError, "Extra inputs"):
            config(overrides={"roles.main.capabilities.gripper.tools": ["teleport"]}).resolve()
        with self.assertRaisesRegex(ValueError, "compact tool style requires execution.return_mode"):
            config(profile="clean", tool_return_mode="background").resolve()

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
            "    \"\"\"Hold the arm for some steps through the move tool.\"\"\"\n"
            "    return {'held': robot.move(max_steps=steps)['success']}\n")
        overrides = {"inputs.tools_file": str(file)}
        cfg = config(tool_return_mode="immediate", overrides=overrides)
        with assembled(cfg, self.directory) as (assembly, *_):
            schemas = {item["name"]: item for item in assembly.executor.get_tool_schemas()}
            self.assertEqual(schemas["greet"]["description"].split("\n")[0], "Say hello.")
            self.assertEqual(schemas["greet"]["input_schema"]["required"], ["name"])
            self.assertEqual(assembly.executor.call("greet", {"name": "arm", "times": 2}).output.extra,
                             {"result": "hello hello arm"})
            self.assertFalse(assembly.executor.call("greet", {"times": 2}).output.success)  # schema checked
            nested = assembly.executor.call("look", {}).output
            self.assertFalse(nested.success)  # the inner tool's failure reaches the model as this tool's error
            self.assertIn("view_env_state failed", nested.error)
        background = config(tool_return_mode="background", overrides=overrides)
        with assembled(background, self.directory) as (assembly, *_):
            # An explicit SDK submission still returns a job handle.
            started = assembly.executor.submit("settle", {"steps": 1})
            output = started.output or assembly.executor.job_result(started.job_id, 5).output
            self.assertEqual(output.extra, {"held": True})
        with self.assertRaisesRegex(ValueError, "first parameter must be `robot`"):
            file.write_text("from evoab import tool\n@tool\ndef bad(x: int) -> str:\n    \"\"\"Doc.\"\"\"\n")
            config(overrides=overrides).resolve()

    def test_surface_follows_the_connected_episode(self):
        cfg = config()
        base = {"move", "capture_scene", "view_env_state", "finish"}
        for capabilities, extra in [
            ((), set()),
            (("pose_path_ik",), set()),
            (("live_robot_state",), {"get_robot_status"}),
            (("live_robot_state", "pose_path_ik"), {"get_robot_status", "check_move_feasibility"}),
        ]:
            with self.subTest(capabilities=capabilities), assembled(
                    cfg, self.directory, calibrated=False, capabilities=capabilities) as (assembly, *_):
                self.assertEqual(surface(assembly), base | extra)
                recorded = json.loads((self.directory / "tools.json").read_text())
                self.assertEqual(recorded, assembly.entry_executor.get_tool_schemas())
        with assembled(config(sam3_url="http://perception.invalid"), self.directory,
                       calibrated=False) as (assembly, *_):
            locate = next(spec for spec in assembly.executor.get_tool_schemas() if spec["name"] == "locate")
            self.assertEqual(locate["input_schema"]["properties"]["method"]["enum"], ["segment"])
        with assembled(cfg, self.directory, cameras=False, capabilities=("live_robot_state",)) as (assembly, *_):
            self.assertEqual(surface(assembly), {"move", "view_env_state", "get_robot_status", "finish"})

    def test_cli_recipe_and_set(self):
        from evoab.cli import build_parser
        from evoab.config import resolve_settings
        for integration in INTEGRATIONS:
            spec = load_integration(integration).get_integration_spec()
            parser = build_parser(spec)
            argv = ["run", "--benchmark", integration, "--model", "fixture",
                    "--task", "validation-task", "--env-url", "http://fixture.invalid",
                    "--recipe", str(EXAMPLES / "clean.yaml"), "--set", "roles.main.max_turns=7"]
            args = resolve_settings(parser.parse_args(argv), spec, agent_enabled=False)
            self.assertEqual((args.recipe_id, args.tool_style, args.tool_return_mode), ("clean", "compact", "immediate"))
            self.assertEqual(args.max_turns, 7)
            self.assertNotIn("selected_tools", vars(args))
        self.assertFalse({"isaacsim", "mujoco", "torch"} & set(sys.modules))

    def test_published_observations_provide_the_snapshot_tools(self):
        from evoab.tools.observation import ObservationTools
        from evoab.agent.context.prompt import PromptContribution
        hub = SimpleNamespace(capture_observation=lambda: {"observation_id": "fixture"})
        profile = SimpleNamespace(get_tools=ObservationTools(hub).get_tools,
            listeners=(), prompt_contributions=(PromptContribution(system="Fixture observer guidance"),),
            close=lambda: None)
        with patch("evoab.envs.observation.episode.create_observation_profile", return_value=profile):
            with assembled(config(), self.directory, capabilities=("published_observations",)) as (assembly, *_):
                self.assertTrue({spec.name for spec in observation_specs()} <= surface(assembly))
                result = assembly.executor.call("capture_observation", {})
                self.assertTrue(result.output.success)
                self.assertIn("Fixture observer guidance", assembly.build_prompt("Observe").flatten())

    def test_capabilities_and_failed_assembly_cleanup(self):
        with assembled(config(), self.directory, calibrated=False) as (assembly, *_):
            self.assertNotIn("locate", surface(assembly))
        with self.assertRaisesRegex(ValueError, "Fixture rejects binding"):
            with assembled(config(profile="hybrid"), self.directory, binding_error=True):
                pass

    def test_read_only_episode_omits_motion_and_its_prompt(self):
        with assembled(config(), self.directory, read_only=True) as (assembly, *_):
            self.assertFalse({"move", "grasp", "release", "hold"} & surface(assembly))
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
        args = SimpleNamespace(benchmark="libero", task=None)  # images pull: one image for every suite
        apply_target(args)
        self.assertIsNone(args.runtime_profile)
        for name, message in (("custom", "Name the custom benchmark itself"), ("gripper", "Unknown benchmark"),
                              ("no_such_bench", "Unknown benchmark")):
            with self.assertRaisesRegex(ValueError, message):
                resolve_benchmark(name)
        with tempfile.TemporaryDirectory() as config, patch.dict("os.environ", {"EVOAB_CONFIG_DIR": config}):
            (Path(config) / "benchmarks").mkdir()
            (Path(config) / "benchmarks" / "my_bench.toml").write_text("", encoding="utf-8")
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
        """Suites come from task IDs; declared suites order and describe them; flat benchmarks have none."""
        from evoab.apps.workbench.benchmarks import suite_overview
        tasks = [{"task": f"{suite}/t{i}", "max_steps": steps} for suite, steps, count in
                 (("libero_goal", 300, 2), ("libero_spatial", 220, 3), ("custom_extra", None, 1))
                 for i in range(count)]
        rows = suite_overview("libero", tasks)
        self.assertEqual([(r["suite"], r["tasks"]) for r in rows],
                         [("libero_spatial", 3), ("libero_goal", 2), ("custom_extra", 1)])
        self.assertTrue(rows[0]["summary"] and rows[0]["max_steps"] == [220])
        self.assertEqual((rows[2]["summary"], rows[2]["max_steps"]), ("", []))  # undeclared, still listed
        self.assertEqual(suite_overview("calvin", [{"task": "open_drawer"}]), [])
        self.assertEqual(suite_overview("no_such_benchmark", [{"task": "a/b"}])[0]["summary"], "")
        from evoab.envs import load_integration
        for name in ("libero", "libero_pro"):  # every declared suite is one the image recipe admits
            from importlib import import_module
            admitted = import_module(f"evoab.envs.{name}.server")
            admitted = getattr(admitted, "SUITE_BUDGETS", None) or admitted.SUITES
            self.assertEqual({s.name for s in load_integration(name).get_integration_spec().suites}, set(admitted))

    def test_act_combinations(self):
        """tools, code and action combine in one session: one chunk tool, both prompts, never partial chunks."""
        chunk = "emit_eef_actions"
        cases = {("tools",): (False, False, False), ("code",): (False, True, False),
                 ("tools", "code"): (False, True, True), ("tools", "action"): (True, False, False),
                 ("code", "action"): (True, True, False), ("tools", "code", "action"): (True, True, True)}
        for act, (has_chunk, code_prompt, both) in cases.items():
            with self.subTest(act=act), assembled(config(overrides={"roles.main.act": list(act)},
                                                         tool_return_mode="immediate"), self.directory) as (assembly, *_):
                self.assertEqual(chunk in surface(assembly), has_chunk)
                self.assertTrue(BASE_TOOLS <= surface(assembly))
                prompt = assembly.build_prompt("Fixture").flatten()
                self.assertEqual("generated Robot API" in prompt, code_prompt)
                self.assertEqual("You can act in both ways" in prompt, both)
                self.assertEqual("ACTION CHUNKS" in prompt, has_chunk)
                self.assertEqual("Use the structured tools" in prompt, "tools" in act or "code" not in act)
                if has_chunk:
                    rejected = assembly.executor.call(chunk, {"actions": [[0, 0, 0]] * 3, "note": "bad rows"}).output
                    self.assertFalse(rejected.success)
                    self.assertTrue(rejected.extra["no_execution"])
        with self.assertRaisesRegex(ValueError, "require action in act"):
            config(overrides={"roles.main.action": {"horizon": [1, 4]}}).resolve()

    def test_compact_results_keep_every_supported_tool(self):
        observation = patch("evoab.envs.prepared_episode.Episode.observation", return_value={})
        images = patch("evoab.tools.scene.perception.snapshot_images", return_value=[])
        metadata = patch("evoab.tools.scene.perception.snapshot_metadata", return_value={"snapshot_id": "fixture"})
        with observation, images, metadata, \
                assembled(config(profile="clean"), self.directory, calibrated=False) as (assembly, *_):
            self.assertEqual(surface(assembly), {"move", "capture_scene", "view_env_state", "finish"})
            prompt = assembly.build_prompt("Fixture").flatten()
            self.assertIn("Clean result format", prompt)
            self.assertTrue((self.directory / "initial_observation.json").is_file())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if args.snapshot or args.compare:
        with tempfile.TemporaryDirectory() as directory:
            records = snapshots(Path(directory))
        if args.snapshot:
            args.snapshot.write_text(json.dumps(records, indent=2) + "\n")
            print(f"Recorded {len(records)} schema/prompt combinations")
        if args.compare:
            differences = compare(json.loads(args.compare.read_text()), records)
            print("\n".join(differences) or f"Identical across {len(records)} combinations")
            raise SystemExit(1 if differences else 0)
    else:
        unittest.main(argv=["tool_composition"], verbosity=2)


if __name__ == "__main__":
    main()
