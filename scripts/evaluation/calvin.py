"""Screen CALVIN D with FLOWER and replay the ten frozen passes in both Agent modes."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, build_opener

from evoab.config import SessionConfig
from evoab.services.actor.backends.flower.config import CHECKPOINT_ID, CHECKPOINT_SHA256, HORIZON
from evoab.session import assemble_session
from evoab.tools.selection import TOOL_GROUPS

HTTP = build_opener(ProxyHandler({}))
TOOLS = ("view_env_state", "capture_scene", "actor_act", "finish", *TOOL_GROUPS["@jobs"])
DIRECT = ("move", "grasp", "release", "hold")
ACTOR_GUIDANCE = (
    "FLOWER is a language-conditioned CALVIN policy. When delegating the full task, pass the "
    "original task instruction verbatim, select active_groups=['arm'], leave constraints empty, "
    f"and prefer {HORIZON} actions per chunk. Use fresh observations to decide whether to call "
    "the actor, continue, use an available Direct tool, or finish. A successful tool return "
    "or a max_chunks stop only describes that call. Check the observed task progress before "
    "finishing and continue while the task is in progress and budget remains."
)
RESET_FIELDS = ("benchmark_revision", "native_revision", "task_id", "scene", "seed",
                "max_steps", "initial_state_sha256", "renderer")


def read(url):
    with HTTP.open(url, timeout=5) as response:
        return json.load(response)


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def append(path, value):
    with path.open("a") as stream:
        stream.write(json.dumps(value) + "\n")


@contextmanager
def episode(args, case, state, directory, mode):
    directory.mkdir()
    identity = f"{mode}-{directory.name}"
    with (directory / "environment.log").open("w") as log:
        process = subprocess.Popen([
            args.native_python, "-m", "evoab.integrations.calvin.server",
            "--native-root", str(args.benchmark_root / "calvin_env"),
            "--benchmark-root", str(args.benchmark_root), "--scene", "D",
            "--task", case["task_id"], "--seed", str(case["seed"]),
            "--initial-state", str(state), "--max-steps", str(case["max_steps"]),
            "--port", str(args.port), "--run-id", identity,
            "--output-dir", str(directory / "environment"),
            "--egl" if case["renderer"] == "egl" else "--no-egl",
        ], stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 90
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    info = read(f"{args.env_url}/info")
                except (URLError, TimeoutError):
                    time.sleep(.5)
                    continue
                if info["episode_id"] != identity:
                    raise RuntimeError(f"Another episode is listening at {args.env_url}")
                yield info
                return
            raise RuntimeError(f"CALVIN startup failed. See {directory / 'environment.log'}")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def baseline(args, directory, *, switch_probe=False):
    config = SessionConfig(
        integration="calvin", env_url=args.env_url, action_model_url=args.actor_url, no_sam3=True,
        recipe="agent_policy", recipe_overrides={"execution.return_mode": "immediate"},
        integration_options={"action_model_checkpoint_sha256": CHECKPOINT_SHA256, "vla_review": False},
    ).resolve()
    directory.mkdir()
    config.command = "run"
    config._session_dir = str(directory)
    assembly = assemble_session(config)
    session = assembly.integration_session
    episode = session.episode

    def call(tool, arguments):
        before = episode.state.state_version
        result = assembly.executor.call(tool, arguments)
        append(directory / "actions.jsonl", {"tool": tool, "arguments": arguments,
               "state_before": before, "state_after": episode.state.state_version,
               "result": result.output.to_dict()})
        if not result.output.success or episode.state.state_version <= before:
            raise RuntimeError(f"{tool} failed to advance the simulator. See {directory / 'actions.jsonl'}")

    def actor(steps):
        call("actor_act", {"instruction": episode.instruction, "active_groups": ["arm"],
                           "actions_per_chunk": steps, "max_chunks": 1})

    try:
        if switch_probe:
            actor(2)
            call("hold", {"steps": 1})
            actor(2)
        else:
            while not episode.state.ended:
                actor(HORIZON)
        session.finalize(agent_result=None, error=None)
    finally:
        assembly.executor.close()
        if assembly.observation_profile is not None:
            assembly.observation_profile.close()
        session.close()
        assembly.telemetry.close()
        assembly.artifacts.close()


def outcome(args):
    try:
        verdict = read(f"{args.env_url}/outcome")["outcome"]
    except HTTPError as error:
        raise RuntimeError("CALVIN did not publish a finalized native verdict") from error
    if type(verdict.get("task_success")) is not bool:
        raise RuntimeError("CALVIN returned no native task verdict")
    return verdict


def initial_observation(args):
    snapshot = read(f"{args.env_url}/snapshots/latest")
    if snapshot["state_version"] != 0:
        raise RuntimeError("Expected state version zero before motion")
    return {"state": snapshot["state"], "rgb": {
        name: frame["rgb"]["sha256"] for name, frame in snapshot["cameras"].items()
    }}


def screen(args, actor):
    selected = []
    candidates = json.loads(args.candidates.read_text())
    states = args.output / "states"
    states.mkdir()
    for index, candidate in enumerate(candidates):
        if candidate["task_id"] in {case["task_id"] for case in selected}:
            continue
        case_id = f"case-{index:03d}"
        directory = args.output / case_id
        state = states / f"{case_id}.npz"
        shutil.copyfile(args.candidates.parent / candidate["initial_state"], state)
        digest = hashlib.sha256(state.read_bytes()).hexdigest()
        if candidate.get("initial_state_sha256", digest) != digest:
            raise ValueError(f"Candidate reset checksum failed for {candidate['initial_state']}")
        case = {**candidate, "max_steps": args.max_steps, "renderer": args.renderer}
        with episode(args, case, state, directory, "vla_only") as info:
            reset = {key: info["metadata"][key] for key in RESET_FIELDS}
            if reset["initial_state_sha256"] != digest:
                raise RuntimeError("CALVIN loaded a different reset file")
            initial = initial_observation(args)
            baseline(args, directory / "vla_only")
            verdict = outcome(args)
        record = {**reset, "case_id": case_id, "suite": "D", "initial_state": str(state.relative_to(args.output)),
                  "layout": candidate.get("layout"),
                  "initial_observation": initial, "instruction": info["task"], "actor": actor, "outcome": verdict}
        append(args.output / "candidates.jsonl", record)
        if verdict["task_success"]:
            selected.append(record)
            write(args.output / "cases.json", selected)
            print(f"Selected {len(selected)}/{args.target_passes}: {case['task_id']}", flush=True)
            if len(selected) == args.target_passes:
                return 0
    return 1


def replay(args, actor):
    cases = json.loads(args.cases.read_text())
    if len(cases) != 10 or len({case["task_id"] for case in cases}) != 10:
        raise ValueError("Expected ten distinct frozen CALVIN cases")
    if any(case["actor"] != actor or not case["outcome"]["task_success"] for case in cases):
        raise ValueError("Cases must have a native pass from the same actor identity")
    if args.pilot:
        cases = cases[:3]
    passes = {}
    for mode, tools in (("actor_only", TOOLS), ("mixed", TOOLS + DIRECT)):
        passes[mode] = 0
        for case in cases:
            state = args.cases.parent / case["initial_state"]
            if hashlib.sha256(state.read_bytes()).hexdigest() != case["initial_state_sha256"]:
                raise ValueError(f"Frozen reset checksum failed for {state}")
            directory = args.output / f"{mode}-{case['case_id']}"
            with episode(args, case, state, directory, mode) as info:
                reset = {key: info["metadata"][key] for key in RESET_FIELDS}
                initial = initial_observation(args)
                write(directory / "reset_verification.json", {
                    "metadata": reset, "instruction": info["task"], "initial_observation": initial,
                })
                if (info["task"] != case["instruction"]
                        or any(reset[key] != case[key] for key in RESET_FIELDS)
                        or initial != case["initial_observation"]):
                    raise RuntimeError(f"Reset differs from the baseline for {directory.name}")
                run = subprocess.run([
                    sys.executable, "-m", "evoab", "run", "--integration", "calvin",
                    "--recipe", "agent_policy", "--set", "execution.return_mode=background",
                    "--set", f"roles.main.prompt.append={json.dumps(ACTOR_GUIDANCE)}",
                    "--agent", "native", "--model", args.model, "--model-preset",
                    "--env-url", args.env_url, "--run-id", info["episode_id"], "--task", case["task_id"],
                    "--action-model-url", args.actor_url, "--action-model-checkpoint-sha256", CHECKPOINT_SHA256,
                    "--no-vla-review", "--no-sam3", "--max-turns", str(args.max_turns),
                    "--episode-timeout-s", str(args.timeout), "--output-dir", str(directory / "agent"),
                    "--visible-tools", *tools,
                ])
                verdict = outcome(args)
            traces = list((directory / "agent").glob("*/trajectory.jsonl"))
            if len(traces) != 1:
                raise RuntimeError(f"Expected one complete Agent trajectory in {directory}")
            trace = traces[0]
            selection = json.loads((trace.parent / "tool_selection.json").read_text())
            if set(selection["visible"]) != set(tools):
                raise RuntimeError(f"Agent tool visibility differs from {mode} configuration in {directory}")
            if mode == "mixed" and not verdict["task_success"]:
                trace = directory / "failed-episode.jsonl"
                shutil.copyfile(traces[0], trace)
            passes[mode] += int(verdict["task_success"])
            append(args.output / "outcomes.jsonl", {**case, "baseline_outcome": case["outcome"],
                   "mode": mode, "outcome": verdict, "agent_exit_code": run.returncode,
                   "trace": str(trace.relative_to(args.output))})
    write(args.output / "summary.json", {"pilot": args.pilot, "cases_per_mode": len(cases), "passes": passes})
    print(passes, flush=True)
    return int(passes["actor_only"] < (len(cases) if args.pilot else 8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--benchmark-root", required=True, type=Path)
    parser.add_argument("--native-python", required=True)
    parser.add_argument("--actor-url", default="http://127.0.0.1:8601")
    parser.add_argument("--port", type=int, default=18786)
    commands = parser.add_subparsers(dest="mode", required=True)
    screening = commands.add_parser("screen")
    screening.add_argument("--candidates", required=True, type=Path)
    screening.add_argument("--max-steps", default=360, type=int)
    screening.add_argument("--renderer", choices=("egl", "tiny"), default="egl")
    screening.add_argument("--target-passes", type=int, choices=(1, 10), default=10,
                           help="Use one native pass for preflight and ten for formal evaluation")
    paired = commands.add_parser("replay")
    paired.add_argument("--cases", required=True, type=Path)
    paired.add_argument("--model", required=True, help="EvoAB model preset")
    paired.add_argument("--max-turns", default=30, type=int)
    paired.add_argument("--timeout", default=900, type=int)
    paired.add_argument("--pilot", action="store_true",
                        help="Run the first three frozen cases in each Agent mode in a separate output directory")
    args = parser.parse_args()
    args.env_url = f"http://127.0.0.1:{args.port}"
    args.output = args.output.resolve()
    actor = read(f"{args.actor_url}/info")
    if actor["model"] != CHECKPOINT_ID or actor["checkpoint_sha256"] != CHECKPOINT_SHA256:
        parser.error("Load the published FLOWER CALVIN D checkpoint")
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "evaluation.json", {**{key: str(value) if isinstance(value, Path) else value
          for key, value in vars(args).items()}, "actor": actor, "reviewer_enabled": False,
          **({"actor_guidance": ACTOR_GUIDANCE} if args.mode == "replay" else {})})
    return screen(args, actor) if args.mode == "screen" else replay(args, actor)


if __name__ == "__main__":
    raise SystemExit(main())
