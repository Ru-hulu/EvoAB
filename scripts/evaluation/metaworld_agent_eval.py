"""Run paired MetaWorld Agent evaluations using the frozen VLA-only manifest."""
import argparse
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

from evoab.tools.selection import TOOL_GROUPS

from metaworld_screen import HTTP, ROOT, get_json, stop, wait_for_episode

OBSERVATION_TOOLS = ["view_env_state", "capture_scene", "locate", "actor_act", "finish", *TOOL_GROUPS["@jobs"]]
DIRECT_TOOLS = ["move", "grasp", "release", "hold"]
ACTOR_GUIDANCE = (
    "MetaWorld Evo1 is a whole-task policy. When delegating the whole task, pass the original task "
    "instruction verbatim, select active_groups=['arm'], and use 15 actions per chunk. Prefer several "
    "chunks for a complete skill. Leave constraints empty. Use fresh observations to decide whether "
    "to continue actor control, apply an available Direct tool, or finish. A successful tool return "
    "and a max_chunks stop do not establish task completion. Continue while the task is in progress "
    "and budget remains."
)


def verify_reset(frozen, actual, read_frozen, read_actual):
    if actual["state_version"] != 0 or actual["state"] != frozen["state"]:
        raise RuntimeError("Reset state does not match the frozen state")
    if actual["cameras"].keys() != frozen["cameras"].keys():
        raise RuntimeError("Reset camera set differs from the frozen state")
    checks = {}
    for name, reference in frozen["cameras"].items():
        frame = actual["cameras"][name]
        for key in ("image_size", "intrinsic_K", "T_world_from_optical"):
            if frame[key] != reference[key]:
                raise RuntimeError(f"Reset camera calibration changed: {name}")
        old_hash, new_hash = reference["rgb"]["sha256"], frame["rgb"]["sha256"]
        if old_hash == new_hash:
            checks[name] = {"exact": True, "sha256": new_hash}
            continue
        with Image.open(BytesIO(read_frozen(reference["rgb"]))) as image:
            expected = np.array(image.convert("RGB"), dtype=np.int16)
        with Image.open(BytesIO(read_actual(frame["rgb"]))) as image:
            current = np.array(image.convert("RGB"), dtype=np.int16)
        if expected.shape != current.shape:
            raise RuntimeError(f"Reset image shape changed: {name}")
        delta = np.abs(current - expected)
        changed_pixels = int(np.count_nonzero(np.any(delta, axis=2)))
        max_error = int(delta.max())
        if max_error > 1 or changed_pixels > expected.shape[0] * expected.shape[1] * .001:
            raise RuntimeError(f"Reset image differs beyond render rounding: {name}, "
                               f"max error {max_error}, changed pixels {changed_pixels}")
        checks[name] = {"exact": False, "sha256": new_hash, "frozen_sha256": old_hash,
                        "max_channel_error": max_error, "changed_pixels": changed_pixels}
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", required=True, type=Path)
    parser.add_argument("--native-python", required=True, type=Path)
    parser.add_argument("--native-pythonpath", required=True)
    parser.add_argument("--model", required=True, help="EvoAB model preset")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Run both conditions for the first frozen case only")
    parser.add_argument("--guided", action="store_true", help="Use common MetaWorld actor guidance in both modes")
    parser.add_argument("--max-turns", default=30, type=int)
    parser.add_argument("--timeout", default=900, type=int)
    args = parser.parse_args()

    cases_file = args.screen.resolve() / "cases.jsonl"
    cases = [json.loads(line) for line in cases_file.read_text().splitlines()]
    if len(cases) != 10 or len({case["task_id"] for case in cases}) != 10:
        parser.error("Expected ten distinct frozen tasks")
    actor_url, env_url = "http://127.0.0.1:8602", "http://127.0.0.1:18786"
    actor = get_json(f"{actor_url}/info")
    for case in cases:
        if (case["task_success"] is not True or case["checkpoint_id"] != actor["model"]
                or case["checkpoint_sha256"] != actor["checkpoint_sha256"]):
            parser.error("Frozen cases do not match the loaded actor")

    output = args.output.resolve()
    evaluation = {
        "agent": "native", "model_preset": args.model, "reviewer_enabled": False,
        "max_turns": args.max_turns, "episode_timeout_s": args.timeout,
        "cases": str(cases_file), "cases_sha256": hashlib.sha256(cases_file.read_bytes()).hexdigest(),
        "actor": actor, "smoke": args.smoke,
    }
    if args.guided:
        evaluation.update(actor_guidance=ACTOR_GUIDANCE)
    outcomes_path = output / "outcomes.jsonl"
    completed = {}
    if args.resume:
        if json.loads((output / "evaluation.json").read_text()) != evaluation:
            parser.error("Resume settings differ from the original evaluation")
        for line in outcomes_path.read_text().splitlines():
            row = json.loads(line)
            key = (row["mode"], row["case_id"])
            if key in completed:
                parser.error("Duplicate completed cases in outcomes.jsonl")
            completed[key] = row["task_success"]
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / "evaluation.json").write_text(json.dumps(evaluation, indent=2) + "\n")
    env = dict(os.environ, PYTHONPATH=str(ROOT), NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
    native_env = dict(env, PYTHONPATH=args.native_pythonpath, MUJOCO_GL="egl")
    modes = {"actor_only": OBSERVATION_TOOLS, "mixed": OBSERVATION_TOOLS + DIRECT_TOOLS}
    counts = {mode: sum(success is True for (saved_mode, _), success in completed.items()
                        if saved_mode == mode) for mode in modes}
    chosen = cases[:1] if args.smoke else cases
    with outcomes_path.open("a" if args.resume else "x") as results:
        def record(mode, case, result_file):
            result = json.loads(result_file.read_text())
            success = result.get("task_success")
            if not isinstance(success, bool):
                raise RuntimeError(f"No native verdict; see {result_file}")
            error = result.get("error")
            if success is False and (result.get("failure_category") == "agent_error" or error):
                raise RuntimeError(f"Agent execution error before native success; see {result_file}")
            row = {**case, "vla_only_result": case["result"], "mode": mode,
                   "task_success": success, "result": str(result_file.relative_to(output)),
                   "agent_error": error}
            results.write(json.dumps(row) + "\n")
            results.flush()
            counts[mode] += int(success)

        for mode, tools in modes.items():
            for case in chosen:
                episode_id = f"{mode}-{case['case_id']}"
                if (mode, case["case_id"]) in completed:
                    continue
                directory = output / episode_id
                cached = sorted(output.glob(f"{episode_id}/agent/*/result.json"))
                cached.extend(sorted(output.glob(f"{episode_id}-attempt-*/agent/*/result.json")))
                recovered = None
                if args.resume:
                    for result_file in cached:
                        native = result_file.with_name("native_outcome.json")
                        if (native.is_file() and json.loads(native.read_text()).get("task_success") is True
                                and json.loads(result_file.read_text()).get("task_success") is True):
                            recovered = result_file
                            break
                if recovered is not None:
                    record(mode, case, recovered)
                    print(f"Recovered native pass: {episode_id}", flush=True)
                    continue
                attempt = 1
                while directory.exists():
                    attempt += 1
                    directory = output / f"{episode_id}-attempt-{attempt}"
                directory.mkdir()
                print(f"Running {episode_id}", flush=True)
                log_path = directory / "environment.log"
                with log_path.open("w") as log:
                    process = subprocess.Popen([
                        str(args.native_python), "-m", "evoab.integrations.metaworld.server",
                        "--task", case["task_id"], "--seed", str(case["seed"]),
                        "--evo1-variant", str(case["variant"]), "--instruction", case["instruction"],
                        "--max-steps", str(case["max_steps"]),
                        "--run-id", episode_id, "--output-dir", str(directory / "environment"),
                    ], cwd=ROOT, env=native_env, stdout=log, stderr=subprocess.STDOUT)
                try:
                    info = wait_for_episode(env_url, process, episode_id)
                    if info is None:
                        raise RuntimeError(f"Environment failed to start; see {log_path}")
                    metadata = info["metadata"]
                    if (info["task"] != case["instruction"] or metadata["metaworld_version"] != case["metaworld_version"]
                            or metadata["variant"] != case["variant"] or metadata["seed"] != case["seed"]
                            or metadata["max_steps"] != case["max_steps"]):
                        raise RuntimeError("Native episode differs from the frozen case")
                    frozen_path = cases_file.parent / case["initial_snapshot"]
                    frozen = frozen_path.read_bytes()
                    if hashlib.sha256(frozen).hexdigest() != case["initial_snapshot_sha256"]:
                        raise RuntimeError("Frozen snapshot checksum failed")
                    def read_frozen(reference):
                        return (frozen_path.parent / "environment" / "artifacts" / "images"
                                / f'{reference["sha256"]}.png').read_bytes()

                    def read_actual(reference):
                        with HTTP.open(f'{env_url}/artifacts/{reference["artifact_id"]}', timeout=5) as response:
                            return response.read()

                    actual = get_json(f"{env_url}/snapshots/latest")
                    checks = verify_reset(json.loads(frozen), actual, read_frozen, read_actual)
                    (directory / "reset_verification.json").write_text(json.dumps(checks, indent=2) + "\n")
                    command = [
                        sys.executable, "-m", "evoab", "run", "--integration", "metaworld",
                        "--recipe", "agent_policy", "--set", "execution.return_mode=background",
                        "--agent", "native", "--model", args.model, "--model-preset",
                        "--env-url", env_url, "--run-id", episode_id, "--task", case["task_id"],
                        "--action-model-url", actor_url, "--action-model-checkpoint-sha256",
                        case["checkpoint_sha256"], "--no-vla-review", "--no-sam3",
                        "--max-turns", str(args.max_turns), "--episode-timeout-s", str(args.timeout),
                        "--output-dir", str(directory / "agent"), "--visible-tools", *tools,
                    ]
                    if args.guided:
                        command.extend(["--set", f"roles.main.prompt.append={json.dumps(ACTOR_GUIDANCE)}"])
                    run = subprocess.run(command, cwd=ROOT, env=env)
                    records = list((directory / "agent").glob("**/result.json"))
                    if len(records) != 1:
                        raise RuntimeError(f"Expected one Agent result for {episode_id} (exit {run.returncode})")
                    record(mode, case, records[0])
                finally:
                    stop(process)
    print(f"METAWORLD_AGENT_EVAL_DONE {counts} / {len(chosen)} {output}", flush=True)


if __name__ == "__main__":
    main()
