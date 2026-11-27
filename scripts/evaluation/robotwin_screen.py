"""Screen distinct RoboTwin tasks through the EvoAB actor without an Agent."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def get_json(url):
    with HTTP.open(url, timeout=5) as reply:
        return json.load(reply)


def wait_for_episode(url, process, episode_id):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline and process.poll() is None:
        try:
            info = get_json(f"{url}/info")
        except (urllib.error.URLError, TimeoutError):
            time.sleep(1)
            continue
        if info["episode_id"] != episode_id:
            raise RuntimeError(f"Another episode is already listening at {url}")
        return info
    return None


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-root", required=True, type=Path)
    parser.add_argument("--native-python", required=True, type=Path)
    parser.add_argument("--native-pythonpath", required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", action="store_true", help="Continue using an existing screening directory")
    parser.add_argument("--port", type=int, default=18783)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args()

    actor_url = "http://127.0.0.1:8601"
    actor = get_json(f"{actor_url}/info")
    if actor["checkpoint_sha256"] != args.checkpoint_sha256:
        parser.error("Actor service loaded a different checkpoint")
    args.output = args.output.resolve()
    if args.resume:
        if not all((args.output / name).is_file() for name in ("candidates.jsonl", "cases.jsonl")):
            parser.error("--resume requires an existing screening directory with both manifests")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
    native_env = dict(env, PYTHONPATH=args.native_pythonpath)
    env_url = f"http://127.0.0.1:{args.port}"
    catalog = args.native_root / "description" / "task_instruction"
    tasks = sorted(path.stem for path in catalog.glob("*.json")
                   if (args.native_root / "envs" / f"{path.stem}.py").is_file())
    if len(tasks) < args.count:
        parser.error("Native checkout does not contain enough tasks")
    kept_tasks, attempted = set(), set()
    if args.resume:
        for line in (args.output / "cases.jsonl").read_text().splitlines():
            row = json.loads(line)
            if (row["checkpoint_sha256"] != args.checkpoint_sha256 or row["task_success"] is not True
                    or row["task_id"] in kept_tasks):
                parser.error("Saved cases do not match the requested checkpoint or contain duplicates")
            kept_tasks.add(row["task_id"])
        for line in (args.output / "candidates.jsonl").read_text().splitlines():
            row = json.loads(line)
            attempted.add((row["task_id"], row["seed"]))
    selected = len(kept_tasks)
    mode = "a" if args.resume else "x"
    with (args.output / "candidates.jsonl").open(mode) as candidates, (args.output / "cases.jsonl").open(mode) as cases:
        for task in tasks:
            if selected >= args.count:
                break
            if task in kept_tasks:
                continue
            for seed in args.seeds:
                if (task, seed) in attempted:
                    continue
                case_id = f"{task}-seed-{seed}"
                case_dir = args.output / case_id
                attempt = 1
                while case_dir.exists():
                    attempt += 1
                    case_dir = args.output / f"{case_id}-attempt-{attempt}"
                case_dir.mkdir()
                native_log = case_dir / "environment.log"
                print(f"Screening {case_id}", flush=True)
                with native_log.open("w") as log:
                    process = subprocess.Popen([
                        str(args.native_python), "-m", "evoab.integrations.robotwin.server",
                        "--native-root", str(args.native_root), "--task", task, "--seed", str(seed),
                        "--task-config", "demo_clean", "--run-id", case_id, "--port", str(args.port),
                        "--output-dir", str(case_dir / "environment"),
                    ], cwd=ROOT, env=native_env, stdout=log, stderr=subprocess.STDOUT)
                try:
                    info = wait_for_episode(env_url, process, case_id)
                    if info is None:
                        log_text = native_log.read_text()
                        if f"Seed {seed} rejected by upstream expert check" in log_text:
                            status = "expert_seed_rejected"
                        elif "envs.utils.create_actor.UnStableError:" in log_text:
                            status = "unstable_initial_layout"
                        else:
                            raise RuntimeError(f"Environment startup failed; see {native_log}")
                        record = {"task_id": task, "task_config": "demo_clean", "seed": seed, "status": status,
                                  "environment_log": str(native_log.relative_to(args.output))}
                        print(f"Excluded {case_id}: {status}", flush=True)
                    else:
                        snapshot = get_json(f"{env_url}/snapshots/latest")
                        if snapshot["state_version"] != 0:
                            raise RuntimeError("Expected a fresh initial snapshot")
                        initial = case_dir / "initial_snapshot.json"
                        initial.write_text(json.dumps(snapshot, indent=2) + "\n")
                        subprocess.run([
                            sys.executable, str(ROOT / "scripts/evaluation/robotwin_hybrid_probe.py"),
                            "--env-url", env_url, "--actor-url", actor_url, "--baseline",
                            "--checkpoint-sha256", args.checkpoint_sha256, "--output", str(case_dir / "vla_only"),
                        ], cwd=ROOT, env=env, check=True)
                        result_path = case_dir / "vla_only" / "probe_result.json"
                        result = json.loads(result_path.read_text())
                        record = {
                            "case_id": case_id, "task_id": task, "task_config": "demo_clean", "seed": seed,
                            "instruction": info["task"], "native_revision": info["metadata"]["native_revision"],
                            "checkpoint_id": actor["model"], "checkpoint_sha256": actor["checkpoint_sha256"],
                            "initial_snapshot": str(initial.relative_to(args.output)),
                            "initial_snapshot_sha256": hashlib.sha256(initial.read_bytes()).hexdigest(),
                            "result": str(result_path.relative_to(args.output)),
                            "task_success": result["outcome"]["metadata"]["task_success"],
                            "native_steps": result["outcome"]["metadata"]["native_steps"],
                        }
                finally:
                    stop(process)
                candidates.write(json.dumps(record) + "\n")
                candidates.flush()
                if record.get("task_success") is True:
                    selected += 1
                    cases.write(json.dumps(record) + "\n")
                    cases.flush()
                    print(f"Selected {selected}/{args.count}: {case_id}", flush=True)
                    break
            if selected == args.count:
                break
    print(f"ROBOTWIN_SCREEN_DONE {selected}/{args.count} {args.output}", flush=True)
    return int(selected != args.count)


if __name__ == "__main__":
    raise SystemExit(main())
