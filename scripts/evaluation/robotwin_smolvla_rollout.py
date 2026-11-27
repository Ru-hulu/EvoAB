"""Run one native RoboTwin episode with SmolVLA in a separate interpreter."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evoab.services.actor.backends.smolvla import worker
from evoab.services.actor.backends.smolvla.worker import read_array, write_array

CAMERAS = dict(zip(("cam_high", "cam_left_wrist", "cam_right_wrist"),
                   ("head_camera", "left_camera", "right_camera"), strict=True))


def rollout(args, process, trace_dir):
    root = args.native_root.resolve(strict=True)
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    os.chdir(root)
    sys.path.insert(0, str(root))
    from scripts import eval_policy_xpolicylab as native

    config, embodiment = native.load_task_args({
        "task_name": args.task, "task_config": "demo_clean",
        "policy_name": "smolvla", "ckpt_setting": "robotwin",
    })
    config.update(eval_mode=True, render_freq=0, save_data=False, eval_video_save_dir=None)
    config["data_type"] = {"rgb": True, "depth": False, "endpose": True, "qpos": True}
    instruction_type = native.resolve_eval_instruction({}, config)
    env = native.class_decorator(args.task)
    env.setup_demo(now_ep_num=0, seed=args.seed, is_test=True, **config)
    try:
        expert = env.play_once()
        if not (env.plan_success and env.check_success()):
            raise RuntimeError(f"Native expert rejected seed {args.seed}")
    finally:
        env.close_env()

    env.setup_demo(now_ep_num=0, seed=args.seed, is_test=True, **config)
    try:
        instruction = native.build_instruction(config, expert, instruction_type, 50, args.seed)
        env.set_instruction(instruction)
        observation = env.get_obs()
        initial_qpos = observation["joint_action"]["vector"].tolist()
        while not env.eval_success and env.take_action_cnt < env.step_lim:
            process.stdin.write((json.dumps(instruction) + "\n").encode())
            state = observation["joint_action"]["vector"].copy()
            frames = {camera: observation["observation"][camera]["rgb"].copy() for camera in CAMERAS.values()}
            write_array(process.stdin, state)
            for frame in frames.values():
                write_array(process.stdin, frame)
            process.stdin.flush()
            actions = read_array(process.stdout)
            if actions.shape != (50, 14) or not np.isfinite(actions).all():
                raise ValueError(f"Invalid action chunk: {actions.shape}")
            before = int(env.take_action_cnt)
            submitted = []
            for action in actions[:args.execute_horizon]:
                submitted.append(action.copy())
                env.take_action(action, action_type="qpos")
                if env.eval_success or env.take_action_cnt >= env.step_lim:
                    break
            if trace_dir is not None:
                np.savez_compressed(
                    trace_dir / f"step-{before:04d}.npz",
                    state=state, predicted_actions=actions, submitted_actions=np.asarray(submitted),
                    state_version_before=before, state_version_after=int(env.take_action_cnt), **frames,
                )
            print(f"native_actions={env.take_action_cnt}/{env.step_lim}", flush=True)
            if not env.eval_success and env.take_action_cnt < env.step_lim:
                observation = env.get_obs()
        return {"task": args.task, "task_config": "demo_clean", "seed": args.seed,
                "native_revision": revision, "embodiment": embodiment, "instruction": instruction,
                "initial_qpos": initial_qpos, "task_success": bool(env.eval_success),
                "native_actions": int(env.take_action_cnt), "execute_horizon": args.execute_horizon}
    finally:
        env.close_env()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--native-root", type=Path)
    parser.add_argument("--policy-python", type=Path)
    parser.add_argument("--task", default="beat_block_hammer")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--execute-horizon", type=int, choices=range(1, 51), default=50, metavar="{1..50}")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--trace-dir", type=Path, help="Archive one observation and action record per chunk")
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve(strict=True)
    if not (args.native_root and args.policy_python and args.output):
        parser.error("--native-root, --policy-python and --output are required")
    script, output = Path(worker.__file__).resolve(), args.output.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    with (checkpoint / "model.safetensors").open("rb") as weights:
        digest = hashlib.sha256()
        for block in iter(lambda: weights.read(1024 * 1024), b""):
            digest.update(block)
    trace_dir = args.trace_dir.resolve() if args.trace_dir else None
    if trace_dir is not None:
        trace_dir.mkdir(parents=True, exist_ok=False)
    worker_env = dict(os.environ)
    worker_env.pop("PYTHONPATH", None)
    with subprocess.Popen([str(args.policy_python.resolve()), str(script), str(checkpoint)],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=worker_env) as process:
        try:
            result = rollout(args, process, trace_dir)
        finally:
            process.stdin.close()
            process.terminate()
    result["checkpoint_sha256"] = digest.hexdigest()
    with output.open("x") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
