"""Process entry point for RL_SOP. The agent LOOP reads the run's progress."""

import argparse
import hashlib
import importlib.util
import signal
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

from pydantic import ValidationError

from evoab.records.artifacts.run import write_json_atomic

from .curriculum import TrainingProblem, diagnose, train_curriculum
from .settings import input_path, load_setting, split_banks


TRAINING_SECONDS = 5 * 60 * 60
BLOCK_SECONDS = 30 * 60
DEFAULT_THRESHOLD = 0.95


class Budget:
    def __init__(self, deadline: float):
        self.deadline = self.limit = deadline

    def check(self) -> None:
        if time.monotonic() >= self.limit:
            limit = "Five-hour training budget" if self.limit == self.deadline else "Thirty-minute training block"
            raise TimeoutError(f"{limit} exhausted")

    def arm(self) -> None:
        self.check()
        # The default SIGALRM action also stops a native simulator stuck in C++.
        signal.setitimer(signal.ITIMER_REAL, max(self.limit - time.monotonic(), 1e-6))

    @contextmanager
    def train_block(self):
        self.limit = min(self.deadline, time.monotonic() + BLOCK_SECONDS)
        self.arm()
        try:
            yield
            self.check()
        finally:
            self.limit = self.deadline
            remaining = max(0.0, self.deadline - time.monotonic())
            signal.setitimer(signal.ITIMER_REAL, remaining)


def _load_binding(path: Path, source: bytes, setting):
    name = "evoab_prepared_robodojo_adapter"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Could not load the prepared RoboDojo adapter {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    sys.path.insert(0, str(path.parent))
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module.make_environment(setting)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(directory: Path, source_dir: Path, deadline: float, threshold: float, seed: int, device: str) -> int:
    progress_path = directory / "progress.json"
    detail = {"status": "running", "phase": "loading", "stop_success_rate": threshold}

    def update(**changes):
        detail.update(changes)
        write_json_atomic(progress_path, detail, allow_nan=False, trailing_newline=True)

    budget = Budget(deadline)
    try:
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        budget.arm()
        update()
        setting_path = directory / "RLSetting.json"
        setting = load_setting(setting_path, source_dir=source_dir)
        banks = split_banks(setting, seed)
        from .ppo import PPOLearner
        from .rollout import Rollout

        adapter = input_path(source_dir, setting.training.adapter)
        adapter_source = adapter.read_bytes()
        adapter_sha = hashlib.sha256(adapter_source).hexdigest()
        binding = _load_binding(adapter, adapter_source, setting)
        try:
            if binding.max_episode_steps < 1:
                raise ValueError("The RoboDojo adapter must declare a positive max_episode_steps")
            max_steps = binding.max_episode_steps
            rollout = Rollout(binding, setting, source_dir, budget.check)
            rollout.audit(seed, update)
            learner = PPOLearner(rollout, seed=seed, device=device, train_budget=budget.train_block, update=update)
            scores = train_curriculum(setting, banks, learner, threshold=threshold, update=update, check=budget.check)
            budget.check()
            weights = directory / "policy.zip"
            learner.save(weights)
            policy_format = learner.policy_format()
        finally:
            binding.close()

        budget.check()
        first_stage = setting.stages[0]
        training_rows = banks[first_stage.stage_name].training
        example = next(iter(training_rows.values()))[0]
        initial_state = {"entry_stage": first_stage.stage_name, "condition": first_stage.entry_condition,
                         "example": example.model_dump(mode="json"), "state_format": setting.state_format.model_dump(mode="json")}
        policy_id = f"{setting.task}_{setting.subtask}"
        description = directory / f"{policy_id}.json"
        manifest = {
            "schema_version": 1, "status": "ready", "policy_id": policy_id, "task": setting.task, "subtask": setting.subtask,
            "weights": {"path": str(weights), "format": policy_format["format"], "sha256": _sha256(weights)},
            "training": {"training_id": directory.name, "rl_setting_path": str(setting_path),
                         "rl_setting_sha256": _sha256(setting_path), "adapter_path": str(adapter), "adapter_sha256": adapter_sha},
            "environment": setting.environment.model_dump(mode="json", exclude={"scenes", "sampling"}),
            "actor_io": policy_format, "initial_state": initial_state,
            "execution": {"max_native_steps": max_steps, "success_condition": setting.stages[-1].success_condition},
            "evaluation": {
                "min_success_rate_per_stage": threshold,
                "validation_scene_ids": sorted({case.scene_id for _, case in banks[first_stage.stage_name].validation}),
                "stages": scores, "end_to_end": scores[first_stage.stage_name],
            },
        }
        write_json_atomic(description, manifest, allow_nan=False, trailing_newline=True)
        budget.check()
        update(status="succeeded", phase="complete", model_weights_path=str(weights),
               initial_state=initial_state, model_description_path=str(description))
        return 0
    except TimeoutError as error:
        detail.update(status="timed_out", error=str(error))
        update(diagnosis=diagnose(detail))
        return 1
    except Exception as error:
        traceback.print_exc()
        message = str(error).splitlines()[0] if str(error) else type(error).__name__
        if isinstance(error, ValidationError):
            issues = error.errors(include_input=False, include_url=False)
            message = "; ".join(f"{'/'.join(map(str, item['loc'])) or 'RLSetting'} — {item['msg']}" for item in issues[:3])
        detail.update(status="failed", error=message)
        cause = error.category if isinstance(error, TrainingProblem) else None
        update(diagnosis=diagnose(detail, cause))
        return 1
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=float, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    return run(args.directory, args.source_dir, args.deadline, args.threshold, args.seed, args.device)


if __name__ == "__main__":
    raise SystemExit(main())
