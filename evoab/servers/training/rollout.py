"""Execute stages on the prepared RoboDojo binding, including boundary audits."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np

from .curriculum import TrainingProblem
from .evaluation import EvaluationStart, Outcome, stream_seed
from .settings import RLSetting, Sample, Scene, Stage, input_path

if TYPE_CHECKING:
    from gymnasium.spaces import Box


@dataclass(frozen=True)
class StageSignals:
    entry: bool
    success: bool
    failure: bool
    reward: float | None = None


class RoboDojoBinding(Protocol):
    """Stage predicates and simulator operations supplied during preparation."""

    observation_space: "Box"
    action_space: "Box"
    max_episode_steps: int

    def restore(self, scene: Scene, sample: Sample, snapshot: Path | None,
                seed: int) -> tuple[np.ndarray, EvaluationStart]: ...

    def step(self, action: np.ndarray) -> tuple[np.ndarray, bool, bool]: ...

    def signals(self, stage: Stage) -> StageSignals: ...

    def close(self) -> None: ...


class Rollout:
    """A PPO episode starts from one sampled boundary and runs the entire suffix."""

    def __init__(self, binding: RoboDojoBinding, setting: RLSetting, root: Path, check: Callable[[], None]):
        self.binding = binding
        self.stages = setting.stages
        self.scenes = {scene.scene_id: scene for scene in setting.environment.scenes}
        self.root = root
        self.check = check
        self.index = 0
        self.steps = 0

    def _restore(self, sample: Sample, case: EvaluationStart, category: str) -> np.ndarray:
        self.check()
        snapshot = input_path(self.root, sample.reset_ref) if sample.reset_ref else None
        try:
            observation, observed = self.binding.restore(self.scenes[sample.scene_id], sample, snapshot, case.seed)
        except ValueError as error:
            raise TrainingProblem(category, f"Boundary {case!r} could not be restored: {error}") from error
        if observed != case:
            raise TrainingProblem(category, f"RoboDojo did not restore the requested boundary {case!r}")
        return observation

    def _signals(self, stage: Stage) -> StageSignals:
        state = self.binding.signals(stage)
        if state.success and state.failure:
            raise TrainingProblem("stage_design", f"Conflicting success and failure for {stage.stage_name}")
        if state.reward is not None and not isfinite(state.reward):
            raise TrainingProblem("reward_design", f"Non-finite reward for {stage.stage_name}")
        return state

    def audit(self, seed: int, update: Callable[..., None]) -> None:
        """Check declared boundary states with the actual simulator predicates."""
        for index, stage in enumerate(self.stages):
            next_starts = set()
            if index + 1 < len(self.stages):
                next_starts = {(row.scene_id, row.sample_id, row.reset_ref) for row in self.stages[index + 1].start_states}
            for boundary, rows in (("start", stage.start_states), ("terminal", stage.terminal_states)):
                category = f"{boundary}_state_sampling"
                update(phase="checking_samples", auditing_stage=stage.stage_name, auditing_boundary=boundary,
                       audit_samples_total=len(rows), **{f"{boundary}_samples_checked": 0})
                for count, sample in enumerate(rows, 1):
                    key = (sample.scene_id, sample.sample_id, sample.reset_ref)
                    case_seed = stream_seed(seed, f"audit:{stage.stage_name}:{boundary}:{key}") % 2**32
                    case = EvaluationStart(sample.scene_id, sample.sample_id, sample.reset_ref or "", case_seed)
                    self._restore(sample, case, category)
                    signal = self._signals(stage)
                    valid = signal.entry and not signal.success if boundary == "start" else signal.success
                    if not valid or signal.failure:
                        raise TrainingProblem(category, f"{stage.stage_name} has an invalid {boundary} sample {key!r}")
                    if boundary == "terminal" and key in next_starts and not self._signals(self.stages[index + 1]).entry:
                        raise TrainingProblem("stage_design", f"Shared boundary {key!r} fails the next stage entry condition")
                    if count % 50 == 0 or count == len(rows):
                        update(**{f"{boundary}_samples_checked": count})

    def _observation(self, observation: np.ndarray) -> np.ndarray:
        phase = np.zeros(len(self.stages), dtype=np.float32)
        phase[self.index] = 1
        return np.concatenate((np.asarray(observation, dtype=np.float32).reshape(-1), phase))

    def reset(self, index: int, sample: Sample, case: EvaluationStart) -> np.ndarray:
        self.index, self.steps = index, 0
        observation = self._restore(sample, case, "start_state_sampling")
        state = self._signals(self.stages[index])
        if not state.entry or state.success or state.failure:
            raise TrainingProblem("start_state_sampling", f"Restored sample violates the entry condition of {self.stages[index].stage_name}")
        return self._observation(observation)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, Outcome | None]:
        self.check()
        observation, terminated, truncated = self.binding.step(action)
        self.steps += 1
        stage = self.stages[self.index]
        state = self._signals(stage)
        reward = state.reward if state.reward is not None else float(state.success) - float(state.failure)
        outcome: Outcome | None = None
        if state.failure:
            outcome = "failure"
        elif state.success and self.index == len(self.stages) - 1:
            outcome = "success"
        elif terminated:
            outcome = "failure"
        elif truncated or self.steps >= self.binding.max_episode_steps:
            outcome = "timeout"
        elif state.success:
            following = self._signals(self.stages[self.index + 1])
            if not following.entry or following.failure:
                raise TrainingProblem("stage_design", f"{stage.stage_name} success fails the next stage entry condition")
            self.index += 1
        return self._observation(observation), reward, outcome
