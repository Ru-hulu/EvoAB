"""Run the A2R-style train, evaluate and promote cycle on one policy."""

from collections import Counter
from collections.abc import Callable
from dataclasses import asdict
from typing import Protocol

from .evaluation import EvaluationStart, Outcome, score_fixed_starts
from .settings import RLSetting, Sample, SampleBank, Stage


class TrainingProblem(ValueError):
    def __init__(self, category: str, message: str):
        super().__init__(message)
        self.category = category


class Learner(Protocol):
    def train_block(self, start: int, bank: SampleBank) -> dict: ...

    def evaluate(self, start: int, sample: Sample, case: EvaluationStart) -> tuple[EvaluationStart, Outcome, int]: ...


def evaluate_stage(learner: Learner, index: int, stages: tuple[Stage, ...], bank: SampleBank, check: Callable[[], None],
                   update: Callable[..., None]) -> dict:
    actual = []
    scenes: dict[str, Counter] = {}
    stopped_at: Counter = Counter()
    for count, (sample, case) in enumerate(bank.validation, 1):
        check()
        observed, outcome, end = learner.evaluate(index, sample, case)
        actual.append((observed, outcome))
        scenes.setdefault(observed.scene_id, Counter())[outcome] += 1
        if outcome != "success":
            stopped_at[stages[end].stage_name] += 1
        if count % 25 == 0:
            update(validation_completed=count, validation_total=len(bank.validation))
    score = score_fixed_starts((case for _, case in bank.validation), actual)
    return {**asdict(score), "episodes": score.episodes, "success_rate": score.success_rate,
            "by_scene": {name: dict(counts) for name, counts in scenes.items()}, "stopped_at": dict(stopped_at)}


def train_curriculum(setting: RLSetting, banks: dict[str, SampleBank], learner: Learner, *,
                     threshold: float, update: Callable[..., None], check: Callable[[], None]) -> dict:
    stages = setting.stages
    scores = {}
    indices = {stage.stage_name: index for index, stage in enumerate(stages)}
    for round_index, round_ in enumerate(setting.training.rounds, 1):
        name = round_.start_stage
        start = indices[name]
        update(round=round_index, rounds=len(stages), start_stage=name, end_stage=round_.end_stage)
        while True:
            check()
            update(phase="training", evaluation={})
            evidence = learner.train_block(start, banks[name])
            update(phase="evaluating", training=evidence)
            scores = {}
            # Re-evaluate every eligible start with the same current weights. A
            # passing score from an older checkpoint cannot promote this one.
            for index in range(start, len(stages)):
                check()
                stage_name = stages[index].stage_name
                bank = banks[stage_name]
                update(evaluating_stage=stage_name, validation_completed=0, validation_total=len(bank.validation))
                scores[stage_name] = evaluate_stage(learner, index, stages, bank, check, update)
                update(evaluation=scores, evaluating_stage=None, validation_completed=len(bank.validation))
            update(last_evaluation=scores)
            if all(score["success_rate"] >= threshold for score in scores.values()):
                break
    return scores


def diagnose(detail: dict, category: str | None = None) -> dict:
    """Return observed evidence and leave ambiguous causes open."""
    training = detail.get("training", {})
    constant_reward = "min_reward" in training and training["min_reward"] == training.get("max_reward")
    evidence = {
        "stage_design": {"stage": detail.get("start_stage"),
                         "evaluation": detail.get("evaluation") or detail.get("last_evaluation", {})},
        "reward_design": {"training": training, "constant_reward_in_last_block": constant_reward},
        "start_state_sampling": {"audited": detail.get("start_samples_checked", 0)},
        "terminal_state_sampling": {"audited": detail.get("terminal_samples_checked", 0)},
    }
    if detail.get("phase") == "checking_samples":
        boundary = evidence[f"{detail['auditing_boundary']}_state_sampling"]
        boundary.update(stage=detail["auditing_stage"], expected=detail.get("audit_samples_total"))
    if category in evidence:
        evidence[category]["error"] = detail.get("error")
    return {"cause": category or "undetermined", "evidence": evidence}
