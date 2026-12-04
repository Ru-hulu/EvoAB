"""Validated RLSetting input and reproducible scene-disjoint sample banks."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from random import Random
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from .evaluation import EvaluationStart, stream_seed


class SettingModel(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)


class Scene(SettingModel):
    scene_id: str = Field(min_length=1)
    object_poses: dict[str, tuple[FiniteFloat, ...]]


class Sample(SettingModel):
    sample_id: int
    scene_id: str = Field(min_length=1)
    left_arm: tuple[FiniteFloat, ...]
    right_arm: tuple[FiniteFloat, ...]
    reset_ref: str | None = None


class Stage(SettingModel):
    stage_name: str = Field(min_length=1)
    entry_condition: str = Field(min_length=1)
    success_condition: str = Field(min_length=1)
    failure_condition: str = Field(min_length=1)
    reward_rule: str = Field(min_length=1)
    start_states: tuple[Sample, ...]
    terminal_states: tuple[Sample, ...]


class SampleCounts(SettingModel):
    start_states: int = Field(ge=50)
    terminal_states: int = Field(ge=50)


class Sampling(SettingModel):
    scene_count: int = Field(ge=20)
    per_scene_per_stage: SampleCounts


class Environment(SettingModel):
    benchmark: Literal["robodojo"]
    task_scene: str = Field(min_length=1)
    scenes: tuple[Scene, ...]
    sampling: Sampling


class StateFormat(SettingModel):
    source: str | None = None
    arm_columns: tuple[str, ...] = Field(min_length=1)
    object_pose_columns: tuple[str, ...] = Field(min_length=1)
    coordinate_frame: str = Field(min_length=1)


class Round(SettingModel):
    start_stage: str
    end_stage: str


class Curriculum(SettingModel):
    rounds: tuple[Round, ...]
    adapter: str = Field(min_length=1)


class RLSetting(SettingModel):
    task: str = Field(min_length=1)
    subtask: str = Field(min_length=1)
    status: Literal["ready"]
    environment: Environment
    state_format: StateFormat
    stages: tuple[Stage, ...] = Field(min_length=1)
    training: Curriculum

    @model_validator(mode="after")
    def check_banks(self):
        if self.state_format.source == "synthetic_example":
            raise ValueError("Training requires recorded RoboDojo samples")
        if any(c in self.task + self.subtask for c in "/\\\0"):
            raise ValueError("Task and subtask must be filename components")
        stage_names = tuple(stage.stage_name for stage in self.stages)
        if len(set(stage_names)) != len(stage_names):
            raise ValueError("Stage names must be unique")
        rounds = tuple((item.start_stage, item.end_stage) for item in self.training.rounds)
        if rounds != tuple((name, stage_names[-1]) for name in reversed(stage_names)):
            raise ValueError("Curriculum rounds must start at each stage in reverse order and end at the final stage")

        scene_ids = {scene.scene_id for scene in self.environment.scenes}
        counts = self.environment.sampling
        if len(scene_ids) != len(self.environment.scenes) or len(scene_ids) < counts.scene_count:
            raise ValueError("Scene identifiers must be unique and meet the declared layout count")
        if len({tuple(sorted(scene.object_poses.items())) for scene in self.environment.scenes}) != len(scene_ids):
            raise ValueError("Scene object layouts must be distinct")
        for scene in self.environment.scenes:
            if any(len(pose) != len(self.state_format.object_pose_columns) for pose in scene.object_poses.values()):
                raise ValueError(f"Object pose columns do not match the layout {scene.scene_id}")
        width = len(self.state_format.arm_columns)
        for stage in self.stages:
            for kind in ("start_states", "terminal_states"):
                rows = getattr(stage, kind)
                per_scene = Counter(row.scene_id for row in rows)
                minimum = getattr(counts.per_scene_per_stage, kind)
                if set(per_scene) != scene_ids or min(per_scene.values()) < minimum:
                    raise ValueError(f"{stage.stage_name} {kind} must meet the sample count in every declared scene")
                if len({(row.scene_id, row.sample_id) for row in rows}) != len(rows):
                    raise ValueError(f"{stage.stage_name} {kind} contains duplicate sample identifiers")
                if any(len(row.left_arm) != width or len(row.right_arm) != width for row in rows):
                    raise ValueError(f"{stage.stage_name} {kind} does not match the declared arm columns")
            if any(not sample.reset_ref for sample in stage.start_states):
                raise ValueError(f"{stage.stage_name} start_states require restorable snapshots")
        return self


def input_path(root: Path, reference: str) -> Path:
    path = (root / reference).resolve()
    if Path(reference).is_absolute() or not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Reference must name a file under the RLSetting directory: {reference!r}")
    return path


def load_setting(path: Path, *, source_dir: Path | None = None) -> RLSetting:
    path = path.resolve(strict=True)
    root = source_dir or path.parent
    setting = RLSetting.model_validate_json(path.read_bytes())
    if input_path(root, setting.training.adapter).suffix != ".py":
        raise ValueError("training.adapter must reference a Python file")
    references = {row.reset_ref for stage in setting.stages for row in (*stage.start_states, *stage.terminal_states)}
    for ref in sorted(ref for ref in references if ref is not None):
        input_path(root, ref)
    return setting


@dataclass(frozen=True)
class SampleBank:
    training: dict[str, tuple[Sample, ...]]
    validation: tuple[tuple[Sample, EvaluationStart], ...]


def split_banks(setting: RLSetting, seed: int) -> dict[str, SampleBank]:
    scene_ids = sorted(scene.scene_id for scene in setting.environment.scenes)
    Random(stream_seed(seed, "validation-scenes")).shuffle(scene_ids)
    validation_scenes = set(scene_ids[:len(scene_ids) // 5])
    banks = {}
    for stage in setting.stages:
        training: dict[str, list[Sample]] = {}
        validation = []
        for row in sorted(stage.start_states, key=lambda item: (item.scene_id, item.sample_id)):
            if row.scene_id in validation_scenes:
                case_seed = stream_seed(seed, f"validation:{stage.stage_name}:{row.scene_id}:{row.sample_id}") % 2**32
                validation.append((row, EvaluationStart(row.scene_id, row.sample_id, row.reset_ref or "", case_seed)))
            else:
                training.setdefault(row.scene_id, []).append(row)
        banks[stage.stage_name] = SampleBank({name: tuple(rows) for name, rows in training.items()}, tuple(validation))
    return banks
