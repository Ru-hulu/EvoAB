"""Managed benchmarks exposed by the CLI and Studio."""

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class BenchmarkInfo:
    integration: str
    title: str
    simulator: str
    embodiment: str
    setup: str  # "container" | "custom"
    description: str
    profiles: tuple[str, ...] = field(default_factory=tuple)
    requirements: str = ""
    task_selector: Literal["task", "suite/task", "profile"] | None = None


REGISTRY: tuple[BenchmarkInfo, ...] = (
    BenchmarkInfo("libero", "LIBERO", "MuJoCo (robosuite 1.4)", "Franka Panda",
                  "container", "Original LIBERO task suites and official initial states",
                  requirements="Public AllenAI LIBERO image; NVIDIA GPU", task_selector="suite/task"),
    BenchmarkInfo("libero_pro", "LIBERO-PRO", "MuJoCo (robosuite)", "Franka Panda",
                  "container", "LIBERO suites under instruction and position perturbations",
                  requirements="Public AllenAI LIBERO-PRO image; NVIDIA GPU", task_selector="suite/task"),
    BenchmarkInfo("calvin", "CALVIN", "PyBullet", "Franka Panda",
                  "container", "Single-task CALVIN episodes",
                  requirements="Public AllenAI CALVIN image; NVIDIA GPU", task_selector="task"),
    BenchmarkInfo("custom", "Custom benchmark", "—", "—", "custom",
                  "User-defined Gym-style benchmark in the user's Docker image", task_selector="profile"),
)
