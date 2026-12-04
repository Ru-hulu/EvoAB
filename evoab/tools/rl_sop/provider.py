"""Model-visible submission only. LOOP owns progress and terminal delivery."""

import sys
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from evoab.servers.training.jobs import start_training
from evoab.servers.training.worker import DEFAULT_THRESHOLD
from evoab.tools.toolkit import ToolOutput, ToolProvider, ToolSpec, bind_tools, schema


NAME = "RL_SOP"


class TrainingOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    settings_root: str = Field(min_length=1)
    python: str = sys.executable
    device: str = "auto"
    seed: int = Field(default=0, ge=0, lt=2**32)


class TrainingTools(ToolProvider):
    provider_id = "rl_sop"

    def __init__(self, options: TrainingOptions, output: Path):
        self.options = options
        self.root = Path(options.settings_root).expanduser().resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("rl_sop settings_root must be a directory")
        self.output = output

    def get_tools(self):
        spec = ToolSpec(NAME, "Start training from a ready RoboDojo RLSetting and its prepared adapter. "
                        "The tool returns a training ID. LOOP delivers progress and validated policy artifacts.",
                        schema({"rl_setting_path": {"type": "string", "minLength": 1},
                                "stop_success_rate": {"type": "number", "exclusiveMinimum": 0, "maximum": 1,
                                                      "default": DEFAULT_THRESHOLD}}, ("rl_setting_path",)))
        return bind_tools([spec], provider_id=self.provider_id, handlers={NAME: self.start})

    def start(self, rl_setting_path: str, stop_success_rate: float = DEFAULT_THRESHOLD) -> ToolOutput:
        path = (self.root / rl_setting_path).resolve()
        if not path.is_relative_to(self.root) or path.suffix != ".json" or not path.is_file():
            return ToolOutput(success=False, error="Choose an RLSetting JSON under settings_root")
        if not 0 < stop_success_rate <= 1:
            return ToolOutput(success=False, error="stop_success_rate must be greater than zero and at most one")
        try:
            worker = start_training(path, self.output, threshold=stop_success_rate, python=self.options.python,
                                    device=self.options.device, seed=self.options.seed)
        except OSError as error:
            return ToolOutput(success=False, error=f"Unable to start the training worker: {error}")
        job = worker.job()
        return ToolOutput(extra={"training_id": job.job_id, "status": "accepted", "progress_path": str(worker.progress)},
                          background_job=job)
