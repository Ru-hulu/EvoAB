"""Launch a native training worker and expose a read-only progress snapshot."""

import json
import os
import signal
import subprocess
import time
from pathlib import Path
from tempfile import mkdtemp

from evoab.records.artifacts.run import write_json_atomic
from evoab.runtime.background import BackgroundJob, JobUpdate

from .curriculum import diagnose
from .worker import TRAINING_SECONDS


class TrainingProcess:
    def __init__(self, directory: Path, process: subprocess.Popen, started: float):
        self.directory = directory
        self.process = process
        self.started = started
        self.cancelled = False

    @property
    def progress(self) -> Path:
        return self.directory / "progress.json"

    def job(self) -> BackgroundJob:
        return BackgroundJob(self.directory.name, self.read, self.done, self.cancel)

    def done(self) -> bool:
        return self.process.poll() is not None

    def _terminate(self) -> None:
        try:
            os.killpg(self.process.pid, signal.SIGTERM)
            self.process.wait(timeout=3)
        except ProcessLookupError:
            self.process.wait()
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.process.wait()

    def cancel(self) -> None:
        if not self.done():
            self.cancelled = True
            self._terminate()

    def read(self) -> JobUpdate:
        elapsed = time.monotonic() - self.started
        expired = elapsed >= TRAINING_SECONDS and not self.done()
        if expired:
            self._terminate()
        detail = json.loads(self.progress.read_text(encoding="utf-8"))
        status = detail.pop("status")
        detail.update(elapsed_s=round(elapsed, 2), worker_log=str(self.directory / "worker.log"))
        if not self.done():
            for key in ("model_weights_path", "model_description_path", "initial_state"):
                detail.pop(key, None)
            return JobUpdate("running", detail)
        # A receipt is accepted only after the process closed its native binding.
        if self.process.returncode == 0 and status == "succeeded":
            if Path(detail["model_weights_path"]).is_file() and Path(detail["model_description_path"]).is_file():
                return JobUpdate("succeeded", detail)
            detail["error"] = "Training worker exited without both policy artifacts"
        elif status in {"failed", "timed_out"}:
            return JobUpdate(status, detail)

        for key in ("model_weights_path", "model_description_path", "initial_state"):
            detail.pop(key, None)
        if self.cancelled:
            status, error = "cancelled", "Training was cancelled by the LOOP"
        elif expired or self.process.returncode == -signal.SIGALRM:
            status = "timed_out"
            error = "Five-hour training budget exhausted" if elapsed >= TRAINING_SECONDS else "Training block timed out"
        else:
            status, error = "failed", detail.get("error", f"Training worker exited with code {self.process.returncode}")
        detail.update(error=error)
        detail["diagnosis"] = diagnose(detail)
        write_json_atomic(self.progress, {"status": status, **detail}, allow_nan=False, trailing_newline=True)
        return JobUpdate(status, detail)


def start_training(setting: Path, output: Path, *, threshold: float, python: str, seed: int, device: str) -> TrainingProcess:
    contents = setting.read_bytes()
    output.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="rl-", dir=output)).resolve()
    (directory / "RLSetting.json").write_bytes(contents)
    write_json_atomic(directory / "progress.json", {"status": "running", "phase": "starting"})
    started = time.monotonic()
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(Path(__file__).resolve().parents[3]), env.get("PYTHONPATH"))))
    with (directory / "worker.log").open("wb") as log:
        try:
            process = subprocess.Popen([python, "-m", "evoab.servers.training.worker",
                "--directory", str(directory), "--source-dir", str(setting.parent),
                "--deadline", str(started + TRAINING_SECONDS), "--threshold", str(threshold),
                "--seed", str(seed), "--device", device], cwd=setting.parent, env=env,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as error:
            write_json_atomic(directory / "progress.json", {"status": "failed", "error": str(error)})
            raise
    return TrainingProcess(directory, process, started)
