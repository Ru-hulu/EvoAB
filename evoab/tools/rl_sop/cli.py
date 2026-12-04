"""Run the same submission and heartbeat independently of a robot episode."""

import argparse
import asyncio
import json
from pathlib import Path

from evoab.agent.heartbeat import follow_jobs
from evoab.records import default_runs_root
from evoab.runtime.episode import EpisodeControl
from evoab.servers.training.worker import DEFAULT_THRESHOLD
from evoab.tools.toolkit import Toolkit

from .provider import NAME, TrainingOptions, TrainingTools


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="evoab rl-sop", description=__doc__, allow_abbrev=False)
    parser.add_argument("setting", type=Path)
    parser.add_argument("--stop-success-rate", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--output-dir", type=Path, default=default_runs_root() / "training")
    args = parser.parse_args(argv)

    def emit(event):
        print(json.dumps({"training_id": event.job_id, "status": event.status, **event.detail}), flush=True)

    try:
        setting = args.setting.expanduser().resolve(strict=True)
        toolkit = Toolkit()
        provider = TrainingTools(TrainingOptions(settings_root=str(setting.parent)), args.output_dir)
        toolkit.register_tools(provider.get_tools())
        submitted = toolkit.execute_tool(NAME, {"rl_setting_path": str(setting), "stop_success_rate": args.stop_success_rate})
        print(json.dumps(submitted.to_dict()), flush=True)
        if not submitted.success:
            return 1

        async def monitor():
            submission = asyncio.get_running_loop().create_future()
            submission.set_result(None)
            return await follow_jobs(submission, toolkit.background_jobs, EpisodeControl(), emit)

        terminal, = asyncio.run(monitor())
        return 0 if terminal["status"] == "succeeded" else 1
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
