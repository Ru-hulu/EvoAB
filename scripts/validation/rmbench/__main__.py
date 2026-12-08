"""Run one recorded policy-validation case against an external RMBench service."""

import argparse
from pathlib import Path
from unittest.mock import patch

from evoab import SessionConfig, run
from evoab import envs
from scripts.validation import rmbench


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="SDK SessionConfig JSON for the case")
    args = parser.parse_args()
    config = SessionConfig.model_validate_json(args.config.read_text(encoding="utf-8"))
    if config.benchmark != "rmbench" or not config.env_url or config.agent is None:
        parser.error("Set benchmark to rmbench and provide an agent and prepared env_url")
    # Admit this external fixture only inside the validation process.
    with (patch.dict(envs._INTEGRATION_REGISTRY, {"rmbench": rmbench}),
          patch.object(envs, "resolve_benchmark", return_value=("rmbench", None))):
        result = run(config)
    print(result.session_dir)
    return 0 if result.task_success else 1


if __name__ == "__main__":
    raise SystemExit(main())
