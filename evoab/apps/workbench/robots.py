"""Read-only robot discovery and episode inspection."""

import argparse
import json

from evoab.embody import ROBOT_BACKENDS, robot_backend
from evoab.envs import probe_episode


def main(argv):
    parser = argparse.ArgumentParser(prog="evoab robots")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="Show robots and available backends")
    probe = commands.add_parser("probe", help="Read a prepared service's identity")
    for name in ("robot", "backend", "env-url"):
        probe.add_argument(f"--{name}", required=True)
    args = parser.parse_args(argv)
    if args.command == "list":
        for target in ROBOT_BACKENDS.values():
            print(target.robot, target.backend)
        return
    try:
        target = robot_backend(args.robot, args.backend)
        result = probe_episode(target.integration, args.env_url)
        print(json.dumps({"robot": target.robot, "backend": target.backend, **result}, indent=2))
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(1, f"{error}\n")
