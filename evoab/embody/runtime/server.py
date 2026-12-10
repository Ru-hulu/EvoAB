"""Shared CLI launcher (--probe / --enable-motion) for prepared robot episodes."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

from evoab.envs.protocol.hosting import serve_episode

from .adapter import RobotEpisodeAdapter


def run_episode_server(
    *,
    description: str,
    integration: str,
    default_port: int,
    default_task: str,
    default_instruction: str,
    build_adapter: Callable[[argparse.Namespace], RobotEpisodeAdapter],
    add_arguments: Callable[[argparse.ArgumentParser], None] | None = None,
    capabilities: tuple[str, ...] | Callable[[argparse.Namespace], tuple[str, ...]] | None = None,
    argv: list[str] | None = None,
) -> None:
    """Run either a read-only --probe check or a supervised --enable-motion episode server."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--hardware-config", type=Path, required=True)
    if add_arguments is not None:
        add_arguments(parser)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--probe", action="store_true", help="Read robot state and configured cameras, then exit")
    mode.add_argument("--enable-motion", action="store_true", help="Serve a supervised robot episode")
    parser.add_argument("--task", default=default_task)
    parser.add_argument("--instruction")
    parser.add_argument("--run-id")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=default_port)
    args = parser.parse_args(argv)

    if args.enable_motion and not (args.run_id and args.output_dir and args.instruction):
        parser.error("--enable-motion requires --run-id, --output-dir and --instruction")
    if not args.instruction:
        args.instruction = default_instruction
    if not args.run_id:
        args.run_id = "probe"

    if args.probe:
        adapter = build_adapter(args)
        try:
            snapshot = adapter.capture()
            print(json.dumps({
                "state": snapshot.state,
                "camera_shapes": {name: [*frame.dimensions, 3] for name, frame in snapshot.cameras.items()},
            }))
        finally:
            adapter.close()
        return

    resolved_caps = capabilities(args) if callable(capabilities) else capabilities
    if resolved_caps is not None:
        serve_episode(lambda: build_adapter(args), args, integration, capabilities=resolved_caps)
    else:
        serve_episode(lambda: build_adapter(args), args, integration)
