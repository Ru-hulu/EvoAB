"""Serve one MetaWorld MT50 episode through the standard environment service."""
from __future__ import annotations

import argparse
from pathlib import Path

from evoab.integrations.simulation import serve_episode
from . import DEFAULT_MAX_STEPS, DEFAULT_PORT


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    p.add_argument("--evo1-variant", type=int, help="Use the selected MT50 variant and Evo1 reset profile")
    p.add_argument("--instruction", help="Preserve the exact policy task instruction")
    p.add_argument("--depth", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    return p


def prepare(args):
    import metaworld
    import numpy as np
    from importlib.metadata import version
    from .adapter import MetaWorldAdapter

    if args.seed < 0 or args.max_steps < 1:
        raise ValueError("Seed must be nonnegative and max_steps must be positive")
    mt50 = metaworld.MT50(seed=args.seed)
    if args.task not in mt50.train_classes:
        raise ValueError(f"Unknown MetaWorld MT50 task: {args.task}")
    env_cls = mt50.train_classes[args.task]
    task_variants = [t for t in mt50.train_tasks if t.env_name == args.task]
    if not task_variants:
        raise ValueError(f"No MT50 task variants found for {args.task}")
    evo1_mode = args.evo1_variant is not None
    variant = args.evo1_variant if evo1_mode else args.seed % len(task_variants)
    if not 0 <= variant < len(task_variants):
        raise ValueError(f"Variant must be in [0, {len(task_variants) - 1}]")
    env = env_cls(render_mode="rgb_array")
    try:
        env.set_task(task_variants[variant])
        obs, _ = env.reset(seed=args.seed)
        if evo1_mode:
            obs, _, terminated, truncated, _ = env.step(np.zeros(4, dtype=np.float32))
            if terminated or truncated:
                raise ValueError("MetaWorld terminated during the Evo1 warmup")
        title = args.task[:-3] if args.task.endswith(("-v3", "-v2")) else args.task
        instruction = args.instruction or title.replace("-", " ")
        max_steps = min(args.max_steps, int(getattr(env, "max_path_length", args.max_steps)))
        return MetaWorldAdapter(
            env,
            obs,
            episode_id=args.run_id,
            instruction=instruction,
            metadata={
                "benchmark": "metaworld",
                "suite": "mt50",
                "task_id": args.task,
                "seed": args.seed,
                "max_steps": max_steps,
                "variant": variant,
                "metaworld_version": version("metaworld"),
                "evaluation_profile": "direct-rgbd" if args.depth else "direct-rgb",
            },
            max_steps=max_steps,
            depth_enabled=args.depth,
            evo1_mode=evo1_mode,
        )
    except BaseException:
        env.close()
        raise


def main():
    args = parser().parse_args()
    capabilities = ("pose", "published_observations")
    if args.evo1_variant is not None:
        capabilities += ("native",)
    serve_episode(lambda: prepare(args), args, "metaworld", capabilities=capabilities)


if __name__ == "__main__":
    main()
