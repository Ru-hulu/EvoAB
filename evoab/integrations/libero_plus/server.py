"""Serve one LIBERO-Plus task with its official perturbations and initial state."""
from pathlib import Path

from evoab.integrations.simulation import server_parser, serve_episode, source_root
from evoab.services.actor.backends.flower.config import NAME

REVISION = "4976dc30028e805ff8094b55501d532c48fec182"
BUDGETS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}


def parser(*, suites=tuple(BUDGETS), description=__doc__, port=18781):
    p = server_parser(description, port)
    p.add_argument("--suite", choices=suites, required=True)
    p.add_argument("--init-state-index", type=int, default=0)
    p.add_argument("--settle-steps", type=int, default=10)
    p.add_argument("--max-steps", type=int)
    return p


def prepare(args, *, benchmark_name="libero_plus", revision=REVISION, budgets=BUDGETS,
            action_binding=None, instruction_from_bddl=False):
    import hashlib
    import os
    import numpy as np
    import yaml

    if args.seed < 0 or args.init_state_index < 0 or args.settle_steps < 1 or (args.max_steps is not None and args.max_steps < 1):
        raise ValueError("Seed/index must be nonnegative; step budgets must be positive")
    root = source_root(args.native_root, revision)
    # Each native package has the same import name. Use a separate service process
    # and a private config, never change another LIBERO installation's settings.
    config = args.output_dir.expanduser().resolve() / "libero-config"
    config.mkdir(parents=True)
    native = root / "libero/libero"
    (config / "config.yaml").write_text(yaml.safe_dump({
        "benchmark_root": str(native), "bddl_files": str(native / "bddl_files"),
        "init_states": str(native / "init_files"), "assets": str(native / "assets"),
        "datasets": str(root / "datasets"),
    }))
    os.environ["LIBERO_CONFIG_PATH"] = str(config)
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite import macros
    from importlib.metadata import version
    from .adapter import CAMERAS, LiberoAdapter

    if not Path(benchmark.__file__).resolve().is_relative_to(root):
        raise ValueError("A different LIBERO package is already imported; use a fresh service process")
    if version("robosuite") != "1.4.0":
        raise ValueError("Use robosuite==1.4.0 in the native service environment")
    if action_binding and macros.IMAGE_CONVENTION != "opengl":
        raise ValueError("FLOWER requires the native OpenGL image convention")
    if macros.IMAGE_CONVENTION not in {"opengl", "opencv"}:
        raise ValueError("Unsupported robosuite image convention")
    suite = benchmark.get_benchmark_dict()[args.suite](task_order_index=0)
    names = suite.get_task_names()
    index = int(args.task) if args.task.isdecimal() else names.index(args.task)
    if not 0 <= index < len(names):
        raise ValueError("Task index is outside the selected suite")
    task = suite.get_task(index)
    states = suite.get_task_init_states(index)
    if args.init_state_index >= len(states):
        raise ValueError("Initial-state index is outside the official task's states; no modulo wrapping")
    base_suite = next((name for name in budgets if args.suite == name or args.suite.startswith(name + "_")), None)
    if base_suite is None and args.max_steps is None:
        raise ValueError("Supply --max-steps for a suite without a declared default")
    max_steps = args.max_steps or budgets[base_suite]
    # LIBERO-Plus applies native pixel-scale corruptions at 256×256.
    flower_original = action_binding and benchmark_name == "libero"
    resolution = 224 if flower_original else 256
    if benchmark_name == "libero_plus" and action_binding:
        # The upstream corruption functions use the process-local NumPy RNG.
        np.random.seed(args.seed)
    bddl_path = suite.get_task_bddl_file_path(index)
    env = OffScreenRenderEnv(bddl_file_name=bddl_path,
                            camera_names=list(CAMERAS), camera_heights=resolution, camera_widths=resolution,
                            camera_depths=args.depth, horizon=max_steps + args.settle_steps, ignore_done=True)
    try:
        env.seed(args.seed)
        env.reset()
        initial_state = states[args.init_state_index]
        env.set_init_state(initial_state)
        settle_action = [0, 0, 0, 0, 0, 0, 0 if flower_original else -1]
        for _ in range(args.settle_steps):
            obs, _, _, _ = env.step(settle_action)
        # The final settling observation has passed through the corruption wrapper.
        if env.check_success():
            raise ValueError("Task is already successful after settling; reject this initial state")
        instruction = env.language_instruction if instruction_from_bddl else task.language
        source = {"instruction_source": "bddl", "bddl_sha256": hashlib.sha256(
            Path(bddl_path).read_bytes()).hexdigest()} if instruction_from_bddl else {}
        return LiberoAdapter(env, obs, episode_id=args.run_id, instruction=instruction,
            metadata={"benchmark": benchmark_name, "native_revision": revision, "suite": args.suite,
                      "task_id": task.name, "task_index": index, "init_state_index": args.init_state_index,
                      "seed": args.seed, "settle_steps": args.settle_steps, "max_steps": max_steps,
                      "camera_resolution": resolution, "image_convention": macros.IMAGE_CONVENTION,
                      "initial_state_sha256": hashlib.sha256(
                          np.asarray(initial_state, dtype="<f8").tobytes()
                      ).hexdigest(),
                      "evaluation_profile": "direct-rgbd" if args.depth else "direct-rgb", **source},
            max_steps=max_steps, depth_enabled=args.depth, convention=macros.IMAGE_CONVENTION, action_binding=action_binding)
    except BaseException:
        env.close()
        raise


def main():
    options = parser()
    options.add_argument("--flower", action="store_true",
                         help="Enable FLOWER for LIBERO-Plus Object perturbations")
    args = options.parse_args()
    if args.flower and args.suite != "libero_object":
        options.error("--flower requires --suite libero_object")
    binding = NAME if args.flower else None
    capabilities = ("pose", "published_observations")
    if binding:
        capabilities += ("native",)
    serve_episode(lambda: prepare(args, action_binding=binding), args, "libero_plus",
                  capabilities=capabilities)


if __name__ == "__main__":
    main()
