"""Serve a Zerith H1 Pro mobile manipulation episode in MuJoCo."""

from evoab.envs.protocol.contracts import BASE_MOTION, GRIPPER_PATH_CHECK, TORSO_MOTION
from evoab.envs.simulation import serve_episode, server_parser, source_root
from . import MUJOCO


def main():
    from .adapter import TASK, ZerithH1
    from .model import REVISION

    parser = server_parser(__doc__, 18792, loopback_only=True)
    parser.add_argument("--max-steps", type=int, default=400)
    args = parser.parse_args()
    if args.task != TASK or args.max_steps < 1:
        parser.error(f"Use --task {TASK} and a positive step limit")
    root = source_root(args.native_root, REVISION)
    serve_episode(lambda: ZerithH1(root, args.run_id, args.max_steps, seed=args.seed, depth=args.depth),
                  args, MUJOCO.integration,
                  capabilities=("pose", "published_observations", BASE_MOTION, TORSO_MOTION, GRIPPER_PATH_CHECK))


if __name__ == "__main__":
    main()
