"""Serve a pinned LIBERO-PRO task without generating or rewriting its assets."""
from evoab.integrations.libero_plus.server import BUDGETS, parser as family_parser, prepare
from evoab.integrations.simulation import serve_episode
from evoab.services.actor.backends.flower.config import NAME

REVISION = "eafdb809426b13153aa1e4c42d6601844217dfec"
SUITES = tuple(base + suffix for base in BUDGETS for suffix in ("", "_env", "_object", "_swap", "_task", "_lan"))
FLOWER_SUITES = tuple(f"libero_object_{suffix}" for suffix in ("lan", "swap", "object", "task"))


def parser():
    options = family_parser(suites=SUITES, description=__doc__, port=18782)
    options.add_argument("--flower", action="store_true", help="Enable FLOWER for released Object perturbation suites")
    return options


def main():
    options = parser()
    args = options.parse_args()
    if args.flower and args.suite not in FLOWER_SUITES:
        options.error("--flower requires a released LIBERO-PRO Object perturbation suite")
    binding = NAME if args.flower else None
    capabilities = ("pose", "published_observations")
    if binding:
        capabilities += ("native",)
    serve_episode(lambda: prepare(args, benchmark_name="libero_pro", revision=REVISION,
                                  action_binding=binding, instruction_from_bddl=True),
                  args, "libero_pro", capabilities=capabilities)


if __name__ == "__main__":
    main()
