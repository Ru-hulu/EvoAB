"""Serve a task and initial state from the original LIBERO benchmark."""
from evoab.integrations.libero_plus.server import BUDGETS, parser, prepare
from evoab.integrations.simulation import serve_episode
from evoab.services.actor.backends.flower.config import NAME

REVISION = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
SUITE_BUDGETS = {**BUDGETS, "libero_90": 400}
PORT = 18801


def main():
    options = parser(suites=tuple(SUITE_BUDGETS), description=__doc__, port=PORT)
    options.add_argument("--flower", action="store_true", help="Enable native FLOWER LIBERO Object control")
    args = options.parse_args()
    if args.flower and args.suite != "libero_object":
        options.error("--flower requires --suite libero_object")
    binding = NAME if args.flower else None
    capabilities = ("pose", "published_observations")
    if binding:
        capabilities += ("native",)
    serve_episode(lambda: prepare(args, benchmark_name="libero", revision=REVISION,
                                  budgets=SUITE_BUDGETS, action_binding=binding),
                  args, "libero", capabilities=capabilities)


if __name__ == "__main__":
    main()
