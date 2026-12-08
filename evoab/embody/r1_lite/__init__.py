"""Galaxea R1 Lite and its prepared episode backends."""

from evoab.embody.backend import RobotBackend

HARDWARE = RobotBackend("r1_lite", "hardware", "r1_lite", __name__, True)
MUJOCO = RobotBackend("r1_lite", "mujoco", "r1_lite_mujoco", __name__ + ".simulation", False)
BACKENDS = (MUJOCO, HARDWARE)


def get_integration_spec():
    from evoab.agent.context.prompt import environment_for_model, get_prompt_builder, register_prompt_builder
    from evoab.envs.gripper import build_gripper_spec, validate_gripper_cli
    from evoab.envs.prepared_episode import PreparedEpisodeSession

    @register_prompt_builder(HARDWARE.integration)
    def prompt(context):
        result = get_prompt_builder("*")(context)
        if context.episode is not None:
            result = result.append(system=environment_for_model(context.episode.description.environment))
        return result

    def validate(args):
        validate_gripper_cli(args)
        if args.deploy or args.action_model_url:
            raise ValueError("R1 Lite hardware requires a prepared --env-url and local EvoAB control")

    spec = build_gripper_spec(name=HARDWARE.integration, create_session=PreparedEpisodeSession,
                              validate_cli=validate)
    spec.allow_automatic_retry = False
    return spec
