"""Galaxea R1 Lite hardware integration."""


def get_integration_spec():
    from evoab.agent.context.prompt import environment_for_model, get_prompt_builder, register_prompt_builder
    from evoab.envs.gripper import DIRECT_IK_TOOL_MODULES, build_gripper_spec, validate_gripper_cli
    from evoab.envs.prepared_episode import PreparedEpisodeSession

    @register_prompt_builder("r1_lite")
    def prompt(context):
        result = get_prompt_builder("*")(context)
        if context.episode is not None:
            result = result.append(system=environment_for_model(context.episode.description.environment))
        return result

    def validate_episode(session):
        info = session.episode.description
        if info.integration != "r1_lite" or info.environment.metadata.get("physical_hardware") is not True:
            raise ValueError("The URL must serve a physical R1 Lite episode")

    def create_session(context):
        return PreparedEpisodeSession(context, validate_episode=validate_episode)

    def validate(args):
        validate_gripper_cli(args)
        if args.deploy or args.action_model_url:
            raise ValueError("R1 Lite hardware requires a prepared --env-url and local EvoAB control")

    spec = build_gripper_spec(name="r1_lite", create_session=create_session,
                              validate_cli=validate, tool_modules=DIRECT_IK_TOOL_MODULES)
    spec.allow_automatic_retry = False
    return spec
