"""Shared IntegrationSpec registration for physical robot backends."""

from __future__ import annotations

from evoab.embody.backend import RobotBackend


def build_hardware_integration_spec(backend: RobotBackend):
    """Build the standard client IntegrationSpec for a physical RobotBackend."""
    from evoab.agent.context.prompt import environment_for_model, get_prompt_builder, register_prompt_builder
    from evoab.envs.gripper import build_gripper_spec, validate_gripper_cli
    from evoab.envs.prepared_episode import PreparedEpisodeSession

    @register_prompt_builder(backend.integration)
    def prompt(context):
        result = get_prompt_builder("*")(context)
        if context.episode is not None:
            result = result.append(system=environment_for_model(context.episode.description.environment))
        return result

    def validate(args):
        validate_gripper_cli(args)
        if args.deploy:
            raise ValueError(
                f"{backend.robot} hardware requires a prepared --env-url and local EvoAB control"
            )

    spec = build_gripper_spec(
        name=backend.integration,
        create_session=PreparedEpisodeSession,
        validate_cli=validate,
    )
    spec.allow_automatic_retry = False
    return spec
