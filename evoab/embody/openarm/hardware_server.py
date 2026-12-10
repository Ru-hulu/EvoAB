"""Serve one physical OpenArm 2.0 hardware episode via the uniform embodiment runtime."""

from __future__ import annotations

import argparse
from pathlib import Path
import tomllib

from pydantic import BaseModel, ConfigDict, Field

from evoab.embody.openarm import HARDWARE
from evoab.embody.openarm.cameras import OpenArmCameraConfig, OpenArmCameraDriver
from evoab.embody.openarm.chassis import OpenArmChassisConfig, OpenArmMobileEpisodeAdapter
from evoab.embody.openarm.dora_driver import OpenArmDoraConfig, OpenArmDoraDriver
from evoab.embody.openarm.fw_mini_can import FWMiniCanBus
from evoab.embody.openarm.kinematics import OpenArmDualKinematics
from evoab.embody.runtime import RobotEpisodeAdapter, run_episode_server
from evoab.envs.protocol.contracts import BASE_MOTION

DEFAULT_PORT = 18792


class OpenArmHardwareConfig(BaseModel):
    """Top-level TOML configuration for an OpenArm 2.0 physical episode."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    arms: OpenArmDoraConfig
    cameras: list[OpenArmCameraConfig] = Field(default_factory=list)
    chassis: OpenArmChassisConfig | None = None


def load_hardware_config(path: Path) -> OpenArmHardwareConfig:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    config = OpenArmHardwareConfig.model_validate(raw)
    stage_dir = config.arms.stage_dir.expanduser()
    if not stage_dir.is_absolute():
        stage_dir = (path.parent / stage_dir).resolve()
    return config.model_copy(update={"arms": config.arms.model_copy(update={"stage_dir": stage_dir})})


def build_openarm_hardware_adapter(
    config: OpenArmHardwareConfig,
    *,
    episode_id: str,
    task: str,
    instruction: str,
    allow_motion: bool,
    kinematics=None,
    cameras=None,
) -> RobotEpisodeAdapter:
    driver = OpenArmDoraDriver(config.arms)
    camera_driver = cameras if cameras is not None else (
        OpenArmCameraDriver(config.cameras) if config.cameras else None
    )
    kinematics_model = kinematics if kinematics is not None else OpenArmDualKinematics(config.arms.sides)
    chassis_bus: FWMiniCanBus | None = None
    try:
        adapter_kwargs = dict(
            episode_id=episode_id,
            task=task,
            instruction=instruction,
            kinematics=kinematics_model,
            cameras=camera_driver,
            workspace=config.arms.workspace,
            feedback_max_age_s=config.arms.feedback_max_age_s,
            identity_metadata={
                "robot": HARDWARE.robot,
                "backend": HARDWARE.backend,
                "sides": list(config.arms.sides),
            },
            allow_motion=allow_motion,
            verify_fk_on_init=False,
        )
        if config.chassis is not None:
            chassis_bus = FWMiniCanBus(
                config.chassis.can_interface,
                motion_enabled=allow_motion,
                feedback_max_age_s=config.chassis.feedback_max_age_s,
                command_hz=config.chassis.command_hz,
            )
            chassis_bus.wait_for_feedback(timeout_s=config.chassis.feedback_timeout_s)
            return OpenArmMobileEpisodeAdapter(
                driver,
                chassis_bus=chassis_bus,
                chassis_config=config.chassis,
                **adapter_kwargs,
            )
        return RobotEpisodeAdapter(driver, **adapter_kwargs)
    except BaseException:
        try:
            if chassis_bus is not None:
                chassis_bus.close()
        finally:
            try:
                if camera_driver is not None:
                    camera_driver.close()
            finally:
                driver.close()
        raise


def main(argv: list[str] | None = None) -> None:
    def _build(args: argparse.Namespace) -> RobotEpisodeAdapter:
        config = load_hardware_config(args.hardware_config)
        return build_openarm_hardware_adapter(
            config,
            episode_id=args.run_id,
            task=args.task,
            instruction=args.instruction,
            allow_motion=args.enable_motion,
        )

    def _capabilities(args: argparse.Namespace) -> tuple[str, ...]:
        config = load_hardware_config(args.hardware_config)
        if config.chassis is not None:
            return ("pose", "published_observations", BASE_MOTION)
        return ("pose", "published_observations")

    run_episode_server(
        description=__doc__ or "Serve one physical OpenArm 2.0 episode.",
        integration=HARDWARE.integration,
        default_port=DEFAULT_PORT,
        default_task="openarm_manipulation",
        default_instruction="Observe the OpenArm 2.0 robot.",
        build_adapter=_build,
        capabilities=_capabilities,
        argv=argv,
    )


if __name__ == "__main__":
    main()
