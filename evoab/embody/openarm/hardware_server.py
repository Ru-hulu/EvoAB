"""Serve one physical OpenArm 2.0 hardware episode via the uniform embodiment runtime."""

from __future__ import annotations

import argparse
from pathlib import Path
import tomllib

from pydantic import BaseModel, ConfigDict, Field

from evoab.embody.openarm import HARDWARE
from evoab.embody.openarm.cameras import OpenArmCameraConfig, OpenArmCameraDriver
from evoab.embody.openarm.dora_driver import OpenArmDoraConfig, OpenArmDoraDriver
from evoab.embody.openarm.kinematics import OpenArmDualKinematics
from evoab.embody.runtime import (
    CuRoboConfig,
    CuRoboMotionPlanner,
    RobotEpisodeAdapter,
    run_episode_server,
)

DEFAULT_PORT = 18792


class OpenArmHardwareConfig(BaseModel):
    """Top-level TOML configuration for an OpenArm 2.0 physical episode."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    arms: OpenArmDoraConfig
    cameras: list[OpenArmCameraConfig] = Field(default_factory=list)
    planner: CuRoboConfig | None = None


def load_hardware_config(path: Path) -> OpenArmHardwareConfig:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    config = OpenArmHardwareConfig.model_validate(raw)
    stage_dir = config.arms.stage_dir.expanduser()
    if not stage_dir.is_absolute():
        stage_dir = (path.parent / stage_dir).resolve()
    updates: dict[str, object] = {
        "arms": config.arms.model_copy(update={"stage_dir": stage_dir}),
    }
    if config.planner is not None:
        updates["planner"] = config.planner.resolve_paths(path.parent)
    return config.model_copy(update=updates)


def build_openarm_hardware_adapter(
    config: OpenArmHardwareConfig,
    *,
    episode_id: str,
    task: str,
    instruction: str,
    allow_motion: bool,
    kinematics=None,
    planner=None,
    cameras=None,
) -> RobotEpisodeAdapter:
    driver = OpenArmDoraDriver(config.arms)
    camera_driver = None
    planner_model = None
    try:
        camera_driver = cameras if cameras is not None else (
            OpenArmCameraDriver(config.cameras) if config.cameras else None
        )
        planner_model = planner if planner is not None else (
            CuRoboMotionPlanner(config.planner) if config.planner is not None else None
        )
        kinematics_model = kinematics if kinematics is not None else (
            planner_model
            if (
                planner_model is not None
                and callable(getattr(planner_model, "fk", None))
                and callable(getattr(planner_model, "check_joint_pose_path", None))
            )
            else OpenArmDualKinematics(config.arms.sides)
        )
        return RobotEpisodeAdapter(
            driver,
            episode_id=episode_id,
            task=task,
            instruction=instruction,
            kinematics=kinematics_model,
            planner=planner_model,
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
    except BaseException:
        try:
            if camera_driver is not None:
                camera_driver.close()
        finally:
            try:
                close_planner = getattr(planner_model, "close", None)
                if callable(close_planner):
                    close_planner()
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

    run_episode_server(
        description=__doc__ or "Serve one physical OpenArm 2.0 episode.",
        integration=HARDWARE.integration,
        default_port=DEFAULT_PORT,
        default_task="openarm_manipulation",
        default_instruction="Observe the OpenArm 2.0 robot.",
        build_adapter=_build,
        argv=argv,
    )


if __name__ == "__main__":
    main()
