"""Embodiment-independent tool modules for prepared episodes."""
from evoab.envs.composition import ToolModule
from evoab.envs.protocol.contracts import LIVE_ROBOT_STATE, EpisodeInfo
from evoab.tools.episode import EpisodeTools
from evoab.tools.gripper.provider import CHECK_MOVE_FEASIBILITY, SET_GRIPPER, supports_move_check
from evoab.tools.scene import provider as scene
from evoab.tools.scene.provider import SceneTools


def unavailable_sensor_and_motion_tools(info: EpisodeInfo) -> list[str]:
    """Sensor and motion operations unavailable from this episode."""
    specs = scene.camera_tool_specs(info.environment)
    optional = {"capture_scene": bool(info.environment.cameras),
                "move": not info.environment.metadata.get("read_only", False),
                SET_GRIPPER: not info.environment.metadata.get("read_only", False),
                "get_robot_status": LIVE_ROBOT_STATE in info.capabilities,
                "locate": any(spec.name == "locate" for spec in specs),
                CHECK_MOVE_FEASIBILITY: supports_move_check(info.capabilities)}
    return [name for name, available in optional.items() if not available]


SCENE_MODULE = ToolModule(
    "scene",
    lambda session: SceneTools(session.episode),
    label="Scene perception",
    description="Measured state, calibrated multi-view capture and pixel-depth localization.",
)
EPISODE_MODULE = ToolModule(
    "episode",
    lambda session: EpisodeTools(session.episode),
    label="Episode",
    description="Submit a completion claim; the environment decides success.",
)
