"""Embodiment-independent tool modules for prepared episodes."""
from evoab.envs.composition import ToolModule
from evoab.envs.protocol.contracts import LIVE_ROBOT_STATE, EpisodeInfo
from evoab.tools import episode
from evoab.tools.episode import EpisodeTools
from evoab.tools.gripper.provider import CHECK_MOVE_FEASIBILITY, SET_GRIPPER, supports_move_check
from evoab.tools.scene import provider as scene
from evoab.tools.scene.provider import SceneTools


def unavailable_sensor_and_motion_tools(info: EpisodeInfo) -> list[str]:
    """Sensor and motion operations unavailable from this episode without an external perception service."""
    specs = scene.camera_tool_specs(info.environment, segmentation_enabled=False)
    optional = {"capture_scene": bool(info.environment.cameras),
                "move": not info.environment.metadata.get("read_only", False),
                SET_GRIPPER: not info.environment.metadata.get("read_only", False),
                "get_robot_status": LIVE_ROBOT_STATE in info.capabilities,
                "locate": any(spec.name == "locate" for spec in specs),
                CHECK_MOVE_FEASIBILITY: supports_move_check(info.capabilities)}
    return [name for name, available in optional.items() if not available]


def configure_scene(session):
    perception = None
    if session.args.sam3_url and session.episode.description.environment.cameras:
        from evoab.servers.perception.client import PerceptionClient
        perception = session.own(PerceptionClient(session.args.sam3_url, tracer=session.context.tracer))
    return SceneTools(session.episode, perception=perception)


SCENE_MODULE = ToolModule("scene", configure_scene, scene.tool_policies(),
    label="Scene perception", description="Measured state, calibrated multi-view capture and 2D segmentation.")
EPISODE_MODULE = ToolModule("episode", lambda session: EpisodeTools(session.episode),
    episode.tool_policies(), label="Episode", description="Submit a completion claim; the environment decides success.")


def configure_user_tools(session):
    from evoab.tools.user import UserTools, load_tools, resolve_file
    tools = load_tools(resolve_file(str(session.args.tools_file), None))
    return UserTools(session.episode, tools)


USER_TOOLS_MODULE = ToolModule("user_tools", configure_user_tools,
    label="Your tools", description="Python functions marked with @tool in --tools-file.")
