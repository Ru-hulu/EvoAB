"""Read and localize immutable scenes without owning motion or lifecycle."""
from dataclasses import replace

from evoab.agent.context.prompt import PromptContribution
from evoab.runtime.scheduler import ToolExecutionPolicy
from evoab.envs.protocol.contracts import BODY_CAPABILITIES, LIVE_ROBOT_STATE, CaptureRequest, EnvironmentDescription
from evoab.tools.presentation import round_physical, state_for_model
from evoab.tools.scene.perception import locate, snapshot_images, snapshot_metadata
from evoab.tools.toolkit import ToolOutput, ToolProvider, ToolSpec, bind_tools, schema

PIXEL = schema({
    "x_px": {"type": "integer", "minimum": 0,
             "description": "Horizontal pixel coordinate: column increasing rightward from the left edge; less than width_px."},
    "y_px": {"type": "integer", "minimum": 0,
             "description": "Vertical pixel coordinate: row increasing downward from the top edge; less than height_px."},
}, ("x_px", "y_px"))
PIXEL_TARGET = schema({
    "target": {"type": "string", "minLength": 1,
               "description": "Short name of the object or feature to add or update in located_objects."},
    "points": {"type": "array", "items": PIXEL, "minItems": 1, "maxItems": 4},
}, ("target", "points"))
NAMES = ("view_env_state", "capture_scene", "locate", "get_robot_status")


def tool_policies():
    return {
        "view_env_state": ToolExecutionPolicy(resource_key="episode", concurrency="parallel"),
        "get_robot_status": ToolExecutionPolicy(resource_key="episode", concurrency="exclusive"),
        # A new snapshot is what a replan after a failed action starts from.
        "capture_scene": ToolExecutionPolicy(resource_key="episode", concurrency="exclusive",
                                             replan_observation=True),
        "locate": ToolExecutionPolicy(resource_key="perception", concurrency="parallel"),
    }


def tool_specs(cameras, *, segmentation_enabled=True, depth_cameras=None, calibrated_cameras=None,
               scene_geometry=False):
    if not cameras:
        return [ToolSpec("view_env_state", "Read a completed robot state without advancing physics.",
                         schema({"step": {"type": "integer", "minimum": -1, "default": -1}}), True)]
    calibrated_cameras = list(cameras) if calibrated_cameras is None else list(calibrated_cameras)
    depth_cameras = list(cameras) if depth_cameras is None else list(depth_cameras)
    depth_cameras = [name for name in depth_cameras if name in calibrated_cameras]
    camera = {"type": "string", "enum": list(cameras)}
    views = {"type": "array", "items": camera, "minItems": 1,
             "maxItems": len(cameras), "uniqueItems": True}
    specs = [
        ToolSpec("view_env_state",
            "Read completed RGB/state records without depth capture or physics. Calibration may be unavailable; use the declared scene-capture tool for calibrated geometry. step=-1 selects the latest record; step=0 the initial record."
            if depth_cameras else "Read completed RGB/state records without advancing physics. Calibration may be unavailable; use capture_scene for calibrated geometry. step=-1 selects the latest record; step=0 the initial record.",
            schema({"step": {"type": "integer", "minimum": -1, "default": -1}, "cameras": views}), True),
        ToolSpec("capture_scene",
            "Explicitly freeze RGB, depth and calibration from one state without advancing action steps. "
            "Every model turn already includes fresh calibrated camera observations and current_observation.snapshot_id (and locate defaults to it automatically), "
            "so do not call capture_scene on Round 1 or after move/set_gripper; use it only when replanning requires a new capture or on live hardware when the scene changed without robot motion."
            if depth_cameras else
            "Explicitly freeze RGB and calibration from one state without advancing action steps. "
            "Every model turn already includes fresh camera observations and current_observation.snapshot_id; call capture_scene only when replanning requires a new capture or when the scene changed without robot motion.",
            schema({"cameras": views}), True),
    ]
    methods, properties, descriptions = [], {}, []
    if depth_cameras:
        properties["points"] = {"type": "array", "items": PIXEL, "minItems": 1, "maxItems": 4}
        properties["targets"] = {
            "type": "array",
            "items": PIXEL_TARGET,
            "minItems": 1,
            "maxItems": 12,
            "description": (
                "Batch 1–12 {target, points} objects on the same camera and snapshot in a single method=pixels call, "
                "returning one combined numbered overlay image (T1.1, T2.1, ...) and updating all targets in located_objects. "
                "Do not combine with top-level target or points."
            ),
        }
    if segmentation_enabled:
        methods.append("segment")
        properties.update(prompt={"type": "string"}, point=PIXEL,
                          min_score={"type": "number", "minimum": 0, "maximum": 1, "default": .2})
        descriptions.append(
            "method=segment accepts exactly one text prompt or mask-refinement point={x_px,y_px}. "
            "When found=true, inspect overlays, geometry_valid and geometry_quality; "
            "an unmatched result has found=false, reason and score, without geometry quality."
            if depth_cameras else
            "method=segment requires camera and exactly one text prompt or refinement point={x_px,y_px}. "
            "Returns found, score, a 2D box and overlay; inspect identity in the overlay.")
        descriptions.append("A returned segment box uses [x_min,y_min,x_max,y_max] (xyxy): "
                            "x is column, y is row.")
    if depth_cameras:
        methods.append("pixels")
        descriptions.insert(0,
            "Locate one or more features in an immutable calibrated snapshot (omit snapshot_id to use the current turn's presented current_observation.snapshot_id, or pass any snapshot_id returned by move, set_gripper, or capture_scene). "
            "For method=pixels, prefer targets=[{target, points:[{x_px,y_px},...]}, ...] to localize multiple objects on the same camera in a single call with one combined overlay; "
            "for a single object, pass target + points (1–4 interior surface samples). "
            "Inspect geometry.valid and geometry.valid_count; "
            "geometry.points_xyz corresponds to geometry.input_pixels for valid entries only.")
        if not segmentation_enabled:
            descriptions.append("Segmentation is unavailable in this session.")
        if set(depth_cameras) != set(cameras):
            descriptions.append(f"Depth geometry is available only on cameras: {', '.join(depth_cameras)}.")
    if (not depth_cameras or scene_geometry) and len(calibrated_cameras) >= 2:
        methods.append("triangulate")
        properties["observations"] = {"type": "array", "minItems": 2, "maxItems": min(3, len(calibrated_cameras)),
            "items": schema({"camera": {"type": "string", "enum": calibrated_cameras},
                             "pixel": PIXEL}, ("camera", "pixel"))}
        descriptions.append("method=triangulate requires observations from 2-3 distinct cameras in this snapshot, "
                            "each {camera,pixel:{x_px,y_px}} identifying the SAME physical point. "
                            "Omit camera, points, prompt and point. Uses RGB pinhole calibration to return geometry.valid, "
                            "reasons, ray_angle_deg and reprojection_errors_px; point_xyz exists only when valid. "
                            "No automatic correspondence matching: low reprojection error does not prove identity. "
                            "Do not match independent mask centers. Use distinct viewpoints and undistorted images.")
    if scene_geometry and "triangulate" in methods:
        properties["correspondences"] = {"type": "array", "minItems": 1, "maxItems": 64,
                                          "items": properties["observations"]}
        properties["fit_table"] = {"type": "boolean", "default": False}
        descriptions.append("Alternatively supply correspondences=[observations,...] for multiple points; "
                            "fit_table=true fits at least three valid non-collinear world points. Do not also supply observations.")
    if not calibrated_cameras:
        from dataclasses import replace
        specs = [replace(spec, description=(
            "Read completed RGB/state records without advancing physics; camera calibration is disabled. "
            "step=-1 selects the latest record; step=0 the initial record."
            if spec.name == "view_env_state" else
            "Freeze RGB into an immutable snapshot; camera intrinsics and extrinsics are unavailable. "
            "Use snapshot_id for 2D segmentation when exposed; capture does not recover calibration."))
            for spec in specs]
    if methods:
        descriptions.append(
            "Every input and returned sample pixel uses named integer fields {x_px,y_px}. "
            "The top-left pixel is (0,0); x increases rightward and y downward. "
            "Use the supplied image's pixel grid, never normalized 0–1 or 0–1000 coordinates. "
            "Image dimensions are image_size={width_px,height_px}. "
            "Overlay captions identify target, camera and snapshot."
        )
        properties["target"] = {
            "type": "string",
            "minLength": 1,
            "description": (
                "Short name of the object or feature being localized (for example 'mint green scissors'). "
                "Reuse the same name on later calls to update its maintained world position in context."
            ),
        }
        descriptions.append(
            "Pass target (or targets for batched method=pixels) to add or update entries in the context's located_objects table; "
            "target is required for single-target pixels and triangulate"
            + (", and method=segment defaults target to prompt." if segmentation_enabled else ".")
        )
        description = (
            " ".join(descriptions) + " Geometry does not establish object identity or a safe grasp point."
            if depth_cameras else
            "Locate a feature in one immutable calibrated snapshot (omit snapshot_id to use the current turn's presented snapshot). Coordinates start at top-left. "
            + " ".join(descriptions) + " Geometry does not establish a safe grasp point.")
        required_fields = ["method"]
        if "triangulate" not in methods:
            required_fields.append("camera")
        specs.append(ToolSpec("locate", description,
            schema({"method": {"type": "string", "enum": methods},
                    "snapshot_id": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Optional immutable snapshot ID; omit to automatically use the current turn's presented current_observation.snapshot_id.",
                    },
                    "camera": camera,
                    **properties}, tuple(required_fields)), True))
    return specs


def camera_tool_specs(environment: EnvironmentDescription, *, segmentation_enabled: bool) -> list[ToolSpec]:
    cameras = environment.cameras
    return tool_specs([camera.name for camera in cameras], segmentation_enabled=segmentation_enabled,
                      depth_cameras=[camera.name for camera in cameras if camera.has_depth],
                      calibrated_cameras=[camera.name for camera in cameras if camera.has_calibration],
                      scene_geometry=environment.metadata.get("scene_geometry", False))


class SceneTools(ToolProvider):
    provider_id = "scene"

    def __init__(self, episode, *, perception=None):
        self.episode = episode
        self.perception = perception

    def _specs(self):
        cameras = self.episode.description.environment.cameras
        specs = camera_tool_specs(self.episode.description.environment, segmentation_enabled=self.perception is not None)
        if LIVE_ROBOT_STATE in getattr(self.episode.description, "capabilities", ()):
            specs.append(ToolSpec(
                "get_robot_status",
                "Measure the robot's current state without taking images or executing actions. "
                "Returns named joint angles in radians, end-effector poses in each arm's control frame "
                "(position in metres, quaternion wxyz), normalized gripper openings (0 closed, 1 open), "
                "and the measurement time in seconds."
                + (" Measured base pose and torso joints are included when available."
                   if set(BODY_CAPABILITIES.values()).intersection(self.episode.description.capabilities) else ""),
                schema({}), True,
            ))
        if not any(spec.name == "locate" for spec in specs):
            channels = "RGB, depth and calibration" if any(camera.has_depth for camera in cameras) else (
                "RGB and calibration" if any(camera.has_calibration for camera in cameras) else "RGB")
            specs = [replace(spec, description=(
                f"Capture {channels} without advancing action steps. Select cameras or omit for all views. "
                "RGB is attached; the returned snapshot reference points to readable immutable JSON. "
                "Calibration, when available, belongs to each returned image grid."))
                if spec.name == "capture_scene" else spec for spec in specs]
        return specs

    @property
    def prompt_contributions(self):
        specs = self._specs()
        methods = next((spec.input_schema["properties"]["method"]["enum"]
                        for spec in specs if spec.name == "locate"), [])
        method_description = ", ".join(methods)
        if "pixels" in methods and "triangulate" not in methods:
            method_description = "segment and pixels" if "segment" in methods else "pixels only; segmentation is unavailable"
        return (PromptContribution(system=(
            "Scene operation labels (not fixed callable names): " + ", ".join(spec.name for spec in specs) + ". "
            + (f"Available locate methods: {method_description}. " if methods else "Feature localization is unavailable. ")
            + "See the tool schema for arguments and result fields. "
            "Snapshots are immutable historical measurements, not promises that objects remain in those locations."
        ), source="tools/scene"),)

    def get_tools(self):
        return bind_tools(self._specs(), provider_id=self.provider_id,
                          handlers={name: getattr(self, name) for name in NAMES}, invoke=self.episode.invoke)

    def robot_reference(self):
        metadata = self.episode.description.environment.metadata
        ref = metadata.get("artifacts", {}).get("robot_calibration")
        resources = self.episode.robot_resources()
        result = {"robot_resources": resources} if resources else {}
        if ref is None:
            return result
        return {**result, "robot_calibration_path": str(self.episode.artifact_mirror.local_path(ref)),
                "robot_calibration_sha256": ref["sha256"],
                "robot_manual": metadata["robot_manual"]}

    def view_env_state(self, step=-1, cameras=None):
        manifest = self.episode.env.record(step)
        images = (snapshot_images(self.episode.env, manifest, cameras, mirror=self.episode.artifact_mirror)
                  if manifest["cameras"] else [])
        return ToolOutput(extra={"record_index": manifest.get("record_index", step),
            "state": state_for_model(manifest["state"]), "state_version": manifest["state_version"],
            "step": manifest["state"]["native_steps"], "snapshot_id": manifest["snapshot_id"],
            "image_cameras": [image.name for image in images],
            **snapshot_metadata(manifest, [image.name for image in images], mirror=self.episode.artifact_mirror),
            **self.robot_reference()}, images=images)

    def capture_scene(self, cameras=None):
        manifest = self.episode.env.capture(CaptureRequest(cameras=cameras))
        images = snapshot_images(self.episode.env, manifest, cameras, mirror=self.episode.artifact_mirror)
        return ToolOutput(extra={"snapshot_id": manifest["snapshot_id"],
            "state_version": manifest["state_version"], "state": state_for_model(manifest["state"]),
            "cameras": list(manifest["cameras"]), "image_cameras": [image.name for image in images],
            **snapshot_metadata(manifest, [image.name for image in images], mirror=self.episode.artifact_mirror),
            **self.robot_reference()}, images=images)

    def get_robot_status(self):
        measurement = self.episode.env.measure_state()
        arms = {}
        for description in self.episode.description.environment.arms:
            arm = measurement.state.arms[description.name]
            arms[description.name] = {
                "joint_angles_rad": dict(zip(description.joint_names, arm.joints, strict=True)),
                "control_pose": arm.control_pose.model_dump(mode="json"),
                "control_frame": description.control_frame,
                "gripper_opening": arm.gripper,
            }
        return ToolOutput(extra={
            "measured_at": measurement.measured_at,
            "state_version": measurement.state.state_version,
            "step": measurement.state.native_steps,
            "arms": round_physical(arms),
            **{name: round_physical(group.model_dump()) for name in ("base", "torso")
               if (group := getattr(measurement.state, name, None)) is not None},
        })

    def locate(self, **arguments):
        return locate(self.episode, perception=self.perception, **arguments)
