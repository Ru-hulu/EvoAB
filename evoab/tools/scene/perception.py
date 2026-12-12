"""Calibrated pixel-depth geometry over immutable remote snapshots."""

from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw

from evoab.envs.protocol.contracts import RequestRejected
from evoab.envs.protocol.snapshots import CameraFrame
from evoab.tools.presentation import round_physical
from evoab.tools.scene.geometry import project_pixels
from evoab.tools.scene.pixels import geometry_for_model, image_size, row_col
from evoab.tools.toolkit import ImageAttachment, ToolOutput


def snapshot_images(client, manifest, cameras=None, *, mirror):
    del client
    available = manifest["cameras"]
    selected = list(available) if cameras is None else cameras
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(available):
        raise RequestRejected("Requested cameras must be distinct and available in the recorded snapshot")
    images = []
    for name in selected:
        ref = available[name]["rgb"]
        local = mirror.mirror_ref(ref)
        images.append(ImageAttachment(
            mirror.store.read_bytes(local["artifact_id"]),
            mime_type=ref.get("media_type") or local.get("media_type") or "image/png",
            name=name,
        ))
    return images


def snapshot_metadata(manifest, cameras, *, mirror):
    """Project only the attached image grids; never substitute live calibration."""
    return {
        "snapshot_id": manifest["snapshot_id"],
        "image_state_version": manifest["state_version"],
        "observation_path": str(mirror.local_path(manifest["manifest"])),
        "captured_at": manifest["captured_at"],
        "camera_calibration": {name: {
            "image_size": image_size(manifest["cameras"][name]["image_size"]),
            "intrinsic_K": manifest["cameras"][name].get("intrinsic_K"),
            "T_world_from_optical": manifest["cameras"][name].get("T_world_from_optical"),
            "image_path": str(mirror.local_path(manifest["cameras"][name]["rgb"])),
            **({"calibration": {key: value for key, value in manifest["cameras"][name]["calibration"].items()
                                if key in ("status", "source", "reason", "pixel_coordinates")}}
               if manifest["cameras"][name].get("calibration") else {}),
        } for name in cameras},
    }


def _frame_and_image(client, manifest, camera, *, mirror, load_depth=True):
    del client
    if camera not in manifest["cameras"]:
        raise RequestRejected(f"Camera {camera!r} is absent from the snapshot")
    item = manifest["cameras"][camera]
    rgb_data = mirror.store.read_bytes(mirror.mirror_ref(item["rgb"])["artifact_id"])
    with Image.open(BytesIO(rgb_data)) as image:
        rgb = np.asarray(image.convert("RGB"))
    depth = item.get("depth_m") if load_depth else None
    if depth is None:
        depth_data = None
    else:
        depth_data = mirror.store.read_bytes(mirror.mirror_ref(depth)["artifact_id"])
    frame = CameraFrame(
        rgb=rgb,
        depth_m=None if depth_data is None else np.load(BytesIO(depth_data), allow_pickle=False),
        intrinsic_K=None if item.get("intrinsic_K") is None else np.asarray(item["intrinsic_K"], dtype=float),
        T_world_from_optical=None if item.get("T_world_from_optical") is None else np.asarray(item["T_world_from_optical"], dtype=float),
        calibration=item.get("calibration"),
    )
    return frame, rgb_data


_BATCH_COLORS = (
    (255, 59, 48),    # red
    (52, 199, 89),    # green
    (0, 199, 255),    # cyan
    (255, 204, 0),    # yellow
    (255, 45, 165),   # magenta
    (255, 149, 0),    # orange
)


def _normalize_target_key(name: str) -> str:
    return " ".join(name.strip().lower().split())


def locate(episode, *, method, snapshot_id=None, camera=None, target=None, targets=None, points=None):
    """Localization cannot change the frozen scene or advance simulator state."""
    resolved_snapshot = snapshot_id if isinstance(snapshot_id, str) and snapshot_id.strip() else getattr(episode, "presented_snapshot_id", None)
    if not isinstance(resolved_snapshot, str) or not resolved_snapshot.strip():
        raise RequestRejected("snapshot_id is required when no current turn observation has been presented")
    snapshot_id = resolved_snapshot.strip()
    if method != "pixels":
        raise RequestRejected("method must be pixels")
    if target is not None:
        if not isinstance(target, str) or not target.strip():
            raise RequestRejected("target must be a nonempty string when provided")
        target = target.strip()
    if targets is None and target is None:
        raise RequestRejected("target is required for single-target pixels localization")
    cameras = {item.name: item for item in episode.description.environment.cameras}
    if camera not in cameras:
        raise RequestRejected("Select an available camera for pixels")
    depth_enabled = cameras[camera].has_depth and cameras[camera].has_calibration
    if not depth_enabled:
        raise RequestRejected("pixels is unavailable for this camera")
    if targets is not None:
        if points is not None or target is not None:
            raise RequestRejected("Supply either targets or top-level target+points for method=pixels, not both")
    elif points is None:
        raise RequestRejected("pixels requires points (with target) or targets")

    manifest = episode.env.snapshot(snapshot_id)
    mirror = episode.artifact_mirror
    frame, _ = _frame_and_image(episode.env, manifest, camera, mirror=mirror, load_depth=True)
    overlay = Image.fromarray(frame.rgb)
    common = {"snapshot_id": snapshot_id, "state_version": manifest["state_version"],
              "camera": camera, "method": method, "image_size": image_size(frame.rgb.shape[:2]),
              **({"target": target} if target is not None else {})}
    if targets is not None:
        if not isinstance(targets, list) or not 1 <= len(targets) <= 12:
            raise RequestRejected("targets must be a list of 1-12 {target, points} items")
        draw = ImageDraw.Draw(overlay)
        seen_keys: set[str] = set()
        results = []
        legend_parts = []
        for t_idx, item in enumerate(targets, 1):
            if not isinstance(item, dict):
                raise RequestRejected("Each targets entry must be a {target, points} object")
            item_target = item.get("target")
            item_points = item.get("points")
            if not isinstance(item_target, str) or not item_target.strip():
                raise RequestRejected("Each targets entry requires a nonempty target name")
            item_target = item_target.strip()
            norm_key = _normalize_target_key(item_target)
            if norm_key in seen_keys:
                raise RequestRejected(f"Duplicate target name in targets batch: {item_target!r}")
            seen_keys.add(norm_key)
            if not isinstance(item_points, list) or not 1 <= len(item_points) <= 4:
                raise RequestRejected(f"Target {item_target!r} requires 1-4 named pixel objects in points")
            pixels = [row_col(pt, frame.rgb.shape[:2]) for pt in item_points]
            geometry = geometry_for_model(project_pixels(frame, pixels))
            label = f"T{t_idx}"
            color = _BATCH_COLORS[(t_idx - 1) % len(_BATCH_COLORS)]
            for p_idx, (row, col) in enumerate(pixels, 1):
                draw.ellipse((col - 4, row - 4, col + 4, row + 4), outline=color, width=2)
                draw.text((col + 5, row), f"{label}.{p_idx}", fill=color, stroke_width=1, stroke_fill=(0, 0, 0))
            legend_parts.append(f"{label}={item_target!r}")
            results.append({
                "label": label,
                "target": item_target,
                "input_pixels": item_points,
                "geometry": geometry,
            })
        buffer = BytesIO()
        overlay.save(buffer, format="PNG")
        data = buffer.getvalue()
        ref = episode.artifacts.put_bytes(data, "image/png")
        height, width = frame.rgb.shape[:2]
        caption = (
            f"locate batch overlay: {', '.join(legend_parts)}, camera={camera!r}, "
            f"snapshot_id={snapshot_id!r}; width_px={width}, height_px={height}. "
            "Coordinates use the unchanged source image grid."
        )
        payload = {
            **common,
            "targets": results,
            "overlay": {"artifact_id": ref["artifact_id"], "caption": caption},
            "image_cameras": ["locate_overlay"],
            "message": "Markers are labeled T1.1, T2.1, ... matching targets[0..N-1] and each target's input_pixels list; x_px is horizontal, y_px is vertical. Depth validity does not verify object identity.",
        }
        return ToolOutput(extra=round_physical(payload), images=[ImageAttachment(data, name="locate_overlay", caption=caption)])

    if not isinstance(points, list) or not 1 <= len(points) <= 4:
        raise RequestRejected("pixels requires 1-4 named pixel objects in points")
    pixels = [row_col(point, frame.rgb.shape[:2]) for point in points]
    geometry = geometry_for_model(project_pixels(frame, pixels))
    draw = ImageDraw.Draw(overlay)
    for index, (row, col) in enumerate(pixels, 1):
        draw.ellipse((col - 4, row - 4, col + 4, row + 4), outline="red", width=2)
        draw.text((col + 5, row), str(index), fill="red", stroke_width=1, stroke_fill="white")
    payload = {**common, "geometry": geometry, "input_pixels": points,
               "message": "Numbered markers follow the input list: x_px is horizontal, y_px is vertical. Depth validity does not verify object identity."}
    buffer = BytesIO()
    overlay.save(buffer, format="PNG")
    data = buffer.getvalue()
    ref = episode.artifacts.put_bytes(data, "image/png")
    caption = _overlay_caption(target, camera, snapshot_id, frame)
    payload.update({"overlay": {"artifact_id": ref["artifact_id"], "caption": caption}, "image_cameras": ["locate_overlay"]})
    return ToolOutput(extra=round_physical(payload), images=[ImageAttachment(data, name="locate_overlay", caption=caption)])


def _overlay_caption(target, camera, snapshot_id, frame):
    height, width = frame.rgb.shape[:2]
    return (f"locate overlay: target={target!r}, camera={camera!r}, snapshot_id={snapshot_id!r}; "
            f"width_px={width}, height_px={height}. Coordinates use the unchanged source image grid.")
