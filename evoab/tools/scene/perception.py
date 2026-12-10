"""SAM inference and calibrated geometry over immutable remote snapshots."""

from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw

from evoab.envs.protocol.contracts import RequestRejected
from evoab.envs.protocol.snapshots import CameraFrame
from evoab.servers.perception.contracts import PointQuery, TextQuery
from evoab.tools.presentation import round_physical
from evoab.tools.scene.geometry import (
    mask_geometry_quality,
    project_mask,
    project_pixels,
)
from evoab.tools.scene.pixels import geometry_for_model, image_size, row_col
from evoab.tools.toolkit import ImageAttachment, ToolOutput
from evoab.tools.scene.triangulation import triangulate


def snapshot_images(client, manifest, cameras=None, *, mirror):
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


def locate(episode, *, perception, method, snapshot_id=None, camera=None, target=None, targets=None, prompt=None, point=None, points=None,
           observations=None, min_score=.2, correspondences=None, fit_table=False):
    """Localization cannot change the frozen scene or advance simulator state."""
    resolved_snapshot = snapshot_id if isinstance(snapshot_id, str) and snapshot_id.strip() else getattr(episode, "presented_snapshot_id", None)
    if not isinstance(resolved_snapshot, str) or not resolved_snapshot.strip():
        raise RequestRejected("snapshot_id is required when no current turn observation has been presented")
    snapshot_id = resolved_snapshot.strip()
    if target is not None:
        if not isinstance(target, str) or not target.strip():
            raise RequestRejected("target must be a nonempty string when provided")
        target = target.strip()
    resolved_target = target or (prompt.strip() if method == "segment" and isinstance(prompt, str) and prompt.strip() else None)
    if targets is not None and method != "pixels":
        raise RequestRejected("targets batch localization is only supported for method=pixels")
    if method == "triangulate" and resolved_target is None:
        raise RequestRejected("target is required for pixels and triangulate localization")
    if method == "pixels" and targets is None and resolved_target is None:
        raise RequestRejected("target is required for single-target pixels localization")
    cameras = {item.name: item for item in episode.description.environment.cameras}
    extended = episode.description.environment.metadata.get("scene_geometry", False)
    if (correspondences is not None or fit_table) and not extended:
        raise RequestRejected("Batch scene geometry is not declared")
    if method != "triangulate" and (correspondences is not None or fit_table):
        raise RequestRejected("Batch correspondences and plane fitting require triangulate")
    if method == "triangulate":
        if any(value is not None for value in (camera, prompt, point, points, targets)):
            raise RequestRejected("triangulate requires observations only, without single-camera arguments")
        if correspondences is not None:
            if observations is not None or not isinstance(correspondences, list) or not 1 <= len(correspondences) <= 64:
                raise RequestRejected("Provide 1-64 correspondences without observations")
            results = [_triangulate(episode, snapshot_id, item, cameras, target=resolved_target)
                       for item in correspondences]
            state_version = results[0].extra.get("state_version") if results else None
            payload = {"snapshot_id": snapshot_id, "method": method,
                       **({"state_version": state_version} if state_version is not None else {}),
                       **({"target": resolved_target} if resolved_target is not None else {}),
                       "points": [r.extra for r in results]}
            if fit_table:
                from .geometry import fit_plane
                if any(not r.extra["geometry"]["valid"] for r in results):
                    raise RequestRejected("Plane fitting requires valid correspondences")
                payload["table_plane"] = fit_plane([r.extra["geometry"]["point_xyz"] for r in results])
            return ToolOutput(extra=payload, images=[image for result in results for image in result.images])
        if fit_table:
            raise RequestRejected("Plane fitting requires a batch of correspondences")
        return _triangulate(episode, snapshot_id, observations, cameras, target=resolved_target)
    if observations is not None:
        raise RequestRejected("observations is only supported by triangulate")
    if camera not in cameras:
        raise RequestRejected("Select an available camera for segment or pixels")
    depth_enabled = cameras[camera].has_depth and cameras[camera].has_calibration
    if method == "segment":
        if points is not None or targets is not None or bool(prompt and prompt.strip()) == (point is not None):
            raise RequestRejected("segment requires exactly one nonempty prompt or point, and no points")
        if perception is None:
            raise RequestRejected("Segmentation requires a configured SAM service")
    elif method == "pixels":
        if not depth_enabled:
            raise RequestRejected("pixels is unavailable for this camera")
        if prompt is not None or point is not None:
            raise RequestRejected("pixels does not accept prompt or point")
        if targets is not None:
            if points is not None or target is not None:
                raise RequestRejected("Supply either targets or top-level target+points for method=pixels, not both")
        elif points is None:
            raise RequestRejected("pixels requires points (with target) or targets")
    else:
        raise RequestRejected("method must be segment, pixels or triangulate")
    manifest = episode.env.snapshot(snapshot_id)
    mirror = episode.artifact_mirror
    frame, image_data = _frame_and_image(episode.env, manifest, camera, mirror=mirror, load_depth=depth_enabled)
    overlay = Image.fromarray(frame.rgb)
    common = {"snapshot_id": snapshot_id, "state_version": manifest["state_version"],
              "camera": camera, "method": method, "image_size": image_size(frame.rgb.shape[:2]),
              **({"target": resolved_target} if resolved_target is not None else {})}
    if method == "pixels" and targets is not None:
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
    if method == "pixels":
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
    else:
        query = TextQuery(text=prompt) if point is None else PointQuery(point=row_col(point, frame.rgb.shape[:2]))
        result = perception.segment(image_data, query=query, min_score=min_score)
        if result.status != "matched":
            return ToolOutput(extra={**common, "found": False, "reason": result.reason, "score": round_physical(result.score)})
        mask = np.asarray(result.mask, dtype=bool)
        if mask.shape != frame.rgb.shape[:2] or not mask.any():
            raise RequestRejected("Matched mask must be nonempty and match the captured RGB grid")
        pixels = frame.rgb.copy()
        pixels[mask, 0] = 255
        pixels[mask, 1:] = (pixels[mask, 1:] * .5).astype(np.uint8)
        overlay = Image.fromarray(pixels)
        payload = {**common, "coordinate_order": "xyxy", "found": True,
                   "score": result.score, "box": result.box_xyxy}
        if depth_enabled:
            geometry = project_mask(frame, mask)
            quality = mask_geometry_quality(geometry, workspace_bounds=episode.description.environment.metadata.get("workspace_bounds"))
            payload.update(geometry=geometry_for_model(geometry), geometry_valid=quality["valid"], geometry_quality=quality)
    buffer = BytesIO()
    overlay.save(buffer, format="PNG")
    data = buffer.getvalue()
    ref = episode.artifacts.put_bytes(data, "image/png")
    caption = _overlay_caption(resolved_target, camera, snapshot_id, frame)
    payload.update({"overlay": {"artifact_id": ref["artifact_id"], "caption": caption}, "image_cameras": ["locate_overlay"]})
    return ToolOutput(extra=round_physical(payload), images=[ImageAttachment(data, name="locate_overlay", caption=caption)])


def _overlay_caption(target, camera, snapshot_id, frame):
    height, width = frame.rgb.shape[:2]
    return (f"locate overlay: target={target!r}, camera={camera!r}, snapshot_id={snapshot_id!r}; "
            f"width_px={width}, height_px={height}. Coordinates use the unchanged source image grid.")


def _triangulate(episode, snapshot_id, observations, cameras, *, target=None):
    if not isinstance(observations, list) or not 2 <= len(observations) <= min(3, len(cameras)):
        raise RequestRejected("triangulate requires 2-3 distinct camera observations")
    names = [item["camera"] for item in observations]
    if len(set(names)) != len(names) or not set(names) <= cameras.keys():
        raise RequestRejected("triangulate requires distinct available cameras")
    if any(not cameras[name].has_calibration for name in names):
        raise RequestRejected("triangulate requires cameras with calibration enabled")
    manifest = episode.env.snapshot(snapshot_id)
    frames = [_frame_and_image(episode.env, manifest, name, mirror=episode.artifact_mirror, load_depth=False)[0]
              for name in names]
    pixels = [row_col(item["pixel"], frame.rgb.shape[:2]) for item, frame in zip(observations, frames)]
    geometry = triangulate(frames, pixels)
    images, overlays = [], {}
    for name, frame, (row, col) in zip(names, frames, pixels):
        overlay = Image.fromarray(frame.rgb)
        draw = ImageDraw.Draw(overlay)
        draw.ellipse((col - 4, row - 4, col + 4, row + 4), outline="red", width=2)
        buffer = BytesIO()
        overlay.save(buffer, format="PNG")
        data = buffer.getvalue()
        caption = _overlay_caption(target, name, snapshot_id, frame)
        overlays[name] = {"artifact_id": episode.artifacts.put_bytes(data, "image/png")["artifact_id"],
                          "caption": caption, "image_size": image_size(frame.rgb.shape[:2])}
        images.append(ImageAttachment(data, name=f"triangulate_{name}", caption=caption))
    return ToolOutput(extra=round_physical({
        "method": "triangulate", "snapshot_id": snapshot_id, "state_version": manifest["state_version"],
        **({"target": target} if target is not None else {}),
        "observations": observations, "geometry": geometry,
        "overlays": overlays, "image_cameras": [image.name for image in images],
        "message": "Inspect both markers: geometric consistency does not verify that they depict the same physical point.",
    }), images=images)
