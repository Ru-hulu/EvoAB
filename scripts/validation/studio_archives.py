"""Offline checks for relocated Studio launches and frame-only Direct recordings."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from evoab.apps.workbench.recordings import encode_video, sources, video_path
from evoab.apps.workbench.runs import _match_launches
from evoab.apps.workbench.service import Workbench


class ArchiveTests(unittest.TestCase):
    def test_archived_movie_without_a_result_is_listed_and_playable(self):
        import av

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            frames = []
            for index in range(2):
                path = root / f"sample{index}.png"
                Image.new("RGB", (16, 16), (index * 30, 0, 0)).save(path)
                frames.append((index / 5, path))
            source = video_path(frames, root / ".studio/video-cache")
            encode_video(frames, source)
            movie = root / "old-run/videos/front.mp4"
            movie.parent.mkdir(parents=True)
            movie.write_bytes(source.read_bytes())

            bench = Workbench(root)
            run, = bench.runs()
            self.assertEqual((run["id"], run["status"]), ("old-run", "unverified"))
            self.assertFalse(bench.trace(run["id"])["live"])
            track = sources(bench.run_dir(run["id"]), runs_root=root)["videos/front.mp4"]
            with av.open(str(track)) as video:
                self.assertEqual(len(list(video.decode(video=0))), 2)

    def test_monitor_applies_its_studio_policy_to_originals(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from fastapi.testclient import TestClient
        from evoab.apps.web.server import create_monitor_app

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            path = root / "camera.png"
            Image.new("RGB", (640, 400), (20, 50, 80)).save(path)
            reader = SimpleNamespace(root=root, refresh=lambda: {"frames": [{"path": path.name}]},
                                     preview_image=lambda _: None, archive=SimpleNamespace(path=lambda _: None))
            collection = SimpleNamespace(reader=lambda _: reader)
            policy = Mock()
            route = "/api/runs/r/media/camera.png"
            with TestClient(create_monitor_app(collection, authorize_original=policy)) as client:
                preview = client.get(route, params={"width": 320})
                self.assertEqual((preview.status_code, preview.headers["content-type"]), (200, "image/jpeg"))
                policy.assert_not_called()
                self.assertEqual(client.get(route).content, path.read_bytes())
                policy.assert_called_once()
            with TestClient(create_monitor_app(collection)) as standalone:
                self.assertEqual(standalone.get(route).content, path.read_bytes())

    def test_a_root_name_can_also_be_a_nested_run_directory(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            flat, nested = root / "r", root / "runs/r"
            flat.mkdir()
            nested.mkdir(parents=True)
            directories = {"flat": flat, "nested": nested}
            launch = {"launch_id": "L", "run_dir": "/old/runs/r"}
            matched, pending = _match_launches(root, directories, [launch])
            self.assertEqual((matched, pending), ({}, []))
            anchored = {**launch, "output_root": "/old/runs"}
            self.assertEqual(_match_launches(root, directories, [anchored]), ({flat: anchored}, []))
            current = {**launch, "run_dir": str(nested)}
            self.assertEqual(_match_launches(root, directories, [current]), ({nested: current}, []))

    def test_play_a_finalized_direct_run_with_only_camera_frames(self):
        import av

        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            run = root / "episode"
            direct = run / "direct"
            direct.mkdir(parents=True)
            (run / "result.json").write_text('{"task_success":true}')
            (direct / "policy.json").write_text('{"control_hz":10}')
            with (direct / "frames.jsonl").open("w") as stream:
                for step in range(3):
                    path = direct / f"frame-{step}.png"
                    Image.new("RGB", (32, 24), (step * 30, 0, 0)).save(path)
                    stream.write(json.dumps({"step": step, "images": {"front": str(path.relative_to(run))}}) + "\n")
            frames = sources(run, runs_root=root)["front"]
            self.assertEqual([at for at, _ in frames], [0., .1, .2])
            output = video_path(frames, root / "cache")
            encode_video(frames, output)
            with av.open(str(output)) as movie:
                self.assertEqual(len(list(movie.decode(video=0))), 3)


if __name__ == "__main__":
    unittest.main()
