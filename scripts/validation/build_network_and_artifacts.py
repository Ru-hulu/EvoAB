#!/usr/bin/env python3
"""Offline checks for shared CLI/Studio build network, reasoning efforts, and artifact layout."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evoab.apps.web.archive import ArchivedSnapshots
from evoab.apps.workbench import launcher
from evoab.apps.workbench.service import Workbench
from evoab.cli import build_parser
from evoab.config import REASONING_EFFORTS
from evoab.envs.docker.network import CHINA_MIRRORS, _probe_hub, _redact_proxy, resolve_build_network
from evoab.records.artifacts.store import ArtifactStore


class BuildNetworkTests(unittest.TestCase):
    def test_auto_forwards_verified_unauthenticated_proxies_per_protocol(self):
        probed: list[dict[str, str]] = []

        def probe(proxies: dict[str, str]) -> bool:
            probed.append(dict(proxies))
            return proxies.get("https") == "http://172.16.0.13:5848" or proxies.get("http") == "http://172.16.0.13:5848"

        net = resolve_build_network(
            {
                "http_proxy": "http://172.16.0.13:5848",
                "https_proxy": "http://172.16.0.13:5848",
                "no_proxy": "localhost,127.0.0.1",
            },
            probe=probe,
        )
        self.assertEqual(net.mode, "proxy")
        self.assertEqual(net.label, "host proxy (http://172.16.0.13:5848)")
        self.assertEqual(
            probed,
            [{"https": "http://172.16.0.13:5848"}, {"http": "http://172.16.0.13:5848"}],
        )
        args = net.docker_build_args()
        self.assertIn("https_proxy=http://172.16.0.13:5848", args)
        self.assertIn("http_proxy=http://172.16.0.13:5848", args)
        self.assertIn("no_proxy=localhost,127.0.0.1", args)
        self.assertEqual(net.build_vars, {})

    def test_drops_dead_http_proxy_when_only_https_proxy_passes(self):
        net = resolve_build_network(
            {
                "http_proxy": "http://127.0.0.1:7890",
                "https_proxy": "http://172.16.0.13:5848",
                "no_proxy": "localhost",
            },
            probe=lambda proxies: proxies.get("https") == "http://172.16.0.13:5848",
        )
        self.assertEqual(net.mode, "proxy")
        self.assertEqual(net.proxy_vars, {"https_proxy": "http://172.16.0.13:5848", "no_proxy": "localhost"})
        self.assertNotIn("http_proxy", net.proxy_vars)

    def test_verifies_http_proxy_independently_of_https_proxy(self):
        http_only_env = {
            "http_proxy": "http://172.16.0.13:5848",
            "no_proxy": "localhost",
        }
        direct = resolve_build_network(
            http_only_env,
            probe=lambda proxies: not proxies or proxies.get("http") == "http://172.16.0.13:5848",
        )
        self.assertEqual(direct.mode, "direct")
        self.assertEqual(direct.label, "public package and model hubs; HTTP proxy (http://172.16.0.13:5848)")
        self.assertEqual(direct.proxy_vars, {"http_proxy": "http://172.16.0.13:5848", "no_proxy": "localhost"})
        self.assertEqual(direct.build_vars, {})

        dead_https_env = {
            "http_proxy": "http://172.16.0.13:5848",
            "https_proxy": "http://127.0.0.1:7890",
            "no_proxy": "localhost",
        }
        mirrors = resolve_build_network(
            dead_https_env,
            probe=lambda proxies: proxies.get("http") == "http://172.16.0.13:5848",
        )
        self.assertEqual(mirrors.mode, "mirrors")
        self.assertEqual(
            mirrors.label,
            "mainland China mirrors (Tsinghua, hf-mirror); HTTP proxy (http://172.16.0.13:5848)",
        )
        self.assertEqual(mirrors.proxy_vars, {"http_proxy": "http://172.16.0.13:5848", "no_proxy": "localhost"})
        self.assertNotIn("https_proxy", mirrors.proxy_vars)
        self.assertEqual(mirrors.build_vars, CHINA_MIRRORS)

        custom = resolve_build_network(
            {
                "http_proxy": "http://172.16.0.13:5848",
                "HF_ENDPOINT": "https://mirror.example.com",
            },
            probe=lambda proxies: proxies.get("http") == "http://172.16.0.13:5848",
        )
        self.assertEqual(custom.mode, "custom")
        self.assertEqual(custom.proxy_vars, {"http_proxy": "http://172.16.0.13:5848"})
        self.assertEqual(custom.build_vars, {"HF_ENDPOINT": "https://mirror.example.com"})

    def test_malformed_ipv6_proxy_is_ignored_and_valid_ipv6_works(self):
        self.assertEqual(_redact_proxy("http://[::1"), "<redacted>")
        self.assertEqual(_redact_proxy("[::1"), "<redacted>")
        self.assertEqual(_redact_proxy("http://[::1]:8080"), "http://[::1]:8080")

        malformed = resolve_build_network(
            {"https_proxy": "http://[::1"},
            probe=lambda proxies: not proxies,
        )
        self.assertEqual(malformed.mode, "direct")
        self.assertEqual(malformed.proxy_vars, {})

        valid_ipv6 = resolve_build_network(
            {"https_proxy": "http://[::1]:8080"},
            probe=lambda proxies: proxies.get("https") == "http://[::1]:8080",
        )
        self.assertEqual(valid_ipv6.mode, "proxy")
        self.assertEqual(valid_ipv6.label, "host proxy (http://[::1]:8080)")
        self.assertEqual(valid_ipv6.proxy_vars, {"https_proxy": "http://[::1]:8080"})

    def test_skips_auto_probe_for_credentialed_proxy_and_redacts_all_forms(self):
        probed: list[dict[str, str]] = []

        def probe(proxies: dict[str, str]) -> bool:
            probed.append(dict(proxies))
            return not proxies

        auto = resolve_build_network(
            {"https_proxy": "http://alice:secret@proxy.example:8080"},
            probe=probe,
        )
        self.assertEqual(auto.mode, "direct")
        self.assertEqual(auto.proxy_vars, {})
        self.assertEqual(probed, [{}])

        with self.assertLogs("evoab.envs.docker.network", level="WARNING") as logs:
            forced_schemeless = resolve_build_network(
                {
                    "EVOAB_CONTAINER_BUILD_PROXY": "1",
                    "https_proxy": "alice:token@proxy.example:8080",
                },
                probe=lambda _: (_ for _ in ()).throw(AssertionError("probe should not run when forced")),
            )
        self.assertEqual(forced_schemeless.mode, "proxy")
        self.assertEqual(forced_schemeless.label, "host proxy (proxy.example:8080)")
        self.assertNotIn("alice", forced_schemeless.label)
        self.assertNotIn("token", forced_schemeless.label)
        warning_text = "\n".join(logs.output)
        self.assertIn("https_proxy", warning_text)
        self.assertNotIn("alice", warning_text)
        self.assertNotIn("token", warning_text)

        with self.assertNoLogs("evoab.envs.docker.network", level="WARNING"):
            resolve_build_network(
                {
                    "EVOAB_CONTAINER_BUILD_PROXY": "1",
                    "https_proxy": "http://proxy.example:8080",
                },
                probe=lambda _: (_ for _ in ()).throw(AssertionError("probe should not run when forced")),
            )

        self.assertEqual(_redact_proxy("http://alice:token@proxy.example:8080/x?k=v"), "http://proxy.example:8080/x")
        self.assertEqual(_redact_proxy("alice:token@proxy.example:8080"), "proxy.example:8080")
        self.assertEqual(_redact_proxy("alice:token@[::1]:8080"), "[::1]:8080")
        self.assertEqual(_redact_proxy("alice:token@bad:notaport"), "<redacted>")
        self.assertEqual(_redact_proxy("not a url"), "<redacted>")

    def test_probe_ignores_no_proxy_bypass_and_handles_http_redirect(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import os
        import socket
        import threading

        # Reserve an unused loopback port so the dead-proxy probe fails immediately.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            dead_port = sock.getsockname()[1]

        with patch.dict(os.environ, {"no_proxy": "huggingface.co", "NO_PROXY": "huggingface.co"}):
            self.assertFalse(_probe_hub({"https": f"http://127.0.0.1:{dead_port}"}))
            self.assertFalse(_probe_hub({"https": f"http://alice:secret@127.0.0.1:{dead_port}"}))

        class ProxyStub(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_HEAD(self):
                self.send_response(307)
                self.send_header("Location", "https://huggingface.co/api/health")
                self.end_headers()

        server = ThreadingHTTPServer(("127.0.0.1", 0), ProxyStub)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with patch.dict(os.environ, {"no_proxy": "huggingface.co", "NO_PROXY": "huggingface.co"}):
                self.assertTrue(_probe_hub({"http": f"http://127.0.0.1:{port}"}))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_ignores_dead_host_proxy_and_falls_back_to_direct_or_mirrors(self):
        dead_env = {"http_proxy": "http://127.0.0.1:7890", "https_proxy": "http://127.0.0.1:7890"}
        direct = resolve_build_network(dead_env, probe=lambda proxies: not proxies)
        self.assertEqual(direct.mode, "direct")
        self.assertEqual(direct.proxy_vars, {})
        self.assertEqual(direct.build_vars, {})

        mirrors = resolve_build_network(dead_env, probe=lambda _: False)
        self.assertEqual(mirrors.mode, "mirrors")
        self.assertEqual(mirrors.proxy_vars, {})
        self.assertEqual(mirrors.build_vars, CHINA_MIRRORS)
        self.assertIn(f"HF_ENDPOINT={CHINA_MIRRORS['HF_ENDPOINT']}", mirrors.docker_build_args())

    def test_explicit_proxy_and_mirror_overrides(self):
        forced = resolve_build_network(
            {"EVOAB_CONTAINER_BUILD_PROXY": "1", "https_proxy": "http://proxy:8080"},
            probe=lambda _: (_ for _ in ()).throw(AssertionError("probe should not run when forced")),
        )
        self.assertEqual(forced.mode, "proxy")

        disabled = resolve_build_network(
            {"EVOAB_CONTAINER_BUILD_PROXY": "0", "https_proxy": "http://proxy:8080"},
            probe=lambda proxies: not proxies,
        )
        self.assertEqual(disabled.mode, "direct")
        self.assertEqual(disabled.proxy_vars, {})

        custom = resolve_build_network(
            {"HF_ENDPOINT": "https://mirror.example.com"},
            probe=lambda _: (_ for _ in ()).throw(AssertionError("probe should not run with custom mirror")),
        )
        self.assertEqual(custom.mode, "custom")
        self.assertEqual(custom.build_vars, {"HF_ENDPOINT": "https://mirror.example.com"})

        with self.assertRaises(ValueError):
            resolve_build_network({"EVOAB_CONTAINER_BUILD_PROXY": "maybe"})

    def test_workbench_prepare_and_system_check_share_docker_network_resolver(self):
        with TemporaryDirectory() as directory:
            bench = Workbench(Path(directory))
            with patch("evoab.apps.workbench.benchmarks.start_setup", return_value=42) as start_setup:
                bench.prepare("libero")
                _, kwargs = start_setup.call_args
                self.assertNotIn("environment", kwargs)

            fake_net = resolve_build_network(
                {"https_proxy": "http://172.16.0.13:5848"},
                probe=lambda proxies: bool(proxies),
            )
            with patch("evoab.envs.docker.network.resolve_build_network", return_value=fake_net):
                report = bench.system_check()
            network_check = next(item for item in report["checks"] if item["key"] == "network")
            self.assertTrue(network_check["ok"])
            self.assertEqual(network_check["detail"], "host proxy (http://172.16.0.13:5848)")


class ReasoningEffortParityTests(unittest.TestCase):
    def test_cli_config_and_studio_share_one_reasoning_effort_list(self):
        self.assertEqual(launcher.REASONING_EFFORTS, REASONING_EFFORTS)
        parser = build_parser()
        run_parser = next(action.choices["run"] for action in parser._actions if getattr(action, "dest", None) == "command")
        effort_action = next(action for action in run_parser._actions if action.dest == "reasoning_effort")
        self.assertEqual(tuple(effort_action.choices), REASONING_EFFORTS)
        self.assertIn("minimal", REASONING_EFFORTS)
        self.assertIn("max", REASONING_EFFORTS)


class ArtifactLayoutTests(unittest.TestCase):
    def test_artifact_store_creates_subdirectories_lazily(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "run"
            store = ArtifactStore(root)
            try:
                self.assertFalse((root / "images").exists())
                self.assertFalse((root / "artifacts").exists())

                meta = store.put_json({"hello": "world"})
                path = store.local_path(meta["artifact_id"])
                self.assertTrue(path.is_file())
                self.assertTrue((root / "artifacts").is_dir())
                self.assertFalse((root / "images").exists())

                png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
                img_ref = store.put_bytes(png, "image/png")
                img_path = store.local_path(img_ref["artifact_id"])
                self.assertEqual(img_path.parent, root / "images")
                self.assertTrue(img_path.is_file())
            finally:
                store.close()

    def test_archived_snapshots_reads_flat_environment_store(self):
        with TemporaryDirectory() as directory:
            run_dir = Path(directory) / "run_001"
            env_dir = run_dir / "environment"
            store = ArtifactStore(env_dir)
            try:
                png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
                img_ref = store.put_bytes(png, "image/png")
                store.local_path(img_ref["artifact_id"])
                snap_ref = store.put_json({
                    "artifact_type": "environment_snapshot",
                    "schema_version": 2,
                    "episode_id": "ep-1",
                    "sampled_step": 0,
                    "captured_at": 1.0,
                    "cameras": {"front": {"rgb": img_ref}},
                })
                store.local_path(snap_ref["artifact_id"])
            finally:
                store.close()

            self.assertTrue((env_dir / "images").is_dir())
            self.assertTrue((env_dir / "artifacts").is_dir())
            self.assertFalse((env_dir / "artifacts" / "artifacts").exists())

            archive = ArchivedSnapshots(run_dir)
            archive.load(
                events=[],
                identity={"episode_id": "ep-1", "environment": {"metadata": {"image_recording_stride": 8}}},
            )
            self.assertEqual(len(archive.records), 1)
            key = archive.records[0]["cameras"]["front"]["path"]
            resolved = archive.path(key)
            self.assertIsNotNone(resolved)
            self.assertEqual(resolved.parent, env_dir / "images")


if __name__ == "__main__":
    unittest.main()
