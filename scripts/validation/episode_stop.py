"""Exercise episode stops with the real session, native OpenAI loop, executor and protocol client on CPU."""
from __future__ import annotations

import asyncio
import io
import json
import tempfile
import threading
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from evoab import AgentConfig, Session
from evoab.agent.client import Completion, OpenAIClient, ToolCallItem
from evoab.envs.protocol.client import EnvironmentClient
from evoab.envs.protocol.contracts import EnvironmentState
from evoab.records.artifacts.store import ArtifactStore
from evoab.records.artifacts.trajectory import read_run_records
from tool_composition import Environment, config


class EpisodeWire:
    """The simulated service executes a step once, even if the transport loses its reply."""

    def __init__(self):
        fixture = Environment("libero")
        self.info, self.initial = fixture.info, fixture.initial
        self.initial["state"] = EnvironmentState.model_validate(self.initial["state"]).model_dump(mode="json")
        self.info.environment.cameras[0].has_depth = False
        self.info.environment.cameras[0].has_calibration = False
        self.artifacts = ArtifactStore(root=None)
        png = io.BytesIO()
        Image.new("RGB", (8, 8)).save(png, format="PNG")
        rgb = self.artifacts.put_bytes(png.getvalue(), "image/png")
        self.initial.update(captured_at=0.0, cameras={"front": {"rgb": rgb, "image_size": [8, 8]}})
        self.initial["manifest"] = self.artifacts.put_json(self.initial)
        self.steps = []
        self.lookups = []
        self.finishes = []
        self.native_end = 0
        self.on_step = lambda: None
        self.receipt_status = "completed"
        self.task_success = False

    def request(self, method, path, body=None, **kwargs):
        if path == "info":
            result = self.info.model_dump(mode="json")
        elif path.startswith("records?"):
            result = self.initial
        elif path == "captures":
            state = self.steps[-1]["state_after"] if self.steps else self.initial["state"]
            result = dict(self.initial, state=state, state_version=state["state_version"],
                          snapshot_id=str(state["state_version"]), captured_at=time.time())
            result["manifest"] = self.artifacts.put_json(result)
        elif path.startswith("artifacts/"):
            return self.artifacts.read_bytes(path.removeprefix("artifacts/"))
        elif path == "steps":
            identity = json.loads(body)["identity"]
            before = len(self.steps)
            state = self.initial["state"]
            reply = {"identity": identity, "feedback": {"accepted": True},
                     "state_before": dict(state, native_steps=before, state_version=before),
                     "state_after": dict(state, native_steps=before + 1, state_version=before + 1,
                                         ended=before + 1 == self.native_end)}
            self.steps.append(reply)
            self.info.next_sequence += 1
            self.on_step()
            result = reply
        elif path.startswith("requests/"):
            request_id = path.removeprefix("requests/")
            self.lookups.append(request_id)
            reply = next(item for item in self.steps if item["identity"]["request_id"] == request_id)
            result = {"status": self.receipt_status, "identity": reply["identity"], "result": reply}
        elif path == "finish":
            payload = json.loads(body)["payload"]
            self.finishes.append(payload)
            result = {"outcome": {"task_success": self.task_success, "stop_reason": "fixture_verdict"}}
        else:
            raise AssertionError(f"Unexpected {method} {path}")
        return json.dumps(result).encode()


def calls(*tools):
    return Completion(
        content="",
        finish_reason="tool_calls",
        usage={"requests": 1, "input_tokens": 8, "output_tokens": 3, "total_tokens": 11},
        tool_calls=tuple(
            ToolCallItem(f"call-{i}", name, args, json.dumps(args))
            for i, (name, args) in enumerate(tools)
        ),
    )


FINISH = ("finish", {"status": "success", "summary": "The cup is on the tray."})
MOVE = ("move", {"targets": [{"arm": "arm", "pose": [0.05, 0.0, 0.0, 0.0, 0.0, 0.0]}], "max_steps": 1})


class Stops(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.wire = EpisodeWire()
        self.stack.callback(self.wire.artifacts.close)
        self.requests = []
        self.responses = []
        self.stack.enter_context(patch.object(EnvironmentClient, "_request", side_effect=self.wire.request))
        requests, responses = self.requests, self.responses

        class FakeClient(OpenAIClient):
            async def chat(self, messages, *, tools=None, tool_choice=None):
                async def _send():
                    requests.append({"messages": messages, "tools": tools})
                    response = responses.pop(0)
                    return await response() if callable(response) else response

                if self.control is not None:
                    return await self.control.model_call(_send)
                return await _send()

        self.stack.enter_context(patch("evoab.agent.loop.OpenAIClient", FakeClient))

    def session(self, *, agent=True):
        session = Session(config(agent=AgentConfig(model="fixture") if agent else None,
                                 output_dir=self.root))
        self.stack.callback(session.close)
        return session.start()

    def test_confirmed_finish_skips_second_call_and_preserves_summary_and_score(self):
        self.responses.append(calls(FINISH, MOVE))
        session = self.session()
        result = session.run_agent()
        self.assertEqual((len(self.requests), len(self.wire.steps), len(self.wire.finishes)), (1, 0, 1))
        self.assertEqual(result.record["agent_message"], FINISH[1]["summary"])
        self.assertEqual((result.record["turns_used"], result.record["stop_reason"]), (1, "completion_claimed"))
        self.assertEqual((session._agent_result.tool_calls, session._agent_result.usage["total_tokens"]), (1, 11))
        self.assertEqual(result.record["usage"]["total_tokens"], 11)
        self.assertIs(result.task_success, False)
        self.assertEqual(read_run_records(result.session_dir).native_outcome,
                         {"task_success": False, "stop_reason": "fixture_verdict"})
        rounds = (result.session_dir / "agent" / "rounds.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(row)["stop_reason"] for row in rounds], ["completion_claimed"])

    def test_native_budget_failure_stops_same_batch(self):
        self.wire.info.environment.max_episode_steps = 1
        self.responses.append(calls(MOVE, MOVE))
        result = self.session().run_agent()
        self.assertEqual((len(self.requests), len(self.wire.steps), len(self.wire.finishes)), (1, 1, 1))
        self.assertEqual(result.record["stop_reason"], "episode_ended")
        self.assertIn("native step 1", result.record["agent_message"])
        self.assertIs(result.task_success, False)

    def test_native_ended_receipt_suppresses_followup(self):
        self.wire.native_end = 1
        self.wire.task_success = True
        self.responses.append(calls(MOVE, MOVE))
        result = self.session().run_agent()
        self.assertEqual((len(self.requests), len(self.wire.steps), result.task_success), (1, 1, True))
        self.assertEqual(result.record["stop_reason"], "episode_ended")

    def test_normal_text_and_nonterminal_progress(self):
        self.responses.extend([calls(MOVE), Completion(content="The next role can continue.", finish_reason="stop")])
        result = self.session().run_agent()
        self.assertEqual((len(self.requests), len(self.wire.steps)), (2, 1))
        self.assertEqual(result.record["agent_message"], "The next role can continue.")

    def test_cancel_keeps_delayed_fourth_receipt_and_rejects_followup_move(self):
        session = self.session(agent=False)
        fourth, release = threading.Event(), threading.Event()
        results: dict[str, object] = {}

        def delay_fourth():
            if len(self.wire.steps) == 4:
                fourth.set()
                self.assertTrue(release.wait(5))

        def run_gripper():
            results["partial"] = session.tools.call("set_gripper", {"targets": [{"arm": "arm", "gripper": "open"}], "max_steps": 8})

        self.wire.on_step = delay_fourth
        worker = threading.Thread(target=run_gripper)
        worker.start()
        try:
            self.assertTrue(fourth.wait(5))
            session.cancel()
        finally:
            release.set()
        worker.join(timeout=5)
        self.assertFalse(worker.is_alive())
        partial = results["partial"]
        self.assertEqual((partial.action.executed, partial.action.complete), ("some", False))
        self.assertFalse(partial.extra["no_execution"])
        followup = session.tools.call(*MOVE)
        self.assertTrue(followup.extra["no_execution"])
        self.assertEqual(len({r["identity"]["request_id"] for r in self.wire.steps}), 4)
        self.assertEqual(len(self.wire.steps), 4)
        self.assertEqual(session._assembly.integration_session.episode.state.native_steps, 4)
        self.assertEqual(session.finish().record["stop_reason"], "cancelled")

    def lost_receipt(self, status):
        session = self.session()
        self.wire.receipt_status = status

        def disconnect():
            session.cancel()
            raise TimeoutError("The service accepted the command but its reply was lost.")

        self.wire.on_step = disconnect
        self.responses.append(calls(("move", {"targets": [{"arm": "arm", "pose": [0.2, 0.0, 0.0, 0.0, 0.0, 0.0]}], "max_steps": 4}), MOVE))
        result = session.run_agent()
        self.assertEqual((len(self.requests), len(self.wire.steps)), (1, 1))
        self.assertEqual(self.wire.lookups, [self.wire.steps[0]["identity"]["request_id"]])
        return result

    def test_lost_ack_reconciles_original_identity(self):
        result = self.lost_receipt("completed")
        self.assertEqual((result.accepted, len(self.wire.finishes)), (True, 1))
        self.assertEqual(result.record["stop_reason"], "cancelled")

    def test_unresolved_receipt_remains_unknown(self):
        result = self.lost_receipt("running")
        self.assertEqual((result.accepted, result.task_success, self.wire.finishes), (False, None, []))
        self.assertEqual(result.failure_category, "execution_uncertain")
        self.assertEqual(result.record["pending_request_id"], self.wire.lookups[0])

    def test_deadline_during_multistep_move(self):
        session = self.session()
        def expire():
            session._control.deadline = time.monotonic() - 1
        self.wire.on_step = expire
        self.responses.append(calls(("move", {"targets": [{"arm": "arm", "pose": [0.2, 0.0, 0.0, 0.0, 0.0, 0.0]}], "max_steps": 4}), MOVE))
        result = session.run_agent()
        self.assertEqual((len(self.requests), len(self.wire.steps), result.record["stop_reason"]), (1, 1, "timeout"))

    def test_cancel_stops_active_model_before_retry(self):
        session = self.session()

        async def waiting():
            session.cancel()
            await asyncio.sleep(0.1)
            self.fail("A retry started after cancellation")

        self.responses.append(waiting)
        result = session.run_agent()
        self.assertEqual((len(self.requests), self.wire.steps, result.record["stop_reason"]), (1, [], "cancelled"))

    def test_late_model_reply_cannot_dispatch_action(self):
        session = self.session()

        async def late():
            session.cancel()
            try:
                await asyncio.sleep(1)
            except asyncio.CancelledError:
                return calls(MOVE)

        self.responses.append(late)
        result = session.run_agent()
        self.assertEqual((len(self.requests), self.wire.steps, result.record["stop_reason"]), (1, [], "cancelled"))

    def test_deadline_during_model(self):
        session = self.session()
        session._control.deadline = time.monotonic() + 1

        async def waiting():
            await asyncio.sleep(2)
            self.fail("Model request continued past the deadline")

        self.responses.append(waiting)
        result = session.run_agent()
        self.assertEqual((len(self.requests), self.wire.steps, result.record["stop_reason"]), (1, [], "timeout"))

    def test_deadline_before_first_request(self):
        session = self.session()
        session._control.deadline = time.monotonic() - 1
        result = session.run_agent()
        self.assertEqual((self.requests, self.wire.steps, result.record["stop_reason"]), ([], [], "timeout"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
