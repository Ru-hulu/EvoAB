"""Exercise episode stops with the real session, planner, scheduler and protocol client on CPU."""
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

from nanobot.llm_usage.types import LLMUsage
from nanobot.providers.base import LLMProvider, LLMResponse, ToolCallRequest
from PIL import Image

from evoab import AgentConfig, Session
from evoab.agent.models.catalog import ModelClient
from evoab.agent.models.provider import EpisodeProvider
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
    return LLMResponse(content=None, finish_reason="tool_calls", usage=LLMUsage.reported(input_tokens=8, output_tokens=3),
                       tool_calls=[ToolCallRequest(f"call-{i}", name, args) for i, (name, args) in enumerate(tools)])


FINISH = ("finish", {"status": "success", "summary": "The cup is on the tray."})
MOVE = ("move", {"max_steps": 1})
CHUNK = ("emit_eef_actions", {"actions": [[0, 0, 0, 1, 0, 0, 0, 0]] * 3, "note": "Hold position."})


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
        self.stack.enter_context(patch("evoab.agent.models.catalog.presets", return_value=[{"name": "fixture"}]))
        requests, responses = self.requests, self.responses

        class Provider(LLMProvider):
            def get_default_model(self):
                return "fixture"

            async def chat(self, **kwargs):
                requests.append(kwargs)
                response = responses.pop(0)
                return await response() if callable(response) else response

            chat_stream_with_retry = chat
            chat_with_retry = chat

        class Client(ModelClient):
            model, max_tokens, reasoning_effort = "fixture", 64, None
            preset, provider_name, temperature = "fixture", "fixture", 0.0
            context_window_tokens = 200_000

            def __init__(self, preset, *, reasoning_effort, control):
                self._loop = asyncio.new_event_loop()
                self._provider = EpisodeProvider(Provider(provider_name="fixture"), control)

            def close(self):
                self._loop.close()

        self.stack.enter_context(patch("evoab.agent.models.catalog.ModelClient", Client))

    def session(self, method="tools", *, agent=True):
        session = Session(config(recipe=method, agent=AgentConfig(model="fixture") if agent else None,
                                 output_dir=self.root, telemetry="off"))
        self.stack.callback(session.close)
        return session.start()

    def write_recipe(self, roles):
        path = self.root / "fixture.yaml"
        path.write_text(json.dumps({"id": "fixture", "label": "Fixture", "roles": roles,
                                    "loop": {"entry": "main"}}))
        return str(path)

    def test_confirmed_finish_skips_second_call_and_preserves_summary_and_score(self):
        self.responses.append(calls(FINISH, MOVE))
        session = self.session()
        result = session.run_agent()
        self.assertEqual((len(self.requests), len(self.wire.steps), len(self.wire.finishes)), (1, 0, 1))
        self.assertEqual(result.record["agent_message"], FINISH[1]["summary"])
        self.assertEqual((result.record["turns_used"], result.record["stop_reason"]), (1, "completion_claimed"))
        self.assertEqual((session._agent_result.tool_calls, session._agent_result.usage["total_tokens"]), (1, 11))
        self.assertIs(result.task_success, False)
        self.assertEqual(read_run_records(result.session_dir).native_outcome,
                         {"task_success": False, "stop_reason": "fixture_verdict"})
        rounds = (result.session_dir / "agent" / "rounds.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(row)["stop_reason"] for row in rounds], ["completion_claimed"])

    def test_code_finish_prevents_next_program(self):
        code = ("from evoab.agent.act.code import Robot\n"
                "with Robot() as robot:\n"
                "    robot.call('finish', status='success', summary='Checked in Python.')")
        self.responses.append(calls(("run_program", {"code": code}),
                                    ("run_program", {"code": "raise AssertionError('unexpected program')"})))
        result = self.session("code").run_agent()
        self.assertEqual((result.record["agent_message"], len(self.requests)), ("Checked in Python.", 1))
        self.assertEqual(len(list((result.session_dir / "scratch").glob("program_*.py"))), 1)

    def test_native_budget_failure_stops_same_batch(self):
        self.wire.info.environment.max_episode_steps = 1
        self.responses.append(calls(MOVE, MOVE))
        result = self.session().run_agent()
        self.assertEqual((len(self.requests), len(self.wire.steps), len(self.wire.finishes)), (1, 1, 1))
        self.assertEqual(result.record["stop_reason"], "episode_ended")
        self.assertIn("native step 1", result.record["agent_message"])
        self.assertIs(result.task_success, False)

    def test_oversized_fixed_context_stops_before_model_or_motion(self):
        with patch("evoab.agent.models.catalog.ModelClient.context_window_tokens", 128):
            result = self.session().run_agent()
        self.assertEqual((self.requests, self.wire.steps), ([], []))
        self.assertIn("exceeds the local context budget", result.record["error"])

    def test_native_ended_receipt_suppresses_followup(self):
        self.wire.native_end = 1
        self.wire.task_success = True
        self.responses.append(calls(MOVE, MOVE))
        result = self.session().run_agent()
        self.assertEqual((len(self.requests), len(self.wire.steps), result.task_success), (1, 1, True))
        self.assertEqual(result.record["stop_reason"], "episode_ended")

    def test_direct_chunk_stops_between_rows(self):
        self.wire.on_step = lambda: session.cancel()
        self.responses.append(calls(CHUNK))
        session = self.session("action")
        result = session.run_agent()
        self.assertEqual((len(self.requests), len(self.wire.steps), result.record["stop_reason"]), (1, 1, "cancelled"))
        record = json.loads((result.session_dir / "direct" / "calls.jsonl").read_text())
        self.assertEqual((record["horizon"], record["executed"][0]["step"]), (1, 1))

    def test_expired_format_repair_does_not_start_a_request(self):
        session = self.session("action")

        async def malformed():
            session._control.deadline = time.monotonic() - 1
            return LLMResponse(content="Malformed action output.")

        self.responses.append(malformed)
        result = session.run_agent()
        self.assertEqual((len(self.requests), self.wire.steps, result.record["stop_reason"]), (1, [], "timeout"))

    def test_mixed_action_stops_between_rows_and_before_next_tool(self):
        method = self.write_recipe({"main": {"act": ["tools", "action"]}})
        self.wire.native_end = 1
        self.responses.append(calls(CHUNK, MOVE))
        result = self.session(method).run_agent()
        self.assertEqual((len(self.requests), len(self.wire.steps), result.record["stop_reason"]), (1, 1, "episode_ended"))
        receipt = json.loads((result.session_dir / "direct" / "calls.jsonl").read_text())
        self.assertEqual((receipt["horizon"], receipt["stop_reason"]), (1, "episode_ended"))

    def delegate_recipe(self):
        return self.write_recipe({"main": {"act": ["tools"], "delegates": ["helper"]},
                                  "helper": {"act": ["tools"]}})

    def test_child_finish_stops_parent(self):
        self.responses.extend([calls(("delegate_helper", {"instruction": "Check the cup."}), MOVE), calls(FINISH)])
        result = self.session(self.delegate_recipe()).run_agent()
        self.assertEqual((len(self.requests), self.wire.steps, result.record["agent_message"]),
                         (2, [], FINISH[1]["summary"]))

    def test_child_text_returns_control_to_parent(self):
        self.responses.extend([calls(("delegate_helper", {"instruction": "Check the cup."})),
                               LLMResponse(content="Found it."), calls(FINISH)])
        result = self.session(self.delegate_recipe()).run_agent()
        self.assertEqual((len(self.requests), self.wire.steps, result.record["agent_message"]),
                         (3, [], FINISH[1]["summary"]))

    def test_normal_text_and_nonterminal_progress(self):
        self.responses.extend([calls(MOVE), LLMResponse(content="The next role can continue.")])
        result = self.session().run_agent()
        self.assertEqual((len(self.requests), len(self.wire.steps)), (2, 1))
        self.assertEqual(result.record["agent_message"], "The next role can continue.")

    def test_cancel_keeps_delayed_fourth_receipt_and_rejects_queued_move(self):
        session = self.session(agent=False)
        fourth, release = threading.Event(), threading.Event()

        def delay_fourth():
            if len(self.wire.steps) == 4:
                fourth.set()
                self.assertTrue(release.wait(5))

        self.wire.on_step = delay_fourth
        moving = session.tools.submit("move", {"max_steps": 8})
        try:
            self.assertTrue(fourth.wait(5))
            queued = session.tools.submit(*MOVE)
            session.cancel()
        finally:
            release.set()
        partial = moving.result(5)
        self.assertEqual((partial.action.executed, partial.action.complete), ("some", False))
        self.assertFalse(partial.extra["no_execution"])
        self.assertTrue(queued.result(5).extra["no_execution"])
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
        self.responses.append(calls(("move", {"max_steps": 4}), MOVE))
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

    def test_mixed_chunk_keeps_lost_row_unknown(self):
        method = self.write_recipe({"main": {"act": ["tools", "action"]}})
        session = self.session(method)
        def disconnect():
            session.cancel()
            raise TimeoutError("Lost action chunk receipt")
        self.wire.on_step = disconnect
        partial = session.tools.call(*CHUNK)
        self.assertEqual((partial.action.executed, partial.extra["execution_uncertain"]), ("unknown", True))
        session.finish()
        self.assertEqual(self.wire.lookups, [self.wire.steps[0]["identity"]["request_id"]])

    def test_deadline_during_multistep_move(self):
        session = self.session()
        def expire():
            session._control.deadline = time.monotonic() - 1
        self.wire.on_step = expire
        self.responses.append(calls(("move", {"max_steps": 4}), MOVE))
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
