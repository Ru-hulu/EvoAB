"""Check RL_SOP and LOOP with recorded fixtures and a stub learner."""

import asyncio
import json
import signal
import tempfile
import time
import unittest
from collections import Counter
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from evoab.agent.heartbeat import follow_jobs
from evoab.envs.custom import get_integration_spec
from evoab.records.artifacts.run import write_json_atomic
from evoab.runtime.episode import EpisodeControl
from evoab.servers.training import worker
from evoab.servers.training.jobs import TrainingProcess
from evoab.servers.training.settings import load_setting, split_banks
from evoab.tools.toolkit import Toolkit


TEMPLATE = Path(__file__).resolve().parents[2] / (
    "docs/agent_skills/environment-setting-code/assets/stack_bowls_place_bowl_RLSetting.json"
)

ADAPTER = '''
import numpy as np
from evoab.servers.training.evaluation import EvaluationStart
from evoab.servers.training.rollout import StageSignals

class Fixture:
    max_episode_steps = 5

    def __init__(self, setting):
        self.indices = {stage.stage_name: i for i, stage in enumerate(setting.stages)}

    def restore(self, scene, sample, snapshot, seed):
        self.index = (sample.sample_id - 1) // 1000
        return np.array([self.index]), EvaluationStart(scene.scene_id, sample.sample_id, sample.reset_ref or "", seed)

    def signals(self, stage):
        index = self.indices[stage.stage_name]
        return StageSignals(self.index == index, self.index == index + 1, False)

    def step(self, action):
        self.index += 1
        return np.array([self.index]), False, False

    def close(self):
        pass

def make_environment(setting):
    return Fixture(setting)
'''


class FixtureLearner:
    rounds: list[int] = []

    def __init__(self, rollout, **kwargs):
        self.rollout = rollout
        self.cases = Counter()

    def train_block(self, start, bank):
        self.rounds.append(start)
        self.cases.clear()
        return {"min_reward": 0, "max_reward": 1}

    def evaluate(self, start, sample, case):
        self.rollout.reset(start, sample, case)
        self.cases[start] += 1
        if self.rounds == [2, 1] and start == 2:
            return case, "timeout", start
        if self.cases[start] % 20 == 0:
            return case, "timeout", start
        while True:
            _, _, outcome = self.rollout.step(None)
            if outcome is not None:
                return case, outcome, self.rollout.index

    def save(self, path):
        path.write_bytes(b"fixture weights")

    def policy_format(self):
        return {"format": "fixture"}


class RLSOP(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()

    def prepare(self) -> Path:
        data = json.loads(TEMPLATE.read_text())
        data["status"] = "ready"
        data["state_format"]["source"] = "fixture"
        data["training"]["adapter"] = "adapter.py"
        for stage in data["stages"]:
            for row in stage["start_states"] + stage["terminal_states"]:
                row["reset_ref"] = "snapshot.json"
        (self.root / "adapter.py").write_text(ADAPTER)
        (self.root / "snapshot.json").write_text("{}")
        setting = self.root / "RLSetting.json"
        write_json_atomic(setting, data)
        return setting

    def test_fixed_scene_banks(self):
        setting = load_setting(self.prepare())
        left = split_banks(setting, 7)
        self.assertEqual(left, split_banks(setting, 7))
        for bank in left.values():
            holdout = {case.scene_id for _, case in bank.validation}
            self.assertEqual((len(holdout), len(bank.validation), len(bank.training)), (4, 200, 16))
            self.assertFalse(holdout.intersection(bank.training))

    def test_worker_retakes_the_later_stage_before_export(self):
        self.prepare()
        FixtureLearner.rounds.clear()
        ppo = ModuleType("evoab.servers.training.ppo")
        ppo.PPOLearner = FixtureLearner
        with patch.dict("sys.modules", {ppo.__name__: ppo}):
            code = worker.run(self.root, self.root, time.monotonic() + 30, 0.95, 7, "cpu")
        self.assertEqual(code, 0)
        self.assertEqual(FixtureLearner.rounds, [2, 1, 1, 0])
        status = json.loads((self.root / "progress.json").read_text())
        descriptor = json.loads(Path(status["model_description_path"]).read_text())
        self.assertEqual(descriptor["initial_state"]["entry_stage"], "align_above")
        self.assertTrue(Path(status["model_weights_path"]).is_file())
        self.assertEqual([score["success_rate"] for score in descriptor["evaluation"]["stages"].values()], [.95] * 3)

    def test_registered_tool_returns_first_and_loop_reports_rejected_draft(self):
        draft = self.root / "draft.json"
        draft.write_bytes(TEMPLATE.read_bytes())
        module = next(item for item in get_integration_spec().tool_modules if item.name == "rl_sop")
        selected = module.select(options={"settings_root": str(self.root)})
        session = SimpleNamespace(context=SimpleNamespace(session_dir=self.root))
        toolkit = Toolkit()
        toolkit.register_tools(module.create(session, selected.selection).get_tools())
        result = toolkit.execute_tool("RL_SOP", {"rl_setting_path": draft.name})
        self.assertEqual(result.extra["status"], "accepted")
        self.assertNotIn("model_weights_path", result.extra)
        events = []

        async def monitor():
            run = asyncio.get_running_loop().create_future()
            run.set_result(None)
            return await follow_jobs(run, toolkit.background_jobs, EpisodeControl(), events.append, interval=.05)

        terminal, = asyncio.run(monitor())
        self.assertEqual(terminal["status"], "failed")
        self.assertEqual(terminal["job_id"], result.extra["training_id"])
        self.assertNotIn("model_weights_path", terminal)
        self.assertEqual(events[-1].status, "failed")

    def test_exhausted_wall_clock_keeps_diagnostics_without_weights(self):
        write_json_atomic(self.root / "progress.json", {"status": "running", "phase": "training", "start_stage": "seat"})
        process = SimpleNamespace(returncode=-signal.SIGALRM, poll=lambda: -signal.SIGALRM)
        job = TrainingProcess(self.root, process, time.monotonic() - worker.TRAINING_SECONDS)
        result = job.read()
        self.assertEqual(result.status, "timed_out")
        self.assertIn("Five-hour", result.detail["error"])
        self.assertEqual(result.detail["diagnosis"]["evidence"]["stage_design"]["stage"], "seat")
        self.assertNotIn("model_weights_path", result.detail)

    def test_boundary_audit_identifies_terminal_and_reward_errors(self):
        self.prepare()
        ppo = ModuleType("evoab.servers.training.ppo")
        ppo.PPOLearner = FixtureLearner
        signals = "StageSignals(self.index == index, self.index == index + 1, False)"
        cases = {
            "terminal_state_sampling": "StageSignals(self.index == index, False, False)",
            "reward_design": "StageSignals(self.index == index, self.index == index + 1, False, float('nan'))",
        }
        for category, replacement in cases.items():
            with self.subTest(category=category), patch.dict("sys.modules", {ppo.__name__: ppo}):
                (self.root / "adapter.py").write_text(ADAPTER.replace(signals, replacement))
                with patch.object(worker.traceback, "print_exc"):
                    code = worker.run(self.root, self.root, time.monotonic() + 30, 0.95, 7, "cpu")
                status = json.loads((self.root / "progress.json").read_text())
                self.assertEqual((code, status["status"], status["diagnosis"]["cause"]), (1, "failed", category))
                self.assertNotIn("model_weights_path", status)


if __name__ == "__main__":
    unittest.main(verbosity=2)
