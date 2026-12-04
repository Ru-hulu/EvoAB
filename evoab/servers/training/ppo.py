"""The PPO learner used by the RoboDojo training worker."""

from collections import Counter
from collections.abc import Callable
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

from .evaluation import EvaluationStart, Outcome
from .rollout import Rollout
from .settings import Sample, SampleBank


UPDATES_PER_BLOCK = 8


class TrainingRollouts(gym.Env):
    def __init__(self, rollout: Rollout):
        self.rollout = rollout
        space = rollout.binding.observation_space
        phases = len(rollout.stages)
        self.observation_space = gym.spaces.Box(
            np.concatenate((space.low.ravel(), np.zeros(phases))).astype(np.float32),
            np.concatenate((space.high.ravel(), np.ones(phases))).astype(np.float32),
        )
        self.action_space = rollout.binding.action_space
        self.start = 0
        self.bank: dict[str, tuple[Sample, ...]] = {}
        self.outcomes: Counter = Counter()
        self.reward_low = float("inf")
        self.reward_high = -float("inf")

    def configure(self, start: int, bank: SampleBank) -> None:
        self.start, self.bank = start, bank.training
        self.outcomes.clear()
        self.reward_low, self.reward_high = float("inf"), -float("inf")

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        scene = self.np_random.choice(list(self.bank))
        sample = self.bank[scene][self.np_random.integers(len(self.bank[scene]))]
        case = EvaluationStart(sample.scene_id, sample.sample_id, sample.reset_ref or "",
                               int(self.np_random.integers(2**32)))
        return self.rollout.reset(self.start, sample, case), {}

    def step(self, action):
        observation, reward, outcome = self.rollout.step(action)
        self.reward_low = min(self.reward_low, reward)
        self.reward_high = max(self.reward_high, reward)
        if outcome is not None:
            self.outcomes[outcome] += 1
        return observation, reward, outcome in {"success", "failure"}, outcome == "timeout", {}


class PPOLearner:
    def __init__(self, rollout: Rollout, *, seed: int, device: str, train_budget: Callable, update: Callable):
        self.rollout = rollout
        self.env = TrainingRollouts(rollout)
        self.model = PPO("MlpPolicy", self.env, seed=seed, device=device, ent_coef=0.003)
        self.train_budget = train_budget
        self.update = update

    def _record_steps(self, local_vars, global_vars) -> bool:
        if self.model.num_timesteps % 128 == 0:
            self.update(timesteps=self.model.num_timesteps)
        return True

    def train_block(self, start: int, bank: SampleBank) -> dict:
        self.env.configure(start, bank)
        # Evaluation resets the same native simulator. Start the next rollout
        # with a fresh reset while retaining the PPO weights and optimizer.
        self.model.set_env(self.env, force_reset=True)
        with self.train_budget():
            self.model.learn(total_timesteps=self.model.n_steps * UPDATES_PER_BLOCK,
                             reset_num_timesteps=False, callback=self._record_steps)
        return {"timesteps": self.model.num_timesteps, "outcomes": dict(self.env.outcomes),
                "min_reward": self.env.reward_low, "max_reward": self.env.reward_high}

    def evaluate(self, start: int, sample: Sample, case: EvaluationStart) -> tuple[EvaluationStart, Outcome, int]:
        observation = self.rollout.reset(start, sample, case)
        while True:
            action, _ = self.model.predict(observation, deterministic=True)
            observation, _, outcome = self.rollout.step(action)
            if outcome is not None:
                # reset() already checked the confirmed snapshot and its seed.
                return case, outcome, self.rollout.index

    def save(self, path: Path) -> None:
        temporary = path.with_name("policy.pending.zip")
        self.model.save(temporary)
        temporary.replace(path)

    def policy_format(self) -> dict:
        return {"algorithm": "ppo", "format": "stable_baselines3_zip", "observation": {
            "shape": list(self.env.observation_space.shape), "dtype": "float32",
            "stage_one_hot": [stage.stage_name for stage in self.rollout.stages]},
            "action": {"shape": list(self.env.action_space.shape), "dtype": str(self.env.action_space.dtype)}}
