"""Serve a SmolVLA worker through the common actor API."""
import hashlib
import json
import os
import subprocess
from threading import Lock

import numpy as np

from evoab.services.actor.contracts import ActorInfo, NumericChunk
from evoab.services.actor.images import decode_image

from . import worker


class SmolVLABackend:
    def __init__(self, config):
        self.config = config
        with (config.checkpoint / "model.safetensors").open("rb") as weights:
            digest = hashlib.file_digest(weights, "sha256").hexdigest()
        if digest != config.checkpoint_sha256:
            raise ValueError("SmolVLA weight SHA-256 differs from the configured checkpoint")
        identity = config.model_dump_json(exclude={"worker_python", "checkpoint"})
        self.info = ActorInfo(model=config.model, runtime="lerobot_smolvla",
            model_id=hashlib.sha256(identity.encode()).hexdigest(), checkpoint_sha256=digest,
            model_config_name=config.model_config_name, profile=config.profile, policy_rng_seed=0)
        self._lock = Lock()
        self._process = None

    def create_session(self):
        with self._lock:
            if self._process is not None:
                raise RuntimeError("Only one SmolVLA session is supported")
            env = dict(os.environ)
            env.pop("PYTHONPATH", None)
            self._process = subprocess.Popen(
                [str(self.config.worker_python), worker.__file__, str(self.config.checkpoint)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env,
            )
            return self._process

    def predict_batch(self, requests):
        results = []
        for work in requests:
            try:
                with self._lock:
                    process = work.state
                    if process is not self._process or process.poll() is not None:
                        raise RuntimeError("SmolVLA worker is unavailable")
                    obs = work.observation
                    process.stdin.write((json.dumps(obs.instruction) + "\n").encode())
                    worker.write_array(process.stdin, np.asarray(obs.state, dtype=np.float32))
                    for camera in self.config.profile.cameras:
                        worker.write_array(process.stdin, decode_image(obs.images[camera]))
                    process.stdin.flush()
                    actions = worker.read_array(process.stdout)
                fields = self.config.profile.action_fields
                if actions.shape != (self.config.profile.action_horizon, len(fields)) or not np.isfinite(actions).all():
                    raise ValueError("SmolVLA returned an invalid action chunk")
                results.append(NumericChunk(actions=actions.tolist()))
            except Exception as error:
                results.append(error)
        return results

    def close_session(self, state):
        with self._lock:
            if state is None or state is not self._process:
                return
            state.terminate()
            try:
                state.wait(timeout=5)
            except subprocess.TimeoutExpired:
                state.kill()
                state.wait()
            finally:
                state.stdin.close()
                state.stdout.close()
                self._process = None

    def close(self):
        self.close_session(self._process)
