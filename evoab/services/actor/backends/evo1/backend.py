"""Adapt the Evo1 WebSocket inference protocol to the shared actor API."""
import hashlib
import json

import numpy as np

from evoab.services.actor.contracts import ActorInfo, NumericChunk
from evoab.services.actor.images import decode_image


def prepare_image(rgb):
    import cv2

    height, width = rgb.shape[:2]
    cropped_height, cropped_width = round(height * 2 / 3), round(width * 2 / 3)
    top, left = (height - cropped_height) // 2, (width - cropped_width) // 2
    rotated = rgb[::-1, ::-1]
    cropped = rotated[top:top + cropped_height, left:left + cropped_width]
    resized = cv2.resize(cropped, (448, 448), interpolation=cv2.INTER_LINEAR)
    return resized[:, :, ::-1].tolist()


class Evo1Backend:
    def __init__(self, config):
        self.config = config
        identity = config.model_dump_json(exclude={"upstream_url"})
        self.info = ActorInfo(model=config.model, runtime="evo1_ws",
            model_id=hashlib.sha256(identity.encode()).hexdigest(),
            checkpoint_sha256=config.checkpoint_sha256, model_config_name=config.model_config_name,
            profile=config.profile)

    def create_session(self):
        from websockets.sync.client import connect

        return connect(self.config.upstream_url, proxy=None, open_timeout=10, close_timeout=5,
                       max_size=100_000_000, ping_interval=None)

    def predict_batch(self, requests):
        if len(requests) != 1:
            raise ValueError("Evo1 supports one inference at a time")
        work = requests[0]
        try:
            obs = work.observation
            image = prepare_image(decode_image(obs.images[self.config.profile.cameras[0]]))
            empty = np.zeros((448, 448, 3), dtype=np.uint8).tolist()
            work.state.send(json.dumps({
                "image": [image, empty, empty], "state": obs.state, "prompt": obs.instruction,
                "image_mask": [1, 0, 0], "action_mask": [1] * 4 + [0] * 20,
                "arm_key": self.config.arm_key, "dataset_key": self.config.dataset_key,
            }))
            actions = np.asarray(json.loads(work.state.recv(timeout=120)), dtype=np.float32)
            if actions.shape != (50, 24) or not np.isfinite(actions[:, :4]).all():
                raise ValueError("Evo1 returned an invalid MetaWorld action chunk")
            return [NumericChunk(actions=actions[:, :4].tolist())]
        except Exception as error:
            return [error]

    def close_session(self, state):
        state.close()

    def close(self):
        pass
