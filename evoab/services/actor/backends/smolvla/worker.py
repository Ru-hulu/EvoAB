"""Isolated LeRobot inference process and array framing."""
from contextlib import redirect_stdout
from io import BytesIO
import json
import sys

import numpy as np

CAMERA_SLOTS = ("cam_high", "cam_left_wrist", "cam_right_wrist")

def write_array(stream, value):
    buffer = BytesIO()
    np.save(buffer, value, allow_pickle=False)
    payload = buffer.getvalue()
    stream.write(len(payload).to_bytes(8, "big"))
    stream.write(payload)


def read_array(stream):
    header = stream.read(8)
    if len(header) != 8:
        raise EOFError("Inference worker closed its stream; inspect its stderr above")
    size = int.from_bytes(header, "big")
    payload = stream.read(size)
    if len(payload) != size:
        raise EOFError("Incomplete array from RoboTwin or inference worker")
    return np.load(BytesIO(payload), allow_pickle=False)


def worker(checkpoint):
    import torch
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    output = sys.stdout.buffer
    with redirect_stdout(sys.stderr):
        torch.manual_seed(0)
        policy = SmolVLAPolicy.from_pretrained(str(checkpoint)).eval().to("cuda")
        pre, post = make_pre_post_processors(policy.config, pretrained_path=str(checkpoint))
        for line in sys.stdin.buffer:
            observation = {"task": json.loads(line), "observation.state": torch.from_numpy(read_array(sys.stdin.buffer)).float()}
            for slot in CAMERA_SLOTS:
                image = read_array(sys.stdin.buffer)
                observation[f"observation.images.{slot}"] = torch.from_numpy(image).permute(2, 0, 1).float() / 255
            with torch.inference_mode():
                actions = post(policy.predict_action_chunk(pre(observation)))[0].cpu().numpy()
            write_array(output, actions)
            output.flush()


if __name__ == "__main__":
    worker(sys.argv[1])
