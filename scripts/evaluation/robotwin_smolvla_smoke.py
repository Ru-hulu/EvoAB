"""Check a RoboTwin SmolVLA checkpoint on the local inference device."""
import argparse
from pathlib import Path

import torch

from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Run in a terminal where PyTorch can access the NVIDIA GPU")
    checkpoint = str(args.checkpoint.resolve(strict=True))
    policy = SmolVLAPolicy.from_pretrained(checkpoint).eval().to("cuda")
    preprocess, postprocess = make_pre_post_processors(policy.config, pretrained_path=checkpoint)
    observation = {
        "task": "Beat the block with the hammer.",
        "observation.state": torch.zeros(14),
        **{
            f"observation.images.{camera}": torch.zeros(3, 480, 640)
            for camera in ("cam_high", "cam_left_wrist", "cam_right_wrist")
        },
    }
    with torch.inference_mode():
        actions = postprocess(policy.predict_action_chunk(preprocess(observation)))
    if tuple(actions.shape) != (1, policy.config.chunk_size, 14) or not torch.isfinite(actions).all():
        raise ValueError(f"Invalid RoboTwin action chunk: {tuple(actions.shape)}")
    print(f"SMOLVLA_SMOKE_OK shape={tuple(actions.shape)} "
          f"peak_cuda_reserved_mib={torch.cuda.max_memory_reserved() / 2**20:.0f}")


if __name__ == "__main__":
    main()
