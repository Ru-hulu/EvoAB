"""Serve fresh FLOWER action chunks through the shared actor service."""
import hashlib
import json
import subprocess
import sys

from evoab.services.actor.contracts import ActorInfo, NumericChunk
from evoab.services.actor.images import decode_image

from .config import CHECKPOINT_ID, CONFIG_SHA256, FLOWER_REVISION, NAME, actor_profile


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class FlowerBackend:
    def __init__(self, config):
        import torch

        root = config.native_root.resolve(strict=True)
        revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"], text=True,
        )
        if revision != FLOWER_REVISION or dirty:
            raise ValueError(f"Expected a clean FLOWER checkout at {FLOWER_REVISION}")
        checkpoint = config.checkpoint.resolve(strict=True)
        config_path = checkpoint.parent / "config.yaml"
        if _sha256(checkpoint) != config.checkpoint_sha256 or _sha256(config_path) != CONFIG_SHA256:
            raise ValueError("FLOWER CALVIN D checkpoint or config does not match the published snapshot")
        florence = config.florence_root.expanduser().resolve()
        if not (florence / "config.json").is_file():
            raise ValueError(f"Missing local Florence-2-large model files in {florence}")
        if config.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable in the FLOWER runtime")

        sys.path.insert(0, str(root))
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from safetensors.torch import load_file
        from torchvision.transforms import Compose

        self.torch = torch
        self.device = torch.device("cuda:0" if config.device == "cuda" else "cpu")
        self.cuda_devices = [0] if self.device.type == "cuda" else []
        self.seed = config.policy_rng_seed
        settings = OmegaConf.load(config_path)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            # The exported rotary buffers span 120 positions in this snapshot.
            model = instantiate(settings.model, vlm_path=str(florence), load_pretrained=False,
                                pretrained_model_path=None, query_seq_len=120)
        weights = {}
        for key, tensor in load_file(str(checkpoint)).items():
            # The upstream export names the Florence encoder, shared embedding and bias separately.
            key = key.replace("vlm.language_encoder.", "vlm.language_model.model.encoder.")
            key = key.replace("vlm.language_shared.", "vlm.language_model.model.shared.")
            key = key.replace("vlm.language_final_logits_bias", "vlm.language_model.final_logits_bias")
            weights[key] = tensor
        model.load_state_dict(weights)
        token_id = model.tokenizer.convert_tokens_to_ids("<Flow>")
        model.prompt_embeds = model.vlm.get_input_embeddings().weight[token_id].detach().view(1, 1, -1)
        del weights
        self.model = model.eval().to(self.device)
        self.transforms = {
            key: Compose(list(instantiate(settings.datamodule.transforms.val[key])))
            for key in ("rgb_static", "rgb_gripper")
        }
        identity = {"checkpoint": CHECKPOINT_ID, "checkpoint_sha256": config.checkpoint_sha256,
                    "runtime": revision, "config_sha256": CONFIG_SHA256, "device": config.device,
                    "policy_rng_seed": self.seed}
        self.info = ActorInfo(
            model=CHECKPOINT_ID, runtime=f"flower@{revision}", model_config_name=NAME,
            model_id=hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
            checkpoint_sha256=config.checkpoint_sha256, profile=actor_profile(), policy_rng_seed=self.seed,
        )

    def create_session(self):
        return self.torch.Generator(device=self.device).manual_seed(self.seed)

    def close_session(self, state):
        pass

    def predict_batch(self, requests):
        return [self._predict(work) for work in requests]

    def _predict(self, work):
        torch = self.torch
        rgb = {}
        for camera, image in work.observation.images.items():
            key = f"rgb_{camera}"
            pixels = torch.from_numpy(decode_image(image)).permute(2, 0, 1).unsqueeze(0)
            rgb[key] = self.transforms[key](pixels).unsqueeze(0).to(self.device)
        # FLOWER samples from PyTorch's default generator. Preserve independent episode streams.
        with torch.inference_mode(), torch.random.fork_rng(devices=self.cuda_devices):
            if self.cuda_devices:
                torch.cuda.set_rng_state(work.state.get_state(), self.device)
            else:
                torch.set_rng_state(work.state.get_state())
            actions = self.model({"rgb_obs": rgb}, {"lang_text": work.observation.instruction})
            state = torch.cuda.get_rng_state(self.device) if self.cuda_devices else torch.get_rng_state()
            work.state.set_state(state)
        return NumericChunk(actions=actions[0].float().cpu().tolist())

    def close(self):
        self.model = None
