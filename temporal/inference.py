"""Predict one binary mask from ordered support pairs and an unannotated query."""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_module
from hydra.utils import instantiate
from PIL import Image

from temporal.data.batching import Episode, Frame, Object, collate_episodes
from temporal.training.runtime import register_omegaconf_resolvers


def make_episode(supports, query, transform):
    frames = []
    for i, (image_path, mask_path) in enumerate(supports):
        image = Image.open(image_path).convert("RGB")
        with Image.open(mask_path) as mask:
            if mask.mode != "L" or mask.size != image.size:
                raise ValueError(f"Expected an 8-bit grayscale mask matching {image_path}")
            # One binary support mask, (H, W), uint8 on CPU.
            segment = torch.from_numpy((np.asarray(mask) > 0).astype(np.uint8))
        if i == 0 and not segment.any():
            raise ValueError("The first support mask must contain the target")
        frames.append(Frame(data=image, objects=[Object(1, i, segment)]))

    # The last frame carries no query annotation.
    size = (query.height, query.width)
    empty = torch.zeros(size, dtype=torch.uint8)
    frames.append(Frame(data=query, objects=[Object(1, len(frames), empty)]))
    return transform(Episode(frames=frames, video_id=0, size=size))


@torch.inference_mode()
def predict(cfg, checkpoint, supports, query_path):
    if len(supports) != cfg.experiment.num_frames - 1:
        raise ValueError(f"Expected {cfg.experiment.num_frames - 1} ordered support pairs")
    query = Image.open(query_path).convert("RGB")
    transform = instantiate(cfg.transforms.validation_transforms[0])
    episode = make_episode(supports, query, transform)
    batch = collate_episodes([episode], source_name="query", max_num_objects=1)
    model = instantiate(cfg.trainer.model, use_mask_input_as_output_without_sam=True)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"], strict=True)
    model.to(cfg.device).eval()
    # Query logits: (1, 1, H, W). Resize before thresholding at the original grid.
    logits = model(batch.to(cfg.device))[-1]["pred_masks_high_res"].float()
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite query logits")
    native = F.interpolate(logits, size=(query.height, query.width), mode="bilinear", align_corners=False)
    return Image.fromarray((native[0, 0] > 0).byte().cpu().numpy() * 255)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--support", type=Path, nargs=2, action="append", required=True, metavar=("IMAGE", "MASK"))
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("overrides", nargs="*", help="Hydra overrides")
    args = parser.parse_args()
    register_omegaconf_resolvers()
    with initialize_config_module("temporal.configs", version_base="1.2"):
        cfg = compose(config_name=args.config, overrides=args.overrides)
    result = predict(cfg, args.checkpoint, args.support, args.query)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.save(args.output, format="PNG")


if __name__ == "__main__":
    main()
