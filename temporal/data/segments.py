"""Read uint8 class maps. Zero denotes background."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image


@lru_cache(maxsize=256)
def load_binary_segments(mask_path):
    with Image.open(mask_path) as mask:
        labels = np.asarray(mask)
    # Each object mask is a bool tensor of shape (H, W) on CPU.
    return {int(k): torch.from_numpy(labels == k) for k in np.unique(labels) if k != 0}


class PalettisedPNGSegmentLoader:
    def __init__(self, video_png_root):
        self.paths = {int(p.stem): p for p in Path(video_png_root).glob("*.png")}

    def load(self, frame_id):
        return load_binary_segments(self.paths[frame_id])
