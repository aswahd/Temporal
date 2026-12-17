"""Spatial retrieval features from the segmentation model's SAM2 image encoder."""

from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision.transforms.v2 as vision_transforms
from PIL import Image
from torch.utils.data import DataLoader, Dataset


class _ImagePathDataset(Dataset):
    def __init__(self, paths: list[Path], transform):
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


def pointwise_similarity(features: torch.Tensor, query: torch.Tensor, chunk_size: int = 256) -> torch.Tensor:
    """Mean aligned cosine similarity over a spatial feature grid.

    features: (N, C, H, W), query: (C, H, W). Both are channel-normalized
    independently at every spatial location.
    """
    if features.ndim != 4 or query.ndim != 3 or features.shape[1:] != query.shape:
        raise ValueError(f"expected features (N,C,H,W) and query (C,H,W), got {features.shape} and {query.shape}")
    query = query.to(torch.float32)
    query_flat = query.reshape(-1)
    spatial_size = query.shape[1] * query.shape[2]
    scores = []
    for start in range(0, features.shape[0], chunk_size):
        # Flattening turns the aligned spatial dot product into one GEMV per
        # chunk, which is substantially faster on CUDA than elementwise ops.
        chunk = features[start : start + chunk_size].to(torch.float32).flatten(1)
        scores.append(chunk @ query_flat / spatial_size)
    return torch.cat(scores)


class SAM2FeatureEncoder:
    """Encode RGB images as compact, pointwise-normalized SAM2 feature grids."""

    def __init__(self, model: torch.nn.Module, device: torch.device, image_size: int, feature_size: int):
        self.model = model
        self.device = device
        self.feature_size = feature_size
        self.transform = vision_transforms.Compose(
            [
                vision_transforms.Resize((image_size, image_size), antialias=True),
                vision_transforms.ToImage(),
                vision_transforms.ToDtype(torch.float32, scale=True),
                vision_transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
        self.cache: dict[str, torch.Tensor] = {}

    @torch.inference_mode()
    def encode_image_batch(self, images: torch.Tensor) -> torch.Tensor:
        # images: (B, 3, H, W), CPU float32 from the retrieval DataLoader.
        images = images.to(self.device, non_blocking=self.device.type == "cuda")
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            feature = self.model.image_encoder(images)["vision_features"]
            feature = F.adaptive_avg_pool2d(feature, (self.feature_size, self.feature_size))
            feature = F.normalize(feature, dim=1)
        # feature: (B, C, feature_size, feature_size), device bfloat16/float32.
        return feature.to(device="cpu", dtype=torch.float16)

    def iter_feature_batches(self, paths: list[Path], batch_size: int, num_workers: int):
        loader = DataLoader(
            _ImagePathDataset(paths, self.transform),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=self.device.type == "cuda",
        )
        for images in loader:
            yield self.encode_image_batch(images)

    def encode_paths(self, paths: list[Path], batch_size: int) -> torch.Tensor:
        return torch.cat(list(self.iter_feature_batches(paths, batch_size, num_workers=0)))

    @torch.inference_mode()
    def encode_path(self, path: Path) -> torch.Tensor:
        key = str(path)
        if key not in self.cache:
            self.cache[key] = self.encode_paths([path], batch_size=1)[0]
        return self.cache[key]
