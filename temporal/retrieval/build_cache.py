"""Cache SAM2 feature grids for cross-patient retrieval."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from hydra import compose, initialize_config_module
from hydra.utils import instantiate
from tqdm import tqdm

from temporal.retrieval.features import SAM2FeatureEncoder
from temporal.training.runtime import register_omegaconf_resolvers


def _load_split_records(manifest_path: Path, dataset_name: str, split: str) -> list[dict]:
    records = []
    with manifest_path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record["dataset"] == dataset_name and record["split"] == split:
                records.append(record)
    assert records, f"no indexed {split} records for {dataset_name}"
    return records


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_cache(cfg):
    dataset_name = cfg.dataset.name
    base = Path(cfg.dataset.root) / "videos" / dataset_name
    manifest = Path(cfg.dataset.manifest)
    retrieval_root = Path(cfg.dataset.retrieval_root)
    retrieval_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg.device)
    model = instantiate(cfg.trainer.model)
    initialize = instantiate(cfg.trainer.checkpoint.model_weight_initializer)
    model = initialize(model=model).to(device).eval()
    encoder = SAM2FeatureEncoder(model, device, cfg.experiment.resolution, cfg.retrieval.feature_size)

    paths = []
    sources = {"video": {}}
    for split in ("train", "test"):
        records = _load_split_records(manifest, dataset_name, split)
        start = len(paths)
        paths.extend(base / record["image_path"] for record in records)
        sources["video"][split] = {
            "start": start,
            "stop": len(paths),
            "sample_ids": [record["sample_id"] for record in records],
        }

    batch_size = int(cfg.retrieval.batch_size)
    num_workers = int(cfg.retrieval.num_workers)
    features = None
    progress = tqdm(total=len(paths), desc=dataset_name, unit="image")
    start = 0
    for batch in encoder.iter_feature_batches(paths, batch_size, num_workers):
        stop = start + batch.shape[0]
        if features is None:
            # features: (N, C, H, W), CPU float16.
            features = torch.empty((len(paths), *batch.shape[1:]), dtype=batch.dtype)
        features[start:stop] = batch
        progress.update(stop - start)
        start = stop
    progress.close()
    payload = {
        "format": "sam2_spatial_v3",
        "dataset": dataset_name,
        "sources": sources,
        "features": features,
        "feature_size": int(cfg.retrieval.feature_size),
        "checkpoint": cfg.checkpoint,
        "identity": {
            "checkpoint_sha256": _file_sha256(Path(cfg.checkpoint)),
            "manifest_sha256": {"video": _file_sha256(manifest)},
            "resolution": int(cfg.experiment.resolution),
            "feature_size": int(cfg.retrieval.feature_size),
            "dataset": dataset_name,
        },
    }
    output_path = retrieval_root / f"{dataset_name}.pt"
    temporary_path = output_path.with_suffix(".pt.tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(output_path)
    print(f"{dataset_name}: {len(paths)} SAM2 feature grids -> {output_path}", flush=True)



def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("overrides", nargs="*", help="Hydra overrides")
    args = parser.parse_args()
    register_omegaconf_resolvers()
    with initialize_config_module("temporal.configs", version_base="1.2"):
        cfg = compose(config_name=args.config, overrides=args.overrides)
    build_cache(cfg)


if __name__ == "__main__":
    main()
