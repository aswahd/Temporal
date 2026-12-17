"""Index paired frames, using one directory per patient."""

import argparse
import json
from pathlib import Path

import numpy as np
from hydra import compose, initialize_config_module
from PIL import Image


def write_index(root, name, manifest):
    if not name or Path(name).name != name or name == "..":
        raise ValueError("Use a single dataset directory name")
    base = Path(root) / "videos" / name
    records = []
    patients = set()
    for split, folder in [("train", "training"), ("test", "test")]:
        images = base / "images" / folder
        labels = base / "labels" / folder
        cases = sorted(images.iterdir())
        if not cases or {p.name for p in cases} != {p.name for p in labels.iterdir()}:
            raise ValueError(f"Expected matching nonempty patient directories in {images} and {labels}")
        for case in cases:
            if case.name in patients:
                raise ValueError(f"Patient appears in both splits: {case.name}")
            patients.add(case.name)
            paths = sorted(case.glob("*.png"), key=lambda p: int(p.stem))
            masks = labels / case.name
            if not paths or {p.name for p in paths} != {p.name for p in masks.glob("*.png")}:
                raise ValueError(f"Expected matching image and mask files for {case}")
            if len({int(p.stem) for p in paths}) != len(paths):
                raise ValueError(f"Duplicate frame number in {case}")
            for path in paths:
                label = masks / path.name
                with Image.open(path) as image, Image.open(label) as mask:
                    if image.size != mask.size or mask.mode != "L":
                        raise ValueError(f"Expected a matching 8-bit grayscale mask at {label}")
                    width, height = image.size
                    classes = np.unique(np.asarray(mask))
                records.append(dict(
                    dataset=name, dataset_kind="video", split=split,
                    sample_id=f"{case.name}/{path.stem}", group_id=case.name,
                    sequence_id=case.name, frame_index=int(path.stem),
                    image_path=path.relative_to(base).as_posix(),
                    mask_path=label.relative_to(base).as_posix(),
                    label_ids=[str(k) for k in classes if k], height=height, width=width,
                ))
    output = Path(manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    print(f"Indexed {len(records)} frames from {len(patients)} patients in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("overrides", nargs="*", help="Hydra overrides")
    args = parser.parse_args()
    with initialize_config_module("temporal.configs", version_base="1.2"):
        cfg = compose(config_name=args.config, overrides=args.overrides)
    write_index(cfg.dataset.root, cfg.dataset.name, cfg.dataset.manifest)


if __name__ == "__main__":
    main()
