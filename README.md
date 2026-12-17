# Temporal

Temporal learns to segment a target in a new patient from annotated examples. Training mixes two kinds of seven-frame episodes. In one, six images from other patients provide context for a query. In the other, the model follows a structure through ordered slices of one volume.

This repository contains the SAM2.1 Hiera Base+ implementation, training code, maximal marginal relevance (MMR) retrieval and single-query inference. It includes no patient data or trained Temporal weights.

## Install

Use Python 3.10 or newer in a virtual environment. Install a compatible [PyTorch and torchvision pair](https://pytorch.org/get-started/locally/) for your hardware. Run these commands from the repository root.

```bash
python -m pip install -e .
mkdir -p checkpoints
curl -fL https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt \
  -o checkpoints/sam2.1_hiera_base_plus.pt
```

Edit [example.yaml](temporal/configs/example.yaml) to set paths, episode counts and learning rates. Paths are relative to your working directory. The internal configuration defines the network and training defaults. Use a CUDA GPU with bfloat16 support for training at full resolution.

## Try a small dataset

This example draws a moving disk for each of five synthetic patients. It exercises the pipeline and does not measure clinical performance.

```bash
python - <<'PY'
from pathlib import Path
from PIL import Image, ImageDraw

for patient in range(5):
    split = "training" if patient < 4 else "test"
    for z in range(8):
        mask = Image.new("L", (160, 128))
        x = 28 + patient * 10 + 2 * z
        ImageDraw.Draw(mask).ellipse((x, 32, x + 48, 80), fill=1)
        image = mask.point(lambda k: 32 + 160 * k).convert("RGB")
        for folder, frame in [("images", image), ("labels", mask)]:
            path = Path("data/videos/shapes") / folder / split / f"p{patient}"
            path.mkdir(parents=True, exist_ok=True)
            frame.save(path / f"{z}.png")
PY
```

For your own data, replace `shapes` with your dataset name. Use one folder per patient and keep the training and test patients disjoint. Frame numbers give the slice order. Each frame has a matching 8-bit grayscale PNG label map with 0 for background and a consistent positive integer per class. Use an all-zero map when no target is present.

```text
data/videos/shapes/
  images/training/p0/0.png
  labels/training/p0/0.png
  ...
  images/test/p4/0.png
  labels/test/p4/0.png
```

For each query, provide at least six eligible training frames outside its patient, including one with the target. Ordered episodes additionally need seven slices with a valid start and end for a sampled class. With `dataset.video_episodes=0`, each patient can have just one frame.

## Index, retrieve and train

The following Bash commands run a two-update CPU smoke test at reduced resolution. For regular training, omit the smoke test and build the index and cache with no overrides. Use a new output directory when changing the training setup.

```bash
small=(device=cpu workers=0 experiment.resolution=128)
python -m temporal.preprocess.index -c example
python -m temporal.retrieval.build_cache -c example "${small[@]}"
python -m temporal.training.cli -c example "${small[@]}" \
  dataset.image_episodes=1 dataset.video_episodes=1 \
  experiment.total_optimizer_steps=2 experiment.warmup_optimizer_steps=0
```

For full training after rebuilding the cache at the configured resolution, omit the smoke-test overrides.

```bash
python -m temporal.training.cli -c example output=runs/mixed
python -m temporal.training.cli -c example dataset.video_episodes=0 output=runs/images
```

The index and retrieval cache live under `data/indexes`. Rebuild both after changing the dataset. Rebuild the cache after changing the encoder checkpoint or resolution. Training logs locally to TensorBoard and resumes from an existing `checkpoints/checkpoint.pt` in the chosen output directory.

MMR compares spatial encoder features and balances query similarity against redundancy among supports. Only training images are eligible. Several supports may come from one patient, and the query patient's images are always excluded. The first support contains the target. During training, later visible objects receive prompts with probability 0.2. Validation Dice and IoU measure overlap on positive final queries.

## Predict one mask

Use the trained checkpoint and the resolution used for training. Supply one binary mask per support for the same target, in presentation order. The first mask must be nonempty. Inference prompts all nonempty supports and never takes a query annotation.

```bash
s=data/videos/shapes
pairs=()
for pair in p0/0 p1/1 p2/2 p3/3 p0/4 p1/5; do
  pairs+=(--support "$s/images/training/$pair.png" "$s/labels/training/$pair.png")
done
python -m temporal.inference -c example --checkpoint runs/example/checkpoints/checkpoint.pt \
  "${pairs[@]}" --query "$s/images/test/p4/3.png" --output prediction.png \
  device=cpu experiment.resolution=128
```

The output is a binary PNG at the original query dimensions. This example supplies the six pairs explicitly. Training and validation retrieve them automatically.

## Attribution

Temporal builds on [SAM 2](https://github.com/facebookresearch/sam2). The Base+ configuration disables object pointers and object presence scores. See [LICENSE](LICENSE) and [LICENSE-SAM2](LICENSE-SAM2) for the respective terms.
