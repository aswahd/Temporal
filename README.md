# Temporal

Temporal segments a target in a new patient from six annotated examples. The model learns from both cross-patient image sets and ordered slices from individual volumes.

**[Download the pretrained Temporal checkpoint (307 MiB)](https://github.com/aswahd/Temporal/releases/download/v0.1.0/temporal-latest-1121210.pt)** · [Release notes](https://github.com/aswahd/Temporal/releases/tag/v0.1.0) · [SHA-256 checksum](https://github.com/aswahd/Temporal/releases/download/v0.1.0/SHA256SUMS)

The mixed model uses SAM2.1 Hiera Base+ and was trained for 1,121,210 updates. This checkpoint is newer than the one evaluated in Table I of the manuscript. It contains model weights only. For inference, you can skip training, dataset indexing and retrieval cache preparation.

## Install

Use Python 3.10 or newer in a virtual environment. Install a compatible [PyTorch and torchvision pair](https://pytorch.org/get-started/locally/) for your hardware, then run the following commands.

```bash
git clone https://github.com/aswahd/Temporal.git
cd Temporal
python -m pip install -e .
```

## Run pretrained inference

Download and verify the weights from the repository root.

```bash
mkdir -p checkpoints
base=https://github.com/aswahd/Temporal/releases/download/v0.1.0
curl -fL "$base/temporal-latest-1121210.pt" -o checkpoints/temporal-latest-1121210.pt
curl -fL "$base/SHA256SUMS" -o checkpoints/SHA256SUMS
(cd checkpoints && sha256sum -c SHA256SUMS)
```

Choose six support images and a query image. Each support mask must be an 8-bit grayscale PNG with the same dimensions as its image. Use zero for background and a nonzero value for the same target in every mask. For a multiclass label map, extract the target class first.

Choose the supports yourself. The inference CLI uses the pairs in the order given and skips automatic retrieval. The first mask must contain the target. Later masks may be empty. Supply only the image for the query.

```bash
python -m temporal.inference -c example \
  --checkpoint checkpoints/temporal-latest-1121210.pt \
  --support support1.png mask1.png \
  --support support2.png mask2.png \
  --support support3.png mask3.png \
  --support support4.png mask4.png \
  --support support5.png mask5.png \
  --support support6.png mask6.png \
  --query query.png --output prediction.png
```

Replace the example paths with your files. The default is CUDA at 1024 × 1024. To run on CPU, append `device=cpu` to the command. The output is a binary PNG at the original query size, with values 0 and 255.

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

To try the pretrained model on these images, run the command below after downloading the Temporal weights.

```bash
s=data/videos/shapes
pairs=()
for pair in p0/0 p1/1 p2/2 p3/3 p0/4 p1/5; do
  pairs+=(--support "$s/images/training/$pair.png" "$s/labels/training/$pair.png")
done
python -m temporal.inference -c example --checkpoint checkpoints/temporal-latest-1121210.pt \
  "${pairs[@]}" --query "$s/images/test/p4/3.png" --output prediction.png device=cpu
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

## Train from SAM2.1

Training starts from the original SAM2.1 Base+ weights. Download them before building the retrieval cache.

```bash
mkdir -p checkpoints
curl -fL https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt \
  -o checkpoints/sam2.1_hiera_base_plus.pt
```

Edit [example.yaml](temporal/configs/example.yaml) to set paths, episode counts and learning rates. Paths are relative to your working directory. Use a CUDA GPU with bfloat16 support for training at full resolution.

### Index, retrieve and train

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

Maximal marginal relevance (MMR) compares spatial encoder features and balances query similarity against redundancy among supports. Only training images are eligible. Several supports may come from one patient, and the query patient's images are always excluded. The first support contains the target. During training, later visible objects receive prompts with probability 0.2. Validation Dice and IoU measure overlap on positive final queries.

To use the smoke-test checkpoint with the synthetic example, replace the checkpoint path with `runs/example/checkpoints/checkpoint.pt` and append `experiment.resolution=128` to the CPU inference command.

## Attribution

Temporal builds on [SAM 2](https://github.com/facebookresearch/sam2). The Base+ configuration disables object pointers and object presence scores. See [LICENSE](LICENSE) and [LICENSE-SAM2](LICENSE-SAM2) for the respective terms.
