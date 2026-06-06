# UETrack AIC

This repository is a trimmed UETrack workspace for AIC/aerial RGB single-object tracking experiments. It keeps the UETrack model code, CLIP/text pathway, the `uetrack_small` experiment config, and adds convenience scripts for fine-tuning, inference, checkpoint slimming, and experiment configuration via YAML overrides.

The original repo is:

> [UETrack: A Unified and Efficient Framework for Single Object Tracking](https://arxiv.org/abs/2603.01412), CVPR 2026.

## Repository Structure

```text
.
|-- README.md
|-- setup.py                         # local environment setup and local.py generation
|-- requirements.txt                 # Python dependencies
|-- Dockerfile                       # CUDA/PyTorch image for training and inference
|-- docker-compose.yml               # Compose service with GPU, mounts, and shm settings
|-- .dockerignore
|-- docker/
|   `-- entrypoint.sh                # regenerates UETrack local.py files on container start
|-- experiments/
|   `-- uetrack/
|       |-- uetrack_small.yaml       # active experiment config (base YAML — never mutated)
|       |-- distill-on.yaml          # example: enable distillation
|       |-- distill-light.yaml       # example: low-weight distillation
|       |-- distill-heavy.yaml       # example: aggressive distillation
|       |-- distill-featnorm.yaml    # example: distill + feature normalization
|       `-- no-distill.yaml          # example: explicit baseline
|-- scripts/
|   |-- train.py                     # fine-tune uetrack_small (3 modes)
|   |-- infer.py                     # 6-mode inference (frames/video/manifest, eval/test)
|   `-- slim.py                      # RGB-only checkpoint slimming utility
|-- tracking/
|   |-- test.py                      # benchmark/evaluation launcher (legacy)
|   |-- train.py                     # upstream-style training launcher (legacy)
|   |-- analysis_results.py
|   |-- profile_model_uetrack.py
|   |-- create_default_local_file.py
|   `-- _init_paths.py
`-- lib/
    |-- config/uetrack/              # config loader and defaults
    |-- models/uetrack/              # UETrack model, encoder, decoder, CLIP pathway
    |-- train/
    |   |-- actors/                  # training actors and loss wiring
    |   |-- admin/                   # settings, local.py, tensorboard, multi-GPU helpers
    |   |-- data/                    # transforms, samplers, loaders, processing
    |   |-- dataset/                 # dataset adapters
    |   |-- data_specs/              # split files
    |   `-- trainers/                # trainer implementations
    |-- test/
    |   |-- tracker/                 # baseline and optimized tracker implementations
    |   |-- parameter/               # tracker parameter files
    |   |-- evaluation/              # benchmark dataset wrappers and runners
    |   |-- analysis/                # result extraction and plotting
    |   |-- utils/                   # test-time utilities
    |   |-- vot/                     # VOT integration
    |   `-- vot_rgb/                 # RGB VOT integration
    `-- utils/                       # boxes, losses, schedules, LMDB, misc helpers
```

Runtime/output folders are intentionally not versioned:

```text
data/                 # datasets
checkpoints/          # downloaded model checkpoints
results/              # inference outputs
uetrack_finetune/     # training outputs
slim_model/           # output from scripts/slim.py (final submission checkpoint)
test/tracking_results/
lib/train/admin/local.py
lib/test/evaluation/local.py
```

---

## Quick Start

```bash
# 1. Setup
conda create -n uetrack python=3.10 -y
conda activate uetrack
python setup.py
export PYTHONPATH=$(pwd):$(pwd)/lib/train:$PYTHONPATH

# 2. Download checkpoints
wget -P checkpoints https://huggingface.co/mostafaMKH/UETrack/resolve/main/checkpoints/uetrack_small_slim.pth.tar
wget -P checkpoints https://huggingface.co/mostafaMKH/UETrack/resolve/main/checkpoints/uetrack_small_pretrained.pth.tar
wget -P checkpoints https://huggingface.co/mostafaMKH/UETrack/resolve/main/checkpoints/sutrack_base.pth.tar

# 3. Train (single dataset, dry-run first)
python scripts/train.py \
  --train_dataset ./data/train \
  --val_dataset ./data/val \
  --checkpoint checkpoints/uetrack_small_pretrained.pth.tar \
  --teacher_checkpoint checkpoints/sutrack_base.pth.tar \
  --debug

# 4. Run inference (on a validation set)
python scripts/infer.py \
  --mode frames-eval \
  --dataset ./data/val \
  --checkpoint checkpoints/uetrack_small_slim.pth.tar \
  --tracker_name uetrack_opt

# 5. Slim a trained checkpoint
python scripts/slim.py uetrack_finetune/checkpoints/train/uetrack/uetrack_small/UETrack_ep0140.pth.tar
```

---

## Setup

### Local Setup (recommended for development)

Create an environment and run the setup script:

```bash
conda create -n uetrack python=3.10
conda activate uetrack
python setup.py
```

`setup.py` installs Python packages (including OpenAI CLIP), checks the repo structure, configures Python paths, and generates:

```text
lib/train/admin/local.py
lib/test/evaluation/local.py
```

For subsequent shells, keep the repo on `PYTHONPATH`:

```bash
export PYTHONPATH=/path/to/UETrack:/path/to/UETrack/lib/train:$PYTHONPATH
```

### Docker Setup

Build the image:

```bash
docker compose build
```

Open a shell:

```bash
docker compose run --rm uetrack
```

The container mounts `.` → `/workspace` and `./data` → `/data`, and runs as your host user. `local.py` is regenerated on every start. See the [Docker Reference](#docker-reference) section for more details.

---

## Data Format

### Dataset Sources

Training data combines MTC aerial SOT dataset partitions with optional custom datasets. Validation uses the aerial SOT validation split.

Training datasets available on Kaggle:

- `esraakhaled299/mtc-aerial-sot-training-p1`
- `esraakhaled299/mtc-aerial-sot-training-p2`
- `esraakhaled299/mtc-aerial-sot-training-p3`
- `esraakhaled299/mtc-aerial-sot-training-p4`
- `esraakhaled299/aerial-sot-training-frames`

Validation:

- `esraakhaled299/aerial-sot-validation-final`

### Sequence structure

All frame-based datasets use one folder per sequence:

```text
dataset_root/
  sequence_001/
    annotation          # one bbox per line: x y w h (commas or spaces)
    img00000001.jpg
    img00000002.jpg
    ...
  sequence_002/
    annotation
    img00000001.jpg
    ...
```

Video datasets use the same structure with `.mp4` instead of frame files.

Manifest-based inference uses a JSON file:

```json
{
  "train": {
    "dataset/sequence_001": {
      "video_path": "dataset/sequence_001/video.mp4",
      "annotation_path": "dataset/sequence_001/annotation",
      "n_frames": 200
    }
  },
  "public_lb": {
    "dataset/sequence_002": { ... }
  }
}
```

---

## Checkpoints

All checkpoints are hosted on [Hugging Face](https://huggingface.co/mostafaMKH/UETrack/tree/main/checkpoints).

| File | Use |
|------|-----|
| `uetrack_small_slim.pth.tar` | **Final submission checkpoint** — distilled, slimmed, RGB-only. Used for inference. |
| `uetrack_small_pretrained.pth.tar` | **Student init** — original UETrack weights. Used as starting point for fine-tuning. |
| `sutrack_base.pth.tar` | **Teacher** — SUTrack base checkpoint for knowledge distillation during training. |

```bash
mkdir -p checkpoints
wget --show-progress -q -P checkpoints \
  https://huggingface.co/mostafaMKH/UETrack/resolve/main/checkpoints/uetrack_small_slim.pth.tar
wget --show-progress -q -P checkpoints \
  https://huggingface.co/mostafaMKH/UETrack/resolve/main/checkpoints/uetrack_small_pretrained.pth.tar
wget --show-progress -q -P checkpoints \
  https://huggingface.co/mostafaMKH/UETrack/resolve/main/checkpoints/sutrack_base.pth.tar
```

Expected layout:

```text
checkpoints/
  uetrack_small_slim.pth.tar
  uetrack_small_pretrained.pth.tar
  sutrack_base.pth.tar
```

---

## Training (`scripts/train.py`)

The training script has **3 input modes** and accepts optional hyperparameter overrides plus experiment YAMLs for distillation config.

> **Always run with `--debug` first** — it prints the full plan without modifying anything.

### Mode 1: Single dataset (quick experiment)

```bash
python scripts/train.py \
  --train_dataset /path/to/train \
  --val_dataset   /path/to/val \
  --checkpoint    checkpoints/uetrack_small_pretrained.pth.tar \
  --teacher_checkpoint checkpoints/sutrack_base.pth.tar
```

Sampling ratio: `[1]` (always). Good for quick runs with one dataset.

### Mode 2: Full reproduction (5-partition, legacy)

This was used for the winning submission — all 5 MTC partitions with their original ratios:

```bash
python scripts/train.py \
  --p1     /path/to/mtc_sot_p1 \
  --p2     /path/to/mtc_sot_p2 \
  --p3     /path/to/mtc_sot_p3 \
  --p4     /path/to/mtc_sot_p4 \
  --frames /path/to/aerial_sot_frames \
  --val_dataset   /path/to/val \
  --checkpoint    checkpoints/uetrack_small_pretrained.pth.tar \
  --teacher_checkpoint checkpoints/sutrack_base.pth.tar
```

Ratios are fixed at `[2, 3, 1, 2, 3]` (matching the original submission config).

### Mode 3: Flexible N datasets (custom)

Use any number of datasets with custom sampling ratios:

```bash
python scripts/train.py \
  --datasets /path/ds1 /path/ds2 /path/ds3 \
  --ratios   2 3 1 \
  --val_dataset   /path/to/val \
  --checkpoint    checkpoints/uetrack_small_pretrained.pth.tar \
  --teacher_checkpoint checkpoints/sutrack_base.pth.tar
```

If `--ratios` is omitted, each dataset gets ratio `1`. The number of ratios must match the number of datasets.

### All modes support

#### Hyperparameter overrides

```bash
python scripts/train.py \
  --train_dataset /path/to/train \
  --val_dataset   /path/to/val \
  --checkpoint    checkpoints/uetrack_small_pretrained.pth.tar \
  --teacher_checkpoint checkpoints/sutrack_base.pth.tar \
  --seed 42 \
  --lr 2e-5 \
  --epochs 140 \
  --batch_size 16 \
  --lr_drop_epoch 301
```

#### Experiment YAML overrides

Experiment YAMLs let you toggle distillation, change loss weights, or adjust any config key without editing the base YAML or code:

```bash
python scripts/train.py \
  --datasets /path/p1 /path/p2 --ratios 2 3 \
  --val_dataset   /path/to/val \
  --checkpoint    checkpoints/uetrack_small_pretrained.pth.tar \
  --teacher_checkpoint checkpoints/sutrack_base.pth.tar \
  --experiment experiments/uetrack/distill-on.yaml
```

Available example experiment YAMLs at `experiments/uetrack/`:

| YAML | What it does |
|------|-------------|
| `distill-on.yaml` | Enable distillation with base YAML weights |
| `distill-light.yaml` | Low-weight distillation: `KD_WEIGHT=1.0`, `FEAT_WEIGHT=0.0005` |
| `distill-heavy.yaml` | Aggressive: `KD_WEIGHT=10.0`, `FEAT_WEIGHT=0.01`, `FEAT_HEAD_WEIGHT=5.0` |
| `distill-featnorm.yaml` | L2-normalize features before MSE: `DISTILL_FEAT_NORM=True`, `FEAT_WEIGHT=100.0` |
| `no-distill.yaml` | Explicit baseline — `DISTILL_ENABLED=False` |

You can combine `--experiment` with CLI flags (e.g. `--lr`, `--epochs`). CLI values take precedence over experiment YAML values.

> The base YAML (`experiments/uetrack/uetrack_small.yaml`) is **never modified** — all overrides are applied in-memory.

#### Dry-run (`--debug`)

Prints everything the script would do (checkpoint staging, `local.py` patching, config overrides) without touching any files:

```bash
python scripts/train.py \
  --datasets /path/ds1 /path/ds2 --ratios 1 2 \
  --val_dataset   /path/to/val \
  --checkpoint    checkpoints/uetrack_small_pretrained.pth.tar \
  --teacher_checkpoint checkpoints/sutrack_base.pth.tar \
  --experiment experiments/uetrack/distill-on.yaml \
  --debug
```

### Output

All training outputs are written under:

```text
uetrack_finetune/checkpoints/train/uetrack/uetrack_small/
```

Checkpoints are named `UETrack_ep{epoch:04d}.pth.tar` (e.g. `UETrack_ep0140.pth.tar`).

---

## Inference (`scripts/infer.py`)

6 modes: `frames-eval`, `frames-test`, `video-eval`, `video-test`, `manifest-eval`, `manifest-test`.

For best results use `--tracker_name uetrack_opt` (enables PSR hysteresis, EMA smoothing, search-and-rescue, and other inference-time optimizations used in the winning submission).

### Common flags

```text
--mode MODE           Required: one of the 6 modes
--dataset PATH        Required: path to dataset root
--checkpoint PATH     Required: path to .pth.tar
--tracker_name NAME   Default: uetrack_opt  (use --tracker_name uetrack for baseline)
--save_results PATH   Directory for per-sequence outputs (default: ./results)
```

### Frame-based datasets

```bash
# Evaluate (needs annotations → AUC, NormPrec)
python scripts/infer.py \
  --mode frames-eval \
  --dataset /path/to/val \
  --checkpoint checkpoints/uetrack_small_slim.pth.tar \
  --tracker_name uetrack_opt \
  --save_results ./results/val_eval

# Test (no annotations → predictions only)
python scripts/infer.py \
  --mode frames-test \
  --dataset /path/to/test \
  --checkpoint checkpoints/uetrack_small_slim.pth.tar \
  --tracker_name uetrack_opt \
  --save_results ./results/test
```

### Video datasets

```bash
python scripts/infer.py --mode video-eval --dataset /path/to/val \
  --checkpoint checkpoints/uetrack_small_slim.pth.tar --tracker_name uetrack_opt

python scripts/infer.py --mode video-test --dataset /path/to/test \
  --checkpoint checkpoints/uetrack_small_slim.pth.tar --tracker_name uetrack_opt \
  --save_results ./results/test
```

### Manifest modes

Manifest-eval samples sequences from the `train` split (stratified by dataset) and prints AUC + NormPrec:

```bash
python scripts/infer.py \
  --mode manifest-eval \
  --dataset /path/to/aic/root \
  --manifest /path/to/manifest.json \
  --checkpoint checkpoints/uetrack_small_slim.pth.tar \
  --tracker_name uetrack_opt \
  --n_eval_seqs 300 \
  --seed 42
```

Manifest-test runs the `public_lb` split and generates a submission CSV:

```bash
python scripts/infer.py \
  --mode manifest-test \
  --dataset /path/to/aic/root \
  --manifest /path/to/manifest.json \
  --checkpoint checkpoints/uetrack_small_slim.pth.tar \
  --tracker_name uetrack_opt \
  --output_csv submission.csv
```

---

## Checkpoint Slimming (`scripts/slim.py`)

Before final submission, slim a trained checkpoint by removing RGB-text components that aren't needed for RGB-only inference:

```bash
python scripts/slim.py /path/to/UETrack_epXXXX.pth.tar
```

Removes keys with prefixes: `text_encoder`, `adjust_layers`, `interface_text_proj`.

Output: `slim_model/uetrack_small_slim.pth.tar`

```
Original : 660.3 MB
Slim     : 305.9 MB
Reduction: 354.4 MB (53.7%)
```

---

## Docker Reference

Docker handles CUDA, OpenCV system dependencies, and `local.py` generation automatically. All the commands above work inside a container too — just prepend `docker compose run --rm uetrack`.

```bash
# Training (any mode)
docker compose run --rm uetrack python scripts/train.py \
  --train_dataset /data/train \
  --val_dataset /data/val \
  --checkpoint checkpoints/uetrack_small_pretrained.pth.tar \
  --teacher_checkpoint checkpoints/sutrack_base.pth.tar

# Inference
docker compose run --rm uetrack python scripts/infer.py \
  --mode frames-eval \
  --dataset /data/val \
  --checkpoint checkpoints/uetrack_small_slim.pth.tar \
  --tracker_name uetrack_opt

# Slimming
docker compose run --rm uetrack python scripts/slim.py \
  uetrack_finetune/checkpoints/train/uetrack/uetrack_small/UETrack_ep0140.pth.tar
```

### Build and run

```bash
docker compose build

docker compose run --rm uetrack
```

`docker-compose.yml` bind-mounts:

```text
.:/workspace
./data:/data
./checkpoints:/workspace/checkpoints
./results:/workspace/results
./uetrack_finetune:/workspace/uetrack_finetune
```

The container runs as your host user (`${UID:-1000}:${GID:-1000}`). Create output folders before training:

```bash
mkdir -p data checkpoints results uetrack_finetune
```

If training fails with `PermissionError`, fix ownership from a one-off root container:

```bash
docker compose run --rm --user root uetrack \
  chown -R "$(id -u):$(id -g)" /workspace/results /workspace/uetrack_finetune /workspace/data
```

Every container start regenerates `lib/train/admin/local.py` and `lib/test/evaluation/local.py`.

### Without Docker Compose

```bash
docker build -t uetrack-aic .

docker run --rm --gpus all --shm-size 16g -it \
  -v "$PWD":/workspace \
  -v "$PWD/data":/data \
  -v "$PWD/checkpoints":/workspace/checkpoints \
  -v "$PWD/results":/workspace/results \
  -v "$PWD/uetrack_finetune":/workspace/uetrack_finetune \
  uetrack-aic
```

---

## Optimized Tracker

`lib/test/tracker/uetrack_opt.py` subclasses the baseline `uetrack.py` tracker and adds inference-time optimizations:

- **PSR-based lost/recovery state** — hysteresis with peak-to-sidelobe ratio
- **Gated EMA box smoothing** — exponential moving average with area-based gating
- **Search-and-rescue** — search region expansion when confidence drops
- **Test-time augmentation** — multi-scale TTA (optional)
- **Adaptive window penalty** — dynamic windowing (optional)
- **Subpixel refinement** — sub-pixel peak localisation (optional)

Enable via `--tracker_name uetrack_opt` (default in the command examples above). All parameters are tunable through `cfg.TEST.OPT.*` in the config YAML.
