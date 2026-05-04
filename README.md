# UETrack AIC Fork

This repository is a trimmed UETrack workspace for AIC/aerial single-object tracking experiments. It keeps the UETrack model code, CLIP/text pathway, the `uetrack_small` experiment config, and adds convenience scripts for setup, fine-tuning, inference, checkpoint slimming, and an optional optimized tracker.

The upstream project is:

> [UETrack: A Unified and Efficient Framework for Single Object Tracking](https://arxiv.org/abs/2603.01412), CVPR 2026.

## Current Layout

Important files in this fork:

```text
setup.py                         # install/check repo/generate local.py files
scripts/train.py                 # fine-tune uetrack_small
scripts/infer.py                 # standalone frames/video/manifest inference
scripts/slim.py                  # optional RGB-only checkpoint slimming utility
tracking/test.py                 # benchmark/evaluation launcher
tracking/analysis_results.py     # print benchmark metrics
experiments/uetrack/uetrack_small.yaml
lib/test/tracker/uetrack.py      # baseline tracker
lib/test/tracker/uetrack_opt.py  # optional optimized tracker subclass
lib/test/parameter/uetrack_opt.py
```

The old root-level `train.py`, `infer.py`, and `slim.py` were moved into `scripts/`. The old RGB-D/RGB-T/RGB-E workspace launchers and the `uetrack_base` / `uetrack_tiny` configs are no longer part of this trimmed tree.

## Install

Create an environment and run the setup script from the repo root:

```bash
conda create -n uetrack python=3.10
conda activate uetrack
python setup.py
```

`setup.py` installs the Python packages, including OpenAI CLIP, checks that the trimmed repo structure is present, configures Python paths for the current process, and generates:

```text
lib/train/admin/local.py
lib/test/evaluation/local.py
```

For later shells, keep the repo on `PYTHONPATH`:

```bash
export PYTHONPATH=/path/to/UETrack:$PYTHONPATH
```

## Data

The custom training script expects frame-folder datasets with one sequence per folder:

```text
dataset_root/
  sequence_001/
    annotation
    img00000001.jpg
    img00000002.jpg
    ...
  sequence_002/
    annotation
    img00000001.jpg
    ...
```

`annotation` should contain one bounding box per line:

```text
x y w h
```

Commas are also accepted by the helper readers.

For AIC manifest inference/evaluation, use a dataset root containing the files referenced by `manifest.json`. The manifest modes in `scripts/infer.py` expect entries with:

```text
video_path
annotation_path
n_frames
```

If you use `tracking/test.py` with `--dataset_name aic`, add these paths to `lib/test/evaluation/local.py` after running setup:

```python
settings.aic_dataset_path = '/path/to/aic/root'
settings.aic_manifest_path = '/path/to/aic/root/manifest.json'
settings.aic_frames_path = '/path/to/aic/frames'
```

## Training

Before training, download the student and teacher checkpoints into a local `checkpoints/` folder. In a Kaggle notebook cell:

```python
mkdir -p checkpoints
wget -c --show-progress -P checkpoints https://huggingface.co/kangben258/UETrack/resolve/main/uetrack/pretrained_models/sutrack_b/SUTRACK_ep0300.pth.tar

wget -c --show-progress -P checkpoints https://huggingface.co/kangben258/UETrack/resolve/main/uetrack/checkpoints/uetrack_small.tar
```


Fine-tune `uetrack_small` with:

```bash
python scripts/train.py \
  --train_dataset /path/to/train \
  --val_dataset /path/to/val \
  --checkpoint checkpoints/uetrack_small.tar \
  --teacher_checkpoint checkpoints/SUTRACK_ep0300.pth.tar
```

Optional overrides:

```bash
python scripts/train.py \
  --train_dataset /path/to/train \
  --val_dataset /path/to/val \
  --checkpoint checkpoints/uetrack_small.tar \
  --teacher_checkpoint checkpoints/SUTRACK_ep0300.pth.tar \
  --seed 42 \
  --lr 2e-5 \
  --epochs 140 \
  --batch_size 16
```

The script stages checkpoints into the repo-style training layout, patches `local.py` with the train/validation paths, updates `experiments/uetrack/uetrack_small.yaml`, and launches `lib/train/run_training.py`.

Training outputs are written under:

```text
uetrack_finetune/checkpoints/train/uetrack/uetrack_small/
```

## Standalone Inference

Use `scripts/infer.py` for direct inference on frame folders, videos, or AIC-style manifests.

This helper applies the RGB-only Fast-iTPN concatenation patch at startup and disables multimodal language in the runtime config. Use `tracking/test.py` for config-driven evaluation when you want to follow the YAML CLIP/text settings.

Available modes:

```text
frames-eval
frames-test
video-eval
video-test
manifest-eval
manifest-test
```

Examples:

```bash
python scripts/infer.py \
  --mode frames-eval \
  --dataset /path/to/val_frames \
  --checkpoint /path/to/UETrack_epXXXX.pth.tar \
  --save_results ./results/frames_eval
```

```bash
python scripts/infer.py \
  --mode manifest-test \
  --dataset /path/to/aic/root \
  --manifest /path/to/aic/root/manifest.json \
  --checkpoint /path/to/UETrack_epXXXX.pth.tar \
  --save_results ./results/public_lb \
  --output_csv submission.csv
```

To run the optimized tracker in standalone inference, set the tracker name directly:

```bash
python scripts/infer.py \
  --mode manifest-test \
  --dataset /path/to/aic/root \
  --manifest /path/to/aic/root/manifest.json \
  --checkpoint /path/to/UETrack_epXXXX.pth.tar \
  --tracker_name uetrack_opt \
  --tracker_param uetrack_small \
  --output_csv submission.csv
```

## Benchmark Evaluation

Use `tracking/test.py` for repo-style evaluation datasets:

```bash
python tracking/test.py uetrack uetrack_small --dataset_name aic --threads 2
python tracking/analysis_results.py
```

Use the optimized tracker with `--use_opt`:

```bash
python tracking/test.py uetrack uetrack_small --dataset_name aic --threads 2 --use_opt
python tracking/analysis_results.py
```

`--use_opt` rewrites `uetrack` to `uetrack_opt`, so this is equivalent to:

```bash
python tracking/test.py uetrack_opt uetrack_small --dataset_name aic --threads 2
```

Other registered evaluation dataset names include:

```text
uav
nfs
lasot
lasot_extension_subset
trackingnet
got10k_test
got10k_val
otb99_lang
tnl2k
aerial_sot_ds1
aerial_sot_ds2
aicstyle_ds3
```

## Optimized Tracker

`lib/test/tracker/uetrack_opt.py` subclasses the baseline UETrack tracker and adds optional tracking-time logic:

- PSR-based lost/recovery state
- gated EMA box smoothing
- search-and-rescue expansion
- optional test-time augmentation hooks
- optional adaptive window penalty
- optional subpixel refinement

The default optimized flags are defined inside `uetrack_opt.py`. The parameter file `lib/test/parameter/uetrack_opt.py` reuses the baseline `uetrack_small` YAML instead of duplicating configs.

## Checkpoint Slimming

`scripts/slim.py` creates a smaller checkpoint by removing:

```text
text_encoder
adjust_layers
interface_text_proj
```

Run it only for RGB-only deployment where CLIP/text support is not needed:

```bash
python scripts/slim.py /path/to/UETrack_epXXXX.pth.tar
```

Output:

```text
slim_model/uetrack_small_slim.pth.tar
```

Do not use the slim checkpoint for experiments that need CLIP/text features.

## Notes

- Active config: `experiments/uetrack/uetrack_small.yaml`.
- The CLIP/text pathway is kept in the model code.
- The old RGB-D/RGB-T/RGB-E workspace commands from upstream are intentionally not documented here because those workspace files were removed from this trimmed repo.
- `tracking/test.py` uses `--dataset_name`, not `--dataset`.

## Citation

```bibtex
@inproceedings{uetrack,
  title={UETrack: A Unified and Efficient Framework for Single Object Tracking},
  author={Ben Kang, Jie Zhao, Xin Chen, Wanting Geng, Bin Zhang, Lu Zhang, Dong Wang, Huchuan Lu},
  booktitle={CVPR},
  year={2026}
}
```
