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

For video datasets, the structure is the same but each sequence contains a single `.mp4` file instead of scattered frames:

```text
dataset_root/
  sequence_001/
    annotation
    video.mp4
  sequence_002/
    annotation
    video.mp4
```

For manifest-based inference and evaluation, the manifest is a JSON file with sequences split under `"train"` and `"public_lb"` keys:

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
    "dataset/sequence_002": {
      "video_path": "dataset/sequence_002/video.mp4",
      "annotation_path": "dataset/sequence_002/annotation",
      "n_frames": 150
    }
  }
}
```

## Training

### Checkpoints

All checkpoints are hosted on [Hugging Face](https://huggingface.co/mostafaMKH/UETrack/tree/main/checkpoints).
Download them into a `checkpoints/` folder in the repo root before training.

**For training**, you need the student and teacher checkpoints:

```bash
wget --show-progress -q -P checkpoints \
  https://huggingface.co/mostafaMKH/UETrack/resolve/main/checkpoints/uetrack_small_pretrained.pth.tar

wget --show-progress -q -P checkpoints \
  https://huggingface.co/mostafaMKH/UETrack/resolve/main/checkpoints/sutrack_base.pth.tar
```

**For inference only**, download the final fine-tuned checkpoint:

```bash
wget --show-progress -q -P checkpoints \
  https://huggingface.co/mostafaMKH/UETrack/resolve/main/checkpoints/uetrack_small_slim.pth.tar
```

Checkpoints will be saved under `checkpoints/` in the repo root:

```text
checkpoints/
  uetrack_small_pretrained.pth.tar   # student — starting point for fine-tuning
  sutrack_base.pth.tar               # teacher — used during distillation
  uetrack_small_slim.pth.tar         # final fine-tuned checkpoint — use for inference
```

### Simple Mode

Fine-tune on a single dataset. This is the recommended mode if you are bringing your own data:

```bash
python scripts/train.py \
  --train_dataset /path/to/train \
  --val_dataset   /path/to/val \
  --checkpoint    checkpoints/uetrack_small_pretrained.pth.tar \
  --teacher_checkpoint checkpoints/sutrack_base.pth.tar
```

### Reproduce Mode

To reproduce the exact training checkpoint using all 5 dataset partitions and the original sampling ratios, pass `--reproduce` along with the path to each partition:

```bash
python scripts/train.py \
  --reproduce \
  --val_dataset        /path/to/val \
  --checkpoint         checkpoints/uetrack_small_pretrained.pth.tar \
  --teacher_checkpoint checkpoints/sutrack_base.pth.tar \
  --p1     /path/to/mtc_aerial_sot_p1 \
  --p2     /path/to/mtc_aerial_sot_p2 \
  --p3     /path/to/mtc_aerial_sot_p3 \
  --p4     /path/to/mtc_aerial_sot_p4 \
  --frames /path/to/aerial_sot_frames
```

In reproduce mode the YAML dataset list and sampling ratios are left untouched. In simple mode they are collapsed to the single dataset you provide.

### Optional Overrides

Both modes accept the following flags to override training hyperparameters:

```bash
python scripts/train.py \
  --train_dataset /path/to/train \
  --val_dataset   /path/to/val \
  --checkpoint    checkpoints/uetrack_small_pretrained.pth.tar \
  --teacher_checkpoint checkpoints/sutrack_base.pth.tar \
  --seed       42 \
  --lr         2e-5 \
  --epochs     140 \
  --batch_size 16
```

Training outputs are written under:

```text
uetrack_finetune/checkpoints/train/uetrack/uetrack_small/
```

## Standalone Inference

Use `scripts/infer.py` for direct inference on frame folders, videos, or AIC-style manifests. To use the optimized tracker, pass `--tracker_name uetrack_opt` — this is highly recommended for best results.

### Frames

Two modes are available. `frames-eval` requires an `annotation` file per sequence and reports AUC and NormPrec. `frames-test` also requires the `annotation` file but only for the init bbox — no metrics are computed.

Results are saved to `./results` by default. Override with `--save_results`.

```bash
# frames-eval — minimal
python scripts/infer.py \
  --mode frames-eval \
  --dataset /path/to/val \
  --checkpoint checkpoints/uetrack_small_slim.pth.tar \
  --tracker_name uetrack_opt

# frames-eval — with extended flags
python scripts/infer.py \
  --mode frames-eval \
  --dataset /path/to/val \
  --checkpoint checkpoints/uetrack_small_slim.pth.tar \
  --tracker_name uetrack_opt \
  --save_results ./results/val_eval

# frames-test
python scripts/infer.py \
  --mode frames-test \
  --dataset /path/to/test \
  --checkpoint checkpoints/uetrack_small_slim.pth.tar \
  --tracker_name uetrack_opt \
  --save_results ./results/test
```

### Video

Same modes as frames (`video-eval` / `video-test`) but sequences contain a `.mp4` file instead of `img*` frames. Same flags and save behaviour apply.

```bash
# video-eval
python scripts/infer.py \
  --mode video-eval \
  --dataset /path/to/val \
  --checkpoint checkpoints/uetrack_small_slim.pth.tar \
  --tracker_name uetrack_opt

# video-test
python scripts/infer.py \
  --mode video-test \
  --dataset /path/to/test \
  --checkpoint checkpoints/uetrack_small_slim.pth.tar \
  --tracker_name uetrack_opt \
  --save_results ./results/test
```

### Manifest

The manifest is a JSON file with sequences split under `"train"` and `"public_lb"` keys. Each entry contains `video_path`, `annotation_path`, and `n_frames`.

`manifest-eval` samples from the `train` split and prints AUC and NormPrec to stdout — nothing is saved to disk. `manifest-test` runs the full `public_lb` split and generates a submission CSV.

```bash
# manifest-eval
python scripts/infer.py \
  --mode manifest-eval \
  --dataset /path/to/aic/root \
  --manifest /path/to/manifest.json \
  --checkpoint checkpoints/uetrack_small_slim.pth.tar \
  --tracker_name uetrack_opt \
  --n_eval_seqs 300 \
  --seed 42

# manifest-test — results saved to test/tracking_results/uetrack_opt/uetrack_small/
# CSV saved to submission.csv by default, override with --output_csv
python scripts/infer.py \
  --mode manifest-test \
  --dataset /path/to/aic/root \
  --manifest /path/to/manifest.json \
  --checkpoint checkpoints/uetrack_small_slim.pth.tar \
  --tracker_name uetrack_opt \
  --output_csv submission.csv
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