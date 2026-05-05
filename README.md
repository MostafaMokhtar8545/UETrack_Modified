# UETrack AIC 

This repository is a trimmed UETrack workspace for AIC/aerial RGB  single-object tracking experiments. It keeps the UETrack model code, CLIP/text pathway, the `uetrack_small` experiment config, and adds convenience scripts for setup, fine-tuning, inference, checkpoint slimming, Docker usage, and infernce optimization pipeline.

The original repo is:

> [UETrack: A Unified and Efficient Framework for Single Object Tracking](https://arxiv.org/abs/2603.01412), CVPR 2026.

## Repository Structure

```text
.
|-- README.md
|-- setup.py                         # local environment setup and local.py generation
|-- requirements.txt                 # Python dependencies used by Docker and manual installs
|-- Dockerfile                       # CUDA/PyTorch image for training and inference
|-- docker-compose.yml               # Compose service with GPU, mounts, and shm settings
|-- .dockerignore
|-- docker/
|   `-- entrypoint.sh                # regenerates UETrack local.py files on container start
|-- experiments/
|   `-- uetrack/
|       `-- uetrack_small.yaml       # active experiment config
|-- figs/
|   |-- framework.png
|   `-- overreview.png
|-- scripts/
|   |-- train.py                     # fine-tune uetrack_small
|   |-- infer.py                     # frames/video/manifest inference
|   `-- slim.py                      # RGB-only checkpoint slimming utility
|-- tracking/
|   |-- test.py                      # benchmark/evaluation launcher
|   |-- train.py                     # upstream-style training launcher
|   |-- analysis_results.py          # print benchmark metrics
|   |-- profile_model_uetrack.py     # model profiling helper
|   |-- create_default_local_file.py # generates train/test local.py files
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
data/                 # datasets, mounted to /data in Docker
checkpoints/          # downloaded model checkpoints
results/              # inference outputs
uetrack_finetune/     # training outputs
slim_model/           # output from scripts/slim.py (This is the final submitted model)
test/tracking_results/
lib/train/admin/local.py
lib/test/evaluation/local.py
```

## Setup Options

You can run the repo either with Docker or with a local Python environment. Docker is the easiest path if you want CUDA dependencies and system libraries handled for you.

### Docker Setup

Build the image from the repo root:

```bash
docker compose build
```

Open a shell inside the container:

```bash
docker compose run --rm uetrack
```

`docker-compose.yml` bind-mounts the project and common working folders:

```text
.:/workspace
./data:/data
./checkpoints:/workspace/checkpoints
./results:/workspace/results
./uetrack_finetune:/workspace/uetrack_finetune
```

If you add a second mount for the same container path, such as another `:/data` entry,
Docker uses the later mount in `docker-compose.yml`.

The container runs as your host user by default (`${UID:-1000}:${GID:-1000}`), so mounted
output folders must be writable by that user. Before training, create the common folders:

```bash
mkdir -p data checkpoints results uetrack_finetune
```

If training fails with `PermissionError: [Errno 13] Permission denied:
'/workspace/uetrack_finetune/checkpoints'`, fix the mounted folder ownership from a
one-off root container:

```bash
docker compose run --rm --user root uetrack \
  chown -R "$(id -u):$(id -g)" /workspace/results /workspace/uetrack_finetune /workspace/data
```

Inside the container, run commands from `/workspace`. Every container start regenerates:

```text
lib/train/admin/local.py
lib/test/evaluation/local.py
```

with `/workspace` as the repo root and `/data` as the default data root.

Run Docker without Compose if needed:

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

### Local Setup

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

## Data Format

### Dataset Sources

The training data combines the provided MTC aerial SOT dataset partitions with
our own annotated dataset. The validation data uses the final aerial SOT
validation split.

Training datasets:

- `esraakhaled299/mtc-aerial-sot-training-p1`: [Kaggle dataset](https://www.kaggle.com/datasets/esraakhaled299/mtc-aerial-sot-training-p1)
- `esraakhaled299/mtc-aerial-sot-training-p2`: [Kaggle dataset](https://www.kaggle.com/datasets/esraakhaled299/mtc-aerial-sot-training-p2)
- `esraakhaled299/mtc-aerial-sot-training-p3`: [Kaggle dataset](https://www.kaggle.com/datasets/esraakhaled299/mtc-aerial-sot-training-p3)
- `esraakhaled299/mtc-aerial-sot-training-p4`: [Kaggle dataset](https://www.kaggle.com/datasets/esraakhaled299/mtc-aerial-sot-training-p4)
- `esraakhaled299/aerial-sot-training-frames`: [Kaggle dataset](https://www.kaggle.com/datasets/esraakhaled299/aerial-sot-training-frames)

Validation dataset:

- `esraakhaled299/aerial-sot-validation-final`: [Kaggle dataset](https://www.kaggle.com/datasets/esraakhaled299/aerial-sot-validation-final)

All frame-based datasets use the same sequence structure:

```text
sequence_name/
  img00000001.jpg
  img00000002.jpg
  ...
  annotation
```

The custom training and inference scripts expect one sequence per folder.

Frame-folder dataset:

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

`annotation` contains one bounding box per line:

```text
x y w h
```

Commas are also accepted by the helper readers.

Video dataset:

```text
dataset_root/
  sequence_001/
    annotation
    video.mp4
  sequence_002/
    annotation
    video.mp4
```

Manifest-based inference uses a JSON file with sequences split under `"train"` and `"public_lb"` keys:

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

## Checkpoints

All checkpoints are hosted on [Hugging Face](https://huggingface.co/mostafaMKH/UETrack/tree/main/checkpoints). Download them into `checkpoints/` in the repo root.

For inference only:

`uetrack_small_slim.pth.tar` is our submission checkpoint. It is the UETrack
student model distilled on the MTC dataset plus our own annotated datasets, then
slimmed for RGB-only inference (This is our final submitted model).

```bash
wget --show-progress -q -P checkpoints \
  https://huggingface.co/mostafaMKH/UETrack/resolve/main/checkpoints/uetrack_small_slim.pth.tar
```

For training:

`uetrack_small_pretrained.pth.tar` is the original UETrack repository checkpoint,
trained on general tracking datasets. Use it as the student initialization for
fine-tuning.

```bash
wget --show-progress -q -P checkpoints \
  https://huggingface.co/mostafaMKH/UETrack/resolve/main/checkpoints/uetrack_small_pretrained.pth.tar
```

`sutrack_base.pth.tar` is the SUTrack base checkpoint. It is the teacher model
used for distillation during training.

```bash
wget --show-progress -q -P checkpoints \
  https://huggingface.co/mostafaMKH/UETrack/resolve/main/checkpoints/sutrack_base.pth.tar
```

Docker equivalents:

```bash
mkdir -p checkpoints

docker compose run --rm uetrack wget --show-progress -q -P checkpoints \
  https://huggingface.co/mostafaMKH/UETrack/resolve/main/checkpoints/uetrack_small_slim.pth.tar

docker compose run --rm uetrack wget --show-progress -q -P checkpoints \
  https://huggingface.co/mostafaMKH/UETrack/resolve/main/checkpoints/uetrack_small_pretrained.pth.tar

docker compose run --rm uetrack wget --show-progress -q -P checkpoints \
  https://huggingface.co/mostafaMKH/UETrack/resolve/main/checkpoints/sutrack_base.pth.tar
```

Expected checkpoint folder:

```text
checkpoints/
  uetrack_small_slim.pth.tar         # our distilled submission checkpoint for inference
  uetrack_small_pretrained.pth.tar   # original UETrack student checkpoint for fine-tuning
  sutrack_base.pth.tar               # SUTrack teacher checkpoint for distillation
```

## Training

Fine-tune on a single dataset:

```bash
python scripts/train.py \
  --train_dataset /path/to/train \
  --val_dataset /path/to/val \
  --checkpoint checkpoints/uetrack_small_pretrained.pth.tar \
  --teacher_checkpoint checkpoints/sutrack_base.pth.tar
```

Docker equivalent:

```bash
docker compose run --rm uetrack python scripts/train.py \
  --train_dataset /data/train \
  --val_dataset /data/val \
  --checkpoint checkpoints/uetrack_small_pretrained.pth.tar \
  --teacher_checkpoint checkpoints/sutrack_base.pth.tar
```

Reproduce mode uses all 5 dataset partitions and keeps the original sampling ratios (This was used for our submitted solution):

```bash
python scripts/train.py \
  --reproduce \
  --val_dataset /path/to/val \
  --checkpoint checkpoints/uetrack_small_pretrained.pth.tar \
  --teacher_checkpoint checkpoints/sutrack_base.pth.tar \
  --p1 /path/to/mtc_aerial_sot_p1 \
  --p2 /path/to/mtc_aerial_sot_p2 \
  --p3 /path/to/mtc_aerial_sot_p3 \
  --p4 /path/to/mtc_aerial_sot_p4 \
  --frames /path/to/aerial_sot_frames
```

Docker equivalent:

```bash
docker compose run --rm uetrack python scripts/train.py \
  --reproduce \
  --val_dataset /data/val \
  --checkpoint checkpoints/uetrack_small_pretrained.pth.tar \
  --teacher_checkpoint checkpoints/sutrack_base.pth.tar \
  --p1 /data/mtc_aerial_sot_p1 \
  --p2 /data/mtc_aerial_sot_p2 \
  --p3 /data/mtc_aerial_sot_p3 \
  --p4 /data/mtc_aerial_sot_p4 \
  --frames /data/aerial_sot_frames
```

Optional hyperparameter overrides:

```bash
python scripts/train.py \
  --train_dataset /path/to/train \
  --val_dataset /path/to/val \
  --checkpoint checkpoints/uetrack_small_pretrained.pth.tar \
  --teacher_checkpoint checkpoints/sutrack_base.pth.tar \
  --seed 42 \
  --lr 2e-5 \
  --epochs 140 \
  --batch_size 16
```

Docker equivalent:

```bash
docker compose run --rm uetrack python scripts/train.py \
  --train_dataset /data/train \
  --val_dataset /data/val \
  --checkpoint checkpoints/uetrack_small_pretrained.pth.tar \
  --teacher_checkpoint checkpoints/sutrack_base.pth.tar \
  --seed 42 \
  --lr 2e-5 \
  --epochs 140 \
  --batch_size 16
```

Training outputs are written under:

```text
uetrack_finetune/checkpoints/train/uetrack/uetrack_small/
```

## Inference

Use `scripts/infer.py` for direct inference on frame folders, videos, or AIC-style manifests. 
For best results, pass `--tracker_name uetrack_opt` to use inference time optimizations  (This was used for our submitted solution).

Frame evaluation:

```bash
python scripts/infer.py \
  --mode frames-eval \
  --dataset /path/to/val \
  --checkpoint checkpoints/uetrack_small_slim.pth.tar \
  --tracker_name uetrack_opt \
  --save_results ./results/val_eval
```

Docker frame evaluation:

```bash
docker compose run --rm uetrack python scripts/infer.py \
  --mode frames-eval \
  --dataset /data/val \
  --checkpoint checkpoints/uetrack_small_slim.pth.tar \
  --tracker_name uetrack_opt \
  --save_results results/val_eval
```

Frame test mode:

```bash
python scripts/infer.py \
  --mode frames-test \
  --dataset /path/to/test \
  --checkpoint checkpoints/uetrack_small_slim.pth.tar \
  --tracker_name uetrack_opt \
  --save_results ./results/test
```

Docker frame test:

```bash
docker compose run --rm uetrack python scripts/infer.py \
  --mode frames-test \
  --dataset /data/test \
  --checkpoint checkpoints/uetrack_small_slim.pth.tar \
  --tracker_name uetrack_opt \
  --save_results results/test
```

Video modes use the same flags with `--mode video-eval` or `--mode video-test`:

```bash
python scripts/infer.py \
  --mode video-test \
  --dataset /path/to/test \
  --checkpoint checkpoints/uetrack_small_slim.pth.tar \
  --tracker_name uetrack_opt \
  --save_results ./results/test
```

Docker video test:

```bash
docker compose run --rm uetrack python scripts/infer.py \
  --mode video-test \
  --dataset /data/test \
  --checkpoint checkpoints/uetrack_small_slim.pth.tar \
  --tracker_name uetrack_opt \
  --save_results results/test
```

Manifest evaluation samples from the `train` split and prints AUC and NormPrec:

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

Docker manifest evaluation:

```bash
docker compose run --rm uetrack python scripts/infer.py \
  --mode manifest-eval \
  --dataset /data \
  --manifest /data/manifest.json \
  --checkpoint checkpoints/uetrack_small_slim.pth.tar \
  --tracker_name uetrack_opt \
  --n_eval_seqs 300 \
  --seed 42
```

Manifest test runs the `public_lb` split and creates a submission CSV:

```bash
python scripts/infer.py \
  --mode manifest-test \
  --dataset /path/to/aic/root \
  --manifest /path/to/manifest.json \
  --checkpoint checkpoints/uetrack_small_slim.pth.tar \
  --tracker_name uetrack_opt \
  --output_csv submission.csv
```

Docker manifest test:

```bash
docker compose run --rm uetrack python scripts/infer.py \
  --mode manifest-test \
  --dataset /data \
  --manifest /data/manifest.json \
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

`scripts/slim.py` creates a smaller checkpoint by removing RGB-text components that are not needed for RGB-only deployment (This was used for our submitted solution):

```text
text_encoder
adjust_layers
interface_text_proj
```

Run:

```bash
python scripts/slim.py /path/to/UETrack_epXXXX.pth.tar
```

Docker equivalent:

```bash
docker compose run --rm uetrack python scripts/slim.py \
  uetrack_finetune/checkpoints/train/uetrack/uetrack_small/UETrack_epXXXX.pth.tar
```

Output:

```text
slim_model/uetrack_small_slim.pth.tar
```


## Citation

```bibtex
@inproceedings{uetrack,
  title={UETrack: A Unified and Efficient Framework for Single Object Tracking},
  author={Ben Kang, Jie Zhao, Xin Chen, Wanting Geng, Bin Zhang, Lu Zhang, Dong Wang, Huchuan Lu},
  booktitle={CVPR},
  year={2026}
}
```
