#!/usr/bin/env python3
"""
train.py — UETrack fine-tuning script

Usage:
    python scripts/train.py \\
        --mtc_p1 /path/to/mtc_sot_p1 \\
        --mtc_p2 /path/to/mtc_sot_p2 \\
        --webuav_part1 /path/to/webuav_part1 \\
        --val_dataset   /path/to/val \\
        --checkpoint    checkpoints/uetrack_small_pretrained.pth.tar \\
        --teacher_checkpoint checkpoints/sutrack_base.pth.tar

Any known dataset flag can be used (--mtc_p1, --mtc_p2, --mtc_p3, --mtc_p4,
--mtc_frames, --webuav_part1, --webuav_part2, --webuav_part3, --webuav_part4).
At least one must be provided. Ratios are auto-calculated from sequence counts.

Model config (--model_config):
    uetrack_small  — fastitpnt_layer4, 4 experts (default)
    uetrack_base   — fastitpnt_layer6, 8 experts

Debug mode (dry-run):
    python scripts/train.py --mtc_p1 /path --val_dataset /path \\
        --checkpoint ckpt.pth.tar --teacher_checkpoint ckpt.pth.tar --debug

Optional overrides:
    --seed 42  --lr 1e-4  --epochs 300  --batch_size 16  --model_config uetrack_base
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'   # suppress TF/XLA/cuFFT/cuDNN verbosity
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import sys
import shutil
import glob
import argparse
import re
import warnings
import yaml
warnings.filterwarnings("ignore", message="TypedStorage is deprecated")

# ─── Ensure scripts/ is on sys.path for shared module imports ────────────────────
SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

# ─── Constants and paths ───────────────────────────────────────────────────────

REPO_DIR       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAVE_DIR       = os.path.join(os.getcwd(), 'uetrack_finetune')

SCRIPT_NAME    = 'uetrack'
CONFIG_NAME    = 'uetrack_small'   # default; overridable via --model_config

STUDENT_CKPT_DIR  = os.path.join(SAVE_DIR, 'checkpoints', 'train', 'uetrack', CONFIG_NAME)
TEACHER_CKPT_DIR  = os.path.join(SAVE_DIR, 'checkpoints', 'train', 'sutrack', 'sutrack_t224')

LOCAL_TRAIN_PATH  = os.path.join(REPO_DIR, 'lib', 'train', 'admin', 'local.py')

# ─── Import shared dataset registry ──────────────────────────────────────────────
from dataset_registry import (
    DATASET_REGISTRY,
    NAMED_KEYS as _NAMED_KEYS,
    calculate_ratios as _calculate_ratios,
)

# ─── Argument Parsing ──────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description='UETrack fine-tuning script')

    # Dataset flags (one per known dataset)
    for d in DATASET_REGISTRY:
        parser.add_argument(f'--{d["flag"]}', type=str, default=None, help=d['help'])

    # Shared required
    parser.add_argument('--val_dataset',        type=str, required=True)
    parser.add_argument('--checkpoint',         type=str, required=True,
                        help='Student checkpoint (.pth.tar) — e.g. uetrack_small_pretrained.pth.tar or uetrack_base_pretrained.pth.tar')
    parser.add_argument('--teacher_checkpoint', type=str, required=True,
                        help='Teacher checkpoint (.pth.tar) — SUTrack')

    # Optional overrides
    parser.add_argument('--seed',       type=int,   default=42)
    parser.add_argument('--lr',         type=float, default=None)
    parser.add_argument('--epochs',     type=int,   default=None)
    parser.add_argument('--batch_size',   type=int,   default=None)
    parser.add_argument('--lr_drop_epoch', type=int,   default=None)
    parser.add_argument('--kd_weight',     type=float, default=None,
                        help='Override KD_WEIGHT in config')
    parser.add_argument('--feat_weight',   type=float, default=None,
                        help='Override FEAT_WEIGHT in config')
    parser.add_argument('--feat_norm',     action='store_true',
                        help='Enable DISTILL_FEAT_NORM (L2 normalize features before MSE)')

    # Experiment override YAML
    parser.add_argument('--experiment', type=str, default=None,
                        help='Path to experiment YAML file with config overrides')

    # Debug / dry-run
    parser.add_argument('--debug', action='store_true',
                        help='Dry-run: print what would be staged/patched without touching anything')

    # Fresh start — nuke old epoch checkpoints before staging student ckpt
    parser.add_argument('--fresh', action='store_true',
                        help='Delete previous epoch checkpoints and start training from scratch')

    # Model architecture config
    parser.add_argument('--model_config', type=str, default='uetrack_small',
                        choices=['uetrack_small', 'uetrack_base'],
                        help='Model architecture / experiment config (default: uetrack_small)')

    # Auto-package after training
    parser.add_argument('--auto_package', action='store_true',
                        help='After training, automatically slim the best checkpoint and export to ONNX')

    return parser.parse_args()


def validate_args(args):
    """Collect provided dataset flags and populate args.resolved_datasets / args.resolved_names."""
    resolved_datasets = []
    resolved_names = []
    for d in DATASET_REGISTRY:
        val = getattr(args, d['flag'])
        if val is not None:
            resolved_datasets.append(val)
            resolved_names.append(d['name'])

    if not resolved_datasets:
        print('\n Error: no dataset paths provided. Use at least one dataset flag '
              '(--mtc_p1, --webuav_part1, etc.) and always --val_dataset, --checkpoint, '
              '--teacher_checkpoint.\n')
        sys.exit(1)

    args.resolved_datasets = resolved_datasets
    args.resolved_names    = resolved_names
    args.resolved_ratios   = None  # auto-calculated from seq counts

# ─── Path Setup ────────────────────────────────────────────────────────────────

def setup_python_path():
    train_path = os.path.join(REPO_DIR, 'lib', 'train')
    for p in [REPO_DIR, train_path]:
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ['PYTHONPATH'] = (
        f"{REPO_DIR}:{train_path}:{os.environ.get('PYTHONPATH', '')}"
    )

# ─── Checkpoint Staging ────────────────────────────────────────────────────────

def _parse_epoch(path):
    match = re.search(r'ep(\d+)', os.path.basename(path))
    return int(match.group(1)) if match else 0


def stage_student_checkpoint(ckpt_path, dry_run=False, fresh=False):
    if fresh:
        existing = sorted(glob.glob(os.path.join(STUDENT_CKPT_DIR, '*.pth.tar')))
        if existing:
            if dry_run:
                for p in existing:
                    print(f'  [DRY-RUN] Would remove stale checkpoint: {p}')
            else:
                for p in existing:
                    os.remove(p)
                print(f' Removed {len(existing)} stale checkpoint(s) from previous run')
    epoch = _parse_epoch(ckpt_path)
    dest  = os.path.join(STUDENT_CKPT_DIR, f'UETrack_ep{epoch:04d}.pth.tar')
    if dry_run:
        print(f'  [DRY-RUN] Would copy student ckpt: {ckpt_path} → {dest}')
        return dest
    os.makedirs(STUDENT_CKPT_DIR, exist_ok=True)
    if os.path.abspath(ckpt_path) != os.path.abspath(dest):
        shutil.copy2(ckpt_path, dest)
        print(f' Student checkpoint staged → {dest}')
    else:
        print(f' Student checkpoint already in place: {dest}')
    return dest


def stage_teacher_checkpoint(ckpt_path, dry_run=False):
    epoch = _parse_epoch(ckpt_path)
    dest  = os.path.join(TEACHER_CKPT_DIR, f'SUTRACK_ep{epoch:04d}.pth.tar')
    if dry_run:
        print(f'  [DRY-RUN] Would symlink teacher ckpt: {ckpt_path} → {dest}')
        return dest
    os.makedirs(TEACHER_CKPT_DIR, exist_ok=True)
    if os.path.lexists(dest):
        os.remove(dest)
    os.symlink(os.path.abspath(ckpt_path), dest)
    print(f' Teacher checkpoint symlinked → {dest}')
    return dest

# ─── local.py Generation & Patching ───────────────────────────────────────────

def generate_local_file(dry_run=False):
    if dry_run:
        print('  [DRY-RUN] Would run create_default_local_file.py')
        return
    import subprocess
    result = subprocess.run(
        [sys.executable, 'tracking/create_default_local_file.py',
         '--workspace_dir', '.', '--data_dir', './data', '--save_dir', '.'],
        cwd=REPO_DIR,
        capture_output=True,
        text=True
    )
    if result.returncode != 0:
        print(' Failed to generate local.py:')
        print(result.stderr)
        sys.exit(1)
    print('local.py generated')


def patch_local_file(val_dataset, datasets, names, dry_run=False):
    """
    Patch local.py with N datasets.

    Each dataset's attribute key is determined by its registry name:
      - MTC_SOT_P1-4     → mtc_sot_p{1..4}_path
      - MTC_SOT_FRAMES   → mtc_sot_frames_path
      - WEBUAV_PART{1..4} → webuav_part{1..4}_path

    First dataset is always aliased to lasot_dir as well (repo convention).
    """
    abs_val = os.path.abspath(val_dataset)
    abs_ds  = [os.path.abspath(d) for d in datasets]

    lines = [f"        self.lasot_dir = '{abs_ds[0]}'"]
    for i, (d, name) in enumerate(zip(abs_ds, names), start=1):
        key = _NAMED_KEYS.get(name, f'extra_ds_{i}_path     ')
        lines.append(f"        self.{key} = '{d}'")
    lines.append(f"        self.aerial_sot_val_path = '{abs_val}'")
    injection = '\n'.join(lines)

    if dry_run:
        print('  [DRY-RUN] Would patch local.py with:')
        for line in lines:
            print(f'    {line.strip()}')
        return

    with open(LOCAL_TRAIN_PATH, 'r') as f:
        content = f.read()

    new_content, count = re.subn(
        r"(?m)^        self\.lasot_dir = .*$",
        injection,
        content,
        count=1,
    )

    if count == 0:
        print('Warning: self.lasot_dir line not found in local.py — patching skipped.')
    else:
        with open(LOCAL_TRAIN_PATH, 'w') as f:
            f.write(new_content)
        print(' local.py patched:')
        for line in lines:
            print(f'   {line.strip()}')

# ─── Config Overrides (in-memory, no file mutation) ────────────────────────────

def _experiment_yaml_has_ratios(exp_path):
    """Check if the experiment YAML defines its own DATA.TRAIN.DATASETS_RATIO."""
    if not exp_path or not os.path.exists(exp_path):
        return False
    try:
        with open(exp_path) as f:
            exp_cfg = yaml.safe_load(f)
        if not isinstance(exp_cfg, dict):
            return False
        data = exp_cfg.get('DATA', {})
        train = data.get('TRAIN', {}) if isinstance(data, dict) else {}
        return 'DATASETS_RATIO' in train
    except Exception:
        return False


def build_config_overrides(args, staged_teacher):
    """
    Build an overrides dict from CLI args (no file mutation).
    
    Returns a dict with optional keys:
        'experiment_yaml' — path to an experiment YAML file
        'values' — nested dict of direct key-value overrides
    """
    overrides = {}

    # Pass experiment YAML path if provided
    if args.experiment:
        overrides['experiment_yaml'] = os.path.abspath(args.experiment)

    # Build direct value overrides from CLI args
    dataset_names = args.resolved_names
    auto_ratios = _calculate_ratios(dataset_names, args.resolved_ratios)

    # If the experiment YAML defines its own DATASETS_RATIO, use those instead
    exp_has_ratios = _experiment_yaml_has_ratios(args.experiment)

    values = {
        'DATA': {
            'TRAIN': {
                'DATASETS_NAME': dataset_names,
            }
        },
        'TRAIN': {
            'TEACHER_PATH': staged_teacher,
        },
    }

    if exp_has_ratios:
        print(f'   DATASETS_RATIO → from experiment YAML (auto-calc skipped: {auto_ratios})')
    else:
        values['DATA']['TRAIN']['DATASETS_RATIO'] = auto_ratios

    if args.lr is not None:
        values['TRAIN']['LR'] = args.lr
    if args.epochs is not None:
        values['TRAIN']['EPOCH'] = args.epochs
    if args.batch_size is not None:
        values['TRAIN']['BATCH_SIZE'] = args.batch_size
    if args.lr_drop_epoch is not None:
        values['TRAIN']['LR_DROP_EPOCH'] = args.lr_drop_epoch
    if args.kd_weight is not None:
        values['TRAIN']['KD_WEIGHT'] = args.kd_weight
    if args.feat_weight is not None:
        values['TRAIN']['FEAT_WEIGHT'] = args.feat_weight
    if args.feat_norm:
        values['TRAIN']['DISTILL_FEAT_NORM'] = True

    overrides['values'] = values

    # Print summary
    print('\n Config overrides:')
    print(f'   DATASETS_NAME  → {dataset_names}')
    print(f'   DATASETS_RATIO → {auto_ratios}')
    print(f'   TEACHER_PATH   → {staged_teacher}')
    if args.lr:            print(f'   LR             → {args.lr}')
    if args.epochs:        print(f'   EPOCH          → {args.epochs}')
    if args.batch_size:    print(f'   BATCH_SIZE     → {args.batch_size}')
    if args.lr_drop_epoch: print(f'   LR_DROP_EPOCH  → {args.lr_drop_epoch}')
    if args.kd_weight:     print(f'   KD_WEIGHT      → {args.kd_weight}')
    if args.feat_weight:   print(f'   FEAT_WEIGHT    → {args.feat_weight}')
    if args.feat_norm:     print(f'   FEAT_NORM      → True')
    if args.experiment:    print(f'   EXPERIMENT     → {args.experiment}')
    print()

    return overrides

# ─── Auto-package (slim + ONNX) ────────────────────────────────────────────────

def _auto_package(args):
    """Discover the best checkpoint, slim it, and export to ONNX."""
    import subprocess
    import glob as _glob

    ckpt_dir = STUDENT_CKPT_DIR
    config_name = CONFIG_NAME

    # Discover best checkpoint (same priority as infer.py)
    candidates = sorted(_glob.glob(os.path.join(ckpt_dir, 'best_ep*.pth.tar')))
    if not candidates:
        candidates = sorted(_glob.glob(os.path.join(ckpt_dir, 'ep*.pth.tar')))
    if not candidates:
        candidates = sorted(_glob.glob(os.path.join(ckpt_dir, 'last_ep*.pth.tar')))

    if not candidates:
        print(f'\n[auto_package] No checkpoint found in {ckpt_dir} — skipping.')
        return

    ckpt_path = candidates[-1]
    print(f'\n[auto_package] Using checkpoint: {ckpt_path}')

    slim_path = os.path.join(ckpt_dir, f'{config_name}_slim.pth.tar')
    onnx_path = os.path.join(ckpt_dir, f'{config_name}.onnx')

    # 1. Slim (same-process, CPU only — no GPU needed)
    print(f'\n[auto_package] Slimming → {slim_path}')
    from slim import make_slim
    try:
        make_slim(ckpt_path, output_path=slim_path)
    except SystemExit:
        print('[auto_package] Slimming failed — aborting auto_package.')
        return

    # 2. ONNX export (subprocess — clean GPU context)
    print(f'\n[auto_package] Exporting ONNX → {onnx_path}')
    result = subprocess.run(
        [sys.executable, os.path.join(SCRIPTS_DIR, 'export_onnx.py'),
         '--checkpoint', slim_path,
         '--output', onnx_path,
         '--config', config_name],
    )
    if result.returncode != 0:
        print(f'[auto_package] ONNX export failed (exit code {result.returncode})')
    else:
        print(f'\n[auto_package] Done — slimmed checkpoint and ONNX model are ready.')

# ─── Main ──────────────────────────────────────────────────────────────────────

def main():
    global CONFIG_NAME, STUDENT_CKPT_DIR
    args = parse_args()
    validate_args(args)

    # Resolve model config first — affects STUDENT_CKPT_DIR etc.
    CONFIG_NAME = args.model_config
    STUDENT_CKPT_DIR = os.path.join(SAVE_DIR, 'checkpoints', 'train', 'uetrack', CONFIG_NAME)

    debug = args.debug

    # Calculate display ratios early (for printing)
    dataset_names = args.resolved_names
    display_ratios = _calculate_ratios(dataset_names, args.resolved_ratios)

    print('\n UETrack Training' + (' [DEBUG / DRY-RUN]' if debug else ''))
    for i, (d, r) in enumerate(zip(args.resolved_datasets, display_ratios), start=1):
        print(f'  dataset[{i}]  (ratio {r}): {d}')
    print(f'  val_dataset       : {args.val_dataset}')
    print(f'  model_config      : {CONFIG_NAME}')
    print(f'  checkpoint        : {args.checkpoint}')
    print(f'  teacher_checkpoint: {args.teacher_checkpoint}')
    print(f'  save_dir          : {SAVE_DIR}')
    print(f'  seed              : {args.seed}')
    if args.lr:         print(f'  lr override       : {args.lr}')
    if args.epochs:     print(f'  epochs override   : {args.epochs}')
    if args.batch_size:     print(f'  batch_size override: {args.batch_size}')
    if args.lr_drop_epoch:  print(f'  lr_drop_epoch override: {args.lr_drop_epoch}')
    print()

    setup_python_path()
    stage_student_checkpoint(args.checkpoint, dry_run=debug, fresh=args.fresh)
    staged_teacher = stage_teacher_checkpoint(args.teacher_checkpoint, dry_run=debug)
    generate_local_file(dry_run=debug)
    patch_local_file(
        val_dataset=args.val_dataset,
        datasets=args.resolved_datasets,
        names=args.resolved_names,
        dry_run=debug,
    )
    overrides = build_config_overrides(args, staged_teacher)

    if debug:
        print('\n [DEBUG] Dry-run complete — no files were modified. Remove --debug to run for real.\n')
        return

    import torch
    import torch.backends.cudnn
    torch.cuda.set_device(0)

    from run_training import run_training

    print('\n Launching run_training() \n')
    training_ok = True
    try:
        run_training(
            script_name=SCRIPT_NAME,
            config_name=CONFIG_NAME,
            cudnn_benchmark=True,
            local_rank=-1,
            save_dir=SAVE_DIR,
            base_seed=args.seed,
            use_lmdb=False,
            overrides=overrides,
        )
    except Exception as e:
        print(f'\n Training exited with error: {e}')
        training_ok = False

    if args.auto_package:
        _auto_package(args)
    elif not training_ok:
        sys.exit(1)

if __name__ == '__main__':
    main()
