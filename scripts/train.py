#!/usr/bin/env python3
"""
train.py — UETrack fine-tuning script

Single dataset (shorthand):
    python scripts/train.py \
        --train_dataset /path/to/train \
        --val_dataset   /path/to/val \
        --checkpoint    checkpoints/uetrack_small_pretrained.pth.tar \
        --teacher_checkpoint checkpoints/sutrack_base.pth.tar

Multi-dataset (legacy 5-partition shorthand):
    python scripts/train.py \
        --p1     /path/to/mtc_sot_p1 \
        --p2     /path/to/mtc_sot_p2 \
        --p3     /path/to/mtc_sot_p3 \
        --p4     /path/to/mtc_sot_p4 \
        --frames /path/to/aerial_sot_frames \
        --val_dataset   /path/to/val \
        --checkpoint    checkpoints/uetrack_small_pretrained.pth.tar \
        --teacher_checkpoint checkpoints/sutrack_base.pth.tar

Flexible N-dataset mode (use as many datasets as you want):
    python scripts/train.py \
        --datasets /path/ds1 /path/ds2 /path/ds3 \
        --ratios   2 3 1 \
        --val_dataset   /path/to/val \
        --checkpoint    checkpoints/uetrack_small_pretrained.pth.tar \
        --teacher_checkpoint checkpoints/sutrack_base.pth.tar

Debug mode (dry-run — shows what would happen, no staging or patching):
    python scripts/train.py \
        --datasets /path/ds1 /path/ds2 \
        --ratios   1 2 \
        --val_dataset   /path/to/val \
        --checkpoint    checkpoints/uetrack_small_pretrained.pth.tar \
        --teacher_checkpoint checkpoints/sutrack_base.pth.tar \
        --debug

Optional overrides (all modes):
    --seed 42
    --lr 1e-4
    --epochs 300
    --batch_size 16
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
warnings.filterwarnings("ignore", message="TypedStorage is deprecated")

# ─── Constants and paths ───────────────────────────────────────────────────────

REPO_DIR       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAVE_DIR       = os.path.join(os.getcwd(), 'uetrack_finetune')

SCRIPT_NAME    = 'uetrack'
CONFIG_NAME    = 'uetrack_small'

STUDENT_CKPT_DIR  = os.path.join(SAVE_DIR, 'checkpoints', 'train', 'uetrack', CONFIG_NAME)
TEACHER_CKPT_DIR  = os.path.join(SAVE_DIR, 'checkpoints', 'train', 'sutrack', 'sutrack_t224')

LOCAL_TRAIN_PATH  = os.path.join(REPO_DIR, 'lib', 'train', 'admin', 'local.py')

# ─── Argument Parsing ──────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description='UETrack fine-tuning script')

    # Simple mode
    parser.add_argument('--train_dataset', type=str, default=None,
                        help='Path to training dataset (single-dataset shorthand)')

    # Legacy 5-partition mode
    parser.add_argument('--p1',     type=str, default=None, help='Path to MTC Aerial SOT Training P1')
    parser.add_argument('--p2',     type=str, default=None, help='Path to MTC Aerial SOT Training P2')
    parser.add_argument('--p3',     type=str, default=None, help='Path to MTC Aerial SOT Training P3')
    parser.add_argument('--p4',     type=str, default=None, help='Path to MTC Aerial SOT Training P4')
    parser.add_argument('--frames', type=str, default=None, help='Path to Aerial SOT Training Frames')

    # Flexible N-dataset mode
    parser.add_argument('--datasets', type=str, nargs='+', default=None,
                        help='Paths to N training datasets (flexible mode)')
    parser.add_argument('--ratios', type=int, nargs='+', default=None,
                        help='Sampling ratios for each dataset in --datasets (must match count). '
                             'Defaults to 1 for each dataset if omitted.')

    # Shared required
    parser.add_argument('--val_dataset',        type=str, required=True)
    parser.add_argument('--checkpoint',         type=str, required=True,
                        help='Student checkpoint (.pth.tar)')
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

    return parser.parse_args()


def validate_args(args):
    """
    Resolve which mode is active and populate args.resolved_datasets / args.resolved_ratios.
    Priority: --datasets > legacy 5-partition > --train_dataset
    """
    five_partition_args = [args.p1, args.p2, args.p3, args.p4, args.frames]
    any_p = any(v is not None for v in five_partition_args)
    all_p = all(v is not None for v in five_partition_args)

    modes_active = sum([
        args.datasets is not None,
        any_p,
        args.train_dataset is not None,
    ])

    if modes_active > 1:
        print('\n Error: mix of --datasets, partition args (--p1…--frames), and --train_dataset. '
              'Use exactly one mode.\n')
        sys.exit(1)

    if modes_active == 0:
        print('\n Error: no training data provided. Use --datasets, partition args, or --train_dataset.\n')
        sys.exit(1)

    # ── Flexible N-dataset mode ────────────────────────────────────────────────
    if args.datasets is not None:
        if args.ratios is not None and len(args.ratios) != len(args.datasets):
            print(f'\n Error: --ratios has {len(args.ratios)} value(s) but --datasets has '
                  f'{len(args.datasets)}. They must match.\n')
            sys.exit(1)
        args.resolved_datasets = args.datasets
        args.resolved_ratios   = args.ratios if args.ratios is not None else [1] * len(args.datasets)
        args.mode = 'flexible'
        return

    # ── Legacy 5-partition mode ────────────────────────────────────────────────
    if any_p:
        if not all_p:
            missing = [name for name, val in [
                ('--p1', args.p1), ('--p2', args.p2), ('--p3', args.p3),
                ('--p4', args.p4), ('--frames', args.frames)
            ] if val is None]
            print(f'\n Error: partial partition args. Missing: {", ".join(missing)}\n')
            sys.exit(1)
        args.resolved_datasets = [args.p1, args.p2, args.p3, args.p4, args.frames]
        args.resolved_ratios   = [2, 3, 1, 2, 3]
        args.mode = 'multi'
        return

    # ── Single-dataset mode ────────────────────────────────────────────────────
    args.resolved_datasets = [args.train_dataset]
    args.resolved_ratios   = [1]
    args.mode = 'single'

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


def patch_local_file(val_dataset, datasets, dry_run=False):
    """
    Patch local.py with N datasets.
    First dataset is always aliased to lasot_dir and mtc_sot_p1_path (repo convention).
    Additional datasets get mtc_sot_p<N>_path keys.
    """
    abs_val = os.path.abspath(val_dataset)
    abs_ds  = [os.path.abspath(d) for d in datasets]

    # Build injection block
    # Key names follow the repo convention: p1–p4 use mtc_sot_p<N>_path,
    # the 5th slot uses mtc_sot_frames_path (matching the original multi-mode),
    # anything beyond 5 falls back to generic indexed keys.
    _KEY_NAMES = {
        1: 'mtc_sot_p1_path    ',
        2: 'mtc_sot_p2_path    ',
        3: 'mtc_sot_p3_path    ',
        4: 'mtc_sot_p4_path    ',
        5: 'mtc_sot_frames_path',
    }
    lines = [f"        self.lasot_dir = '{abs_ds[0]}'"]
    for i, d in enumerate(abs_ds, start=1):
        key = _KEY_NAMES.get(i, f'mtc_sot_p{i}_path      ')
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

# Dataset name map for known paths / legacy partition keys
_DATASET_NAME_MAP = {
    'p1':     'MTC_SOT_P1',
    'p2':     'MTC_SOT_P2',
    'p3':     'MTC_SOT_P3',
    'p4':     'MTC_SOT_P4',
    'frames': 'MTC_SOT_FRAMES',
}

def _infer_dataset_name(path, index):
    """Infer a DATASETS_NAME entry from path basename. Falls back to MTC_SOT_DS<N>."""
    base = os.path.basename(path.rstrip('/'))
    for key, name in _DATASET_NAME_MAP.items():
        if key in base.lower():
            return name
    return f'MTC_SOT_DS{index}'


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
    dataset_names = [_infer_dataset_name(d, i+1) for i, d in enumerate(args.resolved_datasets)]
    values = {
        'DATA': {
            'TRAIN': {
                'DATASETS_NAME': dataset_names,
                'DATASETS_RATIO': args.resolved_ratios,
            }
        },
        'TRAIN': {
            'TEACHER_PATH': staged_teacher,
        },
    }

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
    print(f'   DATASETS_RATIO → {args.resolved_ratios}')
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

# ─── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    validate_args(args)

    debug = args.debug

    print('\n UETrack Training' + (' [DEBUG / DRY-RUN]' if debug else ''))
    print(f'  mode              : {args.mode}')
    for i, (d, r) in enumerate(zip(args.resolved_datasets, args.resolved_ratios), start=1):
        print(f'  dataset[{i}]  (ratio {r}): {d}')
    print(f'  val_dataset       : {args.val_dataset}')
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

if __name__ == '__main__':
    main()
