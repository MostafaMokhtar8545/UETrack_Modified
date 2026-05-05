#!/usr/bin/env python3
"""
train.py — UETrack fine-tuning script
Place in the repo root. Run setup.py before this.

Simple mode (single dataset):
    python scripts/train.py \
        --train_dataset /path/to/train \
        --val_dataset   /path/to/val \
        --checkpoint    checkpoints/uetrack_small_pretrained.pth.tar \
        --teacher_checkpoint checkpoints/sutrack_base.pth.tar

Reproduce mode (all 5 partitions, exact checkpoint):
    python scripts/train.py \
        --reproduce \
        --val_dataset   /path/to/val \
        --checkpoint    checkpoints/uetrack_small_pretrained.pth.tar \
        --teacher_checkpoint checkpoints/sutrack_base.pth.tar \
        --p1     /path/to/mtc_sot_p1 \
        --p2     /path/to/mtc_sot_p2 \
        --p3     /path/to/mtc_sot_p3 \
        --p4     /path/to/mtc_sot_p4 \
        --frames /path/to/aerial_sot_frames

Optional overrides (both modes):
    --seed 42
    --lr 1e-4
    --epochs 300
    --batch_size 16
"""

import os
import sys
import shutil
import argparse
import re

# Constants and paths
REPO_DIR       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Go up one level from /scripts
SAVE_DIR       = os.path.join(os.getcwd(), 'uetrack_finetune')

SCRIPT_NAME    = 'uetrack'
CONFIG_NAME    = 'uetrack_small'

# Expected checkpoint directory structure (repo convention)
STUDENT_CKPT_DIR  = os.path.join(SAVE_DIR, 'checkpoints', 'train', 'uetrack', CONFIG_NAME)
TEACHER_CKPT_DIR  = os.path.join(SAVE_DIR, 'checkpoints', 'train', 'sutrack', 'sutrack_t224')

LOCAL_TRAIN_PATH  = os.path.join(REPO_DIR, 'lib', 'train', 'admin', 'local.py')

#  Argument Parsing
def parse_args():
    parser = argparse.ArgumentParser(description='UETrack fine-tuning script')

    # Reproduce mode flag
    parser.add_argument('--reproduce', action='store_true',
                        help='Reproduce the exact training checkpoint using all 5 dataset partitions')

    # Simple mode — required when not using --reproduce
    parser.add_argument('--train_dataset', type=str, default=None,
                        help='Path to training dataset (simple mode)')

    # Shared required args
    parser.add_argument('--val_dataset',        type=str, required=True,
                        help='Path to validation dataset (frames + annotation convention)')
    parser.add_argument('--checkpoint',         type=str, required=True,
                        help='Student checkpoint (.pth.tar) — pretrained or interrupted run')
    parser.add_argument('--teacher_checkpoint', type=str, required=True,
                        help='Teacher checkpoint (.pth.tar) — SUTrack')

    # Reproduce mode — 5 partition paths
    parser.add_argument('--p1',     type=str, default=None, help='Path to MTC Aerial SOT Training P1')
    parser.add_argument('--p2',     type=str, default=None, help='Path to MTC Aerial SOT Training P2')
    parser.add_argument('--p3',     type=str, default=None, help='Path to MTC Aerial SOT Training P3')
    parser.add_argument('--p4',     type=str, default=None, help='Path to MTC Aerial SOT Training P4')
    parser.add_argument('--frames', type=str, default=None, help='Path to Aerial SOT Training Frames')

    # Optional hyperparam overrides
    parser.add_argument('--seed',       type=int,   default=42,    help='Random seed (default: 42)')
    parser.add_argument('--lr',         type=float, default=None,  help='Override learning rate in YAML')
    parser.add_argument('--epochs',     type=int,   default=None,  help='Override number of epochs in YAML')
    parser.add_argument('--batch_size', type=int,   default=None,  help='Override batch size in YAML')

    return parser.parse_args()


def validate_args(args):
    """Validate argument combinations and exit with a clear message if invalid."""
    if args.reproduce:
        missing = [name for name, val in [
            ('--p1',     args.p1),
            ('--p2',     args.p2),
            ('--p3',     args.p3),
            ('--p4',     args.p4),
            ('--frames', args.frames),
        ] if val is None]
        if missing:
            print('\n Error: --reproduce requires all 5 partition paths.')
            print(f'  Missing: {", ".join(missing)}')
            print('  Provide all of: --p1 --p2 --p3 --p4 --frames\n')
            sys.exit(1)
    else:
        if args.train_dataset is None:
            print('\n Error: --train_dataset is required in simple mode.')
            print('  Use --reproduce if you want to train with all 5 partitions.\n')
            sys.exit(1)

#  Path Setup
def setup_python_path():
    train_path = os.path.join(REPO_DIR, 'lib', 'train')
    for p in [REPO_DIR, train_path]:
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ['PYTHONPATH'] = (
        f"{REPO_DIR}:{train_path}:{os.environ.get('PYTHONPATH', '')}"
    )

#  Checkpoint Staging
def _parse_epoch(path):
    """Extract epoch number from checkpoint filename, default to 0."""
    match = re.search(r'ep(\d+)', os.path.basename(path))
    return int(match.group(1)) if match else 0

def stage_student_checkpoint(ckpt_path):
    """
    Copy the student checkpoint into the repo's expected directory structure.
    Filename convention: UETrack_ep<N>.pth.tar
    """
    os.makedirs(STUDENT_CKPT_DIR, exist_ok=True)
    epoch = _parse_epoch(ckpt_path)
    dest  = os.path.join(STUDENT_CKPT_DIR, f'UETrack_ep{epoch:04d}.pth.tar')

    if os.path.abspath(ckpt_path) != os.path.abspath(dest):
        shutil.copy2(ckpt_path, dest)
        print(f' Student checkpoint staged → {dest}')
    else:
        print(f' Student checkpoint already in place: {dest}')

    return dest

def stage_teacher_checkpoint(ckpt_path):
    """
    Symlink the teacher checkpoint into the repo's expected directory structure.
    Filename convention: SUTRACK_ep<N>.pth.tar
    """
    os.makedirs(TEACHER_CKPT_DIR, exist_ok=True)
    epoch = _parse_epoch(ckpt_path)
    dest  = os.path.join(TEACHER_CKPT_DIR, f'SUTRACK_ep{epoch:04d}.pth.tar')

    if os.path.lexists(dest):
        os.remove(dest)
    os.symlink(os.path.abspath(ckpt_path), dest)
    print(f' Teacher checkpoint symlinked → {dest}')

    return dest

#  local.py Generation & Patching
def generate_local_file():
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

def patch_local_file(val_dataset, reproduce=False,
                     train_dataset=None,
                     p1=None, p2=None, p3=None, p4=None, frames=None):
    with open(LOCAL_TRAIN_PATH, 'r') as f:
        content = f.read()

    anchor = "        self.lasot_dir = '/kaggle/working/UETrack/data/lasot'"

    if reproduce:
        injection = (
            f"        self.lasot_dir = '/kaggle/working/UETrack/data/lasot'\n"
            f"        self.mtc_sot_p1_path     = '{os.path.abspath(p1)}'\n"
            f"        self.mtc_sot_p2_path     = '{os.path.abspath(p2)}'\n"
            f"        self.mtc_sot_p3_path     = '{os.path.abspath(p3)}'\n"
            f"        self.mtc_sot_p4_path     = '{os.path.abspath(p4)}'\n"
            f"        self.mtc_sot_frames_path = '{os.path.abspath(frames)}'\n"
            f"        self.aerial_sot_val_path = '{os.path.abspath(val_dataset)}'\n"
        )
    else:
        injection = (
            f"        self.lasot_dir = '/kaggle/working/UETrack/data/lasot'\n"
            f"        self.mtc_sot_p1_path     = '{os.path.abspath(train_dataset)}'\n"
            f"        self.aerial_sot_val_path = '{os.path.abspath(val_dataset)}'\n"
        )

    new_content = content.replace(anchor, injection)

    if new_content == content:
        print('Warning: anchor line not found in local.py — patching skipped.')
        print('Check LOCAL_TRAIN_PATH and the lasot_dir anchor in local.py.')
    else:
        with open(LOCAL_TRAIN_PATH, 'w') as f:
            f.write(new_content)
        print(f' local.py patched')
        if reproduce:
            print(f'   p1     (mtc_sot_p1_path)     → {os.path.abspath(p1)}')
            print(f'   p2     (mtc_sot_p2_path)     → {os.path.abspath(p2)}')
            print(f'   p3     (mtc_sot_p3_path)     → {os.path.abspath(p3)}')
            print(f'   p4     (mtc_sot_p4_path)     → {os.path.abspath(p4)}')
            print(f'   frames (mtc_sot_frames_path) → {os.path.abspath(frames)}')
            print(f'   val    (aerial_sot_val_path)  → {os.path.abspath(val_dataset)}')
        else:
            print(f'   train (mtc_sot_p1_path)    → {os.path.abspath(train_dataset)}')
            print(f'   val   (aerial_sot_val_path) → {os.path.abspath(val_dataset)}')

# YAML Overrides
def apply_yaml_overrides(lr, epochs, batch_size, teacher_path, reproduce=False):
    """Patch the experiment YAML in-place — always patches teacher path,
    optionally overrides lr, epochs, batch_size.
    In simple mode, collapses TRAIN datasets to a single MTC_SOT_P1 entry.
    In reproduce mode, leaves TRAIN datasets and ratios untouched."""

    yaml_path = os.path.join(REPO_DIR, 'experiments', SCRIPT_NAME, f'{CONFIG_NAME}.yaml')
    if not os.path.exists(yaml_path):
        print(f' YAML not found at {yaml_path} — skipping overrides')
        return

    with open(yaml_path, 'r') as f:
        content = f.read()

    if not reproduce:
        # Collapse TRAIN datasets down to single entry (MTC_SOT_P1)
        # Target only the TRAIN block by anchoring on it, leaving VAL block untouched
        content = re.sub(
            r'(TRAIN:\s*\n\s+DATASETS_NAME:\s*\n)(\s+-\s+\S+\n)+',
            r'\1    - MTC_SOT_P1\n',
            content
        )
        content = re.sub(
            r'(TRAIN:\s*\n\s+DATASETS_NAME:\s*\n\s+-\s+MTC_SOT_P1\s*\n\s+DATASETS_RATIO:\s*\n)(\s+-\s+\S+\n)+',
            r'\1      - 1\n',
            content
        )
        print('YAML override: DATA.TRAIN.DATASETS_NAME → [MTC_SOT_P1]')
        print('YAML override: DATA.TRAIN.DATASETS_RATIO → [1]')
    else:
        print('Reproduce mode: YAML TRAIN datasets and ratios left untouched.')

    # Always: patch teacher path to the staged checkpoint
    content = re.sub(
        r'(TEACHER_PATH:\s*).*',
        f'\\g<1>"{teacher_path}"',
        content
    )
    print(f' YAML override: TEACHER_PATH → {teacher_path}')

    # Optional hyperparam overrides
    if lr is not None:
        content = re.sub(r'(LR:\s*)[\d.eE+-]+', f'\\g<1>{lr}', content)
        print(f' YAML override: LR → {lr}')
    if epochs is not None:
        content = re.sub(r'(?m)^(\s+EPOCH:\s*)\d+', f'\\g<1>{epochs}', content, count=1)
        print(f' YAML override: TRAIN.EPOCH → {epochs}')
    if batch_size is not None:
        content = re.sub(r'(BATCH_SIZE:\s*)\d+', f'\\g<1>{batch_size}', content)
        print(f' YAML override: BATCH_SIZE → {batch_size}')

    with open(yaml_path, 'w') as f:
        f.write(content)

#  Main
def main():
    args = parse_args()
    validate_args(args)

    print('\n UETrack Training')
    if args.reproduce:
        print('  mode              : reproduce (all 5 partitions)')
        print(f'  p1                : {args.p1}')
        print(f'  p2                : {args.p2}')
        print(f'  p3                : {args.p3}')
        print(f'  p4                : {args.p4}')
        print(f'  frames            : {args.frames}')
    else:
        print('  mode              : simple (single dataset)')
        print(f'  train_dataset     : {args.train_dataset}')
    print(f'  val_dataset       : {args.val_dataset}')
    print(f'  checkpoint        : {args.checkpoint}')
    print(f'  teacher_checkpoint: {args.teacher_checkpoint}')
    print(f'  save_dir          : {SAVE_DIR}')
    print(f'  seed              : {args.seed}')
    if args.lr:         print(f'  lr override       : {args.lr}')
    if args.epochs:     print(f'  epochs override   : {args.epochs}')
    if args.batch_size: print(f'  batch_size override: {args.batch_size}')
    print('\n')

    # 1. Python path
    setup_python_path()

    # 2. Stage checkpoints
    stage_student_checkpoint(args.checkpoint)
    staged_teacher = stage_teacher_checkpoint(args.teacher_checkpoint)

    # 3. Generate and patch local.py
    generate_local_file()
    patch_local_file(
        val_dataset=args.val_dataset,
        reproduce=args.reproduce,
        train_dataset=args.train_dataset,
        p1=args.p1, p2=args.p2, p3=args.p3, p4=args.p4, frames=args.frames,
    )

    # 4. Apply YAML overrides (teacher path always; datasets only in simple mode;
    #    lr/epochs/batch_size optional)
    apply_yaml_overrides(
        args.lr, args.epochs, args.batch_size,
        staged_teacher, reproduce=args.reproduce,
    )

    # 5. Launch training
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
    )

if __name__ == '__main__':
    main()