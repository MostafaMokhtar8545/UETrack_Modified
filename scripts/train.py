#!/usr/bin/env python3
"""
train.py — UETrack fine-tuning script
Place in the repo root. Run setup.py before this.

Usage:
    python train.py \
        --train_dataset /path/to/train \
        --val_dataset   /path/to/val \
        --checkpoint    /path/to/student.pth.tar \
        --teacher_checkpoint /path/to/teacher.pth.tar

Optional overrides:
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

    # Required
    parser.add_argument('--train_dataset',      type=str, required=True,
                        help='Path to training dataset (frames + annotation convention)')
    parser.add_argument('--val_dataset',        type=str, required=True,
                        help='Path to validation dataset (frames + annotation convention)')
    parser.add_argument('--checkpoint',         type=str, required=True,
                        help='Student checkpoint (.pth.tar) — pretrained or interrupted run')
    parser.add_argument('--teacher_checkpoint', type=str, required=True,
                        help='Teacher checkpoint (.pth.tar) — SUTrack')

    # Optional hyperparam overrides
    parser.add_argument('--seed',       type=int,   default=42,    help='Random seed (default: 42)')
    parser.add_argument('--lr',         type=float, default=None,  help='Override learning rate in YAML')
    parser.add_argument('--epochs',     type=int,   default=None,  help='Override number of epochs in YAML')
    parser.add_argument('--batch_size', type=int,   default=None,  help='Override batch size in YAML')

    return parser.parse_args()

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

def patch_local_file(train_dataset, val_dataset):
    with open(LOCAL_TRAIN_PATH, 'r') as f:
        content = f.read()

    # Inject dataset paths after the lasot_dir line (same anchor as notebook)
    # mtc_sot_p1_path → train dataset (MTC_SOT_P1 is the single train dataset we use)
    # aerial_sot_val_path → val dataset (AERIAL_SOT_VAL)
    injection = (
        f"        self.lasot_dir = '/kaggle/working/UETrack/data/lasot'\n"
        f"        self.mtc_sot_p1_path = '{os.path.abspath(train_dataset)}'\n"
        f"        self.aerial_sot_val_path = '{os.path.abspath(val_dataset)}'\n"
    )

    new_content = content.replace(
        "        self.lasot_dir = '/kaggle/working/UETrack/data/lasot'",
        injection
    )

    if new_content == content:
        print('Warning: anchor line not found in local.py — patching skipped.')
        print('Check LOCAL_TRAIN_PATH and the lasot_dir anchor in local.py.')
    else:
        with open(LOCAL_TRAIN_PATH, 'w') as f:
            f.write(new_content)
        print(f' local.py patched')
        print(f'   train (mtc_sot_p1_path)    → {os.path.abspath(train_dataset)}')
        print(f'   val   (aerial_sot_val_path) → {os.path.abspath(val_dataset)}')

# YAML Overrides 
def apply_yaml_overrides(lr, epochs, batch_size, teacher_path):
    """Patch the experiment YAML in-place — always patches datasets and teacher path,
    optionally overrides lr, epochs, batch_size."""

    yaml_path = os.path.join(REPO_DIR, 'experiments', SCRIPT_NAME, f'{CONFIG_NAME}.yaml')
    if not os.path.exists(yaml_path):
        print(f' YAML not found at {yaml_path} — skipping overrides')
        return

    with open(yaml_path, 'r') as f:
        content = f.read()

    ONE_DATASET = True
    if ONE_DATASET:
        # collapse TRAIN datasets down to single entry (MTC_SOT_P1)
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
        # Match only standalone EPOCH: (not LR_DROP_EPOCH, TEST.EPOCH etc.)
        # count=1 ensures only the first match (TRAIN.EPOCH) is replaced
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

    print('\n UETrack Training')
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
    patch_local_file(args.train_dataset, args.val_dataset)

    # 4. Apply YAML overrides (datasets + teacher path always; lr/epochs/batch_size optional)
    apply_yaml_overrides(args.lr, args.epochs, args.batch_size, staged_teacher)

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