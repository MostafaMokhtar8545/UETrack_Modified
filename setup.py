"""
setup.py — UETrack Kaggle Setup Script
========================================
Run this once at the start of every Kaggle session before infer.py or train.py.

What it does:
  1. Installs all required dependencies
  2. Sets up Python path and PYTHONPATH
  3. Applies patches to fastitpn.py
  4. Generates local.py files via create_default_local_file.py
  5. Suppresses TensorFlow / XLA noise

Usage:
  python setup.py
"""

import os
import sys
import subprocess

#  Config
ROOT = os.path.dirname(os.path.abspath(__file__))

PACKAGES = [
    'PyYAML',
    'easydict',
    'cython',
    'opencv-python',
    'pandas',
    'tqdm',
    'pycocotools',
    'jpeg4py',
    'tb-nightly',
    'colorama',
    'lmdb',
    'scipy',
    'yacs',
    'scikit-image',
    'timm==0.9.2',
    'thop',
    'einops',
    'onnxscript',
    'onnxruntime-gpu>=1.19,<1.27',  # <1.27 needed for CUDA 12 (1.27+ requires CUDA 13)
    'gdown',
]


def step_check_repo():
    """Validate that required directories and files exist."""
    print("\n  Checking repository structure")
    
    required_dirs = [
        'lib',
        'lib/train',
        'lib/test',
        'lib/models/uetrack',
        'tracking',
        'experiments',
        'scripts',
    ]
    
    required_files = [
        'lib/models/uetrack/fastitpn.py',
        'tracking/create_default_local_file.py',
        'experiments/uetrack/uetrack_small.yaml',
        'experiments/uetrack/uetrack_base.yaml',
        'scripts/train.py',
        'scripts/slim.py',
        'scripts/infer.py',
    ]
    
    missing = []
    
    for d in required_dirs:
        path = os.path.join(ROOT, d)
        if os.path.isdir(path):
            print(f"    ✓ {d}/")
        else:
            print(f"    ✗ {d}/")
            missing.append(d)
    
    for f in required_files:
        path = os.path.join(ROOT, f)
        if os.path.isfile(path):
            print(f"    ✓ {f}")
        else:
            print(f"    ✗ {f}")
            missing.append(f)
    
    if missing:
        print(f"\n  [ERROR] Missing directories/files: {', '.join(missing)}")
        return False
    
    return True


def step_env():
    """Suppress TensorFlow / XLA noise."""
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    os.environ['PYTHONWARNINGS']        = 'ignore'
    print(" Environment variables set")


def step_install():
    """Install all required packages."""
    print("\n Installing dependencies ")
    failed = []
    for pkg in PACKAGES:
        result = subprocess.run(
            ['pip', 'install', '-q', pkg],
            capture_output=True, text=True
        )
        status = 'installed' if result.returncode == 0 else 'not installed'
        print(f"  {status} {pkg}")
        if result.returncode != 0:
            failed.append(pkg)

    if failed:
        print(f"\n  [WARNING] Failed to install: {', '.join(failed)}")
    else:
        print("\n  All packages installed successfully")


def step_paths():
    """Add repo root and lib/train to sys.path and PYTHONPATH."""
    train_path = os.path.join(ROOT, 'lib', 'train')

    for p in [ROOT, train_path]:
        if p not in sys.path:
            sys.path.insert(0, p)

    existing = os.environ.get('PYTHONPATH', '')
    os.environ['PYTHONPATH'] = f"{ROOT}:{train_path}:{existing}"

    print("\nPython paths configured")
    print(f" ROOT: {ROOT}")
    print(f" train_path : {train_path}")





def step_local():
    """Generate local.py files for train and test."""
    script = os.path.join(ROOT, 'tracking', 'create_default_local_file.py')

    if not os.path.exists(script):
        print(f"\n  [WARNING] create_default_local_file.py not found — skipping")
        return

    result = subprocess.run(
        [
            sys.executable, script,
            '--workspace_dir', ROOT,
            '--data_dir',      os.path.join(ROOT, 'data'),
            '--save_dir',      ROOT,
        ],
        capture_output=True, text=True, cwd=ROOT
    )

    if result.returncode == 0:
        print("\n local.py files generated")
    else:
        print("\n create_default_local_file.py failed")
        print(f"stderr: {result.stderr.strip()}")


#  Entry point
def main():
    print("═" * 55)
    print("  UETrack Setup")
    print(f"  Root: {ROOT}")
    print("═" * 55)

    if not step_check_repo():
        print("\n[ERROR] Repository structure validation failed")
        sys.exit(1)

    step_env()
    step_install()
    step_paths()
    step_local()

    print("\n" + "═" * 55)
    print("  Setup complete. You can now run:")
    print("    python scripts/train.py --train_dataset ... --val_dataset ...")
    print("    python scripts/infer.py --mode frames-eval --dataset ...")
    print("═" * 55 + "\n")


if __name__ == "__main__":
    main()