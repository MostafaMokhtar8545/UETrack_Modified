"""
slim.py — Strip text_encoder, adjust_layers, and interface_text_proj from a UETrack checkpoint
===============================================================================================
Usage:
    python slim.py <checkpoint_path> [--output <path>] [--config uetrack_small]

If --output is omitted, the default output path is derived from --config:
    ./slim_model/<config>_slim.pth.tar
    e.g. --config uetrack_small  → ./slim_model/uetrack_small_slim.pth.tar
         --config uetrack_base   → ./slim_model/uetrack_base_slim.pth.tar
"""

import sys
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import torch
from collections import OrderedDict

#  Config
REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Go up one level from /scripts
REMOVE_PREFIXES = ['text_encoder']  # interface_text_proj preserved (tiny ~0.2M params, needed for cached text embed projection)
OUTPUT_DIR = os.path.join(os.getcwd(), 'slim_model')
OUTPUT_NAME     = 'uetrack_small_slim.pth.tar'  # default; overridden by --config
KEEP_KEYS = ['epoch', 'net_type', 'net', 'net_info', 'settings']
SWA_KEYS = ['val_iou']  # optional keys found only in SWA checkpoints

#  Core
def make_slim(ckpt_path: str, output_path=None):
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    sys.path.insert(0, REPO_DIR)
    if output_path is None:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        output_path = os.path.join(OUTPUT_DIR, OUTPUT_NAME)
    else:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

    print(f"Loading: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)

    # 'net' is the only required key — everything else is optional
    if 'net' not in ckpt:
        print("Checkpoint has no 'net' key — nothing to slim.")
        sys.exit(1)

    missing = [k for k in KEEP_KEYS if k not in ckpt]
    if missing:
        print(f"Note: checkpoint missing optional keys: {missing}")
        print(f"  (SWA checkpoints lack net_info/settings — this is expected)")

    #  Strip net sub-keys 
    net = ckpt['net']
    cleaned_net = OrderedDict(
        (k, v) for k, v in net.items()
        if not any(k.startswith(p) for p in REMOVE_PREFIXES)
    )

    print(f"\nNet keys — original: {len(net)}  →  slim: {len(cleaned_net)}")
    print(f"Removed prefixes: {REMOVE_PREFIXES}")

    # Build slim checkpoint from whatever KEEP_KEYS are present
    slim_ckpt = {k: ckpt[k] for k in KEEP_KEYS if k in ckpt}
    # Also preserve any SWA-specific keys (val_iou)
    for k in SWA_KEYS:
        if k in ckpt:
            slim_ckpt[k] = ckpt[k]
    slim_ckpt['net'] = cleaned_net
    slim_ckpt['epoch'] = 0  # reset epoch — optimizer is stripped so continued training doesn't make sense

    torch.save(slim_ckpt, output_path)

    # Size report 
    original_mb = os.path.getsize(ckpt_path) / 1024 / 1024
    slim_mb     = os.path.getsize(output_path) / 1024 / 1024

    print(f"\nOriginal : {original_mb:.1f} MB")
    print(f"Slim     : {slim_mb:.1f} MB")
    print(f"Reduction: {original_mb - slim_mb:.1f} MB ({(1 - slim_mb / original_mb) * 100:.1f}%)")
    print(f"\n Saved to: {output_path}")


#  Entry point
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Slim a UETrack checkpoint')
    parser.add_argument('checkpoint', help='Path to checkpoint (.pth.tar)')
    parser.add_argument('--output', default=None,
                        help='Output path for slimmed checkpoint (default: derived from --config)')
    parser.add_argument('--config', type=str, default='uetrack_small',
                        choices=['uetrack_small', 'uetrack_base'],
                        help='Model config name (default: uetrack_small). Used to derive default output path.')
    args = parser.parse_args()

    # Derive default output name from config if not specified
    if args.output is None:
        output_name = f'{args.config}_slim.pth.tar'
        args.output = os.path.join(OUTPUT_DIR, output_name)

    make_slim(args.checkpoint, args.output)