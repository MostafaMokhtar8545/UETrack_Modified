"""
slim.py — Strip text_encoder, adjust_layers, and interface_text_proj from a UETrack checkpoint
===============================================================================================
Usage:
    python slim.py <checkpoint_path> [--output <path>]

If --output is omitted, defaults to ./slim_model/uetrack_small_slim.pth.tar.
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
OUTPUT_NAME     = 'uetrack_small_slim.pth.tar'
KEEP_KEYS = ['epoch', 'net_type', 'net', 'net_info', 'settings']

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

    # Validate top-level keys 
    missing = [k for k in KEEP_KEYS if k not in ckpt]
    if missing:
        print(f"Checkpoint missing expected keys: {missing}")
        sys.exit(1)

    #  Strip net sub-keys 
    net = ckpt['net']
    cleaned_net = OrderedDict(
        (k, v) for k, v in net.items()
        if not any(k.startswith(p) for p in REMOVE_PREFIXES)
    )

    print(f"\nNet keys — original: {len(net)}  →  slim: {len(cleaned_net)}")
    print(f"Removed prefixes: {REMOVE_PREFIXES}")

    # Build slim checkpoint 
    slim_ckpt = {k: ckpt[k] for k in KEEP_KEYS}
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
                        help='Output path for slimmed checkpoint (default: ./slim_model/uetrack_small_slim.pth.tar)')
    args = parser.parse_args()

    make_slim(args.checkpoint, args.output)