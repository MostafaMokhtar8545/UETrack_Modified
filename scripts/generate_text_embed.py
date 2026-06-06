"""
generate_text_embed.py — Precompute the zero-text CLIP embedding once, offline.

The text embedding for token IDs = zeros(77) is deterministic and never changes.
Instead of loading CLIP at every training start (heavy, ~250M params), we
compute it once here and save the result as a tiny ~3KB tensor.

Usage:
    pip install git+https://github.com/openai/CLIP.git   # one-time
    python scripts/generate_text_embed.py

Output:
    lib/train/actors/zero_text_embed_raw.pth
"""

import os
import sys
import torch

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_PATH = os.path.join(REPO_DIR, 'lib', 'train', 'actors', 'zero_text_embed_raw.pth')


def main():
    # Auto-install CLIP if missing
    try:
        import clip
    except ImportError:
        import subprocess
        print("CLIP not found. Installing...")
        subprocess.check_call(
            [sys.executable, '-m', 'pip', 'install',
             'git+https://github.com/openai/CLIP.git']
        )
        import clip

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load CLIP model (ViT-L/14 to match the config)
    print(f"Loading CLIP ViT-L/14 on {device}...")
    model, _ = clip.load("ViT-L/14", device=device)
    model.eval()

    # Encode the zero-text prompt (always the same)
    text = torch.zeros(1, 77, dtype=torch.long, device=device)
    with torch.no_grad():
        embedding = model.encode_text(text).cpu()  # (1, 768)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    torch.save(embedding, OUTPUT_PATH)

    print(f"\nDone! Saved to: {OUTPUT_PATH}")
    print(f"  Shape: {embedding.shape}  ({embedding.numel() * 4 / 1024:.1f} KB)")
    print(f"  Range: [{embedding.min().item():.4f}, {embedding.max().item():.4f}]")
    print(f"  Norm : {embedding.norm().item():.4f}")


if __name__ == '__main__':
    main()
