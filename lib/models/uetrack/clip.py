import os
import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_

CLIP_EMBED_DIM = 768  # ViT-L/14 text embedding dimension (hardcoded so lazy init doesn't need CLIP)


class TextEncoder(nn.Module):
    def __init__(self, type, out_channel, lazy=True):
        super().__init__()
        self.lazy = lazy
        if not lazy:
            import clip
            device = "cuda" if torch.cuda.is_available() else "cpu"
            self.clip, self.preprocess = clip.load(type, device=device)
            clip_embed_dim = self.clip.text_projection.size(1)
        else:
            self.clip = None
            clip_embed_dim = CLIP_EMBED_DIM
            # Load cached zero-text CLIP embedding so forward() doesn't need CLIP
            cache_path = os.path.join(os.path.dirname(__file__), '..', '..', 'train', 'actors', 'zero_text_embed_raw.pth')
            self.register_buffer('cached_src', torch.load(cache_path, map_location='cpu', weights_only=True))
        self.textencoder_dim = clip_embed_dim
        self.norm1 = nn.LayerNorm(clip_embed_dim)
        self.text_proj = nn.Linear(clip_embed_dim, out_channel)
        self.norm2 = nn.LayerNorm(out_channel)
        trunc_normal_(self.text_proj.weight, std=.02)
        nn.init.constant_(self.text_proj.bias, 0)

    @property
    def dtype(self):
        return self.text_proj.weight.dtype

    def forward(self, text_data):
        if self.lazy:
            # text_data token IDs are ignored — use cached embedding broadcast to batch
            batch = text_data.shape[0]
            text_src = self.cached_src.expand(batch, -1).type(self.dtype)
        else:
            text_src = self.clip.encode_text(text_data).type(self.dtype)
        text_src_teacher = self.text_proj(text_src)
        text_src_teacher = text_src_teacher.unsqueeze(1)
        return text_src_teacher, text_src


def build_textencoder(cfg, teacher_encoder, enabled=True, lazy=True):
    if not enabled:
        print("  [clip] build_textencoder called but CLIP is disabled — skipping")
        return None
    if lazy:
        print("  [clip] Building text_encoder in lazy mode (no CLIP load, text_proj only)")
        teacher_encoder_num_channels_enc = teacher_encoder.num_channels
        return TextEncoder(cfg.MODEL.TEXT_ENCODER.TYPE, teacher_encoder_num_channels_enc, lazy=True)
    print("  [clip] WARNING: CLIP is being loaded!")
    teacher_encoder_num_channels_enc = teacher_encoder.num_channels
    return TextEncoder(cfg.MODEL.TEXT_ENCODER.TYPE, teacher_encoder_num_channels_enc, lazy=False)
