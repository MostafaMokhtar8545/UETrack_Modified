"""
ONNX-compatible wrapper for UETrack inference.

Strips Python list wrappers, text encoder branches, and
config-dependent conditionals. Keeps the same weights.

Usage:
    wrapper = UETrackONNX(encoder_body, decoder)
    wrapper.load_state_dict(state_dict, strict=False)
    torch.onnx.export(wrapper, (template, search, anno), "model.onnx")
"""

import torch
from torch import nn
import torch.nn.functional as F
import math


class UETrackEncoderONNX(nn.Module):
    """Encoder forward: template + search + anno → encoded features.

    Matches Fast_iTPN.prepare_tokens_with_masks + forward_features + forward,
    but with Python list inputs replaced by stacked tensors.

    This is a *wrapper* around a Fast_iTPN encoder body.  It shares the
    encoder's weights by holding a reference to it and calling its internal
    methods after unrolling list/tuple Python wrappers.
    """

    def __init__(self, encoder_body):
        super().__init__()
        self.body = encoder_body

    def forward(self, template, search, template_anno):
        """Args:
            template:      (1, 3, 112, 112)
            search:        (1, 3, 224, 224)
            template_anno: (1, 4)  normalized (x, y, w, h)
        Returns:
            features: (1, num_tokens, 384)
        """
        body = self.body
        B = search.size(0)

        # -----------------------------------------------------------------
        # 1. Channel matching  (in_chans=6 but input is RGB → duplicate)
        # -----------------------------------------------------------------
        if body.patch_embed.proj.in_channels == 6 and template.size(1) == 3:
            template = torch.cat([template, template], dim=1)
            search = torch.cat([search, search], dim=1)

        # -----------------------------------------------------------------
        # 2. Patch embed  (separately for template & search)
        # -----------------------------------------------------------------
        z = body.patch_embed(template)          # (1, num_patches_z, D)  or conv-grid shape
        x = body.patch_embed(search)            # (1, num_patches_x, D)

        # -----------------------------------------------------------------
        # 3. Conv stages  (run separately)
        # -----------------------------------------------------------------
        for blk in body.blocks[:-body.num_main_blocks]:
            z = blk(z)
            x = blk(x)

        # -----------------------------------------------------------------
        # 4. Flatten spatial dims  (already flat from PatchEmbed or flatten)
        # -----------------------------------------------------------------
        # If PatchEmbed returns 4D grid, flatten to (B, N, C)
        if z.dim() == 4:
            z = z.flatten(2).transpose(1, 2)
        if x.dim() == 4:
            x = x.flatten(2).transpose(1, 2)

        # -----------------------------------------------------------------
        # 5. Add positional embeddings
        # -----------------------------------------------------------------
        if body.pos_embed is not None:
            x = x + body.pos_embed[:, :body.num_patches_search, :]
            z = z + body.pos_embed[:, body.num_patches_search:, :]

        # -----------------------------------------------------------------
        # 6. Add token type indicate  (foreground/background/search embeddings)
        # -----------------------------------------------------------------
        if body.token_type_indicate:
            search_token = body.search_token.unsqueeze(0).unsqueeze(1)
            x = x + search_token
            # Foreground/background mask for template
            z_indicate_mask = body.create_mask(template, template_anno)
            z_indicate_mask = z_indicate_mask.unfold(
                1, body.patch_size, body.patch_size
            ).unfold(2, body.patch_size, body.patch_size)
            z_indicate_mask = z_indicate_mask.mean(dim=(3, 4)).flatten(1)
            tgt = body.template_foreground_token.unsqueeze(0).unsqueeze(1)
            bg = body.template_background_token.unsqueeze(0).unsqueeze(1)
            z_indicate = tgt * z_indicate_mask.unsqueeze(-1) + bg * (1 - z_indicate_mask.unsqueeze(-1))
            z = z + z_indicate

        # -----------------------------------------------------------------
        # 7. Reshape batch
        # -----------------------------------------------------------------
        z = z.reshape(B, -1, z.size(-1))        # (B, num_template_tokens, D)
        x = x.reshape(B, -1, x.size(-1))        # (B, num_search_tokens, D)

        # -----------------------------------------------------------------
        # 8. Concatenate [search, template] — no text in inference
        # -----------------------------------------------------------------
        xz = torch.cat([x, z], dim=1)

        # -----------------------------------------------------------------
        # 9. Prepend cls token
        # -----------------------------------------------------------------
        if body.cls_token is not None:
            cls_tokens = body.cls_token.expand(B, -1, -1)
            xz = torch.cat([cls_tokens, xz], dim=1)

        # -----------------------------------------------------------------
        # 10. Dropout + transformer blocks
        # -----------------------------------------------------------------
        xz = body.pos_drop(xz)
        for blk in body.blocks[-body.num_main_blocks:]:
            xz = blk(xz, None, None)

        # -----------------------------------------------------------------
        # 11. Final norm
        # -----------------------------------------------------------------
        xz = body.norm(xz)
        if body.fc_norm is not None:
            xz = body.fc_norm(xz)

        return xz


class UETrackDecoderONNX(nn.Module):
    """Decoder forward: features → score_map + pred_box + size_map + offset_map.

    Duplicates UETrack.forward_decoder + CenterPredictor.forward + cal_bbox,
    with class_token and decoder_type hard-coded for inference config.

    Accepts the full (B, N, C) features from the encoder and
    slices out only the search tokens internally.
    """

    def __init__(self, decoder, num_patch_x, fx_sz, class_token=True):
        super().__init__()
        self.decoder = decoder
        self.num_patch_x = num_patch_x
        self.fx_sz = fx_sz
        self.class_token = class_token

    def forward(self, features):
        """Args:
            features: (B, N, C) — full encoder output including cls + search + template
        Returns:
            score_map: (B, 1, fx_sz, fx_sz)
            pred_box:  (B, 4)
            size_map:  (B, 2, fx_sz, fx_sz)
            offset_map:(B, 2, fx_sz, fx_sz)
        """
        # Slice search tokens
        if self.class_token:
            feature = features[:, 1:self.num_patch_x + 1, :]
        else:
            feature = features[:, :self.num_patch_x, :]

        # Reshape to spatial grid
        bs, HW, C = feature.size()
        feature = feature.permute(0, 2, 1).contiguous()
        feature = feature.view(bs, C, self.fx_sz, self.fx_sz)

        # Decoder forward
        score_map_ctr, size_map, offset_map = self.decoder.get_score_map(feature)
        pred_box = self.decoder.cal_bbox(score_map_ctr, size_map, offset_map)

        return score_map_ctr, pred_box, size_map, offset_map


class UETrackONNX(nn.Module):
    """Combined encoder + decoder for single-step ONNX export.

    Inputs:  template(1,3,112,112), search(1,3,224,224), template_anno(1,4)
    Outputs: score_map, pred_box, size_map, offset_map
    """

    def __init__(self, encoder_body, decoder, num_patch_x, fx_sz, class_token=True):
        super().__init__()
        self.encoder = UETrackEncoderONNX(encoder_body)
        self.decoder_head = UETrackDecoderONNX(decoder, num_patch_x, fx_sz, class_token)

    def forward(self, template, search, template_anno):
        features = self.encoder(template, search, template_anno)
        return self.decoder_head(features)
