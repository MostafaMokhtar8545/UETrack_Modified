"""
UETrackONNX — single forward for ONNX export.

Wraps encoder_body + decoder into one graph that accepts
6-channel template/search images and outputs the tracked box
with Hann window baked in.

Inputs:  template(1,6,112,112), search(1,6,224,224), template_anno(1,4)
Outputs: score_map(1,1,14,14), pred_box(1,4), size_map(1,2,14,14),
         offset_map(1,2,14,14), conf_score(1,1)
"""

import torch
from torch import nn


class UETrackONNX(nn.Module):
    def __init__(self, encoder_body, decoder, num_patch_x, fx_sz,
                 class_token, output_window):
        super().__init__()
        self.body = encoder_body
        self.decoder = decoder
        self.num_patch_x = num_patch_x
        self.fx_sz = fx_sz
        self.class_token = class_token
        self.register_buffer('output_window', output_window)

    def forward(self, template, search, template_anno):
        body = self.body
        B = search.size(0)

        # Patch embed (separately for template & search)
        z = body.patch_embed(template)
        x = body.patch_embed(search)

        # Conv stages (run separately)
        for blk in body.blocks[:-body.num_main_blocks]:
            z = blk(z)
            x = blk(x)

        # Flatten spatial dims
        if z.dim() == 4:
            z = z.flatten(2).transpose(1, 2)
        if x.dim() == 4:
            x = x.flatten(2).transpose(1, 2)

        # Positional embeddings
        if body.pos_embed is not None:
            x = x + body.pos_embed[:, :body.num_patches_search, :]
            z = z + body.pos_embed[:, body.num_patches_search:, :]

        # Token type indicate
        if body.token_type_indicate:
            search_token = body.search_token.unsqueeze(0).unsqueeze(1)
            x = x + search_token
            z_indicate_mask = body.create_mask(template, template_anno)
            z_indicate_mask = z_indicate_mask.unfold(
                1, body.patch_size, body.patch_size
            ).unfold(2, body.patch_size, body.patch_size)
            z_indicate_mask = z_indicate_mask.mean(dim=(3, 4)).flatten(1)
            tgt = body.template_foreground_token.unsqueeze(0).unsqueeze(1)
            bg = body.template_background_token.unsqueeze(0).unsqueeze(1)
            z_indicate = tgt * z_indicate_mask.unsqueeze(-1) + bg * (1 - z_indicate_mask.unsqueeze(-1))
            z = z + z_indicate

        # Reshape batch
        z = z.reshape(B, -1, z.size(-1))
        x = x.reshape(B, -1, x.size(-1))

        # Concatenate [search, template]
        xz = torch.cat([x, z], dim=1)

        # Prepend cls token
        if body.cls_token is not None:
            cls_tokens = body.cls_token.expand(B, -1, -1)
            xz = torch.cat([cls_tokens, xz], dim=1)

        # Transformer blocks (with shared relative position bias)
        rel_pos_bias = body.rel_pos_bias() if body.rel_pos_bias is not None else None
        xz = body.pos_drop(xz)
        for blk in body.blocks[-body.num_main_blocks:]:
            xz = blk(xz, None, rel_pos_bias)

        # Final norm
        xz = body.norm(xz)
        if body.fc_norm is not None:
            xz = body.fc_norm(xz)

        # Slice search tokens
        if self.class_token:
            feature = xz[:, 1:self.num_patch_x + 1, :]
        else:
            feature = xz[:, :self.num_patch_x, :]

        # Reshape to spatial grid
        bs, HW, C = feature.size()
        feature = feature.permute(0, 2, 1).contiguous()
        feature = feature.view(bs, C, self.fx_sz, self.fx_sz)

        # Decoder
        # get_score_map returns 5 vals for CenterPredictor (3 useful + 2 raw logits for distillation)
        score_map_ctr, size_map, offset_map, *_ = self.decoder.get_score_map(feature)
        response = self.output_window * score_map_ctr
        pred_box, conf_score = self.decoder.cal_bbox(
            response, size_map, offset_map, return_score=True)

        return score_map_ctr, pred_box, size_map, offset_map, conf_score
