"""Test UETrackONNX wrapper outputs match the original model."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Path to .pth.tar checkpoint")
    parser.add_argument("--config", default="uetrack_small", help="Config param name")
    args = parser.parse_args()

    # Build original model
    from lib.test.evaluation.tracker import Tracker
    tracker_obj = Tracker("uetrack", args.config, "video")
    params = tracker_obj.get_parameters()
    params.checkpoint = args.checkpoint
    params.cfg.DATA.MULTI_MODAL_LANGUAGE = False
    params.cfg.TEST.MULTI_MODAL_LANGUAGE.DEFAULT = False
    tracker = tracker_obj.create_tracker(params)
    orig_net = tracker.network.eval()

    # Build ONNX wrapper
    from lib.models.uetrack.onnx_wrapper import UETrackONNX
    enc_body = orig_net.encoder.body
    decoder = orig_net.decoder

    num_patch_x = orig_net.num_patch_x      # 196
    fx_sz = orig_net.fx_sz                   # 14
    class_token = orig_net.class_token       # True

    wrapper = UETrackONNX(enc_body, decoder, num_patch_x, fx_sz, class_token)
    wrapper.eval()

    # Copy weights (wrapper shares references to encoder.body and decoder)
    # Already shared since we passed the exact same modules.
    # Verify by checking parameter pointers:
    same_params = all(
        (p1.data_ptr() == p2.data_ptr())
        for (n1, p1), (n2, p2) in zip(wrapper.encoder.body.named_parameters(),
                                      enc_body.named_parameters())
    )
    print(f"Weights shared (same memory): {same_params}")

    # Create test input
    B = 1
    template = torch.randn(B, 3, 112, 112).cuda()
    search = torch.randn(B, 3, 224, 224).cuda()
    template_anno = torch.tensor([[0.3, 0.3, 0.4, 0.4]]).cuda()  # normalized (x, y, w, h)

    # ─── Encoder comparison ────────────────────────────────────────────────
    with torch.no_grad():
        # Original: forward_encoder expects lists
        orig_enc_out, _, _ = orig_net.forward_encoder(
            [template], [search], [template_anno], text_src=None, task_index=None
        )
        # orig_enc_out is [Tensor(1, 246, 384)]

        # Wrapper: forward_encoder expects tensors
        wrapper_enc_out = wrapper.encoder(template, search, template_anno)
        # wrapper_enc_out is Tensor(1, 246, 384)

    orig_enc_tensor = orig_enc_out[0]   # unwrap list
    enc_diff = (orig_enc_tensor - wrapper_enc_out).abs().max().item()
    print(f"Encoder output max diff: {enc_diff:.6f}")
    assert torch.allclose(orig_enc_tensor, wrapper_enc_out, atol=1e-5), \
        f"Encoder mismatch: max diff = {enc_diff}"

    # ─── Decoder comparison ────────────────────────────────────────────────
    with torch.no_grad():
        orig_dec_out = orig_net.forward_decoder(feature=orig_enc_out)
        wrapper_score, wrapper_box, wrapper_size, wrapper_offset = \
            wrapper.decoder_head(wrapper_enc_out)

    # Compare score_map
    score_diff = (orig_dec_out['score_map'] - wrapper_score).abs().max().item()
    print(f"Score map max diff: {score_diff:.6f}")
    assert torch.allclose(orig_dec_out['score_map'], wrapper_score, atol=1e-5), \
        f"Score map mismatch: max diff = {score_diff}"

    # Compare pred_box
    box_diff = (orig_dec_out['pred_boxes'].squeeze(1) - wrapper_box).abs().max().item()
    print(f"Pred box max diff: {box_diff:.6f}")
    assert torch.allclose(orig_dec_out['pred_boxes'].squeeze(1), wrapper_box, atol=1e-5), \
        f"Pred box mismatch: max diff = {box_diff}"

    # Compare size_map
    size_diff = (orig_dec_out['size_map'] - wrapper_size).abs().max().item()
    print(f"Size map max diff: {size_diff:.6f}")
    assert torch.allclose(orig_dec_out['size_map'], wrapper_size, atol=1e-5), \
        f"Size map mismatch: max diff = {size_diff}"

    # Compare offset_map
    offset_diff = (orig_dec_out['offset_map'] - wrapper_offset).abs().max().item()
    print(f"Offset map max diff: {offset_diff:.6f}")
    assert torch.allclose(orig_dec_out['offset_map'], wrapper_offset, atol=1e-5), \
        f"Offset map mismatch: max diff = {offset_diff}"

    # ─── Combined forward ─────────────────────────────────────────────────
    with torch.no_grad():
        score2, box2, size2, offset2 = wrapper(template, search, template_anno)

    assert torch.allclose(wrapper_score, score2, atol=1e-5), "Combined forward mismatch"
    print("\n✓ ALL CHECKS PASSED")

    # ─── Export to ONNX (optional, requires torch.onnx) ───────────────────
    try:
        import onnx
        torch.onnx.export(
            wrapper.encoder,
            (template, search, template_anno),
            "/tmp/uetrack_encoder.onnx",
            input_names=["template", "search", "template_anno"],
            output_names=["features"],
            opset_version=17,
            do_constant_folding=True,
        )
        torch.onnx.export(
            wrapper.decoder_head,
            (wrapper_enc_out,),
            "/tmp/uetrack_decoder.onnx",
            input_names=["features"],
            output_names=["score_map", "pred_box", "size_map", "offset_map"],
            opset_version=17,
            do_constant_folding=True,
        )
        print("ONNX export successful → /tmp/uetrack_encoder.onnx, /tmp/uetrack_decoder.onnx")
    except Exception as e:
        print(f"ONNX export skipped: {e}")


if __name__ == "__main__":
    main()
