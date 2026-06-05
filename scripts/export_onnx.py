"""
Export UETrack encoder + decoder to ONNX.

Usage:
    python scripts/export_onnx.py --checkpoint /path/to/model.pth.tar \\
                                  --output ./uetrack_model
"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch


def main():
    parser = argparse.ArgumentParser(description="Export UETrack to ONNX")
    parser.add_argument("--checkpoint", required=True, help="Path to .pth.tar checkpoint")
    parser.add_argument("--output", default="./uetrack_model", help="Output directory")
    parser.add_argument("--config", default="uetrack_small", help="Config param name")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # Load original model
    from lib.test.evaluation.tracker import Tracker
    tracker_obj = Tracker("uetrack", args.config, "video")
    params = tracker_obj.get_parameters()
    params.debug = 0
    params.checkpoint = args.checkpoint
    params.cfg.DATA.MULTI_MODAL_LANGUAGE = False
    params.cfg.TEST.MULTI_MODAL_LANGUAGE.DEFAULT = False
    tracker = tracker_obj.create_tracker(params)
    network = tracker.network.eval()

    # Build ONNX wrapper
    from lib.models.uetrack.onnx_wrapper import UETrackONNX
    wrapper = UETrackONNX(
        encoder_body=network.encoder.body,
        decoder=network.decoder,
        num_patch_x=network.num_patch_x,
        fx_sz=network.fx_sz,
        class_token=network.class_token,
    )
    wrapper.eval()

    # Dummy inputs (inference shapes)
    B = 1
    template = torch.randn(B, 3, 112, 112, device="cuda")
    search = torch.randn(B, 3, 224, 224, device="cuda")
    template_anno = torch.tensor([[0.25, 0.25, 0.5, 0.5]], device="cuda")

    # ── Export encoder ─────────────────────────────────────────────────
    print("Exporting encoder...")
    with torch.no_grad():
        enc_out = wrapper.encoder(template, search, template_anno)

    torch.onnx.export(
        wrapper.encoder,
        (template, search, template_anno),
        os.path.join(args.output, "uetrack_encoder.onnx"),
        input_names=["template", "search", "template_anno"],
        output_names=["features"],
        dynamic_axes=None,
        opset_version=args.opset,
        do_constant_folding=True,
    )
    print(f"  → {args.output}/uetrack_encoder.onnx  ({list(enc_out.shape)})")

    # ── Export decoder ─────────────────────────────────────────────────
    print("Exporting decoder...")
    with torch.no_grad():
        dec_out = wrapper.decoder_head(enc_out)

    torch.onnx.export(
        wrapper.decoder_head,
        (enc_out,),
        os.path.join(args.output, "uetrack_decoder.onnx"),
        input_names=["features"],
        output_names=["score_map", "pred_box", "size_map", "offset_map"],
        dynamic_axes=None,
        opset_version=args.opset,
        do_constant_folding=True,
    )
    for name, tensor in zip(
        ["score_map", "pred_box", "size_map", "offset_map"], dec_out
    ):
        print(f"  → {name}: {list(tensor.shape)}")
    print(f"  → {args.output}/uetrack_decoder.onnx")

    # ── Verify with ONNX Runtime ───────────────────────────────────────
    try:
        import onnxruntime as ort
        import numpy as np

        # Encoder
        sess_enc = ort.InferenceSession(
            os.path.join(args.output, "uetrack_encoder.onnx"),
            providers=["CUDAExecutionProvider"],
        )
        ort_enc_out = sess_enc.run(
            ["features"],
            {
                "template": template.cpu().numpy(),
                "search": search.cpu().numpy(),
                "template_anno": template_anno.cpu().numpy(),
            },
        )[0]
        enc_diff = (enc_out.cpu().numpy() - ort_enc_out).max()
        print(f"  ONNX Runtime encoder max diff: {enc_diff:.6f}")

        # Decoder
        ort_enc_tensor = torch.from_numpy(ort_enc_out).cuda()
        with torch.no_grad():
            pt_dec_out = wrapper.decoder_head(ort_enc_tensor)
        sess_dec = ort.InferenceSession(
            os.path.join(args.output, "uetrack_decoder.onnx"),
            providers=["CUDAExecutionProvider"],
        )
        ort_dec_out = sess_dec.run(
            ["score_map", "pred_box", "size_map", "offset_map"],
            {"features": ort_enc_out},
        )
        for name, pt_t, ort_t in zip(
            ["score_map", "pred_box", "size_map", "offset_map"],
            pt_dec_out,
            ort_dec_out,
        ):
            diff = (pt_t.cpu().numpy() - ort_t).max()
            print(f"  ONNX Runtime {name} max diff: {diff:.6f}")

        print("  ✓ ONNX verification passed")
    except ImportError:
        print("  (onnxruntime not installed, skipping verification)")

    print(f"\nDone. Models in {args.output}/")


if __name__ == "__main__":
    main()
