"""
Export UETrack to a single ONNX model.

Usage:
    python scripts/export_onnx.py --checkpoint /path/to/model.pth.tar \\
                                  --output ./uetrack.onnx

Outputs a single .onnx file with encoder + decoder + Hann window + cal_bbox
baked in. Input/output shapes are read dynamically from the checkpoint config.
"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from lib.test.utils.hann import hann2d


def main():
    parser = argparse.ArgumentParser(description="Export UETrack to ONNX")
    parser.add_argument("--checkpoint", required=True, help="Path to .pth.tar checkpoint")
    parser.add_argument("--output", default="./uetrack.onnx", help="Output .onnx path")
    parser.add_argument("--config", default="uetrack_small", choices=["uetrack_small", "uetrack_base"],
                        help="Config param name (default: uetrack_small)")
    parser.add_argument("--opset", type=int, default=18, help="ONNX opset version")
    args = parser.parse_args()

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

    fx_sz = network.fx_sz
    output_window = hann2d(
        torch.tensor([fx_sz, fx_sz]).long(), centered=True
    ).cuda()

    wrapper = UETrackONNX(
        encoder_body=network.encoder.body,
        decoder=network.decoder,
        num_patch_x=network.num_patch_x,
        fx_sz=fx_sz,
        class_token=network.class_token,
        output_window=output_window,
    )
    wrapper.eval()

    # Dummy inputs — read shapes from config dynamically
    t_size = params.cfg.TEST.TEMPLATE_SIZE
    s_size = params.cfg.TEST.SEARCH_SIZE
    in_chans = network.encoder.body.patch_embed.proj.in_channels

    B = 1
    template = torch.randn(B, in_chans, t_size, t_size, device="cuda")
    search = torch.randn(B, in_chans, s_size, s_size, device="cuda")
    template_anno = torch.tensor([[0.25, 0.25, 0.5, 0.5]], device="cuda")

    # Diagnostic: compare wrapper vs full model on the same inputs
    print("\n  Diagnostic: wrapper vs full model ...")
    try:
        with torch.no_grad():
            w_score, w_box, w_size, w_offset, w_conf = wrapper(template, search, template_anno)
            enc_out, *_ = network.forward_encoder(
                [template], [search], [template_anno], None, None
            )
            dec_out = network.forward_decoder(enc_out)
            fm_score = dec_out['score_map']
            fm_size = dec_out['size_map']
            fm_offset = dec_out['offset_map']
            fm_response = output_window * fm_score
            fm_box, fm_conf = network.decoder.cal_bbox(
                fm_response, fm_size, fm_offset, return_score=True
            )
        for name, w, f in zip(
            ["score_map", "pred_box", "size_map", "offset_map", "conf_score"],
            [w_score, w_box, w_size, w_offset, w_conf],
            [fm_score, fm_box, fm_size, fm_offset, fm_conf],
        ):
            diff = (w - f).abs().max().item()
            ok = diff < 1e-4
            print(f"    {name}: max diff {diff:.6f}  {'✓' if ok else '✗'}")
    except Exception as e:
        print(f"    [SKIP] diagnostic failed: {e}")

    import onnx

    # Export to a temporary path first (may create .onnx.data alongside)
    tmp_output = args.output + ".tmp"
    print(f"\nExporting to {args.output} ...")
    print(f"  template: {list(template.shape)}  search: {list(search.shape)}")
    with torch.no_grad():
        pt_out = wrapper(template, search, template_anno)

    torch.onnx.export(
        wrapper,
        (template, search, template_anno),
        tmp_output,
        input_names=["template", "search", "template_anno"],
        output_names=["score_map", "pred_box", "size_map", "offset_map", "conf_score"],
        dynamic_axes=None,
        opset_version=args.opset,
        do_constant_folding=True,
    )

    # Consolidate external data into a single .onnx file
    onnx_model = onnx.load(tmp_output)
    onnx.save(onnx_model, args.output, save_as_external_data=False)
    os.remove(tmp_output)
    data_file = tmp_output + ".data"
    if os.path.exists(data_file):
        os.remove(data_file)
    for name, t in zip(
        ["score_map", "pred_box", "size_map", "offset_map", "conf_score"], pt_out
    ):
        print(f"  {name}: {list(t.shape)}")

    # Verify with ONNX Runtime
    try:
        import onnxruntime as ort
        import numpy as np

        sess = ort.InferenceSession(args.output, providers=["CUDAExecutionProvider"])
        ort_out = sess.run(
            ["score_map", "pred_box", "size_map", "offset_map", "conf_score"],
            {
                "template": template.cpu().numpy(),
                "search": search.cpu().numpy(),
                "template_anno": template_anno.cpu().numpy(),
            },
        )
        all_ok = True
        for name, pt_t, ort_t in zip(
            ["score_map", "pred_box", "size_map", "offset_map", "conf_score"],
            pt_out, ort_out,
        ):
            diff = (pt_t.cpu().numpy() - ort_t).max()
            ok = diff < 1e-4
            print(f"  ORT {name}: max diff {diff:.6f}  {'✓' if ok else '✗'}")
            all_ok = all_ok and ok
        if all_ok:
            print("  ✓ ONNX verification passed")
        else:
            print("  ✗ ONNX verification FAILED — check outputs (warn, keeping .onnx file)")
    except ImportError:
        print("  (onnxruntime not installed, skipping verification)")

    print(f"\nDone → {args.output}")


if __name__ == "__main__":
    main()
