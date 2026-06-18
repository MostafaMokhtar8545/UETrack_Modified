"""
diagnose_onnx.py — Compare PyTorch vs ONNX model outputs frame-by-frame on a real sequence.

Usage:
    python scripts/diagnose_onnx.py \\
        --checkpoint /path/to/model.pth.tar \\
        --onnx_model /path/to/model.onnx \\
        --dataset /data \\
        --manifest manifest.json \\
        --split public_lb \\
        --seq_index 0

Outputs per-frame max-diff for all 5 model outputs (score_map, pred_box,
size_map, offset_map, conf_score). The PyTorch path determines the state
progression — ONNX runs on the same preprocessed tensors each frame.
"""

import os, sys, argparse, json, math
import cv2
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lib.test.utils.hann import hann2d
from lib.test.tracker.utils import sample_target, Preprocessor, transform_image_to_crop
from lib.utils.box_ops import clip_box


def load_annotation(ann_path):
    with open(ann_path) as f:
        lines = [l.strip() for l in f if l.strip()]
    return [[float(v) for v in l.replace(",", " ").split()] for l in lines]


def map_box_back(pred_box, state, search_size, resize_factor):
    cx_prev = state[0] + 0.5 * state[2]
    cy_prev = state[1] + 0.5 * state[3]
    cx, cy, w, h = pred_box
    half_side = 0.5 * search_size / resize_factor
    cx_real = cx + (cx_prev - half_side)
    cy_real = cy + (cy_prev - half_side)
    return [cx_real - 0.5 * w, cy_real - 0.5 * h, w, h]


def main():
    parser = argparse.ArgumentParser(description="Compare PyTorch vs ONNX outputs frame-by-frame")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--onnx_model", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", default="uetrack_small", choices=["uetrack_small", "uetrack_base"],
                        help="Config name (default: uetrack_small)")
    parser.add_argument("--split", default="public_lb")
    parser.add_argument("--seq_index", type=int, default=0)
    parser.add_argument("--max_frames", type=int, default=None, help="Limit frames to check")
    parser.add_argument("--atol", type=float, default=1e-4, help="Tolerance for per-output diff")
    args = parser.parse_args()

    # ─── Load config ────────────────────────────────────────────────
    from lib.test.evaluation.tracker import Tracker
    tracker_obj = Tracker("uetrack", args.config, "video")
    params = tracker_obj.get_parameters()
    cfg = params.cfg
    cfg.DATA.MULTI_MODAL_LANGUAGE = False
    cfg.TEST.MULTI_MODAL_LANGUAGE.DEFAULT = False
    mv = cfg.TEST.MULTI_MODAL_VISION.DEFAULT

    preprocessor = Preprocessor()
    fx_sz = cfg.TEST.SEARCH_SIZE // cfg.MODEL.ENCODER.STRIDE
    hann_window = hann2d(torch.tensor([fx_sz, fx_sz]).long(), centered=True).cuda()

    # ─── Load PyTorch model ─────────────────────────────────────────
    from lib.models.uetrack import build_uetrack_inference
    print(f"Loading PyTorch model from {args.checkpoint} ...")
    network = build_uetrack_inference(cfg)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    network.load_state_dict(ckpt["net"], strict=False)
    network.cuda().eval()

    # ─── Load ONNX model ────────────────────────────────────────────
    import onnxruntime as ort
    print(f"Loading ONNX model from {args.onnx_model} ...")
    ort_sess = ort.InferenceSession(args.onnx_model, providers=["CUDAExecutionProvider"])

    # ─── Load sequence ──────────────────────────────────────────────
    with open(args.manifest) as f:
        manifest = json.load(f)
    seq_list = list(manifest[args.split].items())
    if args.seq_index >= len(seq_list):
        print(f"[ERROR] seq_index {args.seq_index} >= {len(seq_list)} sequences")
        sys.exit(1)
    seq_id, meta = seq_list[args.seq_index]
    video_path = os.path.join(args.dataset, meta["video_path"])
    anno_path = os.path.join(args.dataset, meta["annotation_path"])

    gt = load_annotation(anno_path)
    n_frames = len(gt)
    max_track = args.max_frames if args.max_frames else n_frames - 1
    print(f"\nSequence: {seq_id}  ({n_frames} frames)\n")

    # ─── Initialize with frame 0 ────────────────────────────────────
    cap = cv2.VideoCapture(video_path)
    ret, frame_bgr = cap.read()
    assert ret, f"Could not read {video_path}"
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    H, W, _ = frame_rgb.shape

    init_bbox = gt[0]

    # Template
    z_patch_arr, z_resize = sample_target(
        frame_rgb, init_bbox, params.template_factor, output_sz=params.template_size
    )
    template = preprocessor.process(z_patch_arr)
    if mv and template.size(1) == 3:
        template = torch.cat([template, template], dim=1)

    # Template annotation (normalized crop bbox)
    prev_box_crop = transform_image_to_crop(
        torch.tensor(init_bbox), torch.tensor(init_bbox), z_resize,
        torch.Tensor([params.template_size, params.template_size]), normalize=True
    )
    template_anno = prev_box_crop.cuda().unsqueeze(0)

    state = init_bbox
    frame_idx = 0
    max_diffs = {k: [] for k in ["score_map", "pred_box", "size_map", "offset_map", "conf_score"]}

    # ─── Frame loop ─────────────────────────────────────────────────
    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break
        frame_idx += 1
        if frame_idx > max_track:
            break

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        Hf, Wf, _ = frame_rgb.shape

        # Preprocess search
        x_patch_arr, resize_factor = sample_target(
            frame_rgb, state, params.search_factor, output_sz=params.search_size
        )
        search = preprocessor.process(x_patch_arr)
        if mv and search.size(1) == 3:
            search = torch.cat([search, search], dim=1)

        # ── PyTorch forward ─────────────────────────────────────────
        with torch.no_grad():
            enc_out, *_ = network.forward_encoder(
                [template], [search], [template_anno], None, None
            )
            dec_out = network.forward_decoder(enc_out)
            pt_sm = dec_out["score_map"]
            pt_sz = dec_out["size_map"]
            pt_of = dec_out["offset_map"]
            pt_resp = hann_window * pt_sm if cfg.TEST.WINDOW else pt_sm
            pt_box, pt_conf = network.decoder.cal_bbox(pt_resp, pt_sz, pt_of, return_score=True)

        # ── ONNX forward ────────────────────────────────────────────
        ort_out = ort_sess.run(
            ["score_map", "pred_box", "size_map", "offset_map", "conf_score"],
            {
                "template": template.cpu().numpy(),
                "search": search.cpu().numpy(),
                "template_anno": template_anno.cpu().numpy(),
            },
        )
        on_sm = torch.from_numpy(ort_out[0]).cuda()
        on_box = torch.from_numpy(ort_out[1]).cuda()
        on_sz = torch.from_numpy(ort_out[2]).cuda()
        on_of = torch.from_numpy(ort_out[3]).cuda()
        on_conf = torch.from_numpy(ort_out[4]).cuda()

        # ── Compare ─────────────────────────────────────────────────
        outputs = [
            ("score_map",   pt_sm,   on_sm),
            ("pred_box",    pt_box,  on_box),
            ("size_map",    pt_sz,   on_sz),
            ("offset_map",  pt_of,   on_of),
            ("conf_score",  pt_conf, on_conf),
        ]
        line = f"  [{frame_idx:>4}/{n_frames-1}]"
        all_ok = True
        for name, pt, on in outputs:
            diff = (pt - on).abs().max().item()
            max_diffs[name].append(diff)
            ok = diff < args.atol
            if not ok:
                all_ok = False
            line += f"  {name[:3]} {diff:.2e}{'✓' if ok else '✗'}"
        if all_ok:
            line += "  ✓"
        else:
            line += "  ✗ !!!"
        print(line)

        # ── Update state (follow PyTorch trajectory) ───────────────
        pt_pred_box = (pt_box.squeeze(0) * params.search_size / resize_factor).tolist()
        state = clip_box(map_box_back(pt_pred_box, state, params.search_size, resize_factor), Hf, Wf, margin=10)

    cap.release()

    # ─── Summary ────────────────────────────────────────────────────
    print(f"\n{'─'*55}")
    track_frames = frame_idx
    print(f"  Summary for {seq_id} ({track_frames} tracking frames)")
    print(f"  Tolerance: {args.atol}")
    for name, diffs in max_diffs.items():
        if not diffs:
            continue
        arr = np.array(diffs)
        print(f"  {name:>12}:  max={arr.max():.2e}  mean={arr.mean():.2e}  "
              f"median={np.median(arr):.2e}  n_over={int((arr >= args.atol).sum())}")
    print(f"{'─'*55}")


if __name__ == "__main__":
    main()
