"""
infer.py — UETrack Inference Script
=====================================
6 modes:

  frames-eval    Frames dataset (img* + annotation) → AUC / NormPrec + save results
  frames-test    Frames dataset, no annotations     → save predictions + times
  video-eval     Video dataset  (.mp4  + annotation) → AUC / NormPrec + save results
  video-test     Video dataset, no annotations      → save predictions + times
  manifest-eval  Manifest train split               → stratified AUC / NormPrec
  manifest-test  Manifest public_lb split           → save results + submission.csv

Required for every mode:
  --mode        one of the 6 above
  --dataset     path to dataset root
  --checkpoint  path to .pth.tar checkpoint

Tracker params (--tracker_param):
  uetrack_small   — fastitpnt_layer4, 4 experts (default)
  uetrack_base    — fastitpnt_layer6, 8 experts

Examples:
  python infer.py --mode frames-eval  --dataset /data/val   --checkpoint model.pth.tar
  python infer.py --mode frames-test  --dataset /data/test  --checkpoint model.pth.tar --save_results ./out
  python infer.py --mode video-eval   --dataset /data/val   --checkpoint model.pth.tar
  python infer.py --mode video-test   --dataset /data/test  --checkpoint model.pth.tar
  python infer.py --mode manifest-eval --dataset /data --manifest manifest.json --checkpoint model.pth.tar --n_eval_seqs 300
  python infer.py --mode manifest-test --dataset /data --manifest manifest.json --checkpoint model.pth.tar
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import sys
import argparse
import json
import time
import random
import cv2
import numpy as np

#  Path setup 
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Go up one level from /scripts
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from lib.test.evaluation.tracker import Tracker


#  Metrics
def compute_iou(pred, gt):
    px, py, pw, ph = pred
    gx, gy, gw, gh = gt
    ix = max(px, gx);  iy = max(py, gy)
    iw = max(0, min(px + pw, gx + gw) - ix)
    ih = max(0, min(py + ph, gy + gh) - iy)
    inter = iw * ih
    union = pw * ph + gw * gh - inter
    return inter / union if union > 0 else 0.0


def compute_auc(predictions, gt_boxes, thresholds=None):
    if thresholds is None:
        thresholds = [t / 100 for t in range(101)]
    ious = [compute_iou(p, g) for p, g in zip(predictions, gt_boxes)]
    rates = [sum(iou >= thr for iou in ious) / len(ious) for thr in thresholds]
    return sum(rates) / len(rates)


def compute_centre_error(pred, gt):
    cx_p = pred[0] + pred[2] / 2;  cy_p = pred[1] + pred[3] / 2
    cx_g = gt[0]   + gt[2]  / 2;   cy_g = gt[1]   + gt[3]  / 2
    return np.sqrt((cx_p - cx_g) ** 2 + (cy_p - cy_g) ** 2)


def compute_norm_centre_error(pred, gt):
    diag = np.sqrt(gt[2] ** 2 + gt[3] ** 2)
    return compute_centre_error(pred, gt) / diag if diag >= 1e-6 else 1.0


def compute_norm_precision(predictions, gt_boxes, thresholds=None):
    if thresholds is None:
        thresholds = [t / 100 for t in range(51)]
    errors = [compute_norm_centre_error(p, g) for p, g in zip(predictions, gt_boxes)]
    rates = [sum(e <= thr for e in errors) / len(errors) for thr in thresholds]
    return sum(rates) / len(rates)


def print_metrics_row(num, total, name, auc, prec, fps):
    score = 0.6 * auc + 0.4 * prec
    print(f"  [{num:>3}/{total}]  {name:<40}  "
          f"AUC: {auc:.4f}  NPrec: {prec:.4f}  Score: {score:.4f}  FPS: {fps:>6.1f}")


def print_summary(label, n_seqs, auc_scores, prec_scores, mean_fps):
    mean_auc   = sum(auc_scores)  / len(auc_scores)
    mean_prec  = sum(prec_scores) / len(prec_scores)
    mean_score = 0.6 * mean_auc + 0.4 * mean_prec
    print(f"\n{'─'*55}")
    print(f"  {label}")
    print(f"  Sequences : {n_seqs}")
    print(f"  Mean AUC  : {mean_auc:.4f}")
    print(f"  Mean NPrec: {mean_prec:.4f}")
    print(f"  Mean Score: {mean_score:.4f}")
    print(f"  Mean FPS  : {mean_fps:.2f}")
    print(f"{'─'*55}")


#  I/O helpers
def step_patch():
    """Fast-iTPN handles RGB/RGBRGB channel matching internally."""
    print("\nFast-iTPN channel guard active; no source patching needed.")

def load_annotation(ann_path):
    """Read annotation file (no extension) — one x y w h bbox per line."""
    with open(ann_path) as f:
        lines = [l.strip() for l in f if l.strip()]
    return [[float(v) for v in l.replace(",", " ").split()] for l in lines]


def save_results(results_dir, name, predictions, frame_times):
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, f"{name}.txt"), "w") as f:
        for x, y, w, h in predictions:
            f.write(f"{x} {y} {w} {h}\n")
    with open(os.path.join(results_dir, f"{name}_time.txt"), "w") as f:
        for t in frame_times:
            f.write(f"{t}\n")


def generate_csv(results_dir, manifest, output_csv):
    submit_sequences = {}
    for split in ["public_lb", "test"]:
        if split in manifest:
            submit_sequences.update(manifest[split])

    rows = []
    for seq_id, seq_info in submit_sequences.items():
        result_path = os.path.join(results_dir, seq_id.replace("/", "_") + ".txt")

        if not os.path.exists(result_path):
            print(f"  [WARNING] Missing result for {seq_id} — filling with zeros")
            for i in range(seq_info["n_frames"]):
                rows.append(f"{seq_id}_{i},0,0,0,0")
            continue

        with open(result_path) as f:
            lines = [l.strip() for l in f if l.strip()]

        if len(lines) != seq_info["n_frames"]:
            print(f"  [WARNING] {seq_id}: {len(lines)} result frames vs "
                  f"{seq_info['n_frames']} expected")

        for i, line in enumerate(lines):
            vals = line.split()
            x, y, w, h = (int(round(float(v))) for v in vals[:4])
            rows.append(f"{seq_id}_{i},{x},{y},{w},{h}")

    with open(output_csv, "w") as f:
        f.write("id,x,y,w,h\n")
        f.write("\n".join(rows))

    print(f"\n  CSV written → {output_csv}  ({len(rows)} rows)")
    for r in rows[:5]:
        print(f"    {r}")


#  Frame iterators
def iter_frames_from_dir(seq_path):
    """Yield RGB frames from a folder of img* or frame_* files in sorted order."""
    frame_files = sorted(f for f in os.listdir(seq_path) if f.startswith(("img", "frame")))
    for fname in frame_files:
        bgr = cv2.imread(os.path.join(seq_path, fname))
        if bgr is None:
            print(f"  [WARNING] Could not read {fname}, stopping.")
            break
        yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def iter_frames_from_video(video_path, n_frames=None):
    """Yield RGB frames from an mp4 file."""
    cap = cv2.VideoCapture(video_path)
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        idx += 1
        if n_frames is not None and idx >= n_frames:
            break
    cap.release()


#  Core tracking loop
def run_sequence(tracker_module, frame_iter, init_bbox):
    """
    Run tracker over all frames.
    Frame 0: initialize with init_bbox, prediction = init_bbox, time = 0.0.
    Returns (predictions, frame_times).
    """
    predictions = []
    frame_times = []

    for idx, frame_rgb in enumerate(frame_iter):
        if idx == 0:
            tracker_module.initialize(frame_rgb, {"init_bbox": init_bbox})
            predictions.append(init_bbox)
            frame_times.append(0.0)
        else:
            t0 = time.time()
            out = tracker_module.track(frame_rgb)
            elapsed = time.time() - t0
            predictions.append(out["target_bbox"])
            frame_times.append(elapsed)

    return predictions, frame_times


def avg_fps(frame_times):
    """FPS over tracking frames only (excludes init frame at index 0)."""
    track_times = frame_times[1:]
    return len(track_times) / sum(track_times) if sum(track_times) > 0 else 0.0


#  Dataset discovery
def discover_sequences(dataset_path, source):
    """
    Discover all valid sequence subfolders in dataset_path.
    Supports both nested and flat layouts:
        Nested: <root>/<seq_name>/<seq_name>/annotation + img*.jpg
        Flat:   <root>/<seq_name>/annotation + img*.jpg

    source='frames': looks for img* files (+ optional annotation file)
    source='video':  looks for a .mp4 file  (+ optional annotation file)
    Returns a list of dicts.
    """
    sequences = []
    for seq_name in sorted(os.listdir(dataset_path)):
        seq_path = os.path.join(dataset_path, seq_name)
        if not os.path.isdir(seq_path):
            continue

        # Try nested layout first (seq_name/seq_name/), fall back to flat
        content_path = os.path.join(seq_path, seq_name)
        if not os.path.isdir(content_path):
            content_path = seq_path

        # Locate annotation: try annotation, annotation.txt, then {seq_name}.txt
        ann_path = None
        for candidate in ("annotation", "annotation.txt", f"{seq_name}.txt"):
            candidate_path = os.path.join(content_path, candidate)
            if os.path.exists(candidate_path):
                ann_path = candidate_path
                break

        if source == "frames":
            frame_files = sorted(f for f in os.listdir(content_path) if f.startswith(("img", "frame")))
            if not frame_files:
                continue
            sequences.append({
                "name":     seq_name,
                "path":     content_path,
                "ann_path": ann_path,
            })

        elif source == "video":
            videos = [f for f in os.listdir(content_path) if f.endswith(".mp4")]
            if not videos:
                continue
            sequences.append({
                "name":       seq_name,
                "path":       content_path,
                "video_path": os.path.join(content_path, videos[0]),
                "ann_path":   ann_path,
            })

    return sequences


def _strip_zero_first(gt, frame_iter):
    """If first annotation is zeros (0,0,0,0), drop it and skip the first frame.

    Returns the stripped annotation list. If the entire annotation is zeros,
    returns an empty list (caller should skip the sequence).
    """
    while len(gt) > 1 and all(v == 0.0 for v in gt[0]):
        print("  [NOTE] First annotation is zeros — skipping first frame")
        next(frame_iter, None)
        gt = gt[1:]
    return gt


#  Mode handlers
def handle_frames_eval(args, tracker_module):
    sequences = discover_sequences(args.dataset, "frames")
    print(f"  Found {len(sequences)} sequences\n")

    all_auc, all_prec = [], []
    total_frames = total_time = 0.0

    for num, seq in enumerate(sequences, 1):
        if seq["ann_path"] is None:
            print(f"  [SKIP] {seq['name']} — no annotation file")
            continue

        gt = load_annotation(seq["ann_path"])
        frame_iter = iter_frames_from_dir(seq["path"])
        gt = _strip_zero_first(gt, frame_iter)
        if not gt:
            print(f"  [SKIP] {seq['name']} — all-zero annotations")
            continue
        preds, times = run_sequence(tracker_module, frame_iter, gt[0])

        fps = avg_fps(times)
        total_frames += len(times[1:]);  total_time += sum(times[1:])

        auc  = compute_auc(preds, gt[:len(preds)])
        prec = compute_norm_precision(preds, gt[:len(preds)])
        all_auc.append(auc);  all_prec.append(prec)

        print_metrics_row(num, len(sequences), seq["name"], auc, prec, fps)
        save_results(args.save_results, seq["name"], preds, times)

    mean_fps = total_frames / total_time if total_time > 0 else 0
    print_summary("FRAMES EVAL SUMMARY", len(all_auc), all_auc, all_prec, mean_fps)


def handle_frames_test(args, tracker_module):
    sequences = discover_sequences(args.dataset, "frames")
    print(f"  Found {len(sequences)} sequences\n")

    total_frames = total_time = 0.0

    for num, seq in enumerate(sequences, 1):
        if seq["ann_path"] is None:
            print(f"  [SKIP] {seq['name']} — no annotation file (needed for init bbox)")
            continue

        gt = load_annotation(seq["ann_path"])
        frame_iter = iter_frames_from_dir(seq["path"])
        gt = _strip_zero_first(gt, frame_iter)
        if not gt:
            print(f"  [SKIP] {seq['name']} — all-zero annotations")
            continue
        preds, times = run_sequence(tracker_module, frame_iter, gt[0])

        fps = avg_fps(times)
        total_frames += len(times[1:]);  total_time += sum(times[1:])

        print(f"  [{num:>3}/{len(sequences)}]  {seq['name']:<40}  "
              f"Frames: {len(preds)}  FPS: {fps:>6.1f}")
        save_results(args.save_results, seq["name"], preds, times)

    mean_fps = total_frames / total_time if total_time > 0 else 0
    print(f"\n  Mean FPS: {mean_fps:.2f}")


def handle_video_eval(args, tracker_module):
    sequences = discover_sequences(args.dataset, "video")
    print(f"  Found {len(sequences)} sequences\n")

    all_auc, all_prec = [], []
    total_frames = total_time = 0.0

    for num, seq in enumerate(sequences, 1):
        if seq["ann_path"] is None:
            print(f"  [SKIP] {seq['name']} — no annotation file")
            continue

        gt = load_annotation(seq["ann_path"])
        frame_iter = iter_frames_from_video(seq["video_path"], n_frames=len(gt))
        gt = _strip_zero_first(gt, frame_iter)
        if not gt:
            print(f"  [SKIP] {seq['name']} — all-zero annotations")
            continue
        preds, times = run_sequence(tracker_module, frame_iter, gt[0])

        fps = avg_fps(times)
        total_frames += len(times[1:]);  total_time += sum(times[1:])

        auc  = compute_auc(preds, gt[:len(preds)])
        prec = compute_norm_precision(preds, gt[:len(preds)])
        all_auc.append(auc);  all_prec.append(prec)

        print_metrics_row(num, len(sequences), seq["name"], auc, prec, fps)
        save_results(args.save_results, seq["name"], preds, times)

    mean_fps = total_frames / total_time if total_time > 0 else 0
    print_summary("VIDEO EVAL SUMMARY", len(all_auc), all_auc, all_prec, mean_fps)


def handle_video_test(args, tracker_module):
    sequences = discover_sequences(args.dataset, "video")
    print(f"  Found {len(sequences)} sequences\n")

    total_frames = total_time = 0.0

    for num, seq in enumerate(sequences, 1):
        if seq["ann_path"] is None:
            print(f"  [SKIP] {seq['name']} — no annotation file (needed for init bbox)")
            continue

        gt = load_annotation(seq["ann_path"])
        frame_iter = iter_frames_from_video(seq["video_path"])
        gt = _strip_zero_first(gt, frame_iter)
        if not gt:
            print(f"  [SKIP] {seq['name']} — all-zero annotations")
            continue
        preds, times = run_sequence(tracker_module, frame_iter, gt[0])

        fps = avg_fps(times)
        total_frames += len(times[1:]);  total_time += sum(times[1:])

        print(f"  [{num:>3}/{len(sequences)}]  {seq['name']:<40}  "
              f"Frames: {len(preds)}  FPS: {fps:>6.1f}")
        save_results(args.save_results, seq["name"], preds, times)

    mean_fps = total_frames / total_time if total_time > 0 else 0
    print(f"\n  Mean FPS: {mean_fps:.2f}")


def sample_stratified(seq_dict, n, seed, exclude):
    rng = random.Random(seed)
    by_dataset = {}
    for seq_id, meta in seq_dict.items():
        if seq_id in exclude:
            continue
        ds = seq_id.split("/")[0]
        by_dataset.setdefault(ds, []).append((seq_id, meta))

    total = sum(len(v) for v in by_dataset.values())
    n = min(n, total)
    counts = {ds: max(1, round(n * len(v) / total)) for ds, v in by_dataset.items()}
    while sum(counts.values()) > n:
        counts[max(counts, key=counts.get)] -= 1
    while sum(counts.values()) < n:
        counts[min(counts, key=counts.get)] += 1

    selected = []
    for ds, k in counts.items():
        pool = by_dataset[ds]
        rng.shuffle(pool)
        selected.extend(pool[:k])
    return selected


def handle_manifest_eval(args, tracker_module):
    with open(args.manifest) as f:
        manifest = json.load(f)

    exclude = set(args.exclude or [])
    sequences = sample_stratified(manifest["train"], args.n_eval_seqs, args.seed, exclude)
    print(f"  Sampled {len(sequences)} sequences from train split\n")

    all_auc, all_prec = [], []
    total_frames = total_time = 0.0

    for num, (seq_id, meta) in enumerate(sequences, 1):
        video_path = os.path.join(args.dataset, meta["video_path"])
        anno_path  = os.path.join(args.dataset, meta["annotation_path"])

        try:
            gt = load_annotation(anno_path)
        except FileNotFoundError:
            print(f"  [SKIP] {seq_id} — annotation not found")
            continue

        frame_iter = iter_frames_from_video(video_path, n_frames=meta["n_frames"])
        gt = _strip_zero_first(gt, frame_iter)
        if not gt:
            print(f"  [SKIP] {seq_id} — all-zero annotations")
            continue
        preds, times = run_sequence(tracker_module, frame_iter, gt[0])

        fps = avg_fps(times)
        total_frames += len(times[1:]);  total_time += sum(times[1:])

        auc  = compute_auc(preds, gt[:len(preds)])
        prec = compute_norm_precision(preds, gt[:len(preds)])
        all_auc.append(auc);  all_prec.append(prec)

        print_metrics_row(num, len(sequences), seq_id, auc, prec, fps)

    mean_fps = total_frames / total_time if total_time > 0 else 0
    print_summary("MANIFEST EVAL SUMMARY", len(all_auc), all_auc, all_prec, mean_fps)


def handle_manifest_test(args, tracker_module):
    with open(args.manifest) as f:
        manifest = json.load(f)

    sequences = list(manifest["public_lb"].items())
    print(f"  {len(sequences)} sequences in public_lb\n")

    results_dir = args.save_results or os.path.join(
        ROOT, "test", "tracking_results", args.tracker_name, args.tracker_param
    )
    os.makedirs(results_dir, exist_ok=True)

    total_frames = total_time = 0.0

    for num, (seq_id, meta) in enumerate(sequences, 1):
        video_path = os.path.join(args.dataset, meta["video_path"])
        anno_path  = os.path.join(args.dataset, meta["annotation_path"])

        try:
            gt = load_annotation(anno_path)
        except FileNotFoundError:
            print(f"  [SKIP] {seq_id} — annotation not found (needed for init bbox)")
            continue

        frame_iter = iter_frames_from_video(video_path, n_frames=meta["n_frames"])
        gt = _strip_zero_first(gt, frame_iter)
        if not gt:
            print(f"  [SKIP] {seq_id} — all-zero annotations")
            continue
        preds, times = run_sequence(tracker_module, frame_iter, gt[0])

        fps = avg_fps(times)
        total_frames += len(times[1:]);  total_time += sum(times[1:])

        print(f"  [{num:>3}/{len(sequences)}]  {seq_id:<40}  "
              f"Frames: {len(preds)}  FPS: {fps:>6.1f}")
        save_results(results_dir, seq_id.replace("/", "_"), preds, times)

    mean_fps = total_frames / total_time if total_time > 0 else 0
    print(f"\n  Mean FPS  : {mean_fps:.2f}")
    print(f"  Results   : {results_dir}")

    generate_csv(results_dir, manifest, args.output_csv)


#  Entry point
MODES = ["frames-eval", "frames-test", "video-eval", "video-test",
         "manifest-eval", "manifest-test"]

HANDLERS = {
    "frames-eval":   handle_frames_eval,
    "frames-test":   handle_frames_test,
    "video-eval":    handle_video_eval,
    "video-test":    handle_video_test,
    "manifest-eval": handle_manifest_eval,
    "manifest-test": handle_manifest_test,
}


def parse_args():
    p = argparse.ArgumentParser(description="UETrack Inference Script")

    # Required
    p.add_argument("--mode",       required=True, choices=MODES, help="Inference mode")
    p.add_argument("--dataset",    required=True, help="Path to dataset root")
    p.add_argument("--checkpoint", default=None,
                   help="Path to checkpoint (.pth.tar). If omitted, the best checkpoint from "
                        "the last training run is auto-discovered.")

    # SWA
    p.add_argument("--swa", action="store_true",
                   help="Use the SWA checkpoint (averaged weights). Auto-discovers swa_ep*.pth.tar "
                        "in training output dir. Ignored if --checkpoint is given.")

    # Tracker config
    p.add_argument("--tracker_name",  default="uetrack",       help="Tracker name")
    p.add_argument("--tracker_param", default="uetrack_small",
                    help="Config param name — one of: uetrack_small, uetrack_base (default: uetrack_small)")
    p.add_argument("--dataset_name",  default="video",
                   help="Dataset label passed to tracker (affects update intervals etc.)")
    p.add_argument("--debug", type=int, default=0, help="Debug level (0=off, 1=visualize)")


    # Manifest options
    p.add_argument("--manifest",    default=None, help="Path to manifest.json (manifest modes only)")
    p.add_argument("--n_eval_seqs", type=int, default=300, help="Sequences to sample in manifest-eval")
    p.add_argument("--seed",        type=int, default=42)
    p.add_argument("--exclude",     nargs="*", default=[], help="Sequence IDs to exclude")

    # ONNX Runtime
    p.add_argument("--use_onnx", action="store_true",
                   help="Use ONNX Runtime for inference (requires exported .onnx file)")
    p.add_argument("--onnx_model", default=None,
                   help="Path to combined model .onnx (default: next to checkpoint)")

    # Output
    p.add_argument("--save_results", default="./results",
                   help="Directory for per-sequence .txt and _time.txt files")
    p.add_argument("--output_csv",   default="submission.csv",
                   help="Output CSV path (manifest-test only)")

    return p.parse_args()

def resolve_checkpoint(args):
    """Return the checkpoint path -- either user-specified or auto-discovered best."""
    if args.checkpoint is not None:
        return args.checkpoint

    # Auto-discover: look for the best checkpoint from the last training run
    import glob as _glob
    ckpt_dir = os.path.join(ROOT, "uetrack_finetune", "checkpoints", "train",
                             args.tracker_name, args.tracker_param)

    # Prefer global-best, then window-best (highest IoU), then last epoch
    candidates = sorted(_glob.glob(os.path.join(ckpt_dir, "best_ep*.pth.tar")))
    if not candidates:
        # Window-best / last-epoch checkpoints (epXXXX_*.pth.tar)
        candidates = sorted(_glob.glob(os.path.join(ckpt_dir, "ep*.pth.tar")))
    if not candidates:
        candidates = sorted(_glob.glob(os.path.join(ckpt_dir, "last_ep*.pth.tar")))

    if candidates:
        ckpt = candidates[-1]
        print(f"\n  [auto] No --checkpoint given — using best found: {ckpt}")
        return ckpt

    # Fallback: let the parameter config resolve its default (original pretrained)
    print(f"\n  [auto] No fine-tuned checkpoint found in {ckpt_dir}")
    print(f"  [auto] Falling back to the parameter-config default checkpoint.")
    return None

def resolve_checkpoint(args):
    """Return the checkpoint path — either user-specified or auto-discovered best/SWA."""
    if args.checkpoint is not None:
        return args.checkpoint

    import glob as _glob
    ckpt_dir = os.path.join(ROOT, 'uetrack_finetune', 'checkpoints', 'train',
                             args.tracker_name, args.tracker_param)

    # SWA flag: look for swa_ep*.pth.tar
    if args.swa:
        swa_candidates = sorted(_glob.glob(os.path.join(ckpt_dir, 'swa_ep*.pth.tar')))
        if swa_candidates:
            ckpt = swa_candidates[-1]
            print(f'\n  [swa] Using SWA checkpoint (already slimmed): {ckpt}')
            return ckpt
        print(f'\n  [swa] No SWA checkpoint found in {ckpt_dir}')
        print(f'  [swa] Falling back to standard auto-discover...')

    # Auto-discover: prefer ONNX (from --auto_package), then .pth.tar best/last
    onnx_candidates = sorted(_glob.glob(os.path.join(ckpt_dir, '*.onnx')))
    if onnx_candidates:
        ckpt = onnx_candidates[-1]
        print(f"\n  [auto] No --checkpoint given — using ONNX: {ckpt}")
        return ckpt

    # Prefer global-best, then window-best (highest IoU), then last epoch
    candidates = sorted(_glob.glob(os.path.join(ckpt_dir, 'best_ep*.pth.tar')))
    if not candidates:
        # Window-best / last-epoch checkpoints (epXXXX_*.pth.tar)
        candidates = sorted(_glob.glob(os.path.join(ckpt_dir, 'ep*.pth.tar')))
    if not candidates:
        candidates = sorted(_glob.glob(os.path.join(ckpt_dir, 'last_ep*.pth.tar')))

    if candidates:
        ckpt = candidates[-1]
        print(f"\n  [auto] No --checkpoint given — using best found: {ckpt}")
        return ckpt

    # Fallback: let the parameter config resolve its default (original pretrained)
    print(f"\n  [auto] No fine-tuned checkpoint found in {ckpt_dir}")
    print(f"  [auto] Falling back to the parameter-config default checkpoint.")
    return None


def main():
    args = parse_args()

    if args.mode in ("manifest-eval", "manifest-test") and not args.manifest:
        raise ValueError("--manifest is required for manifest-eval and manifest-test modes")

    args.checkpoint = resolve_checkpoint(args)

    # Auto-detect .onnx files passed as --checkpoint → switch to ONNX Runtime
    if args.checkpoint is not None and args.checkpoint.endswith('.onnx'):
        args.use_onnx = True
        if args.onnx_model is None:
            args.onnx_model = args.checkpoint
        args.checkpoint = None

    print(f"\n  Mode       : {args.mode}")
    print(f"  Dataset    : {args.dataset}")
    if args.use_onnx:
        print(f"  ONNX model : {args.onnx_model}")
    else:
        print(f"  Checkpoint : {args.checkpoint}\n")

    step_patch()
    tracker_obj = Tracker(args.tracker_name, args.tracker_param, args.dataset_name)
    params = tracker_obj.get_parameters()
    params.debug = args.debug
    if args.checkpoint is not None:
        params.checkpoint = args.checkpoint
    # else: keep the parameter-config default checkpoint path
    params.use_onnx = args.use_onnx
    params.onnx_model = args.onnx_model
    # RGB-only inference — disable multimodal language to avoid loading CLIP
    params.cfg.DATA.MULTI_MODAL_LANGUAGE = False
    params.cfg.TEST.MULTI_MODAL_LANGUAGE.DEFAULT = False
    # params.cfg.DATA.MULTI_MODAL_VISION = False        
    # params.cfg.TEST.MULTI_MODAL_VISION.DEFAULT = False 
    
    tracker_module = tracker_obj.create_tracker(params)
    print(f"  Tracker loaded: {args.tracker_name}/{args.tracker_param}\n")

    clip_mods = [m for m in __import__('sys').modules if any(x in m.lower() for x in ('clip', 'tokeniz', 'ftfy', 'open_clip'))]
    if clip_mods:
        print("\nCLIP/text modules were loaded:", sorted(clip_mods))
    else:
        print("\nClean — no CLIP/text modules loaded")
        
    HANDLERS[args.mode](args, tracker_module)


if __name__ == "__main__":
    main()
