#!/usr/bin/env python3
"""
scripts/diagnose_teacher.py — Compare teacher (SUTRACK) vs student (UETrack) tracking quality.

Evaluates both models on the same validation sequences and reports per-sequence
and aggregate AUC / NormPrec side by side.

Usage:
    python scripts/diagnose_teacher.py \
        --dataset /data/val \
        --checkpoint /path/to/student.pth.tar \
        --teacher_checkpoint /path/to/teacher.pth.tar

Required arguments:
    --dataset             Path to validation dataset root (img*/annotation format)
    --checkpoint          Student checkpoint (.pth.tar)
    --teacher_checkpoint  Teacher checkpoint (.pth.tar)  — the SUTrack checkpoint used during distillation training

Optional arguments:
    --search_factor       Search crop factor (default: 4.0)
    --search_size         Search crop size (default: 224)
    --template_factor     Template crop factor (default: 2.0)
    --template_size       Template crop size (default: 112)
"""

import os
import sys
import argparse
import math
import time
import numpy as np
import cv2
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'lib', 'train'))

# ─── imports ──────────────────────────────────────────────────────────────

from lib.config.uetrack.config import cfg, update_config_from_file

from lib.models.uetrack.fastitpn_teacher import fastitpnb
from lib.models.uetrack.encoder import EncoderBase
from lib.models.uetrack.decoder import build_decoder
from lib.models.uetrack.task_decoder import build_task_decoder
from lib.models.uetrack.uetrack import SUTRACK, UETrack

from lib.models.uetrack.clip import TextEncoder

from lib.test.tracker.utils import sample_target, transform_image_to_crop
from lib.test.utils.hann import hann2d


# ═══════════════════════════════════════════════════════════════════════════
#  Metrics
# ═══════════════════════════════════════════════════════════════════════════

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


def compute_norm_precision(predictions, gt_boxes, thresholds=None):
    if thresholds is None:
        thresholds = [t / 100 for t in range(51)]
    errors = []
    for p, g in zip(predictions, gt_boxes):
        diag = np.sqrt(g[2] ** 2 + g[3] ** 2)
        errors.append(compute_centre_error(p, g) / diag if diag >= 1e-6 else 1.0)
    rates = [sum(e <= thr for e in errors) / len(errors) for thr in thresholds]
    return sum(rates) / len(rates)


def per_frame_iou(predictions, gt_boxes):
    """Return list of per-frame IoU values."""
    return [compute_iou(p, g) for p, g in zip(predictions, gt_boxes)]


# ═══════════════════════════════════════════════════════════════════════════
#  Model building (bypasses training-only helpers)
# ═══════════════════════════════════════════════════════════════════════════

def build_teacher(cfg, teacher_ckpt_path):
    """Build SUTRACK teacher (fastitpnb encoder) with text_encoder and load checkpoint."""
    # ── Build encoder body ───────────────────────────────────────────
    body = fastitpnb(
        pretrained=False,
        search_size=cfg.DATA.SEARCH.SIZE,
        template_size=cfg.DATA.TEMPLATE.SIZE,
        drop_rate=0.0, drop_path_rate=0.1, attn_drop_rate=0.0,
        init_values=0.1, use_mean_pooling=True, grad_ckpt=False,
        cls_token=True, pos_type='index', token_type_indicate=True,
        pretrain_type='', patchembed_init='halfcopy',
        distill_layer=cfg.TRAIN.DISTILL_LAYER_T,
    )
    enc = EncoderBase(body, train_encoder=False, open_layers=[], num_channels=512)
    dec = build_decoder(cfg, enc)
    task_dec = build_task_decoder(cfg, enc)

    # ── Load checkpoint state_dict early to extract text_encoder weights ──
    ckpt = torch.load(teacher_ckpt_path, map_location='cpu', weights_only=False)
    sd = ckpt['net']

    # Build lazy TextEncoder for the teacher (768→512 with cached zero-text)
    text_encoder = TextEncoder(cfg.MODEL.TEXT_ENCODER.TYPE, 512, lazy=True)
    # Load text_encoder weights from checkpoint (text_proj, norms; clip.* ignored)
    te_prefix = 'text_encoder.'
    te_sd = {k[len(te_prefix):]: v for k, v in sd.items() if k.startswith(te_prefix)}
    if te_sd:
        text_encoder.load_state_dict(te_sd, strict=False)

    # ── Build full teacher model with text_encoder ───────────────────
    model = SUTRACK(
        text_encoder=text_encoder,
        encoder=enc,
        decoder=dec,
        task_decoder=task_dec,
        decoder_type='CENTER',
        task_feature_type='average',
    )

    # ── Handle pos_embed resolution mismatch ─────────────────────────
    pos_key = 'encoder.body.pos_embed'
    if pos_key in sd:
        ckpt_pos = sd[pos_key]
        model_pos = body.pos_embed
        if ckpt_pos.shape != model_pos.shape:
            C = ckpt_pos.shape[2]
            total = ckpt_pos.shape[1]
            model_search = body.num_patches_search
            model_templ = body.num_patches_template

            ckpt_search = ckpt_templ = 0
            for s in range(1, total):
                t = total - s
                if int(math.isqrt(s)) ** 2 == s and int(math.isqrt(t)) ** 2 == t:
                    ckpt_search, ckpt_templ = s, t
                    break
            if ckpt_search == 0:
                ratio = model_search / (model_search + model_templ)
                ckpt_search = round(total * ratio)
                ckpt_templ = total - ckpt_search

            def _interp_pe(pe_part, n_target):
                side = int(math.isqrt(pe_part.shape[1]))
                pe_2d = pe_part.reshape(1, side, side, C).permute(0, 3, 1, 2)
                tgt = int(math.isqrt(n_target))
                pe_2d = F.interpolate(pe_2d, (tgt, tgt), mode='bicubic', align_corners=True)
                return pe_2d.permute(0, 2, 3, 1).reshape(1, n_target, C)

            pe_s = _interp_pe(sd[pos_key][:, :ckpt_search, :], model_search)
            pe_t = _interp_pe(sd[pos_key][:, ckpt_search:, :], model_templ)
            sd[pos_key] = torch.cat([pe_s, pe_t], dim=1)
            print(f'  Teacher pos_embed: {tuple(ckpt_pos.shape)} -> {tuple(sd[pos_key].shape)}')

    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        print(f'  Teacher missing keys ({len(missing)}): {missing[:5]}...' if len(missing) > 5
              else f'  Teacher missing keys: {missing}')
    if unexpected:
        print(f'  Teacher unexpected keys ({len(unexpected)}): {unexpected[:5]}...' if len(unexpected) > 5
              else f'  Teacher unexpected keys: {unexpected}')

    # ── Generate text_src once from cached zero-text embedding ───────
    dummy = torch.zeros((1, 77), dtype=torch.long, device='cpu')
    with torch.no_grad():
        text_src, _ = text_encoder(dummy)  # (1, 1, 512)
    text_src = text_src.cuda()

    model.cuda()
    model.eval()
    return model, text_src


def build_student(cfg, student_ckpt_path):
    """Build UETrack student encoder from cfg.MODEL.ENCODER.TYPE and load checkpoint."""

    import importlib
    encoder_fn = getattr(
        importlib.import_module('lib.models.uetrack.fastitpn'),
        cfg.MODEL.ENCODER.TYPE,
    )
    body = encoder_fn(
        pretrained=False,
        search_size=cfg.DATA.SEARCH.SIZE,
        template_size=cfg.DATA.TEMPLATE.SIZE,
        drop_rate=0.0,
        drop_path_rate=0.1,
        attn_drop_rate=0.0,
        init_values=0.1,
        use_mean_pooling=True,
        grad_ckpt=False,
        cls_token=cfg.MODEL.ENCODER.CLASS_TOKEN,
        pos_type=cfg.MODEL.ENCODER.POS_TYPE,
        token_type_indicate=cfg.MODEL.ENCODER.TOKEN_TYPE_INDICATE,
        pretrain_type=cfg.MODEL.ENCODER.PRETRAIN_TYPE,
        patchembed_init=cfg.MODEL.ENCODER.PATCHEMBED_INIT,
        num_experts=cfg.MODEL.ENCODER.NUM_EXPERT,
        moe_layer=cfg.MODEL.ENCODER.MOE_LAYER,
        distill_layer=cfg.TRAIN.DISTILL_LAYER_S,
    )
    enc = EncoderBase(body, train_encoder=False, open_layers=[], num_channels=384)
    dec = build_decoder(cfg, enc)
    task_dec = build_task_decoder(cfg, enc)

    model = UETrack(
        text_encoder=None,
        encoder=enc,
        decoder=dec,
        task_decoder=task_dec,
        decoder_type='CENTER',
        task_feature_type='average',
        adjust_layers=None,
    )

    ckpt = torch.load(student_ckpt_path, map_location='cpu', weights_only=False)
    sd = ckpt['net']

    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        print(f'  Student missing keys ({len(missing)}): {missing[:5]}...' if len(missing) > 5
              else f'  Student missing keys: {missing}')
    if unexpected:
        print(f'  Student unexpected keys ({len(unexpected)}): {unexpected[:5]}...' if len(unexpected) > 5
              else f'  Student unexpected keys: {unexpected}')

    model.cuda()
    model.eval()
    return model


# ═══════════════════════════════════════════════════════════════════════════
#  Preprocessing
# ═══════════════════════════════════════════════════════════════════════════

class Preprocessor:
    """ImageNet-normalize and duplicate RGB -> RGBRGB for 6-channel models."""
    def __init__(self):
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).cuda()
        self.std  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).cuda()

    def process(self, img_arr):
        img = torch.tensor(img_arr, dtype=torch.float32, device='cuda') \
                   .permute(2, 0, 1).unsqueeze(0)
        img = ((img / 255.0) - self.mean) / self.std
        # NOTE: no channel duplication here — both models handle 3→6 internally
        return img


def init_template(image, init_bbox, template_factor, template_size):
    """Extract and preprocess template crop. Returns (template_list, template_anno_list)."""
    z_patch, resize_factor = sample_target(image, init_bbox, template_factor,
                                           output_sz=template_size)
    template = preprocessor.process(z_patch)
    # Normalized template annotation for foreground mask
    prev_box_crop = transform_image_to_crop(
        torch.tensor(init_bbox), torch.tensor(init_bbox),
        resize_factor,
        torch.tensor([template_size, template_size]),
        normalize=True,
    )
    return [template], [prev_box_crop.to(template.device).unsqueeze(0)]


def track_step(model, template_list, template_anno_list, image, state,
               search_factor, search_size, output_window, task_index,
               text_src=None):
    """Run one tracking step. Returns (new_state, conf_score)."""
    x_patch, resize_factor = sample_target(image, state, search_factor,
                                           output_sz=search_size)
    x = preprocessor.process(x_patch)

    with torch.no_grad():
        # UETrack returns 3 values, SUTRACK returns 2 — ignore extras
        if isinstance(model, UETrack):
            enc_opt, _, _ = model.forward_encoder(
                template_list, [x], template_anno_list, text_src, task_index)
        else:
            enc_opt, _ = model.forward_encoder(
                template_list, [x], template_anno_list, text_src, task_index)

        out = model.forward_decoder(feature=enc_opt)
        score_map = out['score_map']
        size_map  = out['size_map']
        offset_map = out['offset_map']

        # Window penalty
        response = output_window * score_map
        pred_box, conf = model.decoder.cal_bbox(
            response, size_map, offset_map, return_score=True)
        pred_box = pred_box.view(-1, 4)
        pred_box_out = (pred_box.mean(dim=0) * search_size / resize_factor).tolist()

    # Map back to image coordinates
    new_state = map_box_back(pred_box_out, resize_factor, state, search_size)
    return new_state, conf


def map_box_back(pred_box, resize_factor, prev_state, search_size):
    """Convert box from crop coordinates to image coordinates."""
    cx_prev = prev_state[0] + 0.5 * prev_state[2]
    cy_prev = prev_state[1] + 0.5 * prev_state[3]
    cx, cy, w, h = pred_box
    half_side = 0.5 * search_size / resize_factor
    cx_real = cx + (cx_prev - half_side)
    cy_real = cy + (cy_prev - half_side)
    return [cx_real - 0.5 * w, cy_real - 0.5 * h, w, h]


def clip_box(state, H, W, margin=10):
    x, y, w, h = state
    x = max(0.0, min(x, W - margin))
    y = max(0.0, min(y, H - margin))
    w = max(float(margin), min(w, W - x))
    h = max(float(margin), min(h, H - y))
    return [x, y, w, h]


# ═══════════════════════════════════════════════════════════════════════════
#  Data helpers
# ═══════════════════════════════════════════════════════════════════════════

def load_annotation(ann_path):
    with open(ann_path) as f:
        lines = [l.strip() for l in f if l.strip()]
    return [[float(v) for v in l.replace(',', ' ').split()] for l in lines]


def discover_sequences(dataset_path):
    """Discover frame-based sequences with annotation files."""
    seqs = []
    for name in sorted(os.listdir(dataset_path)):
        path = os.path.join(dataset_path, name)
        if not os.path.isdir(path):
            continue
        ann = os.path.join(path, 'annotation')
        if not os.path.exists(ann):
            continue
        frames = sorted(f for f in os.listdir(path) if f.startswith('img'))
        if not frames:
            continue
        seqs.append({'name': name, 'path': path, 'ann': ann, 'frames': frames})
    return seqs


# ═══════════════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='Diagnose teacher vs student tracking quality')
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--checkpoint', required=True,
                        help='Student checkpoint (.pth.tar)')
    parser.add_argument('--teacher_checkpoint', required=True,
                        help='Teacher checkpoint (.pth.tar)')
    parser.add_argument('--config', default='uetrack_small',
                        choices=['uetrack_small', 'uetrack_base'],
                        help='Model config name (default: uetrack_small)')
    parser.add_argument('--search_factor', type=float, default=4.0)
    parser.add_argument('--search_size', type=int, default=224)
    parser.add_argument('--template_factor', type=float, default=2.0)
    parser.add_argument('--template_size', type=int, default=112)
    args = parser.parse_args()

    # ─── Load config ─────────────────────────────────────────────────
    yaml_path = os.path.join(ROOT, 'experiments/uetrack', f'{args.config}.yaml')
    if not os.path.exists(yaml_path):
        print(f'Config not found: {yaml_path}')
        sys.exit(1)
    update_config_from_file(yaml_path)

    # Force RGB-only inference
    cfg.DATA.MULTI_MODAL_LANGUAGE = False
    cfg.TEST.MULTI_MODAL_LANGUAGE.DEFAULT = False

    search_factor = args.search_factor
    search_size   = args.search_size
    template_factor = args.template_factor
    template_size   = args.template_size
    stride = cfg.MODEL.ENCODER.STRIDE
    feat_sz = search_size // stride          # 224 // 16 = 14

    # ─── Instantiate global preprocessor ──────────────────────────────
    global preprocessor
    preprocessor = Preprocessor()

    # ─── Build models ─────────────────────────────────────────────────
    print('\n Building teacher (SUTRACK / fastitpnb + text_encoder) ...')
    t0 = time.time()
    teacher, teacher_text_src = build_teacher(cfg, args.teacher_checkpoint)
    print(f'  Done in {time.time()-t0:.1f}s')

    print(f'\n Building student (UETrack / {cfg.MODEL.ENCODER.TYPE}) ...')
    t0 = time.time()
    student = build_student(cfg, args.checkpoint)
    print(f'  Done in {time.time()-t0:.1f}s\n')
    # Student is evaluated without text (slim checkpoint is RGB-only)

    # ─── Window penalty ───────────────────────────────────────────────
    output_window = hann2d(
        torch.tensor([feat_sz, feat_sz]).long(), centered=True).cuda()

    # ─── Task index (UAV = 0) ─────────────────────────────────────────
    task_index = torch.tensor([0]).cuda()

    # ─── Discover sequences ───────────────────────────────────────────
    seqs = discover_sequences(args.dataset)
    if not seqs:
        print(f'No sequences found in {args.dataset}')
        return
    print(f'Found {len(seqs)} sequences\n')

    # ─── Run evaluation ───────────────────────────────────────────────
    t_aucs, t_nps, t_ious = [], [], []
    s_aucs, s_nps, s_ious = [], [], []

    # Build summary table header
    sep = '  '
    hdr = (f"{'#':>3}{sep}{'Sequence':<35}{sep}{'Teacher AUC':>11}{sep}{'Teacher NP':>10}"
           f"{sep}{'Student AUC':>11}{sep}{'Student NP':>10}{sep}{'ΔAUC':>7}{sep}{'ΔIoU':>7}")
    print(hdr)
    print('  ' + '-' * (len(hdr) + 4))

    for num, seq in enumerate(seqs, 1):
        gt_all = load_annotation(seq['ann'])
        init_bbox = gt_all[0]

        teacher_preds = [init_bbox]
        student_preds = [init_bbox]

        # Read frame 0
        f0 = cv2.imread(os.path.join(seq['path'], seq['frames'][0]))
        if f0 is None:
            print(f'  [SKIP] {seq["name"]} — could not read frame 0')
            continue
        f0 = cv2.cvtColor(f0, cv2.COLOR_BGR2RGB)
        H, W = f0.shape[:2]

        # Initialize both models with same template
        tpl_list, tpl_anno = init_template(f0, init_bbox,
                                           template_factor, template_size)

        state_t = list(init_bbox)
        state_s = list(init_bbox)

        # Track remaining frames
        for fname in seq['frames'][1:]:
            frame = cv2.imread(os.path.join(seq['path'], fname))
            if frame is None:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Teacher (with zero-text embedding as trained)
            state_t, _ = track_step(teacher, tpl_list, tpl_anno, frame,
                                    state_t, search_factor, search_size,
                                    output_window, task_index,
                                    text_src=teacher_text_src)
            state_t = clip_box(state_t, H, W)
            teacher_preds.append(state_t)

            # Student (RGB-only, as deployed via slim checkpoint)
            state_s, _ = track_step(student, tpl_list, tpl_anno, frame,
                                    state_s, search_factor, search_size,
                                    output_window, task_index)
            state_s = clip_box(state_s, H, W)
            student_preds.append(state_s)

        # Truncate to shortest
        n = min(len(gt_all), len(teacher_preds), len(student_preds))
        gt = gt_all[:n]
        tp = teacher_preds[:n]
        sp = student_preds[:n]

        t_auc = compute_auc(tp, gt)
        t_np  = compute_norm_precision(tp, gt)
        s_auc = compute_auc(sp, gt)
        s_np  = compute_norm_precision(sp, gt)

        t_iou_mean = np.mean(per_frame_iou(tp, gt))
        s_iou_mean = np.mean(per_frame_iou(sp, gt))

        t_aucs.append(t_auc)
        t_nps.append(t_np)
        t_ious.append(t_iou_mean)
        s_aucs.append(s_auc)
        s_nps.append(s_np)
        s_ious.append(s_iou_mean)

        delta_auc = s_auc - t_auc
        delta_iou = s_iou_mean - t_iou_mean

        print(f"  {num:>3d}  {seq['name']:<35}  {t_auc:>9.4f}   {t_np:>8.4f}   "
              f"{s_auc:>9.4f}   {s_np:>8.4f}   {delta_auc:>+7.4f}   {delta_iou:>+7.4f}")

    # ─── Summary ──────────────────────────────────────────────────────
    print(f"\n{'─'*75}")
    print(f"  {'':35}  {'Teacher':>19}  {'Student':>19}")
    print(f"  {'':35}  {'───────':>19}  {'───────':>19}")
    print(f"  {'Mean AUC':<35}  {np.mean(t_aucs):>9.4f}          {np.mean(s_aucs):>9.4f}")
    print(f"  {'Mean NormPrec':<35}  {np.mean(t_nps):>9.4f}          {np.mean(s_nps):>9.4f}")
    print(f"  {'Mean IoU':<35}  {np.mean(t_ious):>9.4f}          {np.mean(s_ious):>9.4f}")
    print(f"  {'ΔAUC (Student - Teacher)':<35}  {np.mean(s_aucs) - np.mean(t_aucs):>+19.4f}")
    print(f"  {'Teacher wins (AUC)':<35}  {sum(1 for t, s in zip(t_aucs, s_aucs) if t > s):>19d}/{len(t_aucs)}")
    print(f"  {'Teacher wins (IoU)':<35}  {sum(1 for t, s in zip(t_ious, s_ious) if t > s):>19d}/{len(t_ious)}")
    print(f"{'─'*75}")

    # ─── Save raw results for further analysis ────────────────────────
    out_dir = os.path.join(ROOT, 'diagnose_results')
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, 'teacher_vs_student.npz'),
             teacher_auc=np.array(t_aucs),
             teacher_np=np.array(t_nps),
             teacher_iou=np.array(t_ious),
             student_auc=np.array(s_aucs),
             student_np=np.array(s_nps),
             student_iou=np.array(s_ious),
             seq_names=[s['name'] for s in seqs])
    print(f"\n Raw metrics saved to {out_dir}/teacher_vs_student.npz")


if __name__ == '__main__':
    main()
