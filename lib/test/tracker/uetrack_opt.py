import os
import cv2
import math
import torch
import torch.nn.functional as F

from lib.test.tracker.uetrack import UETrack
from lib.test.tracker.utils import sample_target, transform_image_to_crop
from lib.utils.box_ops import clip_box


class uetrack_opt(UETrack):
    """
    Optimized Subclass for UETrack.

    Ported from SUTrack's sutrack_opt.py (infer_opt branch).
    Injects mathematical interventions and state machines via strict feature flags
    to preserve baseline repository integrity. Enforces hysteresis-based occlusion
    detection, kinematic momentum gating, and physical limits on search expansion
    to prevent resolution and padding degradation.
    """

    def __init__(self, params, dataset_name):
        super(uetrack_opt, self).__init__(params, dataset_name)

        # Best trial: #9 | Robust Score: 0.4798 | CFR: 0
        # UETrack-Small-distilled-opt Phase 4 — submitted to Public LB

        self.opt_flags = getattr(self.params, 'opt_flags', {
            'use_subpixel':        False,
            'use_ema':             True,
            'use_tta':             False,
            'use_adaptive_window': False,
            'use_search_rescue':   True,
        })

        # Core
        if not hasattr(self.params, '_eval_force_zero'):
            setattr(self.params, '_eval_force_zero', True)

        # PSR lost / recovery
        if not hasattr(self.params, '_eval_psr_rel_thresh'):
            setattr(self.params, '_eval_psr_rel_thresh', 0.1123)
        if not hasattr(self.params, '_eval_psr_abs_min'):
            setattr(self.params, '_eval_psr_abs_min', 5.4702)
        if not hasattr(self.params, '_eval_recovery_gap'):
            setattr(self.params, '_eval_recovery_gap', 0.3796)
        if not hasattr(self.params, '_eval_alpha_psr'):
            setattr(self.params, '_eval_alpha_psr', 0.2201)

        # EMA
        if not hasattr(self.params, 'ema_alpha_base'):
            setattr(self.params, 'ema_alpha_base', 0.1469)
        if not hasattr(self.params, 'ema_gate_area_max'):
            setattr(self.params, 'ema_gate_area_max', 2.0601)
        if not hasattr(self.params, 'ema_gate_area_min'):
            setattr(self.params, 'ema_gate_area_min', 0.4035)

        # Search & Rescue
        if not hasattr(self.params, 'sr_expansion_step'):
            setattr(self.params, 'sr_expansion_step', 0.2247)
        if not hasattr(self.params, 'sr_patience_frames'):
            setattr(self.params, 'sr_patience_frames', 22)
        if not hasattr(self.params, 'sr_wait_expansion'):
            setattr(self.params, 'sr_wait_expansion', 1.6165)

        self.temporal_state = {
            'hist_max_conf': 1.0,
            'hist_psr': None,
            'w_ema': 0.0,
            'h_ema': 0.0,
            'ema_velocity': (0.0, 0.0),
            'inst_velocity': (0.0, 0.0),
            'lost_count': 0,
            'dynamic_expansion': 1.0,
            'currently_lost': False
        }

    def initialize(self, image, info: dict):
        result = super(uetrack_opt, self).initialize(image, info)

        self.temporal_state['w_ema'] = self.state[2]
        self.temporal_state['h_ema'] = self.state[3]
        self.temporal_state['ema_velocity'] = (0.0, 0.0)
        self.temporal_state['inst_velocity'] = (0.0, 0.0)
        self.temporal_state['hist_max_conf'] = 1.0
        self.temporal_state['hist_psr'] = None
        self.temporal_state['lost_count'] = 0
        self.temporal_state['dynamic_expansion'] = 1.0
        self.temporal_state['currently_lost'] = False

        return result

    def track(self, image, info: dict = None):
        H, W, _ = image.shape
        self.frame_id += 1

        # 1. Dynamic Forward Pass
        current_expansion = self.temporal_state['dynamic_expansion']
        out_dict, resize_factor, x_patch_arr = self._forward_pass_local(image, scale_factor=current_expansion)

        pred_score_map = out_dict['score_map']
        max_conf = torch.max(pred_score_map).item()

        # 2. PSR Calculation & Hysteresis State Machine
        flat_map = pred_score_map.view(-1)
        mean_val = torch.mean(flat_map).item()
        std_val = torch.std(flat_map).item()
        internal_psr = (max_conf - mean_val) / (std_val + 1e-7)

        if self.temporal_state['hist_psr'] is None:
            self.temporal_state['hist_psr'] = internal_psr

        drop_factor = getattr(self.params, '_eval_psr_rel_thresh', 0.45)
        recovery_gap = getattr(self.params, '_eval_recovery_gap', 0.15)
        recovery_factor = min(1.0, drop_factor + recovery_gap)
        abs_min = getattr(self.params, '_eval_psr_abs_min', 3.5)

        drop_threshold = self.temporal_state['hist_psr'] * drop_factor
        recovery_threshold = self.temporal_state['hist_psr'] * recovery_factor

        export_force_zero = False

        if not self.temporal_state['currently_lost']:
            if internal_psr < drop_threshold or internal_psr < abs_min:
                self.temporal_state['currently_lost'] = True
                export_force_zero = True
            else:
                alpha_psr = getattr(self.params, '_eval_alpha_psr', 0.05)
                self.temporal_state['hist_psr'] = (1.0 - alpha_psr) * self.temporal_state['hist_psr'] + alpha_psr * internal_psr
        else:
            if internal_psr > recovery_threshold and internal_psr >= abs_min:
                self.temporal_state['currently_lost'] = False
                self.temporal_state['hist_psr'] = 0.70 * self.temporal_state['hist_psr'] + 0.30 * internal_psr
            else:
                export_force_zero = True
                alpha_leak = 0.005
                self.temporal_state['hist_psr'] = (1.0 - alpha_leak) * self.temporal_state['hist_psr'] + alpha_leak * internal_psr

        # [EXP A] Test-Time Augmentation
        tta_thresh = getattr(self.params, 'tta_conf_thresh', 0.6)
        if self.opt_flags.get('use_tta', False) and max_conf < tta_thresh:
            pred_score_map = self._conditional_tta(image, pred_score_map, current_expansion)
            max_conf = torch.max(pred_score_map).item()

        # [EXP B] Adaptive Window Penalty
        if self.opt_flags.get('use_adaptive_window', False):
            response = self._apply_adaptive_window(pred_score_map)
        else:
            response = self.output_window * pred_score_map if self.cfg.TEST.WINDOW else pred_score_map

        # Decoding (same decoder as base UETrack)
        if 'size_map' in out_dict.keys():
            pred_boxes, conf_score = self.network.decoder.cal_bbox(response, out_dict['size_map'], out_dict['offset_map'], return_score=True)
        else:
            pred_boxes, conf_score = self.network.decoder.cal_bbox(response, out_dict['offset_map'], return_score=True)

        pred_boxes = pred_boxes.view(-1, 4)

        # [EXP C] Subpixel Refinement
        if self.opt_flags.get('use_subpixel', False):
            pred_boxes = self._apply_subpixel_override(pred_boxes, response)

        pred_box = (pred_boxes.mean(dim=0) * self.params.search_size / resize_factor).tolist()

        # Kinematic Momentum Check
        prev_cx = self.state[0] + 0.5 * self.state[2]
        prev_cy = self.state[1] + 0.5 * self.state[3]

        raw_state = self.map_box_back(pred_box, resize_factor)
        raw_cx = raw_state[0] + 0.5 * raw_state[2]
        raw_cy = raw_state[1] + 0.5 * raw_state[3]

        curr_inst_vx = raw_cx - prev_cx
        curr_inst_vy = raw_cy - prev_cy

        prev_inst_vx, prev_inst_vy = self.temporal_state['inst_velocity']

        momentum_dot = (curr_inst_vx * prev_inst_vx) + (curr_inst_vy * prev_inst_vy)
        is_smooth_momentum = momentum_dot >= 0.0

        self.temporal_state['inst_velocity'] = (curr_inst_vx, curr_inst_vy)

        # [EXP D] Gated EMA
        if self.opt_flags.get('use_ema', False):
            if is_smooth_momentum:
                pred_box[2], pred_box[3] = self._adaptive_ema_scale(pred_box[2], pred_box[3], max_conf, internal_psr)
            else:
                self.temporal_state['w_ema'] = pred_box[2]
                self.temporal_state['h_ema'] = pred_box[3]

        self.state = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)

        curr_cx = self.state[0] + 0.5 * self.state[2]
        curr_cy = self.state[1] + 0.5 * self.state[3]
        inst_vx = curr_cx - prev_cx
        inst_vy = curr_cy - prev_cy

        # [EXP E] Search & Rescue (Elastic Zoom)
        if self.opt_flags.get('use_search_rescue', False):
            if self.temporal_state['currently_lost']:
                self.temporal_state['lost_count'] += 1

                if self.temporal_state['lost_count'] >= 2:
                    smooth_vx, smooth_vy = self.temporal_state['ema_velocity']
                    self.state[0] += smooth_vx
                    self.state[1] += smooth_vy
                    self.state = clip_box(self.state, H, W, margin=10)

                distractor_count = self._count_distractors(pred_score_map, threshold_ratio=getattr(self.params, 'sr_distractor_ratio', 0.5))
                patience = getattr(self.params, 'sr_patience_frames', 15)

                if distractor_count > 0 and getattr(self.params, 'sr_distractor_halt', True):
                    expansion_step = 0.0
                elif self.temporal_state['lost_count'] > patience:
                    expansion_step = -0.05
                else:
                    expansion_step = getattr(self.params, 'sr_expansion_step', 0.15)

                optuna_max = getattr(self.params, 'sr_max_expansion', 2.0)
                min_network_pixels = getattr(self.params, 'sr_min_network_pixels', 16.0)
                net_target_size = self.params.search_size / self.params.search_factor
                res_cap = net_target_size / min_network_pixels
                current_search_px = max(self.temporal_state['w_ema'], self.temporal_state['h_ema']) * self.params.search_factor
                screen_cap = max(H, W) / (current_search_px + 1e-5)

                smart_cap = min(optuna_max, res_cap, screen_cap)
                safe_wait_size = getattr(self.params, 'sr_wait_expansion', 1.25)

                new_expansion = current_expansion + expansion_step
                if expansion_step < 0:
                    new_expansion = max(safe_wait_size, new_expansion)
                else:
                    new_expansion = min(smart_cap, new_expansion)

                self.temporal_state['dynamic_expansion'] = new_expansion

            else:
                self.temporal_state['lost_count'] = 0
                current_exp = self.temporal_state['dynamic_expansion']
                self.temporal_state['dynamic_expansion'] = max(1.0, current_exp - 0.20)

                alpha_v = getattr(self.params, 'sr_velocity_alpha', 0.2)
                old_vx, old_vy = self.temporal_state['ema_velocity']
                self.temporal_state['ema_velocity'] = (
                    alpha_v * inst_vx + (1.0 - alpha_v) * old_vx,
                    alpha_v * inst_vy + (1.0 - alpha_v) * old_vy
                )

        # Template update (only when confident and not lost)
        if self.num_template > 1:
            if (self.frame_id % self.update_intervals == 0) and (conf_score > self.update_threshold) and not self.temporal_state['currently_lost']:
                z_patch_arr, temp_resize_factor = sample_target(image, self.state, self.params.template_factor, output_sz=self.params.template_size)
                template = self.preprocessor.process(z_patch_arr)
                # if self.multi_modal_vision and (template.size(1) == 3):
                #     template = torch.cat((template, template), axis=1)
                self.template_list.append(template)
                if len(self.template_list) > self.num_template:
                    self.template_list.pop(1)

                prev_box_crop = transform_image_to_crop(torch.tensor(self.state), torch.tensor(self.state), temp_resize_factor, torch.Tensor([self.params.template_size, self.params.template_size]), normalize=True)
                self.template_anno_list.append(prev_box_crop.to(template.device).unsqueeze(0))
                if len(self.template_anno_list) > self.num_template:
                    self.template_anno_list.pop(1)

        self.score_map = pred_score_map

        export_state = self.state.copy() if isinstance(self.state, list) else list(self.state)

        if getattr(self.params, '_eval_force_zero', False) and export_force_zero:
            export_state = [0.0, 0.0, 0.0, 0.0]

        return {"target_bbox": export_state, "best_score": conf_score}


    def _forward_pass_local(self, image, scale_factor):
        """UETrack-specific forward pass. Note: forward_encoder returns 3 values."""
        search_factor = self.params.search_factor * scale_factor
        x_patch_arr, resize_factor = sample_target(
            image, self.state, search_factor, output_sz=self.params.search_size
        )
        search = self.preprocessor.process(x_patch_arr)
        # if self.multi_modal_vision and (search.size(1) == 3):
        #     search = torch.cat((search, search), axis=1)
        search_list = [search]

        with torch.no_grad():
            # UETrack forward_encoder returns (enc_opt, feature_list, _)
            enc_opt, feature_list, _ = self.network.forward_encoder(
                self.template_list, search_list, self.template_anno_list,
                self.text_src, self.task_index_batch
            )
            out_dict = self.network.forward_decoder(feature=enc_opt)

        return out_dict, resize_factor, x_patch_arr

    def _count_distractors(self, score_map, threshold_ratio=0.5):
        b, n = score_map.shape[:2]
        if score_map.dim() == 2:
            size = int(math.sqrt(n))
            map_2d = score_map.view(b, 1, size, size)
        elif score_map.dim() == 3:
            c = score_map.shape[2]
            size = int(math.sqrt(n))
            map_2d = score_map.view(b, c, size, size)
        else:
            map_2d = score_map

        local_max = F.max_pool2d(map_2d, kernel_size=3, stride=1, padding=1)
        peak_mask = (local_max == map_2d)
        global_max = torch.max(map_2d)
        strength_mask = (map_2d >= (global_max * threshold_ratio))
        valid_peaks = torch.logical_and(peak_mask, strength_mask)

        return max(0, int(torch.sum(valid_peaks).item()) - 1)

    def _apply_subpixel_override(self, pred_boxes, heatmap):
        B, C, H, W = heatmap.shape
        idx = heatmap.view(B, -1).argmax(1)
        y = (idx // W).view(-1, 1).float()
        x = (idx % W).view(-1, 1).float()

        shifts = []
        for b in range(B):
            max_idx = (int(x[b].item()), int(y[b].item()))
            shift = self._taylor_shift(heatmap[b:b+1], max_idx)
            shifts.append(shift)

        shifts = torch.stack(shifts)

        cx = (x + shifts[:, 0:1]) / W
        cy = (y + shifts[:, 1:2]) / H

        pred_boxes[:, 0] = cx.squeeze()
        pred_boxes[:, 1] = cy.squeeze()

        return pred_boxes

    def _taylor_shift(self, heatmap, max_idx, epsilon=1e-9):
        H, W = heatmap.shape[-2:]
        x, y = max_idx
        if x <= 0 or x >= W - 1 or y <= 0 or y >= H - 1:
            return torch.zeros(2, device=heatmap.device)

        patch = heatmap[0, 0, y-1:y+2, x-1:x+2].clamp(min=epsilon)
        log_patch = torch.log(patch)

        dx = (log_patch[1, 2] - log_patch[1, 0]) / 2.0
        dy = (log_patch[2, 1] - log_patch[0, 1]) / 2.0
        grad = torch.tensor([[dx], [dy]], device=heatmap.device)

        dxx = log_patch[1, 2] - 2 * log_patch[1, 1] + log_patch[1, 0]
        dyy = log_patch[2, 1] - 2 * log_patch[1, 1] + log_patch[0, 1]
        dxy = (log_patch[2, 2] - log_patch[2, 0] - log_patch[0, 2] + log_patch[0, 0]) / 4.0

        Hessian = torch.tensor([[dxx, dxy], [dxy, dyy]], device=heatmap.device)
        det = (dxx * dyy) - (dxy * dxy)

        if torch.abs(det) < 1e-6:
            return torch.zeros(2, device=heatmap.device)

        try:
            H_inv = torch.linalg.inv(Hessian)
            delta = -torch.matmul(H_inv, grad).squeeze()
            return torch.clamp(delta, min=-0.5, max=0.5)
        except RuntimeError:
            return torch.zeros(2, device=heatmap.device)

    def _adaptive_ema_scale(self, obs_w, obs_h, conf_score, internal_psr):
        hist_conf = self.temporal_state.get('hist_max_conf', 1.0)
        self.temporal_state['hist_max_conf'] = max(conf_score, hist_conf * 0.99)

        freeze_memory = False

        if self.temporal_state['currently_lost']:
            freeze_memory = True

        prev_w, prev_h = self.temporal_state['w_ema'], self.temporal_state['h_ema']
        prev_area = prev_w * prev_h
        obs_area = obs_w * obs_h

        area_ratio = obs_area / (prev_area + 1e-5)
        gate_area_max = getattr(self.params, 'ema_gate_area_max', 1.40)
        gate_area_min = getattr(self.params, 'ema_gate_area_min', 0.60)
        if area_ratio > gate_area_max or area_ratio < gate_area_min:
            freeze_memory = True

        if freeze_memory:
            return prev_w, prev_h

        alpha = getattr(self.params, 'ema_alpha_base', 0.4) + (1.0 - conf_score) * 0.5
        alpha = max(0.0, min(alpha, 0.95))

        w_smooth = alpha * prev_w + (1.0 - alpha) * obs_w
        h_smooth = alpha * prev_h + (1.0 - alpha) * obs_h

        self.temporal_state['w_ema'] = w_smooth
        self.temporal_state['h_ema'] = h_smooth

        return w_smooth, h_smooth

    def _conditional_tta(self, image, base_heatmap, current_expansion):
        step = getattr(self.params, 'tta_scale_step', 0.05)
        out_down, _, _ = self._forward_pass_local(image, scale_factor=current_expansion * (1.0 - step))
        out_up, _, _ = self._forward_pass_local(image, scale_factor=current_expansion * (1.0 + step))

        hm_down_aligned = self._align_heatmap(out_down['score_map'], 1.0 - step)
        hm_up_aligned = self._align_heatmap(out_up['score_map'], 1.0 + step)

        stacked_hms = torch.cat([base_heatmap, hm_down_aligned, hm_up_aligned], dim=0)
        fused_heatmap, _ = torch.max(stacked_hms, dim=0, keepdim=True)
        return fused_heatmap

    def _align_heatmap(self, hm, scale_factor):
        theta = torch.tensor([[scale_factor, 0.0, 0.0], [0.0, scale_factor, 0.0]],
                             device=hm.device).unsqueeze(0).repeat(hm.size(0), 1, 1)
        grid = F.affine_grid(theta, hm.size(), align_corners=False)
        return F.grid_sample(hm, grid, mode='bilinear', align_corners=False)

    def _apply_adaptive_window(self, heatmap):
        current_max = torch.max(heatmap).item()
        self.temporal_state['hist_max_conf'] = max(current_max, self.temporal_state['hist_max_conf'] * 0.99)

        gamma = max(0.3, current_max / (self.temporal_state['hist_max_conf'] + 1e-5))
        adaptive_window = torch.pow(self.output_window, gamma)

        current_search_px = max(self.temporal_state['w_ema'], self.temporal_state['h_ema']) * self.params.search_factor

        feature_dim = self.params.search_size / self.cfg.MODEL.ENCODER.STRIDE

        scale_ratio = feature_dim / (current_search_px + 1e-5)
        vx, vy = self.temporal_state['inst_velocity']
        shift_x = int(round(vx * scale_ratio))
        shift_y = int(round(vy * scale_ratio))

        if shift_x != 0 or shift_y != 0:
            adaptive_window = torch.roll(adaptive_window, shifts=(shift_y, shift_x), dims=(0, 1))

        penalty_factor = getattr(self.params, 'window_penalty', 0.5)
        return (1.0 - penalty_factor) * heatmap + penalty_factor * adaptive_window


def get_tracker_class():
    return uetrack_opt