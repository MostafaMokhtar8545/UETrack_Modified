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
    Injects mathematical interventions and state machines via strict feature flags
    to preserve baseline repository integrity. Enforces hysteresis-based occlusion
    detection, kinematic momentum gating, and physical limits on search expansion
    to prevent resolution and padding degradation.
    """

    _FLAG_CONFIG_TO_ATTR = {
        'USE_SUBPIXEL': 'use_subpixel',
        'USE_EMA': 'use_ema',
        'USE_TTA': 'use_tta',
        'USE_ADAPTIVE_WINDOW': 'use_adaptive_window',
        'USE_SEARCH_RESCUE': 'use_search_rescue',
    }

    _PARAM_CONFIG_TO_ATTR = {
        'FORCE_ZERO': '_eval_force_zero',
        'LOST_EXPORT_BBOX': 'lost_export_bbox',
        'INIT_HIST_MAX_CONF': 'init_hist_max_conf',
        'INIT_DYNAMIC_EXPANSION': 'init_dynamic_expansion',
        'PSR_REL_THRESH': '_eval_psr_rel_thresh',
        'PSR_ABS_MIN': '_eval_psr_abs_min',
        'PSR_RECOVERY_GAP': '_eval_recovery_gap',
        'PSR_RECOVERY_FACTOR_MAX': 'psr_recovery_factor_max',
        'PSR_ALPHA': '_eval_alpha_psr',
        'PSR_RECOVERY_BLEND': 'psr_recovery_blend',
        'PSR_LOST_ALPHA_LEAK': 'psr_lost_alpha_leak',
        'PSR_EPS': 'psr_eps',
        'EMA_ALPHA_BASE': 'ema_alpha_base',
        'EMA_GATE_AREA_MAX': 'ema_gate_area_max',
        'EMA_GATE_AREA_MIN': 'ema_gate_area_min',
        'EMA_CONF_ALPHA_GAIN': 'ema_conf_alpha_gain',
        'EMA_ALPHA_MAX': 'ema_alpha_max',
        'HIST_CONF_DECAY': 'hist_conf_decay',
        'TTA_CONF_THRESH': 'tta_conf_thresh',
        'TTA_SCALE_STEP': 'tta_scale_step',
        'SR_EXPANSION_STEP': 'sr_expansion_step',
        'SR_PATIENCE_FRAMES': 'sr_patience_frames',
        'SR_WAIT_EXPANSION': 'sr_wait_expansion',
        'SR_DISTRACTOR_RATIO': 'sr_distractor_ratio',
        'SR_DISTRACTOR_HALT': 'sr_distractor_halt',
        'SR_DISTRACTOR_POOL_KERNEL': 'sr_distractor_pool_kernel',
        'SR_SHRINK_STEP': 'sr_shrink_step',
        'SR_MAX_EXPANSION': 'sr_max_expansion',
        'SR_MIN_EXPANSION': 'sr_min_expansion',
        'SR_MIN_NETWORK_PIXELS': 'sr_min_network_pixels',
        'SR_RECOVERY_STEP': 'sr_recovery_step',
        'SR_VELOCITY_ALPHA': 'sr_velocity_alpha',
        'SR_MOTION_WAIT_FRAMES': 'sr_motion_wait_frames',
        'SR_EPS': 'sr_eps',
        'ADAPTIVE_WINDOW_GAMMA_MIN': 'adaptive_window_gamma_min',
        'WINDOW_PENALTY': 'window_penalty',
        'SUBPIXEL_LOG_EPS': 'subpixel_log_eps',
        'SUBPIXEL_DET_EPS': 'subpixel_det_eps',
        'SUBPIXEL_MAX_SHIFT': 'subpixel_max_shift',
    }

    def __init__(self, params, dataset_name):
        super(uetrack_opt, self).__init__(params, dataset_name)

        # Best trial: #9 | Robust Score: 0.4798 | CFR: 0
        # UETrack-Small-distilled-opt Phase 4 — submitted to Public LB

        self._apply_opt_config()

        self.temporal_state = {
            'hist_max_conf': self.params.init_hist_max_conf,
            'hist_psr': None,
            'w_ema': 0.0,
            'h_ema': 0.0,
            'ema_velocity': (0.0, 0.0),
            'inst_velocity': (0.0, 0.0),
            'lost_count': 0,
            'dynamic_expansion': self.params.init_dynamic_expansion,
            'currently_lost': False,
            'size_history': [],    # rolling buffer of (obs_w, obs_h) for trend detection
            'just_recovered': False,  # set True on lost→found transition for EMA hard reset
        }

    def _apply_opt_config(self):
        opt_cfg = self.cfg.TEST.OPT
        flags_cfg = opt_cfg.FLAGS

        self.opt_flags = {
            attr_name: getattr(flags_cfg, cfg_name)
            for cfg_name, attr_name in self._FLAG_CONFIG_TO_ATTR.items()
        }

        param_flags = getattr(self.params, 'opt_flags', None)
        if param_flags:
            self.opt_flags.update(param_flags)

        for cfg_name, attr_name in self._PARAM_CONFIG_TO_ATTR.items():
            if not hasattr(self.params, attr_name):
                setattr(self.params, attr_name, getattr(opt_cfg, cfg_name))

    def initialize(self, image, info: dict):
        result = super(uetrack_opt, self).initialize(image, info)

        # --- Initialization Sync Fix ---
        # The base class (UETrack.initialize) always creates template_anno_list
        # with exactly 1 element, but template_list has num_template copies.
        # When num_template > 1, the Transformer receives mismatched list lengths
        # and will crash on the very first dynamic update.
        # We re-pad template_anno_list here so both lists are the same length.
        if self.num_template > 1 and len(self.template_anno_list) < self.num_template:
            anchor_anno = self.template_anno_list[0]
            self.template_anno_list = [anchor_anno] * self.num_template
        # ---------------------------------

        self.temporal_state['w_ema'] = self.state[2]
        self.temporal_state['h_ema'] = self.state[3]
        self.temporal_state['ema_velocity'] = (0.0, 0.0)
        self.temporal_state['inst_velocity'] = (0.0, 0.0)
        self.temporal_state['hist_max_conf'] = self.params.init_hist_max_conf
        self.temporal_state['hist_psr'] = None
        self.temporal_state['lost_count'] = 0
        self.temporal_state['dynamic_expansion'] = self.params.init_dynamic_expansion
        self.temporal_state['currently_lost'] = False
        self._prev_conf = 0.0

        return result

    def track(self, image, info: dict = None):
        H, W, _ = image.shape
        self.frame_id += 1

        # 1. Dynamic Forward Pass
        # Option C: if previous frame was easy (conf >= easy_threshold),
        # run encoder with static template only — halves template workload.
        current_expansion = self.temporal_state['dynamic_expansion']
        use_single = False  # baseline measurement — Option C disabled
        tl  = self.template_list[:1]      if use_single else self.template_list
        tal = self.template_anno_list[:1] if use_single else self.template_anno_list
        out_dict, resize_factor, x_patch_arr = self._forward_pass_local(
            image, scale_factor=current_expansion, template_list=tl, template_anno_list=tal
        )

        pred_score_map = out_dict['score_map']
        max_conf = torch.max(pred_score_map).item()

        # 2. PSR Calculation & Hysteresis State Machine
        flat_map = pred_score_map.view(-1)
        mean_val = torch.mean(flat_map).item()
        std_val = torch.std(flat_map).item()
        internal_psr = (max_conf - mean_val) / (std_val + self.params.psr_eps)

        if self.temporal_state['hist_psr'] is None:
            self.temporal_state['hist_psr'] = internal_psr

        drop_factor = self.params._eval_psr_rel_thresh
        recovery_gap = self.params._eval_recovery_gap
        recovery_factor = min(self.params.psr_recovery_factor_max, drop_factor + recovery_gap)
        abs_min = self.params._eval_psr_abs_min

        drop_threshold = self.temporal_state['hist_psr'] * drop_factor
        recovery_threshold = self.temporal_state['hist_psr'] * recovery_factor

        export_force_zero = False

        if not self.temporal_state['currently_lost']:
            if internal_psr < drop_threshold or internal_psr < abs_min:
                self.temporal_state['currently_lost'] = True
                export_force_zero = True
            else:
                alpha_psr = self.params._eval_alpha_psr
                self.temporal_state['hist_psr'] = (
                    (1.0 - alpha_psr) * self.temporal_state['hist_psr']
                    + alpha_psr * internal_psr
                )
        else:
            if internal_psr > recovery_threshold and internal_psr >= abs_min:
                self.temporal_state['currently_lost'] = False
                self.temporal_state['just_recovered'] = True   # signal EMA to hard-reset on next call
                self.temporal_state['size_history'] = []       # stale history from before loss is useless
                recovery_blend = self.params.psr_recovery_blend
                self.temporal_state['hist_psr'] = (
                    (1.0 - recovery_blend) * self.temporal_state['hist_psr']
                    + recovery_blend * internal_psr
                )
            else:
                export_force_zero = True
                alpha_leak = self.params.psr_lost_alpha_leak
                self.temporal_state['hist_psr'] = (1.0 - alpha_leak) * self.temporal_state['hist_psr'] + alpha_leak * internal_psr

        # [EXP A] Test-Time Augmentation
        tta_thresh = self.params.tta_conf_thresh
        tta_size_confidence = None  # only populated when TTA actually runs
        if self.opt_flags.get('use_tta', False) and max_conf < tta_thresh:
            pred_score_map, tta_size_confidence = self._conditional_tta(
                image, pred_score_map, current_expansion, out_dict
            )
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
                pred_box[2], pred_box[3] = self._adaptive_ema_scale(
                    pred_box[2], pred_box[3], max_conf, internal_psr,
                    size_confidence=tta_size_confidence
                )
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

                if self.temporal_state['lost_count'] >= self.params.sr_motion_wait_frames:
                    smooth_vx, smooth_vy = self.temporal_state['ema_velocity']
                    self.state[0] += smooth_vx
                    self.state[1] += smooth_vy
                    self.state = clip_box(self.state, H, W, margin=10)

                distractor_count = self._count_distractors(
                    pred_score_map,
                    threshold_ratio=self.params.sr_distractor_ratio,
                )
                patience = self.params.sr_patience_frames

                if distractor_count > 0 and self.params.sr_distractor_halt:
                    expansion_step = 0.0
                elif self.temporal_state['lost_count'] > patience:
                    expansion_step = -self.params.sr_shrink_step
                else:
                    expansion_step = self.params.sr_expansion_step

                optuna_max = self.params.sr_max_expansion
                min_network_pixels = self.params.sr_min_network_pixels
                net_target_size = self.params.search_size / self.params.search_factor
                res_cap = net_target_size / min_network_pixels
                current_search_px = max(self.temporal_state['w_ema'], self.temporal_state['h_ema']) * self.params.search_factor
                screen_cap = max(H, W) / (current_search_px + self.params.sr_eps)

                smart_cap = min(optuna_max, res_cap, screen_cap)
                safe_wait_size = self.params.sr_wait_expansion

                new_expansion = current_expansion + expansion_step
                if expansion_step < 0:
                    new_expansion = max(safe_wait_size, new_expansion)
                else:
                    new_expansion = min(smart_cap, new_expansion)

                self.temporal_state['dynamic_expansion'] = new_expansion

            else:
                self.temporal_state['lost_count'] = 0
                current_exp = self.temporal_state['dynamic_expansion']
                self.temporal_state['dynamic_expansion'] = max(
                    self.params.sr_min_expansion,
                    current_exp - self.params.sr_recovery_step,
                )

                alpha_v = self.params.sr_velocity_alpha
                old_vx, old_vy = self.temporal_state['ema_velocity']
                self.temporal_state['ema_velocity'] = (
                    alpha_v * inst_vx + (1.0 - alpha_v) * old_vx,
                    alpha_v * inst_vy + (1.0 - alpha_v) * old_vy
                )

        # Template update (only when confident, not lost, and PSR is sharp)
        if self.num_template > 1:
            # PSR sharpness gate: prevent learning from frames where the
            # response map quality has dropped relative to the running history,
            # even if conf_score is momentarily above threshold.
            hist_psr_ref = (
                self.temporal_state['hist_psr']
                if self.temporal_state['hist_psr'] is not None
                else internal_psr
            )
            is_sharp = internal_psr > (hist_psr_ref * 0.8)

            if (
                (self.frame_id % self.update_intervals == 0)
                and (conf_score.item() > self.update_threshold)
                and (conf_score.item() < self.update_easy_threshold)
                and (not self.temporal_state['currently_lost'])
                and is_sharp
            ):
                print(
                    f"[Template Update] frame={self.frame_id} "
                    f"conf={conf_score.item():.3f} psr={internal_psr:.3f} "
                    f"hist_psr={hist_psr_ref:.3f} sharp={is_sharp}"
                )
                z_patch_arr, temp_resize_factor = sample_target(
                    image, self.state,
                    self.params.template_factor,
                    output_sz=self.params.template_size,
                )
                new_template = self.preprocessor.process(z_patch_arr)
                # Multi-modal vision: duplicate RGB to 6-channel if needed
                if self.multi_modal_vision and (new_template.size(1) == 3):
                    new_template = torch.cat((new_template, new_template), axis=1)

                # Append new template; keep anchor at index 0 by popping index 1
                self.template_list.append(new_template)
                if len(self.template_list) > self.num_template:
                    self.template_list.pop(1)  # index 0 = GT anchor, never pop it

                new_anno = transform_image_to_crop(
                    torch.tensor(self.state),
                    torch.tensor(self.state),
                    temp_resize_factor,
                    torch.Tensor([self.params.template_size, self.params.template_size]),
                    normalize=True,
                )
                self.template_anno_list.append(new_anno.to(new_template.device).unsqueeze(0))
                if len(self.template_anno_list) > self.num_template:
                    self.template_anno_list.pop(1)  # mirror template_list structure

        self.score_map = pred_score_map
        self._prev_conf = conf_score.item()

        export_state = self.state.copy() if isinstance(self.state, list) else list(self.state)

        if self.params._eval_force_zero and export_force_zero:
            export_state = list(self.params.lost_export_bbox)

        return {"target_bbox": export_state, "best_score": conf_score}


    def _forward_pass_local(self, image, scale_factor, template_list=None, template_anno_list=None):
        """UETrack-specific forward pass. Note: forward_encoder returns 3 values."""
        if template_list is None:
            template_list = self.template_list
        if template_anno_list is None:
            template_anno_list = self.template_anno_list

        search_factor = self.params.search_factor * scale_factor
        x_patch_arr, resize_factor = sample_target(
            image, self.state, search_factor, output_sz=self.params.search_size
        )
        search = self.preprocessor.process(x_patch_arr)
        if self.multi_modal_vision and (search.size(1) == 3):
            search = torch.cat((search, search), axis=1)
        search_list = [search]

        with torch.no_grad():
            # UETrack forward_encoder returns (enc_opt, feature_list, _)
            enc_opt, feature_list, _ = self.network.forward_encoder(
                template_list, search_list, template_anno_list,
                self.text_src, self.task_index_batch
            )
            out_dict = self.network.forward_decoder(feature=enc_opt)

        return out_dict, resize_factor, x_patch_arr

    def _count_distractors(self, score_map, threshold_ratio=None):
        threshold_ratio = self.params.sr_distractor_ratio if threshold_ratio is None else threshold_ratio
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

        kernel_size = self.params.sr_distractor_pool_kernel
        local_max = F.max_pool2d(map_2d, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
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

    def _taylor_shift(self, heatmap, max_idx, epsilon=None):
        epsilon = self.params.subpixel_log_eps if epsilon is None else epsilon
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

        if torch.abs(det) < self.params.subpixel_det_eps:
            return torch.zeros(2, device=heatmap.device)

        try:
            H_inv = torch.linalg.inv(Hessian)
            delta = -torch.matmul(H_inv, grad).squeeze()
            return torch.clamp(delta, min=-self.params.subpixel_max_shift, max=self.params.subpixel_max_shift)
        except RuntimeError:
            return torch.zeros(2, device=heatmap.device)

    def _adaptive_ema_scale(self, obs_w, obs_h, conf_score, internal_psr, size_confidence=None):
        hist_conf = self.temporal_state.get('hist_max_conf', 1.0)
        self.temporal_state['hist_max_conf'] = max(conf_score, hist_conf * self.params.hist_conf_decay)

        # --- Recovery hard reset ---
        # If the tracker just recovered from a lost state, the frozen EMA size is stale.
        # The object may have changed size during the lost period (moved closer/farther,
        # camera panned, etc.). Hard-reset to the current observation instead of resuming
        # from potentially wrong frozen values. Also clear size history — it's from before
        # the loss and no longer reflects the current object state.
        if self.temporal_state.get('just_recovered', False):
            self.temporal_state['w_ema'] = obs_w
            self.temporal_state['h_ema'] = obs_h
            self.temporal_state['just_recovered'] = False
            self.temporal_state['size_history'] = []
            return obs_w, obs_h

        # --- Always-on size trend detection ---
        # Maintain a rolling buffer of the last 5 raw (obs_w, obs_h) predictions.
        # If size has been moving consistently in one direction for 3+ frames AND
        # the model has been reasonably confident, we treat it as a genuine scale
        # change rather than noise — even if the area jump looks large.
        size_history = self.temporal_state['size_history']
        size_history.append((obs_w, obs_h))
        if len(size_history) > 5:
            size_history.pop(0)

        size_is_trending = False
        if len(size_history) >= 3 and conf_score > 0.4:
            ws = [s[0] for s in size_history]
            hs = [s[1] for s in size_history]
            w_diffs = [ws[i + 1] - ws[i] for i in range(len(ws) - 1)]
            h_diffs = [hs[i + 1] - hs[i] for i in range(len(hs) - 1)]
            w_trending = all(d > 0 for d in w_diffs) or all(d < 0 for d in w_diffs)
            h_trending = all(d > 0 for d in h_diffs) or all(d < 0 for d in h_diffs)
            size_is_trending = w_trending and h_trending

        # --- Gate decision ---
        freeze_memory = False

        if self.temporal_state['currently_lost']:
            # Still lost this frame — freeze, don't corrupt EMA with bad detections
            freeze_memory = True
        else:
            prev_w, prev_h = self.temporal_state['w_ema'], self.temporal_state['h_ema']
            prev_area = prev_w * prev_h
            obs_area  = obs_w * obs_h
            area_ratio = obs_area / (prev_area + self.params.sr_eps)

            gate_area_max = self.params.ema_gate_area_max
            gate_area_min = self.params.ema_gate_area_min

            if area_ratio > gate_area_max or area_ratio < gate_area_min:
                # Big area jump detected. Before freezing, check whether we have
                # evidence this is a real scale change rather than noise:
                #   - size_is_trending: size has been consistently moving this direction
                #   - TTA agrees: all 3 scale passes decoded similar sizes (size_confidence > 0.75)
                # If neither, treat as noise and freeze.
                tta_agrees = (size_confidence is not None and size_confidence > 0.75)
                if size_is_trending or tta_agrees:
                    freeze_memory = False   # genuine scale change — accept it
                else:
                    freeze_memory = True    # no supporting evidence — noise, freeze

        if freeze_memory:
            return self.temporal_state['w_ema'], self.temporal_state['h_ema']

        # --- Confidence-adaptive alpha ---
        # Base alpha driven by center confidence (existing behaviour).
        # Additionally soften alpha when TTA passes agree on size: if the model
        # is consistently predicting the same size from multiple scales, trust it
        # and let the EMA adapt faster (lower alpha = more weight on new obs).
        alpha = self.params.ema_alpha_base + (1.0 - conf_score) * self.params.ema_conf_alpha_gain
        if size_confidence is not None:
            alpha = alpha * (1.0 - size_confidence * 0.5)
        alpha = max(0.0, min(alpha, self.params.ema_alpha_max))

        w_smooth = alpha * prev_w + (1.0 - alpha) * obs_w
        h_smooth = alpha * prev_h + (1.0 - alpha) * obs_h

        self.temporal_state['w_ema'] = w_smooth
        self.temporal_state['h_ema'] = h_smooth

        return w_smooth, h_smooth

    def _conditional_tta(self, image, base_heatmap, current_expansion, base_out_dict):
        step = self.params.tta_scale_step
        out_down, _, _ = self._forward_pass_local(image, scale_factor=current_expansion * (1.0 - step))
        out_up, _, _ = self._forward_pass_local(image, scale_factor=current_expansion * (1.0 + step))

        hm_down_aligned = self._align_heatmap(out_down['score_map'], 1.0 - step)
        hm_up_aligned = self._align_heatmap(out_up['score_map'], 1.0 + step)

        stacked_hms = torch.cat([base_heatmap, hm_down_aligned, hm_up_aligned], dim=0)
        fused_heatmap, _ = torch.max(stacked_hms, dim=0, keepdim=True)

        # Decode box sizes from all 3 scale passes and measure their agreement.
        # High agreement = model is confident about size despite low center conf.
        # Low agreement = size is genuinely ambiguous, keep EMA conservative.
        try:
            size_key = 'size_map' if 'size_map' in base_out_dict else None

            def _decode_wh(out):
                if size_key:
                    boxes, _ = self.network.decoder.cal_bbox(
                        out['score_map'], out[size_key], out['offset_map'], return_score=True)
                else:
                    boxes, _ = self.network.decoder.cal_bbox(
                        out['score_map'], out['offset_map'], return_score=True)
                b = boxes.view(-1, 4)
                return b[0, 2].item(), b[0, 3].item()

            w_base, h_base = _decode_wh(base_out_dict)
            w_down, h_down = _decode_wh(out_down)
            w_up,   h_up   = _decode_wh(out_up)

            w_vals = [w_base, w_down, w_up]
            h_vals = [h_base, h_down, h_up]
            w_mean = sum(w_vals) / 3.0
            h_mean = sum(h_vals) / 3.0
            w_std  = (sum((v - w_mean) ** 2 for v in w_vals) / 3.0) ** 0.5
            h_std  = (sum((v - h_mean) ** 2 for v in h_vals) / 3.0) ** 0.5

            # Coefficient of variation: scale-invariant disagreement measure
            size_cv = (w_std / (w_mean + 1e-6) + h_std / (h_mean + 1e-6)) / 2.0
            # Map to [0, 1]: 0 = total disagreement, 1 = perfect agreement
            size_confidence = 1.0 / (1.0 + size_cv)
        except Exception:
            size_confidence = None

        return fused_heatmap, size_confidence

    def _align_heatmap(self, hm, scale_factor):
        theta = torch.tensor([[scale_factor, 0.0, 0.0], [0.0, scale_factor, 0.0]],
                             device=hm.device).unsqueeze(0).repeat(hm.size(0), 1, 1)
        grid = F.affine_grid(theta, hm.size(), align_corners=False)
        return F.grid_sample(hm, grid, mode='bilinear', align_corners=False)

    def _apply_adaptive_window(self, heatmap):
        current_max = torch.max(heatmap).item()
        self.temporal_state['hist_max_conf'] = max(
            current_max,
            self.temporal_state['hist_max_conf'] * self.params.hist_conf_decay,
        )

        gamma = max(
            self.params.adaptive_window_gamma_min,
            current_max / (self.temporal_state['hist_max_conf'] + self.params.sr_eps),
        )
        adaptive_window = torch.pow(self.output_window, gamma)

        current_search_px = max(self.temporal_state['w_ema'], self.temporal_state['h_ema']) * self.params.search_factor

        feature_dim = self.params.search_size / self.cfg.MODEL.ENCODER.STRIDE

        scale_ratio = feature_dim / (current_search_px + self.params.sr_eps)
        vx, vy = self.temporal_state['inst_velocity']
        shift_x = int(round(vx * scale_ratio))
        shift_y = int(round(vy * scale_ratio))

        if shift_x != 0 or shift_y != 0:
            adaptive_window = torch.roll(adaptive_window, shifts=(shift_y, shift_x), dims=(0, 1))

        penalty_factor = self.params.window_penalty
        return (1.0 - penalty_factor) * heatmap + penalty_factor * adaptive_window


def get_tracker_class():
    return uetrack_opt
         