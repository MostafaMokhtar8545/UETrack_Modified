import math
import torch
import torch.nn.functional as F

from lib.test.tracker.uetrack_opt import uetrack_opt
from lib.test.tracker.utils import sample_target, transform_image_to_crop
from lib.utils.box_ops import clip_box


class uetrack_pathd(uetrack_opt):
    """
    Path D: weighted-sum lost gate (threshold 0.72) + MIN_RECOVERY_FRAMES=5.

    Lost gate: normalise PSR, score_max, entropy to [0=good, 1=bad] and
    combine with AUC-derived weights. Declare lost when weighted_loss > 0.72.

    Recovery: identical PSR condition as uetrack_opt but requires it to hold
    for MIN_RECOVERY_FRAMES consecutive frames before exiting lost state.

    Template update is identical to uetrack_opt.
    """

    # Weights from Path B AUC (normalised to sum to 1)
    W_SCORE_MAX = 0.337
    W_PSR       = 0.335
    W_ENTROPY   = 0.328

    LOST_THRESHOLD      = 0.72
    SIGNAL_EMA_ALPHA    = 0.35
    MIN_RECOVERY_FRAMES = 5

    def initialize(self, image, info: dict):
        result = super().initialize(image, info)
        self.temporal_state['score_max_smooth'] = 1.0
        self.temporal_state['entropy_smooth']   = 0.0
        self.temporal_state['recovery_count']   = 0
        return result

    def track(self, image, info: dict = None):
        H, W, _ = image.shape
        self.frame_id += 1

        # 1. Forward pass (unchanged)
        current_expansion = self.temporal_state['dynamic_expansion']
        use_single = False
        tl  = self.template_list[:1]      if use_single else self.template_list
        tal = self.template_anno_list[:1] if use_single else self.template_anno_list
        out_dict, resize_factor, x_patch_arr = self._forward_pass_local(
            image, scale_factor=current_expansion, template_list=tl, template_anno_list=tal
        )

        pred_score_map = out_dict['score_map']
        max_conf = torch.max(pred_score_map).item()

        # 2. PSR
        flat_map     = pred_score_map.view(-1)
        mean_val     = torch.mean(flat_map).item()
        std_val      = torch.std(flat_map).item()
        internal_psr = (max_conf - mean_val) / (std_val + self.params.psr_eps)

        if self.temporal_state['hist_psr'] is None:
            self.temporal_state['hist_psr'] = internal_psr

        # 3. score_max EMA
        alpha = getattr(self.params, 'signal_ema_alpha', self.SIGNAL_EMA_ALPHA)
        score_max_smooth = (
            alpha * self.temporal_state['score_max_smooth']
            + (1.0 - alpha) * max_conf
        )
        self.temporal_state['score_max_smooth'] = score_max_smooth

        # 4. Entropy EMA
        probs = torch.softmax(flat_map, dim=0)
        raw_entropy  = -torch.sum(probs * torch.log(probs + 1e-8)).item()
        entropy_norm = raw_entropy / math.log(flat_map.numel())
        entropy_smooth = (
            alpha * self.temporal_state['entropy_smooth']
            + (1.0 - alpha) * entropy_norm
        )
        self.temporal_state['entropy_smooth'] = entropy_smooth

        # 5. Normalise signals to [0=good, 1=bad]
        hist_ref  = self.temporal_state['hist_psr'] + self.params.psr_eps
        psr_bad   = float(max(0.0, min(1.0, 1.0 - internal_psr / hist_ref)))
        score_bad = float(max(0.0, min(1.0, 1.0 - score_max_smooth)))
        entr_bad  = float(max(0.0, min(1.0, entropy_smooth)))

        # 6. Weighted loss score
        w_psr       = getattr(self.params, 'w_psr',       self.W_PSR)
        w_score_max = getattr(self.params, 'w_score_max', self.W_SCORE_MAX)
        w_entropy   = getattr(self.params, 'w_entropy',   self.W_ENTROPY)
        lost_threshold = getattr(self.params, 'lost_threshold', self.LOST_THRESHOLD)

        # Normalise weights so they always sum to 1 (robust to Optuna sampling)
        w_sum = w_psr + w_score_max + w_entropy + 1e-8
        weighted_loss = (
            (w_psr / w_sum)       * psr_bad
            + (w_score_max / w_sum) * score_bad
            + (w_entropy / w_sum)   * entr_bad
        )

        abs_min = self.params._eval_psr_abs_min
        export_force_zero = False

        if not self.temporal_state['currently_lost']:
            if weighted_loss > lost_threshold:
                self.temporal_state['currently_lost'] = True
                self.temporal_state['recovery_count'] = 0
                export_force_zero = True
            else:
                alpha_psr = self.params._eval_alpha_psr
                self.temporal_state['hist_psr'] = (
                    (1.0 - alpha_psr) * self.temporal_state['hist_psr']
                    + alpha_psr * internal_psr
                )
        else:
            # Recovery: PSR condition + MIN_RECOVERY_FRAMES guard
            recovery_gap    = self.params._eval_recovery_gap
            recovery_factor = min(
                self.params.psr_recovery_factor_max,
                self.params._eval_psr_rel_thresh + recovery_gap
            )
            recovery_threshold = self.temporal_state['hist_psr'] * recovery_factor

            min_recovery_frames = getattr(self.params, 'min_recovery_frames', self.MIN_RECOVERY_FRAMES)
            if internal_psr > recovery_threshold and internal_psr >= abs_min:
                self.temporal_state['recovery_count'] += 1
                if self.temporal_state['recovery_count'] >= min_recovery_frames:
                    self.temporal_state['currently_lost'] = False
                    self.temporal_state['recovery_count'] = 0
                    recovery_blend = self.params.psr_recovery_blend
                    self.temporal_state['hist_psr'] = (
                        (1.0 - recovery_blend) * self.temporal_state['hist_psr']
                        + recovery_blend * internal_psr
                    )
                else:
                    export_force_zero = True
                    alpha_leak = self.params.psr_lost_alpha_leak
                    self.temporal_state['hist_psr'] = (
                        (1.0 - alpha_leak) * self.temporal_state['hist_psr']
                        + alpha_leak * internal_psr
                    )
            else:
                self.temporal_state['recovery_count'] = 0
                export_force_zero = True
                alpha_leak = self.params.psr_lost_alpha_leak
                self.temporal_state['hist_psr'] = (
                    (1.0 - alpha_leak) * self.temporal_state['hist_psr']
                    + alpha_leak * internal_psr
                )

        # [EXP A] TTA (unchanged)
        tta_thresh = self.params.tta_conf_thresh
        if self.opt_flags.get('use_tta', False) and max_conf < tta_thresh:
            pred_score_map = self._conditional_tta(image, pred_score_map, current_expansion)
            max_conf = torch.max(pred_score_map).item()

        # [EXP B] Adaptive Window (unchanged)
        if self.opt_flags.get('use_adaptive_window', False):
            response = self._apply_adaptive_window(pred_score_map)
        else:
            response = self.output_window * pred_score_map if self.cfg.TEST.WINDOW else pred_score_map

        # Decode (unchanged)
        if 'size_map' in out_dict.keys():
            pred_boxes, conf_score = self.network.decoder.cal_bbox(
                response, out_dict['size_map'], out_dict['offset_map'], return_score=True
            )
        else:
            pred_boxes, conf_score = self.network.decoder.cal_bbox(
                response, out_dict['offset_map'], return_score=True
            )

        pred_boxes = pred_boxes.view(-1, 4)

        # [EXP C] Subpixel (unchanged)
        if self.opt_flags.get('use_subpixel', False):
            pred_boxes = self._apply_subpixel_override(pred_boxes, response)

        pred_box = (pred_boxes.mean(dim=0) * self.params.search_size / resize_factor).tolist()

        # Kinematic momentum (unchanged)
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

        # [EXP D] Gated EMA (unchanged)
        if self.opt_flags.get('use_ema', False):
            if is_smooth_momentum:
                pred_box[2], pred_box[3] = self._adaptive_ema_scale(
                    pred_box[2], pred_box[3], max_conf, internal_psr
                )
            else:
                self.temporal_state['w_ema'] = pred_box[2]
                self.temporal_state['h_ema'] = pred_box[3]

        self.state = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)

        curr_cx = self.state[0] + 0.5 * self.state[2]
        curr_cy = self.state[1] + 0.5 * self.state[3]
        inst_vx = curr_cx - prev_cx
        inst_vy = curr_cy - prev_cy

        # [EXP E] Search & Rescue (unchanged)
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

                optuna_max        = self.params.sr_max_expansion
                min_network_pixels = self.params.sr_min_network_pixels
                net_target_size   = self.params.search_size / self.params.search_factor
                res_cap           = net_target_size / min_network_pixels
                current_search_px = max(self.temporal_state['w_ema'], self.temporal_state['h_ema']) * self.params.search_factor
                screen_cap        = max(H, W) / (current_search_px + self.params.sr_eps)

                smart_cap      = min(optuna_max, res_cap, screen_cap)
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
                    alpha_v * inst_vy + (1.0 - alpha_v) * old_vy,
                )

        # Template update — identical to uetrack_opt
        if self.num_template > 1:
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
                z_patch_arr, temp_resize_factor = sample_target(
                    image, self.state,
                    self.params.template_factor,
                    output_sz=self.params.template_size,
                )
                new_template = self.preprocessor.process(z_patch_arr)
                if self.multi_modal_vision and (new_template.size(1) == 3):
                    new_template = torch.cat((new_template, new_template), axis=1)

                self.template_list.append(new_template)
                if len(self.template_list) > self.num_template:
                    self.template_list.pop(1)

                new_anno = transform_image_to_crop(
                    torch.tensor(self.state),
                    torch.tensor(self.state),
                    temp_resize_factor,
                    torch.Tensor([self.params.template_size, self.params.template_size]),
                    normalize=True,
                )
                self.template_anno_list.append(new_anno.to(new_template.device).unsqueeze(0))
                if len(self.template_anno_list) > self.num_template:
                    self.template_anno_list.pop(1)

        self.score_map = pred_score_map
        self._prev_conf = conf_score.item()

        export_state = self.state.copy() if isinstance(self.state, list) else list(self.state)

        if self.params._eval_force_zero and export_force_zero:
            export_state = list(self.params.lost_export_bbox)

        return {"target_bbox": export_state, "best_score": conf_score}


def get_tracker_class():
    return uetrack_pathd
