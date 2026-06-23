import torch
import torch.nn.functional as F

from lib.test.tracker.uetrack_opt import uetrack_opt
from lib.test.tracker.utils import sample_target, transform_image_to_crop
from lib.utils.box_ops import clip_box


class uetrack_pathc(uetrack_opt):
    """
    Path C v7: CG (Certainty Gain) lost gate + uetrack_opt recovery.

    ONLY change from uetrack_opt: lost declaration uses Certainty Gain
    instead of PSR relative threshold. CG = score_max / rolling_mean(score_max)
    over the last CG_WINDOW frames. Fires lost when CG drops below CG_LOST_THRESH,
    meaning score collapsed relative to the sequence's own recent normal level.

    This removes the need to tune an absolute threshold — one relative
    threshold works across all sequences regardless of their base confidence.

    Recovery is identical to uetrack_opt (PSR relative threshold).
    Template update is identical to uetrack_opt.
    """

    CG_WINDOW      = 20   # rolling window size (frames)
    CG_LOST_THRESH = 0.65  # declare lost when score_max < 65% of recent average
    CG_WARMUP      = 10   # frames before CG gate activates; PSR gate used until then
    MIN_RECOVERY_FRAMES = 5  # consecutive frames above PSR recovery threshold to exit lost

    def initialize(self, image, info: dict):
        result = super().initialize(image, info)
        self.temporal_state['score_max_buffer'] = []
        self.temporal_state['recovery_count']   = 0
        return result

    def track(self, image, info: dict = None):
        H, W, _ = image.shape
        self.frame_id += 1

        # 1. Dynamic Forward Pass (unchanged)
        current_expansion = self.temporal_state['dynamic_expansion']
        use_single = False
        tl  = self.template_list[:1]      if use_single else self.template_list
        tal = self.template_anno_list[:1] if use_single else self.template_anno_list
        out_dict, resize_factor, x_patch_arr = self._forward_pass_local(
            image, scale_factor=current_expansion, template_list=tl, template_anno_list=tal
        )

        pred_score_map = out_dict['score_map']
        max_conf = torch.max(pred_score_map).item()

        # 2. PSR — needed for recovery (identical to uetrack_opt)
        flat_map  = pred_score_map.view(-1)
        mean_val  = torch.mean(flat_map).item()
        std_val   = torch.std(flat_map).item()
        internal_psr = (max_conf - mean_val) / (std_val + self.params.psr_eps)

        if self.temporal_state['hist_psr'] is None:
            self.temporal_state['hist_psr'] = internal_psr

        # 3. Certainty Gain (CG) — rolling normalised score_max
        cg_window      = getattr(self.params, 'cg_window',      self.CG_WINDOW)
        cg_warmup      = getattr(self.params, 'cg_warmup',      self.CG_WARMUP)
        cg_lost_thresh = getattr(self.params, 'cg_lost_thresh', self.CG_LOST_THRESH)

        buf = self.temporal_state['score_max_buffer']
        if not self.temporal_state['currently_lost']:
            # Only update buffer while tracking (not during absence)
            buf.append(max_conf)
            if len(buf) > cg_window:
                buf.pop(0)
        rolling_mean = sum(buf) / len(buf) if buf else max_conf
        CG = min(1.0, max_conf / (rolling_mean + 1e-8))

        # 4. Lost gate: CG-based (warm-up falls back to PSR)
        abs_min = self.params._eval_psr_abs_min
        export_force_zero = False

        if not self.temporal_state['currently_lost']:
            if len(buf) >= cg_warmup:
                # CG gate active
                declare_lost = CG < cg_lost_thresh
            else:
                # Warm-up: fall back to PSR gate identical to uetrack_opt
                drop_threshold = self.temporal_state['hist_psr'] * self.params._eval_psr_rel_thresh
                declare_lost = internal_psr < drop_threshold or internal_psr < abs_min

            if declare_lost:
                self.temporal_state['currently_lost'] = True
                export_force_zero = True
            else:
                alpha_psr = self.params._eval_alpha_psr
                self.temporal_state['hist_psr'] = (
                    (1.0 - alpha_psr) * self.temporal_state['hist_psr']
                    + alpha_psr * internal_psr
                )
        else:
            # Recovery — same PSR condition as uetrack_opt + MIN_RECOVERY_FRAMES guard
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
                    # Enough consecutive good frames — actually recover
                    self.temporal_state['currently_lost'] = False
                    self.temporal_state['recovery_count'] = 0
                    recovery_blend = self.params.psr_recovery_blend
                    self.temporal_state['hist_psr'] = (
                        (1.0 - recovery_blend) * self.temporal_state['hist_psr']
                        + recovery_blend * internal_psr
                    )
                else:
                    # Still counting — stay lost
                    export_force_zero = True
                    alpha_leak = self.params.psr_lost_alpha_leak
                    self.temporal_state['hist_psr'] = (
                        (1.0 - alpha_leak) * self.temporal_state['hist_psr']
                        + alpha_leak * internal_psr
                    )
            else:
                # Recovery condition broken — reset counter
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
                    alpha_v * inst_vy + (1.0 - alpha_v) * old_vy,
                )

        # Template update — identical to uetrack_opt, no entropy guard added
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
    return uetrack_pathc
