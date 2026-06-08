"""
UETrack — Template-Update-Only variant
--------------------------------------
Adds multi-template dynamic update on top of the vanilla UETrack base tracker.

No mathematical interventions: no PSR state machine, no EMA, no Search & Rescue,
no subpixel refinement, no adaptive window. Designed for ablation — isolates the
contribution of template updates alone, independent of any OPT optimizations.
"""
import torch
from lib.test.tracker.uetrack import UETrack
from lib.test.tracker.utils import sample_target, transform_image_to_crop
from lib.utils.box_ops import clip_box


class uetrack_template_only(UETrack):

    def initialize(self, image, info: dict):
        result = super().initialize(image, info)

        # Pad template_anno_list to match template_list length.
        # Base class creates template_list with num_template copies but
        # template_anno_list with only 1 element — this crashes on the first
        # dynamic update when num_template > 1.
        if self.num_template > 1 and len(self.template_anno_list) < self.num_template:
            anchor_anno = self.template_anno_list[0]
            self.template_anno_list = [anchor_anno] * self.num_template

        return result

    def track(self, image, info: dict = None):
        H, W, _ = image.shape
        self.frame_id += 1

        # --- Standard forward pass (identical to base UETrack.track) ---
        x_patch_arr, resize_factor = sample_target(
            image, self.state, self.params.search_factor,
            output_sz=self.params.search_size,
        )
        search = self.preprocessor.process(x_patch_arr)
        if self.multi_modal_vision and (search.size(1) == 3):
            search = torch.cat((search, search), axis=1)
        search_list = [search]

        with torch.no_grad():
            enc_opt, feature_list, _ = self.network.forward_encoder(
                self.template_list,
                search_list,
                self.template_anno_list,
                self.text_src,
                self.task_index_batch,
            )
            out_dict = self.network.forward_decoder(feature=enc_opt)

        pred_score_map = out_dict['score_map']
        if self.cfg.TEST.WINDOW:
            response = self.output_window * pred_score_map
        else:
            response = pred_score_map

        if 'size_map' in out_dict:
            pred_boxes, conf_score = self.network.decoder.cal_bbox(
                response, out_dict['size_map'], out_dict['offset_map'], return_score=True,
            )
        else:
            pred_boxes, conf_score = self.network.decoder.cal_bbox(
                response, out_dict['offset_map'], return_score=True,
            )

        pred_boxes = pred_boxes.view(-1, 4)
        pred_box = (pred_boxes.mean(dim=0) * self.params.search_size / resize_factor).tolist()
        self.state = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)

        # --- Dynamic template update (confidence gate only, no OPT conditions) ---
        if self.num_template > 1:
            if (
                (self.frame_id % self.update_intervals == 0)
                and (conf_score.item() > self.update_threshold)
                and (conf_score.item() < self.update_easy_threshold)
            ):
                z_patch_arr, temp_resize_factor = sample_target(
                    image, self.state,
                    self.params.template_factor,
                    output_sz=self.params.template_size,
                )
                new_template = self.preprocessor.process(z_patch_arr)
                if self.multi_modal_vision and (new_template.size(1) == 3):
                    new_template = torch.cat((new_template, new_template), axis=1)

                # Append; keep GT anchor at index 0 by popping index 1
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

        return {"target_bbox": self.state, "best_score": conf_score}


def get_tracker_class():
    return uetrack_template_only
