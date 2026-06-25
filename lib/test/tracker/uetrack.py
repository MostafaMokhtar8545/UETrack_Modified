from lib.test.tracker.basetracker import BaseTracker
import torch
from lib.test.tracker.utils import sample_target, transform_image_to_crop
import cv2
from lib.test.utils.hann import hann2d
from lib.models.uetrack import build_uetrack_inference
from lib.test.tracker.utils import Preprocessor
from lib.utils.box_ops import clip_box
import numpy as np
import os


class UETrack(BaseTracker):
    def __init__(self, params, dataset_name):
        super(UETrack, self).__init__(params)
        self.cfg = params.cfg

        # ONNX Runtime inference (optional, activated by params.use_onnx)
        self.use_onnx = getattr(self.params, 'use_onnx', False)
        self.ort = None
        if self.use_onnx:
            import onnxruntime as ort
            model_path = getattr(self.params, 'onnx_model', None)
            if model_path is None:
                ckpt_dir = os.path.dirname(self.params.checkpoint)
                config_name = os.path.basename(ckpt_dir)
                model_path = os.path.join(ckpt_dir, f'{config_name}.onnx')
            self.ort = ort.InferenceSession(model_path, providers=['CUDAExecutionProvider'])
            self.network = None
            # Cached CPU copies of template tensors (avoids GPU→CPU copy per frame)
            self._template_np = None
            self._template_anno_np = None
            print(f'[UETrack] ONNX Runtime enabled — {model_path}')
        else:
            network = build_uetrack_inference(params.cfg)
            network.load_state_dict(torch.load(self.params.checkpoint, map_location='cpu', weights_only=False)['net'], strict=False)
            self.network = network.cuda()
            self.network.eval()

        self.preprocessor = Preprocessor()
        self.state = None

        self.fx_sz = self.cfg.TEST.SEARCH_SIZE // self.cfg.MODEL.ENCODER.STRIDE
        if self.cfg.TEST.WINDOW == True:
            self.output_window = hann2d(torch.tensor([self.fx_sz, self.fx_sz]).long(), centered=True).cuda()

        self.num_template = self.cfg.TEST.NUM_TEMPLATES
        self.save_dir = ''
        self.debug = params.debug
        self.frame_id = 0

        # online update settings
        DATASET_NAME = dataset_name.upper()
        if hasattr(self.cfg.TEST.UPDATE_INTERVALS, DATASET_NAME):
            self.update_intervals = self.cfg.TEST.UPDATE_INTERVALS[DATASET_NAME]
        else:
            self.update_intervals = self.cfg.TEST.UPDATE_INTERVALS.DEFAULT

        if hasattr(self.cfg.TEST.UPDATE_THRESHOLD, DATASET_NAME):
            self.update_threshold = self.cfg.TEST.UPDATE_THRESHOLD[DATASET_NAME]
        else:
            self.update_threshold = self.cfg.TEST.UPDATE_THRESHOLD.DEFAULT

        # mapping similar datasets
        if 'GOT10K' in DATASET_NAME:
            DATASET_NAME = 'GOT10K'
        if 'LASOT' in DATASET_NAME:
            DATASET_NAME = 'LASOT'
        if 'OTB' in DATASET_NAME:
            DATASET_NAME = 'TNL2K'

        if DATASET_NAME in 'TNL2K':
            self.task_index_batch =  torch.tensor([1]).cuda()
        elif DATASET_NAME in 'DEPTHTRACK':
            self.task_index_batch =  torch.tensor([2]).cuda()
        elif DATASET_NAME in 'LASHER':
            self.task_index_batch =  torch.tensor([3]).cuda()
        elif DATASET_NAME in 'VISEVENT':
            self.task_index_batch =  torch.tensor([4]).cuda()
        elif DATASET_NAME in ['LASOT','GOT10K','TRACKINGNET','NFS','UAV']:
            self.task_index_batch =  torch.tensor([0]).cuda()
        else:
            self.task_index_batch = None

        # multi modal vision
        if hasattr(self.cfg.TEST.MULTI_MODAL_VISION, DATASET_NAME):
            self.multi_modal_vision = self.cfg.TEST.MULTI_MODAL_VISION[DATASET_NAME]
        else:
            self.multi_modal_vision = self.cfg.TEST.MULTI_MODAL_VISION.DEFAULT

        #multi modal language
        if hasattr(self.cfg.TEST.MULTI_MODAL_LANGUAGE, DATASET_NAME):
            self.multi_modal_language = self.cfg.TEST.MULTI_MODAL_LANGUAGE[DATASET_NAME]
        else:
            self.multi_modal_language = self.cfg.TEST.MULTI_MODAL_LANGUAGE.DEFAULT

        #using nlp information
        if hasattr(self.cfg.TEST.USE_NLP, DATASET_NAME):
            self.use_nlp = self.cfg.TEST.USE_NLP[DATASET_NAME]
        else:
            self.use_nlp = self.cfg.TEST.USE_NLP.DEFAULT


    def initialize(self, image, info: dict):
        if self.debug == 2 or self.debug == 3:
            self.seqname = info['seq_name']
            self.save_path = os.path.join(self.save_dir, info['seq_name'])
            if not os.path.exists(self.save_path):
                os.makedirs(self.save_path)
        # get the initial templates
        z_patch_arr, resize_factor = sample_target(image, info['init_bbox'], self.params.template_factor,
                                       output_sz=self.params.template_size)
        template = self.preprocessor.process(z_patch_arr)
        if self.multi_modal_vision and (template.size(1) == 3):
            template = torch.cat((template, template), axis=1)
        self.template_list = [template] * self.num_template

        self.state = info['init_bbox']
        prev_box_crop = transform_image_to_crop(torch.tensor(info['init_bbox']),
                                                torch.tensor(info['init_bbox']),
                                                resize_factor,
                                                torch.Tensor([self.params.template_size, self.params.template_size]),
                                                normalize=True)
        self.template_anno_list = [prev_box_crop.to(template.device).unsqueeze(0)]
        self.frame_id = 0

        if self.use_onnx:
            # Cache CPU copies — template never changes when num_template=1
            self._template_np = self.template_list[0].cpu().numpy()
            self._template_anno_np = self.template_anno_list[0].cpu().numpy()

        # language information
        if self.multi_modal_language:
            if self.use_nlp:
                init_nlp = info.get("init_nlp")
            else:
                init_nlp = None
            text_data, _ = self.extract_token_from_nlp_clip(init_nlp)
            text_data = text_data.unsqueeze(0).to(template.device)
            with torch.no_grad():
                self.text_src = self.network.forward_textencoder_inference(text_data=text_data)
        else:
            self.text_src = None


    def track(self, image, info: dict = None):
        H, W, _ = image.shape
        self.frame_id += 1
        x_patch_arr, resize_factor = sample_target(image, self.state, self.params.search_factor,
                                                   output_sz=self.params.search_size)
        if self.use_onnx:
            search = self.preprocessor.process_cpu(x_patch_arr)
        else:
            search = self.preprocessor.process(x_patch_arr)
        if self.multi_modal_vision and (search.size(1) == 3):
            search = torch.cat((search, search), axis=1)

        with torch.no_grad():
            if self.use_onnx:
                ort_out = self.ort.run(
                    ['score_map', 'pred_box', 'size_map', 'offset_map', 'conf_score'],
                    {
                        'template': self._template_np,
                        'search': search.numpy(),
                        'template_anno': self._template_anno_np,
                    },
                )
                pred_box = torch.from_numpy(ort_out[1]).cuda().squeeze(0)  # (4,)
                conf_score = torch.from_numpy(ort_out[4]).cuda()
                pred_box = (pred_box * self.params.search_size / resize_factor).tolist()
            else:
                enc_opt,feature_list,_ = self.network.forward_encoder(self.template_list,
                                                       search_list=[search],
                                                       template_anno_list=self.template_anno_list,
                                                       text_src=self.text_src,
                                                       task_index=self.task_index_batch,
                                                       )
                out_dict = self.network.forward_decoder(feature=enc_opt)
                pred_score_map = out_dict['score_map']
                response = self.output_window * pred_score_map if self.cfg.TEST.WINDOW else pred_score_map
                if 'size_map' in out_dict.keys():
                    pred_boxes, conf_score = self.network.decoder.cal_bbox(response, out_dict['size_map'],
                                                                           out_dict['offset_map'], return_score=True)
                else:
                    pred_boxes, conf_score = self.network.decoder.cal_bbox(response,
                                                                           out_dict['offset_map'],
                                                                           return_score=True)
                pred_boxes = pred_boxes.view(-1, 4)
                pred_box = (pred_boxes.mean(dim=0) * self.params.search_size / resize_factor).tolist()

        self.state = clip_box(self.map_box_back(pred_box, resize_factor), H, W, margin=10)

        if image.shape[-1] == 6:
            image_show = image[:,:,:3]
        else:
            image_show = image
        if self.debug == 1:
            x1, y1, w, h = self.state
            image_BGR = cv2.cvtColor(image_show, cv2.COLOR_RGB2BGR)
            cv2.rectangle(image_BGR, (int(x1),int(y1)), (int(x1+w),int(y1+h)), color=(0,0,255), thickness=2)
            cv2.imshow('vis', image_BGR)
            cv2.waitKey(1)
        return {"target_bbox": self.state,
                "best_score": conf_score}

    def map_box_back(self, pred_box: list, resize_factor: float):
        cx_prev, cy_prev = self.state[0] + 0.5 * self.state[2], self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return [cx_real - 0.5 * w, cy_real - 0.5 * h, w, h]

    def map_box_back_batch(self, pred_box: torch.Tensor, resize_factor: float):
        cx_prev, cy_prev = self.state[0] + 0.5 * self.state[2], self.state[1] + 0.5 * self.state[3]
        cx, cy, w, h = pred_box.unbind(-1)
        half_side = 0.5 * self.params.search_size / resize_factor
        cx_real = cx + (cx_prev - half_side)
        cy_real = cy + (cy_prev - half_side)
        return torch.stack([cx_real - 0.5 * w, cy_real - 0.5 * h, w, h], dim=-1)

    def extract_token_from_nlp_clip(self, nlp):
        if nlp is None:
            nlp_ids = torch.zeros(77, dtype=torch.long)
            nlp_masks = torch.zeros(77, dtype=torch.long)
        else:
            import clip  # lazy — only when nlp is not None
            nlp_ids = clip.tokenize(nlp).squeeze(0)
            nlp_masks = (nlp_ids == 0).long()
        return nlp_ids, nlp_masks

def get_tracker_class():
    return UETrack
