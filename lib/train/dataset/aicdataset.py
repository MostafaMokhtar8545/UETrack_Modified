import os
import json
import torch
import os.path
import numpy as np
from PIL import Image
from .base_video_dataset import BaseVideoDataset
from lib.train.admin import env_settings


class AICDataset(BaseVideoDataset):
    """
    AIC competition dataset (MTC-AIC4 2026).
    Expects frames to be pre-extracted to:
        /tmp/aic_frames/<dataset>/<seq_name>/000001.jpg
    Run the frame extraction cell before training.
    """

    def __init__(self, root=None, image_loader=None, split='train', data_fraction=None):
        root = env_settings().aicdataset_path if root is None else root
        self.frames_root = '/tmp/aic_frames'
        super().__init__('AICDATASET', root, image_loader)

        manifest_path = os.path.join(root, 'metadata', 'contestant_manifest.json')
        with open(manifest_path, 'r') as f:
            manifest = json.load(f)

        self.sequence_list = self._load_split(manifest, split)
        if data_fraction is not None:
            self.sequence_list = self.sequence_list[:int(len(self.sequence_list) * data_fraction)]


    def _load_split(self, manifest, split):
        assert split == 'train', "Only train split has annotations"
        sequences = []
        for seq_key, meta in manifest[split].items():
            # verify frames were extracted successfully
            frames_dir = os.path.join(self.frames_root, seq_key)
            expected = meta['n_frames']
            if not os.path.exists(frames_dir) or len(os.listdir(frames_dir)) < expected:
                print(f"⚠️ Skipping {seq_key} — incomplete frames ({len(os.listdir(frames_dir)) if os.path.exists(frames_dir) else 0}/{expected})")
                continue

            sequences.append({
                'seq_key': seq_key,
                'dataset': meta['dataset'],
                'seq_name': meta['seq_name'],      # was meta['seq-name']
                'n_frames': meta['n_frames'],
                'fps': meta['native_fps'],
                'video_path': meta['video_path'],
                'annotation_path': meta['annotation_path'],
            })
        print(f"✅ Loaded {len(sequences)}/255 sequences")
        return sequences

    def get_name(self):
        return 'AICDATASET'

    def get_num_sequences(self):
        return len(self.sequence_list)

    def get_sequence_info(self, seq_id):
        seq = self.sequence_list[seq_id]
        ann_path = os.path.join(self.root, seq['annotation_path'])

        bboxes = []
        with open(ann_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                x, y, w, h = map(float, line.split(','))
                bboxes.append([x, y, w, h])

        bboxes = torch.tensor(bboxes, dtype=torch.float32)  # (N, 4)

        # frames where target is not visible are annotated as 0,0,0,0
        visible = (bboxes[:, 2] > 0) & (bboxes[:, 3] > 0)  # w > 0 and h > 0

        return {'bbox': bboxes, 'valid': visible, 'visible': visible}

    def get_frames(self, seq_id, frame_ids, anno=None):
        seq = self.sequence_list[seq_id]
        seq_key = seq['seq_key']  # e.g. "dataset5/bike1"
        frames_dir = os.path.join(self.frames_root, seq_key)

        frames = []
        for fid in frame_ids:
            # frames are 1-indexed, saved as 000001.jpg
            frame_path = os.path.join(frames_dir, f'{fid + 1:06d}.jpg')
            img = np.array(Image.open(frame_path).convert('RGB'))
            frames.append(img)

        if anno is None:
            anno = self.get_sequence_info(seq_id)

        anno_frames = {k: v[frame_ids] for k, v in anno.items()}
        object_meta = {
            'object_class_name': None,
            'motion_class': None,
            'major_class': None,
            'root_class': None,
            'motion_adverb': None,
        }

        return frames, anno_frames, object_meta