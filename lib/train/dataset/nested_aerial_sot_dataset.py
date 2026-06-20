import os
import torch
import numpy as np
from PIL import Image
from .base_video_dataset import BaseVideoDataset
from lib.train.admin import env_settings


class NestedAerialSOTDataset(BaseVideoDataset):
    """
    Aerial SOT dataset with one level of nesting:
        <root>/
            <seq_name>/
                <seq_name>/
                    annotation          # x,y,w,h per line, no extension
                    img00000001.jpg
                    img00000002.jpg
                    ...

    The inner directory always has the same name as its parent.
    """

    def __init__(self, root=None, image_loader=None, split='train',
                 data_fraction=None, name='NestedAerialSOTDataset'):
        self._name = name
        root = env_settings().aerial_sot_val_path if root is None else root
        super().__init__(name, root, image_loader)

        self.sequence_list = self._load_sequences()

        if data_fraction is not None:
            n = int(len(self.sequence_list) * data_fraction)
            self.sequence_list = self.sequence_list[:n]

        print(f" [{self._name}] Loaded {len(self.sequence_list)} sequences (nested format)")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_sequences(self):
        sequences = []
        for outer_name in sorted(os.listdir(self.root)):
            outer_dir = os.path.join(self.root, outer_name)
            if not os.path.isdir(outer_dir):
                continue

            # Inner directory with same name
            inner_dir = os.path.join(outer_dir, outer_name)
            if not os.path.isdir(inner_dir):
                print(f"  [{self._name}] Skipping {outer_name} — no inner directory")
                continue

            ann_path = os.path.join(inner_dir, 'annotation')
            if not os.path.exists(ann_path):
                ann_path = os.path.join(inner_dir, 'annotation.txt')
            if not os.path.exists(ann_path):
                print(f"  [{self._name}] Skipping {outer_name} — no annotation file")
                continue

            # Count frames (all .jpg files in the inner directory)
            frame_files = sorted([
                f for f in os.listdir(inner_dir)
                if f.lower().endswith('.jpg')
            ])
            if len(frame_files) == 0:
                print(f"  [{self._name}] Skipping {outer_name} — no frames found")
                continue

            sequences.append({
                'seq_name': outer_name,
                'inner_dir': inner_dir,
                'ann_path': ann_path,
                'frame_files': frame_files,
                'n_frames': len(frame_files),
            })

        return sequences

    def _read_anno(self, ann_path):
        bboxes = []
        with open(ann_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                vals = line.replace(',', ' ').split()
                x, y, w, h = map(float, vals)
                bboxes.append([x, y, w, h])
        return torch.tensor(bboxes, dtype=torch.float32)

    # ------------------------------------------------------------------
    # BaseVideoDataset interface
    # ------------------------------------------------------------------

    def get_name(self):
        return self._name

    def get_num_sequences(self):
        return len(self.sequence_list)

    def get_sequence_info(self, seq_id):
        seq = self.sequence_list[seq_id]
        bboxes = self._read_anno(seq['ann_path'])

        if len(bboxes) != seq['n_frames']:
            n = min(len(bboxes), seq['n_frames'])
            bboxes = bboxes[:n]

        visible = (bboxes[:, 2] > 0) & (bboxes[:, 3] > 0)
        return {'bbox': bboxes, 'valid': visible, 'visible': visible}

    def get_frames(self, seq_id, frame_ids, anno=None):
        seq = self.sequence_list[seq_id]

        frames = []
        for fid in frame_ids:
            frame_path = os.path.join(seq['inner_dir'], seq['frame_files'][fid])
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
