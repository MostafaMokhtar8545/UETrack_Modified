import os
import torch
import numpy as np
from PIL import Image
from .base_video_dataset import BaseVideoDataset
from lib.train.admin import env_settings


class AerialSOTDataset(BaseVideoDataset):
    """
    Generic Aerial SOT Dataset (DS1: SOT Aerial Tracking Dataset 6,
                                 DS2: Dataset7 Aerial SOT).

    Directory structure:
        <root>/
            <seq_name>/
                annotation          # x,y,w,h per line, no extension
                img00000001.jpg
                img00000002.jpg
                ...

    Usage:
        ds1 = AerialSOTDataset(root='/path/to/ds1', name='AerialSOT_DS1')
        ds2 = AerialSOTDataset(root='/path/to/ds2', name='AerialSOT_DS2')
    """

    def __init__(self, root=None, image_loader=None, split='train',
                 data_fraction=None, name='AerialSOTDataset'):
        # `name` lets you register DS1 and DS2 as separate datasets
        # while reusing this same class
        self._name = name
        root = env_settings().aerial_sot_path if root is None else root
        super().__init__(name, root, image_loader)

        self.sequence_list = self._load_sequences()

        if data_fraction is not None:
            n = int(len(self.sequence_list) * data_fraction)
            self.sequence_list = self.sequence_list[:n]

        print(f" [{self._name}] Loaded {len(self.sequence_list)} sequences")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_sequences(self):
        sequences = []
        for seq_name in sorted(os.listdir(self.root)):
            seq_dir = os.path.join(self.root, seq_name)
            if not os.path.isdir(seq_dir):
                continue

            ann_path = os.path.join(seq_dir, 'annotation')
            if not os.path.exists(ann_path):
                ann_path = os.path.join(seq_dir, 'annotation.txt')
            if not os.path.exists(ann_path):
                ann_path = os.path.join(seq_dir, f'{seq_name}.txt')
            if not os.path.exists(ann_path):
                print(f"  [{self._name}] Skipping {seq_name} — no annotation file")
                continue

            # Count frames (all .jpg files in the folder)
            frame_files = sorted([
                f for f in os.listdir(seq_dir)
                if f.lower().endswith('.jpg')
            ])
            if len(frame_files) == 0:
                print(f"  [{self._name}] Skipping {seq_name} — no frames found")
                continue

            sequences.append({
                'seq_name': seq_name,
                'seq_dir': seq_dir,
                'ann_path': ann_path,
                'frame_files': frame_files,   # sorted list, e.g. ['img00000001.jpg', ...]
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
                # handle both space and comma delimiters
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

        # Sanity-check: annotation lines should match frame count
        if len(bboxes) != seq['n_frames']:
            # print(f"  [{self._name}] {seq['seq_name']}: "
            #       f"{len(bboxes)} anno lines vs {seq['n_frames']} frames — using min")
            n = min(len(bboxes), seq['n_frames'])
            bboxes = bboxes[:n]

        visible = (bboxes[:, 2] > 0) & (bboxes[:, 3] > 0)  # w > 0 and h > 0
        return {'bbox': bboxes, 'valid': visible, 'visible': visible}

    def get_frames(self, seq_id, frame_ids, anno=None):
        seq = self.sequence_list[seq_id]

        frames = []
        for fid in frame_ids:
            # frame_ids are 0-indexed; frame_files list is already sorted
            frame_path = os.path.join(seq['seq_dir'], seq['frame_files'][fid])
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
