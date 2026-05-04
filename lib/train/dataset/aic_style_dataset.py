import os
import torch
import numpy as np
from PIL import Image
from .base_video_dataset import BaseVideoDataset
from lib.train.admin import env_settings


class AICStyleDataset(BaseVideoDataset):
    """
    AIC-Style Dataset (DS3) — same per-sequence structure as AICDataset
    but WITHOUT a manifest file.

    Directory structure:
        <root>/
            <seq_name>/
                annotation.txt      # x,y,w,h per line
                <seq_name>.mp4      # (or any single .mp4 in the folder)

    Frames are expected to be pre-extracted to:
        /tmp/aic_style_frames/<seq_name>/000001.jpg
        /tmp/aic_style_frames/<seq_name>/000002.jpg
        ...

    Run frame extraction before training (same ffmpeg cell as aicdataset,
    just point it at this root and output to /tmp/aic_style_frames/).
    """

    FRAMES_ROOT = '/tmp/aic_style_frames'

    def __init__(self, root=None, image_loader=None, split='train',
                data_fraction=None, frames_root=None):
        root = env_settings().aicstyle_frames_path if root is None else root
        self.frames_root = frames_root or root  # same path, no hardcoded constant needed
        super().__init__('AICStyleDataset', root, image_loader)

        self.sequence_list = self._load_sequences()

        if data_fraction is not None:
            n = int(len(self.sequence_list) * data_fraction)
            self.sequence_list = self.sequence_list[:n]

        print(f"✅ [AICStyleDataset] Loaded {len(self.sequence_list)} sequences")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_sequences(self):
        sequences = []
        for seq_name in sorted(os.listdir(self.root)):
            seq_dir = os.path.join(self.root, seq_name)
            if not os.path.isdir(seq_dir):
                continue

            ann_path = os.path.join(seq_dir, 'annotation.txt')
            if not os.path.exists(ann_path):
                print(f"⚠️  [AICStyleDataset] Skipping {seq_name} — no annotation.txt")
                continue

            # Count expected frames from annotation lines
            with open(ann_path, 'r') as f:
                lines = [l.strip() for l in f if l.strip()]
            n_frames = len(lines)

            # Verify frames were extracted
            frames_dir = os.path.join(self.frames_root, seq_name)
            if not os.path.exists(frames_dir):
                print(f"⚠️  [AICStyleDataset] Skipping {seq_name} — frames not extracted "
                      f"(expected at {frames_dir})")
                continue

            extracted = len([
                f for f in os.listdir(frames_dir) if f.endswith('.jpg')
            ])
            if extracted < n_frames:
                print(f"⚠️  [AICStyleDataset] Skipping {seq_name} — "
                      f"incomplete frames ({extracted}/{n_frames})")
                continue

            sequences.append({
                'seq_name': seq_name,
                'seq_dir': seq_dir,
                'ann_path': ann_path,
                'frames_dir': frames_dir,
                'n_frames': n_frames,
            })

        return sequences

    def _read_anno(self, ann_path):
        bboxes = []
        with open(ann_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                x, y, w, h = map(float, line.split(','))
                bboxes.append([x, y, w, h])
        return torch.tensor(bboxes, dtype=torch.float32)

    # ------------------------------------------------------------------
    # BaseVideoDataset interface
    # ------------------------------------------------------------------

    def get_name(self):
        return 'AICSTYLE_DS3'

    def get_num_sequences(self):
        return len(self.sequence_list)

    def get_sequence_info(self, seq_id):
        seq = self.sequence_list[seq_id]
        bboxes = self._read_anno(seq['ann_path'])
        visible = (bboxes[:, 2] > 0) & (bboxes[:, 3] > 0)
        return {'bbox': bboxes, 'valid': visible, 'visible': visible}

    def get_frames(self, seq_id, frame_ids, anno=None):
        seq = self.sequence_list[seq_id]

        frames = []
        for fid in frame_ids:
            # frames are 1-indexed, saved as 000001.jpg (same convention as AICDataset)
            frame_path = os.path.join(seq['frames_dir'], f'{fid + 1:06d}.jpg')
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
