import os
import numpy as np
from lib.test.evaluation.data import Sequence, BaseDataset, SequenceList
from lib.test.utils.load_text import load_text


class AICStyleEvalDataset(BaseDataset):
    """
    Eval wrapper for AIC-Style Dataset (DS3).
    Same per-sequence structure as AICDataset but without a manifest.

    Directory structure:
        <root>/
            <seq_name>/
                annotation.txt      # x,y,w,h per line
                <seq_name>.mp4

    Frames must be pre-extracted to:
        <frames_root>/<seq_name>/000001.jpg ...
    """

    def __init__(self):
        super().__init__()
        self.root = self.env_settings.aicstyle_frames_path
        self.frames_root = self.env_settings.aicstyle_frames_path
        self.sequence_info_list = self._load_sequence_info()

    def get_sequence_list(self):
        return SequenceList([self._construct_sequence(s) for s in self.sequence_info_list])

    def _load_sequence_info(self):
        sequences = []
        for seq_name in sorted(os.listdir(self.root)):
            seq_dir = os.path.join(self.root, seq_name)
            if not os.path.isdir(seq_dir):
                continue

            ann_path = os.path.join(seq_dir, 'annotation.txt')
            if not os.path.exists(ann_path):
                continue

            frames_dir = os.path.join(self.frames_root, seq_name)
            if not os.path.exists(frames_dir):
                continue

            frame_files = sorted([
                f for f in os.listdir(frames_dir)
                if f.endswith('.jpg')
            ])
            if not frame_files:
                continue

            sequences.append({
                'seq_name': seq_name,
                'frames_dir': frames_dir,
                'frame_files': frame_files,
                'ann_path': ann_path,
            })
        return sequences

    def _construct_sequence(self, s):
        frames = [
            os.path.join(s['frames_dir'], f)
            for f in s['frame_files']
        ]

        ground_truth_rect = load_text(
            s['ann_path'], delimiter=',', dtype=np.float64, backend='numpy'
        )
        if ground_truth_rect.ndim == 1:
            ground_truth_rect = ground_truth_rect.reshape(-1, 4)

        return Sequence(
            s['seq_name'],
            frames,
            'aicstyle',
            ground_truth_rect,
            object_class=None
        )

    def __len__(self):
        return len(self.sequence_info_list)
