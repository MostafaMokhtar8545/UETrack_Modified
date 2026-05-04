import os
import numpy as np
from lib.test.evaluation.data import Sequence, BaseDataset, SequenceList
from lib.test.utils.load_text import load_text


class AerialSOTEvalDataset(BaseDataset):
    """
    Eval wrapper for Aerial SOT datasets (DS1 and DS2).

    Directory structure:
        <root>/
            <seq_name>/
                annotation          # x,y,w,h per line, no extension
                img00000001.jpg
                img00000002.jpg
                ...
    """

    def __init__(self, name='AerialSOT_DS1'):
        super().__init__()
        self.name = name

        # Expects env_settings to have aerial_sot_ds1_path / aerial_sot_ds2_path
        if name == 'AerialSOT_DS1':
            self.root = self.env_settings.aerial_sot_ds1_path
        elif name == 'AerialSOT_DS2':
            self.root = self.env_settings.aerial_sot_ds2_path
        else:
            raise ValueError(f'Unknown AerialSOT dataset name: {name}')

        self.sequence_info_list = self._load_sequence_info()

    def get_sequence_list(self):
        return SequenceList([self._construct_sequence(s) for s in self.sequence_info_list])

    def _load_sequence_info(self):
        sequences = []
        for seq_name in sorted(os.listdir(self.root)):
            seq_dir = os.path.join(self.root, seq_name)
            if not os.path.isdir(seq_dir):
                continue
            ann_path = os.path.join(seq_dir, 'annotation')
            if not os.path.exists(ann_path):
                continue
            frame_files = sorted([
                f for f in os.listdir(seq_dir)
                if f.lower().endswith('.jpg')
            ])
            if not frame_files:
                continue
            sequences.append({
                'seq_name': seq_name,
                'seq_dir': seq_dir,
                'ann_path': ann_path,
                'frame_files': frame_files,
            })
        return sequences

    def _construct_sequence(self, s):
        frames = [
            os.path.join(s['seq_dir'], f)
            for f in s['frame_files']
        ]

        with open(s['ann_path'], 'r') as f:
            lines = [l.strip() for l in f if l.strip()]
        ground_truth_rect = np.array(
            [list(map(float, l.replace(',', ' ').split())) for l in lines],
            dtype=np.float64
        )
        if ground_truth_rect.ndim == 1:
            ground_truth_rect = ground_truth_rect.reshape(-1, 4)

        return Sequence(
            s['seq_name'],
            frames,
            self.name.lower().replace('_', ''),
            ground_truth_rect,
            object_class=None
        )

    def __len__(self):
        return len(self.sequence_info_list)
