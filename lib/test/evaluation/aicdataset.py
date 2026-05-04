import numpy as np
import json
from lib.test.evaluation.data import Sequence, BaseDataset, SequenceList
from lib.test.utils.load_text import load_text


class AICDataset(BaseDataset):
    """MTC-AIC4 competition dataset."""
    def __init__(self, split='public_lb'):
        super().__init__()
        self.manifest_path = self.env_settings.aic_manifest_path
        self.frames_path = self.env_settings.aic_frames_path
        self.split = split
        self.sequence_info_list = self._load_sequence_info()

    def get_sequence_list(self):
        return SequenceList([self._construct_sequence(s) for s in self.sequence_info_list])

    def _load_sequence_info(self):
        with open(self.manifest_path) as f:
            manifest = json.load(f)
        return list(manifest[self.split].items())

    def _construct_sequence(self, seq_entry):
        seq_id, meta = seq_entry
        seq_name = seq_id.replace('/', '_')
        n_frames = meta['n_frames']

        frames = [
            '{}/{}/{:06d}.jpg'.format(self.frames_path, seq_id, i)
            for i in range(n_frames)
        ]

        anno_path = '{}/{}'.format(
            self.env_settings.aic_dataset_path,
            meta['annotation_path']
        )
        ground_truth_rect = load_text(anno_path, delimiter=',', dtype=np.float64, backend='numpy')
        # Force the 2D check regardless, as a safety measure for the tracker
        if ground_truth_rect.ndim == 1:
            # This reshapes [x1, y1, w1, h1, x2, y2, w2, h2...] into [[x1,y1,w1,h1], [x2,y2,w2,h2]...]
            ground_truth_rect = ground_truth_rect.reshape(-1, 4)
        return Sequence(
            seq_name,
            frames,
            'aic',
            ground_truth_rect,
            object_class=None
        )

    def __len__(self):
        return len(self.sequence_info_list)