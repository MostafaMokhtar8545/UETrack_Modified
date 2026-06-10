import torch
from lib.utils import TensorDict


class ExhaustiveValDataset(torch.utils.data.Dataset):
    """
    Enumerates every (template_frame_0, search_frame_i) pair
    deterministically for all sequences in the wrapped datasets.

    Each sample uses frame 0 as the template and one later visible
    frame as the search region — covering *all* valid pairs rather
    than a random subsample.

    Parameters
    ----------
    datasets : list of BaseVideoDataset
        Validation datasets (e.g. [AerialSOTDataset(name='AERIAL_SOT_VAL')]).
    processing : callable
        A SeqTrackProcessing instance that crops, normalises, and tensorises
        the raw frames.  Should be configured with zero jitter for val.
    multi_modal_language : bool, optional
        If True, zero ``nlp_ids`` and ``nlp_masks`` tensors are added to
        every sample (matching the tracking sampler behaviour when no NLP
        annotation exists).  Default is False.
    """

    def __init__(self, datasets, processing, multi_modal_language=False):
        super().__init__()
        self.datasets = datasets
        self.processing = processing
        self.multi_modal_language = multi_modal_language

        # Pre-build index: (ds_id, seq_id, template_id, search_id)
        self._samples = []
        for ds_id, dataset in enumerate(self.datasets):
            for seq_id in range(dataset.get_num_sequences()):
                seq_info = dataset.get_sequence_info(seq_id)
                visible = seq_info['visible']          # bool tensor (n_frames,)
                n_frames = len(visible)

                # Require at least 2 frames and frame-0 visible
                if n_frames < 2 or not visible[0].item():
                    continue

                for frame_id in range(1, n_frames):
                    if visible[frame_id].item():
                        self._samples.append((ds_id, seq_id, 0, frame_id))

        print(f"[ExhaustiveValDataset] Built {len(self._samples)} pairs across {len(self.datasets)} dataset(s).")
        if len(self._samples) == 0:
            print("[ExhaustiveValDataset] WARNING: no valid pairs found — dataset is empty!")

    def __len__(self):
        return len(self._samples)

    def __getitem__(self, idx):
        ds_id, seq_id, t_id, s_id = self._samples[idx]
        dataset = self.datasets[ds_id]

        # Fetch raw frames (numpy arrays) and annotations
        template_frames, template_anno, meta_obj = dataset.get_frames(seq_id, [t_id])
        search_frames,   search_anno,   _         = dataset.get_frames(seq_id, [s_id])

        H, W = template_frames[0].shape[:2]
        template_masks = template_anno.get('mask', [torch.zeros((H, W))])
        search_masks   = search_anno.get('mask',   [torch.zeros((H, W))])

        data = TensorDict({
            'template_images': template_frames,
            'template_anno':   template_anno['bbox'],
            'template_masks':  template_masks,
            'search_images':   search_frames,
            'search_anno':     search_anno['bbox'],
            'search_masks':    search_masks,
            'dataset':         dataset.get_name(),
            'test_class':      meta_obj.get('object_class_name'),
        })

        # Add zero NLP tensors when multi-modal mode is active (AerialSOT has no NLP)
        if self.multi_modal_language:
            data['nlp_ids']   = torch.zeros(77, dtype=torch.long)
            data['nlp_masks'] = torch.zeros(77, dtype=torch.long)

        # Crop / normalise / tensorise (deterministic — see build_val_loader for cfg)
        data = self.processing(data)
        return data
