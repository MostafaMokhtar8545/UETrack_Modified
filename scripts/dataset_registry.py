#!/usr/bin/env python3
"""
Central dataset registry — single source of truth for all known training datasets.

Each entry defines:
    flag:       CLI flag name (e.g., 'mtc_p1')
    name:       Dataset name used in config (e.g., 'MTC_SOT_P1')
    seq:        Number of sequences (None = unknown, defaults to ratio=1)
    key:        Attribute name in local.py (e.g., 'mtc_sot_p1_path')
    task_index: Task index for multi-task learning (0 = standard tracking)
    use_nlp:    Whether to use NLP/text for this dataset
    help:       Help text for CLI
"""

DATASET_REGISTRY = [
    # MTC Aerial SOT datasets
    {'flag': 'mtc_p1',       'keyword': 'p1',        'name': 'MTC_SOT_P1',       'seq': 79,  'key': 'mtc_sot_p1_path',     'task_index': 0, 'use_nlp': False, 'help': 'Path to MTC Aerial SOT Training P1'},
    {'flag': 'mtc_p2',       'keyword': 'p2',        'name': 'MTC_SOT_P2',       'seq': 60,  'key': 'mtc_sot_p2_path',     'task_index': 0, 'use_nlp': False, 'help': 'Path to MTC Aerial SOT Training P2'},
    {'flag': 'mtc_p3',       'keyword': 'p3',        'name': 'MTC_SOT_P3',       'seq': 39,  'key': 'mtc_sot_p3_path',     'task_index': 0, 'use_nlp': False, 'help': 'Path to MTC Aerial SOT Training P3'},
    {'flag': 'mtc_p4',       'keyword': 'p4',        'name': 'MTC_SOT_P4',       'seq': 65,  'key': 'mtc_sot_p4_path',     'task_index': 0, 'use_nlp': False, 'help': 'Path to MTC Aerial SOT Training P4'},
    {'flag': 'mtc_frames',   'keyword': 'frames',    'name': 'MTC_SOT_FRAMES',   'seq': 91,  'key': 'mtc_sot_frames_path', 'task_index': 0, 'use_nlp': False, 'help': 'Path to Aerial SOT Training Frames'},
    # WebUAV datasets
    {'flag': 'webuav_part1', 'keyword': None,         'name': 'WEBUAV_PART1',     'seq': 83,  'key': 'webuav_part1_path',  'task_index': 0, 'use_nlp': False, 'help': 'Path to WebUAV Subset Clean Random Part 01'},
    {'flag': 'webuav_part2', 'keyword': None,         'name': 'WEBUAV_PART2',     'seq': 84,  'key': 'webuav_part2_path',  'task_index': 0, 'use_nlp': False, 'help': 'Path to WebUAV Subset Clean Random Part 02'},
    {'flag': 'webuav_part3', 'keyword': None,         'name': 'WEBUAV_PART3',     'seq': 85,  'key': 'webuav_part3_path',  'task_index': 0, 'use_nlp': False, 'help': 'Path to WebUAV Subset Clean Random Part 03'},
    {'flag': 'webuav_part4', 'keyword': None,         'name': 'WEBUAV_PART4',     'seq': 84,  'key': 'webuav_part4_path',  'task_index': 0, 'use_nlp': False, 'help': 'Path to WebUAV Subset Clean Random Part 04'},
    # YouTube SOT datasets
    {'flag': 'youtube',      'keyword': None,         'name': 'YOUTUBE',          'seq': 6,   'key': 'youtube_path',      'task_index': 0, 'use_nlp': False, 'help': 'Path to YouTube SOT dataset (6 sequences)'},
    {'flag': 'youtube2',     'keyword': None,         'name': 'YOUTUBE2',         'seq': 42,  'key': 'youtube2_path',     'task_index': 0, 'use_nlp': False, 'help': 'Path to YouTube2 SOT dataset (42 sequences, annotation named after sequence folder)'},
]

# Derived mappings (single source of truth)
DATASET_SEQ_COUNTS = {d['name']: d['seq'] for d in DATASET_REGISTRY if d['seq'] is not None}
NAMED_KEYS = {d['name']: d['key'] for d in DATASET_REGISTRY}
# Map flag → name for CLI argument naming
FLAG_NAME_MAP = {d['flag']: d['name'] for d in DATASET_REGISTRY}
# Map path keywords → name for path-based inference (backward compat with --datasets)
DATASET_NAME_MAP = {d['keyword']: d['name'] for d in DATASET_REGISTRY if d['keyword']}
KNOWN_DATASET_NAMES = [d['name'] for d in DATASET_REGISTRY]
KNOWN_FLAGS = [d['flag'] for d in DATASET_REGISTRY]
TASK_INDEX_MAP = {d['name']: d['task_index'] for d in DATASET_REGISTRY}
USE_NLP_MAP = {d['name']: d['use_nlp'] for d in DATASET_REGISTRY}


def calculate_ratios(dataset_names, manual_ratios=None):
    """
    Calculate proportional sampling ratios from known sequence counts.
    
    Each dataset's ratio equals its sequence count (raw, no normalization).
    Ratios are used as sampling weights (normalized to probabilities downstream
    in TrackingSampler).
    
    If manual_ratios provided, use those (backward compat).
    """
    if manual_ratios is not None:
        return manual_ratios
    
    counts = []
    for name in dataset_names:
        count = DATASET_SEQ_COUNTS.get(name)
        if count is None:
            # Unknown dataset — default to 1
            print(f'  Warning: no sequence count for {name}, defaulting ratio=1')
            counts.append(1)
        else:
            counts.append(count)
    
    print(f'  Auto-ratios from seq counts: {counts}')
    return counts