# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import math


class CosineWarmUp:
    def __init__(self, optimizer, cfg):
        self.optimizer = optimizer
        self.cfg = cfg
        self.last_epoch = 0
        # Set initial LR for epoch 1 (no step() called yet)
        self._set_lr_for_epoch(1)

    def step(self, epoch=None):
        """Compatible with trainer's .step(epoch) interface.

        Trainer calls step(epoch-1) where epoch is 1-indexed and
        the call happens AFTER train_epoch(). So step(arg) receives
        a 0-indexed just-completed epoch number. We compute LR for
        the next epoch (arg + 2 in 1-indexed terms).
        """
        if epoch is None:
            epoch = self.last_epoch + 1
        self._set_lr_for_epoch(epoch + 2)

    def _set_lr_for_epoch(self, next_epoch):
        """Set learning rate for a specific 1-indexed epoch number."""
        self.last_epoch = next_epoch
        cfg = self.cfg
        if next_epoch <= cfg.TRAIN.WARMUP_EPOCHS:
            lr = cfg.TRAIN.LR * next_epoch / cfg.TRAIN.WARMUP_EPOCHS
        else:
            t_cur = next_epoch - cfg.TRAIN.WARMUP_EPOCHS - 1
            t_max = cfg.TRAIN.EPOCH - cfg.TRAIN.WARMUP_EPOCHS
            lr = cfg.TRAIN.MIN_LR + (cfg.TRAIN.LR - cfg.TRAIN.MIN_LR) * 0.5 * (
                1.0 + math.cos(math.pi * t_cur / t_max)
            )
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
