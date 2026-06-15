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
        lr_max = float(cfg.TRAIN.LR)
        lr_min = float(cfg.TRAIN.MIN_LR)
        if next_epoch <= cfg.TRAIN.WARMUP_EPOCHS:
            lr = lr_max * next_epoch / cfg.TRAIN.WARMUP_EPOCHS
        else:
            t_cur = next_epoch - cfg.TRAIN.WARMUP_EPOCHS - 1
            t_max = cfg.TRAIN.EPOCH - cfg.TRAIN.WARMUP_EPOCHS
            lr = lr_min + (lr_max - lr_min) * 0.5 * (
                1.0 + math.cos(math.pi * t_cur / t_max)
            )
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

    def get_last_lr(self):
        """Return current learning rates (for trainer's stats logging)."""
        return [group["lr"] for group in self.optimizer.param_groups]

    def _get_lr(self, epoch):
        """Compute LR for a given 1-indexed epoch (for trainer's stats fallback)."""
        lr_max = float(self.cfg.TRAIN.LR)
        lr_min = float(self.cfg.TRAIN.MIN_LR)
        if epoch <= self.cfg.TRAIN.WARMUP_EPOCHS:
            lr = lr_max * epoch / self.cfg.TRAIN.WARMUP_EPOCHS
        else:
            t_cur = epoch - self.cfg.TRAIN.WARMUP_EPOCHS - 1
            t_max = self.cfg.TRAIN.EPOCH - self.cfg.TRAIN.WARMUP_EPOCHS
            lr = lr_min + (lr_max - lr_min) * 0.5 * (
                1.0 + math.cos(math.pi * t_cur / t_max)
            )
        return [lr]
